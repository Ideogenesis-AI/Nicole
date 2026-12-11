#!/usr/bin/env python3
# Copyright (C) 2026 Changkai Zhang.
#
# This file is part of Nicole library.
#
# Nicole is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published
# by the Free Software Foundation, either version 3 of the License,
# or (at your option) any later version.
#
# Nicole is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Nicole. If not, see <https://www.gnu.org/licenses/>.


"""Production-line coverage for the Nicole engine, its bindings, and the Python package.

The reported metric is production line coverage: lines inside an inline
`#[cfg(test)]` module are removed from both numerator and denominator, so a
file cannot raise its score by testing its own test code. Four figures are
reported, and each is gated independently:

- `engine`: `engine/` without `engine/bindings/`, measured by `cargo llvm-cov`
  over the Rust unit and integration tests.
- `bindings`: `engine/bindings/`, which compiles only under the `python`
  feature and is therefore measured by running pytest against an extension
  module built with coverage instrumentation.
- `dispatcher`: the Python files directly under `src/nicole/`, measured by
  Coverage.py over one pytest session per engine.
- `prototype`: `src/nicole/proto/`, measured by Coverage.py in the same runs.

Running this script rebuilds the extension in `src/nicole/`. The instrumented
build is temporary: a clean release build is restored before the script exits,
unless `--keep-instrumented` is passed.

Requirements: the project virtual environment in `.venv`, with the `test`
extras and `maturin`; `cargo-llvm-cov`; and the `llvm-tools-preview` component
of the active Rust toolchain.

Usage
-----
    python scripts/coverage.py                 # measure everything, gate at 95%
    python scripts/coverage.py --rust-only     # the engine figure alone
    python scripts/coverage.py --threshold 90
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_THRESHOLD = 95.0

# Width of the report, in characters.
REPORT_WIDTH = 78

# Longest list of uncovered lines printed for one file.
MISSING_PREVIEW = 20

# Third-party sources that instrumentation also records, and that no report
# here is about.
FOREIGN_SOURCES = r"(/rustc/|/\.cargo/registry/|/\.cargo/git/)"

# The first `#[cfg(test)]` attribute of a file opens its inline test module,
# and everything from there to the end of the file is test code. Items gated on
# `#[cfg(any(test, feature = "test-utils"))]` are test helpers compiled into
# the shipped library, so they stay in the denominator.
CFG_TEST_RE = re.compile(r"^\s*#\[cfg\(test\)\]\s*$")


@dataclass
class FileCoverage:
    """Production line coverage of one source file.

    Attributes
    ----------
    path:
        Path of the file, relative to the repository root.
    covered:
        Number of production lines executed at least once.
    total:
        Number of production lines that can be executed.
    missing:
        Line numbers of the production lines never executed.
    """

    path: str
    covered: int
    total: int
    missing: list[int]

    @property
    def percent(self) -> float:
        """Covered share of the production lines, in percent."""
        return 100.0 * self.covered / self.total if self.total else 100.0


def run(
    command: list[str],
    env: Optional[dict[str, str]] = None,
    capture: bool = False,
) -> str:
    """Run a command from the repository root, stopping the script if it fails.

    Parameters
    ----------
    command:
        Program and arguments.
    env:
        Environment for the child process. Defaults to the current one.
    capture:
        Whether to collect the output instead of streaming it.

    Returns
    -------
    str
        The captured output, or an empty string when the output was streamed.

    Raises
    ------
    SystemExit
        When the command exits with a nonzero status.
    """
    process = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
        check=False,
    )
    if process.returncode != 0:
        output = process.stdout or "(output streamed above)"
        raise SystemExit(f"command failed ({process.returncode}): {' '.join(command)}\n{output}")
    return process.stdout or ""


def build_environment(venv_python: Path) -> dict[str, str]:
    """Build the environment in which Cargo finds the right libtorch.

    The engine links the libtorch of the `torch` package, which torch-sys
    locates by asking the `python3` on `PATH` when `LIBTORCH_USE_PYTORCH` is
    set. Putting the virtual environment first makes that the interpreter whose
    torch the tests will run on.
    """
    env = dict(os.environ)
    env["LIBTORCH_USE_PYTORCH"] = "1"
    env["PATH"] = f"{venv_python.parent}{os.pathsep}{env.get('PATH', '')}"
    env["VIRTUAL_ENV"] = str(venv_python.parent.parent)
    return env


def llvm_bin_dir() -> Path:
    """Locate the LLVM tools that match the active rustc.

    The coverage mapping format is versioned with the compiler, so an
    `llvm-cov` from Xcode or Homebrew cannot read these profiles.

    Raises
    ------
    SystemExit
        When the `llvm-tools-preview` component is not installed.
    """
    sysroot = Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip())
    host = ""
    for line in subprocess.check_output(["rustc", "-vV"], text=True).splitlines():
        if line.startswith("host:"):
            host = line.split(":", 1)[1].strip()

    path = sysroot / "lib" / "rustlib" / host / "bin"
    if not (path / "llvm-cov").exists():
        raise SystemExit(
            f"llvm-cov not found in {path}\n"
            "Install it with: rustup component add llvm-tools-preview"
        )
    return path


def cfg_test_cut(rel_path: str) -> Optional[int]:
    """Find the line where the inline test module of a file starts.

    Returns
    -------
    Optional[int]
        The one-based line number of the first `#[cfg(test)]`, or `None` when
        the file has no inline test module or is not Rust.
    """
    source = ROOT / rel_path
    if source.suffix != ".rs" or not source.exists():
        return None
    for number, line in enumerate(source.read_text().splitlines(), start=1):
        if CFG_TEST_RE.match(line):
            return number
    return None


def parse_lcov(path: Path) -> dict[str, dict[int, int]]:
    """Read an LCOV trace.

    A line recorded more than once, through inlining or generic instantiation,
    keeps its largest count, which is how `llvm-cov` folds duplicate records.

    Returns
    -------
    dict[str, dict[int, int]]
        Hit counts by line number, for each file path relative to the
        repository root. Files outside the repository are dropped.
    """
    files: dict[str, dict[int, int]] = defaultdict(dict)
    current: Optional[str] = None
    for line in path.read_text().splitlines():
        if line.startswith("SF:"):
            # `llvm-cov` writes absolute paths; Coverage.py writes paths
            # relative to the directory the suite ran in.
            absolute = Path(line[3:])
            if not absolute.is_absolute():
                absolute = ROOT / absolute
            try:
                current = str(absolute.relative_to(ROOT))
            except ValueError:
                current = None
        elif line.startswith("DA:") and current is not None:
            number, count = (int(field) for field in line[3:].split(",")[:2])
            files[current][number] = max(files[current].get(number, 0), count)
    return files


def production_coverage(hits: dict[int, int], rel_path: str) -> FileCoverage:
    """Drop the lines of the inline test module, then count what was executed."""
    cut = cfg_test_cut(rel_path)
    covered = 0
    total = 0
    missing = []
    for number, count in sorted(hits.items()):
        if cut is not None and number >= cut:
            continue
        total += 1
        if count > 0:
            covered += 1
        else:
            missing.append(number)
    return FileCoverage(rel_path, covered, total, missing)


def select(trace: Path, belongs: Callable[[str], bool]) -> List[FileCoverage]:
    """Compute the production coverage of the files of a trace that `belongs` accepts."""
    return [
        production_coverage(hits, rel_path)
        for rel_path, hits in sorted(parse_lcov(trace).items())
        if belongs(rel_path)
    ]


def is_engine_source(rel_path: str) -> bool:
    """Whether a path is a source file of the engine core."""
    return (
        rel_path.startswith("engine/")
        and not is_bindings_source(rel_path)
        # The build script runs at compile time and is not part of the library.
        and rel_path != "engine/build.rs"
    )


def is_bindings_source(rel_path: str) -> bool:
    """Whether a path is a source file of the PyO3 layer."""
    return rel_path.startswith("engine/bindings/")


def is_prototype_source(rel_path: str) -> bool:
    """Whether a path is a source file of the Python prototype."""
    return rel_path.startswith("src/nicole/proto/")


def is_dispatcher_source(rel_path: str) -> bool:
    """Whether a path is a Python file of the dispatcher."""
    return rel_path.startswith("src/nicole/") and not is_prototype_source(rel_path)


def report(title: str, files: List[FileCoverage], threshold: float) -> bool:
    """Print the table of one target, with its gated total.

    Returns
    -------
    bool
        Whether the total reaches the threshold.
    """
    covered = sum(file.covered for file in files)
    total = sum(file.total for file in files)
    percent = 100.0 * covered / total if total else 100.0

    print(f"\n{title}")
    print("-" * REPORT_WIDTH)

    # A target without a single measured line means the instrumentation or the
    # path filter is broken. Passing it would turn the gate off silently.
    if not total:
        print("  no executable lines were measured")
        print("-" * REPORT_WIDTH)
        print(f"  {'TOTAL':<44} {0:5d}/{0:<5d} {'':>7}  FAIL (nothing measured)")
        return False

    passed = percent >= threshold
    for file in sorted(files, key=lambda file: file.percent):
        flag = " " if file.percent >= threshold else "!"
        print(f"{flag} {file.path:<44} {file.covered:5d}/{file.total:<5d} {file.percent:6.2f}%")
        if file.missing:
            preview = ", ".join(str(number) for number in file.missing[:MISSING_PREVIEW])
            if len(file.missing) > MISSING_PREVIEW:
                preview += f", ... (+{len(file.missing) - MISSING_PREVIEW} more)"
            print(f"      missing: {preview}")
    print("-" * REPORT_WIDTH)
    verdict = "PASS" if passed else "FAIL"
    print(
        f"  {'TOTAL':<44} {covered:5d}/{total:<5d} {percent:6.2f}%  "
        f"{verdict} (gate {threshold:.1f}%)"
    )
    return passed


def measure_engine(workdir: Path, env: dict[str, str]) -> List[FileCoverage]:
    """Run the Rust unit and integration tests under instrumentation."""
    print("==> Engine: cargo llvm-cov --features test-utils")
    trace = workdir / "engine.lcov"
    run(
        [
            "cargo",
            "llvm-cov",
            "--features",
            "test-utils",
            "--lcov",
            "--output-path",
            str(trace),
            "--ignore-filename-regex",
            FOREIGN_SOURCES,
        ],
        env=env,
    )
    return select(trace, is_engine_source)


def find_extension() -> Path:
    """Locate the compiled extension that `maturin develop` installed.

    Raises
    ------
    SystemExit
        When no extension, or more than one, is present in the package.
    """
    package = ROOT / "src" / "nicole"
    candidates = [path for path in package.glob("_engine.*") if path.suffix != ".pyi"]
    if len(candidates) != 1:
        raise SystemExit(f"expected one compiled extension in {package}, found {candidates}")
    return candidates[0]


def measure_python(
    workdir: Path,
    venv_python: Path,
    env: dict[str, str],
) -> Tuple[List[FileCoverage], List[FileCoverage], List[FileCoverage]]:
    """Build an instrumented extension and run pytest on each engine.

    The same two pytest sessions feed three reports: Coverage.py measures the
    Python sources, and the LLVM profiles written by the instrumented extension
    measure `engine/bindings/`.

    Returns
    -------
    Tuple[List[FileCoverage], List[FileCoverage], List[FileCoverage]]
        Coverage of the bindings, of the dispatcher, and of the prototype.
    """
    print("==> Python: building an extension with coverage instrumentation")
    profiles = workdir / "profraw"
    profiles.mkdir(parents=True, exist_ok=True)

    build_env = dict(env)
    build_env.update(
        {
            "CARGO_TARGET_DIR": str(workdir / "instrumented-target"),
            "RUSTFLAGS": "-C instrument-coverage",
            # The coverage mapping lives in the debug information, which the
            # release profile strips.
            "CARGO_PROFILE_RELEASE_DEBUG": "1",
            "CARGO_PROFILE_RELEASE_SPLIT_DEBUGINFO": "off",
            # Build scripts are instrumented too, and write a profile each time
            # they run. These are kept apart from the profiles of the tests,
            # and out of the working directory, where they would land by default.
            "LLVM_PROFILE_FILE": str(workdir / "build-profraw" / "build-%p-%m.profraw"),
        }
    )
    run([str(venv_python), "-m", "maturin", "develop", "--release"], env=build_env)

    test_env = dict(env)
    test_env.update(
        {
            "LLVM_PROFILE_FILE": str(profiles / "nicole-%p-%m.profraw"),
            "COVERAGE_FILE": str(workdir / ".coverage"),
        }
    )
    # The engine is fixed per process, so each one needs a session of its own.
    # The dispatcher has branches only one of them reaches, and its figure is
    # the union of the two.
    test_env.pop("NICOLE_ENGINE", None)
    for engine in ("python", "rust"):
        print(f"==> Python: pytest on the {engine} engine, under Coverage.py")
        run(
            [
                str(venv_python),
                "-m",
                "coverage",
                "run",
                "--parallel-mode",
                "-m",
                "pytest",
                "--engine",
                engine,
                "-o",
                f"cache_dir={workdir / 'pytest-cache'}",
            ],
            env=test_env,
        )

    python_trace = workdir / "python.lcov"
    run([str(venv_python), "-m", "coverage", "combine"], env=test_env)
    run([str(venv_python), "-m", "coverage", "lcov", "-o", str(python_trace)], env=test_env)

    # The bindings are reconstructed from the profiles the extension wrote.
    llvm = llvm_bin_dir()
    profile_data = workdir / "bindings.profdata"
    raw_profiles = sorted(str(path) for path in profiles.glob("*.profraw"))
    if not raw_profiles:
        raise SystemExit("no .profraw files were produced; the extension was not instrumented")
    run([str(llvm / "llvm-profdata"), "merge", "-sparse", "-o", str(profile_data), *raw_profiles])

    bindings_trace = workdir / "bindings.lcov"
    bindings_trace.write_text(
        run(
            [
                str(llvm / "llvm-cov"),
                "export",
                f"--instr-profile={profile_data}",
                "--format=lcov",
                "--ignore-filename-regex",
                FOREIGN_SOURCES,
                str(find_extension()),
            ],
            capture=True,
        )
    )

    return (
        select(bindings_trace, is_bindings_source),
        select(python_trace, is_dispatcher_source),
        select(python_trace, is_prototype_source),
    )


def rebuild_clean_extension(workdir: Path, venv_python: Path, env: dict[str, str]) -> None:
    """Replace the instrumented extension with a normal release build."""
    print("==> Restoring a clean release extension")
    clean_env = dict(env)
    clean_env["CARGO_TARGET_DIR"] = str(workdir / "clean-target")
    for key in (
        "RUSTFLAGS",
        "LLVM_PROFILE_FILE",
        "CARGO_PROFILE_RELEASE_DEBUG",
        "CARGO_PROFILE_RELEASE_SPLIT_DEBUGINFO",
    ):
        clean_env.pop(key, None)
    run([str(venv_python), "-m", "maturin", "develop", "--release"], env=clean_env)


def main() -> int:
    """Measure, report, and gate. Returns the process exit status."""
    parser = argparse.ArgumentParser(
        description="Production-line coverage for the Nicole engine, bindings, and Python package."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"minimum production line coverage per target (default {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--rust-only",
        action="store_true",
        help="measure the engine alone; skips building the extension and running pytest",
    )
    parser.add_argument(
        "--keep-instrumented",
        action="store_true",
        help="leave the extension built with coverage instrumentation in place",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="directory for intermediate reports (default: a temporary directory)",
    )
    args = parser.parse_args()

    venv_python = ROOT / ".venv" / "bin" / "python"
    if not venv_python.exists():
        raise SystemExit(f"virtual environment interpreter not found at {venv_python}")
    env = build_environment(venv_python)

    temporary = None
    if args.workdir is None:
        temporary = tempfile.mkdtemp(prefix="nicole-coverage-")
        workdir = Path(temporary)
    else:
        workdir = args.workdir.resolve()
        workdir.mkdir(parents=True, exist_ok=True)

    try:
        targets = [("Engine (engine/, excluding bindings/)", measure_engine(workdir, env))]
        if not args.rust_only:
            try:
                bindings, dispatcher, prototype = measure_python(workdir, venv_python, env)
            finally:
                if not args.keep_instrumented:
                    rebuild_clean_extension(workdir, venv_python, env)
            targets.append(("Bindings (engine/bindings/, via pytest)", bindings))
            targets.append(("Dispatcher (src/nicole/, excluding proto/)", dispatcher))
            targets.append(("Prototype (src/nicole/proto/)", prototype))

        print("\n" + "=" * REPORT_WIDTH)
        print("PRODUCTION LINE COVERAGE  (inline #[cfg(test)] modules excluded)")
        print("=" * REPORT_WIDTH)
        # Every table is printed before the verdict, including after a failure.
        verdicts = [report(title, files, args.threshold) for title, files in targets]
        print()
        return 0 if all(verdicts) else 1
    finally:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
