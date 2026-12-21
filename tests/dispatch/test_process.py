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


"""Tests for engine selection at import, each in a fresh interpreter.

The engine is fixed the first time `nicole` is imported, and the test session
has imported it long before any test runs. The only way to observe selection
end to end is therefore a new process with its own environment.
"""

import os
import subprocess
import sys
from typing import Optional

import pytest

from nicole import config
from nicole.config import ENGINE_ENV_VAR, ENGINE_MODULES, PYTHON_ENGINE, RUST_ENGINE

# Prelude that hides the compiled extension from the child interpreter, so the
# outcome does not depend on whether the extension happens to be installed.
HIDE_RUST_ENGINE = f"import sys; sys.modules[{ENGINE_MODULES[RUST_ENGINE]!r}] = None\n"

# Prelude that swaps the compiled extension for a stand-in built against a
# torch that is never installed, so the torch guard has something to refuse.
FAKE_STALE_ENGINE = (
    "import sys, types\n"
    "from importlib.machinery import ModuleSpec\n"
    f"name = {ENGINE_MODULES[RUST_ENGINE]!r}\n"
    "stale = types.ModuleType(name)\n"
    "stale.__spec__ = ModuleSpec(name, loader=None)\n"
    "stale.TORCH_VERSION = '0.0.0'\n"
    "sys.modules[name] = stale\n"
)

# Reports the active engine on standard output.
PRINT_ENGINE = "import nicole; print(nicole.get_engine())\n"

# The tests of a working Rust engine need the real extension, built against
# the installed torch.
needs_rust_engine = pytest.mark.skipif(
    config.rust_engine_problem() is not None,
    reason=f"the Rust engine is unavailable: {config.rust_engine_problem()}",
)


def run_python(code: str, engine: Optional[str]) -> subprocess.CompletedProcess:
    """Run `code` in a fresh interpreter with `NICOLE_ENGINE` set to `engine`.

    Parameters
    ----------
    code:
        Python source passed to the interpreter with `-c`.
    engine:
        Value for `NICOLE_ENGINE`, or `None` to leave the variable unset.

    Returns
    -------
    subprocess.CompletedProcess
        The finished process, with decoded standard output and standard error.
    """
    env = dict(os.environ)
    env.pop(ENGINE_ENV_VAR, None)
    if engine is not None:
        env[ENGINE_ENV_VAR] = engine

    # Promote warnings to visible output without turning them into errors, so a
    # test can assert on their presence or absence.
    return subprocess.run(
        [sys.executable, "-W", "always", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        # Several tests expect a failing exit code and inspect it themselves.
        check=False,
    )


# =======================================================
#                     engine selection
# =======================================================

def test_explicit_python_selects_the_prototype():
    """`NICOLE_ENGINE=python` activates the prototype, silently."""
    process = run_python(PRINT_ENGINE, PYTHON_ENGINE)

    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == PYTHON_ENGINE
    assert "RuntimeWarning" not in process.stderr


def test_explicit_python_never_loads_the_extension():
    """Selecting the prototype leaves the compiled extension unimported."""
    code = f"import sys, nicole\nprint({ENGINE_MODULES[RUST_ENGINE]!r} in sys.modules)\n"
    process = run_python(code, PYTHON_ENGINE)

    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == "False"


@pytest.mark.parametrize("value", ["PYTHON", "  python  ", "Python"])
def test_engine_name_is_normalized(value):
    """Letter case and surrounding whitespace in the variable are ignored."""
    process = run_python(PRINT_ENGINE, value)

    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == PYTHON_ENGINE


@pytest.mark.parametrize("engine", [None, ""])
def test_no_request_without_the_extension_runs_the_prototype(engine):
    """Unset or empty, and with no extension, the prototype serves the API.

    This holds for either library default: a Python default selects the
    prototype outright, and a Rust default falls back to it.
    """
    process = run_python(HIDE_RUST_ENGINE + PRINT_ENGINE, engine)

    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == PYTHON_ENGINE


def test_explicit_rust_without_the_extension_fails_to_import():
    """`NICOLE_ENGINE=rust` without the extension is an import error, not a fallback."""
    process = run_python(HIDE_RUST_ENGINE + PRINT_ENGINE, RUST_ENGINE)

    assert process.returncode != 0
    assert process.stdout == ""
    assert "EngineUnavailableError" in process.stderr
    assert "NICOLE_ENGINE='rust' was requested" in process.stderr
    assert "not installed" in process.stderr


def test_explicit_rust_failure_is_catchable_as_import_error():
    """User code guarding `import nicole` with `ImportError` sees the failure."""
    code = HIDE_RUST_ENGINE + (
        "try:\n    import nicole\nexcept ImportError as exc:\n    print(type(exc).__name__)\n"
    )
    process = run_python(code, RUST_ENGINE)

    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == "EngineUnavailableError"


def test_unknown_engine_fails_to_import():
    """An unknown engine name is rejected with the list of valid names."""
    process = run_python(PRINT_ENGINE, "fortran")

    assert process.returncode != 0
    assert process.stdout == ""
    assert "ValueError" in process.stderr
    assert "NICOLE_ENGINE='fortran' is not a known engine" in process.stderr
    assert "'python', 'rust'" in process.stderr


def test_engine_is_fixed_after_import():
    """Changing the variable after import, even with a reimport, changes nothing."""
    code = (
        "import os, nicole\n"
        f"os.environ[{ENGINE_ENV_VAR!r}] = {RUST_ENGINE!r}\n"
        "import nicole\n"
        "print(nicole.get_engine())\n"
    )
    process = run_python(code, PYTHON_ENGINE)

    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == PYTHON_ENGINE


def test_public_api_works_through_the_dispatcher():
    """A fresh process can build and contract tensors through `nicole`."""
    code = (
        "from nicole import Direction, Index, Sector, Tensor, U1Group, contract\n"
        "group = U1Group()\n"
        "index = Index(Direction.OUT, group, (Sector(0, 2), Sector(1, 3)))\n"
        "A = Tensor.random([index, index.flip()], itags=['a', 'b'], seed=1)\n"
        "B = Tensor.random([index, index.flip()], itags=['b', 'c'], seed=2)\n"
        "print(contract(A, B).itags)\n"
    )
    process = run_python(code, PYTHON_ENGINE)

    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == "('a', 'c')"


def test_submodule_import_alone_triggers_selection():
    """Importing a public submodule first still goes through the dispatcher."""
    code = (
        "from nicole.decomp import svd\n"
        "import nicole, nicole.proto.decomp, sys\n"
        "print(nicole.get_engine(), svd is sys.modules['nicole.proto.decomp'].svd)\n"
    )
    process = run_python(code, PYTHON_ENGINE)

    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == f"{PYTHON_ENGINE} True"


# =======================================================
#                       torch guard
# =======================================================

def test_explicit_rust_built_against_another_torch_fails_to_import():
    """`NICOLE_ENGINE=rust` with a stale extension is an import error naming both versions."""
    process = run_python(FAKE_STALE_ENGINE + PRINT_ENGINE, RUST_ENGINE)

    assert process.returncode != 0
    assert process.stdout == ""
    assert "EngineUnavailableError" in process.stderr
    assert "built against torch 0.0.0" in process.stderr


# =======================================================
#                       rust engine
# =======================================================

@needs_rust_engine
def test_explicit_rust_selects_the_engine():
    """`NICOLE_ENGINE=rust` activates the compiled engine, silently."""
    process = run_python(PRINT_ENGINE, RUST_ENGINE)

    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == RUST_ENGINE
    assert "RuntimeWarning" not in process.stderr


@needs_rust_engine
def test_explicit_rust_never_loads_the_prototype():
    """Selecting the Rust engine leaves the prototype unimported."""
    code = f"import sys, nicole\nprint({ENGINE_MODULES[PYTHON_ENGINE]!r} in sys.modules)\n"
    process = run_python(code, RUST_ENGINE)

    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == "False"


@needs_rust_engine
def test_prototype_stays_importable_on_the_rust_engine():
    """`nicole.proto` addresses the prototype while the Rust engine is active."""
    code = (
        "import nicole, nicole.proto\nprint(nicole.get_engine(), nicole.proto.Tensor.__module__)\n"
    )
    process = run_python(code, RUST_ENGINE)

    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == f"{RUST_ENGINE} nicole.proto.tensor"


@needs_rust_engine
def test_engine_reports_the_torch_it_was_built_against():
    """The extension records the torch version the guard compares against."""
    code = (
        "import torch, nicole._engine as engine\n"
        "print(engine.TORCH_VERSION == torch.__version__.split('+')[0])\n"
    )
    process = run_python(code, RUST_ENGINE)

    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == "True"
