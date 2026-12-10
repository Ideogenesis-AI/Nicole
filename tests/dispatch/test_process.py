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

from nicole.config import ENGINE_ENV_VAR, ENGINE_MODULES, PYTHON_ENGINE, RUST_ENGINE

# Prelude that hides the compiled extension from the child interpreter, so the
# outcome does not depend on whether the extension happens to be installed.
HIDE_RUST_ENGINE = f"import sys; sys.modules[{ENGINE_MODULES[RUST_ENGINE]!r}] = None\n"

# Reports the active engine on standard output.
PRINT_ENGINE = "import nicole; print(nicole.get_engine())\n"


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
