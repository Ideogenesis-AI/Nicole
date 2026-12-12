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


"""Engine selection for the Nicole dispatcher.

Nicole carries two implementations of one public API:

- the *prototype*, pure Python on PyTorch, in `nicole.proto`. New features land
  here first, and its behavior is the specification.
- the *engine*, written in Rust and compiled into `nicole._engine`. It is the
  production workhorse and reproduces the prototype exactly.

The choice between them is made once per process, when `nicole` is first
imported, and cannot change afterwards: `from nicole import Tensor` binds a
class object, so two engines could never coexist coherently behind one name.

Selection rules
---------------
1. The environment variable `NICOLE_ENGINE` names the engine explicitly, as
   `python` or `rust`. Surrounding whitespace and letter case are ignored, and
   an empty value counts as unset.
2. Without it, `DEFAULT_ENGINE` applies.
3. An explicitly requested Rust engine that cannot be loaded is an error. The
   same failure under the default is downgraded to a warning and the prototype
   takes over, so an installation without the compiled extension keeps working.

Torch guard
-----------
The engine links the libtorch inside the installed `torch` package, and is
compiled against one release of it. Running it on another release is undefined
at the binary level, so the engine counts as unavailable unless `torch` reports
the version recorded in the extension. Only the local segment may differ: a
build against `2.15.0` runs on `2.15.0+cu129`.

Examples
--------
Run a script on the prototype while developing a feature:

    $ NICOLE_ENGINE=python python script.py

Query the engine in use:

    >>> import nicole
    >>> nicole.get_engine()
    'rust'
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import warnings
from typing import Mapping, Optional

import torch

# Name of the environment variable that selects the engine.
ENGINE_ENV_VAR = "NICOLE_ENGINE"

# Engine identifiers, as accepted by `NICOLE_ENGINE` and returned by `get_engine()`.
PYTHON_ENGINE = "python"
RUST_ENGINE = "rust"
ENGINES: tuple[str, ...] = (PYTHON_ENGINE, RUST_ENGINE)

# Engine used when `NICOLE_ENGINE` is unset. An installation whose extension
# cannot be loaded falls back to the prototype, with a warning.
DEFAULT_ENGINE = RUST_ENGINE

# Importable module that implements the public API for each engine.
ENGINE_MODULES: dict[str, str] = {
    PYTHON_ENGINE: "nicole.proto",
    RUST_ENGINE: "nicole._engine",
}


class EngineUnavailableError(ImportError):
    """Raised when an explicitly requested engine cannot be loaded."""


def requested_engine(environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Read the engine requested through `NICOLE_ENGINE`.

    Parameters
    ----------
    environ:
        Environment to read. Defaults to `os.environ`.

    Returns
    -------
    Optional[str]
        The normalized engine identifier, or `None` when the variable is unset
        or empty.

    Raises
    ------
    ValueError
        When the variable holds a name that is not a known engine.
    """
    if environ is None:
        environ = os.environ

    # An empty value is what `NICOLE_ENGINE= command` leaves behind, and reads
    # most naturally as "no preference".
    name = environ.get(ENGINE_ENV_VAR, "").strip().lower()
    if not name:
        return None

    if name not in ENGINES:
        valid = ", ".join(repr(engine) for engine in ENGINES)
        raise ValueError(
            f"{ENGINE_ENV_VAR}={environ[ENGINE_ENV_VAR]!r} is not a known engine; "
            f"expected one of {valid}"
        )
    return name


def public_version(version: str) -> str:
    """Drop the local segment of a version, so `2.15.0+cu129` becomes `2.15.0`.

    Parameters
    ----------
    version:
        A version string, as `torch.__version__` reports it.

    Returns
    -------
    str
        The version up to, and excluding, the first `+`.
    """
    # The local segment names the accelerator a build targets. It leaves the
    # interface of libtorch unchanged, so it takes no part in the guard.
    return version.strip().split("+", 1)[0]


def torch_mismatch(built: str, installed: str) -> Optional[str]:
    """Explain why an engine built against one torch cannot run on another.

    Parameters
    ----------
    built:
        Version of torch the extension was compiled against.
    installed:
        Version of torch installed in this environment.

    Returns
    -------
    Optional[str]
        A one-sentence reason, or `None` when the two versions are compatible.
    """
    module = ENGINE_MODULES[RUST_ENGINE]
    if public_version(built) == public_version(installed):
        return None
    return (
        f"the compiled extension `{module}` was built against torch "
        f"{public_version(built)}, but torch {public_version(installed)} is installed"
    )


def rust_engine_problem() -> Optional[str]:
    """Explain why the Rust engine cannot be loaded.

    Returns
    -------
    Optional[str]
        A one-sentence reason, or `None` when the engine is loadable.
    """
    module = ENGINE_MODULES[RUST_ENGINE]

    # `find_spec` locates the extension without executing it, which keeps the
    # common case of a missing extension free of side effects.
    if importlib.util.find_spec(module) is None:
        return f"the compiled extension `{module}` is not installed"

    # The version the extension was built against is recorded inside it, so it
    # has to be loaded to be asked. Loading runs no libtorch code, and `torch`
    # is already imported at this point, so its libraries are in the process
    # for the extension to bind to wherever it is installed. A torch too
    # different to bind against surfaces here as an `ImportError`.
    try:
        engine = importlib.import_module(module)
    except ImportError as exc:
        return f"the compiled extension `{module}` failed to load ({exc})"

    return torch_mismatch(engine.TORCH_VERSION, torch.__version__)


def select_engine(
    requested: Optional[str],
    default: str = DEFAULT_ENGINE,
    problem: Optional[str] = None,
) -> str:
    """Apply the selection rules to a request, a default, and the engine's state.

    Parameters
    ----------
    requested:
        Engine named explicitly by the user, or `None` for no preference.
    default:
        Engine to use when nothing was requested.
    problem:
        Reason the Rust engine cannot be loaded, or `None` when it can. It is
        consulted only when the Rust engine is the candidate.

    Returns
    -------
    str
        Identifier of the engine to activate.

    Raises
    ------
    EngineUnavailableError
        When the Rust engine was requested explicitly and cannot be loaded.

    Warns
    -----
    RuntimeWarning
        When the Rust engine is the default, cannot be loaded, and the prototype
        is used in its place.
    """
    candidate = requested if requested is not None else default
    if candidate != RUST_ENGINE or problem is None:
        return candidate

    # An explicit request is a statement of intent: answering it with a slower
    # engine would hide the misconfiguration the user needs to hear about.
    if requested is not None:
        raise EngineUnavailableError(
            f"{ENGINE_ENV_VAR}={RUST_ENGINE!r} was requested, but {problem}"
        )

    warnings.warn(
        f"The Rust engine is unavailable because {problem}; "
        f"falling back to the Python prototype. "
        f"Set {ENGINE_ENV_VAR}={PYTHON_ENGINE!r} to silence this warning.",
        RuntimeWarning,
        stacklevel=2,
    )
    return PYTHON_ENGINE


def resolve_engine() -> str:
    """Select the engine for this process from the environment.

    Returns
    -------
    str
        Identifier of the engine to activate.

    Raises
    ------
    ValueError
        When `NICOLE_ENGINE` holds an unknown name.
    EngineUnavailableError
        When the Rust engine was requested explicitly and cannot be loaded.
    """
    requested = requested_engine()

    # Probe the Rust engine only when it is the candidate, so that selecting
    # the prototype never depends on the state of the extension.
    candidate = requested if requested is not None else DEFAULT_ENGINE
    problem = rust_engine_problem() if candidate == RUST_ENGINE else None
    return select_engine(requested, DEFAULT_ENGINE, problem)
