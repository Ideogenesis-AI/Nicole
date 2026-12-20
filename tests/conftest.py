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


"""Pytest configuration shared by every Nicole test suite.

This module selects the engine a test run exercises and decides which tests
of the prototype suite are replayed on the Rust engine.

Engine selection
----------------
`pytest --engine NAME` runs the session on engine `NAME` (`python` or `rust`).
Without the option, the session follows `NICOLE_ENGINE` and then the library
default, exactly as user code would. The engine is fixed when `nicole` is first
imported, so this module must not import `nicole` at the top level: the option
has to reach the environment first.

Replay on the Rust engine
-------------------------
The suite under `tests/proto/` specifies the public behavior of the library.
When the session runs on the Rust engine,

- a test module of that suite is left out of collection unless it, or a
  directory containing it, is listed in `ENGINE_REPLAY_PATHS`. The engine does
  not cover that part of the API yet, so the module could not even import the
  names it tests.
- a test carrying the `proto_only` marker is skipped, because it drives
  prototype internals that have no counterpart in the public API, or relies on
  what only the prototype allows, such as a symmetry group defined in Python.

Every other test runs unchanged, which holds the engine to the prototype's
behavior.

Position sweeps
---------------
The generic contraction and decomposition tests sweep the positions of the
axes they act on. By default they run a selection that covers every role a
position plays in the coupling tree; `pytest --exhaustive` runs every choice
of axes instead.

Suites that need the compiled extension
---------------------------------------
`tests/align/` and `tests/engine/bindings/` exercise `nicole._engine` directly,
on any engine. Their modules call `require_rust_engine()` at import, which
skips them with the reason when the extension is unusable.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import List, Optional

import pytest

# Mirrors `nicole.config`, which cannot be imported here before the engine is
# chosen. `tests/dispatch/test_replay.py` checks that the two stay in agreement.
ENGINE_ENV_VAR = "NICOLE_ENGINE"
RUST_ENGINE = "rust"

# Marker for tests that exercise prototype internals or prototype-only capabilities,
# and the reason the Rust engine skips them for.
PROTO_ONLY_MARKER = "proto_only"
PROTO_ONLY_REASON = "needs the prototype: its internals or a capability only it has"

# Root of the prototype suite.
PROTO_SUITE = Path(__file__).resolve().parent / "proto"

# Paths of the prototype suite that the Rust engine passes, relative to its root
# and written with forward slashes: directories, whose every test module is
# replayed, and single test modules. Each port phase appends what it completes.
ENGINE_REPLAY_PATHS: tuple[str, ...] = (
    "symmetry",
    "primary/test_index.py",
    "primary/test_construction.py",
    "primary/test_identity.py",
    "primary/test_space.py",
    "support/test_types.py",
    "operations/test_arithmetic.py",
    "operations/test_capcup.py",
    "operations/test_contract.py",
    "operations/test_decomp.py",
    "operations/test_diag_inv.py",
    "operations/test_einsum.py",
    "operations/test_factorize.py",
    "operations/test_maneuver.py",
    "operations/test_oplus.py",
    "operations/test_reshape.py",
    "integration/test_consistency.py",
    "integration/test_integration.py",
    "integration/test_propagation.py",
    "integration/test_spectrum.py",
    "integration/test_unitarity.py",
    "integration/test_property.py",
    "operations/test_randsvd.py",
    "primary/test_blocks.py",
    "support/test_autograd.py",
    "support/test_device.py",
    "support/test_display.py",
    "support/test_helpers.py",
)

# Session-wide record of the active engine, filled in by `pytest_configure`.
_ENGINE_KEY = pytest.StashKey[str]()


def activate_engine(requested: Optional[str]) -> str:
    """Fix the engine for this session and report it.

    Parameters
    ----------
    requested:
        Engine named on the command line, or `None` to follow the environment.

    Returns
    -------
    str
        Identifier of the engine the session runs on.

    Raises
    ------
    pytest.UsageError
        When the requested engine is unknown or cannot be loaded, or when
        `nicole` was imported before the request could take effect.
    """
    if requested is not None:
        os.environ[ENGINE_ENV_VAR] = requested

    try:
        nicole = importlib.import_module("nicole")
    except (ValueError, ImportError) as exc:
        raise pytest.UsageError(f"cannot activate the Nicole engine: {exc}") from exc

    # A plugin or an earlier conftest may have imported `nicole` already, in
    # which case the selection above came too late to matter. Running the
    # session on a different engine than the one asked for would be silent
    # and misleading, so it is refused.
    active = nicole.get_engine()
    if requested is not None and active != requested.strip().lower():
        raise pytest.UsageError(
            f"--engine {requested} was requested, but nicole is already running on "
            f"the {active!r} engine; the engine is fixed at first import"
        )
    return active


def replay_skip_reason(
    path: Path,
    proto_only: bool,
    replay_paths: tuple[str, ...] = ENGINE_REPLAY_PATHS,
) -> Optional[str]:
    """Explain why a test is skipped when the session runs on the Rust engine.

    Parameters
    ----------
    path:
        File that defines the test.
    proto_only:
        Whether the test carries the `proto_only` marker.
    replay_paths:
        Paths of the prototype suite enabled for replay, relative to its root.

    Returns
    -------
    Optional[str]
        The skip reason, or `None` when the test runs on the Rust engine.
    """
    if proto_only:
        return PROTO_ONLY_REASON

    parts = _suite_parts(path)
    if parts is None:
        # Suites outside `tests/proto/` decide for themselves what they need.
        return None

    # A path is replayed when an enabled path is the path itself or one of its
    # ancestors. A file directly under the suite root is replayed only when it
    # is enabled by name.
    if any(parts[: len(enabled)] == enabled for enabled in _enabled_parts(replay_paths)):
        return None
    return "not covered by the Rust engine yet"


def replay_ignores(path: Path, replay_paths: tuple[str, ...] = ENGINE_REPLAY_PATHS) -> bool:
    """Decide whether a path is left out of collection on the Rust engine.

    Parameters
    ----------
    path:
        A path pytest is about to collect.
    replay_paths:
        Paths of the prototype suite enabled for replay, relative to its root.

    Returns
    -------
    bool
        `True` for a directory of the prototype suite that neither is enabled
        for replay nor leads to an enabled path, and for a test module there
        that is not replayed. `False` for anything else.
    """
    parts = _suite_parts(path)
    # The suite root itself must stay, or nothing below it would be visited.
    if not parts or replay_skip_reason(path, proto_only=False, replay_paths=replay_paths) is None:
        return False
    if path.is_dir():
        # A directory that leads to an enabled path stays, so the path is
        # reached.
        return not any(enabled[: len(parts)] == parts for enabled in _enabled_parts(replay_paths))
    # A test module that is not replayed would fail to import the names it
    # tests. Support files such as `tests/proto/__init__.py` stay in place.
    return path.name.startswith("test_") and path.suffix == ".py"


def _suite_parts(path: Path) -> Optional[tuple[str, ...]]:
    """The components of `path` below `tests/proto/`, or `None` outside that suite."""
    try:
        return path.resolve().relative_to(PROTO_SUITE).parts
    except ValueError:
        return None


def _enabled_parts(replay_paths: tuple[str, ...]) -> list[tuple[str, ...]]:
    """The components of each path enabled for replay."""
    return [PurePosixPath(enabled).parts for enabled in replay_paths]


def require_rust_engine() -> ModuleType:
    """Return the compiled engine, or skip the calling module when it is unusable.

    Call this at the top of a test module that exercises `nicole._engine`
    directly, in place of importing the extension.

    Returns
    -------
    ModuleType
        The `nicole._engine` module.

    Raises
    ------
    pytest.skip.Exception
        When the extension is not installed, fails to load, or was built
        against a different version of torch.
    """
    # Imported here because this module must not import `nicole` at the top
    # level; by the time a test module runs, the engine is long fixed.
    config = importlib.import_module("nicole.config")

    problem = config.rust_engine_problem()
    if problem is not None:
        pytest.skip(f"the Rust engine is unavailable: {problem}", allow_module_level=True)
    return importlib.import_module(config.ENGINE_MODULES[config.RUST_ENGINE])


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the `--engine` and `--exhaustive` command-line options."""
    parser.addoption(
        "--engine",
        action="store",
        default=None,
        metavar="NAME",
        help=(
            "Nicole engine to run the session on: 'python' for the prototype, "
            f"'rust' for the compiled engine. Defaults to ${ENGINE_ENV_VAR}, "
            "then to the library default."
        ),
    )
    parser.addoption(
        "--exhaustive",
        action="store_true",
        default=False,
        help=(
            "Run the axis-position sweeps of the generic contraction and "
            "decomposition tests over every choice of axes, in place of a "
            "representative selection. Much slower."
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    """Fix the engine before any test module imports `nicole`."""
    config.stash[_ENGINE_KEY] = activate_engine(config.getoption("engine"))


def pytest_report_header(config: pytest.Config) -> str:
    """Show the active engine, and what it replays, at the top of the session report."""
    engine = config.stash[_ENGINE_KEY]
    if engine != RUST_ENGINE:
        return f"nicole engine: {engine}"
    replayed = ", ".join(ENGINE_REPLAY_PATHS) or "nothing yet"
    return f"nicole engine: {engine} (replaying from tests/proto: {replayed})"


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> Optional[bool]:
    """Leave out the parts of the prototype suite the Rust engine cannot replay."""
    # Returning `None` instead of `False` leaves the decision to other plugins.
    if config.stash[_ENGINE_KEY] == RUST_ENGINE and replay_ignores(collection_path):
        return True
    return None


def pytest_collection_modifyitems(config: pytest.Config, items: List[pytest.Item]) -> None:
    """Skip the collected tests that cannot be replayed on the Rust engine."""
    if config.stash[_ENGINE_KEY] != RUST_ENGINE:
        return

    for item in items:
        proto_only = item.get_closest_marker(PROTO_ONLY_MARKER) is not None
        reason = replay_skip_reason(item.path, proto_only)
        if reason is not None:
            item.add_marker(pytest.mark.skip(reason=reason))
