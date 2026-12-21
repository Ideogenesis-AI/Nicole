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


"""Tests for the session rules in `tests/conftest.py`."""

import sys
from importlib.machinery import ModuleSpec
from pathlib import Path, PurePosixPath
from types import ModuleType, SimpleNamespace

import pytest

import nicole
from nicole import config

from .. import conftest
from ..conftest import (
    ENGINE_REPLAY_PATHS,
    PROTO_ONLY_MARKER,
    PROTO_ONLY_REASON,
    PROTO_SUITE,
    activate_engine,
    replay_ignores,
    replay_skip_reason,
    require_rust_engine,
)

TESTS_ROOT = Path(conftest.__file__).resolve().parent

# Top-level directories of the prototype suite, as they exist on disk.
PROTO_DIRECTORIES = sorted(
    entry.name
    for entry in PROTO_SUITE.iterdir()
    if entry.is_dir() and not entry.name.startswith(("_", "."))
)


def session_on(engine: str) -> SimpleNamespace:
    """Build a stand-in for the pytest configuration of a session on `engine`."""
    # The hooks under test read the active engine from the stash and nothing else.
    return SimpleNamespace(stash={conftest._ENGINE_KEY: engine})


@pytest.fixture
def restore_engine_variable(monkeypatch):
    """Restore `NICOLE_ENGINE` after a test that lets `activate_engine` set it."""
    # Registering the current state with monkeypatch is enough: it puts the
    # variable back, or removes it, when the test ends.
    monkeypatch.setenv(config.ENGINE_ENV_VAR, "placeholder")
    monkeypatch.delenv(config.ENGINE_ENV_VAR)


# =======================================================
#                agreement with the library
# =======================================================

def test_conftest_constants_mirror_the_library():
    """The names conftest cannot import from `nicole.config` match it."""
    assert conftest.ENGINE_ENV_VAR == config.ENGINE_ENV_VAR
    assert conftest.RUST_ENGINE == config.RUST_ENGINE


def test_proto_suite_points_at_the_prototype_tests():
    """The replay rules are anchored at `tests/proto/`."""
    assert PROTO_SUITE == TESTS_ROOT / "proto"
    assert PROTO_SUITE.is_dir()


def test_replay_paths_exist():
    """Every path enabled for replay is a directory or a test module of the prototype suite."""
    for enabled in ENGINE_REPLAY_PATHS:
        path = PROTO_SUITE / enabled
        is_module = path.is_file() and path.name.startswith("test_") and path.suffix == ".py"
        assert path.is_dir() or is_module, enabled


def test_proto_only_marker_is_registered(pytestconfig):
    """The marker is declared, so a misspelling cannot pass unnoticed."""
    registered = [line.split(":")[0].strip() for line in pytestconfig.getini("markers")]
    assert PROTO_ONLY_MARKER in registered


# =======================================================
#                     activate_engine
# =======================================================

def test_activate_engine_without_a_request_reports_the_active_engine():
    """With no request, the session follows whatever `nicole` selected."""
    assert activate_engine(None) == nicole.get_engine()


def test_activate_engine_without_a_request_leaves_the_environment_alone(monkeypatch):
    """With no request, `NICOLE_ENGINE` is neither set nor changed."""
    monkeypatch.delenv(config.ENGINE_ENV_VAR, raising=False)
    activate_engine(None)
    assert config.ENGINE_ENV_VAR not in conftest.os.environ


def test_activate_engine_accepts_the_active_engine(restore_engine_variable):
    """Requesting the engine that is already active succeeds."""
    active = nicole.get_engine()
    assert activate_engine(active) == active


def test_activate_engine_exports_the_request(restore_engine_variable):
    """The request is written to the environment, where child processes see it."""
    active = nicole.get_engine()
    activate_engine(active)
    assert conftest.os.environ[config.ENGINE_ENV_VAR] == active


def test_activate_engine_normalizes_the_request(restore_engine_variable):
    """The request is compared after the normalization `nicole.config` applies."""
    active = nicole.get_engine()
    assert activate_engine(f"  {active.upper()} ") == active


def test_activate_engine_refuses_a_late_request(restore_engine_variable):
    """A request for another engine after `nicole` is imported is a usage error."""
    active = nicole.get_engine()
    other = next(engine for engine in config.ENGINES if engine != active)

    with pytest.raises(pytest.UsageError) as excinfo:
        activate_engine(other)

    message = str(excinfo.value)
    assert f"--engine {other}" in message
    assert f"already running on the {active!r} engine" in message


def test_activate_engine_reports_import_failures_as_usage_errors(
    monkeypatch, restore_engine_variable
):
    """A failing `import nicole` surfaces as a usage error that keeps the cause."""
    cause = ValueError("NICOLE_ENGINE='fortran' is not a known engine")

    # Make the import fail the way an unknown engine name would.
    monkeypatch.setattr(conftest.importlib, "import_module", _raiser(cause))

    with pytest.raises(pytest.UsageError, match="not a known engine") as excinfo:
        activate_engine("fortran")
    assert excinfo.value.__cause__ is cause


def _raiser(exc: Exception):
    """Build a stand-in for `importlib.import_module` that raises `exc`."""

    def import_module(name: str):
        raise exc

    return import_module


# =======================================================
#                    replay_skip_reason
# =======================================================

def test_proto_only_tests_are_skipped_everywhere():
    """The marker wins, even inside a directory enabled for replay."""
    path = PROTO_SUITE / "symmetry" / "test_delegate.py"
    reason = replay_skip_reason(path, proto_only=True, replay_paths=("symmetry",))
    assert reason == PROTO_ONLY_REASON


def test_proto_only_tests_outside_the_prototype_suite_are_skipped():
    """The marker applies to any suite, not only `tests/proto/`."""
    path = TESTS_ROOT / "dispatch" / "test_namespace.py"
    assert replay_skip_reason(path, proto_only=True) == PROTO_ONLY_REASON


def test_enabled_directory_is_replayed():
    """An unmarked test in an enabled directory runs."""
    path = PROTO_SUITE / "symmetry" / "test_group_elem.py"
    assert replay_skip_reason(path, proto_only=False, replay_paths=("symmetry",)) is None


def test_directory_not_enabled_is_skipped():
    """An unmarked test in a directory the engine does not cover is skipped."""
    path = PROTO_SUITE / "operations" / "test_contract.py"
    reason = replay_skip_reason(path, proto_only=False, replay_paths=("symmetry",))
    assert reason == "not covered by the Rust engine yet"


def test_enabled_module_is_replayed_alone():
    """An enabled module runs, and the other modules of its directory are skipped."""
    enabled = ("primary/test_index.py",)
    module = PROTO_SUITE / "primary" / "test_index.py"
    sibling = PROTO_SUITE / "primary" / "test_blocks.py"
    assert replay_skip_reason(module, proto_only=False, replay_paths=enabled) is None
    assert replay_skip_reason(sibling, proto_only=False, replay_paths=enabled) is not None
    assert replay_skip_reason(module.parent, proto_only=False, replay_paths=enabled) is not None


def test_enabled_paths_are_matched_from_the_suite_root():
    """A nested path is enabled by its full path, not by its own name."""
    path = PROTO_SUITE / "symmetry" / "nested" / "test_deep.py"
    assert replay_skip_reason(path, proto_only=False, replay_paths=("symmetry",)) is None
    assert replay_skip_reason(path, proto_only=False, replay_paths=("symmetry/nested",)) is None
    assert replay_skip_reason(path, proto_only=False, replay_paths=("nested",)) is not None


def test_enabled_paths_are_matched_by_whole_components():
    """A path enables what lies below it, not what merely shares its prefix."""
    path = PROTO_SUITE / "symmetry_extra" / "test_more.py"
    assert replay_skip_reason(path, proto_only=False, replay_paths=("symmetry",)) is not None


def test_top_level_directory_follows_the_replay_list():
    """A directory of the suite is classified by its own path."""
    path = PROTO_SUITE / "symmetry"
    assert replay_skip_reason(path, proto_only=False, replay_paths=("symmetry",)) is None
    assert replay_skip_reason(path, proto_only=False, replay_paths=("primary",)) is not None


def test_file_at_the_suite_root_is_skipped_unless_enabled():
    """A file directly under `tests/proto/` is replayed only when enabled by name."""
    path = PROTO_SUITE / "test_loose.py"
    reason = replay_skip_reason(path, proto_only=False, replay_paths=("symmetry",))
    assert reason == "not covered by the Rust engine yet"
    assert replay_skip_reason(path, proto_only=False, replay_paths=("test_loose.py",)) is None


def test_other_suites_are_never_skipped_by_path():
    """Suites outside `tests/proto/` are not subject to the replay list."""
    path = TESTS_ROOT / "dispatch" / "test_config.py"
    assert replay_skip_reason(path, proto_only=False, replay_paths=()) is None


def test_relative_paths_are_resolved():
    """A path relative to the working directory is classified like an absolute one."""
    absolute = PROTO_SUITE / "symmetry" / "test_group_elem.py"
    relative = Path(conftest.os.path.relpath(absolute))
    assert replay_skip_reason(relative, proto_only=False, replay_paths=()) is not None
    assert replay_skip_reason(relative, proto_only=False, replay_paths=("symmetry",)) is None


def test_default_replay_list_is_the_module_constant():
    """Omitting `replay_paths` applies `ENGINE_REPLAY_PATHS`."""
    path = PROTO_SUITE / "symmetry" / "test_group_elem.py"
    expected = None if "symmetry" in ENGINE_REPLAY_PATHS else "not covered by the Rust engine yet"
    assert replay_skip_reason(path, proto_only=False) == expected


# =======================================================
#                      replay_ignores
# =======================================================

def leads_to_a_replayed_path(directory: str) -> bool:
    """Whether a top-level directory is enabled, or contains an enabled path."""
    return any(PurePosixPath(enabled).parts[0] == directory for enabled in ENGINE_REPLAY_PATHS)


def test_prototype_suite_has_directories_to_classify():
    """The cases below have real directories to work with."""
    assert {"primary", "operations", "symmetry", "support", "integration"} <= set(PROTO_DIRECTORIES)


@pytest.mark.parametrize("directory", PROTO_DIRECTORIES)
def test_directory_not_enabled_is_ignored(directory):
    """A directory of the prototype suite outside the replay list is not collected."""
    assert replay_ignores(PROTO_SUITE / directory, replay_paths=())


@pytest.mark.parametrize("directory", PROTO_DIRECTORIES)
def test_enabled_directory_is_collected(directory):
    """A directory on the replay list is collected."""
    assert not replay_ignores(PROTO_SUITE / directory, replay_paths=(directory,))


def test_directory_leading_to_an_enabled_module_is_collected():
    """A directory is visited when an enabled module lies below it."""
    assert not replay_ignores(PROTO_SUITE / "primary", replay_paths=("primary/test_index.py",))
    assert replay_ignores(PROTO_SUITE / "operations", replay_paths=("primary/test_index.py",))


def test_test_module_not_replayed_is_ignored():
    """A test module outside the replay list is not collected, so it is never imported."""
    enabled = ("primary/test_index.py",)
    assert replay_ignores(PROTO_SUITE / "primary" / "test_blocks.py", replay_paths=enabled)
    assert not replay_ignores(PROTO_SUITE / "primary" / "test_index.py", replay_paths=enabled)


def test_test_module_in_an_enabled_directory_is_collected():
    """Every test module of an enabled directory is collected."""
    path = PROTO_SUITE / "symmetry" / "test_group_elem.py"
    assert not replay_ignores(path, replay_paths=("symmetry",))
    assert replay_ignores(path, replay_paths=())


def test_support_files_are_never_ignored():
    """Files that are not test modules stay in place, enabled or not."""
    assert not replay_ignores(PROTO_SUITE / "__init__.py", replay_paths=())
    assert not replay_ignores(PROTO_SUITE / "utils.py", replay_paths=())
    assert not replay_ignores(PROTO_SUITE / "primary" / "__init__.py", replay_paths=())


def test_suite_root_is_never_ignored():
    """The root of the prototype suite stays, so enabled paths are reached."""
    assert not replay_ignores(PROTO_SUITE, replay_paths=())


def test_paths_of_other_suites_are_never_ignored():
    """Suites outside `tests/proto/` are collected on any engine."""
    assert not replay_ignores(TESTS_ROOT / "dispatch", replay_paths=())
    assert not replay_ignores(TESTS_ROOT / "dispatch" / "test_replay.py", replay_paths=())
    assert not replay_ignores(TESTS_ROOT, replay_paths=())


def test_default_ignore_list_is_the_module_constant():
    """Omitting `replay_paths` applies `ENGINE_REPLAY_PATHS`."""
    for directory in PROTO_DIRECTORIES:
        expected = not leads_to_a_replayed_path(directory)
        assert replay_ignores(PROTO_SUITE / directory) == expected, directory


# =======================================================
#                     collection hooks
# =======================================================

@pytest.mark.parametrize("directory", PROTO_DIRECTORIES)
def test_prototype_session_collects_every_directory(directory):
    """On the prototype, the hook leaves every directory to pytest."""
    session = session_on(config.PYTHON_ENGINE)
    assert conftest.pytest_ignore_collect(PROTO_SUITE / directory, session) is None


@pytest.mark.parametrize("directory", PROTO_DIRECTORIES)
def test_rust_session_ignores_what_the_engine_cannot_replay(directory):
    """On the Rust engine, the hook ignores exactly the directories that lead to no replay."""
    session = session_on(config.RUST_ENGINE)
    expected = None if leads_to_a_replayed_path(directory) else True
    assert conftest.pytest_ignore_collect(PROTO_SUITE / directory, session) is expected


def test_rust_session_collects_other_suites():
    """On the Rust engine, the hook has no opinion on suites outside `tests/proto/`."""
    session = session_on(config.RUST_ENGINE)
    assert conftest.pytest_ignore_collect(TESTS_ROOT / "dispatch", session) is None


# =======================================================
#                      report header
# =======================================================

def test_header_names_the_prototype_engine():
    """A prototype session is announced by its engine alone."""
    header = conftest.pytest_report_header(session_on(config.PYTHON_ENGINE))
    assert header == "nicole engine: python"


def test_header_lists_what_a_rust_session_replays():
    """A Rust session also announces the paths it replays."""
    header = conftest.pytest_report_header(session_on(config.RUST_ENGINE))
    replayed = ", ".join(ENGINE_REPLAY_PATHS) or "nothing yet"
    assert header == f"nicole engine: rust (replaying from tests/proto: {replayed})"


# =======================================================
#                   require_rust_engine
# =======================================================

def test_require_rust_engine_returns_a_usable_extension(monkeypatch):
    """With nothing wrong, the extension module itself is returned."""
    name = config.ENGINE_MODULES[config.RUST_ENGINE]
    extension = ModuleType(name)
    extension.__spec__ = ModuleSpec(name, loader=None)

    monkeypatch.setitem(sys.modules, name, extension)
    monkeypatch.setattr(config, "rust_engine_problem", lambda: None)

    assert require_rust_engine() is extension


def test_require_rust_engine_skips_with_the_reason(monkeypatch):
    """An unusable extension skips the caller and says why."""
    monkeypatch.setattr(config, "rust_engine_problem", lambda: "it was never built")

    with pytest.raises(pytest.skip.Exception) as excinfo:
        require_rust_engine()

    assert str(excinfo.value) == "the Rust engine is unavailable: it was never built"
    # Without this flag pytest would reject a skip raised while importing a module.
    assert excinfo.value.allow_module_level
