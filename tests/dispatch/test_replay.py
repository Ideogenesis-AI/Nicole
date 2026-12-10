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

from pathlib import Path

import pytest

import nicole
from nicole import config

from .. import conftest
from ..conftest import (
    ENGINE_REPLAY_DIRS,
    PROTO_ONLY_MARKER,
    PROTO_SUITE,
    activate_engine,
    replay_skip_reason,
)

TESTS_ROOT = Path(conftest.__file__).resolve().parent


@pytest.fixture
def restore_engine_variable(monkeypatch):
    """Restore `NICOLE_ENGINE` after a test that lets `activate_engine` set it."""
    # Registering the current state with monkeypatch is enough: it puts the
    # variable back, or removes it, when the test ends.
    monkeypatch.setenv(config.ENGINE_ENV_VAR, "placeholder")
    monkeypatch.delenv(config.ENGINE_ENV_VAR)


# Agreement with the library


def test_conftest_constants_mirror_the_library():
    """The names conftest cannot import from `nicole.config` match it."""
    assert conftest.ENGINE_ENV_VAR == config.ENGINE_ENV_VAR
    assert conftest.RUST_ENGINE == config.RUST_ENGINE


def test_proto_suite_points_at_the_prototype_tests():
    """The replay rules are anchored at `tests/proto/`."""
    assert PROTO_SUITE == TESTS_ROOT / "proto"
    assert PROTO_SUITE.is_dir()


def test_replay_directories_exist():
    """Every directory enabled for replay is a directory of the prototype suite."""
    for directory in ENGINE_REPLAY_DIRS:
        assert (PROTO_SUITE / directory).is_dir(), directory


def test_proto_only_marker_is_registered(pytestconfig):
    """The marker is declared, so a misspelling cannot pass unnoticed."""
    registered = [line.split(":")[0].strip() for line in pytestconfig.getini("markers")]
    assert PROTO_ONLY_MARKER in registered


# activate_engine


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


# replay_skip_reason


def test_proto_only_tests_are_skipped_everywhere():
    """The marker wins, even inside a directory enabled for replay."""
    path = PROTO_SUITE / "symmetry" / "test_delegate.py"
    reason = replay_skip_reason(path, proto_only=True, replay_dirs=("symmetry",))
    assert reason == "exercises prototype internals"


def test_proto_only_tests_outside_the_prototype_suite_are_skipped():
    """The marker applies to any suite, not only `tests/proto/`."""
    path = TESTS_ROOT / "dispatch" / "test_namespace.py"
    assert replay_skip_reason(path, proto_only=True) == "exercises prototype internals"


def test_enabled_directory_is_replayed():
    """An unmarked test in an enabled directory runs."""
    path = PROTO_SUITE / "symmetry" / "test_group_elem.py"
    assert replay_skip_reason(path, proto_only=False, replay_dirs=("symmetry",)) is None


def test_directory_not_enabled_is_skipped():
    """An unmarked test in a directory the engine does not cover is skipped."""
    path = PROTO_SUITE / "operations" / "test_contract.py"
    reason = replay_skip_reason(path, proto_only=False, replay_dirs=("symmetry",))
    assert reason == "not covered by the Rust engine yet"


def test_nested_file_follows_its_top_level_directory():
    """Only the first directory below `tests/proto/` decides."""
    path = PROTO_SUITE / "symmetry" / "nested" / "test_deep.py"
    assert replay_skip_reason(path, proto_only=False, replay_dirs=("symmetry",)) is None
    assert replay_skip_reason(path, proto_only=False, replay_dirs=("nested",)) is not None


def test_file_at_the_suite_root_is_skipped():
    """A file directly under `tests/proto/` belongs to no directory to enable."""
    path = PROTO_SUITE / "test_loose.py"
    reason = replay_skip_reason(path, proto_only=False, replay_dirs=("symmetry",))
    assert reason == "not covered by the Rust engine yet"


def test_other_suites_are_never_skipped_by_directory():
    """Suites outside `tests/proto/` are not subject to the replay list."""
    path = TESTS_ROOT / "dispatch" / "test_config.py"
    assert replay_skip_reason(path, proto_only=False, replay_dirs=()) is None


def test_relative_paths_are_resolved():
    """A path relative to the working directory is classified like an absolute one."""
    absolute = PROTO_SUITE / "symmetry" / "test_group_elem.py"
    relative = Path(conftest.os.path.relpath(absolute))
    assert replay_skip_reason(relative, proto_only=False, replay_dirs=()) is not None


def test_default_replay_list_is_the_module_constant():
    """Omitting `replay_dirs` applies `ENGINE_REPLAY_DIRS`."""
    path = PROTO_SUITE / "symmetry" / "test_group_elem.py"
    expected = None if "symmetry" in ENGINE_REPLAY_DIRS else "not covered by the Rust engine yet"
    assert replay_skip_reason(path, proto_only=False) == expected
