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


"""Tests for the engine selection rules in `nicole.config`."""

import sys
import warnings
from importlib.machinery import ModuleSpec
from types import ModuleType

import pytest
import torch

from nicole import config
from nicole.config import (
    DEFAULT_ENGINE,
    ENGINE_ENV_VAR,
    ENGINE_MODULES,
    ENGINES,
    PYTHON_ENGINE,
    RUST_ENGINE,
    EngineUnavailableError,
    public_version,
    requested_engine,
    resolve_engine,
    rust_engine_problem,
    select_engine,
    torch_mismatch,
)

# A stand-in reason for the Rust engine being unloadable.
PROBLEM = "the extension is missing"


@pytest.fixture
def rust_engine_missing(monkeypatch):
    """Make the compiled extension unimportable, whether or not it is installed."""
    # A `None` entry in `sys.modules` is the import system's own marker for a
    # module that must not be found.
    monkeypatch.setitem(sys.modules, ENGINE_MODULES[RUST_ENGINE], None)


@pytest.fixture
def fake_extension(monkeypatch):
    """Install a stand-in for the compiled extension, built against a chosen torch.

    The fixture yields a function taking the torch version to record. The
    stand-in replaces the real extension for the duration of the test, so the
    outcome does not depend on whether, or how, the real one was built.
    """
    name = ENGINE_MODULES[RUST_ENGINE]

    def install(torch_version: str) -> ModuleType:
        module = ModuleType(name)
        # `find_spec` answers for a module in `sys.modules` from its spec.
        module.__spec__ = ModuleSpec(name, loader=None)
        module.TORCH_VERSION = torch_version  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, name, module)
        return module

    return install


@pytest.fixture
def rust_engine_present(monkeypatch):
    """Make the Rust engine look loadable, whether or not it is installed."""
    monkeypatch.setattr(config, "rust_engine_problem", lambda: None)


# =======================================================
#                        constants
# =======================================================

def test_engines_are_python_and_rust():
    """The two engine identifiers are the documented ones."""
    assert ENGINES == ("python", "rust")
    assert PYTHON_ENGINE == "python"
    assert RUST_ENGINE == "rust"


def test_every_engine_names_its_module():
    """Each engine maps to exactly one implementing module."""
    assert set(ENGINE_MODULES) == set(ENGINES)
    assert ENGINE_MODULES[PYTHON_ENGINE] == "nicole.proto"
    assert ENGINE_MODULES[RUST_ENGINE] == "nicole._engine"


def test_default_engine_is_known():
    """The default is one of the selectable engines."""
    assert DEFAULT_ENGINE in ENGINES


def test_engine_unavailable_error_is_an_import_error():
    """Callers that guard imports with `ImportError` also catch a missing engine."""
    assert issubclass(EngineUnavailableError, ImportError)


# =======================================================
#                     requested_engine
# =======================================================

def test_requested_engine_unset():
    """No variable means no preference."""
    assert requested_engine({}) is None


@pytest.mark.parametrize("value", ["", " ", "\t\n"])
def test_requested_engine_blank_counts_as_unset(value):
    """An empty or whitespace-only value means no preference."""
    assert requested_engine({ENGINE_ENV_VAR: value}) is None


@pytest.mark.parametrize("engine", ENGINES)
def test_requested_engine_accepts_each_engine(engine):
    """Every engine identifier is accepted verbatim."""
    assert requested_engine({ENGINE_ENV_VAR: engine}) == engine


@pytest.mark.parametrize(
    "value, expected",
    [
        ("PYTHON", PYTHON_ENGINE),
        ("Rust", RUST_ENGINE),
        ("  rust  ", RUST_ENGINE),
        ("\tPython\n", PYTHON_ENGINE),
    ],
)
def test_requested_engine_normalizes_case_and_whitespace(value, expected):
    """Letter case and surrounding whitespace are ignored."""
    assert requested_engine({ENGINE_ENV_VAR: value}) == expected


@pytest.mark.parametrize("value", ["c++", "pytorch", "rust engine", "0"])
def test_requested_engine_rejects_unknown_names(value):
    """An unknown name raises, quoting the value and listing the valid ones."""
    with pytest.raises(ValueError) as excinfo:
        requested_engine({ENGINE_ENV_VAR: value})

    message = str(excinfo.value)
    assert f"{ENGINE_ENV_VAR}={value!r}" in message
    assert "'python'" in message
    assert "'rust'" in message


def test_requested_engine_reports_the_value_as_written():
    """The error quotes the raw value, before normalization."""
    with pytest.raises(ValueError, match=r"NICOLE_ENGINE='  Fortran '"):
        requested_engine({ENGINE_ENV_VAR: "  Fortran "})


def test_requested_engine_reads_the_process_environment(monkeypatch):
    """Without an explicit mapping, `os.environ` is consulted."""
    monkeypatch.setenv(ENGINE_ENV_VAR, RUST_ENGINE)
    assert requested_engine() == RUST_ENGINE

    monkeypatch.delenv(ENGINE_ENV_VAR)
    assert requested_engine() is None


# =======================================================
#                      public_version
# =======================================================

@pytest.mark.parametrize(
    "version, expected",
    [
        ("2.15.0", "2.15.0"),
        ("2.15.0+cpu", "2.15.0"),
        ("2.15.0+cu129", "2.15.0"),
        ("2.16.0a0+git1a2b3c4", "2.16.0a0"),
        ("  2.15.0\n", "2.15.0"),
        ("2.15.0+local+more", "2.15.0"),
    ],
)
def test_public_version_drops_the_local_segment(version, expected):
    """Everything from the first `+` on is removed, along with outer whitespace."""
    assert public_version(version) == expected


def test_public_version_accepts_the_torch_version_object():
    """`torch.__version__` is a `str` subclass and is handled like one."""
    assert public_version(torch.__version__) == str(torch.__version__).split("+")[0]


# =======================================================
#                      torch_mismatch
# =======================================================

@pytest.mark.parametrize(
    "built, installed",
    [
        ("2.15.0", "2.15.0"),
        ("2.15.0", "2.15.0+cu129"),
        ("2.15.0+cpu", "2.15.0+cu129"),
    ],
)
def test_torch_mismatch_accepts_the_same_public_version(built, installed):
    """Versions that differ at most in the local segment are compatible."""
    assert torch_mismatch(built, installed) is None


@pytest.mark.parametrize(
    "built, installed",
    [
        ("2.15.0", "2.15.1"),
        ("2.15.0", "2.14.0"),
        ("2.15.0", "3.15.0"),
        ("2.15.0", "2.15.0a0+git1a2b3c4"),
    ],
)
def test_torch_mismatch_rejects_any_other_version(built, installed):
    """A difference in any public component, even the patch level, is a mismatch."""
    assert torch_mismatch(built, installed) is not None


def test_torch_mismatch_names_both_versions_without_local_segments():
    """The reason quotes the two public versions and the extension."""
    problem = torch_mismatch("2.15.0+cpu", "2.11.0+cu129")
    assert problem == (
        "the compiled extension `nicole._engine` was built against torch 2.15.0, "
        "but torch 2.11.0 is installed"
    )


# =======================================================
#                   rust_engine_problem
# =======================================================

def test_rust_engine_problem_names_the_missing_extension(rust_engine_missing):
    """A missing extension is reported by its module path."""
    problem = rust_engine_problem()
    assert problem is not None
    assert "nicole._engine" in problem
    assert "not installed" in problem


def test_rust_engine_problem_probes_the_rust_module(monkeypatch):
    """The probe looks for the module registered for the Rust engine."""
    probed = []

    def find_spec(name):
        probed.append(name)

    monkeypatch.setattr(config.importlib.util, "find_spec", find_spec)
    rust_engine_problem()
    assert probed == [ENGINE_MODULES[RUST_ENGINE]]


def test_rust_engine_problem_does_not_load_a_missing_extension(monkeypatch, rust_engine_missing):
    """Nothing is imported when the extension cannot be located."""

    def fail(name):
        raise AssertionError(f"{name} must not be imported")

    monkeypatch.setattr(config.importlib, "import_module", fail)
    assert rust_engine_problem() is not None


def test_rust_engine_problem_is_none_for_a_matching_build(fake_extension):
    """An extension built against the installed torch is loadable."""
    fake_extension(public_version(torch.__version__))
    assert rust_engine_problem() is None


def test_rust_engine_problem_compares_with_the_installed_torch(fake_extension):
    """An extension built against another torch is reported with both versions."""
    fake_extension("0.0.0")
    problem = rust_engine_problem()
    assert problem is not None
    assert "built against torch 0.0.0" in problem
    assert f"torch {public_version(torch.__version__)} is installed" in problem


def test_rust_engine_problem_reports_a_failed_load(monkeypatch, fake_extension):
    """An extension that is found but cannot be imported is reported with the cause."""
    fake_extension(public_version(torch.__version__))

    def fail(name):
        raise ImportError("symbol not found in flat namespace")

    monkeypatch.setattr(config.importlib, "import_module", fail)
    problem = rust_engine_problem()
    assert problem == (
        "the compiled extension `nicole._engine` failed to load "
        "(symbol not found in flat namespace)"
    )


# =======================================================
#                      select_engine
# =======================================================

@pytest.mark.parametrize("problem", [None, PROBLEM])
def test_select_engine_honors_an_explicit_python_request(problem):
    """The prototype is selectable whatever the state of the Rust engine."""
    assert select_engine(PYTHON_ENGINE, default=RUST_ENGINE, problem=problem) == PYTHON_ENGINE


def test_select_engine_honors_an_explicit_rust_request():
    """A loadable Rust engine is selected on request, over a Python default."""
    assert select_engine(RUST_ENGINE, default=PYTHON_ENGINE, problem=None) == RUST_ENGINE


@pytest.mark.parametrize("default", ENGINES)
def test_select_engine_uses_the_default_without_a_request(default):
    """With no request and no problem, the default applies."""
    assert select_engine(None, default=default, problem=None) == default


def test_select_engine_default_argument_is_the_library_default():
    """Omitting `default` falls back to `DEFAULT_ENGINE`."""
    assert select_engine(None) == DEFAULT_ENGINE


def test_select_engine_ignores_the_problem_for_a_python_default():
    """A broken Rust engine is irrelevant when the prototype is the default."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert select_engine(None, default=PYTHON_ENGINE, problem=PROBLEM) == PYTHON_ENGINE


@pytest.mark.parametrize("default", ENGINES)
def test_select_engine_raises_for_an_unavailable_explicit_request(default):
    """An explicit request for an unloadable Rust engine is an error."""
    with pytest.raises(EngineUnavailableError) as excinfo:
        select_engine(RUST_ENGINE, default=default, problem=PROBLEM)

    message = str(excinfo.value)
    assert "NICOLE_ENGINE='rust'" in message
    assert PROBLEM in message


def test_select_engine_falls_back_from_an_unavailable_default():
    """An unloadable Rust default is downgraded to the prototype, with a warning."""
    with pytest.warns(RuntimeWarning) as record:
        engine = select_engine(None, default=RUST_ENGINE, problem=PROBLEM)

    assert engine == PYTHON_ENGINE
    assert len(record) == 1
    message = str(record[0].message)
    assert PROBLEM in message
    assert "falling back to the Python prototype" in message
    # The warning tells the user how to make it go away.
    assert "NICOLE_ENGINE='python'" in message


def test_select_engine_does_not_warn_when_the_default_is_loadable():
    """A loadable Rust default is selected silently."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert select_engine(None, default=RUST_ENGINE, problem=None) == RUST_ENGINE


# =======================================================
#                      resolve_engine
# =======================================================

def test_resolve_engine_follows_the_default(monkeypatch, rust_engine_present):
    """Without a request, the library default is resolved."""
    monkeypatch.delenv(ENGINE_ENV_VAR, raising=False)
    assert resolve_engine() == DEFAULT_ENGINE


@pytest.mark.parametrize("engine", ENGINES)
def test_resolve_engine_follows_the_environment(monkeypatch, rust_engine_present, engine):
    """A loadable engine named in the environment is resolved."""
    monkeypatch.setenv(ENGINE_ENV_VAR, engine)
    assert resolve_engine() == engine


def test_resolve_engine_rejects_unknown_names(monkeypatch):
    """An unknown name in the environment propagates as `ValueError`."""
    monkeypatch.setenv(ENGINE_ENV_VAR, "julia")
    with pytest.raises(ValueError, match="not a known engine"):
        resolve_engine()


def test_resolve_engine_raises_for_a_missing_rust_engine(monkeypatch, rust_engine_missing):
    """Requesting the Rust engine without the extension is an error."""
    monkeypatch.setenv(ENGINE_ENV_VAR, RUST_ENGINE)
    with pytest.raises(EngineUnavailableError, match="not installed"):
        resolve_engine()


def test_resolve_engine_falls_back_when_the_default_is_missing(monkeypatch, rust_engine_missing):
    """A Rust default without the extension resolves to the prototype, with a warning."""
    monkeypatch.delenv(ENGINE_ENV_VAR, raising=False)
    monkeypatch.setattr(config, "DEFAULT_ENGINE", RUST_ENGINE)

    with pytest.warns(RuntimeWarning, match="falling back to the Python prototype"):
        assert resolve_engine() == PYTHON_ENGINE


def test_resolve_engine_selects_a_loadable_rust_default(monkeypatch, rust_engine_present):
    """A Rust default with a loadable extension resolves to the Rust engine."""
    monkeypatch.delenv(ENGINE_ENV_VAR, raising=False)
    monkeypatch.setattr(config, "DEFAULT_ENGINE", RUST_ENGINE)
    assert resolve_engine() == RUST_ENGINE


def test_resolve_engine_does_not_probe_rust_for_the_prototype(monkeypatch):
    """Selecting the prototype never touches the extension."""

    def fail():
        raise AssertionError("the Rust engine must not be probed")

    monkeypatch.setattr(config, "rust_engine_problem", fail)
    monkeypatch.setenv(ENGINE_ENV_VAR, PYTHON_ENGINE)
    assert resolve_engine() == PYTHON_ENGINE


def test_resolve_engine_raises_for_a_torch_mismatch(monkeypatch, fake_extension):
    """Requesting a Rust engine built against another torch is an error."""
    fake_extension("0.0.0")
    monkeypatch.setenv(ENGINE_ENV_VAR, RUST_ENGINE)
    with pytest.raises(EngineUnavailableError, match="built against torch 0.0.0"):
        resolve_engine()


def test_resolve_engine_falls_back_on_a_torch_mismatch(monkeypatch, fake_extension):
    """A Rust default built against another torch resolves to the prototype."""
    fake_extension("0.0.0")
    monkeypatch.delenv(ENGINE_ENV_VAR, raising=False)
    monkeypatch.setattr(config, "DEFAULT_ENGINE", RUST_ENGINE)

    with pytest.warns(RuntimeWarning, match="built against torch 0.0.0"):
        assert resolve_engine() == PYTHON_ENGINE
