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


"""Tests for the namespace the dispatcher republishes under `nicole`."""

import importlib
import pkgutil
import sys
from importlib.metadata import version
from types import ModuleType

import pytest

import nicole
import nicole.proto
from nicole import config

# Module implementing the engine this session runs on.
ACTIVE_MODULE = importlib.import_module(config.ENGINE_MODULES[nicole.get_engine()])

# Names the dispatcher defines itself instead of taking them from an engine.
DISPATCHER_NAMES = {"get_engine"}

# Public names the engines are responsible for, and the split of them into what
# the active engine provides and what it lacks. The prototype provides all of
# them; the Rust engine lacks only what has not been ported from it yet.
PUBLIC_NAMES = sorted(set(nicole.__all__) - DISPATCHER_NAMES)
PROVIDED_NAMES = [name for name in PUBLIC_NAMES if hasattr(ACTIVE_MODULE, name)]
MISSING_NAMES = [name for name in PUBLIC_NAMES if not hasattr(ACTIVE_MODULE, name)]

# Names inside the `nicole` package that belong to the dispatcher, and that no
# engine submodule may therefore claim.
RESERVED_SUBMODULES = {"config", "proto", "_engine"}

# Every module of the prototype, as a path relative to `nicole.proto`.
PROTO_SUBMODULES = sorted(
    info.name.removeprefix("nicole.proto.")
    for info in pkgutil.walk_packages(nicole.proto.__path__, "nicole.proto.")
)

# Public functions that share a name with the submodule defining them.
SHADOWED_SUBMODULES = sorted(
    set(nicole.__all__) & {name for name in PROTO_SUBMODULES if "." not in name}
)

needs_prototype = pytest.mark.skipif(
    nicole.get_engine() != config.PYTHON_ENGINE,
    reason="compares the public namespace with the prototype, which is not the active engine",
)

needs_complete_engine = pytest.mark.skipif(
    bool(MISSING_NAMES),
    reason="the active engine does not provide the whole public API yet",
)


# =======================================================
#                      engine report
# =======================================================

def test_get_engine_reports_a_known_engine():
    """The active engine is one of the selectable engines."""
    assert nicole.get_engine() in config.ENGINES


def test_get_engine_is_stable():
    """Repeated queries agree: the engine never changes within a process."""
    assert nicole.get_engine() == nicole.get_engine()


def test_get_engine_ignores_later_environment_changes(monkeypatch):
    """Changing `NICOLE_ENGINE` after import has no effect."""
    active = nicole.get_engine()
    other = next(engine for engine in config.ENGINES if engine != active)

    monkeypatch.setenv(config.ENGINE_ENV_VAR, other)
    assert nicole.get_engine() == active


def test_version_matches_the_installed_distribution():
    """`__version__` is read from the package metadata."""
    assert nicole.__version__ == version("nicole")


# =======================================================
#                       public names
# =======================================================

def test_all_has_no_duplicates():
    """Each public name is listed once."""
    assert len(nicole.__all__) == len(set(nicole.__all__))


def test_all_is_the_prototype_api_plus_the_dispatcher_names():
    """The prototype specifies the public API; the dispatcher adds only its own names."""
    assert set(nicole.__all__) == set(nicole.proto.__all__) | DISPATCHER_NAMES


def test_all_keeps_the_prototype_order():
    """Public names appear in the prototype's order, with dispatcher names last."""
    engine_names = [name for name in nicole.__all__ if name not in DISPATCHER_NAMES]
    assert engine_names == list(nicole.proto.__all__)
    assert set(nicole.__all__[len(engine_names) :]) == DISPATCHER_NAMES


@pytest.mark.parametrize("name", sorted(DISPATCHER_NAMES))
def test_dispatcher_names_are_bound(name):
    """The dispatcher's own names are attributes of the package on any engine."""
    assert hasattr(nicole, name)


@pytest.mark.parametrize("name", PUBLIC_NAMES)
def test_prototype_provides_every_public_name(name):
    """The prototype is complete: it specifies each public name."""
    assert hasattr(nicole.proto, name)


def test_active_engine_names_partition_the_public_api():
    """Every public name is either provided by the active engine or reported missing."""
    assert sorted(PROVIDED_NAMES + MISSING_NAMES) == PUBLIC_NAMES
    if nicole.get_engine() == config.PYTHON_ENGINE:
        assert not MISSING_NAMES


def test_public_names_come_from_the_active_engine():
    """Each provided name is the active engine's object, not a copy or a wrapper."""
    for name in PROVIDED_NAMES:
        assert getattr(nicole, name) is getattr(ACTIVE_MODULE, name), name


def test_names_the_active_engine_lacks_are_not_bound():
    """A public name is never filled in from another engine."""
    for name in MISSING_NAMES:
        assert not hasattr(nicole, name), name


@pytest.mark.parametrize("name", PUBLIC_NAMES)
def test_lookup_of_an_unported_public_name_explains_itself(name):
    """The fallback for a public name says which engine lacks it and what to do."""
    # The hook is called directly, since normal lookup reaches it only for the
    # names the active engine lacks, and the prototype lacks none.
    with pytest.raises(AttributeError) as excinfo:
        nicole.__getattr__(name)

    message = str(excinfo.value)
    assert f"`nicole.{name}` is not available" in message
    assert f"{nicole.get_engine()!r} engine" in message
    assert "NICOLE_ENGINE='python'" in message


def test_lookup_of_an_unknown_name_raises_the_usual_error():
    """A name outside the public API fails the way any missing attribute does."""
    with pytest.raises(AttributeError, match="module 'nicole' has no attribute 'no_such_name'"):
        nicole.no_such_name  # noqa: B018
    assert not hasattr(nicole, "no_such_name")


@needs_complete_engine
def test_star_import_yields_exactly_the_public_api():
    """`from nicole import *` binds the names in `__all__` and nothing else."""
    # A star import is only legal at module level, so it is executed as source.
    namespace: dict = {}
    exec("from nicole import *", namespace)  # noqa: S102
    namespace.pop("__builtins__")
    assert set(namespace) == set(nicole.__all__)


# =======================================================
#                     prototype access
# =======================================================

def test_prototype_is_always_importable():
    """`nicole.proto` addresses the prototype whichever engine is active."""
    assert nicole.proto.__name__ == "nicole.proto"
    assert nicole.proto.Tensor.__module__ == "nicole.proto.tensor"


@needs_prototype
@pytest.mark.parametrize("name", PUBLIC_NAMES)
def test_public_names_are_the_prototype_objects(name):
    """On the prototype engine, `nicole.X` and `nicole.proto.X` are one object."""
    assert getattr(nicole, name) is getattr(nicole.proto, name)


def test_prototype_claims_no_reserved_submodule_name():
    """No prototype module would shadow a dispatcher module once aliased."""
    top_level = {name.split(".")[0] for name in PROTO_SUBMODULES}
    assert not top_level & RESERVED_SUBMODULES


def test_decomp_logger_name_is_independent_of_the_engine_layout():
    """The decomposition logger keeps its public name, `nicole.decomp`."""
    module = importlib.import_module("nicole.proto.decomp")
    assert module.logger.name == "nicole.decomp"


# =======================================================
#                    submodule aliases
# =======================================================

@needs_prototype
@pytest.mark.parametrize("relative", PROTO_SUBMODULES)
def test_prototype_submodules_are_aliased(relative):
    """Each prototype module is importable under `nicole`, as the same object."""
    public = importlib.import_module(f"nicole.{relative}")
    private = importlib.import_module(f"nicole.proto.{relative}")
    assert public is private


@needs_prototype
@pytest.mark.parametrize("relative", PROTO_SUBMODULES)
def test_aliases_are_registered_in_sys_modules(relative):
    """Aliases are entries of `sys.modules`, so no module is ever executed twice."""
    assert sys.modules[f"nicole.{relative}"] is sys.modules[f"nicole.proto.{relative}"]


@needs_prototype
def test_aliased_modules_keep_their_real_name():
    """An alias does not rename the module it points to."""
    assert sys.modules["nicole.tensor"].__name__ == "nicole.proto.tensor"


@needs_prototype
def test_from_import_through_an_alias_yields_the_public_object():
    """`from nicole.<module> import X` and `from nicole import X` agree."""
    from nicole.decomp import decomp
    from nicole.index import Index
    from nicole.symmetry import SU2Group
    from nicole.symmetry.product import ProductGroup

    assert decomp is nicole.decomp
    assert Index is nicole.Index
    assert SU2Group is nicole.SU2Group
    assert ProductGroup is nicole.ProductGroup


@needs_prototype
def test_nested_submodules_are_reachable_by_attribute():
    """A nested alias is reachable by attribute access from the package."""
    assert nicole.symmetry.product is sys.modules["nicole.proto.symmetry.product"]


@needs_prototype
def test_unshadowed_submodules_are_package_attributes():
    """A submodule whose name no public function takes is a package attribute."""
    unshadowed = [
        name for name in PROTO_SUBMODULES if "." not in name and name not in SHADOWED_SUBMODULES
    ]
    assert unshadowed, "expected at least one unshadowed submodule"
    for name in unshadowed:
        assert getattr(nicole, name) is sys.modules[f"nicole.proto.{name}"]


# =======================================================
#              functions shadowing submodules
# =======================================================

def test_some_public_functions_share_a_submodule_name():
    """The precedence rule below has cases to apply to."""
    assert {"contract", "decomp", "einsum", "identity"} <= set(SHADOWED_SUBMODULES)


@needs_complete_engine
@pytest.mark.parametrize("name", SHADOWED_SUBMODULES)
def test_public_function_takes_precedence_over_its_submodule(name):
    """`nicole.contract` is the function, as it was before the dispatcher existed."""
    attribute = getattr(nicole, name)
    assert callable(attribute)
    assert not isinstance(attribute, ModuleType)


@needs_prototype
@pytest.mark.parametrize("name", SHADOWED_SUBMODULES)
def test_shadowed_submodule_stays_importable_by_path(name):
    """The submodule behind a shadowing function is still importable."""
    module = importlib.import_module(f"nicole.{name}")
    assert isinstance(module, ModuleType)
    assert getattr(module, name) is getattr(nicole, name)
