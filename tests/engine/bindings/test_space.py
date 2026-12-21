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


"""Tests for `nicole._engine.space`.

What `load_space` builds is compared against the prototype in `tests/align/`. These
tests cover what only the bindings decide: the module layout, the form of the outcome,
the group object shared by its parts, and the forms of the option accepted.
"""

import sys

import pytest
import torch

from ...conftest import require_rust_engine

engine = require_rust_engine()
space_module = sys.modules["nicole._engine.space"]
load_space = engine.load_space


# =======================================================
#                          module
# =======================================================

def test_module_is_importable_by_its_path():
    """The submodule is registered under its full name, with `load_space` exported."""
    assert space_module.__name__ == "nicole._engine.space"
    assert space_module.__all__ == ["load_space"]
    assert load_space is space_module.load_space


def test_module_has_the_names_the_prototype_imports():
    """The names the prototype's module imports are its attributes, unexported."""
    assert space_module.Index is engine.Index
    assert space_module.Direction is engine.Direction
    assert space_module.Sector is engine.Sector
    assert space_module.Tensor is engine.Tensor
    for name in ["U1Group", "Z2Group", "SU2Group", "ProductGroup"]:
        assert getattr(space_module, name) is getattr(engine, name)
    assert space_module.dg is engine.symmetry.delegate


# =======================================================
#                  forms of the outcomes
# =======================================================

@pytest.mark.parametrize(
    "preset, preserv, option, names",
    [
        ("Spin", "U1", {"J": 1}, ["Sz", "Sp", "Sm"]),
        ("Spin", "SU2", {"J": 0.5}, ["S"]),
        ("Ferm", "U1", None, ["F", "Z"]),
        ("Band", "U1,SU2", None, ["F", "Z", "S"]),
    ],
)
def test_outcome_is_an_index_and_a_dict_ending_with_the_vacuum(preset, preserv, option, names):
    """The operators come in the prototype's order, followed by the vacuum index."""
    space, operators = load_space(preset, preserv, option)
    assert isinstance(space, engine.Index)
    assert type(operators) is dict
    assert list(operators) == [*names, "vac"]
    assert isinstance(operators["vac"], engine.Index)
    group = space.group
    assert operators["vac"].group is group
    for name in names:
        assert isinstance(operators[name], engine.Tensor)
        assert operators[name].group is group
        assert operators[name].dtype == torch.float64


# =======================================================
#                         options
# =======================================================

@pytest.mark.parametrize(
    "spin, charges", [(True, (-2, 0, 2)), (1, (-2, 0, 2)), (1.5, (-3, -1, 1, 3))]
)
def test_spin_is_a_bool_an_int_or_a_float(spin, charges):
    """Any number is accepted as J, as in the prototype."""
    space, _ = load_space("Spin", "U1", {"J": spin})
    assert tuple(sector.charge for sector in space.sectors) == charges


@pytest.mark.parametrize("spin", ["1", None, [1]])
def test_spin_of_another_type_is_refused(spin):
    """A J that is not a number is refused with its type."""
    with pytest.raises(ValueError, match="J must be a number, got <class"):
        load_space("Spin", "U1", {"J": spin})


def test_device_is_read_from_the_option():
    """The operators are placed on the device the option names."""
    _, operators = load_space("Ferm", "U1", {"device": "cpu"})
    assert operators["F"].device == torch.device("cpu")
    with pytest.raises(ValueError, match="does not support the device"):
        load_space("Ferm", "U1", {"device": "meta"})
