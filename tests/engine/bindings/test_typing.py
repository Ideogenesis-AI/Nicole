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


"""Tests for `nicole._engine.typing`: `Charge`, `Direction`, and `Sector` as Python objects."""

import copy
import pickle
import sys
from enum import IntEnum
from collections.abc import Hashable

import pytest

from ...conftest import require_rust_engine

engine = require_rust_engine()
typing = engine.typing
Direction = engine.Direction
Sector = engine.Sector


# =======================================================
#                          module
# =======================================================

def test_module_is_importable_by_its_path():
    """The submodule is registered in `sys.modules` under its full name."""
    assert sys.modules["nicole._engine.typing"] is typing


def test_top_level_names_are_those_of_the_module():
    """The top level re-exports the objects of `typing`, not copies."""
    assert engine.Charge is typing.Charge
    assert engine.Direction is typing.Direction
    assert engine.Sector is typing.Sector


def test_submodule_is_kept_out_of_the_exports():
    """A submodule is an attribute of its parent, but not one of its exports."""
    assert "typing" not in engine.__all__


# =======================================================
#                          Charge
# =======================================================

def test_charge_is_any_hashable_value():
    """`Charge` is the same alias as in the prototype."""
    assert engine.Charge is Hashable


# =======================================================
#                        Direction
# =======================================================

def test_direction_is_an_int_enum_of_the_module():
    """`Direction` is a real `IntEnum`, defined in `nicole._engine.typing`."""
    assert issubclass(Direction, IntEnum)
    assert Direction.__module__ == "nicole._engine.typing"
    assert Direction.__qualname__ == "Direction"


def test_direction_members_and_values():
    """`IN` is `+1` and `OUT` is `-1`, and both compare as integers."""
    assert list(Direction) == [Direction.IN, Direction.OUT]
    assert Direction.IN == 1
    assert Direction.OUT == -1
    assert Direction(1) is Direction.IN
    assert Direction(-1) is Direction.OUT


def test_direction_rejects_other_values():
    """Only `+1` and `-1` are directions."""
    with pytest.raises(ValueError, match="0 is not a valid Direction"):
        Direction(0)


def test_direction_reverse():
    """Reversing swaps the two members."""
    assert Direction.IN.reverse() is Direction.OUT
    assert Direction.OUT.reverse() is Direction.IN


def test_direction_text_forms():
    """`str` and `repr` read as those of the prototype."""
    assert str(Direction.IN) == "1"
    assert repr(Direction.OUT) == "<Direction.OUT: -1>"


def test_direction_pickles_by_reference():
    """A member survives pickling as itself."""
    for member in Direction:
        assert pickle.loads(pickle.dumps(member)) is member


# =======================================================
#                          Sector
# =======================================================

def test_sector_is_a_class_of_the_module():
    """`Sector` reports the module it lives in."""
    assert Sector.__module__ == "nicole._engine.typing"
    assert Sector.__qualname__ == "Sector"


def test_sector_keeps_its_fields():
    """Fields are read back as given, positionally or by keyword."""
    sector = Sector((1, 0), 3)
    assert sector.charge == (1, 0)
    assert sector.dim == 3
    assert Sector(charge=-2, dim=1) == Sector(-2, 1)


def test_sector_keeps_any_hashable_charge():
    """The charge is not interpreted, so any object is kept as the same object."""
    charge = ("a", frozenset({1}))
    assert Sector(charge, 1).charge is charge


@pytest.mark.parametrize("dim", [0, -1])
def test_sector_rejects_a_dimension_that_is_not_positive(dim):
    """The dimension must be at least one."""
    with pytest.raises(ValueError, match="Sector dimension must be positive"):
        Sector(0, dim)


@pytest.mark.parametrize("dim", [2**64, -(2**64)])
def test_sector_rejects_a_dimension_beyond_64_bits(dim):
    """The engine reads the dimension as a 64-bit integer, whatever its sign."""
    with pytest.raises(OverflowError):
        Sector(0, dim)


def test_sector_requires_an_integer_dimension():
    """A dimension of another type is a type error."""
    with pytest.raises(TypeError):
        Sector(0, 2.0)


def test_sector_is_frozen():
    """Fields cannot be reassigned."""
    sector = Sector(0, 1)
    with pytest.raises(AttributeError):
        sector.dim = 2


def test_sector_equality_and_hash_follow_the_fields():
    """Sectors with equal fields are equal and hash alike, as the prototype's dataclass does."""
    assert Sector((1, 2), 3) == Sector((1, 2), 3)
    assert Sector((1, 2), 3) != Sector((1, 2), 4)
    assert Sector(1, 3) != Sector((1,), 3)
    assert hash(Sector((1, 2), 3)) == hash(((1, 2), 3))
    assert len({Sector(0, 1), Sector(0, 1), Sector(1, 1)}) == 2


def test_sector_is_unequal_to_other_types():
    """A comparison with another type is left to the other operand."""
    assert Sector(0, 1) != (0, 1)
    assert Sector(0, 1).__eq__((0, 1)) is NotImplemented


def test_sector_requires_a_hashable_charge_to_hash():
    """Hashing a sector hashes its charge."""
    with pytest.raises(TypeError):
        hash(Sector([0], 1))


def test_sector_repr():
    """`repr` reads as that of the prototype's dataclass."""
    assert repr(Sector((1, 0), 2)) == "Sector(charge=(1, 0), dim=2)"
    assert repr(Sector("q", 1)) == "Sector(charge='q', dim=1)"


def test_sector_supports_pattern_matching():
    """Positional patterns bind the charge and the dimension, in that order."""
    match Sector(3, 4):
        case Sector(charge, dim):
            assert (charge, dim) == (3, 4)
        case _:
            pytest.fail("the pattern did not match")


def test_sector_survives_pickle_and_copies():
    """Pickling and copying produce an equal sector."""
    sector = Sector((1, -1), 5)
    assert pickle.loads(pickle.dumps(sector)) == sector
    assert copy.copy(sector) == sector
    assert copy.deepcopy(sector) == sector
