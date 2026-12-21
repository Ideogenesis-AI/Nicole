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


"""Tests for `nicole._engine.index`: `Index` and its functions as Python objects.

What the indices compute is compared against the prototype in `tests/align/`. These
tests cover what only the bindings decide: the module layout, the objects an index keeps,
the object protocols, and the conversion of arguments.
"""

import copy
import pickle
import sys

import pytest

from ...conftest import require_rust_engine

engine = require_rust_engine()
index = engine.index
Direction = engine.Direction
Index = engine.Index
Sector = engine.Sector
U1Group = engine.U1Group
SU2Group = engine.SU2Group
ProductGroup = engine.ProductGroup


def sample_index():
    """An outgoing U(1) index of two sectors."""
    return Index(Direction.OUT, U1Group(), (Sector(0, 2), Sector(1, 3)))


# =======================================================
#                          module
# =======================================================

def test_module_is_importable_by_its_path():
    """The submodule is registered in `sys.modules` under its full name."""
    assert sys.modules["nicole._engine.index"] is index
    assert index.__name__ == "nicole._engine.index"


def test_module_exports_the_class_and_the_functions():
    """`index` exports what the prototype's module defines."""
    assert index.__all__ == ["Index", "combine_indices", "split_index", "union_indices"]


def test_module_has_the_names_the_prototype_imports():
    """The value types the prototype's module imports are its attributes, unexported."""
    assert index.Charge is engine.Charge
    assert index.Direction is engine.Direction
    assert index.Sector is engine.Sector


def test_top_level_index_is_that_of_the_module():
    """The top level re-exports the class of `index`, and not its functions."""
    assert engine.Index is index.Index
    assert "combine_indices" not in engine.__all__
    assert "index" not in engine.__all__


def test_index_is_a_class_of_the_module():
    """The class reports the module that defines it."""
    assert Index.__module__ == "nicole._engine.index"
    assert Index.__qualname__ == "Index"


def test_index_signature_shows_the_default_sectors():
    """The signature reads as the prototype's, with an empty tuple of sectors."""
    assert Index.__text_signature__ == "(direction, group, sectors=())"


# =======================================================
#                       construction
# =======================================================

def test_index_keeps_the_objects_it_is_built_from():
    """The group and the sectors are the objects given, not copies."""
    group = U1Group()
    sectors = (Sector(0, 2), Sector(1, 3))
    idx = Index(Direction.OUT, group, sectors)
    assert idx.group is group
    assert idx.sectors is not sectors
    assert all(kept is given for kept, given in zip(idx.sectors, sectors))


def test_index_keeps_the_charge_objects():
    """`charges` and `sector_dim_map` return the charges of the sectors given."""
    charge = (1, 0)
    group = ProductGroup([U1Group(), U1Group()])
    idx = Index(Direction.IN, group, [Sector(charge, 2)])
    assert idx.charges()[0] is charge
    assert next(iter(idx.sector_dim_map())) is charge


def test_index_stores_any_iterable_of_sectors_as_a_tuple():
    """A list or a generator of sectors becomes a tuple."""
    sectors = [Sector(0, 2), Sector(1, 3)]
    assert Index(Direction.IN, U1Group(), sectors).sectors == tuple(sectors)
    assert Index(Direction.IN, U1Group(), iter(sectors)).sectors == tuple(sectors)


def test_index_has_no_sectors_by_default():
    """The sectors default to an empty tuple."""
    idx = Index(Direction.IN, U1Group())
    assert idx.sectors == ()
    assert idx.dim == 0


@pytest.mark.parametrize("direction", [Direction.IN, Direction.OUT, 1, -1])
def test_index_takes_a_direction_or_its_value(direction):
    """A plain `int` direction becomes its member of `Direction`."""
    idx = Index(direction, U1Group())
    assert idx.direction is Direction(direction)


@pytest.mark.parametrize("direction", [0, 2, 2**70])
def test_index_rejects_other_integer_directions(direction):
    """Only `+1` and `-1` are directions."""
    with pytest.raises(ValueError, match="is not a valid Direction"):
        Index(direction, U1Group())


@pytest.mark.parametrize("direction", ["IN", 1.0, None])
def test_index_rejects_directions_that_are_not_integers(direction):
    """A direction is an integer."""
    with pytest.raises(TypeError, match="direction must be a Direction"):
        Index(direction, U1Group())


@pytest.mark.parametrize("group", [None, "U1", U1Group])
def test_index_rejects_a_group_not_of_the_engine(group):
    """The group is an instance of one of the engine's groups."""
    with pytest.raises(TypeError, match="group must be a symmetry group of the engine"):
        Index(Direction.IN, group)


@pytest.mark.parametrize("sectors", [(0, 1), ((0, 1),)])
def test_index_rejects_sectors_that_are_not_sector_objects(sectors):
    """Each sector is a `Sector`."""
    with pytest.raises(TypeError, match="sectors must be Sector objects"):
        Index(Direction.IN, U1Group(), sectors)


def test_index_rejects_sectors_that_are_not_iterable():
    """The sectors are an iterable."""
    with pytest.raises(TypeError):
        Index(Direction.IN, U1Group(), 3)


def test_index_reports_the_first_faulty_sector():
    """A duplicate charge before an invalid one is the error raised, as in the prototype."""
    sectors = (Sector(0, 1), Sector(0, 2), Sector("x", 1))
    with pytest.raises(ValueError, match="Duplicate sector charge 0 in index"):
        Index(Direction.IN, U1Group(), sectors)


def test_index_detects_duplicates_across_equal_charges():
    """`True` and `1` are the same charge, as they are equal in Python."""
    with pytest.raises(ValueError, match="Duplicate sector charge"):
        Index(Direction.IN, U1Group(), (Sector(1, 1), Sector(True, 2)))


def test_index_reports_a_dimension_beyond_the_address_space():
    """A sum of dimensions that does not fit raises `OverflowError`."""
    huge = Sector(0, 2**63 - 1)
    with pytest.raises(OverflowError, match="index dimension"):
        Index(Direction.IN, U1Group(), (huge, Sector(1, 2**63 - 1), Sector(2, 2)))


def test_index_is_frozen():
    """Fields cannot be reassigned."""
    idx = sample_index()
    with pytest.raises(AttributeError):
        idx.direction = Direction.IN


# =======================================================
#                         methods
# =======================================================

def test_flip_keeps_the_group_and_the_sectors():
    """`flip` reverses the direction and keeps every other object."""
    idx = sample_index()
    flipped = idx.flip()
    assert flipped.direction is Direction.IN
    assert flipped.group is idx.group
    assert flipped.sectors is idx.sectors


def test_dual_keeps_the_group_and_builds_new_sectors():
    """`dual` keeps the group object and carries new sectors of the dual charges."""
    idx = sample_index()
    dual = idx.dual()
    assert dual.direction is Direction.IN
    assert dual.group is idx.group
    assert dual.sectors == (Sector(0, 2), Sector(-1, 3))
    assert all(type(sector) is Sector for sector in dual.sectors)


def test_sector_dim_map_and_charges_follow_the_sector_order():
    """Both list the sectors in the order the index carries them."""
    idx = Index(Direction.IN, U1Group(), (Sector(2, 1), Sector(-1, 4)))
    assert list(idx.sector_dim_map().items()) == [(2, 1), (-1, 4)]
    assert idx.charges() == (2, -1)


def test_str_and_repr_are_the_summary():
    """Both forms show the summary table of the prototype."""
    expected = (
        "\n  Index having 'U1' with -\n\n      Charge  Dims\n         0     2\n         1     3"
    )
    assert str(sample_index()) == expected
    assert repr(sample_index()) == expected


# =======================================================
#                     object protocols
# =======================================================

def test_index_equality_and_hash_follow_the_fields():
    """Indices of equal fields are equal and hash alike."""
    assert sample_index() == sample_index()
    assert hash(sample_index()) == hash(sample_index())
    assert hash(sample_index()) == hash((Direction.OUT, U1Group(), sample_index().sectors))
    assert sample_index() != sample_index().flip()
    assert sample_index() != Index(Direction.OUT, SU2Group(), sample_index().sectors)


def test_index_is_unequal_to_other_types():
    """Comparison with anything but an index is left to the other operand."""
    assert sample_index() != "index"
    assert sample_index().__eq__("index") is NotImplemented


def test_index_supports_pattern_matching():
    """`match` destructures an index into its fields."""
    match sample_index():
        case Index(direction, group, sectors):
            assert direction is Direction.OUT
            assert group == U1Group()
            assert len(sectors) == 2
        case _:
            pytest.fail("the pattern did not match")


@pytest.mark.parametrize(
    "duplicate", [copy.copy, copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))]
)
def test_index_survives_pickle_and_copies(duplicate):
    """A copy is an equal index."""
    idx = sample_index()
    assert duplicate(idx) == idx


# =======================================================
#                        functions
# =======================================================

def test_combine_indices_keeps_the_group_of_the_first_index():
    """The fusion carries the group object of its first operand."""
    a = sample_index()
    b = Index(Direction.IN, U1Group(), (Sector(0, 1),))
    fused = index.combine_indices(Direction.IN, a, b)
    assert fused.group is a.group
    assert fused.direction is Direction.IN


def test_combine_indices_takes_a_direction_value():
    """The direction of the fusion may be given by its value."""
    fused = index.combine_indices(-1, sample_index())
    assert fused.direction is Direction.OUT


def test_combine_indices_rejects_operands_that_are_not_indices():
    """Every operand is an `Index`."""
    with pytest.raises(TypeError, match="indices must be Index objects, got str"):
        index.combine_indices(Direction.IN, sample_index(), "index")


def test_split_index_returns_the_parts_as_given():
    """The validated parts come back as a tuple of the very objects passed."""
    a = sample_index()
    b = Index(Direction.IN, U1Group(), (Sector(0, 1),))
    parent = index.combine_indices(Direction.OUT, a, b)
    parts = index.split_index(parent, [a, b])
    assert type(parts) is tuple
    assert parts[0] is a and parts[1] is b


def test_split_index_rejects_parts_that_are_not_indices():
    """Every part is an `Index`."""
    with pytest.raises(TypeError, match="indices must be Index objects"):
        index.split_index(sample_index(), [sample_index(), 3])


def test_split_index_rejects_parts_that_are_not_iterable():
    """The parts are an iterable of indices."""
    with pytest.raises(TypeError):
        index.split_index(sample_index(), 3)


def test_union_indices_keeps_the_group_of_the_first_index():
    """The union carries the group object of its first operand."""
    a = sample_index()
    b = Index(Direction.OUT, U1Group(), (Sector(-1, 1),))
    merged = index.union_indices(a, b)
    assert merged.group is a.group
    assert merged.charges() == (-1, 0, 1)


def test_union_indices_rejects_operands_that_are_not_indices():
    """Both operands are `Index` objects."""
    with pytest.raises(TypeError):
        index.union_indices(sample_index(), "index")
