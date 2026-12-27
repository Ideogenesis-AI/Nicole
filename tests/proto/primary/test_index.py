# Copyright (C) 2025-2026 Changkai Zhang.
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


"""Tests for `Index` and the functions `combine_indices`, `split_index` and
`union_indices`.

Each has an arguments section, with its construction rules and refusals, and a
correctness section. The correctness of `combine_indices` rests on a table of
fusions worked out by hand, and on laws that hold over every group of
`builders`: the number of states multiplies, dualizing every input changes
nothing, flipping every input flips the fused index, and Abelian fusion is
associative.
"""

import pytest

# isort: off
from nicole import U1Group, Z2Group, SU2Group
from nicole.symmetry.product import ProductGroup
# isort: on

from nicole.index import combine_indices, split_index, union_indices

from nicole import Direction, Index, Sector

from ..builders import ABELIAN_GROUPS, GENERIC_GROUPS, GROUPS, make_group, make_index

OUT, IN = Direction.OUT, Direction.IN


def _index(group_name, direction, sectors):
    """Index of `group_name` with sectors given as `(charge, dim)` pairs."""
    return Index(direction, make_group(group_name), tuple(Sector(q, d) for q, d in sectors))


def _pair(group_name, wide=False):
    """Two palette indices of `group_name`, the first outgoing and the second
    incoming."""
    return make_index(group_name, "a", OUT, wide=wide), make_index(group_name, "b", IN)


def _states(index):
    """Number of states of `index`, summed sector by sector."""
    group = index.group
    return sum(s.dim * group.irrep_dim(s.charge) for s in index.sectors)


# =======================================================
#                     Index: arguments
# =======================================================

# construction

def test_index_keeps_its_arguments():
    """Direction, group and sectors are stored as given."""
    group = U1Group()
    sectors = (Sector(0, 2), Sector(1, 3))
    idx = Index(OUT, group, sectors)
    assert idx.direction == OUT
    assert idx.group == group
    assert idx.sectors == sectors


def test_index_without_sectors():
    """An index may carry no sectors, and then has no dimension."""
    idx = Index(IN, U1Group(), sectors=())
    assert idx.sectors == ()
    assert idx.dim == 0
    assert idx.num_states == 0


def test_index_is_frozen():
    """Attributes of an index cannot be reassigned."""
    idx = Index(OUT, U1Group(), sectors=(Sector(0, 2),))
    with pytest.raises(AttributeError):
        idx.direction = IN  # type: ignore
    with pytest.raises(AttributeError):
        idx.group = Z2Group()  # type: ignore


# refusals

@pytest.mark.parametrize(
    "sectors, match",
    [
        (((0, 1), (0, 2)), "Duplicate sector charge"),
        (((0, 0),), "must be positive"),
        (((1, -3),), "must be positive"),
    ],
    ids=["duplicate-charge", "zero-dim", "negative-dim"],
)
def test_index_rejects(sectors, match):
    """Repeated charges and sectors without states are refused."""
    with pytest.raises(ValueError, match=match):
        _index("U1", OUT, sectors)


@pytest.mark.proto_only
def test_index_rejects_a_sector_invalidated_after_construction():
    """`Index` checks the dimension of each sector itself.

    `Sector` guards its own dimension, so reaching the guard inside `Index`
    requires a sector whose dimension was invalidated after construction.
    """
    sector = Sector(0, 1)
    object.__setattr__(sector, "dim", 0)
    with pytest.raises(ValueError, match="Sector dim must be positive"):
        Index(IN, U1Group(), (sector,))


# =======================================================
#                    Index: correctness
# =======================================================

# dimensions

@pytest.mark.parametrize(
    "group_name, sectors, dim, num_states",
    [
        ("U1", ((0, 2), (1, 3), (-1, 5)), 10, 10),
        ("U1xZ2", (((0, 0), 2), ((1, 1), 3)), 5, 5),
        ("SU2", ((0, 2), (2, 4), (3, 5)), 11, 2 * 1 + 4 * 3 + 5 * 4),
        ("U1xSU2", (((0, 0), 2), ((1, 2), 4), ((-1, 1), 3)), 9, 2 * 1 + 4 * 3 + 3 * 2),
    ],
)
def test_index_dimensions(group_name, sectors, dim, num_states):
    """`dim` counts multiplets, and `num_states` weighs each by its irrep."""
    idx = _index(group_name, OUT, sectors)
    assert idx.dim == dim
    assert idx.num_states == num_states


@pytest.mark.parametrize("group_name", GROUPS)
def test_index_dimensions_agree_with_the_irreps(group_name):
    """`num_states` weighs `dim` by irrep dimensions, which are one for an
    Abelian group."""
    idx = make_index(group_name, "a", wide=True)
    assert idx.dim == sum(s.dim for s in idx.sectors)
    assert idx.num_states == _states(idx)
    assert (idx.num_states == idx.dim) == (group_name in ABELIAN_GROUPS)


# charges and lookups

def test_index_charges_and_sector_dim_map():
    """Charges keep the order of the sectors, and the map pairs them with
    dimensions."""
    idx = _index("U1", OUT, ((0, 2), (1, 3), (-1, 5)))
    assert idx.charges() == (0, 1, -1)
    assert idx.sector_dim_map() == {0: 2, 1: 3, -1: 5}


# flip and dual

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("direction", [OUT, IN])
def test_flip_reverses_the_direction_only(group_name, direction):
    """`flip` reverses the direction, keeps the sectors, and returns a new index."""
    idx = make_index(group_name, "a", direction)
    flipped = idx.flip()
    assert flipped.direction == direction.reverse()
    assert flipped.group == idx.group
    assert flipped.sectors == idx.sectors
    assert idx.direction == direction
    assert flipped.flip() == idx


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("direction", [OUT, IN])
def test_dual_reverses_the_direction_and_conjugates_charges(group_name, direction):
    """`dual` reverses the direction and replaces each charge by its dual."""
    idx = make_index(group_name, "a", direction)
    group = idx.group
    dual = idx.dual()
    assert dual.direction == direction.reverse()
    assert dual.sectors == tuple(Sector(group.dual(s.charge), s.dim) for s in idx.sectors)
    assert dual.dual() == idx


@pytest.mark.parametrize(
    "group_name, charges, duals",
    [("U1", (0, 1, -1), (0, -1, 1)), ("Z2", (0, 1), (0, 1)), ("SU2", (0, 1, 2), (0, 1, 2)),
     ("U1xZ2", ((1, 1), (-2, 0)), ((-1, 1), (2, 0)))],
)
def test_dual_charges(group_name, charges, duals):
    """U(1) charges change sign, while Z2 and SU(2) charges are self-dual."""
    idx = _index(group_name, IN, [(q, 2) for q in charges])
    assert idx.dual().charges() == duals


# =======================================================
#                combine_indices: arguments
# =======================================================

# refusals

def test_combine_indices_rejects_no_indices():
    """At least one index is needed."""
    with pytest.raises(ValueError, match="No indices to combine"):
        combine_indices(OUT)


def test_combine_indices_rejects_different_groups():
    """Every index must have the same group."""
    a = _index("U1", OUT, ((0, 2),))
    b = _index("Z2", OUT, ((0, 2),))
    with pytest.raises(ValueError, match="same group"):
        combine_indices(OUT, a, b)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_combine_indices_rejects_more_than_two_generic_indices(group_name):
    """Generic fusion is pairwise."""
    idx = make_index(group_name, "a")
    with pytest.raises(ValueError, match="only supports pairwise fusion"):
        combine_indices(OUT, idx, idx, idx)


# =======================================================
#               combine_indices: correctness
# =======================================================

# fusions worked out by hand

# Each case lists the inputs as `(direction, sectors)` and the fused sectors of an
# outgoing result. An outgoing input contributes the dual of its charge and an
# incoming one its charge; a generic fusion sums over every channel.
_FUSIONS = {
    "U1-pair": ("U1", [(OUT, ((0, 2), (1, 1))), (IN, ((0, 3), (-1, 2)))],
                {0: 6, -1: 4 + 3, -2: 2}),
    "U1-single": ("U1", [(OUT, ((0, 2), (1, 3)))], {0: 2, -1: 3}),
    "U1-triple": ("U1", [(OUT, ((0, 1), (1, 1))), (OUT, ((0, 1), (-1, 1))), (IN, ((0, 1), (1, 1)))],
                  {-1: 1, 0: 3, 1: 3, 2: 1}),
    "Z2-pair": ("Z2", [(OUT, ((0, 2), (1, 1))), (IN, ((0, 1), (1, 3)))], {0: 2 + 3, 1: 6 + 1}),
    "U1xZ2-pair": ("U1xZ2", [(OUT, (((0, 0), 2), ((1, 1), 1))), (OUT, (((0, 0), 1), ((1, 0), 2)))],
                   {(0, 0): 2, (-1, 0): 4, (-1, 1): 1, (-2, 1): 2}),
    "U1xZ2-accumulating": (
        "U1xZ2", [(OUT, (((1, 0), 3), ((2, 1), 5))), (OUT, (((0, 1), 7), ((1, 0), 11)))],
        {(-1, 1): 3 * 7, (-2, 0): 3 * 11 + 5 * 7, (-3, 1): 5 * 11}),
    "SU2-half-half": ("SU2", [(OUT, ((1, 2),)), (OUT, ((1, 2),))], {0: 4, 2: 4}),
    "SU2-half-half-mixed": ("SU2", [(OUT, ((1, 2),)), (IN, ((1, 2),))], {0: 4, 2: 4}),
    "SU2-several": ("SU2", [(OUT, ((1, 2), (2, 3))), (OUT, ((1, 2),))], {0: 4, 1: 6, 2: 4, 3: 6}),
    "SU2-two-paths": ("SU2", [(OUT, ((0, 3), (2, 5))), (OUT, ((1, 7),))], {1: 21 + 35, 3: 35}),
    "SU2-many-paths": ("SU2", [(OUT, ((1, 2), (3, 4), (5, 6))), (OUT, ((1, 3),))],
                       {0: 6, 2: 6 + 12, 4: 12 + 18, 6: 18}),
    "SU2-symmetric": ("SU2", [(OUT, ((1, 2), (2, 3))), (OUT, ((1, 5), (2, 7)))],
                      {0: 10 + 21, 1: 14 + 15, 2: 10 + 21, 3: 14 + 15, 4: 21}),
    "SU2-neutral": ("SU2", [(OUT, ((2, 3), (4, 5))), (IN, ((2, 7), (4, 11)))],
                    {0: 21 + 55, 2: 21 + 33 + 35 + 55, 4: 21 + 33 + 35 + 55, 6: 33 + 35 + 55,
                     8: 55}),
    "SU2-high-spins": ("SU2", [(OUT, ((9, 2), (11, 3), (13, 4), (15, 5))), (OUT, ((1, 7),))],
                       {8: 14, 10: 14 + 21, 12: 21 + 28, 14: 28 + 35, 16: 35}),
    "SU2-mixed": ("SU2", [(OUT, ((0, 1), (1, 2), (2, 3))), (IN, ((1, 4), (2, 5)))],
                  {0: 8 + 15, 1: 4 + 10 + 12, 2: 5 + 8 + 15, 3: 10 + 12, 4: 15}),
    "U1xSU2-pair": ("U1xSU2", [(OUT, (((0, 0), 2), ((0, 2), 3))),
                               (OUT, (((1, 2), 5), ((1, 4), 7)))],
                    {(-1, 0): 15, (-1, 2): 10 + 15 + 21, (-1, 4): 14 + 15 + 21, (-1, 6): 21}),
    "U1xSU2-mixed": ("U1xSU2", [(OUT, (((1, 1), 4), ((2, 1), 6))),
                                (IN, (((0, 2), 5), ((1, 0), 7)))],
                     {(-1, 1): 20 + 42, (-1, 3): 20, (0, 1): 28, (-2, 1): 30, (-2, 3): 30}),
}


@pytest.mark.parametrize("case", list(_FUSIONS))
def test_combine_indices_matches_the_hand_fusion(case):
    """The fused sectors and their dimensions match the worked-out fusion."""
    group_name, inputs, expected = _FUSIONS[case]
    parts = [_index(group_name, direction, sectors) for direction, sectors in inputs]
    fused = combine_indices(OUT, *parts)
    assert fused.direction == OUT
    assert fused.group == parts[0].group
    assert fused.sector_dim_map() == expected


# laws over every group

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("direction", [OUT, IN])
def test_combine_indices_multiplies_the_number_of_states(group_name, direction):
    """The fused index holds every state of the product, and only once."""
    a, b = _pair(group_name, wide=True)
    fused = combine_indices(direction, a, b)
    assert fused.num_states == a.num_states * b.num_states
    assert len(set(fused.charges())) == len(fused.sectors)


@pytest.mark.parametrize("group_name", GROUPS)
def test_combine_indices_direction_dualizes_the_result(group_name):
    """An incoming result is the dual of the outgoing one."""
    a, b = _pair(group_name)
    incoming = combine_indices(IN, a, b)
    assert incoming.sector_dim_map() == combine_indices(OUT, a, b).dual().sector_dim_map()


@pytest.mark.parametrize("group_name", GROUPS)
def test_combine_indices_ignores_dualizing_every_input(group_name):
    """A dual index contributes the same charges, so the fusion is unchanged."""
    a, b = _pair(group_name)
    assert combine_indices(OUT, a.dual(), b.dual()) == combine_indices(OUT, a, b)


@pytest.mark.parametrize("group_name", GROUPS)
def test_combine_indices_of_flipped_inputs_is_the_flipped_dual(group_name):
    """Flipping every input dualizes every contribution, and so the fusion."""
    a, b = _pair(group_name)
    flipped = combine_indices(OUT, a.flip(), b.flip())
    assert flipped.sector_dim_map() == combine_indices(IN, a, b).sector_dim_map()


@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
def test_combine_indices_is_associative_for_abelian_groups(group_name):
    """Fusing two indices first, then the third, matches fusing all three."""
    a, b = _pair(group_name)
    c = make_index(group_name, "c", IN)
    nested = combine_indices(OUT, combine_indices(OUT, a, b).flip(), c)
    assert nested.sector_dim_map() == combine_indices(OUT, a, b, c).sector_dim_map()


@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
def test_combine_indices_of_one_index_contributes_its_dual(group_name):
    """A single outgoing index fuses into its dual charges."""
    a = make_index(group_name, "a", OUT, wide=True)
    assert combine_indices(OUT, a).sector_dim_map() == a.dual().sector_dim_map()
    assert combine_indices(IN, a).sector_dim_map() == a.sector_dim_map()


# =======================================================
#                  split_index: arguments
# =======================================================

# refusals

def test_split_index_rejects_parts_that_do_not_fuse_to_the_parent():
    """Parts must fuse back to the sectors of the parent."""
    parent = _index("U1", OUT, ((0, 5), (1, 3)))
    parts = [_index("U1", OUT, ((0, 2),)), _index("U1", IN, ((0, 1),))]
    with pytest.raises(ValueError, match="do not match parent"):
        split_index(parent, parts)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_split_index_rejects_more_than_two_generic_parts(group_name):
    """Generic splits are pairwise."""
    idx = make_index(group_name, "a")
    with pytest.raises(ValueError, match="only supports pairwise fusion"):
        split_index(idx, [idx, idx, idx])


# =======================================================
#                 split_index: correctness
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("direction", [OUT, IN])
def test_split_index_returns_the_parts_of_a_fusion(group_name, direction):
    """Splitting a fused index returns its parts unchanged."""
    parts = _pair(group_name)
    assert split_index(combine_indices(direction, *parts), parts) == parts


@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
@pytest.mark.parametrize("count", [1, 3])
def test_split_index_into_any_number_of_abelian_parts(group_name, count):
    """Abelian splits accept a single part or several."""
    parts = tuple(make_index(group_name, letter, direction)
                  for letter, direction in zip("abc", (OUT, IN, OUT)))[:count]
    assert split_index(combine_indices(OUT, *parts), parts) == parts


# =======================================================
#                 union_indices: arguments
# =======================================================

# refusals

@pytest.mark.parametrize(
    "a, b, match",
    [
        (_index("U1", OUT, ((0, 2),)), _index("Z2", OUT, ((0, 2),)), "same symmetry group"),
        (_index("U1", OUT, ((0, 2),)), _index("U1", IN, ((0, 2),)), "same direction"),
        (_index("U1", OUT, ((0, 2), (1, 2))), _index("U1", OUT, ((0, 3), (-1, 2))),
         "Sector with charge 0 has dimension 2.*but 3"),
        (_index("Z2", OUT, ((0, 2), (1, 3))), _index("Z2", OUT, ((1, 3), (0, 1))),
         "Sector with charge 0 has dimension 2.*but 1"),
    ],
    ids=["groups", "directions", "U1-dims", "Z2-dims"],
)
def test_union_indices_rejects(a, b, match):
    """Indices of different groups or directions, or a charge of two dimensions,
    are refused."""
    with pytest.raises(ValueError, match=match):
        union_indices(a, b)


# =======================================================
#                union_indices: correctness
# =======================================================

@pytest.mark.parametrize(
    "group_name, first, second, expected",
    [
        ("U1", ((0, 2), (1, 2)), ((-1, 2), (2, 3)), ((-1, 2), (0, 2), (1, 2), (2, 3))),
        ("U1", ((0, 2), (1, 3)), ((0, 2), (-1, 2)), ((-1, 2), (0, 2), (1, 3))),
        ("U1", ((0, 2), (1, 3), (-1, 1)), ((1, 3), (-1, 1), (0, 2)), ((-1, 1), (0, 2), (1, 3))),
        ("U1", ((5, 1), (1, 2)), ((-3, 3), (0, 1)), ((-3, 3), (0, 1), (1, 2), (5, 1))),
        ("U1xZ2", (((0, 0), 2), ((1, 1), 3)), (((0, 0), 2), ((-1, 0), 1)),
         (((-1, 0), 1), ((0, 0), 2), ((1, 1), 3))),
    ],
    ids=["disjoint", "overlapping", "same-charges", "unsorted", "U1xZ2"],
)
def test_union_indices_sorts_the_union_of_sectors(group_name, first, second, expected):
    """The union holds each charge once, sorted by charge."""
    union = union_indices(_index(group_name, OUT, first), _index(group_name, OUT, second))
    assert union.direction == OUT
    assert union.sectors == tuple(Sector(q, d) for q, d in expected)


@pytest.mark.parametrize("group_name", GROUPS)
def test_union_indices_laws(group_name):
    """The union is idempotent and commutative, and contains both operands."""
    idx = make_index(group_name, "a", wide=True)
    head = Index(OUT, idx.group, idx.sectors[: len(idx.sectors) // 2 + 1])
    tail = Index(OUT, idx.group, idx.sectors[len(idx.sectors) // 2:])
    assert union_indices(idx, idx).sector_dim_map() == idx.sector_dim_map()
    assert union_indices(head, tail) == union_indices(tail, head)
    assert union_indices(head, tail).sector_dim_map() == idx.sector_dim_map()


def test_union_indices_of_su2_and_product_groups():
    """Generic charges unite like any others."""
    a = Index(OUT, SU2Group(), (Sector(1, 2),))
    b = Index(OUT, SU2Group(), (Sector(0, 1), Sector(1, 2)))
    assert union_indices(a, b).sector_dim_map() == {0: 1, 1: 2}
    group = ProductGroup([U1Group(), SU2Group()])
    c = Index(OUT, group, (Sector((0, 1), 2),))
    d = Index(OUT, group, (Sector((1, 0), 1),))
    assert union_indices(c, d).sector_dim_map() == {(0, 1): 2, (1, 0): 1}
