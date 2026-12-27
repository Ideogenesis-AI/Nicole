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


"""Tests for `SU2Group`, whose charges are doubled spins `2j`.

The axioms shared by every group live in `test_group_elem.py`. Here the rules of
SU(2) itself are checked: irreps of dimension `2j + 1`, self-duality, and the
Clebsch-Gordan series, against the triangle rule on a grid of spins for pairs
and against its generalization for several spins, besides worked examples.
"""

import itertools

import pytest

# isort: off
from nicole.symmetry import U1Group, SU2Group, ProductGroup
# isort: on

SPINS = range(7)


def _series(*spins):
    """Clebsch-Gordan series of several doubled spins, fused one at a time."""
    totals = {0}
    for s in spins:
        totals = {t for u in totals for t in range(abs(u - s), u + s + 1, 2)}
    return tuple(sorted(totals))


# =======================================================
#                   SU2Group: arguments
# =======================================================

@pytest.mark.parametrize(
    "charge, error, match",
    [(1.5, TypeError, "must be int"), ("1", TypeError, "must be int"),
     ([1, 2], TypeError, "must be int"), (-1, ValueError, "must be non-negative"),
     (-5, ValueError, "must be non-negative")],
)
def test_su2_rejects(charge, error, match):
    """Doubled spins are non-negative integers."""
    with pytest.raises(error, match=match):
        SU2Group().validate_charge(charge)


def test_su2_accepts_every_doubled_spin():
    """Integer and half-integer spins are valid."""
    for q in (0, 1, 2, 3, 10, 99):
        SU2Group().validate_charge(q)


# =======================================================
#                  SU2Group: correctness
# =======================================================

# irreps

def test_su2_properties():
    """SU(2) is not Abelian, its neutral charge is spin zero, and its name is
    `SU2`."""
    group = SU2Group()
    assert group.name == "SU2"
    assert group.is_abelian is False
    assert group.neutral == 0


@pytest.mark.parametrize("two_j", [0, 1, 2, 3, 4, 10])
def test_su2_irreps_are_self_dual_of_dimension_2j_plus_1(two_j):
    """Each spin is its own dual and has `2j + 1` states."""
    group = SU2Group()
    assert group.dual(two_j) == two_j
    assert group.irrep_dim(two_j) == two_j + 1


def test_su2_equal():
    """Spins compare by value."""
    group = SU2Group()
    assert group.equal(2, 2)
    assert not group.equal(0, 1) and not group.equal(1, 3)


# fusion of two spins

@pytest.mark.parametrize("a, b", list(itertools.product(SPINS, repeat=2)))
def test_su2_pair_fusion_follows_the_triangle_rule(a, b):
    """`a ⊗ b` runs from `|a - b|` to `a + b` in steps of two, with
    `min(a, b) + 1` channels."""
    channels = SU2Group().fuse_channels(a, b)
    assert channels == tuple(range(abs(a - b), a + b + 1, 2))
    assert len(channels) == min(a, b) + 1


@pytest.mark.parametrize(
    "spins, channels",
    [((1, 1), (0, 2)), ((2, 2), (0, 2, 4)), ((4, 2), (2, 4, 6)), ((3, 1), (2, 4)),
     ((5, 3), (2, 4, 6, 8)), ((0, 6), (6,)), ((4, 0), (4,))],
)
def test_su2_pair_fusion_examples(spins, channels):
    """Worked examples of the fusion of two spins."""
    assert SU2Group().fuse_channels(*spins) == channels


# fusion of several spins

@pytest.mark.parametrize(
    "spins",
    [(), (0,), (5,), (1, 1, 1), (2, 2, 2), (1, 1, 1, 1), (2, 2, 1), (10, 1, 1), (3, 2, 1, 2)],
)
def test_su2_fusion_of_several_spins(spins):
    """Several spins fuse to the series obtained one spin at a time: from the
    generalized triangle bound to the sum, in steps of two."""
    channels = SU2Group().fuse_channels(*spins)
    assert channels == _series(*spins)
    if spins:
        top = sum(spins)
        assert max(channels) == top
        assert min(channels) == max(top % 2, max(spins) - (top - max(spins)))


@pytest.mark.parametrize(
    "spins, channels",
    [((1, 1, 1), (1, 3)), ((2, 2, 2), (0, 2, 4, 6)), ((1, 1, 1, 1), (0, 2, 4)),
     ((2, 2, 1), (1, 3, 5)), ((10, 1, 1), (8, 10, 12)), ((), (0,))],
)
def test_su2_fusion_of_several_spins_examples(spins, channels):
    """Worked examples of the fusion of several spins."""
    assert SU2Group().fuse_channels(*spins) == channels


# =======================================================
#                   SU2Group in products
# =======================================================

def test_su2_as_the_last_component_of_a_product():
    """SU(2) may close a product, which fuses it alongside the other components."""
    group = ProductGroup([U1Group(), SU2Group()])
    assert group.num_components == 2
    assert group.name == "U1×SU2"
    assert group.fuse_channels((1, 1), (2, 1)) == ((3, 0), (3, 2))


def test_su2_elsewhere_in_a_product_is_refused():
    """SU(2) must be the last component of a product."""
    with pytest.raises(ValueError, match="must be the last component"):
        ProductGroup([SU2Group(), U1Group()])
