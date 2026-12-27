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


"""Tests for symmetry groups: the axioms every group obeys, then `U1Group` and
`Z2Group`.

The axioms run over every group of `builders`, on charges drawn from its wide
palette: the neutral charge is a unit of fusion, the dual is an involution whose
fusion with a charge contains the neutral charge, fusion is commutative and
associative, the dual distributes over fusion, and irrep dimensions multiply
under fusion. The rules of each elementary group follow, with its arguments
first. `SU2Group` and `ProductGroup` have files of their own.
"""

import itertools

import pytest

# isort: off
from nicole import U1Group, Z2Group
# isort: on

from ..builders import ABELIAN_GROUPS, GROUPS, make_group, make_index


def _charges(group_name, count=5):
    """Up to `count` charges spread over the wide palette of `group_name`."""
    charges = make_index(group_name, "a", wide=True).charges()
    step = max(1, len(charges) // count)
    return charges[::step][:count]


def _fuse(group, *qs):
    """Every channel of the fusion of `qs`, sorted, for any group."""
    if group.is_abelian:
        return (group.fuse_unique(*qs),)
    return tuple(sorted(group.fuse_channels(*qs)))


# =======================================================
#                  axioms of every group
# =======================================================

# neutral and dual

@pytest.mark.parametrize("group_name", GROUPS)
def test_neutral_is_a_unit_of_fusion(group_name):
    """Fusing with the neutral charge, or alone, keeps a charge; fusing nothing
    gives the neutral charge, which is self-dual of dimension one."""
    group = make_group(group_name)
    e = group.neutral
    assert _fuse(group) == (e,)
    assert group.dual(e) == e
    assert group.irrep_dim(e) == 1
    for q in _charges(group_name):
        assert _fuse(group, q) == (q,)
        assert _fuse(group, q, e) == _fuse(group, e, q) == (q,)


@pytest.mark.parametrize("group_name", GROUPS)
def test_dual_is_an_involution_paired_with_the_neutral_charge(group_name):
    """The dual of the dual is the charge, both have the same dimension, and
    their fusion contains the neutral charge."""
    group = make_group(group_name)
    for q in _charges(group_name):
        assert group.dual(group.dual(q)) == q
        assert group.irrep_dim(group.dual(q)) == group.irrep_dim(q)
        assert group.neutral in _fuse(group, q, group.dual(q))


# fusion

@pytest.mark.parametrize("group_name", GROUPS)
def test_fusion_is_commutative(group_name):
    """The channels of a fusion do not depend on the order of the charges."""
    group = make_group(group_name)
    for a, b in itertools.product(_charges(group_name), repeat=2):
        assert _fuse(group, a, b) == _fuse(group, b, a)


@pytest.mark.parametrize("group_name", GROUPS)
def test_fusion_is_associative(group_name):
    """Fusing three charges at once, or two first in either grouping, gives the
    same channels."""
    group = make_group(group_name)
    for a, b, c in itertools.product(_charges(group_name, 4), repeat=3):
        left = {q for ab in _fuse(group, a, b) for q in _fuse(group, ab, c)}
        right = {q for bc in _fuse(group, b, c) for q in _fuse(group, a, bc)}
        assert left == right == set(_fuse(group, a, b, c))


@pytest.mark.parametrize("group_name", GROUPS)
def test_dual_distributes_over_fusion(group_name):
    """The fusion of duals is the dual of the fusion."""
    group = make_group(group_name)
    for a, b in itertools.product(_charges(group_name), repeat=2):
        duals = _fuse(group, group.dual(a), group.dual(b))
        assert set(duals) == {group.dual(q) for q in _fuse(group, a, b)}


@pytest.mark.parametrize("group_name", GROUPS)
def test_irrep_dimensions_multiply_under_fusion(group_name):
    """The channels of a fusion share the dimension of the product, each once."""
    group = make_group(group_name)
    for a, b in itertools.product(_charges(group_name), repeat=2):
        channels = _fuse(group, a, b)
        assert len(set(channels)) == len(channels)
        assert sum(group.irrep_dim(q) for q in channels) == group.irrep_dim(a) * group.irrep_dim(b)


@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
def test_abelian_irreps_have_dimension_one(group_name):
    """Every irrep of an Abelian group has dimension one."""
    group = make_group(group_name)
    assert group.is_abelian
    assert all(group.irrep_dim(q) == 1 for q in _charges(group_name))


# equality and validation

@pytest.mark.parametrize("group_name", GROUPS)
def test_charges_compare_and_validate(group_name):
    """Palette charges are valid, each equal to itself and to no other."""
    group = make_group(group_name)
    charges = _charges(group_name)
    for a, b in itertools.product(charges, repeat=2):
        assert group.equal(a, b) == (a == b)
    for q in charges:
        group.validate_charge(q)


@pytest.mark.parametrize("group_name", GROUPS)
def test_instances_of_a_group_are_equal(group_name):
    """Two instances of a group are equal, hash alike and share a name, and
    differ from every other group."""
    group = make_group(group_name)
    assert group == make_group(group_name)
    assert hash(group) == hash(make_group(group_name))
    assert {group: 1}[make_group(group_name)] == 1
    for other in GROUPS:
        if other != group_name:
            assert group != make_group(other)
            assert group.name != make_group(other).name


# =======================================================
#                    U1Group: arguments
# =======================================================

@pytest.mark.parametrize("charge", [3.5, "string", [1, 2]], ids=["float", "str", "list"])
def test_u1_rejects_a_charge_that_is_not_an_int(charge):
    """U(1) charges are integers."""
    with pytest.raises(TypeError, match="must be an int"):
        U1Group().validate_charge(charge)


# =======================================================
#                   U1Group: correctness
# =======================================================

def test_u1_rules():
    """U(1) charges add, negate under the dual, and are named `U1`."""
    group = U1Group()
    assert group.name == "U1"
    assert group.is_abelian is True
    assert group.neutral == 0
    assert [group.dual(q) for q in (4, -3, 0)] == [-4, 3, 0]
    assert [group.irrep_dim(q) for q in (0, 1, -5, 100)] == [1] * 4
    for qs, total in [((2, 3), 5), ((-1, 4), 3), ((2, 3, -5), 0), ((1, 2, 3, 4), 10), ((), 0)]:
        assert group.fuse_unique(*qs) == total
    assert group.equal(7, 7) and not group.equal(-1, 1)
    for q in (0, 5, -10):
        group.validate_charge(q)


# =======================================================
#                    Z2Group: arguments
# =======================================================

@pytest.mark.parametrize(
    "charge, error, match",
    [("1", TypeError, "must be an int"), (1.0, TypeError, "must be an int"),
     (2, ValueError, "must be 0 or 1"), (-1, ValueError, "must be 0 or 1"),
     (10, ValueError, "must be 0 or 1")],
)
def test_z2_rejects(charge, error, match):
    """Z2 charges are the integers 0 and 1."""
    with pytest.raises(error, match=match):
        Z2Group().validate_charge(charge)


# =======================================================
#                   Z2Group: correctness
# =======================================================

def test_z2_rules():
    """Z2 charges add modulo two, are self-dual, and are named `Z2`."""
    group = Z2Group()
    assert group.name == "Z2"
    assert group.is_abelian is True
    assert group.neutral == 0
    assert [group.dual(q) for q in (0, 1)] == [0, 1]
    assert [group.irrep_dim(q) for q in (0, 1)] == [1, 1]
    for qs in itertools.chain.from_iterable(itertools.product((0, 1), repeat=n) for n in range(4)):
        assert group.fuse_unique(*qs) == sum(qs) % 2
    assert group.equal(1, 1) and not group.equal(0, 1)
    for q in (0, 1):
        group.validate_charge(q)
