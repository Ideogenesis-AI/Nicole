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


"""Tests for `ProductGroup`, a product of independent symmetries.

The arguments section holds the construction rules, the refusals and the
validation of charges. The correctness section checks that every operation of a
product is that of its components, slot by slot, over products of two and three
components with and without SU(2), then gives worked examples. The axioms shared
by every group live in `test_group_elem.py`.
"""

import itertools
import math

import pytest

# isort: off
from nicole.symmetry.abelian import U1Group, Z2Group
from nicole.symmetry.unitary import SU2Group
from nicole.symmetry.product import ProductGroup
# isort: on

from ..utils import OpaqueGroup

PRODUCTS = {
    "U1xU1": [U1Group, U1Group],
    "U1xZ2": [U1Group, Z2Group],
    "Z2xU1": [Z2Group, U1Group],
    "U1xU1xZ2": [U1Group, U1Group, Z2Group],
    "U1xSU2": [U1Group, SU2Group],
    "Z2xSU2": [Z2Group, SU2Group],
    "U1xZ2xSU2": [U1Group, Z2Group, SU2Group],
}

# Sample charges of each component type.
_SAMPLES = {U1Group: (-2, 0, 1, 3), Z2Group: (0, 1), SU2Group: (0, 1, 2, 3)}


def _product(name):
    """The product group of `name`."""
    return ProductGroup([factory() for factory in PRODUCTS[name]])


def _components(group):
    """The components of `group`, in order."""
    return [group.get_component(i) for i in range(group.num_components)]


def _charges(name):
    """Product charges that cycle through the samples of each component."""
    samples = [_SAMPLES[factory] for factory in PRODUCTS[name]]
    return [tuple(s[i % len(s)] for s in samples) for i in range(max(map(len, samples)))]


def _componentwise_channels(group, *qs):
    """Channels of a fusion, assembled from the fusion of each component."""
    per_slot = []
    for i, component in enumerate(_components(group)):
        slot = tuple(q[i] for q in qs)
        if component.is_abelian:
            per_slot.append((component.fuse_unique(*slot),))
        else:
            per_slot.append(component.fuse_channels(*slot))
    return set(itertools.product(*per_slot))


def _mock_unitary():
    """A minimal unitary group, defined on the prototype base class."""
    from nicole.symmetry.base import UnitaryGroup

    class MockUnitary(UnitaryGroup):
        @property
        def name(self):
            return "SU2"

        @property
        def neutral(self):
            return 0

        def dual(self, q):
            return q

        def irrep_dim(self, q):
            return 1

        def fuse_channels(self, q1, q2):
            return (0, 1, 2)

        def equal(self, a, b):
            return a == b

        def validate_charge(self, q):
            pass

    return MockUnitary()


# =======================================================
#                 ProductGroup: arguments
# =======================================================

# construction

@pytest.mark.parametrize("name", list(PRODUCTS))
def test_product_keeps_its_components(name):
    """A product lists its components, joins their names, and has a neutral
    charge of one neutral entry per component."""
    group = _product(name)
    factories = PRODUCTS[name]
    assert group.num_components == len(factories)
    assert [type(c) for c in _components(group)] == factories
    assert group.name == "×".join(factory().name for factory in factories)
    assert group.neutral == tuple(factory().neutral for factory in factories)
    assert group.is_abelian == (SU2Group not in factories)


def test_product_get_component_rejects_an_index_out_of_range():
    """Components are numbered from zero."""
    group = _product("U1xZ2")
    for i in (2, -1):
        with pytest.raises(IndexError, match="out of range"):
            group.get_component(i)


# refusals

@pytest.mark.parametrize(
    "components, error, match",
    [
        (list, ValueError, "at least one component"),
        (lambda: [U1Group(), _product("U1xZ2")], TypeError, "Nested ProductGroups are not allowed"),
        (lambda: [_product("U1xZ2"), U1Group()], TypeError, "Nested ProductGroups are not allowed"),
        (lambda: [U1Group(), "Z2"], TypeError, "is not a SymmetryGroup instance"),
        (lambda: [SU2Group(), SU2Group()], ValueError, "at most one UnitaryGroup component"),
    ],
    ids=["empty", "nested-last", "nested-first", "not-a-group", "two-unitary"],
)
def test_product_rejects(components, error, match):
    """A product needs components, none of them products, all groups, and at most
    one unitary group."""
    with pytest.raises(error, match=match):
        ProductGroup(components())


@pytest.mark.proto_only
def test_product_rejects_an_unclassified_group():
    """Each component is Abelian or unitary."""
    with pytest.raises(TypeError, match="must be AbelianGroup or UnitaryGroup"):
        ProductGroup([U1Group(), OpaqueGroup()])


@pytest.mark.proto_only
def test_product_places_a_unitary_group_last():
    """Any unitary group, not only SU(2), must be the last component."""
    assert ProductGroup([U1Group(), _mock_unitary()]).num_components == 2
    with pytest.raises(ValueError, match="must be the last component"):
        ProductGroup([_mock_unitary(), U1Group()])


# validation of charges

@pytest.mark.parametrize(
    "charge, error, match",
    [
        (5, TypeError, "must be a tuple"),
        ([2, 3], TypeError, "must be a tuple"),
        ((1,), ValueError, "length.*does not match"),
        ((1, 2, 3), ValueError, "length.*does not match"),
        ((3, 2), ValueError, "Invalid charge for component"),
        ((3.5, 0), ValueError, "Invalid charge for component"),
    ],
    ids=["int", "list", "short", "long", "bad-Z2", "bad-U1"],
)
def test_product_validate_charge_rejects(charge, error, match):
    """A product charge is a tuple of one valid charge per component."""
    with pytest.raises(error, match=match):
        _product("U1xZ2").validate_charge(charge)


@pytest.mark.parametrize("name", list(PRODUCTS))
def test_product_validate_charge_accepts_valid_charges(name):
    """Tuples of valid component charges pass."""
    group = _product(name)
    for q in _charges(name):
        group.validate_charge(q)


# =======================================================
#                ProductGroup: correctness
# =======================================================

# slot by slot

@pytest.mark.parametrize("name", list(PRODUCTS))
def test_product_operations_are_componentwise(name):
    """Dual, irrep dimension and equality act on each slot; the irrep dimension
    is the product over the slots."""
    group = _product(name)
    components = _components(group)
    for q in _charges(name):
        assert group.dual(q) == tuple(c.dual(x) for c, x in zip(components, q))
        assert group.irrep_dim(q) == math.prod(c.irrep_dim(x) for c, x in zip(components, q))
    for a, b in itertools.product(_charges(name), repeat=2):
        assert group.equal(a, b) == (a == b)


@pytest.mark.parametrize("name", list(PRODUCTS))
@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_product_fusion_is_componentwise(name, count):
    """The channels of a fusion are the products of the channels of each slot; an
    Abelian product fuses to one channel, also reported by `fuse_unique`."""
    group = _product(name)
    charges = _charges(name)
    for qs in itertools.product(charges, repeat=count):
        channels = group.fuse_channels(*qs)
        assert set(channels) == _componentwise_channels(group, *qs)
        if group.is_abelian:
            assert channels == (group.fuse_unique(*qs),)


@pytest.mark.parametrize("name", ["U1xSU2", "Z2xSU2", "U1xZ2xSU2"])
def test_generic_product_has_no_unique_fusion(name):
    """A product with SU(2) refuses `fuse_unique`."""
    group = _product(name)
    with pytest.raises(TypeError, match="non-Abelian component"):
        group.fuse_unique(group.neutral, group.neutral)


# examples

@pytest.mark.parametrize(
    "name, qs, channels",
    [
        ("U1xU1", ((2, 3), (1, -1)), ((3, 2),)),
        ("U1xU1", ((1, 2), (3, 4), (5, 6)), ((9, 12),)),
        ("U1xU1", ((2, -1), (-1, 3), (-1, -2)), ((0, 0),)),
        ("U1xZ2", ((1, 1), (2, 1)), ((3, 0),)),
        ("U1xZ2", ((-5, 0), (5, 1)), ((0, 1),)),
        ("U1xZ2", ((1, 1), (2, 1), (-1, 0), (3, 1)), ((5, 1),)),
        ("U1xSU2", ((1, 1), (0, 1)), ((1, 0), (1, 2))),
        ("U1xSU2", ((1, 1), (0, 1), (2, 1)), ((3, 1), (3, 3))),
        ("U1xSU2", ((3, 2),), ((3, 2),)),
    ],
)
def test_product_fusion_examples(name, qs, channels):
    """Worked examples of fusion in products."""
    assert _product(name).fuse_channels(*qs) == channels


@pytest.mark.parametrize(
    "name, charge, dual, irrep_dim",
    [("U1xU1", (-1, 5), (1, -5), 1), ("U1xZ2", (3, 1), (-3, 1), 1),
     ("U1xSU2", (-3, 3), (3, 3), 4), ("Z2xSU2", (1, 2), (1, 2), 3)],
)
def test_product_dual_and_dimension_examples(name, charge, dual, irrep_dim):
    """Worked examples of duals and irrep dimensions in products."""
    group = _product(name)
    assert group.dual(charge) == dual
    assert group.irrep_dim(charge) == irrep_dim


# equality and hashing

def test_products_compare_by_their_components_in_order():
    """Products are equal, and hash alike, when their components match in order."""
    assert _product("U1xZ2") == _product("U1xZ2")
    assert _product("U1xZ2") != _product("U1xU1")
    assert _product("U1xZ2") != _product("Z2xU1")
    table = {_product("U1xZ2"): "first", _product("U1xU1"): "second"}
    assert table[_product("U1xZ2")] == "first"
