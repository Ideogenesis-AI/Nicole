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


"""Alignment of the symmetry groups: every method, on valid and malformed charges.

Groups and charges are drawn from the strategies of `strategies`, whose docstring
describes the three domains of charges and why each is bounded as it is.
"""

from __future__ import annotations

from hypothesis import assume, given
from hypothesis import strategies as st

from .harness import ENGINE, PROTOTYPE, assert_refused_alike, assert_same_outcome
from .strategies import (
    ELEMENTARY,
    Spec,
    build,
    charges,
    foreign,
    product_specs,
    spec_and_charges,
    specs,
    valid_charges,
)


def offers(spec: Spec, method: str) -> bool:
    """Whether the group of a spec has a method, in the prototype."""
    return hasattr(build(PROTOTYPE, spec), method)


# =======================================================
#                       construction
# =======================================================

@given(st.lists(st.sampled_from(ELEMENTARY + ("ProductGroup", "str")), max_size=4))
def test_product_construction(names):
    """Any list of components is accepted or refused alike, for the same reason."""

    def recipe(nicole):
        components = []
        for name in names:
            if name == "ProductGroup":
                components.append(nicole.ProductGroup([nicole.U1Group()]))
            elif name == "str":
                components.append(name)
            else:
                components.append(getattr(nicole, name)())
        return repr(nicole.ProductGroup(components))

    assert_same_outcome(recipe)


@given(specs)
def test_properties(spec):
    """Name, neutral charge, Abelian flag, and text form agree."""
    assert_same_outcome(lambda nicole: build(nicole, spec).name)
    assert_same_outcome(lambda nicole: build(nicole, spec).neutral)
    assert_same_outcome(lambda nicole: build(nicole, spec).is_abelian)
    assert_same_outcome(lambda nicole: repr(build(nicole, spec)))


@given(product_specs, st.integers(-5, 5))
def test_product_components(spec, i):
    """The components of a product are reported alike, in range or not."""
    assert_same_outcome(lambda nicole: build(nicole, spec).num_components)
    assert_same_outcome(lambda nicole: repr(build(nicole, spec).components))
    assert_same_outcome(lambda nicole: repr(build(nicole, spec).get_component(i)))


@given(specs)
def test_fusion_methods_are_offered_alike(spec):
    """A group has `fuse_unique` and `fuse_channels` in the engine where it has in the prototype."""
    for method in ("fuse_unique", "fuse_channels"):
        assert hasattr(build(ENGINE, spec), method) == offers(spec, method), method


@given(specs, specs)
def test_group_equality(a, b):
    """Two groups are equal in the engine exactly when they are in the prototype."""
    assert_same_outcome(lambda nicole: build(nicole, a) == build(nicole, b))


# =======================================================
#                        validation
# =======================================================

@given(st.data())
def test_validate_charge(data):
    """Any value is accepted or refused alike, with the same message."""
    spec = data.draw(specs)
    q = data.draw(charges(spec) | foreign | st.booleans())
    assert_same_outcome(lambda nicole: build(nicole, spec).validate_charge(q))


@given(st.data())
def test_valid_charges_are_valid(data):
    """The valid domain of the strategies is the one both implementations accept."""
    spec = data.draw(specs)
    q = data.draw(valid_charges(spec))
    for nicole in (PROTOTYPE, ENGINE):
        build(nicole, spec).validate_charge(q)


# =======================================================
#              charge arithmetic on integers
# =======================================================

@given(spec_and_charges(min_size=1, max_size=1))
def test_dual(case):
    """`dual` agrees on valid and lattice charges."""
    spec, (q,) = case
    assert_same_outcome(lambda nicole: build(nicole, spec).dual(q))


@given(spec_and_charges(min_size=1, max_size=1))
def test_irrep_dim(case):
    """`irrep_dim` agrees on valid and lattice charges."""
    spec, (q,) = case
    assert_same_outcome(lambda nicole: build(nicole, spec).irrep_dim(q))


@given(spec_and_charges(min_size=2, max_size=2))
def test_equal(case):
    """`equal` agrees on valid and lattice charges."""
    spec, (a, b) = case
    assert_same_outcome(lambda nicole: build(nicole, spec).equal(a, b))


@given(spec_and_charges())
def test_fuse_unique(case):
    """`fuse_unique` agrees on valid and lattice charges, where a group offers it."""
    spec, qs = case
    assume(offers(spec, "fuse_unique"))
    assert_same_outcome(lambda nicole: build(nicole, spec).fuse_unique(*qs))


@given(spec_and_charges())
def test_fuse_channels(case):
    """`fuse_channels` agrees on valid and lattice charges, where a group offers it."""
    spec, qs = case
    assume(offers(spec, "fuse_channels"))
    assert_same_outcome(lambda nicole: build(nicole, spec).fuse_channels(*qs))


# =======================================================
#           charge arithmetic on foreign values
# =======================================================

@given(specs, foreign)
def test_dual_of_a_foreign_value(spec, q):
    """Where the prototype fails to compute a dual, the engine fails alike."""
    assert_refused_alike(lambda nicole: build(nicole, spec).dual(q))


@given(specs, foreign)
def test_irrep_dim_of_a_foreign_value(spec, q):
    """Where the prototype fails to compute a dimension, the engine fails alike."""
    assert_refused_alike(lambda nicole: build(nicole, spec).irrep_dim(q))


@given(specs, st.lists(foreign, min_size=1, max_size=3))
def test_unique_fusion_of_foreign_values(spec, qs):
    """Where the prototype fails to fuse to one charge, the engine fails alike."""
    assert_refused_alike(lambda nicole: build(nicole, spec).fuse_unique(*qs))


@given(specs, st.lists(foreign, min_size=1, max_size=3))
def test_channel_fusion_of_foreign_values(spec, qs):
    """Where the prototype fails to fuse to channels, the engine fails alike."""
    assert_refused_alike(lambda nicole: build(nicole, spec).fuse_channels(*qs))
