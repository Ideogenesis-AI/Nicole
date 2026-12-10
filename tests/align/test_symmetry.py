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

A group is described by a spec, the name of an elementary group or a tuple of such
names for a product, and built in each implementation from it. Charges are drawn
from three domains:

- Valid charges, which `validate_charge` accepts.
- Lattice charges: integers, or tuples of them, that a group may still reject, such
  as a negative SU(2) label or a tuple of the wrong length. The prototype computes on
  them all the same, and the engine must reproduce it, exceptions included.

  A product of exactly two components is the exception. The prototype replaces its
  `dual` and fusion methods by specialized ones there, which agree with the generic
  methods only on tuples of the right length with nonnegative SU(2) labels. The
  engine has the generic methods alone, so lattice charges of a pair stay within
  that range.
- Foreign values, which are not integers at all. The prototype computes on them as
  far as Python lets it, and raises whatever its arithmetic meets, such as an
  `IndexError` from indexing an empty string. The engine reads a charge before
  computing, and refuses a value of the wrong form with a `TypeError`. Where the
  prototype raises, the engine must raise too, an exception of the same class or a
  `TypeError`.

The integers stay well inside 64 bits, where the arithmetic of both agrees.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any, Callable, Union

from hypothesis import assume, given, reject
from hypothesis import strategies as st

from .harness import ENGINE, PROTOTYPE, Raised, assert_same_outcome, outcome_of

Spec = Union[str, tuple]

ABELIAN = ("U1Group", "Z2Group")
ELEMENTARY = ABELIAN + ("SU2Group",)

# Bounds of the integers in charges, far enough from 64 bits that no sum of a
# few of them overflows.
BOUND = 2**40


def build(nicole: ModuleType, spec: Spec) -> Any:
    """Build the group a spec describes, in one implementation."""
    if isinstance(spec, str):
        return getattr(nicole, spec)()
    return nicole.ProductGroup([getattr(nicole, name)() for name in spec])


# Strategies

# Products the prototype accepts: Abelian components, then at most one SU(2).
product_specs = st.one_of(
    st.lists(st.sampled_from(ABELIAN), min_size=1, max_size=4).map(tuple),
    st.lists(st.sampled_from(ABELIAN), max_size=3).map(lambda abelian: (*abelian, "SU2Group")),
)

specs = st.one_of(st.sampled_from(ELEMENTARY), product_specs)


def valid_charges(spec: Spec) -> st.SearchStrategy:
    """Charges the group of a spec accepts."""
    elementary = {
        "U1Group": st.integers(-BOUND, BOUND),
        "Z2Group": st.sampled_from([0, 1]),
        "SU2Group": st.integers(0, 40),
    }
    if isinstance(spec, str):
        return elementary[spec]
    return st.tuples(*(elementary[name] for name in spec))


def lattice_charges(spec: Spec) -> st.SearchStrategy:
    """Integer charges of the form of a spec, and of nearby lengths for a product.

    SU(2) labels stay small, since the channels of a fusion number about as many as
    the labels are large.
    """
    small = st.integers(-6, 40)
    entries = {
        "U1Group": st.integers(-BOUND, BOUND) | small,
        "Z2Group": st.integers(-BOUND, BOUND) | small,
        "SU2Group": small,
    }
    if isinstance(spec, str):
        return entries[spec]
    if len(spec) == 2:
        entries["SU2Group"] = st.integers(0, 40)
        return st.tuples(*(entries[name] for name in spec))
    # A tuple of another length shifts entries across components, and a product
    # with SU(2) reads its last entry as the label, so every entry stays small.
    return st.tuples(*(entries[name] for name in spec)) | st.lists(
        small, min_size=len(spec) - 1, max_size=len(spec) + 1
    ).map(tuple)


def charges(spec: Spec) -> st.SearchStrategy:
    """Valid charges of a spec, mixed with lattice ones."""
    return valid_charges(spec) | lattice_charges(spec)


# Values that are neither integers nor tuples of them.
foreign = st.one_of(
    st.none(),
    st.text(max_size=3),
    st.lists(st.integers(-3, 3), max_size=2),
    st.tuples(st.text(max_size=1)),
    st.tuples(st.integers(0, 1), st.none()),
)


@st.composite
def spec_and_charges(draw: Callable, min_size: int = 0, max_size: int = 4) -> tuple:
    """A spec with a list of its charges."""
    spec = draw(specs)
    return spec, tuple(draw(st.lists(charges(spec), min_size=min_size, max_size=max_size)))


def assert_refused_alike(recipe: Callable[[ModuleType], object]) -> None:
    """Require the engine to refuse a recipe on a foreign value where the prototype does."""
    prototype = outcome_of(lambda: recipe(PROTOTYPE))
    if not isinstance(prototype, Raised):
        reject()
    engine = outcome_of(lambda: recipe(ENGINE))
    assert isinstance(engine, Raised), f"engine {engine!r}, prototype {prototype!r}"
    assert engine.exception in (prototype.exception, TypeError), (
        f"engine {engine!r}, prototype {prototype!r}"
    )


def offers(spec: Spec, method: str) -> bool:
    """Whether the group of a spec has a method, in the prototype."""
    return hasattr(build(PROTOTYPE, spec), method)


# Construction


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


# Validation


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


# Charge arithmetic on integers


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


# Charge arithmetic on foreign values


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
