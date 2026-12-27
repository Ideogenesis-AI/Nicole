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


"""Alignment of `Index` and of the functions that fuse, split, and merge indices.

An index of the engine and one of the prototype are instances of different classes, so
recipes compare what an index exposes, through `describe`. Indices are drawn as specs
by the strategies of `strategies`, and built in each implementation from them.

Valid and lattice charges reach the validation of an index, which must accept or refuse
them alike, with the same message. Foreign values are refused by both, by the engine
possibly with a `TypeError` of its own. The fusion, splitting, and union of indices run
on valid charges, since no index carries any other. Booleans are left out: they are
valid integer charges, but the prototype shows them as `True` and `False` in the text
of an index, where the engine shows their values.
"""

from __future__ import annotations

from typing import Any
from collections.abc import Callable

from hypothesis import given
from hypothesis import strategies as st

from .harness import assert_refused_alike, assert_same_outcome
from .strategies import (
    IndexSpec,
    build_index,
    charges,
    dims,
    directions,
    foreign,
    index_specs,
    specs,
)


def describe(index: Any) -> tuple:
    """What an index exposes, as plain values comparable across implementations."""
    return (
        repr(index.direction),
        index.group.name,
        tuple((sector.charge, sector.dim) for sector in index.sectors),
        index.dim,
        index.num_states,
        list(index.sector_dim_map().items()),
        index.charges(),
        str(index),
        repr(index),
    )


# =======================================================
#                        strategies
# =======================================================

@st.composite
def index_families(draw: Callable, min_size: int = 1, max_size: int = 3) -> list[IndexSpec]:
    """Indices of one group, each of a few sectors."""
    group = draw(specs)
    return draw(st.lists(index_specs(group, max_size=3), min_size=min_size, max_size=max_size))


# =======================================================
#                       construction
# =======================================================

@given(st.data())
def test_construction(data):
    """Any sectors of valid and lattice charges, duplicates included, are accepted or
    refused alike, with the same message."""
    group = data.draw(specs)
    sectors = data.draw(st.lists(st.tuples(charges(group), dims), max_size=4))
    spec = (group, data.draw(directions), tuple(sectors))
    assert_same_outcome(lambda nicole: describe(build_index(nicole, spec)))


@given(st.data())
def test_construction_with_a_foreign_charge(data):
    """A sector of a foreign value is refused where the prototype refuses it."""
    group, direction, sectors = data.draw(index_specs())
    position = data.draw(st.integers(0, len(sectors)))
    charge = data.draw(foreign)
    sectors = (*sectors[:position], (charge, 1), *sectors[position:])
    assert_refused_alike(lambda nicole: build_index(nicole, (group, direction, sectors)))


@given(index_specs(), index_specs())
def test_equality(a, b):
    """Two indices are equal in the engine exactly when they are in the prototype."""
    assert_same_outcome(lambda nicole: build_index(nicole, a) == build_index(nicole, b))
    assert_same_outcome(lambda nicole: build_index(nicole, a) == build_index(nicole, a))


# =======================================================
#                         methods
# =======================================================

@given(index_specs())
def test_flip_and_dual(spec):
    """`flip` and `dual` agree."""
    assert_same_outcome(lambda nicole: describe(build_index(nicole, spec).flip()))
    assert_same_outcome(lambda nicole: describe(build_index(nicole, spec).dual()))


# =======================================================
#                        functions
# =======================================================

@given(directions, index_families(min_size=0))
def test_combine_indices(direction, family):
    """A fusion of indices of one group agrees, or is refused alike."""

    def recipe(nicole):
        parts = [build_index(nicole, spec) for spec in family]
        return describe(nicole.index.combine_indices(nicole.Direction(direction), *parts))

    assert_same_outcome(recipe)


@given(directions, index_specs(), index_specs())
def test_combine_indices_of_any_groups(direction, a, b):
    """A fusion of two indices of possibly different groups agrees, or is refused alike."""

    def recipe(nicole):
        parts = (build_index(nicole, a), build_index(nicole, b))
        return describe(nicole.index.combine_indices(nicole.Direction(direction), *parts))

    assert_same_outcome(recipe)


@given(st.data())
def test_split_index_of_a_fusion(data):
    """The parts of a fusion split it alike, in either direction of the parent."""
    family = data.draw(index_families())
    fused_direction, parent_direction = data.draw(directions), data.draw(directions)

    def recipe(nicole):
        parts = [build_index(nicole, spec) for spec in family]
        parent = nicole.index.combine_indices(nicole.Direction(fused_direction), *parts)
        if parent_direction != fused_direction:
            parent = parent.flip()
        return [describe(part) for part in nicole.index.split_index(parent, parts)]

    assert_same_outcome(recipe)


@given(st.data())
def test_split_index_of_any_parent(data):
    """Parts that may not fuse into a parent are accepted or refused alike."""
    family = data.draw(index_families())
    parent = data.draw(index_specs(family[0][0]))

    def recipe(nicole):
        parts = [build_index(nicole, spec) for spec in family]
        return [
            describe(part) for part in nicole.index.split_index(build_index(nicole, parent), parts)
        ]

    assert_same_outcome(recipe)


# Mostly true, so a drawn pair of indices mostly merges.
mostly = st.sampled_from([True, True, True, False])


@given(st.data())
def test_union_indices(data):
    """A union agrees, or is refused alike, for indices that may differ in group, direction,
    and the dimensions of shared charges."""
    group, direction, sectors = data.draw(index_specs())
    other_group = group if data.draw(mostly) else data.draw(specs)
    _, other_direction, other_sectors = data.draw(index_specs(other_group))
    if data.draw(mostly):
        other_direction = direction
    if other_group == group and sectors:
        # Charges shared with the first index, mostly of the same dimension.
        shared = data.draw(st.lists(st.sampled_from(sectors), unique=True))
        resized = [(charge, dim if data.draw(mostly) else dim + 1) for charge, dim in shared]
        known = {charge for charge, _ in resized}
        other_sectors = (*resized, *(s for s in other_sectors if s[0] not in known))
    a = (group, direction, sectors)
    b = (other_group, other_direction, tuple(other_sectors))

    def recipe(nicole):
        return describe(nicole.index.union_indices(build_index(nicole, a), build_index(nicole, b)))

    assert_same_outcome(recipe)
