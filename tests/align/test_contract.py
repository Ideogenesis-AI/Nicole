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


"""Alignment of `contract` and `trace`.

A contraction pairs a random tensor with a partner that holds the flips of its indices,
of the same tags, in a drawn order, so every index of the one pairs with an index of
the other. A trace runs on a family extended by the flips of some of its indices, in a
drawn order. Both implementations visit the blocks in the same order and run the same
kernels, so the outcomes agree bit for bit, keys in order included.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from .harness import ENGINE, PROTOTYPE, Raised, assert_same_outcome, outcome_of
from .strategies import IndexSpec, build_index, seeds
from .test_tensor import DTYPES, assert_same, families, few


def flipped(spec: IndexSpec) -> IndexSpec:
    """The spec of the index of opposite direction, of the same sectors."""
    group, direction, sectors = spec
    return group, -direction, sectors


def tagged(
    nicole: ModuleType,
    family: Sequence[IndexSpec],
    itags: Sequence[str],
    seed: int,
    dtype: torch.dtype = torch.float64,
) -> Any:
    """The random tensor of a family with the given tags."""
    indices = [build_index(nicole, spec) for spec in family]
    return nicole.Tensor.random(indices, dtype=dtype, seed=seed, itags=list(itags))


@st.composite
def partners(draw: Callable) -> tuple[list[IndexSpec], list[int]]:
    """A family, and the order in which its partner holds the flips of its indices."""
    family = draw(families())
    return family, draw(st.permutations(range(len(family))))


def pair(
    nicole: ModuleType,
    family: list[IndexSpec],
    order: list[int],
    seeds: tuple[int, int],
    dtypes: tuple[torch.dtype, torch.dtype] = (torch.float64, torch.float64),
) -> tuple[Any, Any]:
    """A tensor of a family, and its partner of flipped indices in `order`."""
    itags = [f"t{axis}" for axis in range(len(family))]
    a = tagged(nicole, family, itags, seeds[0], dtypes[0])
    b = tagged(
        nicole, [flipped(family[i]) for i in order], [itags[i] for i in order], seeds[1], dtypes[1]
    )
    return a, b


# =======================================================
#                       contraction
# =======================================================

@few
@given(partners(), seeds, seeds, st.sampled_from(DTYPES), st.sampled_from(DTYPES))
def test_full_contraction(partnered, seed_a, seed_b, dtype_a, dtype_b):
    """Pairing every index automatically gives the same scalar, dtypes promoted alike."""
    family, order = partnered

    def recipe(nicole):
        a, b = pair(nicole, family, order, (seed_a, seed_b), (dtype_a, dtype_b))
        return nicole.contract(a, b)

    assert_same(recipe)


@few
@given(partners(), seeds, seeds, st.data())
def test_partial_contraction(partnered, seed_a, seed_b, data):
    """Excluding axes, or giving the pairs, contracts the rest alike, `perm` included."""
    family, order = partnered
    kept = data.draw(
        st.sets(st.sampled_from(range(len(family))), min_size=1, max_size=len(family) - 1)
    )
    contracted = [axis for axis in range(len(family)) if axis not in kept]
    axes = (contracted, [order.index(axis) for axis in contracted])
    perm = data.draw(st.permutations(range(2 * len(kept))))

    def recipe(nicole, **options):
        a, b = pair(nicole, family, order, (seed_a, seed_b))
        return nicole.contract(a, b, **options)

    assert_same(lambda nicole: recipe(nicole, excl=(sorted(kept), ())))
    assert_same(lambda nicole: recipe(nicole, axes=axes, perm=perm))
    if len(contracted) == 1:
        assert_same(lambda nicole: recipe(nicole, axes=(axes[0][0], axes[1][0])))


@few
@given(families(max_size=2), families(max_size=2), seeds, seeds)
def test_outer_product(left, right, seed_a, seed_b):
    """No pairs make the outer product alike, and indices of two groups are refused.

    The prototype refuses those as it builds the outcome when both groups are Abelian,
    and fails in its arithmetic otherwise; the engine refuses them before computing.
    """

    def recipe(nicole):
        a = tagged(nicole, left, ["a0", "a1"], seed_a)
        b = tagged(nicole, right, ["b0", "b1"], seed_b)
        return nicole.contract(a, b, axes=([], []))

    if left[0][0] == right[0][0]:
        assert_same(recipe)
        return
    assert isinstance(outcome_of(lambda: recipe(PROTOTYPE)), Raised)
    with pytest.raises(ValueError, match="All indices must share the same symmetry group"):
        recipe(ENGINE)


# =======================================================
#                          trace
# =======================================================

@st.composite
def traceable(draw: Callable) -> tuple[list[IndexSpec], list[str]]:
    """Indices of a family and the flips of some of them, in a drawn order, with tags
    that pair each flip with its index, leaving no single index untraced."""
    family = draw(families())
    count = 2 if len(family) == 2 else 1
    indices = list(family) + [flipped(spec) for spec in family[:count]]
    itags = [f"t{axis}" for axis in range(len(family))] + [f"t{axis}" for axis in range(count)]
    order = draw(st.permutations(range(len(indices))))
    return [indices[i] for i in order], [itags[i] for i in order]


@few
@given(traceable(), seeds, st.sampled_from(DTYPES))
def test_automatic_trace(spec, seed, dtype):
    """Tracing every pair agrees, down to a scalar."""
    family, itags = spec
    assert_same(lambda nicole: nicole.trace(tagged(nicole, family, itags, seed, dtype)))


@few
@given(traceable(), seeds, st.data())
def test_given_and_excluded_trace(spec, seed, data):
    """Tracing the pairs given, one after the other, or all but those excluded, agrees."""
    family, itags = spec
    pairs = [
        (itags.index(itag), len(itags) - 1 - itags[::-1].index(itag))
        for itag in dict.fromkeys(itags)
        if itags.count(itag) == 2
    ]
    pairs = data.draw(st.permutations(pairs))

    def recipe(nicole, **options):
        return nicole.trace(tagged(nicole, family, itags, seed), **options)

    assert_same(lambda nicole: recipe(nicole, axes=pairs))
    assert_same(lambda nicole: recipe(nicole, axes=pairs[0]))
    if len(pairs) > 1:
        tag = itags[pairs[0][0]]
        assert_same(lambda nicole: recipe(nicole, excl=tag))
        assert_same(lambda nicole: recipe(nicole, excl=[pairs[0][1]]))


# =======================================================
#                         refusals
# =======================================================

def u1_pair(nicole: ModuleType, itags: Sequence[str], directions=(1, -1)) -> Any:
    """A U(1) tensor of two indices of the given tags and directions."""
    group = nicole.U1Group()
    sectors = (nicole.Sector(0, 1), nicole.Sector(1, 2))
    indices = [nicole.Index(nicole.Direction(d), group, sectors) for d in directions]
    return nicole.Tensor.random(indices, seed=0, itags=list(itags))


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda n, a, b: n.contract(a, b, axes=(0, 1), excl=((), ())), id="both"),
        pytest.param(lambda n, a, b: n.contract(a, b, axes=(0, 1, 2)), id="axes length"),
        pytest.param(lambda n, a, b: n.contract(a, b, axes=([1], [])), id="axes lengths"),
        pytest.param(lambda n, a, b: n.contract(a, b, axes=(2, 0)), id="axis of A"),
        pytest.param(lambda n, a, b: n.contract(a, b, axes=(1, -1)), id="axis of B"),
        pytest.param(lambda n, a, b: n.contract(a, b, axes=(0, 0)), id="itags"),
        pytest.param(lambda n, a, b: n.contract(a, a, axes=(1, 1)), id="direction"),
        pytest.param(lambda n, a, b: n.contract(a, b, excl=((1,),)), id="excl length"),
        pytest.param(lambda n, a, b: n.contract(a, b, excl=((1,), ())), id="excluded"),
        pytest.param(lambda n, a, b: n.contract(a, a), id="no pairs"),
        pytest.param(lambda n, a, b: n.trace(a, axes=(0, 1), excl=0), id="trace both"),
        pytest.param(lambda n, a, b: n.trace(a), id="no trace pairs"),
        pytest.param(lambda n, a, b: n.trace(a, excl="x"), id="excluded tag"),
        pytest.param(lambda n, a, b: n.trace(a, excl=2), id="excluded axis"),
        pytest.param(lambda n, a, b: n.trace(a, axes=(0, 0)), id="trace direction"),
    ],
)
def test_refusals(call):
    """A malformed contraction or trace is refused alike, message included."""

    def recipe(nicole):
        a = u1_pair(nicole, ["i", "j"])
        b = u1_pair(nicole, ["j", "k"], directions=(-1, 1))
        return call(nicole, a, b)

    assert_same_outcome(recipe)


def test_ambiguous_pairs_are_refused_alike():
    """An index that pairs with two is refused alike, for a contraction and a trace."""

    def contraction(nicole):
        return nicole.contract(u1_pair(nicole, ["j", "k"]), u1_pair(nicole, ["j", "j"], (-1, -1)))

    def trace(nicole):
        group = nicole.U1Group()
        index = nicole.Index(nicole.Direction.OUT, group, (nicole.Sector(0, 1),))
        indices = [index, index.flip(), index.flip(), index]
        tensor = nicole.Tensor.random(indices, seed=0, itags=["i", "i", "i", "j"])
        return nicole.trace(tensor)

    assert_same_outcome(contraction)
    assert_same_outcome(trace)
