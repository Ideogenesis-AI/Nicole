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


"""Alignment of the functions of `maneuver`.

Tensors are the random tensors of the alignment of `Tensor`, and the bonds of `capcup`
the pairs of the alignment of `contract`. Every function copies, selects, or places the
blocks it is given, so the outcomes agree bit for bit, keys in order included.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any, Callable, Dict, List, Tuple

import pytest
import torch
from hypothesis import assume, given
from hypothesis import strategies as st

from .harness import ENGINE, PROTOTYPE, Raised, assert_same_outcome, on_both, outcome_of
from .strategies import IndexSpec, build_index, directions, seeds, specs
from .test_contract import pair, partners, tagged, traceable, u1_pair
from .test_tensor import (
    DTYPES,
    assert_same,
    assert_same_tensor,
    families,
    few,
    random_tensor,
    small_index,
)


def block_count(family: List[IndexSpec], seed: int) -> int:
    """The number of blocks of the random tensor of a family."""
    return len(random_tensor(PROTOTYPE, family, seed).data)


def assert_same_tensors(recipe: Callable[[ModuleType], Tuple[Any, ...]]) -> None:
    """Require a recipe of several tensors to give the same tensors on both."""
    prototype, engine = on_both(recipe)
    assert len(engine) == len(prototype)
    for expected, actual in zip(prototype, engine):
        assert_same_tensor(expected, actual)


# Copies


@few
@given(families(), seeds, st.sampled_from(DTYPES), st.data())
def test_conj_transpose_and_permute(family, seed, dtype, data):
    """The functional forms give the same copies."""
    order = data.draw(st.permutations(range(len(family))))
    assert_same(lambda nicole: nicole.conj(random_tensor(nicole, family, seed, dtype)))
    assert_same(lambda nicole: nicole.transpose(random_tensor(nicole, family, seed, dtype)))
    assert_same(lambda nicole: nicole.permute(random_tensor(nicole, family, seed, dtype), order))


@few
@given(families(), seeds, seeds, st.sampled_from([0.0, 1e-9, 1e-6, 1e-3]))
def test_allclose(family, seed_a, seed_b, scale):
    """Two tensors are close alike, for a perturbation of each size and another seed."""

    def recipe(nicole, rtol=1e-5, atol=1e-8):
        a = random_tensor(nicole, family, seed_a)
        b = a * (1 + scale)
        return nicole.allclose(a, b, rtol, atol)

    assert_same_outcome(recipe)
    assert_same_outcome(lambda nicole: recipe(nicole, rtol=0.0, atol=0.0))
    assert_same_outcome(
        lambda nicole: nicole.allclose(
            random_tensor(nicole, family, seed_a), random_tensor(nicole, family, seed_b)
        )
    )


@few
@given(families(), seeds, st.data())
def test_filter_blocks(family, seed, data):
    """Selecting blocks by their ids, in a drawn order, prunes the sectors alike."""
    count = block_count(family, seed)
    assume(count > 0)
    ids = data.draw(st.lists(st.integers(1, count), min_size=1, max_size=count, unique=True))
    assert_same(lambda nicole: nicole.filter_blocks(random_tensor(nicole, family, seed), ids))
    assert_same(lambda nicole: nicole.filter_blocks(random_tensor(nicole, family, seed), ids[0]))


# Direct sums


@few
@given(families(), seeds, seeds, st.data())
def test_oplus(family, seed_a, seed_b, data):
    """The direct sum along drawn axes, by position or by tag, agrees.

    The other axes of both operands are the same, so every subset of axes that is not
    empty is a valid sum. The keys of a sum come in an order of their own on each side,
    so they are compared as sets.
    """
    axes = data.draw(st.lists(st.sampled_from(range(len(family))), min_size=1, unique=True))
    by_tag = [f"t{axis}" for axis in axes]

    def recipe(nicole, axes):
        a = random_tensor(nicole, family, seed_a)
        b = random_tensor(nicole, family, seed_b)
        return nicole.oplus(a, b, axes)

    assert_same(lambda nicole: recipe(nicole, None), ordered=False)
    assert_same(lambda nicole: recipe(nicole, axes), ordered=False)
    assert_same(lambda nicole: recipe(nicole, by_tag), ordered=False)


# Diagonal matrices


@st.composite
def spectra(draw: Callable) -> Tuple[IndexSpec, Dict[Any, List[float]]]:
    """A bond index and nonzero diagonals for a drawn subset of its sectors."""
    bond = draw(small_index(draw(specs)))
    sectors = draw(st.lists(st.sampled_from(bond[2]), min_size=1, unique=True))
    entries = st.floats(0.1, 10.0) | st.floats(-10.0, -0.1)
    diagonals = {
        charge: draw(st.lists(entries, min_size=dim, max_size=dim)) for charge, dim in sectors
    }
    return bond, diagonals


def diagonal(nicole: ModuleType, bond: IndexSpec, diagonals, dtype=None, **options) -> Any:
    """The diagonal matrix of the given diagonals on a bond."""
    blocks = {(charge, charge): torch.tensor(values) for charge, values in diagonals.items()}
    return nicole.diag(blocks, build_index(nicole, bond), dtype=dtype, **options)


@few
@given(spectra(), st.sampled_from([None, *DTYPES]))
def test_diag_and_inv(spectrum, dtype):
    """A diagonal matrix and its inverse agree, of each dtype and of given tags."""
    bond, diagonals = spectrum
    assert_same(lambda nicole: diagonal(nicole, bond, diagonals, dtype))
    assert_same(lambda nicole: diagonal(nicole, bond, diagonals, dtype, itags=("l", "r")))
    assert_same(lambda nicole: nicole.inv(diagonal(nicole, bond, diagonals, dtype)))


# Merging axes


@few
@given(families(min_size=3), seeds, directions, st.data())
def test_merge_axes(family, seed, direction, data):
    """Merging two drawn axes of three, in a drawn order, gives the same tensor and
    isometry."""
    axes = data.draw(st.lists(st.sampled_from(range(3)), min_size=2, max_size=2, unique=True))
    by_tag = [f"t{axis}" for axis in axes]

    def recipe(nicole, axes, **options):
        tensor = random_tensor(nicole, family, seed)
        return nicole.merge_axes(tensor, axes, direction=nicole.Direction(direction), **options)

    assert_same_tensors(lambda nicole: recipe(nicole, axes))
    assert_same_tensors(lambda nicole: recipe(nicole, by_tag, merged_tag="m"))


# Inverting bonds


@few
@given(partners(), seeds, seeds, st.data())
def test_capcup(partnered, seed_a, seed_b, data):
    """Inverting a bond between two tensors changes both alike."""
    family, order = partnered
    axis_a = data.draw(st.sampled_from(range(len(family))))
    axis_b = order.index(axis_a)

    def recipe(nicole):
        a, b = pair(nicole, family, order, (seed_a, seed_b))
        nicole.capcup(a, axis_a, b, axis_b)
        return a, b

    assert_same_tensors(recipe)


@few
@given(traceable(), seeds, st.data())
def test_capcup_within_a_tensor(spec, seed, data):
    """Inverting a bond between two axes of one tensor changes it alike."""
    family, itags = spec
    paired = [itag for itag in dict.fromkeys(itags) if itags.count(itag) == 2]
    itag = data.draw(st.sampled_from(paired))
    first = itags.index(itag)
    second = itags.index(itag, first + 1)

    def recipe(nicole):
        tensor = tagged(nicole, family, itags, seed)
        nicole.capcup(tensor, first, tensor, second)
        return (tensor,)

    assert_same_tensors(recipe)


# Refusals


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda n, a, b: n.allclose(a, a.permute([1, 0])), id="allclose indices"),
        pytest.param(lambda n, a, b: n.allclose(a, n.diag({}, a.indices[0])), id="allclose order"),
        pytest.param(lambda n, a, b: n.permute(a, [0, 0]), id="permutation"),
        pytest.param(lambda n, a, b: n.filter_blocks(a, 0), id="block id"),
        pytest.param(lambda n, a, b: n.filter_blocks(a, [1, 9]), id="block ids"),
        pytest.param(lambda n, a, b: n.oplus(a, a, 5), id="oplus axis"),
        pytest.param(lambda n, a, b: n.oplus(a, a, "x"), id="oplus tag"),
        pytest.param(lambda n, a, b: n.oplus(a, a, []), id="oplus no axes"),
        pytest.param(lambda n, a, b: n.oplus(a, a.permute([1, 0])), id="oplus directions"),
        pytest.param(lambda n, a, b: n.inv(a), id="inv off-diagonal"),
        pytest.param(lambda n, a, b: n.merge_axes(a, [0]), id="merge one axis"),
        pytest.param(lambda n, a, b: n.merge_axes(a, [0, 0]), id="merge duplicates"),
        pytest.param(lambda n, a, b: n.merge_axes(a, [0, 1]), id="merge every axis"),
        pytest.param(lambda n, a, b: n.merge_axes(a, [0, "x"]), id="merge tag"),
        pytest.param(lambda n, a, b: n.capcup(a, 0, b, 0), id="capcup itags"),
        pytest.param(lambda n, a, b: n.capcup(a, 1, b, 0), id="capcup directions"),
    ],
)
def test_refusals(call):
    """A malformed call is refused alike, message included."""

    def recipe(nicole):
        a = u1_pair(nicole, ["i", "j"])
        b = u1_pair(nicole, ["j", "k"], directions=(-1, 1))
        return call(nicole, a, b)

    assert_same_outcome(recipe)


def test_refusals_of_the_engine_alone():
    """Where the prototype fails as it computes, the engine refuses with a message.

    The class of a tensor is named in the message of a refused operand, which differs
    between the two. Axes that resolve to the same position are refused by torch on the
    prototype, and by the engine before it merges.
    """
    assert_same_outcome(
        lambda nicole: nicole.allclose(u1_pair(nicole, ["i", "j"]), 1), messages=False
    )
    assert isinstance(
        outcome_of(lambda: PROTOTYPE.merge_axes(u1_pair(PROTOTYPE, ["i", "j"]), [0, "i"])),
        Raised,
    )
    with pytest.raises(ValueError, match="Duplicate axes specified"):
        ENGINE.merge_axes(u1_pair(ENGINE, ["i", "j"]), [0, "i"])


def test_diag_refusals():
    """Diagonals of the wrong form, or tags of the wrong number, are refused alike."""

    def recipe(nicole, blocks, **options):
        bond = nicole.Index(nicole.Direction.OUT, nicole.U1Group(), (nicole.Sector(0, 2),))
        return nicole.diag(blocks, bond, **options)

    assert_same_outcome(lambda nicole: recipe(nicole, {(0, 0): torch.ones(2, 2)}))
    assert_same_outcome(lambda nicole: recipe(nicole, {(0, 0): torch.ones(2)}, itags=("a",)))
