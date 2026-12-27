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


"""Alignment of `reshape`.

Tensors are the random tensors of the alignment of `Tensor`. Merging and splitting copy
blocks into and out of their row ranges, and the intertwiners of a generic group come
from the same X-symbols, so the outcomes agree bit for bit, keys in order included. A
map agrees in its fused index, its slots, and its support, and its isometry as a tensor.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from .harness import assert_same_outcome, on_both
from .strategies import directions, seeds
from .test_contract import u1_pair
from .test_tensor import assert_same_tensor, families, few, random_tensor


def describe(reshape_map: Any) -> tuple:
    """What a map exposes besides its isometry, as plain values comparable across
    implementations."""
    fused = reshape_map.fused
    return (
        tuple(reshape_map.itags),
        int(fused.direction),
        tuple((sector.charge, sector.dim) for sector in fused.sectors),
        tuple(tuple(slot) for slot in map(fields, reshape_map.slots)),
        None if reshape_map.support is None else sorted(map(str, reshape_map.support)),
    )


def fields(slot: Any) -> tuple:
    """The fields of a slot, in order."""
    return (slot.charges, slot.path, slot.dims, slot.fused_charge, slot.offset, slot.component)


def merged(nicole: ModuleType, family, seed: int, axes, **options) -> tuple:
    """The random tensor of a family with `axes` merged, and its map."""
    return nicole.merge_axes(random_tensor(nicole, family, seed), axes, **options)


# =======================================================
#                  merging and splitting
# =======================================================

@few
@given(families(min_size=3), seeds, directions, st.booleans(), st.data())
def test_merge_axes(family, seed, direction, compact, data):
    """Merging two drawn axes of three, in a drawn order, gives the same tensor and map,
    and the map the same isometry."""
    axes = data.draw(st.lists(st.sampled_from(range(3)), min_size=2, max_size=2, unique=True))
    by_tag = [f"t{axis}" for axis in axes]

    def recipe(nicole, axes, **options):
        direction_ = nicole.Direction(direction)
        return merged(nicole, family, seed, axes, direction=direction_, compact=compact, **options)

    for axes_, options in [(axes, {}), (by_tag, {"merged_tag": "m"})]:
        # `on_both` invokes the lambda synchronously inside this iteration.
        (prototype, prototype_map), (engine, engine_map) = on_both(
            lambda nicole: recipe(nicole, axes_, **options)  # noqa: B023
        )
        assert_same_tensor(prototype, engine)
        assert describe(engine_map) == describe(prototype_map)
        assert_same_tensor(prototype_map.isometry(), engine_map.isometry())


@few
@given(families(min_size=3), seeds, directions, st.booleans(), st.booleans())
def test_split_axis(family, seed, direction, compact, conjugate):
    """Splitting a merged tensor, or its conjugate, gives the same tensor."""

    def recipe(nicole):
        tensor, reshape_map = merged(
            nicole,
            family,
            seed,
            ["t2", "t0"],
            merged_tag="m",
            direction=nicole.Direction(direction),
            compact=compact,
        )
        if conjugate:
            tensor = tensor.conj()
        return nicole.split_axis(tensor, "m", reshape_map)

    prototype, engine = on_both(recipe)
    assert_same_tensor(prototype, engine)


@few
@given(families(min_size=3), directions)
def test_build(family, direction):
    """A map built from indices alone agrees with the map of a merge."""

    def recipe(nicole):
        tensor = random_tensor(nicole, family, 0)
        return nicole.ReshapeMap.build(
            tensor.indices[1:], tensor.itags[1:], nicole.Direction(direction)
        )

    prototype, engine = on_both(recipe)
    assert describe(engine) == describe(prototype)


# =======================================================
#                         refusals
# =======================================================

@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda n, a: n.merge_axes(a, [0]), id="merge one axis"),
        pytest.param(lambda n, a: n.merge_axes(a, [0, 0]), id="merge duplicates"),
        pytest.param(lambda n, a: n.merge_axes(a, [0, "i"]), id="merge one axis twice"),
        pytest.param(lambda n, a: n.merge_axes(a, [0, 1]), id="merge every axis"),
        pytest.param(lambda n, a: n.merge_axes(a, [0, "x"]), id="merge tag"),
        pytest.param(lambda n, a: n.merge_axes(a, [0, 5]), id="merge position"),
        pytest.param(lambda n, a: n.merge_axes(a, [0, -1]), id="merge negative position"),
        pytest.param(lambda n, a: n.merge_axes(a, [0, 1.5]), id="merge float"),
        pytest.param(lambda n, a: n.ReshapeMap.build(a.indices[:1], ["i"]), id="build one"),
        pytest.param(lambda n, a: n.ReshapeMap.build(a.indices, ["i"]), id="build tags"),
    ],
)
def test_refusals(call):
    """A malformed call is refused alike, message included."""
    assert_same_outcome(lambda nicole: call(nicole, u1_pair(nicole, ["i", "j"])))


@pytest.mark.parametrize("axis", [0, "k", 2, "x", 0.5], ids=repr)
def test_split_refusals(axis):
    """A split of an axis that does not carry the fused index, or of no axis, is refused
    alike, message included."""

    def recipe(nicole):
        group = nicole.U1Group()
        sectors = (nicole.Sector(0, 1), nicole.Sector(1, 2))
        indices = [nicole.Index(d, group, sectors) for d in (1, 1, -1)]
        tensor = nicole.Tensor.random(indices, seed=0, itags=["i", "j", "k"])
        merged_tensor, reshape_map = nicole.merge_axes(tensor, ["i", "j"])
        other, _ = nicole.merge_axes(tensor, ["j", "k"])
        if axis == 0:
            return nicole.split_axis(other, axis, reshape_map)
        return nicole.split_axis(merged_tensor, axis, reshape_map)

    assert_same_outcome(recipe)
