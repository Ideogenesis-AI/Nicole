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


"""Alignment of `BlockSchema`.

Keys are those the indices admit, and blocks and bridges are of matching shapes, so every
operation is applied within its domain. The sums and compressions of blocks are compared
bit for bit, their bridges through `test_delegate.describe`.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any
from collections.abc import Callable

import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from .harness import assert_bitwise_equal, assert_same_outcome, on_both
from .strategies import (
    ABELIAN,
    IndexSpec,
    Spec,
    bridge_specs,
    build_bridge,
    build_index,
    index_specs,
    num_components,
    seeds,
    specs,
)
from .test_delegate import describe

# Every example of a bridge builds it through yuzuha, and the first use of a symbol
# computes it, so the time an example takes says nothing about either implementation.
few = settings(max_examples=20, deadline=None)


def schema(nicole: ModuleType) -> Any:
    """The class `BlockSchema` of one implementation."""
    return nicole.blocks.BlockSchema


def is_abelian(group: Spec) -> bool:
    """Whether the group of a spec is Abelian."""
    names = (group,) if isinstance(group, str) else group
    return all(name in ABELIAN for name in names)


@st.composite
def index_families(draw: Callable, min_size: int = 1, max_size: int = 3) -> list[IndexSpec]:
    """Indices of one group, each of a few sectors, at least one."""
    group = draw(specs)
    return draw(
        st.lists(
            index_specs(group, max_size=3).filter(lambda spec: spec[2]),
            min_size=min_size,
            max_size=max_size,
        )
    )


def admissible_keys(nicole: ModuleType, family: list[IndexSpec]) -> tuple[list, list]:
    """The indices of a family, and every key they admit."""
    indices = [build_index(nicole, spec) for spec in family]
    return indices, list(schema(nicole).iter_admissible_keys(indices))


def seeded(seed: int, *shape: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Random values of a shape, drawn by torch from a seed."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator, dtype=torch.float64).to(dtype)


# =======================================================
#                           keys
# =======================================================

@given(index_families(min_size=0))
def test_iter_admissible_keys(family):
    """The admissible keys agree, in order."""
    assert_same_outcome(lambda nicole: admissible_keys(nicole, family)[1])


@given(index_families(), st.none() | num_components)
def test_shape_for_key(family, components):
    """The shape of every admissible key agrees."""

    def recipe(nicole):
        indices, keys = admissible_keys(nicole, family)
        return [schema(nicole).shape_for_key(indices, key, components) for key in keys]

    assert_same_outcome(recipe)


@given(index_families())
def test_charges_conserved(family):
    """Which admissible keys conserve charge agrees."""

    def recipe(nicole):
        indices, keys = admissible_keys(nicole, family)
        return [schema(nicole).charges_conserved(indices, key) for key in keys]

    assert_same_outcome(recipe)


@given(index_families())
def test_charge_totals_and_avail(family):
    """The totals of every admissible key agree, the unique one of an Abelian group and
    every channel of any other."""
    method = "charge_totals" if is_abelian(family[0][0]) else "charge_avail"

    def recipe(nicole):
        indices, keys = admissible_keys(nicole, family)
        return [getattr(schema(nicole), method)(indices, key) for key in keys]

    assert_same_outcome(recipe)


@given(index_families(), seeds)
def test_validate_blocks(family, seed):
    """Blocks of the shapes of their keys are accepted by both."""

    def recipe(nicole):
        indices, keys = admissible_keys(nicole, family)
        shapes = [schema(nicole).shape_for_key(indices, key) for key in keys]
        blocks = {key: seeded(seed, *shape) for key, shape in zip(keys, shapes)}
        return schema(nicole).validate_blocks(indices, blocks)

    assert_same_outcome(recipe)


# =======================================================
#                         bridges
# =======================================================

@few
@given(bridge_specs(), seeds, num_components, num_components)
def test_bridge_collinear(spec, seed, components_a, components_b):
    """Bridges of unrelated weights are compared alike."""

    def recipe(nicole):
        a = build_bridge(nicole, spec, components_a)
        b = build_bridge(nicole, (*spec[:2], seed), components_b)
        return schema(nicole).bridge_collinear(a, b)

    assert_same_outcome(recipe)


@few
@given(bridge_specs(), st.sampled_from([1.0, -2.0, 0.5, 1j]))
def test_bridge_collinear_with_scaled_weights(spec, factor):
    """Weights scaled by a factor are collinear alike, with the same factor."""

    def recipe(nicole):
        a = build_bridge(nicole, spec, 1, torch.complex128)
        b = nicole.symmetry.delegate.Bridge(a.cgspec, a.weights * factor)
        return schema(nicole).bridge_collinear(a, b)

    assert_same_outcome(recipe)


@few
@given(bridge_specs(), seeds, num_components, num_components, st.booleans(), st.data())
def test_block_add(spec, seed, components_a, components_b, collinear, data):
    """A sum of two blocks agrees, of collinear bridges or of unrelated ones, as does a
    block alone."""
    if collinear:
        components_b = components_a
    absent = data.draw(st.sampled_from([None, "a", "b"]))

    def recipe(nicole):
        bridge_a = build_bridge(nicole, spec, components_a)
        bridge_b = bridge_a if collinear else build_bridge(nicole, (*spec[:2], seed), components_b)
        data_a = None if absent == "a" else seeded(seed, 2, 3, components_a)
        data_b = None if absent == "b" else seeded(seed + 1, 2, 3, components_b)
        return schema(nicole).block_add(data_a, bridge_a, data_b, bridge_b)

    (prototype_data, prototype_bridge), (engine_data, engine_bridge) = on_both(recipe)
    assert_bitwise_equal(prototype_data, engine_data)
    assert describe(engine_bridge) == describe(prototype_bridge)
    assert_bitwise_equal(prototype_bridge.weights, engine_bridge.weights)


@few
@given(bridge_specs(), seeds, st.integers(1, 4), st.integers(1, 3))
def test_block_compress(spec, seed, components, rank):
    """Compressing a block whose bridge has components of any rank agrees."""

    def recipe(nicole):
        unit = build_bridge(nicole, spec)
        basis = seeded(seed, min(rank, unit.om_dimension), unit.om_dimension)
        weights = seeded(seed + 1, components, basis.shape[0]) @ basis
        bridge = nicole.symmetry.delegate.Bridge(unit.cgspec, weights)
        return schema(nicole).block_compress(seeded(seed + 2, 2, 3, components), bridge)

    (prototype_data, prototype_bridge), (engine_data, engine_bridge) = on_both(recipe)
    assert_bitwise_equal(prototype_data, engine_data)
    assert describe(engine_bridge) == describe(prototype_bridge)
    assert_bitwise_equal(prototype_bridge.weights, engine_bridge.weights)
