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


"""Alignment of `Bridge` and of the relays to yuzuha in `symmetry.delegate`.

A bridge of the engine and one of the prototype are instances of different classes, so
recipes compare what a bridge exposes, through `describe`, and its weights bit for bit.
Both implementations hold their specifications as `yuzuha.CGSpec` objects, which
compare across them directly.

Bridges are drawn by `strategies.bridge_specs`, whose spins couple to a singlet, and
every operation is applied within its domain. Refusals are the subject of the engine's
own tests, since the engine reads its arguments more strictly than the prototype.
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
    bridge_specs,
    build,
    build_bridge,
    directions,
    num_components,
    specs,
    valid_charges,
)

# Dtypes of weights, real and complex.
dtypes = st.sampled_from([torch.float64, torch.float32, torch.complex128])

# Every example builds bridges through yuzuha, and the first use of a symbol computes it,
# so the time an example takes says nothing about either implementation.
few = settings(max_examples=20, deadline=None)


def describe(bridge: Any) -> tuple:
    """What a bridge exposes, as plain values comparable across implementations."""
    return (
        bridge.cgspec,
        bridge.om_dimension,
        bridge.num_components,
        bridge.num_external,
        bridge.device,
        bridge.weights.dtype,
        repr(bridge),
    )


def assert_same_bridge(recipe: Callable[[ModuleType], Any]) -> None:
    """Require a recipe of a bridge to give the same bridge, its weights bit for bit."""
    prototype, engine = on_both(recipe)
    assert describe(engine) == describe(prototype)
    assert_bitwise_equal(prototype.weights, engine.weights)


def delegate(nicole: ModuleType) -> ModuleType:
    """The module `symmetry.delegate` of one implementation."""
    return nicole.symmetry.delegate


# =======================================================
#                       construction
# =======================================================

@few
@given(bridge_specs(), num_components, dtypes)
def test_construction(spec, components, dtype):
    """A bridge of given weights agrees."""
    assert_same_bridge(lambda nicole: build_bridge(nicole, spec, components, dtype))


@few
@given(bridge_specs(), dtypes)
def test_from_block_with_default_weights(spec, dtype):
    """The default weights select the first basis vector, in the dtype asked for."""
    spins, edge_directions, _ = spec

    def recipe(nicole):
        return delegate(nicole).Bridge.from_block(
            nicole.SU2Group(),
            spins,
            [nicole.Direction(direction) for direction in edge_directions],
            dtype=dtype,
            device="cpu",
        )

    assert_same_bridge(recipe)


@few
@given(bridge_specs(), st.integers(0, 2))
def test_from_block_of_a_product(spec, num_abelian):
    """A product with SU(2) reads the label from the last entry of each charge."""
    spins, edge_directions, _ = spec
    group = (*["U1Group"] * num_abelian, "SU2Group")
    key = [(*[0] * num_abelian, two_j) for two_j in spins]

    def recipe(nicole):
        return delegate(nicole).Bridge.from_block(
            build(nicole, group), key, [nicole.Direction(d) for d in edge_directions]
        )

    assert_same_bridge(recipe)


# =======================================================
#                         methods
# =======================================================

@few
@given(bridge_specs(), num_components, st.data(), directions)
def test_insert_and_remove_edge(spec, components, data, direction):
    """A neutral edge inserted at any slot agrees, as does removing it again."""
    position = data.draw(st.integers(0, len(spec[0])))

    def inserted(nicole):
        bridge = build_bridge(nicole, spec, components)
        return bridge.insert_edge(position, nicole.Direction(direction))

    assert_same_bridge(inserted)
    assert_same_bridge(lambda nicole: inserted(nicole).remove_edge(position))


@few
@given(bridge_specs(), num_components, dtypes)
def test_conj(spec, components, dtype):
    """Conjugation and its phase agree."""
    assert_same_bridge(lambda nicole: build_bridge(nicole, spec, components, dtype).conj())
    assert_same_outcome(lambda nicole: build_bridge(nicole, spec).conj_phase())


@few
@given(bridge_specs(), st.data())
def test_invert_edges(spec, data):
    """Inverting any set of edges agrees."""
    positions = data.draw(st.lists(st.integers(0, len(spec[0]) - 1), unique=True))
    assert_same_bridge(lambda nicole: build_bridge(nicole, spec).invert_edges(positions))


@few
@given(bridge_specs(), dtypes, st.sampled_from([None, torch.complex64, torch.complex128]))
def test_to(spec, dtype, target):
    """A conversion to a dtype that holds the weights agrees, and returns the bridge itself
    where it changes nothing."""
    assert_same_bridge(lambda nicole: build_bridge(nicole, spec, 1, dtype).to("cpu", target))

    def recipe(nicole):
        bridge = build_bridge(nicole, spec, 1, dtype)
        return bridge.to() is bridge, bridge.to(dtype=dtype) is bridge

    assert_same_outcome(recipe)


@few
@given(bridge_specs(), bridge_specs(), num_components)
def test_equality(a, b, components):
    """Two bridges are equal in the engine exactly when they are in the prototype."""
    assert_same_outcome(
        lambda nicole: build_bridge(nicole, a, components) == build_bridge(nicole, b, components)
    )
    assert_same_outcome(lambda nicole: build_bridge(nicole, a) == build_bridge(nicole, a).clone())


# =======================================================
#                     module functions
# =======================================================

@few
@given(bridge_specs(), st.data(), dtypes)
def test_compute_rsymbol(spec, data, dtype):
    """The R-symbol of any permutation agrees, bit for bit."""
    permutation = data.draw(st.permutations(range(len(spec[0]))))

    def recipe(nicole):
        bridge = build_bridge(nicole, spec, 1, dtype)
        return delegate(nicole).compute_rsymbol(bridge, permutation)

    (prototype, prototype_spec), (engine, engine_spec) = on_both(recipe)
    assert engine_spec == prototype_spec
    assert_bitwise_equal(prototype, engine)


@few
@given(st.data(), dtypes)
def test_compute_xsymbol(data, dtype):
    """The X-symbol of contracting matching edges agrees, bit for bit."""
    spec_a = data.draw(bridge_specs())
    axis = data.draw(st.integers(0, len(spec_a[0]) - 1))
    spins_b, directions_b, seed_b = data.draw(bridge_specs(first=spec_a[0][axis]))
    # The contracted edges point in opposite directions.
    spec_b = (spins_b, (-spec_a[1][axis], *directions_b[1:]), seed_b)

    def recipe(nicole):
        a = build_bridge(nicole, spec_a, 1, dtype)
        b = build_bridge(nicole, spec_b)
        return delegate(nicole).compute_xsymbol(a, b, [axis], [0])

    (prototype, prototype_spec), (engine, engine_spec) = on_both(recipe)
    assert engine_spec == prototype_spec
    assert_bitwise_equal(prototype, engine)


@few
@given(bridge_specs(), st.floats(-1e6, 1e6), num_components, dtypes)
def test_canonical_bridge(spec, value, components, dtype):
    """A canonical bridge agrees, and repeated calls give the identical object."""

    def recipe(nicole):
        cgspec = build_bridge(nicole, spec).cgspec
        return delegate(nicole).canonical_bridge(
            cgspec, value, components, dtype, torch.device("cpu")
        )

    assert_same_bridge(recipe)
    assert_same_outcome(lambda nicole: recipe(nicole) is recipe(nicole))


@few
@given(bridge_specs(), num_components, st.sampled_from([None, torch.float32]))
def test_serialize_and_deserialize(spec, components, dtype):
    """A bridge serializes to the same edges, and deserializes to the same bridge."""
    assert_same_outcome(
        lambda nicole: delegate(nicole).serialize(build_bridge(nicole, spec, components))["edges"]
    )

    def recipe(nicole):
        serialized = delegate(nicole).serialize(build_bridge(nicole, spec, components))
        return delegate(nicole).deserialize(serialized, dtype=dtype)

    assert_same_bridge(recipe)


@given(st.data())
def test_fs_phase(data):
    """The Frobenius-Schur phase of any charge of any group agrees."""
    group = data.draw(specs)
    charge = data.draw(valid_charges(group))
    assert_same_outcome(lambda nicole: delegate(nicole).fs_phase(build(nicole, group), charge))
