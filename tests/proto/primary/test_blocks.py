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


"""Tests for `BlockSchema`, the block bookkeeping of the prototype.

Each method has its own sections. Key enumeration, shapes and charge
conservation are checked against the blocks of `Tensor.zeros` over every group
of `builders`, and against worked examples. The weight arithmetic of generic
blocks, `bridge_collinear`, `block_add` and `block_compress`, is checked on
hand-built bridges, with the physical block `R @ W` as the reference.
"""

import cmath
import itertools
import math

import pytest
import torch
import yuzuha

# isort: off
from nicole import U1Group, Z2Group, SU2Group
# isort: on

import nicole.proto.symmetry.delegate as dg
from nicole import Direction, Index, Sector, Tensor
from nicole.proto.blocks import BlockSchema

from ..builders import GROUPS, make_index

# Every test here drives `BlockSchema` and `Bridge` directly; both are prototype
# internals with no counterpart in the public API.
pytestmark = pytest.mark.proto_only

OUT, IN = Direction.OUT, Direction.IN


def _index(group, direction, *sectors):
    """Index of `group` with sectors given as `(charge, dim)` pairs."""
    return Index(direction, group, tuple(Sector(q, d) for q, d in sectors))


def _indices(group_name, order):
    """Palette indices of `group_name`, alternating outgoing and incoming."""
    return [make_index(group_name, letter, OUT if i % 2 == 0 else IN)
            for i, letter in enumerate("abcd"[:order])]


def _cgspec(edges):
    """CG specification of `edges` outgoing spin-1/2 edges."""
    return yuzuha.CGSpec.from_edges([yuzuha.Edge.outgoing(yuzuha.Spin(1))] * edges)


def _bridge(cgspec, weights):
    """Bridge of `cgspec` with the given weights."""
    return dg.Bridge(cgspec=cgspec, weights=weights)


def _physical(data, bridge):
    """Physical content `R @ W` of a reduced block."""
    return data.flatten(0, -2) @ bridge.weights


def _su2_bridge(key, directions):
    """Default bridge of an SU(2) block."""
    return dg.Bridge.from_block(SU2Group(), key, list(directions), dtype=torch.float64)


# =======================================================
#                   iter_admissible_keys
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", [1, 2, 3])
def test_iter_admissible_keys_is_the_product_of_charges(group_name, order):
    """Every combination of charges, one per index, is admissible."""
    indices = _indices(group_name, order)
    keys = list(BlockSchema.iter_admissible_keys(indices))
    assert keys == list(itertools.product(*(index.charges() for index in indices)))


def test_iter_admissible_keys_without_indices():
    """No index admits the empty key alone."""
    assert list(BlockSchema.iter_admissible_keys([])) == [()]


# =======================================================
#                 shape_for_key: arguments
# =======================================================

@pytest.mark.parametrize(
    "key, num_components, error, match",
    [
        ((0, 1), None, ValueError, "length does not match"),
        ((1,), None, KeyError, "not present"),
        ((0,), 0, ValueError, "num_components must be at least 1"),
        ((0,), -1, ValueError, "num_components must be at least 1"),
    ],
    ids=["key-length", "missing-charge", "zero-components", "negative-components"],
)
def test_shape_for_key_rejects(key, num_components, error, match):
    """Keys must have one known charge per index, and components count from one."""
    idx = _index(U1Group(), OUT, (0, 2))
    with pytest.raises(error, match=match):
        BlockSchema.shape_for_key([idx], key, num_components=num_components)


# =======================================================
#                shape_for_key: correctness
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("num_components", [None, 1, 3])
def test_shape_for_key_follows_the_sector_dimensions(group_name, num_components):
    """The shape lists the sector dimensions, then the components if given."""
    indices = _indices(group_name, 3)
    for key in BlockSchema.iter_admissible_keys(indices):
        dims = tuple(index.sector_dim_map()[q] for index, q in zip(indices, key))
        extra = () if num_components is None else (num_components,)
        assert BlockSchema.shape_for_key(indices, key, num_components) == dims + extra


def test_shape_for_key_examples():
    """Worked examples, including a single index and no index."""
    a = _index(U1Group(), OUT, (0, 2), (1, 3))
    b = _index(U1Group(), IN, (0, 5), (-1, 4))
    assert BlockSchema.shape_for_key([a, b], (0, 0)) == (2, 5)
    assert BlockSchema.shape_for_key([a, b], (1, -1), num_components=1) == (3, 4, 1)
    assert BlockSchema.shape_for_key([a], (1,)) == (3,)
    assert BlockSchema.shape_for_key([], ()) == ()


# =======================================================
#                validate_blocks: arguments
# =======================================================

def _su2_pair():
    """Two outgoing spin-1/2 indices and the default bridge of their block."""
    idx = _index(SU2Group(), OUT, (1, 2))
    return [idx, idx], _su2_bridge((1, 1), (OUT, OUT))


@pytest.mark.parametrize(
    "case, error, match",
    [
        ("abelian-shape", ValueError, "expected"),
        ("not-torch", TypeError, "torch tensors"),
        ("missing-components", ValueError, "expected.*trailing reduced multiplicity"),
        ("intertwiner-keys", ValueError, "keys must match block keys"),
    ],
)
def test_validate_blocks_rejects(case, error, match):
    """Blocks are torch tensors of the expected shape, with one trailing axis of
    components and one intertwiner each for a generic group."""
    if case == "abelian-shape":
        indices = [_index(U1Group(), OUT, (0, 2), (1, 3)), _index(U1Group(), IN, (0, 5))]
        args = (indices, {(0, 0): torch.zeros(2, 3)})
    elif case == "not-torch":
        args = ([_index(U1Group(), OUT, (0, 2))], {(0,): [[1, 2], [3, 4]]})
    else:
        indices, bridge = _su2_pair()
        if case == "missing-components":
            args = (indices, {(1, 1): torch.zeros(2, 2)}, {(1, 1): bridge})
        else:
            args = (indices, {(1, 1): torch.zeros(2, 2, 1)}, {(0, 0): bridge})
    with pytest.raises(error, match=match):
        BlockSchema.validate_blocks(*args)


# =======================================================
#               validate_blocks: correctness
# =======================================================

def test_validate_blocks_accepts_valid_blocks():
    """Abelian blocks without intertwiners, generic blocks with them, and empty
    dictionaries pass."""
    a = _index(U1Group(), OUT, (0, 2), (1, 3))
    b = _index(U1Group(), IN, (0, 5), (-1, 4))
    BlockSchema.validate_blocks([a, b], {(0, 0): torch.zeros(2, 5), (1, -1): torch.zeros(3, 4)})
    BlockSchema.validate_blocks([a, b], {(0, 0): torch.zeros(2, 5)}, intw=None)
    BlockSchema.validate_blocks([a], {})
    BlockSchema.validate_blocks([], {})

    group = SU2Group()
    c = _index(group, OUT, (1, 2), (2, 3))
    d = _index(group, OUT, (1, 2))
    intw = {key: _su2_bridge(key, (OUT, OUT)) for key in ((1, 1), (2, 1))}
    blocks = {(1, 1): torch.zeros(2, 2, 1), (2, 1): torch.zeros(3, 2, 1)}
    BlockSchema.validate_blocks([c, d], blocks, intw)


@pytest.mark.parametrize("group_name", GROUPS)
def test_validate_blocks_accepts_constructed_tensors(group_name):
    """The blocks of any constructed tensor pass."""
    T = Tensor.random(_indices(group_name, 3), seed=1)
    BlockSchema.validate_blocks(T.indices, T.data, T.intw)


# =======================================================
#        charge_totals and charge_avail: arguments
# =======================================================

@pytest.mark.parametrize("method", [BlockSchema.charge_totals, BlockSchema.charge_avail])
def test_charge_aggregation_rejects_empty_indices(method):
    """Charges are aggregated over at least one index."""
    with pytest.raises(ValueError, match="empty indices"):
        method((), ())


# =======================================================
#       charge_totals and charge_avail: correctness
# =======================================================

@pytest.mark.parametrize(
    "group, sectors, key, total",
    [
        (U1Group(), [(OUT, 1), (IN, 1)], (1, 1), 0),
        (U1Group(), [(OUT, 1), (IN, 0)], (1, 0), 1),
        (U1Group(), [(OUT, 1), (OUT, 2), (IN, 3)], (1, 2, 3), 0),
        (Z2Group(), [(OUT, 1), (IN, 1)], (1, 1), 0),
    ],
    ids=["U1-neutral", "U1-charged", "U1-three", "Z2"],
)
def test_charge_totals_examples(group, sectors, key, total):
    """Outgoing charges count as they are and incoming ones as their duals."""
    indices = [_index(group, direction, (q, 1)) for direction, q in sectors]
    assert BlockSchema.charge_totals(indices, key) == total


@pytest.mark.parametrize(
    "spins, key, avail",
    [
        ([(OUT, 1), (OUT, 1)], (1, 1), (0, 2)),
        ([(OUT, 1), (OUT, 1), (OUT, 1)], (1, 1, 1), (1, 3)),
        ([(OUT, 2), (IN, 1)], (2, 1), (1, 3)),
    ],
    ids=["two-halves", "three-halves", "mixed-directions"],
)
def test_charge_avail_examples(spins, key, avail):
    """Every channel of the fusion is available."""
    indices = [_index(SU2Group(), direction, (q, 1)) for direction, q in spins]
    assert BlockSchema.charge_avail(indices, key) == avail


# =======================================================
#                    charges_conserved
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", [2, 3, 4])
def test_charges_conserved_selects_the_blocks_of_zeros(group_name, order):
    """The conserving admissible keys are the blocks of `Tensor.zeros`."""
    indices = _indices(group_name, order)
    conserving = {key for key in BlockSchema.iter_admissible_keys(indices)
                  if BlockSchema.charges_conserved(indices, key)}
    assert conserving == set(Tensor.zeros(indices).data)


@pytest.mark.parametrize(
    "group, sectors, key, conserved",
    [
        (U1Group(), [(OUT, 1), (IN, 1)], (1, 1), True),
        (U1Group(), [(OUT, 0), (IN, -1)], (0, -1), False),
        (Z2Group(), [(OUT, 1), (OUT, 1), (IN, 0)], (1, 1, 0), True),
        (Z2Group(), [(OUT, 1), (OUT, 0), (IN, 0)], (1, 0, 0), False),
        (SU2Group(), [(OUT, 1), (OUT, 1)], (1, 1), True),
        (SU2Group(), [(OUT, 2), (OUT, 1)], (2, 1), False),
        (SU2Group(), [(OUT, 1)] * 3, (1, 1, 1), False),
        (SU2Group(), [(OUT, 1)] * 3 + [(IN, 1)], (1, 1, 1, 1), True),
    ],
    ids=["U1-yes", "U1-no", "Z2-yes", "Z2-no", "SU2-yes", "SU2-no", "SU2-three-halves",
         "SU2-four-halves"],
)
def test_charges_conserved_examples(group, sectors, key, conserved):
    """Abelian keys conserve when their total is neutral, generic keys when the
    neutral charge is among their channels."""
    indices = [_index(group, direction, (q, 1)) for direction, q in sectors]
    assert BlockSchema.charges_conserved(indices, key) is conserved


def test_charges_conserved_without_indices():
    """The empty key of no index conserves."""
    assert BlockSchema.charges_conserved([], ())


# =======================================================
#                     bridge_collinear
# =======================================================

# real weights

@pytest.mark.parametrize("alpha", [1.0, 2.5, -1.5], ids=["identical", "parallel", "antiparallel"])
def test_bridge_collinear_finds_the_scale(alpha):
    """Weights `alpha * w` are collinear with `w`, of scale `alpha`."""
    a = _su2_bridge((1, 1), (OUT, OUT))
    compatible, scale = BlockSchema.bridge_collinear(a, _bridge(a.cgspec, a.weights * alpha))
    assert compatible
    assert math.isclose(scale, alpha, rel_tol=1e-9)


def test_bridge_collinear_rejects_independent_weights():
    """Orthogonal single components, and several components, are not collinear."""
    a = dg.Bridge.from_block(SU2Group(), (1, 1, 1, 1), [IN, IN, IN, OUT], dtype=torch.float64)
    assert a.om_dimension > 1
    orthogonal = torch.zeros(1, a.om_dimension, dtype=torch.float64)
    orthogonal[0, 1] = 1.0
    assert not BlockSchema.bridge_collinear(a, _bridge(a.cgspec, orthogonal))[0]
    several = torch.randn(3, a.om_dimension, dtype=torch.float64)
    assert not BlockSchema.bridge_collinear(a, _bridge(a.cgspec, several))[0]


# vanishing weights

def _single_component_bridges():
    """Two single-component bridges whose weight matrices differ in shape."""
    pair_index = _index(SU2Group(), IN, (1, 2))
    narrow = next(iter(Tensor.random([pair_index, pair_index.flip()], seed=1).intw.values()))
    quad_index = _index(SU2Group(), IN, (1, 1), (2, 1))
    quad = Tensor.random([quad_index, quad_index, quad_index.flip(), quad_index.flip()], seed=1)
    wide = next(bridge for bridge in quad.intw.values() if bridge.weights.shape[1] > 1)
    assert narrow.num_components == wide.num_components == 1
    return narrow, wide


def test_bridge_collinear_with_vanishing_weights():
    """Two zero weight matrices are collinear whatever their shapes; a zero and a
    nonzero one are not."""
    a = _su2_bridge((1, 1), (OUT, OUT))
    zero = _bridge(a.cgspec, torch.zeros_like(a.weights))
    assert BlockSchema.bridge_collinear(zero, zero)[0]
    assert not BlockSchema.bridge_collinear(a, zero)[0]

    narrow, wide = _single_component_bridges()
    zero_narrow = _bridge(narrow.cgspec, torch.zeros_like(narrow.weights))
    zero_wide = _bridge(wide.cgspec, torch.zeros_like(wide.weights))
    assert BlockSchema.bridge_collinear(zero_narrow, zero_wide) == (True, 1.0)
    ones_wide = _bridge(wide.cgspec, torch.ones_like(wide.weights))
    assert BlockSchema.bridge_collinear(zero_narrow, ones_wide) == (False, 1.0)


# complex weights

@pytest.mark.parametrize(
    "alpha",
    [cmath.exp(0.7j), 2.5 - 1.25j],
    ids=["phase", "scaled"],
)
def test_bridge_collinear_recovers_a_complex_scale(alpha):
    """Weights differing by a complex factor, a pure phase included, are collinear
    and the exact factor is recovered; this needs the conjugating inner
    product."""
    cgspec = _cgspec(4)
    weights = torch.randn(1, cgspec.om_dimension(), dtype=torch.complex128)
    scaled = weights * torch.tensor(alpha, dtype=torch.complex128)
    compatible, scale = BlockSchema.bridge_collinear(_bridge(cgspec, weights),
                                                     _bridge(cgspec, scaled))
    assert compatible
    assert isinstance(scale, complex)
    assert cmath.isclose(scale, alpha, rel_tol=1e-9)


def test_bridge_collinear_rejects_independent_complex_weights():
    """Independent complex weights are not collinear."""
    cgspec = _cgspec(4)
    gen = torch.Generator().manual_seed(77)
    a, b = (_bridge(cgspec, torch.randn(1, cgspec.om_dimension(), dtype=torch.complex128,
                                        generator=gen)) for _ in range(2))
    assert not BlockSchema.bridge_collinear(a, b)[0]


# =======================================================
#                   block_add: arguments
# =======================================================

def test_block_add_rejects_two_absent_blocks():
    """At least one block is needed."""
    with pytest.raises(ValueError, match="At least one data block must be provided"):
        BlockSchema.block_add(None, None, None, None)


# =======================================================
#                  block_add: correctness
# =======================================================

def _blocks(edges, components=(1, 1), scale=None, seed=0):
    """Two random reduced blocks of `edges` spin-1/2 edges and their bridges; the
    second bridge is `scale` times the first when given."""
    gen = torch.Generator().manual_seed(seed)
    cgspec = _cgspec(edges)
    om = cgspec.om_dimension()
    wa = torch.randn(components[0], om, dtype=torch.float64, generator=gen)
    wb = wa * scale if scale is not None else torch.randn(components[1], om, dtype=torch.float64,
                                                          generator=gen)
    shape = (2, 3) + (2,) * (edges - 2)
    da = torch.randn(shape + (components[0],), dtype=torch.float64, generator=gen)
    db = torch.randn(shape + (components[1],), dtype=torch.float64, generator=gen)
    return da, _bridge(cgspec, wa), db, _bridge(cgspec, wb)


@pytest.mark.parametrize("side", ["first", "second"])
def test_block_add_of_one_block_clones_it(side):
    """A block present on one side is cloned with its bridge."""
    data, bridge, _, _ = _blocks(4)
    args = (data, bridge, None, None) if side == "first" else (None, None, data, bridge)
    added, added_bridge = BlockSchema.block_add(*args)
    assert torch.equal(added, data) and added is not data
    assert added_bridge.cgspec == bridge.cgspec
    assert torch.equal(added_bridge.weights, bridge.weights) and added_bridge is not bridge


@pytest.mark.parametrize("edges, scale", [(4, 1.0), (6, 2.5), (6, -0.5)],
                         ids=["identical", "collinear", "anticollinear"])
@pytest.mark.parametrize("sign", [1, -1], ids=["add", "subtract"])
def test_block_add_of_collinear_weights_adds_the_data(edges, scale, sign):
    """Collinear weights keep the first bridge, cloned, and add the scaled data;
    subtraction passes the negated second block."""
    da, ba, db, bb = _blocks(edges, scale=scale)
    added, bridge = BlockSchema.block_add(da, ba, sign * db, bb)
    assert torch.allclose(added, da + sign * scale * db)
    assert bridge is not ba and bridge is not bb
    assert torch.equal(bridge.weights, ba.weights)
    assert torch.allclose(_physical(added, bridge), _physical(da, ba) + sign * _physical(db, bb))


def test_block_add_of_independent_weights_stacks_the_components():
    """Independent weights stack the components of both blocks."""
    da, ba, db, bb = _blocks(6, components=(1, 2))
    added, bridge = BlockSchema.block_add(da, ba, db, bb)
    assert torch.equal(added, torch.cat([da, db], dim=-1))
    assert torch.equal(bridge.weights, torch.cat([ba.weights, bb.weights], dim=0))
    assert bridge.cgspec == ba.cgspec
    assert torch.allclose(_physical(added, bridge), _physical(da, ba) + _physical(db, bb))


# =======================================================
#                      block_compress
# =======================================================

def _compressible(weights, seed=0):
    """A random reduced block of four spin-1/2 edges with the given weights."""
    gen = torch.Generator().manual_seed(seed)
    data = torch.randn(4, weights.shape[0], dtype=torch.float64, generator=gen)
    return data, _bridge(_cgspec(4), weights)


def test_block_compress_skips_a_single_component():
    """One component returns the very same objects."""
    data, bridge = _compressible(torch.randn(1, 2, dtype=torch.float64))
    assert BlockSchema.block_compress(data, bridge) == (data, bridge)


@pytest.mark.parametrize(
    "weights, kept",
    [
        (torch.tensor([[1.0, 0.3], [-0.2, 1.0]], dtype=torch.float64), 2),
        (torch.tensor([[1.0, 0.3], [2.0, 0.6], [0.5, 0.15]], dtype=torch.float64), 1),
    ],
    ids=["independent", "dependent"],
)
def test_block_compress_keeps_the_rank(weights, kept):
    """Components reduce to the rank of the weights, and the physical block is
    unchanged, as are the inputs."""
    data, bridge = _compressible(weights)
    data_copy, weights_copy = data.clone(), weights.clone()
    compressed, compressed_bridge = BlockSchema.block_compress(data, bridge, cutoff=1e-12)
    assert compressed_bridge.num_components == kept
    assert torch.allclose(_physical(compressed, compressed_bridge), _physical(data, bridge),
                          atol=1e-10)
    assert torch.equal(data, data_copy) and torch.equal(bridge.weights, weights_copy)


@pytest.mark.parametrize("cutoff, kept", [(1e-14, 1), (1e-20, 2)])
def test_block_compress_cutoff(cutoff, kept):
    """Singular values of the weights below the cutoff are dropped."""
    weights = torch.tensor([[1.0, 0.0], [0.0, 1e-16]], dtype=torch.float64)
    data, bridge = _compressible(weights)
    assert BlockSchema.block_compress(data, bridge, cutoff=cutoff)[1].num_components == kept
