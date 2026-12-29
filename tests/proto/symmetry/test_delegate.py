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


"""Tests for `Bridge` and the relays to Yuzuha in `nicole.proto.symmetry.delegate`.

Each method of `Bridge` and each module function has a section of its own,
arguments first. The correctness tests run over a table of coupling
configurations, `_CONFIGS`, which mixes directions, spins and the size of the
outer multiplicity space.
"""

import itertools

import pytest
import torch
import yuzuha

# isort: off
from nicole.proto import U1Group, Z2Group, SU2Group, ProductGroup
# isort: on

from nicole.proto import Direction, Index, Sector, Tensor
from nicole.proto.symmetry import delegate as dg
from nicole.proto.symmetry.delegate import Bridge, compute_rsymbol, compute_xsymbol, fs_phase

# Every test here drives the prototype's Yuzuha delegation layer directly; it
# has no counterpart in the public API.
pytestmark = pytest.mark.proto_only

IN, OUT = Direction.IN, Direction.OUT

# Spins (as 2j) and directions of valid coupling configurations.
_CONFIGS = [
    ((1, 1), (IN, OUT)),
    ((1, 1, 2), (IN, IN, OUT)),
    ((1, 1, 2), (OUT, IN, OUT)),
    ((2, 2, 2, 2), (IN, IN, IN, IN)),
    ((2, 2, 2, 2), (IN, OUT, IN, OUT)),
    ((1, 2, 3, 2), (IN, OUT, IN, OUT)),
    ((0, 2, 3, 1), (OUT, IN, IN, OUT)),
    ((1, 3, 2, 2), (IN, IN, IN, OUT)),
]

_WRONG_OM = r"weights shape\[1\] must match OM dimension"


def _config_id(config):
    two_js, dirs = config
    return "".join(map(str, two_js)) + "-" + "".join("i" if d == IN else "o" for d in dirs)


def _bridge(config, num_components=2, seed=0):
    """A Bridge of `config` with random weights."""
    two_js, dirs = config
    base = Bridge.from_block(SU2Group(), two_js, dirs)
    gen = torch.Generator().manual_seed(seed)
    weights = torch.randn(num_components, base.om_dimension, dtype=torch.float64, generator=gen)
    return Bridge(base.cgspec, weights)


def _spins(bridge):
    return [edge.j.twice() for edge in bridge.cgspec.edges]


def _dirs(bridge):
    return [edge.dir for edge in bridge.cgspec.edges]


def _spec():
    """The configuration spin-1/2, spin-1/2 into spin-1."""
    return Bridge.from_block(SU2Group(), (1, 1, 2), (IN, IN, OUT)).cgspec


# =======================================================
#                    Bridge: arguments
# =======================================================

# weights

@pytest.mark.parametrize(
    "weights, error, match",
    [
        (lambda om: [[1.0] * om], TypeError, "weights must be a torch.Tensor"),
        (lambda om: torch.zeros(om), ValueError, "weights must be a 2D tensor"),
        (lambda om: torch.zeros(1, om, 2), ValueError, "weights must be a 2D tensor"),
        (lambda om: torch.zeros(0, om), ValueError, "at least 1 component"),
        (lambda om: torch.zeros(1, om + 5), ValueError, _WRONG_OM),
    ],
    ids=["not-a-tensor", "1d", "3d", "no-rows", "wrong-om"],
)
def test_bridge_rejects_weights(weights, error, match):
    """Weights are a 2D tensor with at least one row and one column per OM state."""
    spec = _spec()
    with pytest.raises(error, match=match):
        Bridge(spec, weights(spec.om_dimension()))


def test_bridge_is_frozen():
    """A Bridge cannot be reassigned."""
    bridge = _bridge(_CONFIGS[1])
    with pytest.raises(AttributeError):
        bridge.weights = torch.ones_like(bridge.weights)


# =======================================================
#                   Bridge: correctness
# =======================================================

@pytest.mark.parametrize("config", _CONFIGS, ids=_config_id)
@pytest.mark.parametrize("num_components", [1, 3])
def test_bridge_reports_its_shape(config, num_components):
    """The properties read the CGSpec and the weight matrix."""
    bridge = _bridge(config, num_components)
    assert bridge.num_external == len(config[0])
    assert bridge.om_dimension == bridge.cgspec.om_dimension()
    assert bridge.num_components == num_components
    assert bridge.weights.shape == (num_components, bridge.om_dimension)
    assert bridge.device == torch.device("cpu")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
def test_bridge_keeps_the_dtype_of_its_weights(dtype):
    spec = _spec()
    assert Bridge(spec, torch.zeros(1, spec.om_dimension(), dtype=dtype)).weights.dtype == dtype


# =======================================================
#               Bridge.from_block: arguments
# =======================================================

def test_from_block_rejects_an_abelian_group():
    with pytest.raises(TypeError, match="requires SU2Group or ProductGroup with SU2Group"):
        Bridge.from_block(U1Group(), (0, 1, -1), (IN, IN, OUT))


def test_from_block_rejects_a_key_and_directions_of_different_lengths():
    with pytest.raises(ValueError, match="Number of charges in key .* must match number of dir"):
        Bridge.from_block(SU2Group(), (1, 1, 2), (IN, OUT))


@pytest.mark.parametrize(
    "weights, error, match",
    [
        (lambda om: torch.zeros(1, om + 5), ValueError, _WRONG_OM),
        (lambda om: torch.zeros(om), ValueError, "weights must be a 2D tensor"),
        (lambda om: [[1.0, 2.0]], TypeError, "weights must be a torch.Tensor"),
    ],
    ids=["wrong-om", "1d", "not-a-tensor"],
)
def test_from_block_validates_given_weights(weights, error, match):
    given = weights(_spec().om_dimension())
    with pytest.raises(error, match=match):
        Bridge.from_block(SU2Group(), (1, 1, 2), (IN, IN, OUT), weights=given)


# =======================================================
#              Bridge.from_block: correctness
# =======================================================

@pytest.mark.parametrize("config", _CONFIGS, ids=_config_id)
def test_from_block_maps_spins_and_directions(config):
    """Each charge becomes an edge of the same spin; IN is incoming, OUT outgoing.
    The default weights are the first unit row vector."""
    two_js, dirs = config
    bridge = Bridge.from_block(SU2Group(), two_js, dirs)
    assert _spins(bridge) == list(two_js)
    assert [edge.is_incoming() for edge in bridge.cgspec.edges] == [d == IN for d in dirs]
    expected = torch.zeros(1, bridge.om_dimension, dtype=torch.float64)
    expected[0, 0] = 1.0
    assert torch.equal(bridge.weights, expected)


@pytest.mark.parametrize("abelian", [U1Group, Z2Group])
def test_from_block_reads_the_su2_part_of_a_product(abelian):
    """In a product with SU(2), only the last entry of each charge matters."""
    group = ProductGroup([abelian(), SU2Group()])
    key = ((0, 1), (1, 1), (1, 2))
    bridge = Bridge.from_block(group, key, (IN, IN, OUT))
    assert bridge.cgspec == Bridge.from_block(SU2Group(), (1, 1, 2), (IN, IN, OUT)).cgspec


def test_from_block_takes_dtype_and_given_weights():
    bridge = Bridge.from_block(SU2Group(), (1, 1, 2), (IN, IN, OUT), dtype=torch.complex128)
    assert bridge.weights.dtype == torch.complex128
    weights = torch.randn(2, bridge.om_dimension, dtype=torch.float64)
    bridge = Bridge.from_block(SU2Group(), (1, 1, 2), (IN, IN, OUT), weights=weights)
    assert bridge.weights is weights


# =======================================================
#                Bridge.to and Bridge.clone
# =======================================================

def test_to_returns_self_when_nothing_changes():
    bridge = _bridge(_CONFIGS[1])
    assert bridge.to("cpu") is bridge
    assert bridge.to(dtype=torch.float64) is bridge


def test_to_casts_the_weights():
    bridge = _bridge(_CONFIGS[3])
    cast = bridge.to("cpu", dtype=torch.float32)
    assert cast.weights.dtype == torch.float32
    assert bridge.weights.dtype == torch.float64
    assert cast.cgspec is bridge.cgspec
    assert torch.equal(cast.weights, bridge.weights.float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_to_moves_the_weights_to_cuda():
    bridge = _bridge(_CONFIGS[3])
    moved = bridge.to("cuda")
    assert moved.device.type == "cuda"
    assert bridge.device.type == "cpu"
    assert torch.equal(moved.weights.cpu(), bridge.weights)


def test_clone_copies_the_weights_and_shares_the_cgspec():
    bridge = _bridge(_CONFIGS[3])
    cloned = bridge.clone()
    assert cloned == bridge
    assert cloned.cgspec is bridge.cgspec
    assert cloned.weights is not bridge.weights
    cloned.weights[0, 0] += 1.0
    assert cloned != bridge


# =======================================================
#                       Bridge.conj
# =======================================================

@pytest.mark.parametrize("config", _CONFIGS, ids=_config_id)
def test_conj_flips_every_edge_and_takes_the_phase(config):
    """Conjugation flips each direction, keeps the spins, and scales the weights
    by the Frobenius-Schur phase of Yuzuha, also reported by `conj_phase`."""
    bridge = _bridge(config)
    conj = bridge.conj()
    phase, spec = yuzuha.compute_conjugate(bridge.cgspec)
    assert bridge.conj_phase() == phase
    assert conj.cgspec == spec
    assert _spins(conj) == _spins(bridge)
    assert _dirs(conj) == [d.flip() for d in _dirs(bridge)]
    assert conj.weights is not bridge.weights
    assert torch.equal(conj.weights, bridge.weights * phase)
    assert conj.conj() == bridge


def test_conj_phase_takes_both_signs():
    """The phase table holds both signs, so the test above checks a real scaling."""
    assert {_bridge(config).conj_phase() for config in _CONFIGS} == {1.0, -1.0}


def test_conj_does_not_conjugate_complex_weights():
    """Weight values are real at any dtype, since every one descends from a
    Clebsch-Gordan coefficient, R-symbol, X-symbol or Frobenius-Schur phase.
    A complex Bridge has a zero imaginary part, which conjugation keeps."""
    bridge = Bridge.from_block(SU2Group(), (1, 1), (IN, OUT), dtype=torch.complex128)
    conj = bridge.conj()
    assert conj.weights.dtype is torch.complex128
    assert torch.equal(conj.weights, bridge.weights * bridge.conj_phase())
    assert conj.weights.imag.abs().max().item() == 0.0


# =======================================================
#                   Bridge.invert_edges
# =======================================================

@pytest.mark.parametrize("config", _CONFIGS, ids=_config_id)
def test_invert_edges_flips_the_chosen_edges_only(config):
    """Every subset of positions is flipped exactly, the spins and the weights
    stay, and a second inversion restores the Bridge."""
    bridge = _bridge(config)
    n = bridge.num_external
    for size in range(n + 1):
        for positions in itertools.combinations(range(n), size):
            inverted = bridge.invert_edges(list(positions))
            assert _dirs(inverted) == [
                d.flip() if i in positions else d for i, d in enumerate(_dirs(bridge))
            ]
            assert _spins(inverted) == _spins(bridge)
            assert inverted.weights is bridge.weights
            assert inverted.invert_edges(list(positions)) == bridge


# =======================================================
#        Bridge.insert_edge and Bridge.remove_edge
# =======================================================

def test_remove_edge_rejects_an_edge_of_nonzero_spin():
    index = Index(IN, SU2Group(), (Sector(1, 2),))
    tensor = Tensor.random([index, index.flip()], seed=1)
    bridge = next(iter(tensor.intw.values()))
    with pytest.raises(ValueError, match="is not spin-0"):
        bridge.remove_edge(0)


@pytest.mark.parametrize("config", _CONFIGS, ids=_config_id)
@pytest.mark.parametrize("direction", [IN, OUT])
def test_insert_edge_adds_a_neutral_edge(config, direction):
    """At every position, the new edge is spin-0 with the given direction, the
    other edges keep their order, the OM dimension stays, and `remove_edge`
    restores the Bridge."""
    bridge = _bridge(config)
    for position in range(bridge.num_external + 1):
        inserted = bridge.insert_edge(position, direction)
        assert inserted.cgspec.edges[position].j.twice() == 0
        assert inserted.cgspec.edges[position].is_incoming() == (direction == IN)
        rest = [e for i, e in enumerate(inserted.cgspec.edges) if i != position]
        assert [e.j.twice() for e in rest] == _spins(bridge)
        assert [e.dir for e in rest] == _dirs(bridge)
        assert inserted.om_dimension == bridge.om_dimension
        if position == 0:
            assert inserted.weights is bridge.weights
        removed = inserted.remove_edge(position)
        assert removed.cgspec == bridge.cgspec
        torch.testing.assert_close(removed.weights, bridge.weights)


# =======================================================
#                     Bridge equality
# =======================================================

def test_bridges_compare_by_cgspec_and_weights():
    bridge = _bridge(_CONFIGS[1])
    assert bridge == bridge  # noqa: PLR0124
    assert bridge == Bridge(bridge.cgspec, bridge.weights.clone())
    changed = bridge.weights.clone()
    changed[0, 0] += 1.0
    assert bridge != Bridge(bridge.cgspec, changed)
    assert _bridge(_CONFIGS[1], 1) != Bridge.from_block(SU2Group(), (2, 2, 2), (IN, IN, OUT))


def test_bridge_equality_with_another_type_is_not_implemented():
    bridge = _bridge(_CONFIGS[1])
    assert bridge.__eq__(42) is NotImplemented
    assert bridge.__eq__("hello") is NotImplemented


# =======================================================
#                     canonical_bridge
# =======================================================

def test_canonical_bridge_fills_every_weight_with_the_value():
    spec = _spec()
    canonical = dg.canonical_bridge(spec, 2.0, 3, torch.float64, torch.device("cpu"))
    assert canonical.weights.shape == (3, spec.om_dimension())
    assert torch.all(canonical.weights == 2.0)


def test_canonical_bridge_is_shared_per_arguments():
    """Repeated calls return the same object; any change of argument gives a new
    one. Sharing is sound because a Bridge is frozen, but the weights must never
    be written to in place."""
    spec, cpu = _spec(), torch.device("cpu")
    base = dg.canonical_bridge(spec, 3.0, 1, torch.float64, cpu)
    assert dg.canonical_bridge(spec, 3.0, 1, torch.float64, cpu) is base
    assert dg.canonical_bridge(spec, 4.0, 1, torch.float64, cpu) is not base
    assert dg.canonical_bridge(spec, 3.0, 2, torch.float64, cpu) is not base
    complex_bridge = dg.canonical_bridge(spec, 3.0, 1, torch.complex128, cpu)
    assert complex_bridge is not base
    assert complex_bridge.weights.dtype is torch.complex128


# =======================================================
#                serialize and deserialize
# =======================================================

def test_serialize_encodes_edges_as_spin_and_sign():
    bridge = _bridge(((1, 2, 3, 2), (IN, OUT, IN, OUT)))
    d = dg.serialize(bridge)
    assert set(d) == {"edges", "weights"}
    assert d["edges"] == ((1, 1), (2, -1), (3, 1), (2, -1))
    assert d["weights"] is bridge.weights


@pytest.mark.parametrize("config", _CONFIGS, ids=_config_id)
def test_deserialize_inverts_serialize(config):
    bridge = _bridge(config, 3)
    assert dg.deserialize(dg.serialize(bridge)) == bridge


def test_deserialize_takes_device_dtype_and_ignores_extra_keys():
    bridge = _bridge(_CONFIGS[1])
    d = dict(dg.serialize(bridge), key=(1, 1, 2))
    restored = dg.deserialize(d, device="cpu", dtype=torch.float32)
    assert restored.weights.device.type == "cpu"
    assert restored.weights.dtype == torch.float32
    assert restored.cgspec == bridge.cgspec


# =======================================================
#                         fs_phase
# =======================================================

@pytest.mark.parametrize(
    "group, charges",
    [
        (U1Group(), [0, 1, -1, 2]),
        (ProductGroup([U1Group(), U1Group()]), [(0, 0), (1, -1), (-2, 3)]),
    ],
    ids=["U1", "U1xU1"],
)
def test_fs_phase_is_one_for_abelian_groups(group, charges):
    for q in charges:
        assert fs_phase(group, q) == 1.0


@pytest.mark.parametrize("abelian", [None, U1Group, Z2Group], ids=["SU2", "U1xSU2", "Z2xSU2"])
def test_fs_phase_follows_the_su2_part(abelian):
    """The phase is (-1)^(2j), whatever the Abelian part of the charge."""
    if abelian is None:
        group, charges = SU2Group(), [(j, j) for j in range(6)]
    else:
        group = ProductGroup([abelian(), SU2Group()])
        charges = [((a, j), j) for a in (0, 1) for j in range(6)]
    for q, twice_j in charges:
        assert fs_phase(group, q) == (-1.0) ** twice_j


# =======================================================
#                     compute_xsymbol
# =======================================================

def test_compute_xsymbol_rejects_axis_lists_of_different_lengths():
    """Axis lists of different lengths are refused before Yuzuha sees them."""
    bridge = _bridge(_CONFIGS[1])
    match = r"^axes_a and axes_b must have the same length, got 2 and 1$"
    with pytest.raises(ValueError, match=match):
        compute_xsymbol(bridge, bridge, [0, 1], [0])


@pytest.mark.parametrize(
    "config_a, config_b, axes_a, axes_b",
    [
        (((1, 1, 2), (IN, IN, OUT)), ((2, 1, 1), (IN, IN, OUT)), [2], [0]),
        (((2, 2, 2, 2), (IN, IN, IN, OUT)), ((2, 2, 2, 2), (IN, IN, OUT, OUT)), [0, 1], [2, 3]),
        (((1, 2, 3, 2), (IN, OUT, IN, OUT)), ((1, 3, 2, 2), (IN, IN, IN, OUT)), [1, 2], [3, 1]),
    ],
    ids=["one-edge", "two-edges", "mixed"],
)
def test_compute_xsymbol_shape(config_a, config_b, axes_a, axes_b):
    """The X-symbol maps the two OM spaces to that of the uncontracted edges, in
    the dtype of the first Bridge."""
    bridge_a, bridge_b = _bridge(config_a), _bridge(config_b)
    x_symbol, spec_c = compute_xsymbol(bridge_a, bridge_b, axes_a, axes_b)
    assert x_symbol.shape == (bridge_a.om_dimension, bridge_b.om_dimension, spec_c.om_dimension())
    assert x_symbol.dtype == bridge_a.weights.dtype
    assert spec_c.num_external() == bridge_a.num_external + bridge_b.num_external - 2 * len(axes_a)


# =======================================================
#                     compute_rsymbol
# =======================================================

@pytest.mark.parametrize(
    ("permutation", "error"),
    [([0, 1], ValueError), ([0, 0, 2], ValueError), ([0, 1, 3], IndexError)],
    ids=["short", "duplicate", "out-of-range"],
)
def test_compute_rsymbol_rejects_an_invalid_permutation(permutation, error):
    with pytest.raises(error):
        compute_rsymbol(_bridge(_CONFIGS[1]), permutation)


@pytest.mark.parametrize("config", _CONFIGS, ids=_config_id)
def test_compute_rsymbol_is_orthogonal_and_inverted_by_the_inverse(config):
    """For every permutation, the R-symbol is a real orthogonal matrix, the
    identity for the trivial permutation, and undone by the inverse permutation."""
    bridge = _bridge(config)
    n = bridge.num_external
    eye = torch.eye(bridge.om_dimension, dtype=torch.float64)
    for perm in itertools.permutations(range(n)):
        r_symbol, spec = compute_rsymbol(bridge, list(perm))
        assert _spins(Bridge(spec, bridge.weights @ r_symbol)) == [_spins(bridge)[p] for p in perm]
        torch.testing.assert_close(r_symbol.T @ r_symbol, eye)
        if list(perm) == list(range(n)):
            torch.testing.assert_close(r_symbol, eye)
        inverse = [perm.index(i) for i in range(n)]
        back, back_spec = compute_rsymbol(Bridge(spec, bridge.weights @ r_symbol), inverse)
        assert back_spec == bridge.cgspec
        torch.testing.assert_close(r_symbol @ back, eye)
