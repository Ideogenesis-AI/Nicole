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


"""Tests for tensor helpers: clone, keys & blocks, regularize, dtype, serialize.

Each helper has a section, arguments first. The correctness tests run over every
group of `builders.GROUPS` and, where the helper changes the representation of a
tensor, compare dense arrays, which do not depend on the intertwiner gauge.
"""

import math
import re

import pytest
import torch

from nicole import Direction, Index, ProductGroup, Sector, SU2Group, Tensor, U1Group, filter_blocks
from nicole.proto.serialize import _deserialize_group, _serialize_group
from nicole.proto.symmetry import delegate as dg
from nicole.serialize import deserialize, serialize

from ..builders import GENERIC_GROUPS, GROUPS, dense, make_group, operands, random_tensor, tolerance
from ..utils import OpaqueGroup, assert_dtype_coherent, populate_random_weights


def _snapshot(T):
    """Copies of the blocks and of the intertwiner weights of `T`."""
    data = {k: v.clone() for k, v in T.data.items()}
    weights = None if T.intw is None else {k: b.weights.clone() for k, b in T.intw.items()}
    return data, weights


def _assert_unchanged(T, snapshot):
    data, weights = snapshot
    assert set(T.data) == set(data)
    for key in data:
        assert torch.equal(T.data[key], data[key])
    if weights is not None:
        for key in weights:
            assert torch.equal(T.intw[key].weights, weights[key])


def _assert_same_dense(a, b):
    dense_a, dense_b = dense(a, b)
    torch.testing.assert_close(dense_a, dense_b, **tolerance(a.dtype))


def _assert_tensors_equal(a: Tensor, b: Tensor) -> None:
    """Assert that two tensors have identical metadata, blocks and intertwiners."""
    assert a.label == b.label
    assert a.dtype == b.dtype
    assert a.itags == b.itags
    assert a.indices == b.indices
    assert set(a.data) == set(b.data)
    for key in a.data:
        assert torch.equal(a.data[key], b.data[key])
    assert (a.intw is None) == (b.intw is None)
    if a.intw is not None:
        assert set(a.intw) == set(b.intw)
        for key in a.intw:
            assert torch.equal(a.intw[key].weights, b.intw[key].weights)
            assert a.intw[key].cgspec.get_spins() == b.intw[key].cgspec.get_spins()
            assert a.intw[key].cgspec.get_directions() == b.intw[key].cgspec.get_directions()


def _higher_order_su2(seed):
    """An SU(2) tensor of order 3 with one unit weight per block."""
    group = SU2Group()
    indices = [
        Index(Direction.IN, group, sectors=(Sector(1, 2), Sector(2, 3))),
        Index(Direction.IN, group, sectors=(Sector(1, 2),)),
        Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 3))),
    ]
    return Tensor.random(indices, seed=seed, itags=["a", "b", "c"])


def _two_independent_components(seed):
    """Four spin-1/2 indices, whose one block has an OM space of dimension 2,
    holding two orthogonal weight rows."""
    group = SU2Group()
    spin = (Sector(1, 2),)
    indices = [Index(Direction.IN, group, spin)] * 3 + [Index(Direction.OUT, group, spin)]
    T = Tensor.random(indices, seed=seed, itags=["a", "b", "c", "d"])
    key = next(iter(T.intw))
    T.intw[key] = dg.Bridge(T.intw[key].cgspec, torch.eye(2, dtype=torch.float64))
    gen = torch.Generator().manual_seed(seed)
    T.data[key] = torch.randn(*T.data[key].shape[:-1], 2, dtype=torch.float64, generator=gen)
    return T, key


# =======================================================
#                          clone
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_clone_copies_data_and_weights(group_name, dtype):
    """A clone holds equal blocks and weights in fresh storage, shares the frozen
    indices, keeps the metadata, and changes in it leave the original alone."""
    T = random_tensor(group_name, 3, seed=1, dtype=dtype)
    T.label = "MyTensor"
    snapshot = _snapshot(T)
    cloned = T.clone()

    assert cloned is not T
    assert cloned.itags == T.itags
    assert cloned.dtype == T.dtype
    assert cloned.label == T.label
    for a, b in zip(cloned.indices, T.indices):
        assert a is b
    _assert_unchanged(cloned, snapshot)
    for key in T.data:
        assert cloned.data[key] is not T.data[key]
    assert (cloned.intw is None) == (T.intw is None)
    if T.intw is not None:
        assert cloned.intw is not T.intw
        for key, bridge in T.intw.items():
            assert cloned.intw[key].cgspec == bridge.cgspec
            assert cloned.intw[key].weights is not bridge.weights

    for key in cloned.data:
        cloned.data[key] *= 100.0
    if cloned.intw is not None:
        for bridge in cloned.intw.values():
            bridge.weights.mul_(3.0)
    _assert_unchanged(T, snapshot)


# =======================================================
#          sorted_keys, key and block: arguments
# =======================================================

@pytest.mark.parametrize("i", [0, -1, "past-the-end"])
def test_key_rejects_a_number_out_of_range(i):
    """Blocks are numbered from 1 to the number of blocks."""
    T = random_tensor("U1", 2, seed=104)
    with pytest.raises(IndexError):
        T.key(len(T.data) + 1 if i == "past-the-end" else i)


# =======================================================
#         sorted_keys, key and block: correctness
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", [2, 3])
def test_blocks_are_numbered_by_sorted_keys(group_name, order):
    """`sorted_keys` orders the keys by their string, and `key(i)` and `block(i)`
    read the `i`-th of them, the block being the stored array itself."""
    T = random_tensor(group_name, order, seed=100)
    keys = T.sorted_keys
    assert isinstance(keys, tuple)
    assert keys == tuple(sorted(T.data, key=str))
    assert T.sorted_keys == keys
    for i, key in enumerate(keys, start=1):
        assert T.key(i) == key
        assert T.block(i) is T.data[key]


@pytest.mark.proto_only
def test_sorted_keys_is_cached_until_a_permutation():
    """The cache is shared between reads and dropped when the keys change."""
    T = random_tensor("U1", 2, seed=107)
    assert T.sorted_keys is T.sorted_keys
    assert T._sorted_keys is not None
    T.permute([1, 0], in_place=True)
    assert T._sorted_keys is None
    assert set(T.sorted_keys) == set(T.data)
    assert T._sorted_keys is not None


def test_display_numbering_matches_block_index():
    """The block numbers of the display are those of `key` and `block`."""
    group = U1Group()
    charges = (Sector(0, 1), Sector(1, 1), Sector(-1, 1))
    T = Tensor.random([Index(Direction.OUT, group, charges), Index(Direction.IN, group, charges)],
                      seed=108, itags=["A", "B"])
    numbers = [int(m.group(1)) for m in re.finditer(r"^\s+(\d+)\.", str(T), re.MULTILINE)]
    assert numbers == list(range(1, len(T.data) + 1))


# =======================================================
#                 filter_blocks: arguments
# =======================================================

@pytest.mark.parametrize(
    "select",
    [lambda n: [0], lambda n: [n + 1], lambda n: [1, n + 1], lambda n: 0, lambda n: n + 1],
    ids=["zero", "past-the-end", "one-bad", "int-zero", "int-past-the-end"],
)
def test_filter_blocks_rejects_a_number_out_of_range(select):
    T = random_tensor("U1", 2, seed=206)
    with pytest.raises(IndexError):
        filter_blocks(T, select(len(T.data)))


# =======================================================
#                filter_blocks: correctness
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
def test_filter_blocks_keeps_the_chosen_blocks(group_name):
    """For each selection, the result holds clones of the chosen blocks and
    weights, prunes each index to the charges of the chosen keys, and keeps the
    metadata. A single number selects like a list of one."""
    T = random_tensor(group_name, 3, seed=201, dtype=torch.complex128)
    T.label = "TestTensor"
    n = len(T.data)
    for selection in ([1], [n], [1, n], list(range(1, n + 1, 2)), list(range(1, n + 1))):
        sub = filter_blocks(T, selection)
        keys = {T.key(i) for i in selection}
        assert sub is not T
        assert set(sub.data) == keys
        assert sub.itags == T.itags
        assert sub.dtype == T.dtype
        assert sub.label == T.label
        for axis, index in enumerate(sub.indices):
            assert {s.charge for s in index.sectors} == {key[axis] for key in keys}
            assert set(index.sectors) <= set(T.indices[axis].sectors)
        for key in keys:
            assert torch.equal(sub.data[key], T.data[key])
            assert sub.data[key] is not T.data[key]
        assert (sub.intw is None) == (T.intw is None)
        if T.intw is not None:
            assert set(sub.intw) == keys
            for key in keys:
                assert sub.intw[key].cgspec == T.intw[key].cgspec
                assert torch.equal(sub.intw[key].weights, T.intw[key].weights)
                assert sub.intw[key].weights is not T.intw[key].weights
    single = filter_blocks(T, n)
    assert set(single.data) == {T.key(n)}
    assert single.indices == filter_blocks(T, [n]).indices


# =======================================================
#                        regularize
# =======================================================

# all orders

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", [2, 3, 4])
def test_regularize_preserves_the_tensor_and_is_idempotent(group_name, order):
    """Regularization changes only the gauge of the intertwiners, and a second
    call changes nothing up to rounding; an Abelian tensor is left untouched. A
    matrix keeps the one component per block that Schur's lemma allows."""
    components = None if order == 2 else (1, 4)
    T = random_tensor(group_name, order, seed=302, components=components)
    before = T.clone()
    T.regularize()
    _assert_same_dense(T, before)
    if T.intw is None:
        _assert_unchanged(T, _snapshot(before))
        return
    data, weights = _snapshot(T)
    T.regularize()
    for key in data:
        torch.testing.assert_close(T.data[key], data[key])
        torch.testing.assert_close(T.intw[key].weights, weights[key])


@pytest.mark.parametrize("order", [2, 4])
def test_regularize_skips_blocks_without_an_intertwiner(order):
    group = SU2Group()
    index = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(2, 1)))
    T = Tensor.random([index, index.flip()] * (order // 2), seed=8)
    orphaned = next(iter(T.intw))
    del T.intw[orphaned]
    before = T.data[orphaned].clone()
    T.regularize()
    assert torch.equal(T.data[orphaned], before)


# second order

@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_regularize_sets_matrix_weights_to_the_root_of_the_dimension(group_name):
    """A matrix ends with every weight at `sqrt(irrep_dim(q))`, as `identity` has,
    and keeps the number of components, since Schur's lemma gives one OM state."""
    T = random_tensor(group_name, 2, seed=301, components=None)
    components = {k: b.num_components for k, b in T.intw.items()}
    T.regularize()
    group = make_group(group_name)
    for key, bridge in T.intw.items():
        target = torch.full_like(bridge.weights, math.sqrt(group.irrep_dim(key[0])))
        torch.testing.assert_close(bridge.weights, target)
    assert {k: b.num_components for k, b in T.intw.items()} == components


def test_regularize_leaves_an_identity_unchanged():
    from nicole.identity import identity

    index = Index(Direction.IN, SU2Group(), sectors=(Sector(0, 2), Sector(1, 3), Sector(2, 2)))
    T = identity(index)
    snapshot = _snapshot(T)
    T.regularize()
    for key, block in snapshot[0].items():
        torch.testing.assert_close(T.data[key], block)
        torch.testing.assert_close(T.intw[key].weights, snapshot[1][key])


# higher orders

@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_regularize_normalizes_the_weight_rows(group_name, dtype):
    """Above order two, each weight row ends at unit norm, its norm moved into
    the data."""
    T = random_tensor(group_name, 3, seed=306, dtype=dtype)
    norm = T.norm()
    T.regularize()
    for bridge in T.intw.values():
        rows = bridge.weights.abs().norm(dim=1)
        torch.testing.assert_close(rows, torch.ones_like(rows))
    assert math.isclose(T.norm(), norm, rel_tol=1e-12)


def test_regularize_keeps_unit_weights_above_order_two():
    T = _higher_order_su2(seed=304)
    snapshot = _snapshot(T)
    T.regularize()
    for key, block in snapshot[0].items():
        torch.testing.assert_close(T.data[key], block)
        torch.testing.assert_close(T.intw[key].weights, snapshot[1][key])


def test_regularize_normalizes_a_tiny_weight():
    """A weight below the float32 epsilon is set to one and moved into the data."""
    T = _higher_order_su2(seed=305)
    key = next(k for k, b in T.intw.items() if b.weights.numel() == 1)
    T.intw[key].weights[0, 0] = 1e-10
    before = T.data[key].clone()
    T.regularize()
    assert T.intw[key].weights[0, 0].item() == pytest.approx(1.0)
    torch.testing.assert_close(T.data[key], before * 1e-10)


# compression

@pytest.mark.proto_only
def test_regularize_compresses_dependent_components():
    """A component that repeats another up to a factor is removed."""
    group = SU2Group()
    spin = (Sector(1, 2),)
    indices = [Index(Direction.IN, group, spin)] * 3 + [Index(Direction.OUT, group, spin)]
    T = Tensor.random(indices, seed=77, itags=["a", "b", "c", "d"])
    for key, bridge in list(T.intw.items()):
        weights = torch.cat([bridge.weights, bridge.weights[0:1] * 2.5], dim=0)
        T.intw[key] = dg.Bridge(bridge.cgspec, weights)
        T.data[key] = torch.cat([T.data[key], T.data[key][..., 0:1] * 2.5], dim=-1)
    before = T.clone()
    widest = max(b.num_components for b in T.intw.values())
    T.regularize()
    assert max(b.num_components for b in T.intw.values()) < widest
    _assert_same_dense(T, before)


@pytest.mark.proto_only
def test_regularize_keeps_independent_components():
    T, key = _two_independent_components(seed=88)
    T.regularize()
    assert T.intw[key].num_components == 2


@pytest.mark.proto_only
@pytest.mark.parametrize("cutoff, kept", [(2.0, 1), (1e-20, 2)])
def test_regularize_forwards_the_cutoff(cutoff, kept):
    """Unit rows have singular values of order one, at most `sqrt(2)` for two
    rows: a cutoff of 2 keeps one component, the guaranteed minimum, and a
    cutoff of `1e-20` keeps both."""
    T, key = _two_independent_components(seed=55)
    T.regularize(cutoff=cutoff)
    assert T.intw[key].num_components == kept


# =======================================================
#                     dtype coherence
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
def test_random_tensors_are_dtype_coherent(group_name, dtype):
    """Blocks and intertwiner weights share the dtype of the tensor."""
    assert_dtype_coherent(random_tensor(group_name, 3, seed=401, dtype=dtype, components=None))


@pytest.mark.parametrize("group_name", GROUPS)
def test_dtype_coherence_survives_complex_scalar_multiplication(group_name):
    scaled = random_tensor(group_name, 2, seed=403) * (1 + 1j)
    assert scaled.dtype is torch.complex128
    assert_dtype_coherent(scaled)


# =======================================================
#                 real and imag: arguments
# =======================================================

@pytest.mark.proto_only
def test_real_rejects_complex_weights():
    """The single-component split cannot represent Re(R)Re(W) - Im(R)Im(W), and
    no Yuzuha symbol produces such a weight, so this guards a hand-built one."""
    T = random_tensor("SU2", 2, seed=411, dtype=torch.complex128)
    key = next(iter(T.intw))
    T.intw[key] = dg.Bridge(T.intw[key].cgspec, T.intw[key].weights + 1j)
    with pytest.raises(ValueError, match="imaginary part"):
        _ = T.real


# =======================================================
#                real and imag: correctness
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
def test_real_parts_of_a_real_tensor(group_name):
    """A real tensor is its own real part, as in torch, and has a vanishing
    imaginary part, as in NumPy; torch instead rejects `imag` of a real input."""
    T = random_tensor(group_name, 2, seed=406)
    assert T.real is T
    imag = T.imag
    assert imag.dtype is torch.float64
    for block in imag.data.values():
        assert torch.all(block == 0)


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("dtype, real_dtype", [(torch.complex128, torch.float64),
                                               (torch.complex64, torch.float32)])
def test_real_and_imag_recombine_into_the_tensor(group_name, dtype, real_dtype):
    """Both parts come back at the real dtype of the same precision, dtype
    coherent, and recombine into the complex tensor."""
    T = random_tensor(group_name, 3, seed=409, dtype=dtype)
    real, imag = T.real, T.imag
    for part in (real, imag):
        assert part.dtype is real_dtype
        assert (part.intw is None) == (T.intw is None)
        assert_dtype_coherent(part)
    _assert_same_dense(real + imag * 1j, T)


# =======================================================
#           serialize and deserialize: arguments
# =======================================================

def test_deserialize_rejects_an_unknown_version():
    payload = {"version": 99, "label": "x", "dtype": "float64",
               "itags": (), "indices": [], "data": [], "intw": None}
    with pytest.raises(ValueError, match="Unsupported serialization version"):
        deserialize(payload)


@pytest.mark.proto_only
def test_serialize_rejects_an_unknown_group():
    with pytest.raises(TypeError, match="Cannot serialize symmetry group"):
        _serialize_group(OpaqueGroup())


@pytest.mark.proto_only
def test_deserialize_rejects_an_unknown_group_tag():
    with pytest.raises(ValueError, match="Unknown group type"):
        _deserialize_group({"type": "O3"})


# =======================================================
#          serialize and deserialize: correctness
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", [2, 3, 6])
def test_serialize_round_trip(group_name, order):
    """A round trip restores the metadata, blocks and weights exactly."""
    small = order == 6 and group_name in GENERIC_GROUPS
    T = operands(group_name, "abcdef"[:order], seed=10 * order, small=small)[0]
    T.label = f"{group_name}-{order}"
    restored = deserialize(serialize(T))
    _assert_tensors_equal(restored, T)
    assert restored == T


@pytest.mark.parametrize("group_name", GROUPS)
def test_serialize_round_trip_of_a_complex_tensor(group_name):
    T = random_tensor(group_name, 2, seed=60, dtype=torch.complex128)
    _assert_tensors_equal(deserialize(serialize(T)), T)


def test_serialize_round_trip_of_a_scalar():
    T = Tensor.from_scalar(3.14, label="pi")
    restored = deserialize(serialize(T))
    assert restored.label == "pi"
    assert restored.is_scalar()
    assert torch.equal(restored.data[()], T.data[()])


def _assert_primitive(obj):
    """Assert that `obj` nests only primitives and torch tensors."""
    if isinstance(obj, torch.Tensor):
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str), f"dict key {k!r} is not str"
            _assert_primitive(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_primitive(item)
    else:
        assert isinstance(obj, (int, float, str, bool, type(None))), (
            f"unexpected type {type(obj).__name__}: {obj!r}"
        )


@pytest.mark.parametrize("group_name", GROUPS)
def test_serialize_payload_holds_only_primitives(group_name):
    _assert_primitive(serialize(random_tensor(group_name, 3, seed=70)))


def test_serialize_survives_torch_save_and_load(tmp_path):
    """The payload loads back with `weights_only=True`."""
    group = ProductGroup([U1Group(), SU2Group()])
    charges = (Sector((0, 1), 2), Sector((1, 1), 2), Sector((-1, 1), 2))
    out, in_ = Index(Direction.OUT, group, charges), Index(Direction.IN, group, charges)
    T = Tensor.random([out, out, out, in_, in_, in_], seed=80, itags=list("abcdef"))
    populate_random_weights(T, seed=81)
    path = tmp_path / "tensor.tnsr"
    torch.save(serialize(T), str(path))
    _assert_tensors_equal(deserialize(torch.load(str(path), weights_only=True)), T)


def test_deserialize_places_blocks_on_the_device():
    T = random_tensor("U1", 2, seed=90)
    for block in deserialize(serialize(T), device="cpu").data.values():
        assert block.device.type == "cpu"
