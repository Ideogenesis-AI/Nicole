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


"""Tests for constructing tensors: the `Tensor` constructor, `Tensor.zeros`,
`Tensor.random`, `rand_fill`, scalars and the `group` property.

The constructor section holds the itags, refusals and dtype rules shared by all
constructors. The correctness of `zeros` and `random` rests on invariants that
hold over every group of `builders`: the blocks are exactly the charge-conserving
sector combinations, found here by brute force, the indices are pruned to the
sectors those blocks use, block shapes follow the sector dimensions, and generic
tensors start from one component of unit weight. The norm is tested in
`test_arithmetic.py`.
"""

import itertools
import math

import pytest
import torch

# isort: off
from nicole import U1Group, Z2Group, SU2Group, ProductGroup
# isort: on

from nicole import Direction, Index, Sector, Tensor

from ..builders import ABELIAN_GROUPS, GENERIC_GROUPS, GROUPS, make_group, make_index
from ..utils import assert_dtype_coherent

OUT, IN = Direction.OUT, Direction.IN

DTYPES = [torch.float32, torch.float64, torch.complex64, torch.complex128]

CONSTRUCTORS = {
    "zeros": lambda indices, **kwargs: Tensor.zeros(indices, **kwargs),
    "random": lambda indices, **kwargs: Tensor.random(indices, seed=7, **kwargs),
}


def _u1(*sectors, direction=OUT):
    """U(1) index with sectors given as `(charge, dim)` pairs."""
    return Index(direction, U1Group(), tuple(Sector(q, d) for q, d in sectors))


def _indices(group_name, order):
    """Palette indices of `group_name`, alternating outgoing and incoming."""
    return [make_index(group_name, letter, OUT if i % 2 == 0 else IN)
            for i, letter in enumerate("abcd"[:order])]


def _conserves(indices, key):
    """Whether the charges of `key` on `indices` can fuse to the neutral charge.

    An incoming index contributes its charge and an outgoing one the dual.
    """
    group = indices[0].group
    totals = {group.neutral}
    for index, q in zip(indices, key):
        contribution = q if index.direction == IN else group.dual(q)
        if group.is_abelian:
            totals = {group.fuse_unique(t, contribution) for t in totals}
        else:
            totals = {c for t in totals for c in group.fuse_channels(t, contribution)}
    return group.neutral in totals


def _conserving_keys(indices):
    """Every charge-conserving combination of the sectors of `indices`."""
    return {key for key in itertools.product(*(index.charges() for index in indices))
            if _conserves(indices, key)}


# =======================================================
#                    Tensor: arguments
# =======================================================

# itags

@pytest.mark.parametrize("constructor", list(CONSTRUCTORS))
def test_itags_default_to_init(constructor):
    """Without itags, every axis is tagged `_init_`."""
    T = CONSTRUCTORS[constructor](_indices("U1", 2))
    assert T.itags == ("_init_", "_init_")


def test_itags_must_match_the_indices():
    """The number of itags must match the number of indices."""
    idx = _u1((0, 2))
    with pytest.raises(ValueError, match="must match number of indices"):
        Tensor(indices=(idx, idx.flip()), itags=("A", "B", "C"), data={}, dtype=torch.float64)


# refusals

@pytest.mark.parametrize(
    "build",
    [
        lambda idx: Tensor(indices=(idx,), itags=("A",), data={}, dtype=torch.float64),
        lambda idx: Tensor.zeros([idx], itags=["A"]),
        lambda idx: Tensor.random([idx], seed=1, itags=["A"]),
    ],
    ids=["constructor", "zeros", "random"],
)
def test_tensors_reject_a_single_index(build):
    """A tensor has no index, or at least two."""
    with pytest.raises(ValueError, match="exactly 1 index"):
        build(_u1((0, 2)))


@pytest.mark.parametrize(
    "build",
    [
        lambda a, b: Tensor.zeros([a, b], itags=["a", "b"]),
        lambda a, b: Tensor.random([a, b], seed=42, itags=["a", "b"]),
        lambda a, b: Tensor(indices=(a, b), itags=("a", "b"), data={(0, 0): torch.zeros(2, 2)}),
    ],
    ids=["zeros", "random", "constructor"],
)
@pytest.mark.parametrize(
    "groups",
    [(U1Group, Z2Group), (lambda: ProductGroup([U1Group(), U1Group()]),
                          lambda: ProductGroup([U1Group(), Z2Group()]))],
    ids=["U1-Z2", "U1xU1-U1xZ2"],
)
def test_tensors_reject_mixed_groups(build, groups):
    """Every index of a tensor must have the same group."""
    charge = 0 if groups[0] is U1Group else (0, 0)
    a = Index(OUT, groups[0](), (Sector(charge, 2),))
    b = Index(IN, groups[1](), (Sector(charge, 2),))
    with pytest.raises(ValueError, match="All indices must share the same symmetry group"):
        build(a, b)


def test_tensors_accept_distinct_instances_of_a_group():
    """Equal groups need not be the same object."""
    a = Index(OUT, U1Group(), (Sector(0, 2), Sector(1, 3)))
    b = Index(IN, U1Group(), (Sector(0, 2), Sector(1, 3)))
    assert len(Tensor.zeros([a, b]).data) == 2


@pytest.mark.parametrize(
    "indices, data, match",
    [
        ((_u1((0, 2)), _u1((0, 2), direction=IN)), {(0, 0): torch.zeros((3, 2))}, "expected"),
        ((_u1((0, 2), (1, 1)), _u1((0, 3), (1, 1), direction=IN)),
         {(1, 0): torch.zeros((1, 3))}, "violates charge conservation"),
    ],
    ids=["shape", "charge"],
)
def test_constructor_rejects_invalid_blocks(indices, data, match):
    """Blocks must have the shape of their sectors and conserve charge."""
    with pytest.raises(ValueError, match=match):
        Tensor(indices=indices, itags=("A", "B"), data=data, dtype=torch.float64)


def test_constructor_rejects_a_generic_tensor_without_intertwiners():
    """Generic blocks need intertwiners."""
    a = Index(IN, SU2Group(), (Sector(1, 2),))
    with pytest.raises(ValueError, match="Generic.*tensors must have intertwiner"):
        Tensor(indices=(a, a.flip()), itags=("a", "b"), data={(1, 1): torch.zeros(2, 2)},
               intw=None, dtype=torch.float64)


@pytest.mark.proto_only
@pytest.mark.parametrize(
    "key, charges, directions, match",
    [
        ((1, 2), (1, 2), (IN, OUT), "Intertwiner.*keys must match block keys"),
        ((1, 1), (1, 1, 2), (IN, IN, OUT), "Bridge for key.*has 3 edges, expected 2"),
    ],
    ids=["keys", "edges"],
)
def test_constructor_rejects_mismatched_intertwiners(key, charges, directions, match):
    """Intertwiners must share the keys of the blocks and have one edge per axis."""
    import nicole.proto.symmetry.delegate as dg

    group = SU2Group()
    a = Index(IN, group, (Sector(1, 2),))
    intw = {key: dg.Bridge.from_block(group, charges, list(directions), dtype=torch.float64)}
    with pytest.raises(ValueError, match=match):
        Tensor(indices=(a, a.flip()), itags=("a", "b"), data={(1, 1): torch.zeros(2, 2)},
               intw=intw, dtype=torch.float64)


# dtype

@pytest.mark.parametrize("constructor", list(CONSTRUCTORS))
@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_constructors_take_the_dtype(constructor, group_name, dtype):
    """Blocks and weights take the requested dtype."""
    T = CONSTRUCTORS[constructor](_indices(group_name, 3), dtype=dtype)
    assert T.dtype == dtype
    assert_dtype_coherent(T)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex128])
def test_constructor_reads_the_dtype_off_the_blocks(dtype):
    """An omitted dtype is that of the blocks, with its precision."""
    idx = _u1((0, 2))
    T = Tensor(indices=(idx, idx.flip()), itags=("A", "B"),
               data={(0, 0): torch.zeros(2, 2, dtype=dtype)})
    assert T.dtype is dtype


def test_constructor_defaults_to_float64_without_blocks():
    """With no block to read, the dtype is float64."""
    idx = _u1((0, 2))
    assert Tensor(indices=(idx, idx.flip()), itags=("A", "B"), data={}).dtype is torch.float64


# =======================================================
#       Tensor.zeros and Tensor.random: correctness
# =======================================================

# blocks and pruning

@pytest.mark.parametrize("constructor", list(CONSTRUCTORS))
@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", [2, 3, 4])
def test_blocks_are_the_conserving_sector_combinations(constructor, group_name, order):
    """Each charge-conserving combination of sectors has a block, and the indices
    keep only the sectors those blocks use, in their order."""
    indices = _indices(group_name, order)
    T = CONSTRUCTORS[constructor](indices)
    keys = _conserving_keys(indices)
    assert keys and set(T.data) == keys
    for axis, (old, new) in enumerate(zip(indices, T.indices)):
        used = {key[axis] for key in keys}
        assert new.direction == old.direction
        assert new.sectors == tuple(s for s in old.sectors if s.charge in used)
    for key, block in T.data.items():
        dims = tuple(T.indices[i].sector_dim_map()[q] for i, q in enumerate(key))
        assert block.shape[:order] == dims


@pytest.mark.parametrize("group_name", GROUPS)
def test_zeros_and_random_share_their_structure(group_name):
    """Both constructors give the same indices and keys; zeros are zero and
    random blocks are not."""
    indices = _indices(group_name, 3)
    zeros, random = Tensor.zeros(indices), Tensor.random(indices, seed=1)
    assert zeros.indices == random.indices
    assert set(zeros.data) == set(random.data)
    assert all(torch.count_nonzero(block) == 0 for block in zeros.data.values())
    assert all(torch.count_nonzero(block) == block.numel() for block in random.data.values())


@pytest.mark.parametrize("constructor", list(CONSTRUCTORS))
@pytest.mark.parametrize("group_name", GROUPS)
def test_intertwiners_start_from_one_unit_component(constructor, group_name):
    """Abelian tensors have no intertwiners. A generic block has one component
    whose weight is one on the first outer-multiplicity channel."""
    T = CONSTRUCTORS[constructor](_indices(group_name, 3), dtype=torch.float64)
    if group_name in ABELIAN_GROUPS:
        assert T.intw is None
        return
    assert set(T.intw) == set(T.data)
    for key, bridge in T.intw.items():
        assert bridge.num_external == 3
        assert bridge.num_components == 1
        assert bridge.om_dimension > 0
        assert bridge.weights.dtype == torch.float64
        assert bridge.weights[0, 0] == 1.0
        assert T.data[key].shape[-1] == 1


@pytest.mark.parametrize(
    "indices, keys",
    [
        ([_u1((0, 2), (1, 2), (2, 2)), _u1((0, 2), (1, 2), direction=IN)], {(0, 0), (1, 1)}),
        ([_u1((1, 3)), _u1((1, 3), direction=IN)], {(1, 1)}),
        ([_u1(*((q, 2) for q in range(-2, 3))), _u1(*((q, 2) for q in range(-2, 3)), direction=IN)],
         {(q, q) for q in range(-2, 3)}),
        ([_u1((0, 2), (1, 2), (2, 2)), _u1((0, 2), (-1, 2), (-2, 2)),
          _u1((0, 2), (1, 2), direction=IN)],
         {(0, 0, 0), (1, -1, 0), (2, -2, 0), (1, 0, 1), (2, -1, 1)}),
    ],
    ids=["unused-charge", "single-sector", "negative-charges", "third-order"],
)
def test_pruning_examples(indices, keys):
    """Worked examples of the blocks of U(1) tensors."""
    T = Tensor.zeros(indices)
    assert set(T.data) == keys
    for axis, index in enumerate(T.indices):
        assert set(index.charges()) == {key[axis] for key in keys}


def test_pruning_without_conserving_blocks_empties_every_index():
    """Indices that admit no block give a tensor without blocks or sectors."""
    T = Tensor.zeros([_u1((1, 2)), _u1((1, 2)), _u1((0, 2), direction=IN)])
    assert T.data == {}
    assert all(index.sectors == () for index in T.indices)


@pytest.mark.parametrize(
    "group, sectors, keys, shapes",
    [
        (ProductGroup([U1Group(), U1Group()]),
         ((((0, 0), 2), ((1, 0), 1), ((0, 1), 1)), (((0, 0), 3), ((1, 0), 1), ((0, 1), 2))),
         {((0, 0), (0, 0)), ((1, 0), (1, 0)), ((0, 1), (0, 1))}, {(2, 3), (1, 1), (1, 2)}),
        (ProductGroup([U1Group(), Z2Group()]),
         ((((0, 0), 2), ((1, 1), 1)), (((0, 0), 1), ((1, 1), 2))),
         {((0, 0), (0, 0)), ((1, 1), (1, 1))}, {(2, 1), (1, 2)}),
    ],
    ids=["U1xU1", "U1xZ2"],
)
def test_product_group_examples(group, sectors, keys, shapes):
    """Abelian products conserve each component of the charge."""
    a = Index(OUT, group, tuple(Sector(q, d) for q, d in sectors[0]))
    b = Index(IN, group, tuple(Sector(q, d) for q, d in sectors[1]))
    T = Tensor.zeros([a, b], itags=["L", "R"])
    assert set(T.data) == keys
    assert {block.shape for block in T.data.values()} == shapes


# =======================================================
#                 Tensor.random: arguments
# =======================================================

# seeds and gradients

@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_random_seed_is_reproducible(group_name):
    """The same seed gives the same blocks, and another seed other blocks."""
    indices = _indices(group_name, 3)
    first, again = Tensor.random(indices, seed=42), Tensor.random(indices, seed=42)
    other = Tensor.random(indices, seed=99)
    for key, block in first.data.items():
        assert torch.equal(block, again.data[key])
        assert not torch.allclose(block, other.data[key])


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_random_without_a_seed(dtype):
    """Without a seed, values come from the global generator."""
    T = Tensor.random(_indices("U1", 2), dtype=dtype, itags=["a", "b"])
    assert T.dtype == dtype
    assert T.norm() > 0


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_random_tracks_gradients_when_asked(dtype):
    """`requires_grad` reaches every block."""
    T = Tensor.random(_indices("U1", 2), dtype=dtype, seed=5, requires_grad=True)
    assert T.requires_grad
    assert all(block.requires_grad for block in T.data.values())


# =======================================================
#                Tensor.random: correctness
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
def test_random_complex_blocks_have_both_parts(group_name):
    """Complex random blocks have real and imaginary parts."""
    T = Tensor.random(_indices(group_name, 3), dtype=torch.complex128, seed=3)
    for block in T.data.values():
        assert torch.count_nonzero(block.real) and torch.count_nonzero(block.imag)


# =======================================================
#                   rand_fill: arguments
# =======================================================

# seeds

def test_rand_fill_seed_is_reproducible():
    """The same seed fills the same values, and another seed other values."""
    first, again, other = (Tensor.zeros(_indices("U1", 3)) for _ in range(3))
    first.rand_fill(seed=123)
    again.rand_fill(seed=123)
    other.rand_fill(seed=124)
    for key, block in first.data.items():
        assert torch.equal(block, again.data[key])
        assert not torch.allclose(block, other.data[key])


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_rand_fill_without_a_seed(dtype):
    """Without a seed, values come from the global generator."""
    T = Tensor.zeros(_indices("U1", 2), dtype=dtype)
    T.rand_fill()
    assert T.norm() > 0


# in place

def test_rand_fill_works_in_place():
    """`rand_fill` returns nothing, keeps the tensor and its dictionary of blocks,
    and keeps the metadata."""
    T = Tensor.zeros(_indices("U1", 2), dtype=torch.float64, itags=["left", "right"])
    T.label = "TestTensor"
    data, indices = T.data, T.indices
    assert T.rand_fill(seed=42) is None
    assert T.data is data
    assert T.indices == indices
    assert T.itags == ("left", "right")
    assert T.dtype == torch.float64
    assert T.label == "TestTensor"


# =======================================================
#                  rand_fill: correctness
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_rand_fill_fills_every_block(group_name, dtype):
    """Every block is filled in its shape and dtype, and refilling changes it."""
    T = Tensor.zeros(_indices(group_name, 3), dtype=dtype)
    shapes = {key: block.shape for key, block in T.data.items()}
    T.rand_fill(seed=1)
    first = {key: block.clone() for key, block in T.data.items()}
    T.rand_fill(seed=2)
    for key, block in T.data.items():
        assert block.shape == shapes[key]
        assert block.dtype == dtype
        assert torch.count_nonzero(first[key]) == block.numel()
        assert not torch.allclose(first[key], block)
        if dtype.is_complex:
            assert torch.count_nonzero(block.imag)


def test_rand_fill_of_a_scalar():
    """A scalar takes a random value."""
    T = Tensor.from_scalar(0.0, dtype=torch.float64)
    T.rand_fill(seed=42)
    assert T.item() != 0.0


def test_rand_fill_without_blocks():
    """A tensor without blocks stays without blocks."""
    T = Tensor.zeros([_u1((0, 2)), _u1((1, 2), direction=IN)])
    T.rand_fill(seed=42)
    assert T.data == {}


# =======================================================
#                    scalars: arguments
# =======================================================

# from_scalar

@pytest.mark.parametrize(
    "value, dtype",
    [(42, None), (3.14, torch.float64), (1 + 2j, torch.complex128)],
    ids=["int", "float", "complex"],
)
def test_from_scalar(value, dtype):
    """A scalar has no index and holds its value."""
    s = Tensor.from_scalar(value) if dtype is None else Tensor.from_scalar(value, dtype=dtype)
    assert s.is_scalar()
    assert s.indices == () and s.itags == ()
    assert s.item() == pytest.approx(value)


def test_from_scalar_takes_a_label():
    """A scalar keeps its label."""
    assert Tensor.from_scalar(5.0, label="MyScalar").label == "MyScalar"


# refusals

@pytest.mark.parametrize(
    "data, match",
    [
        ({(0,): torch.tensor(1.0)}, "empty tuple"),
        ({(): torch.tensor(1.0), (1,): torch.tensor(2.0)}, "only have one block"),
    ],
    ids=["key", "blocks"],
)
def test_scalar_constructor_rejects(data, match):
    """A scalar has one block, keyed by the empty tuple."""
    with pytest.raises(ValueError, match=match):
        Tensor(indices=(), itags=(), data=data, dtype=torch.float64)


@pytest.mark.parametrize(
    "corrupt, match",
    [
        (lambda s: s.data.clear(), "exactly one block with empty key"),
        (lambda s: s.data.__setitem__((), torch.zeros(2)), "block must be 0D"),
    ],
    ids=["no-block", "shaped-block"],
)
def test_item_rejects_a_corrupted_scalar(corrupt, match):
    """`item` needs one zero-dimensional block."""
    s = Tensor.from_scalar(1.0)
    corrupt(s)
    with pytest.raises(ValueError, match=match):
        s.item()


def test_item_rejects_a_tensor():
    """`item` is for scalars only."""
    with pytest.raises(ValueError, match="can only be called on scalars"):
        Tensor.random(_indices("U1", 2), seed=1).item()


# =======================================================
#                   scalars: correctness
# =======================================================

def test_scalar_arithmetic():
    """Scalars add, subtract and scale like numbers."""
    s, t = Tensor.from_scalar(2.0), Tensor.from_scalar(3.0)
    for computed, expected in ((s + t, 5.0), (t - s, 1.0), (s * 2.5, 5.0), (1.5 * s, 3.0)):
        assert computed.is_scalar()
        assert math.isclose(computed.item(), expected)


@pytest.mark.parametrize("value, norm", [(3.0, 3.0), (-4.0, 4.0), (3 + 4j, 5.0)])
def test_scalar_norm_is_the_modulus(value, norm):
    """The norm of a scalar is its modulus."""
    dtype = torch.complex128 if isinstance(value, complex) else torch.float64
    assert math.isclose(Tensor.from_scalar(value, dtype=dtype).norm(), norm)


def test_scalar_clone_copies_the_block():
    """A clone holds the same value in a new block."""
    s = Tensor.from_scalar(42.0)
    clone = s.clone()
    assert clone.is_scalar() and clone.item() == s.item()
    assert clone.data[()] is not s.data[()]


# display

def test_scalar_display():
    """A scalar prints its order, value and empty shape."""
    s = Tensor.from_scalar(3.14)
    assert "0-D" in str(s) and "3.14" in str(s) and "0x { 1 x 0 }" in str(s)
    assert repr(s) == str(s)


def test_tensor_display():
    """A tensor prints its class and itags, and `repr` matches `str`."""
    T = Tensor.zeros(_indices("U1", 2), itags=["A", "B"])
    assert "Tensor" in str(T) and "A" in str(T)
    assert repr(T) == str(T)


# =======================================================
#                      group property
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
def test_group_is_that_of_the_indices(group_name):
    """`group` returns the group of the indices."""
    assert Tensor.zeros(_indices(group_name, 2)).group == make_group(group_name)


@pytest.mark.parametrize(
    "group_name, name",
    [("U1", "U1"), ("Z2", "Z2"), ("U1xZ2", "U1×Z2"), ("U1xSU2", "U1×SU2")],
)
def test_group_names(group_name, name):
    """Products join the names of their components."""
    assert Tensor.zeros(_indices(group_name, 2)).group.name == name


def test_group_of_a_scalar_is_refused():
    """A scalar has no group."""
    with pytest.raises(ValueError, match="Scalar tensor has no symmetry group"):
        _ = Tensor.from_scalar(5.0).group


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_generic_groups_are_not_abelian(group_name):
    """Generic tensors report a group that is not Abelian."""
    assert not Tensor.zeros(_indices(group_name, 2)).group.is_abelian
