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


"""Tests for oplus (direct sum) operation.

The arguments section pins down the forms of `axes` that agree, what the output
inherits from its operands, and every refusal. The correctness section checks
the direct sum against a block-diagonal reference: on a merged axis, each sector
of the dense output holds the part of the first operand followed by the part of
the second, and on an axis that is not merged, both operands share the sectors.
The reference runs across the Abelian and generic groups of `builders`, with
operands whose merged axes carry different sectors. Laws follow: the squared
norms add, and the direct sum is associative.
"""

import math

import pytest
import torch

from nicole import Direction, Index, Sector, Tensor, oplus

# isort: off
from nicole import U1Group, ProductGroup
# isort: on

from ..builders import (
    GENERIC_GROUPS,
    GROUPS,
    dense,
    make_group,
    operands,
    random_tensor,
    tolerance,
)
from ..utils import assert_charge_neutral, assert_dtype_coherent

# Merged axes of each order, by position, with `None` for every axis. A merged
# axis of the second operand draws from the wide palette, so order 4 merges two
# axes only.
MERGES = [
    pytest.param(2, None, id="2-all"),
    pytest.param(2, [1], id="2-last"),
    pytest.param(3, None, id="3-all"),
    pytest.param(3, [0], id="3-first"),
    pytest.param(3, [0, 2], id="3-outer"),
    pytest.param(4, [1, 3], id="4-alternate"),
]


def _summands(group_name, order, merged, dtype=torch.float64, seed=0):
    """Two random tensors that `oplus` accepts over `merged`, the second with
    the wide palette on the merged axes."""
    letters = "abcd"[:order]
    wide = letters if merged is None else "".join(letters[i] for i in merged)
    (A,) = operands(group_name, letters, seed=seed, dtype=dtype)
    (B,) = operands(group_name, letters, seed=seed + 50, dtype=dtype, wide=wide)
    return A, B


def _matrix(sectors_a, sectors_b, blocks):
    """U(1) matrix of row sectors `sectors_a` and column sectors `sectors_b`,
    holding `blocks` by charge."""
    group = make_group("U1")
    rows = Index(Direction.OUT, group, sectors=tuple(Sector(q, d) for q, d in sectors_a))
    cols = Index(Direction.IN, group, sectors=tuple(Sector(q, d) for q, d in sectors_b))
    data = {(q, q): block.to(torch.float64) for q, block in blocks.items()}
    return Tensor(indices=(rows, cols), itags=("i", "j"), data=data, dtype=torch.float64)


# =======================================================
#                     oplus: arguments
# =======================================================

# forms of axes

@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize(
    "merged, forms",
    [
        pytest.param(None, [[0, 1, 2], ["a", "b", "c"], (2, 0, 1)], id="all"),
        pytest.param([0], [0, "a", ["a"], [0, 0]], id="first"),
        pytest.param([0, 2], [[2, 0], ["c", "a"]], id="outer"),
    ],
)
def test_oplus_axes_forms_agree(group_name, merged, forms):
    """An axis by position or itag, alone or in a sequence, in any order and with
    repetitions, merges alike."""
    A, B = _summands(group_name, 3, merged, seed=1)
    reference = oplus(A, B, merged)
    for axes in forms:
        C = oplus(A, B, axes)
        assert C.indices == reference.indices
        assert set(C.data) == set(reference.data)
        computed, expected = dense(C, reference)
        assert torch.allclose(computed, expected)


# inherited metadata

@pytest.mark.parametrize("group_name", GROUPS)
def test_oplus_takes_itags_and_label_of_the_first_operand(group_name):
    """The output keeps the itags and label of `A`, conserves charge, holds new
    intertwiners, and keeps the CG specification of each block."""
    A, B = _summands(group_name, 3, None, seed=2)
    A.label, B.label = "TensorA", "TensorB"
    C = oplus(A, B)
    assert C.itags == A.itags
    assert C.label == "TensorA"
    assert_charge_neutral(C)
    if C.intw is not None:
        for key, bridge in C.intw.items():
            assert bridge is not A.intw.get(key) and bridge is not B.intw.get(key)
            source = A.intw.get(key) or B.intw[key]
            assert bridge.cgspec == source.cgspec


@pytest.mark.parametrize("group_name", ["U1", "Z2", "SU2", "U1xSU2"])
@pytest.mark.parametrize(
    "dtype_a, dtype_b, expected",
    [
        (torch.float32, torch.float64, torch.float64),
        (torch.float64, torch.complex128, torch.complex128),
        (torch.complex64, torch.complex64, torch.complex64),
        (torch.complex128, torch.complex128, torch.complex128),
    ],
)
def test_oplus_promotes_to_the_wider_dtype(group_name, dtype_a, dtype_b, expected):
    """Blocks and weights of the output take the wider dtype of the operands."""
    A = random_tensor(group_name, 2, seed=3, dtype=dtype_a)
    B = random_tensor(group_name, 2, seed=4, dtype=dtype_b)
    C = oplus(A, B)
    assert C.dtype == expected
    assert_dtype_coherent(C)


# refusals

def _refused_operands(case):
    """Operands that `oplus` refuses, by `case`."""
    u1 = make_group("U1")
    idx = Index(Direction.OUT, u1, sectors=(Sector(0, 2), Sector(1, 1)))
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["a", "b"])
    if case == "order":
        return A, Tensor.random([idx, idx.flip(), idx], seed=2, itags=["a", "b", "c"])
    if case == "group":
        other = Index(Direction.OUT, make_group("Z2"), sectors=(Sector(0, 2), Sector(1, 1)))
        return A, Tensor.random([other, other.flip()], seed=2, itags=["a", "b"])
    if case == "direction":
        return A, Tensor.random([idx.flip(), idx], seed=2, itags=["a", "b"])
    if case == "direction-su2":
        su2 = make_group("SU2")
        out = Index(Direction.OUT, su2, sectors=(Sector(1, 2),))
        return (Tensor.random([out, out], seed=1, itags=["a", "b"]),
                Tensor.random([out.flip(), out], seed=2, itags=["a", "b"]))
    other = Index(Direction.IN, u1, sectors=(Sector(0, 3), Sector(1, 1)))
    return A, Tensor.random([idx, other], seed=2, itags=["a", "b"])


@pytest.mark.parametrize(
    "case, axes, match",
    [
        ("order", None, "same number of indices"),
        ("group", None, "same symmetry group"),
        ("direction", None, "same direction"),
        ("direction-su2", None, "same direction"),
        ("shared-dimension", 0, "Shared charge sector .* identical dimensions"),
    ],
)
def test_oplus_rejects_incompatible_operands(case, axes, match):
    """Operands of different orders, groups or directions are refused, and so
    are shared sectors of different dimensions on an axis that is not merged."""
    A, B = _refused_operands(case)
    with pytest.raises(ValueError, match=match):
        oplus(A, B, axes)


@pytest.mark.parametrize(
    "axes, match",
    [
        (2, r"Invalid axis 2, must be in range \[0, 2\)"),
        ([0, -1], "Invalid axis -1"),
        ([], "at least one axis"),
        ((), "at least one axis"),
        ("x", "Itag 'x' not found in tensor A"),
        (["a", "x"], "Itag 'x' not found in tensor A"),
    ],
    ids=["past-end", "negative", "empty-list", "empty-tuple", "unknown-itag", "unknown-in-list"],
)
@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_oplus_rejects_invalid_axes(group_name, axes, match):
    """Axes out of range, unknown itags, and an empty sequence are refused."""
    A = random_tensor(group_name, 2, seed=5)
    with pytest.raises(ValueError, match=match):
        oplus(A, A.clone(), axes)


def test_oplus_rejects_scalars():
    """A scalar has no axis to merge."""
    s = Tensor.from_scalar(1.0)
    with pytest.raises(ValueError, match="scalar tensors"):
        oplus(s, s)


# =======================================================
#                    oplus: correctness
# =======================================================

# block-diagonal reference

def _offsets(index):
    """Offset and size of each charge of `index` in its dense layout."""
    offsets, start = {}, 0
    for s in sorted(index.sectors, key=lambda s: s.charge):
        size = s.dim * index.group.irrep_dim(s.charge)
        offsets[s.charge] = (start, size)
        start += size
    return offsets


def _block_diagonal(C, A, B, merged):
    """Dense array of `C`, and the dense arrays of `A` and `B` placed where the
    direct sum over `merged` puts them."""
    (dense_c,) = dense(C)
    expected = torch.zeros_like(dense_c)
    for T, shifted in ((A, False), (B, True)):
        (dense_t,) = dense(T)
        positions = []
        for axis, (idx_t, idx_c, idx_a) in enumerate(zip(T.indices, C.indices, A.indices)):
            target = _offsets(idx_c)
            shifts = _offsets(idx_a) if shifted and axis in merged else {}
            positions.append(torch.cat([
                torch.arange(size) + target[q][0] + shifts.get(q, (0, 0))[1]
                for q, (_, size) in _offsets(idx_t).items()
            ]))
        grid = torch.meshgrid(*positions, indexing="ij")
        expected.index_put_(grid, dense_t.to(expected.dtype), accumulate=True)
    return dense_c, expected


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order, merged", MERGES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128], ids=["float64", "complex128"])
def test_oplus_matches_block_diagonal_reference(group_name, order, merged, dtype):
    """The dense direct sum places each operand in its own part of the merged
    sectors, whose dimensions add, and leaves the other axes shared."""
    A, B = _summands(group_name, order, merged, dtype, seed=order)
    C = oplus(A, B, merged)
    axes = set(range(order)) if merged is None else set(merged)
    for axis, idx in enumerate(C.indices):
        dims_a, dims_b = A.indices[axis].sector_dim_map(), B.indices[axis].sector_dim_map()
        if axis in axes:
            assert idx.dim == A.indices[axis].dim + B.indices[axis].dim
        for q, dim in idx.sector_dim_map().items():
            if axis in axes:
                assert dim == dims_a.get(q, 0) + dims_b.get(q, 0)
            else:
                assert dim == dims_a.get(q, dims_b.get(q))
    assert_charge_neutral(C)
    computed, expected = _block_diagonal(C, A, B, axes)
    assert torch.allclose(computed, expected, **tolerance(dtype))


# sectors on axes that are not merged

@pytest.mark.parametrize(
    "rows_a, rows_b",
    [
        pytest.param([(0, 2), (1, 1)], [(0, 2)], id="exclusive-to-A"),
        pytest.param([(0, 2)], [(0, 2), (2, 3)], id="exclusive-to-B"),
        pytest.param([(-1, 1), (0, 2)], [(0, 2), (2, 1)], id="partial-overlap"),
    ],
)
def test_oplus_takes_the_union_of_sectors_that_are_not_merged(rows_a, rows_b):
    """An axis that is not merged carries the union of the sectors of both
    operands, and a block that only one operand holds keeps its values."""
    gen = torch.Generator().manual_seed(6)
    A = _matrix(rows_a, rows_a, {q: torch.randn(d, d, generator=gen) for q, d in rows_a})
    B = _matrix(rows_b, rows_b, {q: torch.randn(d, d, generator=gen) for q, d in rows_b})
    C = oplus(A, B, axes=1)
    charges = sorted({q for q, _ in rows_a} | {q for q, _ in rows_b})
    assert [s.charge for s in C.indices[0].sectors] == charges
    computed, expected = _block_diagonal(C, A, B, {1})
    assert torch.allclose(computed, expected)


def test_oplus_of_operands_without_some_blocks():
    """Blocks missing from an operand stay zero in its part of the output."""
    A = _matrix([(0, 2), (1, 3)], [(0, 2), (1, 3)], {0: torch.ones(2, 2)})
    B = _matrix([(0, 1), (2, 2)], [(0, 1), (2, 2)], {0: 2 * torch.ones(1, 1)})
    C = oplus(A, B)
    assert C.data[(0, 0)].shape == (3, 3)
    computed, expected = _block_diagonal(C, A, B, {0, 1})
    assert torch.allclose(computed, expected)


def test_oplus_drops_abelian_blocks_that_are_zero():
    """An Abelian block that is zero in both operands is not kept."""
    idx = Index(Direction.OUT, make_group("U1"), sectors=(Sector(0, 2), Sector(1, 1)))
    A = Tensor.zeros([idx, idx.flip()], itags=["a", "b"])
    B = Tensor.zeros([idx, idx.flip()], itags=["a", "b"])
    B.data[(1, 1)] = 2 * torch.ones(1, 1, dtype=torch.float64)
    C = oplus(A, B)
    assert set(C.data) == {(1, 1)}
    assert torch.equal(C.data[(1, 1)], torch.tensor([[0.0, 0.0], [0.0, 2.0]], dtype=torch.float64))


def test_oplus_in_a_product_of_two_u1():
    """U1xU1 sectors of the same charge merge, and the others pass through."""
    group = ProductGroup([U1Group(), U1Group()])
    idx_a = Index(Direction.OUT, group, sectors=(Sector((0, 0), 2), Sector((1, -1), 1)))
    idx_b = Index(Direction.OUT, group, sectors=(Sector((0, 0), 1), Sector((2, 0), 2)))
    A = Tensor.random([idx_a, idx_a.flip()], seed=12, itags=["x", "y"])
    B = Tensor.random([idx_b, idx_b.flip()], seed=13, itags=["x", "y"])
    C = oplus(A, B)
    assert C.indices[0].sector_dim_map() == {(0, 0): 3, (1, -1): 1, (2, 0): 2}
    computed, expected = _block_diagonal(C, A, B, {0, 1})
    assert torch.allclose(computed, expected)


# weights

def test_oplus_stacks_independent_weights():
    """Weights of the two operands that are linearly independent are stacked,
    and compression keeps all of them."""
    from nicole.symmetry.delegate import Bridge

    su2 = make_group("SU2")
    idx = Index(Direction.IN, su2, sectors=(Sector(2, 3),))
    out = Index(Direction.OUT, su2, sectors=(Sector(2, 3),))
    A = Tensor.random([idx, idx, idx, out], seed=7, itags=["a", "b", "c", "d"])
    key = (2, 2, 2, 2)
    cgspec = A.intw[key].cgspec
    assert A.intw[key].weights.shape[1] == 3
    A.intw[key] = Bridge(cgspec, torch.eye(3, dtype=torch.float64)[:1])
    data = {key: torch.randn(*A.data[key].shape[:-1], 2, dtype=torch.float64)}
    intw = {key: Bridge(cgspec, torch.eye(3, dtype=torch.float64)[1:])}
    B = Tensor(indices=A.indices, itags=A.itags, data=data, intw=intw, dtype=torch.float64)

    C = oplus(A, B, axes=0)
    assert C.intw[key].num_components == 3
    computed, expected = _block_diagonal(C, A, B, {0})
    assert torch.allclose(computed, expected)


# laws

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order, merged", MERGES[:5])
def test_oplus_adds_squared_norms(group_name, order, merged):
    """The parts of the two operands do not overlap, so their squared norms add."""
    A, B = _summands(group_name, order, merged, seed=8)
    C = oplus(A, B, merged)
    assert math.isclose(C.norm() ** 2, A.norm() ** 2 + B.norm() ** 2, rel_tol=1e-10)


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("merged", [None, [0]], ids=["all", "first"])
def test_oplus_is_associative(group_name, merged):
    """Summing three tensors in either grouping gives the same tensor."""
    A, B = _summands(group_name, 3, merged, seed=9)
    D = random_tensor(group_name, 3, seed=10)
    left = oplus(oplus(A, B, merged), D, merged)
    right = oplus(A, oplus(B, D, merged), merged)
    assert left.indices == right.indices
    computed, expected = dense(left, right)
    assert torch.allclose(computed, expected, **tolerance(A.dtype))


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_oplus_of_a_tensor_with_itself(group_name):
    """A tensor summed with itself doubles every merged sector."""
    A = random_tensor(group_name, 2, seed=11)
    C = oplus(A, A)
    for idx_c, idx_a in zip(C.indices, A.indices):
        assert [s.dim for s in idx_c.sectors] == [2 * s.dim for s in idx_a.sectors]
    computed, expected = _block_diagonal(C, A, A, {0, 1})
    assert torch.allclose(computed, expected, **tolerance(A.dtype))
