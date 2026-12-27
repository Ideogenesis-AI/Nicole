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


"""Tests for the arithmetic of tensors: equality, addition and subtraction,
scaling by a scalar, and the norm.

Equality, addition and subtraction, and scaling each have two sections. The
first pins down the arguments: the forms that agree and every refusal. The
second checks the operation against the same operation on the dense expansion
of its operands, across the Abelian and generic groups of `builders` at real and
complex precision, and then the laws of a vector space: commutativity,
associativity, distributivity and the additive inverse. For a generic group the
sum of blocks of different weights stacks their components, so the dense
reference checks what the stacked blocks represent whatever their components.

The norm is checked against the dense norm, and a last section holds the dtype
invariants that every operation keeps.
"""

import math

import pytest
import torch

# isort: off
from nicole import U1Group, ProductGroup
# isort: on

from nicole.decomp import svd

from nicole import Direction, Index, Sector, Tensor, contract

from ..builders import (
    ABELIAN_GROUPS,
    GENERIC_GROUPS,
    GROUPS,
    dense,
    make_group,
    operands,
    random_tensor,
    tolerance,
)

DTYPES = [
    pytest.param(torch.float64, id="float64"),
    pytest.param(torch.complex128, id="complex128"),
]
ORDERS = [2, 3, 4]
SCALARS = [pytest.param(3, id="int"), pytest.param(-2.5, id="float"),
           pytest.param(1.0 + 0.5j, id="complex")]


def _pair(group_name, order, dtype=torch.float64, seed=0):
    """Two random tensors of the same indices and independent data."""
    return (random_tensor(group_name, order, seed=seed, dtype=dtype),
            random_tensor(group_name, order, seed=seed + 100, dtype=dtype))


def _matrix(sectors, blocks):
    """U(1) matrix of `sectors` holding `blocks`, keyed by charge."""
    idx = Index(Direction.OUT, make_group("U1"), sectors=tuple(Sector(q, d) for q, d in sectors))
    data = {(q, q): block.to(torch.float64) for q, block in blocks.items()}
    return Tensor(indices=(idx, idx.flip()), itags=("i", "j"), data=data)


# =======================================================
#                   equality: arguments
# =======================================================

def test_equality_with_a_non_tensor_is_not_implemented():
    """Comparing with a non-tensor defers to the other operand."""
    A = random_tensor("U1", 2, seed=1)
    assert A.__eq__(42) is NotImplemented
    assert A.__eq__("hello") is NotImplemented
    assert A != 42


# =======================================================
#                  equality: correctness
# =======================================================

# equal tensors

@pytest.mark.parametrize("group_name", GROUPS)
def test_equality_holds_for_the_same_content(group_name):
    """A tensor equals itself, a rebuild from the same seed, and itself divided by
    one."""
    A = random_tensor(group_name, 3, seed=2)
    assert A == A  # noqa: PLR0124
    assert A == random_tensor(group_name, 3, seed=2)
    assert A == A / 1.0


def test_equality_of_scalars():
    """Scalars of the same value are equal."""
    def scalar(value):
        return Tensor(indices=(), itags=(), data={(): torch.tensor(value, dtype=torch.float64)},
                      dtype=torch.float64)

    assert scalar(3.0) == scalar(3.0)
    assert scalar(3.0) != scalar(3.5)


# unequal tensors

def _unequal_variant(A, case):
    """Copy of `A` that differs from it in `case` only."""
    if case == "values":
        B = A.clone()
        key = next(iter(B.data))
        B.data[key] = B.data[key] + 1.0
        return B
    if case == "block-keys":
        B = A.clone()
        key = next(iter(B.data))
        del B.data[key]
        if B.intw is not None:
            del B.intw[key]
        return B
    if case == "dtype":
        return A.to(dtype=torch.complex128)
    if case == "precision":
        return A.to(dtype=torch.float32)
    if case == "intertwiner-absent":
        B = A.clone()
        B.intw = None
        return B
    from nicole.symmetry.delegate import Bridge

    B = A.clone()
    key = next(iter(B.intw))
    weights = B.intw[key].weights.clone()
    weights[0, 0] += 1.0
    B.intw[key] = Bridge(B.intw[key].cgspec, weights)
    return B


@pytest.mark.parametrize("case", ["values", "block-keys", "dtype", "precision"])
@pytest.mark.parametrize("group_name", GROUPS)
def test_equality_fails_on_any_difference(group_name, case):
    """Tensors that differ in a value, a block, or the dtype are not equal, even
    when their values agree, as a real tensor and its complex copy do."""
    A = random_tensor(group_name, 3, seed=3)
    assert A != _unequal_variant(A, case)


@pytest.mark.parametrize("case", ["intertwiner-absent", "weights"])
@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_equality_fails_on_different_intertwiners(group_name, case):
    """Generic tensors of equal blocks and different intertwiners are not equal."""
    A = random_tensor(group_name, 3, seed=4)
    assert A != _unequal_variant(A, case)


def _structural_variant(case):
    """Pair of U(1) or SU(2) tensors whose indices differ in `case`."""
    u1 = make_group("U1")
    idx = Index(Direction.OUT, u1, sectors=(Sector(0, 2), Sector(1, 1)))
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["a", "b"])
    if case == "order":
        return A, Tensor.random([idx, idx.flip(), idx], seed=1, itags=["a", "b", "c"])
    if case == "sector-dimension":
        other = Index(Direction.OUT, u1, sectors=(Sector(0, 2), Sector(1, 3)))
    elif case == "sectors":
        other = Index(Direction.OUT, u1, sectors=(Sector(0, 3),))
    else:
        other = Index(Direction.OUT, make_group("SU2"), sectors=(Sector(0, 2), Sector(1, 1)))
    return A, Tensor.random([other, other.flip()], seed=1, itags=["a", "b"])


@pytest.mark.parametrize("case", ["order", "sector-dimension", "sectors", "group"])
def test_equality_fails_on_different_indices(case):
    """Tensors of different orders, sectors or groups are not equal."""
    A, B = _structural_variant(case)
    assert A != B


# =======================================================
#           addition and subtraction: arguments
# =======================================================

# refusals

def _incompatible(case):
    """Pair of U(1) tensors that cannot be added, by `case`."""
    u1 = make_group("U1")
    out = Index(Direction.OUT, u1, sectors=(Sector(0, 2),))
    inn = Index(Direction.IN, u1, sectors=(Sector(0, 2),))
    A = Tensor.random([out, inn], seed=1, itags=["a", "b"])
    if case == "order":
        return A, Tensor.random([out, inn, out], seed=2, itags=["a", "b", "c"])
    if case == "directions":
        return A, Tensor.random([inn, inn], seed=2, itags=["a", "b"])
    wider = Index(Direction.IN, u1, sectors=(Sector(0, 3),))
    return A, Tensor.random([out, wider], seed=2, itags=["a", "b"])


@pytest.mark.parametrize("op", ["add", "sub"])
@pytest.mark.parametrize(
    "case, match",
    [
        ("order", "different order"),
        ("directions", "directions must match"),
        ("sector-dimension", "Sector with charge .* has dimension"),
    ],
)
def test_addition_rejects_incompatible_operands(op, case, match):
    """Operands of different orders, directions or sector dimensions are refused."""
    A, B = _incompatible(case)
    with pytest.raises(ValueError, match=match):
        A + B if op == "add" else A - B


# =======================================================
#          addition and subtraction: correctness
# =======================================================

# dense reference

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_addition_and_subtraction_match_dense_reference(group_name, order, dtype):
    """The dense sum and difference are those of the dense operands."""
    A, B = _pair(group_name, order, dtype, seed=order)
    S, D, dense_a, dense_b = dense(A + B, A - B, A, B)
    assert torch.allclose(S, dense_a + dense_b, **tolerance(dtype))
    assert torch.allclose(D, dense_a - dense_b, **tolerance(dtype))
    assert (A + B).dtype == dtype


@pytest.mark.parametrize("group_name", GROUPS)
def test_addition_of_blocks_held_by_one_operand(group_name):
    """A block that only one operand holds passes to the sum as it is, and to
    the difference with its sign."""
    A, B = _pair(group_name, 3, seed=11)
    keys = list(A.data)
    for key in keys[::2]:
        del A.data[key]
        if A.intw is not None:
            del A.intw[key]
    for key in keys[1::3]:
        del B.data[key]
        if B.intw is not None:
            del B.intw[key]
    assert set((A + B).data) == set(A.data) | set(B.data)
    S, D, dense_a, dense_b = dense(A + B, A - B, A, B)
    assert torch.allclose(S, dense_a + dense_b, **tolerance(A.dtype))
    assert torch.allclose(D, dense_a - dense_b, **tolerance(A.dtype))


@pytest.mark.parametrize("group_name", GROUPS)
def test_sum_of_three(group_name):
    """A chain of sums matches the dense sum of all its terms."""
    A, B = _pair(group_name, 3, seed=12)
    C = random_tensor(group_name, 3, seed=13)
    T, dense_a, dense_b, dense_c = dense(A + B + C, A, B, C)
    assert torch.allclose(T, dense_a + dense_b + dense_c, **tolerance(A.dtype))


# union of sectors

def test_addition_takes_the_union_of_sectors():
    """Operands of partly overlapping sectors add on the overlap, and keep the
    blocks only one of them holds."""
    A = _matrix([(-1, 2), (0, 2), (1, 2)],
                {-1: torch.ones(2, 2), 0: 2 * torch.ones(2, 2), 1: 3 * torch.ones(2, 2)})
    B = _matrix([(0, 2), (1, 2), (2, 3)],
                {0: 10 * torch.ones(2, 2), 1: 20 * torch.ones(2, 2), 2: 30 * torch.ones(3, 3)})
    S = A + B
    D = A - B
    assert [s.charge for s in S.indices[0].sectors] == [-1, 0, 1, 2]
    assert set(S.data) == {(-1, -1), (0, 0), (1, 1), (2, 2)}
    expected = {-1: 1.0, 0: 12.0, 1: 23.0, 2: 30.0}
    for q, value in expected.items():
        assert torch.equal(S.data[(q, q)], torch.full_like(S.data[(q, q)], value))
    assert torch.equal(D.data[(2, 2)], -B.data[(2, 2)])
    assert torch.equal(D.data[(-1, -1)], A.data[(-1, -1)])


def test_addition_of_disjoint_blocks():
    """Operands of the same indices and disjoint blocks add to both blocks."""
    A = _matrix([(0, 2), (1, 2)], {0: torch.ones(2, 2)})
    B = _matrix([(0, 2), (1, 2)], {1: 5 * torch.ones(2, 2)})
    S = A + B
    assert S.dtype == torch.float64
    assert set(S.data) == {(0, 0), (1, 1)}
    assert torch.equal(S.data[(1, 1)], B.data[(1, 1)])


def test_addition_in_a_product_of_two_u1():
    """Blocks of U1xU1 charges add and subtract as their keys pair them."""
    group = ProductGroup([U1Group(), U1Group()])
    idx = Index(Direction.OUT, group, sectors=(Sector((0, 0), 2), Sector((1, -1), 1)))
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["x", "y"])
    B = Tensor.random([idx, idx.flip()], seed=2, itags=["x", "y"])
    S, D = A + B, A - B
    assert set(S.data) == set(A.data) == {((0, 0), (0, 0)), ((1, -1), (1, -1))}
    for key in A.data:
        assert torch.allclose(S.data[key], A.data[key] + B.data[key])
        assert torch.allclose(D.data[key], A.data[key] - B.data[key])


# weights

@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("alpha", [3.0, -2.0, 0.75])
def test_addition_of_collinear_weights_keeps_one_component(group_name, alpha):
    """Weights that differ by a factor combine into the weights of the first
    operand, without stacking a second component."""
    from nicole.symmetry.delegate import Bridge

    A = random_tensor(group_name, 3, seed=14, components=None)
    B = random_tensor(group_name, 3, seed=15, components=None)
    for key in B.intw:
        B.intw[key] = Bridge(A.intw[key].cgspec, A.intw[key].weights * alpha)
    for C, sign in ((A + B, 1), (A - B, -1)):
        for key in C.data:
            assert C.intw[key].num_components == 1
            assert torch.allclose(C.intw[key].weights, A.intw[key].weights)
            assert torch.allclose(C.data[key], A.data[key] + sign * alpha * B.data[key])


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_addition_of_identical_weights_compresses_components(group_name):
    """The sum of a tensor and itself stacks no components: compression leaves at
    most the components of the tensor, and at most its outer multiplicity."""
    A = random_tensor(group_name, 4, seed=16)
    S = A + A
    for key, bridge in A.intw.items():
        assert S.intw[key].num_components <= bridge.num_components
        assert S.intw[key].num_components <= bridge.weights.shape[1]
    computed, reference = dense(S, A)
    assert torch.allclose(computed, 2 * reference, **tolerance(A.dtype))


# laws

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_addition_laws(group_name, dtype):
    """Addition commutes and associates, a tensor minus itself vanishes, and
    subtraction is the addition of the negative."""
    A, B = _pair(group_name, 3, dtype, seed=17)
    C = random_tensor(group_name, 3, seed=18, dtype=dtype)
    tol = tolerance(dtype)
    for lhs, rhs in (
        (A + B, B + A),
        ((A + B) + C, A + (B + C)),
        (A - B, A + (-B)),
        (A - B, -(B - A)),
    ):
        computed, reference = dense(lhs, rhs)
        assert torch.allclose(computed, reference, **tol)
    assert (A - A).norm() < 1e-12
    zero = Tensor.zeros(A.indices, itags=A.itags, dtype=dtype)
    computed, reference = dense(A + zero, A)
    assert torch.allclose(computed, reference, **tol)


# =======================================================
#      scalar multiplication and division: arguments
# =======================================================

# forms

@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize("scalar", SCALARS)
def test_scaling_forms_agree(group_name, scalar):
    """Left and right multiplication agree, and division is multiplication by
    the reciprocal."""
    A = random_tensor(group_name, 3, seed=21)
    for lhs, rhs in ((scalar * A, A * scalar), (A / scalar, A * (1 / scalar))):
        assert set(lhs.data) == set(rhs.data)
        for key in lhs.data:
            assert torch.allclose(lhs.data[key], rhs.data[key])


def test_scaling_a_scalar_tensor():
    """A scalar tensor scales and divides as its value."""
    s = Tensor(indices=(), itags=(), data={(): torch.tensor(6.0, dtype=torch.float64)},
               dtype=torch.float64)
    assert (s / 3.0).item() == pytest.approx(2.0)
    assert (2 * s).item() == pytest.approx(12.0)
    assert (s * 1j).dtype == torch.complex128


# =======================================================
#     scalar multiplication and division: correctness
# =======================================================

# dense reference

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("scalar", SCALARS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_scaling_matches_dense_reference(group_name, scalar, dtype):
    """The dense product, quotient and negative are those of the dense tensor,
    and a complex scalar promotes a real tensor."""
    A = random_tensor(group_name, 3, seed=22, dtype=dtype)
    M, Q, N, reference = dense(A * scalar, A / scalar, -A, A)
    tol = tolerance(torch.complex128)
    assert torch.allclose(M, reference * scalar, **tol)
    assert torch.allclose(Q, reference / scalar, **tol)
    assert torch.allclose(N, -reference, **tol)
    expected = torch.complex128 if isinstance(scalar, complex) or dtype.is_complex else dtype
    assert (A * scalar).dtype == expected


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("scalar", SCALARS)
def test_scaling_keeps_the_weights(group_name, scalar):
    """A generic tensor scales its blocks and keeps its weights."""
    A = random_tensor(group_name, 4, seed=23)
    for B in (A * scalar, A / scalar, -A):
        assert set(B.intw) == set(A.intw)
        for key, bridge in A.intw.items():
            assert torch.allclose(B.intw[key].weights, bridge.weights.to(B.intw[key].weights.dtype))


# laws

@pytest.mark.parametrize("group_name", GROUPS)
def test_scaling_distributes(group_name):
    """Scaling distributes over a sum of tensors and over a sum of scalars,
    composes, and negation is an involution."""
    A, B = _pair(group_name, 3, seed=24)
    a, b = 2.0, -0.5 + 1j
    for lhs, rhs in (
        (a * (A + B), a * A + a * B),
        ((a + b) * A, a * A + b * A),
        (a * (b * A), (a * b) * A),
        (-(-A), A),  # noqa: B002
        (2 * A + 3 * B - A, A + 3 * B),
    ):
        computed, reference = dense(lhs, rhs)
        assert torch.allclose(computed, reference, **tolerance(torch.complex128))


# =======================================================
#                    norm: correctness
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_norm_matches_dense_reference(group_name, order, dtype):
    """The norm is the Frobenius norm of the dense tensor."""
    A = random_tensor(group_name, order, seed=31, dtype=dtype)
    (reference,) = dense(A)
    assert math.isclose(A.norm(), torch.linalg.vector_norm(reference).item(), rel_tol=1e-12)


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("scalar", SCALARS)
def test_norm_is_absolutely_homogeneous(group_name, scalar):
    """Scaling multiplies the norm by the modulus of the scalar."""
    A = random_tensor(group_name, 3, seed=32)
    assert math.isclose((A * scalar).norm(), abs(scalar) * A.norm(), rel_tol=1e-12)
    assert math.isclose((A / scalar).norm(), A.norm() / abs(scalar), rel_tol=1e-12)


@pytest.mark.parametrize("group_name", GROUPS)
def test_norm_obeys_the_triangle_inequality(group_name):
    """The norm of a sum is at most the sum of the norms."""
    A, B = _pair(group_name, 3, seed=33)
    assert (A + B).norm() <= A.norm() + B.norm() + 1e-12
    assert (A + B).norm() >= abs(A.norm() - B.norm()) - 1e-12


@pytest.mark.parametrize("group_name", ABELIAN_GROUPS + ["SU2"])
def test_norm_of_a_zero_tensor(group_name):
    """A zero tensor has norm zero."""
    A = random_tensor(group_name, 2, seed=34)
    assert Tensor.zeros(A.indices, itags=A.itags).norm() == 0.0


def test_norm_of_a_tensor_without_blocks():
    """Indices that admit no block give a tensor of no blocks, no sectors, and
    norm zero."""
    idx = Index(Direction.OUT, make_group("U1"), sectors=(Sector(1, 2),))
    for T in (Tensor.zeros([idx, idx], itags=["a", "b"]), Tensor.random([idx, idx], seed=1)):
        assert T.data == {}
        assert all(index.sectors == () for index in T.indices)
        assert T.norm() == 0.0


# =======================================================
#                          dtypes
# =======================================================

# promotion

@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_addition_promotes_to_the_wider_dtype(group_name):
    """A sum of single and double precision is double, and of real and complex
    is complex, including the blocks only one operand holds."""
    A = random_tensor(group_name, 2, seed=41, dtype=torch.float32)
    B = random_tensor(group_name, 2, seed=42, dtype=torch.float64)
    C = random_tensor(group_name, 2, seed=43, dtype=torch.complex128)
    assert (A + B).dtype == torch.float64
    assert (B - C).dtype == torch.complex128
    del C.data[next(iter(C.data))]
    if C.intw is not None:
        C.intw = {key: C.intw[key] for key in C.data}
    assert all(block.dtype == torch.complex128 for block in (B + C).data.values())


# invariants

def _max_abs_imag_weight(tensor):
    """Largest imaginary part across the intertwiner weights of `tensor`."""
    return max(bridge.weights.imag.abs().max().item() for bridge in tensor.intw.values())


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_intertwiner_weights_stay_real_through_operations(group_name):
    """Weight values have no imaginary part whatever is done to a tensor.

    Every weight descends from a Clebsch-Gordan coefficient, R-symbol, X-symbol
    or Frobenius-Schur phase, none of which yuzuha computes in complex
    arithmetic, and every operation combining weights is real-linear.
    `Bridge.conj` and the unconjugated weight overlap in contract both rely on
    this, so the imaginary part must be exactly zero.
    """
    A, B = operands(group_name, "ab,bc", seed=44)

    complex_a = A * (1 + 0.5j)
    assert complex_a.dtype is torch.complex128
    assert _max_abs_imag_weight(complex_a) == 0.0
    assert _max_abs_imag_weight(complex_a.conj()) == 0.0
    assert _max_abs_imag_weight(complex_a + complex_a) == 0.0
    assert _max_abs_imag_weight(contract(complex_a, B * (1 + 0.5j))) == 0.0

    U, _, Vh = svd(complex_a, 1)
    assert _max_abs_imag_weight(U) == 0.0
    assert _max_abs_imag_weight(Vh) == 0.0

    complex_a.regularize()
    assert _max_abs_imag_weight(complex_a) == 0.0


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_real_dtype_survives_every_operation(group_name):
    """Nothing promotes a real tensor to complex unless a complex operand does."""
    A, C = operands(group_name, "ab,bc", seed=46)
    B = random_tensor(group_name, 2, seed=47)

    for T in (A + B, A - B, A * 2.0, A * 2, A / 2.0, -A, A.conj(), contract(A, C)):
        assert T.dtype is torch.float64

    U, S_blocks, Vh = svd(A, 1)
    assert U.dtype is torch.float64
    assert Vh.dtype is torch.float64
    assert all(block.dtype is torch.float64 for block in S_blocks.values())
