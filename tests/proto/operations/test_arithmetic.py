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


"""Tests for Tensor arithmetic operations."""

import math
import torch
import pytest

from nicole import Direction, Index, Sector, Tensor, U1Group, Z2Group, SU2Group
from nicole import contract
from nicole.decomp import svd
from nicole.symmetry.product import ProductGroup
import nicole.proto.symmetry.delegate as dg
from ..utils import assert_blocks_equal, populate_random_weights


# Equality tests

def test_eq_identical_tensor():
    """A tensor equals itself."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    assert A == A


def test_eq_same_content():
    """Two tensors constructed identically are equal."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    B = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    assert A == B


def test_eq_different_block_keys():
    """Tensors sharing indices but not block keys are not equal."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    B = A.clone()
    del B.data[(0, 0)]
    assert A != B


def test_eq_different_values():
    """Tensors with different block values are not equal."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    B = Tensor.random([idx, idx.flip()], seed=2, itags=["A", "B"])
    assert A != B


def test_eq_different_order():
    """Tensors with different number of indices are not equal."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    B = Tensor.random([idx, idx.flip(), idx], seed=1, itags=["A", "B", "C"])
    assert A != B


def test_eq_different_sectors():
    """Tensors whose indices differ only in sectors are not equal."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    idx_b = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    A = Tensor.random([idx_a, idx_a.flip()], seed=1, itags=["A", "B"])
    B = Tensor.random([idx_b, idx_b.flip()], seed=1, itags=["A", "B"])
    assert A != B


def test_eq_different_index_structure():
    """Tensors with entirely different index structures are not equal."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    idx_b = Index(Direction.OUT, group, sectors=(Sector(0, 3),))
    A = Tensor.random([idx_a, idx_a.flip()], seed=1, itags=["A", "B"])
    B = Tensor.random([idx_b, idx_b.flip()], seed=1, itags=["A", "B"])
    assert A != B


def test_eq_scalar_tensor():
    """Scalar tensors with the same value are equal."""
    s1 = Tensor(indices=(), itags=(), data={(): torch.tensor(3.0)}, dtype=torch.float64)
    s2 = Tensor(indices=(), itags=(), data={(): torch.tensor(3.0)}, dtype=torch.float64)
    assert s1 == s2


def test_eq_non_tensor_returns_not_implemented():
    """Comparing Tensor with a non-Tensor returns NotImplemented."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    assert A.__eq__(42) is NotImplemented
    assert A.__eq__("hello") is NotImplemented


def test_eq_after_scaling():
    """A / 1.0 equals A exactly (no numerical drift)."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    A = Tensor.random([idx, idx.flip()], seed=5, itags=["A", "B"])
    assert A == A / 1.0


def test_eq_su2_identical():
    """SU(2) tensor equals itself."""
    group = SU2Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    A = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    assert A == A


def test_eq_su2_same_content():
    """Two identically constructed SU(2) tensors are equal."""
    group = SU2Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    A = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    B = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    assert A == B


def test_eq_mixed_abelian_and_su2():
    """An Abelian tensor and an SU(2) tensor with the same data keys are not equal."""
    u1 = U1Group()
    su2 = SU2Group()
    idx_u1 = Index(Direction.IN, u1, sectors=(Sector(1, 2),))
    idx_su2 = Index(Direction.IN, su2, sectors=(Sector(1, 2),))
    A = Tensor.random([idx_u1, idx_u1.flip()], seed=1, itags=["a", "b"])
    B = Tensor.random([idx_su2, idx_su2.flip()], seed=1, itags=["a", "b"])
    # Different groups, so the index structure check catches this
    assert A != B


def test_eq_intw_present_vs_absent():
    """Tensors that differ only in intw presence (one None, one not) are not equal."""
    group = SU2Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    A = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    # Manually strip the intertwiner from a clone to simulate the mismatch
    B = A.clone()
    B.intw = None
    assert A != B


@pytest.mark.proto_only
def test_eq_su2_different_intw():
    """SU(2) tensors with different intertwiner weights are not equal."""
    group = SU2Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    A = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    B = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    # Perturb one intertwiner weight in B
    key = next(iter(B.intw))
    w = B.intw[key].weights.clone()
    w[0, 0] += 1.0
    B.intw[key] = dg.Bridge(cgspec=B.intw[key].cgspec, weights=w)
    assert A != B


def test_eq_different_dtype():
    """Tensors holding the same values at different dtypes are not equal."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    A = Tensor.random([idx, idx.flip()], seed=42, itags=["a", "b"])
    B = A.to(dtype=torch.complex128)
    # Every imaginary part is zero, so only the dtype separates them
    assert all(torch.equal(A.data[k], B.data[k].real) for k in A.data)
    assert A != B


def test_eq_different_precision():
    """Tensors that differ only in floating-point precision are not equal."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    A = Tensor.zeros([idx, idx.flip()], itags=["a", "b"])
    B = Tensor.zeros([idx, idx.flip()], dtype=torch.float32, itags=["a", "b"])
    assert A != B


# Addition tests

def test_addition_simple():
    """Test simple tensor addition."""
    group = U1Group()
    indices = [
        Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1))),
        Index(Direction.IN, group, sectors=(Sector(0, 3), Sector(1, 1))),
    ]
    itags = ["L", "R"]
    
    A = Tensor.random(indices, seed=1, itags=itags)
    B = Tensor.random(indices, seed=2, itags=itags)
    
    C = A + B
    
    for key in C.data:
        expected = A.data[key] + B.data[key]
        assert torch.allclose(C.data[key], expected)


def test_addition_multi_tensor():
    """Test addition of multiple tensors."""
    group = U1Group()
    indices = [
        Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1))),
        Index(Direction.IN, group, sectors=(Sector(0, 3), Sector(2, 1))),
        Index(Direction.OUT, group, sectors=(Sector(0, 2),)),
    ]
    itags = ["L", "M", "R"]

    A = Tensor.random(indices, seed=1, itags=itags)
    B = Tensor.random(indices, seed=2, itags=itags)
    C = Tensor.random(indices, seed=3, itags=itags)

    sum_tensor = A + B + C
    manual_data = {}
    for key in sum_tensor.data:
        manual_data[key] = A.data[key] + B.data[key] + C.data[key]
        assert torch.allclose(sum_tensor.data[key], manual_data[key])


def test_addition_zero_tensor():
    """Test adding zero tensor."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    Z = Tensor.zeros([idx, idx.flip()], itags=["A", "B"])
    
    result = A + Z
    assert_blocks_equal(result, A)


def test_addition_commutative():
    """Test that addition is commutative."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    B = Tensor.random([idx, idx.flip()], seed=2, itags=["A", "B"])
    
    assert_blocks_equal(A + B, B + A)


def test_addition_associative():
    """Test that addition is associative."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    B = Tensor.random([idx, idx.flip()], seed=2, itags=["A", "B"])
    C = Tensor.random([idx, idx.flip()], seed=3, itags=["A", "B"])
    
    assert_blocks_equal((A + B) + C, A + (B + C))


def test_addition_requires_matching_structure():
    """Test that addition requires matching structure."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 1),))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 1),))
    tensor = Tensor.random([idx_a, idx_b], seed=7, itags=["A", "B"])

    # Different sector structure on B
    idx_b_mismatch = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    tensor_mismatch = Tensor.random([idx_a, idx_b_mismatch], seed=9, itags=["A", "B"])

    with pytest.raises(ValueError, match="Sector with charge .* has dimension"):
        _ = tensor + tensor_mismatch


def test_addition_requires_matching_directions():
    """Test that addition requires matching directions."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_flipped = idx.flip()
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx, idx2], seed=1, itags=["A", "B"])
    B = Tensor.random([idx_flipped, idx2], seed=2, itags=["A", "B"])
    
    with pytest.raises(ValueError, match="directions must match"):
        _ = A + B


def test_addition_requires_matching_order():
    """Test that addition requires matching tensor order."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    B = Tensor.random([idx, idx.flip(), idx], seed=2, itags=["A", "B", "C"])
    
    with pytest.raises(ValueError, match="different order"):
        _ = A + B


# Subtraction tests

def test_subtraction_simple():
    """Test simple tensor subtraction."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    B = Tensor.random([idx, idx.flip()], seed=2, itags=["A", "B"])
    
    C = A - B
    
    for key in C.data:
        expected = A.data[key] - B.data[key]
        assert torch.allclose(C.data[key], expected)


def test_subtraction_self_gives_zero():
    """Test that A - A gives zero."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    
    result = A - A
    
    for block in result.data.values():
        assert torch.allclose(block, torch.zeros_like(block))


def test_subtraction_inverse_of_addition():
    """Test that subtraction is inverse of addition."""
    group = U1Group()
    indices = [
        Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1))),
        Index(Direction.IN, group, sectors=(Sector(0, 3), Sector(2, 1))),
        Index(Direction.OUT, group, sectors=(Sector(0, 2),)),
    ]
    itags = ["L", "M", "R"]

    A = Tensor.random(indices, seed=1, itags=itags)
    B = Tensor.random(indices, seed=2, itags=itags)
    C = Tensor.random(indices, seed=3, itags=itags)

    sum_tensor = A + B + C
    restored = sum_tensor - B - C
    assert_blocks_equal(restored, A)


# Scalar multiplication tests

def test_scalar_multiplication_int():
    """Test scalar multiplication with integer."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    
    result = A * 3
    
    for key in A.data:
        assert torch.allclose(result.data[key], A.data[key] * 3)


def test_scalar_multiplication_float():
    """Test scalar multiplication with float."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    
    result = A * 2.5
    
    for key in A.data:
        assert torch.allclose(result.data[key], A.data[key] * 2.5)


def test_scalar_multiplication_complex():
    """Test scalar multiplication with complex number."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 1)))
    tensor = Tensor.random([idx_a, idx_b], seed=123, dtype=torch.complex128, itags=["A", "B"])

    scaled = tensor * (2 - 3j)
    for key in tensor.data:
        assert torch.allclose(scaled.data[key], tensor.data[key] * (2 - 3j))


def test_scalar_multiplication_left():
    """Test left scalar multiplication (rmul)."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    
    result = 3.5 * A
    
    for key in A.data:
        assert torch.allclose(result.data[key], A.data[key] * 3.5)


def test_scalar_multiplication_commutative():
    """Test that scalar multiplication is commutative."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    
    assert_blocks_equal(A * 2.5, 2.5 * A)


def test_scalar_multiplication_zero():
    """Test scalar multiplication by zero."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    
    result = A * 0
    
    for block in result.data.values():
        assert torch.allclose(block, torch.zeros_like(block))


def test_scalar_multiplication_su2_preserves_intw():
    """Test scalar multiplication with SU(2) preserves intertwiner."""
    group = SU2Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    A = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    populate_random_weights(A, seed=42)

    scalar = 2.5
    B = A * scalar
    
    # Intertwiner should be preserved (not None)
    assert B.intw is not None
    assert set(B.intw.keys()) == set(A.intw.keys())
    
    # Weights should be unchanged
    for key in A.intw.keys():
        assert torch.allclose(B.intw[key].weights, A.intw[key].weights)
    
    # Data should be scaled
    for key in A.data.keys():
        assert torch.allclose(B.data[key], A.data[key] * scalar)


def test_scalar_multiplication_su2_norm_scaling():
    """Test that norm scales correctly: ||α*T|| = |α| * ||T||."""
    group = SU2Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    A = Tensor.random([idx1, idx2, idx3], seed=42, itags=["a", "b", "c"])
    populate_random_weights(A, seed=42)
    original_norm = A.norm()
    
    # Test with positive scalar
    B = A * 3.0
    assert math.isclose(B.norm(), 3.0 * original_norm, rel_tol=1e-10)
    
    # Test with negative scalar
    C = A * (-2.0)
    assert math.isclose(C.norm(), 2.0 * original_norm, rel_tol=1e-10)
    
    # Test with complex scalar
    D = A * (1.0 + 1.0j)
    expected_norm = abs(1.0 + 1.0j) * original_norm
    assert math.isclose(D.norm(), expected_norm, rel_tol=1e-10)


def test_scalar_multiplication_su2_4th_order():
    """Test scalar multiplication with 4 indices (non-trivial OM)."""
    group = SU2Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx3 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx4 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    A = Tensor.random([idx1, idx2, idx3, idx4], seed=42, itags=["a", "b", "c", "d"])
    populate_random_weights(A, seed=42)

    # Verify non-trivial OM
    key = (1, 1, 1, 1)
    if key in A.intw:
        assert A.intw[key].om_dimension > 1
    
    scalar = 1.5
    B = A * scalar
    
    # Weights preserved, data scaled
    for key in A.intw.keys():
        assert torch.allclose(B.intw[key].weights, A.intw[key].weights)
        assert torch.allclose(B.data[key], A.data[key] * scalar)


# Negation tests

def test_negation_abelian():
    """Negation flips the sign of every block."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    B = -A
    for key in A.data:
        assert torch.allclose(B.data[key], -A.data[key])


def test_negation_double():
    """Double negation recovers the original tensor."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    A = Tensor.random([idx, idx.flip()], seed=2, itags=["A", "B"])
    assert_blocks_equal(-(-A), A)


def test_negation_su2_preserves_intw():
    """Negation of an SU(2) tensor preserves the intertwiner."""
    group = SU2Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    A = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    B = -A
    assert B.intw is not None
    for key in A.intw:
        assert torch.allclose(B.intw[key].weights, A.intw[key].weights)
    for key in A.data:
        assert torch.allclose(B.data[key], -A.data[key])


# Scalar division tests

def test_scalar_division_int():
    """Test scalar division by an integer promotes dtype to float."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))

    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])

    B = A / 4
    for key in A.data:
        assert torch.allclose(B.data[key], A.data[key] / 4)
    # 1/int is float in Python, so dtype must be at least float64
    assert B.dtype == torch.float64


def test_scalar_division_float():
    """Test scalar division by a float."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))

    A = Tensor.random([idx, idx.flip()], seed=2, itags=["A", "B"])

    B = A / 2.5
    for key in A.data:
        assert torch.allclose(B.data[key], A.data[key] / 2.5)


def test_scalar_division_complex():
    """Test scalar division by a complex number."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 1)))
    A = Tensor.random([idx_a, idx_b], seed=5, dtype=torch.complex128, itags=["A", "B"])

    c = 2.0 + 1.0j
    B = A / c
    for key in A.data:
        assert torch.allclose(B.data[key], A.data[key] / c)


def test_scalar_division_consistent_with_multiplication():
    """Test that A / c equals A * (1/c) for all scalar types."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    A = Tensor.random([idx, idx.flip()], seed=7, itags=["A", "B"])

    for c in [2, 2.5, 1.0 + 0.5j]:
        assert_blocks_equal(A / c, A * (1 / c))


def test_scalar_division_scalar_tensor():
    """Test division of a 0D scalar tensor."""
    group = U1Group()
    s = Tensor(indices=(), itags=(), data={(): torch.tensor(6.0, dtype=torch.float64)},
               dtype=torch.float64)

    t = s / 3.0
    assert torch.allclose(t.data[()], torch.tensor(2.0, dtype=torch.float64))


def test_scalar_division_su2_preserves_intw():
    """Test that SU(2) tensor division preserves intertwiner weights."""
    group = SU2Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))

    A = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    populate_random_weights(A, seed=42)

    B = A / 2.0

    assert B.intw is not None
    assert set(B.intw.keys()) == set(A.intw.keys())
    for key in A.intw.keys():
        assert torch.allclose(B.intw[key].weights, A.intw[key].weights)
    for key in A.data.keys():
        assert torch.allclose(B.data[key], A.data[key] / 2.0)


def test_scalar_division_norm_scaling():
    """Test that ||A / c|| == ||A|| / |c|."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    A = Tensor.random([idx, idx.flip()], seed=3, itags=["A", "B"])
    original_norm = A.norm()

    assert math.isclose((A / 4.0).norm(), original_norm / 4.0, rel_tol=1e-10)
    assert math.isclose((A / (2.0 + 1.0j)).norm(), original_norm / abs(2.0 + 1.0j), rel_tol=1e-10)


# Norm tests

def test_norm_positive():
    """Test that norm is always non-negative."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    
    assert A.norm() >= 0


def test_norm_zero_iff_zero_tensor():
    """Test that norm is zero iff tensor is zero."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    Z = Tensor.zeros([idx, idx.flip()], itags=["A", "B"])
    
    assert Z.norm() == 0.0


def test_norm_linear_scaling():
    """Test that norm scales linearly with scalar multiplication."""
    idx = Index(Direction.OUT, U1Group(), sectors=(Sector(0, 4),))
    tensor = Tensor.random([idx, idx.flip()], seed=0, itags=["X", "Y"])
    scaled = tensor * 5.0
    assert math.isclose(scaled.norm(), tensor.norm() * 5.0)


def test_norm_manual_computation():
    """Test norm against manual computation."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2)))
    tensor = Tensor.random([idx, idx.flip()], seed=11, itags=["A", "B"])
    
    manual = torch.sqrt(sum(torch.sum(torch.abs(block) ** 2) for block in tensor.data.values()))
    
    assert math.isclose(tensor.norm(), manual.item())


def test_norm_complex():
    """Test norm with complex tensors."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 3),))
    
    tensor = Tensor.random([idx, idx.flip()], dtype=torch.complex128, seed=1, itags=["A", "B"])
    
    manual = float(torch.sqrt(sum(torch.sum(torch.abs(block) ** 2) for block in tensor.data.values())))
    
    assert math.isclose(tensor.norm(), manual)


# Mixed operations tests

def test_combined_arithmetic_operations():
    """Test combining multiple arithmetic operations."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    B = Tensor.random([idx, idx.flip()], seed=2, itags=["A", "B"])
    C = Tensor.random([idx, idx.flip()], seed=3, itags=["A", "B"])
    
    # Test: 2*A + 3*B - C
    result = 2 * A + 3 * B - C
    
    for key in result.data:
        expected = 2 * A.data[key] + 3 * B.data[key] - C.data[key]
        assert torch.allclose(result.data[key], expected)


def test_dtype_promotion():
    """Test that dtype is promoted correctly."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx, idx.flip()], dtype=torch.float32, seed=1, itags=["A", "B"])
    B = Tensor.random([idx, idx.flip()], dtype=torch.float64, seed=2, itags=["A", "B"])
    
    result = A + B
    
    assert result.dtype == torch.float64


def test_complex_dtype_promotion():
    """Test dtype promotion with complex types."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx, idx.flip()], dtype=torch.float64, seed=1, itags=["A", "B"])
    
    result = A * (1 + 2j)
    
    assert result.dtype.is_complex


def test_z2_arithmetic():
    """Test arithmetic operations with Z2 symmetry."""
    group = Z2Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["A", "B"])
    B = Tensor.random([idx, idx.flip()], seed=2, itags=["A", "B"])
    
    C = A + B
    D = A - B
    E = 2.5 * A
    
    # Just verify operations complete without errors
    assert C.norm() > 0
    assert D.norm() >= 0
    assert E.norm() > 0


# ProductGroup integration tests for arithmetic

def test_product_group_addition():
    """Test addition with ProductGroup."""
    group = ProductGroup([U1Group(), U1Group()])
    idx = Index(Direction.OUT, group, sectors=(
        Sector((0, 0), 2),
        Sector((1, -1), 1),
    ))
    
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["x", "y"])
    B = Tensor.random([idx, idx.flip()], seed=2, itags=["x", "y"])
    
    C = A + B
    
    assert set(C.data.keys()) == set(A.data.keys())
    # Verify block-wise addition
    for key in C.data:
        expected = A.data[key] + B.data[key]
        assert torch.allclose(C.data[key], expected)


def test_product_group_subtraction():
    """Test subtraction with ProductGroup."""
    group = ProductGroup([U1Group(), Z2Group()])
    idx = Index(Direction.OUT, group, sectors=(
        Sector((0, 0), 2),
        Sector((1, 1), 1),
    ))
    
    A = Tensor.random([idx, idx.flip()], seed=10, itags=["y", "z"])
    B = Tensor.random([idx, idx.flip()], seed=11, itags=["y", "z"])
    
    C = A - B
    
    for key in C.data:
        expected = A.data[key] - B.data[key]
        assert torch.allclose(C.data[key], expected)


def test_product_group_scalar_multiplication():
    """Test scalar multiplication with ProductGroup."""
    group = ProductGroup([U1Group(), U1Group()])
    idx = Index(Direction.OUT, group, sectors=(
        Sector((0, 0), 3),
        Sector((1, 2), 2),
    ))
    
    A = Tensor.random([idx, idx.flip()], seed=42, itags=["z", "w"])
    scalar = 3.5
    
    B = scalar * A
    C = A * scalar
    
    # Both should give same result
    for key in A.data:
        expected = scalar * A.data[key]
        assert torch.allclose(B.data[key], expected)
        assert torch.allclose(C.data[key], expected)


def test_addition_non_overlapping_sectors():
    """Test addition of tensors with completely non-overlapping sectors."""
    group = U1Group()
    
    # Tensor A has sectors [0, 1]
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    A = Tensor(
        indices=[idx_a, idx_a.flip()],
        itags=["i", "j"],
        data={
            (0, 0): torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            (1, 1): torch.tensor([[5.0, 6.0], [7.0, 8.0]])
        }
    )
    
    # Tensor B has sectors [0, -1] (only 0 overlaps)
    idx_b = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(-1, 2)))
    B = Tensor(
        indices=[idx_b, idx_b.flip()],
        itags=["i", "j"],
        data={
            (0, 0): torch.tensor([[10.0, 20.0], [30.0, 40.0]]),
            (-1, -1): torch.tensor([[50.0, 60.0], [70.0, 80.0]])
        }
    )
    
    # Add them
    C = A + B
    
    # Result should have all blocks
    assert set(C.data.keys()) == {(0, 0), (1, 1), (-1, -1)}
    
    # Check overlapping block (0, 0) was added
    expected_00 = torch.tensor([[11.0, 22.0], [33.0, 44.0]])
    assert torch.allclose(C.data[(0, 0)], expected_00)
    
    # Check non-overlapping blocks preserved
    assert torch.allclose(C.data[(1, 1)], A.data[(1, 1)])
    assert torch.allclose(C.data[(-1, -1)], B.data[(-1, -1)])
    
    # Check result indices contain union of sectors
    result_charges = [s.charge for s in C.indices[0].sectors]
    assert sorted(result_charges) == [-1, 0, 1]


def test_subtraction_non_overlapping_sectors():
    """Test subtraction of tensors with non-overlapping sectors."""
    group = U1Group()
    
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    A = Tensor(
        indices=[idx_a, idx_a.flip()],
        itags=["i", "j"],
        data={
            (0, 0): torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            (1, 1): torch.tensor([[5.0, 6.0, 7.0], [8.0, 9.0, 10.0], [11.0, 12.0, 13.0]])
        }
    )
    
    idx_b = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(-1, 1)))
    B = Tensor(
        indices=[idx_b, idx_b.flip()],
        itags=["i", "j"],
        data={
            (0, 0): torch.tensor([[0.5, 1.0], [1.5, 2.0]]),
            (-1, -1): torch.tensor([[100.0]])
        }
    )
    
    # Subtract
    C = A - B
    
    # Result should have all blocks
    assert set(C.data.keys()) == {(0, 0), (1, 1), (-1, -1)}
    
    # Check overlapping block
    expected_00 = torch.tensor([[0.5, 1.0], [1.5, 2.0]])
    assert torch.allclose(C.data[(0, 0)], expected_00)
    
    # Check A's exclusive block preserved
    assert torch.allclose(C.data[(1, 1)], A.data[(1, 1)])
    
    # Check B's exclusive block negated
    assert torch.allclose(C.data[(-1, -1)], -B.data[(-1, -1)])


def test_addition_partially_overlapping_sectors():
    """Test addition where some sectors overlap and some don't."""
    group = U1Group()
    
    # A has sectors [-1, 0, 1]
    idx_a = Index(Direction.OUT, group, sectors=(
        Sector(-1, 2), Sector(0, 2), Sector(1, 2)
    ))
    A = Tensor(
        indices=[idx_a, idx_a.flip()],
        itags=["i", "j"],
        data={
            (-1, -1): torch.ones((2, 2)),
            (0, 0): torch.ones((2, 2)) * 2,
            (1, 1): torch.ones((2, 2)) * 3
        }
    )
    
    # B has sectors [0, 1, 2] (overlaps at 0 and 1)
    idx_b = Index(Direction.OUT, group, sectors=(
        Sector(0, 2), Sector(1, 2), Sector(2, 3)
    ))
    B = Tensor(
        indices=[idx_b, idx_b.flip()],
        itags=["i", "j"],
        data={
            (0, 0): torch.ones((2, 2)) * 10,
            (1, 1): torch.ones((2, 2)) * 20,
            (2, 2): torch.ones((3, 3)) * 30
        }
    )
    
    C = A + B
    
    # Result should have all sectors [-1, 0, 1, 2]
    assert set(C.data.keys()) == {(-1, -1), (0, 0), (1, 1), (2, 2)}
    
    # Check exclusive blocks
    assert torch.allclose(C.data[(-1, -1)], torch.ones((2, 2)))
    assert torch.allclose(C.data[(2, 2)], torch.ones((3, 3)) * 30)
    
    # Check overlapping blocks
    assert torch.allclose(C.data[(0, 0)], torch.ones((2, 2)) * 12)  # 2 + 10
    assert torch.allclose(C.data[(1, 1)], torch.ones((2, 2)) * 23)  # 3 + 20


def test_addition_empty_blocks():
    """Test addition where one tensor has no blocks in certain charges."""
    group = U1Group()
    
    # A has only charge 0
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    A = Tensor(
        indices=[idx_a, idx_a.flip()],
        itags=["i", "j"],
        data={(0, 0): torch.ones((2, 2))}
        # Note: block (1, 1) is missing (implicitly zero)
    )
    
    # B has only charge 1
    idx_b = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    B = Tensor(
        indices=[idx_b, idx_b.flip()],
        itags=["i", "j"],
        data={(1, 1): torch.ones((2, 2)) * 5}
        # Note: block (0, 0) is missing (implicitly zero)
    )
    
    C = A + B
    
    # Result should have both blocks
    assert set(C.data.keys()) == {(0, 0), (1, 1)}
    assert torch.allclose(C.data[(0, 0)], torch.ones((2, 2)))
    assert torch.allclose(C.data[(1, 1)], torch.ones((2, 2)) * 5)


# SU(2) addition/subtraction tests

@pytest.mark.proto_only
def test_addition_su2_same_weights():
    """Test SU(2) tensor addition with same weights (default)."""
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    # Create two tensors with default weights
    A = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    B = Tensor.random([idx1, idx2], seed=99, itags=["a", "b"])
    populate_random_weights(A, seed=42)
    # Give B the same weights as A with independent random data
    gen_b = torch.Generator()
    gen_b.manual_seed(99)
    for key in B.intw.keys():
        n = A.intw[key].num_components
        B.data[key] = torch.randn(*B.data[key].shape[:-1], n, generator=gen_b, dtype=torch.float64)
        B.intw[key] = dg.Bridge(cgspec=A.intw[key].cgspec, weights=A.intw[key].weights.clone())

    C = A + B
    
    # Should use non-Abelian addition
    assert C.intw is not None
    
    # block_compress may change the (data, weights) representation; verify
    # physical content R @ W is preserved: physical(C) = physical(A) + physical(B).
    for key in C.data.keys():
        phys_c = C.data[key].flatten(0, -2) @ C.intw[key].weights
        phys_a = A.data[key].flatten(0, -2) @ A.intw[key].weights
        phys_b = B.data[key].flatten(0, -2) @ B.intw[key].weights
        assert torch.allclose(phys_c, phys_a + phys_b, rtol=1e-10, atol=1e-12)


def test_addition_su2_different_weights():
    """Test SU(2) tensor addition with different weights."""
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    # Create tensors
    A = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    B = Tensor.random([idx1, idx2], seed=99, itags=["a", "b"])
    populate_random_weights(A, seed=42)
    populate_random_weights(B, seed=99)

    key = (1, 1)
    C = A + B
    
    # Should use non-Abelian addition
    assert C.intw is not None
    
    # block_compress may change the (data, weights) representation; verify
    # physical content R @ W is preserved: physical(C) = physical(A) + physical(B).
    for k in C.data.keys():
        phys_c = C.data[k].flatten(0, -2) @ C.intw[k].weights
        phys_a = A.data[k].flatten(0, -2) @ A.intw[k].weights
        phys_b = B.data[k].flatten(0, -2) @ B.intw[k].weights
        assert torch.allclose(phys_c, phys_a + phys_b, rtol=1e-10, atol=1e-12)


@pytest.mark.proto_only
def test_subtraction_su2_same_weights():
    """Test SU(2) tensor subtraction with same weights (default)."""
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    # Create two tensors with default weights
    A = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    B = Tensor.random([idx1, idx2], seed=99, itags=["a", "b"])
    populate_random_weights(A, seed=42)
    # Give B the same weights as A with independent random data
    gen_b = torch.Generator()
    gen_b.manual_seed(99)
    for key in B.intw.keys():
        n = A.intw[key].num_components
        B.data[key] = torch.randn(*B.data[key].shape[:-1], n, generator=gen_b, dtype=torch.float64)
        B.intw[key] = dg.Bridge(cgspec=A.intw[key].cgspec, weights=A.intw[key].weights.clone())

    C = A - B
    
    # Should use non-Abelian subtraction
    assert C.intw is not None
    
    # block_compress may change the (data, weights) representation; verify
    # physical content R @ W is preserved: physical(C) = physical(A) - physical(B).
    for key in C.data.keys():
        phys_c = C.data[key].flatten(0, -2) @ C.intw[key].weights
        phys_a = A.data[key].flatten(0, -2) @ A.intw[key].weights
        phys_b = B.data[key].flatten(0, -2) @ B.intw[key].weights
        assert torch.allclose(phys_c, phys_a - phys_b, rtol=1e-10, atol=1e-12)


def test_subtraction_su2_different_weights():
    """Test SU(2) tensor subtraction with different weights."""
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    # Create tensors
    A = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    B = Tensor.random([idx1, idx2], seed=99, itags=["a", "b"])
    populate_random_weights(A, seed=42)
    populate_random_weights(B, seed=99)

    key = (1, 1)
    C = A - B
    
    # Should use non-Abelian subtraction
    assert C.intw is not None
    
    # block_compress may change the (data, weights) representation; verify
    # physical content R @ W is preserved: physical(C) = physical(A) - physical(B).
    for k in C.data.keys():
        phys_c = C.data[k].flatten(0, -2) @ C.intw[k].weights
        phys_a = A.data[k].flatten(0, -2) @ A.intw[k].weights
        phys_b = B.data[k].flatten(0, -2) @ B.intw[k].weights
        assert torch.allclose(phys_c, phys_a - phys_b, rtol=1e-10, atol=1e-12)


def test_addition_su2_self_doubles():
    """Test that A + A doubles the tensor for SU(2) with same weights."""
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    A = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    populate_random_weights(A, seed=42)
    C = A + A
    
    # block_compress may change the (data, weights) representation; verify
    # physical content R @ W is preserved: physical(C) = 2 * physical(A).
    for key in C.data.keys():
        phys_c = C.data[key].flatten(0, -2) @ C.intw[key].weights
        phys_a = A.data[key].flatten(0, -2) @ A.intw[key].weights
        assert torch.allclose(phys_c, 2 * phys_a, rtol=1e-10, atol=1e-12)


def test_subtraction_su2_self_gives_zero():
    """Test that A - A gives zero for SU(2) tensors."""
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    A = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    populate_random_weights(A, seed=42)
    C = A - A
    
    # Result should be zero
    assert C.norm() < 1e-12


@pytest.mark.proto_only
def test_addition_su2_collinear_weights():
    """Test SU(2) addition with collinear weights (parallel but scaled)."""
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    A = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    B = Tensor.random([idx1, idx2], seed=99, itags=["a", "b"])

    # Scale A's 1-component weight to make B's collinear with A's
    key = (1, 1)
    bridge_a = A.intw[key]
    alpha = 3.0
    B.intw[key] = dg.Bridge(cgspec=bridge_a.cgspec, weights=bridge_a.weights * alpha)

    data_a = A.data[key].clone()
    data_b = B.data[key].clone()
    
    C = A + B
    
    # Collinear weights: should scale+add without expanding components
    # Result: (R_a + α*R_b) @ w_a
    assert C.intw[key].num_components == 1
    expected_data = data_a + data_b * alpha
    assert torch.allclose(C.data[key], expected_data)


@pytest.mark.proto_only
def test_subtraction_su2_collinear_weights():
    """Test SU(2) subtraction with collinear weights (parallel but scaled)."""
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    A = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    B = Tensor.random([idx1, idx2], seed=99, itags=["a", "b"])

    # Scale A's 1-component weight to make B's collinear with A's (negative)
    key = (1, 1)
    bridge_a = A.intw[key]
    alpha = -2.0
    B.intw[key] = dg.Bridge(cgspec=bridge_a.cgspec, weights=bridge_a.weights * alpha)

    data_a = A.data[key].clone()
    data_b = B.data[key].clone()
    
    C = A - B
    
    # Collinear weights: should scale+subtract without expanding components
    # Result: (R_a - α*R_b) @ w_a
    assert C.intw[key].num_components == 1
    expected_data = data_a - data_b * alpha
    assert torch.allclose(C.data[key], expected_data)


def test_addition_su2_norm_conservation():
    """Test that addition preserves norm properties for SU(2)."""
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    A = Tensor.random([idx1, idx2], seed=42, itags=["a", "b"])
    B = Tensor.random([idx1, idx2], seed=99, itags=["a", "b"])
    populate_random_weights(A, seed=42)
    populate_random_weights(B, seed=99)

    C = A + B
    
    # For same weights, ||A + B||² should be related to ||A||² and ||B||²
    # Since default weights are the same, this is just element-wise addition
    norm_a = A.norm()
    norm_b = B.norm()
    norm_c = C.norm()
    
    # Verify norm is computed correctly (not exact triangle inequality due to structure)
    assert norm_c > 0.0
    assert norm_c >= abs(norm_a - norm_b)


# Multi-index and multi-sector tests (non-trivial CG and OM)

@pytest.mark.proto_only
def test_addition_su2_3rd_order_nontrivial_cg():
    """Test SU(2) addition with 3 indices for non-trivial CG coupling."""
    group = SU2Group()
    # Three spin-1/2 indices
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    A = Tensor.random([idx1, idx2, idx3], seed=42, itags=["a", "b", "c"])
    B = Tensor.random([idx1, idx2, idx3], seed=99, itags=["a", "b", "c"])
    populate_random_weights(A, seed=42)
    # Give B the same weights as A with independent random data
    gen_b = torch.Generator()
    gen_b.manual_seed(99)
    for key in B.intw.keys():
        n = A.intw[key].num_components
        B.data[key] = torch.randn(*B.data[key].shape[:-1], n, generator=gen_b, dtype=torch.float64)
        B.intw[key] = dg.Bridge(cgspec=A.intw[key].cgspec, weights=A.intw[key].weights.clone())

    C = A + B
    
    # Verify structure
    assert C.intw is not None
    for key in C.data.keys():
        # Same weights: direct addition, components unchanged
        assert C.intw[key].num_components == A.intw[key].num_components
        # Data should be sum
        assert torch.allclose(C.data[key], A.data[key] + B.data[key])


@pytest.mark.proto_only
def test_addition_su2_4th_order_nontrivial_om():
    """Test SU(2) addition with 4 indices for non-trivial outer multiplicity."""
    group = SU2Group()
    # Four spin-1/2 indices: creates non-trivial OM dimension
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx3 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx4 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    A = Tensor.random([idx1, idx2, idx3, idx4], seed=42, itags=["a", "b", "c", "d"])
    B = Tensor.random([idx1, idx2, idx3, idx4], seed=99, itags=["a", "b", "c", "d"])
    populate_random_weights(A, seed=42)
    # Give B the same weights as A with independent random data
    gen_b = torch.Generator()
    gen_b.manual_seed(99)
    for key in B.intw.keys():
        n = A.intw[key].num_components
        B.data[key] = torch.randn(*B.data[key].shape[:-1], n, generator=gen_b, dtype=torch.float64)
        B.intw[key] = dg.Bridge(cgspec=A.intw[key].cgspec, weights=A.intw[key].weights.clone())

    # Check OM dimension is non-trivial
    for key, bridge in A.intw.items():
        if all(q == 1 for q in key):
            assert bridge.om_dimension > 1, f"Expected non-trivial OM for {key}"
    
    C = A + B
    
    # Verify non-Abelian addition
    assert C.intw is not None
    
    # block_compress may change the (data, weights) representation; verify
    # physical content R @ W is preserved: physical(C) = physical(A) + physical(B).
    for key in C.data.keys():
        phys_c = C.data[key].flatten(0, -2) @ C.intw[key].weights
        phys_a = A.data[key].flatten(0, -2) @ A.intw[key].weights
        phys_b = B.data[key].flatten(0, -2) @ B.intw[key].weights
        assert torch.allclose(phys_c, phys_a + phys_b, rtol=1e-10, atol=1e-12)


@pytest.mark.proto_only
def test_addition_su2_multiple_sectors():
    """Test SU(2) addition with multiple sectors creating multiple blocks."""
    group = SU2Group()
    # Multiple sectors in each index
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2), Sector(2, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(1, 2), Sector(2, 3)))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(2, 3)))
    
    A = Tensor.random([idx1, idx2, idx3], seed=42, itags=["a", "b", "c"])
    B = Tensor.random([idx1, idx2, idx3], seed=99, itags=["a", "b", "c"])
    populate_random_weights(A, seed=42)
    # Give B the same weights as A with independent random data
    gen_b = torch.Generator()
    gen_b.manual_seed(99)
    for key in B.intw.keys():
        n = A.intw[key].num_components
        B.data[key] = torch.randn(*B.data[key].shape[:-1], n, generator=gen_b, dtype=torch.float64)
        B.intw[key] = dg.Bridge(cgspec=A.intw[key].cgspec, weights=A.intw[key].weights.clone())
    
    # Should have multiple blocks
    assert len(A.data) > 1, "Expected multiple blocks"
    
    C = A + B
    
    # block_compress may change the (data, weights) representation; verify
    # physical content R @ W is preserved: physical(C) = physical(A) + physical(B).
    for key in C.data.keys():
        phys_c = C.data[key].flatten(0, -2) @ C.intw[key].weights
        phys_a = A.data[key].flatten(0, -2) @ A.intw[key].weights
        phys_b = B.data[key].flatten(0, -2) @ B.intw[key].weights
        assert torch.allclose(phys_c, phys_a + phys_b, rtol=1e-10, atol=1e-12)


@pytest.mark.proto_only
def test_addition_su2_3rd_order_collinear_weights():
    """Test SU(2) addition with 3 indices and collinear weights (parallel vectors)."""
    group = SU2Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    A = Tensor.random([idx1, idx2, idx3], seed=42, itags=["a", "b", "c"])
    B = Tensor.random([idx1, idx2, idx3], seed=99, itags=["a", "b", "c"])

    # Scale A's 1-component weights to make B's collinear with A's
    alpha = 2.5
    for key in B.intw.keys():
        B.intw[key] = dg.Bridge(cgspec=A.intw[key].cgspec, weights=A.intw[key].weights * alpha)
    
    C = A + B
    
    # Collinear weights: should add with scaling, no OM expansion
    for key in C.data.keys():
        assert C.intw[key].num_components == 1, "Collinear should not expand OM"
        assert torch.allclose(C.intw[key].weights, A.intw[key].weights)


@pytest.mark.proto_only
def test_addition_su2_4th_order_collinear_weights():
    """Test SU(2) addition with 4 indices (non-trivial OM) and collinear weights."""
    group = SU2Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx3 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx4 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    A = Tensor.random([idx1, idx2, idx3, idx4], seed=42, itags=["a", "b", "c", "d"])
    B = Tensor.random([idx1, idx2, idx3, idx4], seed=99, itags=["a", "b", "c", "d"])

    # Scale A's 1-component weights to make B's collinear with A's
    alpha = -1.5
    for key in B.intw.keys():
        B.intw[key] = dg.Bridge(cgspec=A.intw[key].cgspec, weights=A.intw[key].weights * alpha)
    
    C = A + B
    
    # Collinear weights: should add with scaling, no OM expansion
    for key in C.data.keys():
        assert C.intw[key].num_components == 1, "Collinear should not expand OM"
        # Verify non-trivial OM dimension preserved
        if all(q == 1 for q in key):
            assert C.intw[key].om_dimension > 1


@pytest.mark.proto_only
def test_addition_su2_multiple_sectors_collinear_weights():
    """Test SU(2) addition with multiple sectors and collinear weights."""
    group = SU2Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2), Sector(2, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(1, 2), Sector(2, 3)))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(2, 3)))
    
    A = Tensor.random([idx1, idx2, idx3], seed=42, itags=["a", "b", "c"])
    B = Tensor.random([idx1, idx2, idx3], seed=99, itags=["a", "b", "c"])

    # Scale A's 1-component weights to make B's collinear with A's
    alpha = 3.0
    for key in B.intw.keys():
        B.intw[key] = dg.Bridge(cgspec=A.intw[key].cgspec, weights=A.intw[key].weights * alpha)
    
    # Should have multiple blocks
    assert len(A.data) > 1, "Expected multiple blocks"
    
    C = A + B
    
    # All blocks should use collinear addition (no OM expansion)
    for key in C.data.keys():
        assert C.intw[key].num_components == 1, "Collinear should not expand OM"


@pytest.mark.proto_only
def test_subtraction_su2_3rd_order_collinear_weights():
    """Test SU(2) subtraction with 3 indices and collinear weights."""
    group = SU2Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    A = Tensor.random([idx1, idx2, idx3], seed=42, itags=["a", "b", "c"])
    B = Tensor.random([idx1, idx2, idx3], seed=99, itags=["a", "b", "c"])

    # Scale A's 1-component weights to make B's collinear with A's
    alpha = 0.75
    for key in B.intw.keys():
        B.intw[key] = dg.Bridge(cgspec=A.intw[key].cgspec, weights=A.intw[key].weights * alpha)
    
    C = A - B
    
    # Collinear weights: should subtract with scaling, no OM expansion
    for key in C.data.keys():
        assert C.intw[key].num_components == 1, "Collinear should not expand OM"
        assert torch.allclose(C.intw[key].weights, A.intw[key].weights)


def test_subtraction_su2_4th_order_different_weights():
    """Test SU(2) subtraction with 4 indices and different weights."""
    group = SU2Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx3 = Index(Direction.IN, group, sectors=(Sector(1, 2),))
    idx4 = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    
    A = Tensor.random([idx1, idx2, idx3, idx4], seed=42, itags=["a", "b", "c", "d"])
    B = Tensor.random([idx1, idx2, idx3, idx4], seed=99, itags=["a", "b", "c", "d"])
    populate_random_weights(A, seed=42)
    populate_random_weights(B, seed=99)

    C = A - B
    
    # block_compress may change the (data, weights) representation; verify
    # physical content R @ W is preserved: physical(C) = physical(A) - physical(B).
    for key in C.data.keys():
        phys_c = C.data[key].flatten(0, -2) @ C.intw[key].weights
        phys_a = A.data[key].flatten(0, -2) @ A.intw[key].weights
        phys_b = B.data[key].flatten(0, -2) @ B.intw[key].weights
        assert torch.allclose(phys_c, phys_a - phys_b, rtol=1e-10, atol=1e-12)


# Dtype invariant tests

def _max_abs_imag_weight(tensor: Tensor) -> float:
    """Return the largest imaginary part across a tensor's intertwiner weights."""
    assert tensor.intw is not None
    return max(bridge.weights.imag.abs().max().item() for bridge in tensor.intw.values())


def test_intertwiner_weights_stay_real_through_operations():
    """Test that intertwiner weight values are real whatever is done to a tensor.

    Every weight descends from a Clebsch-Gordan coefficient, R-symbol, X-symbol
    or Frobenius-Schur phase, none of which yuzuha computes in complex
    arithmetic, and every operation combining weights is real-linear. Bridge.conj
    and the unconjugated weight overlap in contract both rely on this, so the
    imaginary part must be exactly zero.
    """
    group = SU2Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))

    A = Tensor.random([idx, idx.flip()], seed=501, itags=["a", "b"])
    B = Tensor.random([idx, idx.flip()], seed=502, itags=["b", "c"])

    complex_a = A * (1 + 0.5j)
    assert complex_a.dtype is torch.complex128
    assert _max_abs_imag_weight(complex_a) == 0.0

    assert _max_abs_imag_weight(complex_a.conj()) == 0.0
    assert _max_abs_imag_weight(complex_a + complex_a) == 0.0
    assert _max_abs_imag_weight(contract(complex_a, B * (1 + 0.5j))) == 0.0

    U, _, Vh = svd(complex_a.permute([1, 0]))
    assert _max_abs_imag_weight(U) == 0.0
    assert _max_abs_imag_weight(Vh) == 0.0

    regularized = A * (1 + 0.5j)
    regularized.regularize()
    assert _max_abs_imag_weight(regularized) == 0.0


def test_real_dtype_survives_every_operation():
    """Test that nothing silently promotes a real tensor to complex."""
    group = SU2Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))

    A = Tensor.random([idx, idx.flip()], seed=503, itags=["a", "b"])
    B = Tensor.random([idx, idx.flip()], seed=504, itags=["b", "c"])

    assert (A + B).dtype is torch.float64
    assert (A - B).dtype is torch.float64
    assert (A * 2.0).dtype is torch.float64
    assert (A / 2.0).dtype is torch.float64
    assert (-A).dtype is torch.float64
    assert A.conj().dtype is torch.float64
    assert contract(A, B).dtype is torch.float64

    # svd hands back S as a mapping of singular-value blocks, not a Tensor
    U, S_blocks, Vh = svd(A.permute([1, 0]))
    assert U.dtype is torch.float64
    assert Vh.dtype is torch.float64
    for block in S_blocks.values():
        assert block.dtype is torch.float64

    # An integer scalar must not widen the dtype either
    assert (A * 2).dtype is torch.float64
