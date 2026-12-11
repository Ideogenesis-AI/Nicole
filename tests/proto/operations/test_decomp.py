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


"""Tests for tensor decomposition operations: decomp() high-level function."""

import torch
import pytest

from nicole import Direction, Index, Sector, Tensor, contract, decomp
from nicole import U1Group, SU2Group, ProductGroup
from ..utils import assert_charge_neutral, populate_random_weights
from ..utils import assert_blocks_equal, assert_physical_tensors_equal
from ..utils import assert_dtype_coherent


# Decomp function tests

def test_decomp_ur_mode():
    """Test decomp in UR mode."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=42)
    
    U, R = decomp(T, axes=0, mode="UR")
    
    # Check structure
    assert len(U.indices) == 2
    assert len(R.indices) == 2
    
    # Reconstruct using explicit pairs (bond indices have tags _bond_L and _bond_R)
    reconstructed = contract(U, R, axes=(1, 0))
    
    # Verify accuracy
    diff_norm = (T - reconstructed).norm()
    assert diff_norm / T.norm() < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_lv_mode():
    """Test decomp in LV mode."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=42)
    
    L, V = decomp(T, axes=0, mode="LV")
    
    # Check structure
    assert len(L.indices) == 2
    assert len(V.indices) == 2
    
    # Reconstruct using explicit pairs (bond indices have tags _bond_L and _bond_R)
    reconstructed = contract(L, V, axes=(1, 0))
    
    # Verify accuracy
    diff_norm = (T - reconstructed).norm()
    assert diff_norm / T.norm() < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_svd_mode():
    """Test decomp in SVD mode returns same as full SVD."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=42)
    
    U, S, Vh = decomp(T, axes=0, mode="SVD")
    
    # Check that S is a proper diagonal tensor
    assert isinstance(S, Tensor)
    assert len(S.indices) == 2
    
    # Verify S blocks are diagonal
    for key, block in S.data.items():
        assert block.ndim == 2
        assert block.shape[0] == block.shape[1]
        # Check it's diagonal (off-diagonal elements are zero)
        off_diag = block - torch.diag(torch.diag(block))
        assert torch.allclose(off_diag, torch.zeros_like(off_diag), atol=1e-14)


def test_decomp_modes_equivalent():
    """Test that all decomp modes give equivalent reconstructions."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(-1, 2), Sector(0, 2), Sector(1, 3), Sector(2, 1)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(-2, 1), Sector(-1, 1), Sector(0, 3), Sector(1, 2)))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(-1, 1), Sector(0, 2), Sector(1, 1)))
    
    T = Tensor.random([idx1, idx2, idx3], itags=["a", "b", "c"], seed=99)
    
    # UR mode
    U_ur, R = decomp(T, axes=0, mode="UR")
    recon_ur = contract(U_ur, R, axes=(1, 0))
    
    # SVD mode
    U_svd, S, Vh_svd = decomp(T, axes=0, mode="SVD")
    S_Vh = contract(S, Vh_svd, axes=(1, 0))
    recon_svd = contract(U_svd, S_Vh, axes=(1, 0))
    
    # LV mode
    L, V_lv = decomp(T, axes=0, mode="LV")
    recon_lv = contract(L, V_lv, axes=(1, 0))
    
    # All reconstructions should be equivalent
    diff_ur_svd = (recon_ur - recon_svd).norm()
    diff_svd_lv = (recon_svd - recon_lv).norm()
    
    assert diff_ur_svd / T.norm() < 1e-12
    assert diff_svd_lv / T.norm() < 1e-12


def test_decomp_invalid_mode():
    """Test that invalid mode raises error."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=1)
    
    with pytest.raises(ValueError, match="Invalid mode"):
        decomp(T, axes=0, mode="invalid")


def test_decomp_qr_mode():
    """Test decomp in QR mode."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=42)
    
    Q, R = decomp(T, axes=0, mode="QR")
    
    # Check structure
    assert len(Q.indices) == 2
    assert len(R.indices) == 2
    
    # Reconstruct using explicit pairs
    reconstructed = contract(Q, R, axes=(1, 0))
    
    # Verify accuracy
    diff_norm = (T - reconstructed).norm()
    assert diff_norm / T.norm() < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_qr_mode_single_axis():
    """Test decomp in QR mode with a single axis reconstructs the input."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))

    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=7)
    Q, R = decomp(T, axes=0, mode="QR")

    assert Q.itags[0] == "a"
    assert R.itags[1] == "b"
    assert_blocks_equal(contract(Q, R), T, atol=1e-12)


def test_decomp_qr_mode_runs_no_svd():
    """QR mode does not fail where only an SVD would.

    LAPACK's SVD does not converge on a NaN matrix of at least three rows and
    columns, where its QR decomposition returns NaN without complaint.
    """
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 3),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 3),))
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=3)
    for block in T.data.values():
        block.fill_(float("nan"))

    with pytest.raises(torch.linalg.LinAlgError):
        decomp(T, axes=0, mode="SVD")
    Q, R = decomp(T, axes=0, mode="QR")
    assert all(block.isnan().any() for block in R.data.values())


def test_decomp_qr_mode_checks_trunc():
    """QR mode ignores a well-formed `trunc`, and refuses a malformed one."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=5)

    Q, R = decomp(T, axes=0, mode="QR", trunc={"nkeep": 1, "thresh": 10.0})
    assert Q == decomp(T, axes=0, mode="QR")[0]
    with pytest.raises(ValueError, match="trunc must be a dict"):
        decomp(T, axes=0, mode="QR", trunc=[1])
    with pytest.raises(ValueError, match="Invalid truncation mode"):
        decomp(T, axes=0, mode="QR", trunc={"rank": 1})


def test_decomp_ur_multiindex():
    """Test UR mode with multi-index tensor."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    
    T = Tensor.random([idx1, idx2, idx3], itags=["a", "b", "c"], seed=123)
    
    U, R = decomp(T, axes=1, mode="UR")
    
    # Check structure: U should have 2 indices, R should have 3 indices
    assert len(U.indices) == 2
    assert len(R.indices) == 3
    
    # Reconstruct using explicit pairs
    reconstructed = contract(U, R, axes=(1, 0))
    
    # Permute back to original order (b, a, c) -> (a, b, c)
    reconstructed.permute([1, 0, 2], in_place=True)
    
    # Verify accuracy
    diff_norm = (T - reconstructed).norm()
    assert diff_norm / T.norm() < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_lv_multiindex():
    """Test LV mode with multi-index tensor."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    
    T = Tensor.random([idx1, idx2, idx3], itags=["a", "b", "c"], seed=456)
    
    L, V = decomp(T, axes=2, mode="LV")
    
    # Check structure: L should have 2 indices, V should have 3 indices
    assert len(L.indices) == 2
    assert len(V.indices) == 3
    
    # Reconstruct using explicit pairs
    reconstructed = contract(L, V, axes=(1, 0))
    
    # Permute back to original order (c, a, b) -> (a, b, c)
    reconstructed.permute([1, 2, 0], in_place=True)
    
    # Verify accuracy
    diff_norm = (T - reconstructed).norm()
    assert diff_norm / T.norm() < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_qr_multiindex():
    """Test QR mode with multi-index tensor."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    
    T = Tensor.random([idx1, idx2, idx3], itags=["a", "b", "c"], seed=789)
    
    Q, R = decomp(T, axes=1, mode="QR")
    
    # Check structure: Q should have 2 indices, R should have 3 indices
    assert len(Q.indices) == 2
    assert len(R.indices) == 3
    
    # Reconstruct using explicit pairs
    reconstructed = contract(Q, R, axes=(1, 0))
    
    # Permute back to original order (b, a, c) -> (a, b, c)
    reconstructed.permute([1, 0, 2], in_place=True)
    
    # Verify accuracy
    diff_norm = (T - reconstructed).norm()
    assert diff_norm / T.norm() < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_mode_case_insensitive():
    """Test that decomp mode is case-insensitive."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=789)
    
    # All of these should work
    U1, R1 = decomp(T, axes=0, mode="UR")
    U2, R2 = decomp(T, axes=0, mode="ur")
    U3, R3 = decomp(T, axes=0, mode="Ur")
    
    # Should give same results
    assert (U1 - U2).norm() / U1.norm() < 1e-15
    assert (R1 - R2).norm() / R1.norm() < 1e-15


def test_decomp_preserves_charge_neutrality():
    """Test that decomposition preserves charge neutrality."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(-1, 2), Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(-1, 1), Sector(0, 2), Sector(1, 2)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=111)
    
    # Original should be charge neutral
    assert_charge_neutral(T)
    
    # After decomposition
    U, R = decomp(T, axes=0, mode="UR")
    
    # U and R should each be charge neutral
    assert_charge_neutral(U)
    assert_charge_neutral(R)


def test_decomp_ur_efficiency():
    """Test UR mode is more efficient than SVD for reconstruction."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 10),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 10),))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=1000)
    
    # UR mode returns 2 tensors
    result_ur = decomp(T, axes=0, mode="UR")
    assert len(result_ur) == 2
    
    # SVD mode returns 3 tensors
    result_svd = decomp(T, axes=0, mode="SVD")
    assert len(result_svd) == 3


def test_decomp_lv_efficiency():
    """Test LV mode is more efficient than SVD for reconstruction."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 10),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 10),))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=2000)
    
    # LV mode returns 2 tensors
    result_lv = decomp(T, axes=0, mode="LV")
    assert len(result_lv) == 2
    
    # SVD mode returns 3 tensors
    result_svd = decomp(T, axes=0, mode="SVD")
    assert len(result_svd) == 3


def test_decomp_truncation_ur_mode():
    """Test truncation in UR mode."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 10),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 10),))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=3000)
    
    # Truncate to 3 values
    U, R = decomp(T, axes=0, mode="UR", trunc={"nkeep": 3})
    
    # Bond dimension should be at most 3
    bond_dim = U.indices[1].dim
    assert bond_dim <= 3


def test_decomp_truncation_svd_mode():
    """Test decomp with nkeep truncation in SVD mode."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 6),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 6),))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=400)
    
    # Decomp with nkeep truncation
    U, S, Vh = decomp(T, axes=0, mode="SVD", trunc={"nkeep": 3})
    
    # Check that total singular values is at most 3
    total_svs = sum(block.shape[0] for block in S.data.values())
    assert total_svs <= 3


# High-order tensor tests

def test_decomp_4th_order_tensor():
    """Test decomp on 4-index tensor with reconstruction."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx4 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    
    T = Tensor.random([idx1, idx2, idx3, idx4], itags=["a", "b", "c", "d"], seed=800)
    original_norm = T.norm()
    
    # Test decomposition on different axes
    for axis in [0, 1, 2, 3]:
        U, R = decomp(T, axes=axis, mode="UR")
        
        # Reconstruct
        reconstructed = contract(U, R, axes=(1, 0))
        
        # Permute back to original order
        if axis == 0:
            pass  # (a, b, c, d)
        elif axis == 1:
            reconstructed.permute([1, 0, 2, 3], in_place=True)  # (b, a, c, d) -> (a, b, c, d)
        elif axis == 2:
            reconstructed.permute([1, 2, 0, 3], in_place=True)  # (c, a, b, d) -> (a, b, c, d)
        elif axis == 3:
            reconstructed.permute([1, 2, 3, 0], in_place=True)  # (d, a, b, c) -> (a, b, c, d)
        
        # Verify accuracy
        rel_error = (T - reconstructed).norm() / original_norm
        assert rel_error < 1e-12, f"Reconstruction failed for axis {axis}"
        assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_5th_order_tensor():
    """Test decomp on 5-index tensor."""
    group = U1Group()
    indices = [
        Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2))),
        Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2))),
        Index(Direction.OUT, group, sectors=(Sector(0, 2),)),
        Index(Direction.IN, group, sectors=(Sector(0, 2),)),
        Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    ]
    
    T = Tensor.random(indices, itags=["a", "b", "c", "d", "e"], seed=900)
    
    # Test SVD mode on middle axis
    U, S, Vh = decomp(T, axes=2, mode="SVD")
    
    # Check structure
    assert len(U.indices) == 2  # (c, bond)
    assert len(S.indices) == 2  # (bond.flip(), bond)
    assert len(Vh.indices) == 5  # (bond.flip(), a, b, d, e)
    
    # Verify charge conservation
    assert_charge_neutral(U)
    assert_charge_neutral(S)
    assert_charge_neutral(Vh)
    
    # Reconstruct
    S_Vh = contract(S, Vh, axes=(1, 0))
    reconstructed = contract(U, S_Vh, axes=(1, 0))
    
    # Permute: (c, a, b, d, e) -> (a, b, c, d, e)
    reconstructed.permute([1, 2, 0, 3, 4], in_place=True)
    
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_6th_order_tensor_with_truncation():
    """Test decomp on 6-index tensor with truncation."""
    group = U1Group()
    indices = [
        Index(Direction.OUT, group, sectors=(Sector(0, 3),)),
        Index(Direction.IN, group, sectors=(Sector(0, 3),)),
        Index(Direction.OUT, group, sectors=(Sector(0, 3),)),
        Index(Direction.IN, group, sectors=(Sector(0, 3),)),
        Index(Direction.OUT, group, sectors=(Sector(0, 3),)),
        Index(Direction.IN, group, sectors=(Sector(0, 3),))
    ]
    
    T = Tensor.random(indices, itags=["a", "b", "c", "d", "e", "f"], seed=1000)
    
    # Decompose with truncation (separate first index from rest)
    U, R = decomp(T, axes=0, mode="UR", trunc={"nkeep": 5})
    
    # Check that truncation worked
    bond_dim = U.indices[1].dim
    assert bond_dim <= 5
    
    # Reconstruct (will be approximate due to truncation)
    reconstructed = contract(U, R, axes=(1, 0))
    
    # Verify dimensions
    assert len(reconstructed.indices) == 6
    for i, idx in enumerate(reconstructed.indices):
        assert idx.dim == T.indices[i].dim


# Flow parameter tests

def test_decomp_flow_svd_default():
    """Test SVD mode with default flow ><."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=42)
    
    # Default flow should be "><" (both arrows incoming)
    U, S, Vh = decomp(T, axes=0, mode="SVD")

    # Default "><" flow produces S with (IN, IN)
    assert S.indices[0].direction == Direction.IN
    assert S.indices[1].direction == Direction.IN
    
    # Verify reconstruction
    S_Vh = contract(S, Vh, axes=(1, 0))
    reconstructed = contract(U, S_Vh, axes=(1, 0))
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_flow_svd_outward():
    """Test SVD mode with flow >> (both arrows outward)."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=43)
    
    U, S, Vh = decomp(T, axes=0, mode="SVD", flow=">>")
    
    # ">>" flow produces S with (IN, OUT)
    assert S.indices[0].direction == Direction.IN
    assert S.indices[1].direction == Direction.OUT
    
    # Verify reconstruction
    S_Vh = contract(S, Vh, axes=(1, 0))
    reconstructed = contract(U, S_Vh, axes=(1, 0))
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_flow_svd_inward():
    """Test SVD mode with flow << (both arrows inward)."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=44)
    
    U, S, Vh = decomp(T, axes=0, mode="SVD", flow="<<")
    
    # "<<" flow produces S with (OUT, IN)
    assert S.indices[0].direction == Direction.OUT
    assert S.indices[1].direction == Direction.IN
    
    # Verify reconstruction
    S_Vh = contract(S, Vh, axes=(1, 0))
    reconstructed = contract(U, S_Vh, axes=(1, 0))
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_flow_svd_with_in_index():
    """Test SVD mode with left_index IN (natural flow is <<)."""
    group = U1Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=45)
    
    # Test all three flows - same results as OUT left_index
    U_default, S_default, Vh_default = decomp(T, axes=0, mode="SVD")
    assert S_default.indices[0].direction == Direction.IN
    assert S_default.indices[1].direction == Direction.IN
    
    U_out, S_out, Vh_out = decomp(T, axes=0, mode="SVD", flow=">>")
    assert S_out.indices[0].direction == Direction.IN
    assert S_out.indices[1].direction == Direction.OUT
    
    U_in, S_in, Vh_in = decomp(T, axes=0, mode="SVD", flow="<<")
    assert S_in.indices[0].direction == Direction.OUT
    assert S_in.indices[1].direction == Direction.IN
    
    # All should reconstruct correctly
    for U, S, Vh in [(U_default, S_default, Vh_default), 
                      (U_out, S_out, Vh_out), 
                      (U_in, S_in, Vh_in)]:
        S_Vh = contract(S, Vh, axes=(1, 0))
        reconstructed = contract(U, S_Vh, axes=(1, 0))
        rel_error = (T - reconstructed).norm() / T.norm()
        assert rel_error < 1e-12
        assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_flow_ur_mode_default():
    """Test UR mode with default flow (should normalize to >>)."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=46)
    
    # Default flow "><" should normalize to ">>" for UR mode
    U, R = decomp(T, axes=0, mode="UR")
    
    # UR mode with "><" and ">>" both produce (OUT, IN) bonds
    assert U.indices[1].direction == Direction.OUT
    assert R.indices[0].direction == Direction.IN
    
    # Verify reconstruction
    reconstructed = contract(U, R, axes=(1, 0))
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_flow_ur_mode_explicit():
    """Test UR mode with explicit flow values."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=47)
    
    # Test with ">>" and "><" flow (both normalize to >> for UR mode)
    U_out, R_out = decomp(T, axes=0, mode="UR", flow=">>")
    assert U_out.indices[1].direction == Direction.OUT
    assert R_out.indices[0].direction == Direction.IN
    
    # Test with "<<" flow (different from >>)
    U_in, R_in = decomp(T, axes=0, mode="UR", flow="<<")
    assert U_in.indices[1].direction == Direction.IN
    assert R_in.indices[0].direction == Direction.OUT
    
    # Both should reconstruct correctly
    recon_out = contract(U_out, R_out, axes=(1, 0))
    recon_in = contract(U_in, R_in, axes=(1, 0))
    
    assert (T - recon_out).norm() / T.norm() < 1e-12
    assert (T - recon_in).norm() / T.norm() < 1e-12
    assert_blocks_equal(T, recon_out, rtol=1e-10, atol=1e-12)
    assert_blocks_equal(T, recon_in, rtol=1e-10, atol=1e-12)


def test_decomp_flow_ur_mode_in_index():
    """Test UR mode with left_index IN (natural flow is <<)."""
    group = U1Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=48)
    
    # Default flow "><" normalizes to ">>" for UR mode
    U, R = decomp(T, axes=0, mode="UR")
    assert U.indices[1].direction == Direction.OUT
    assert R.indices[0].direction == Direction.IN
    
    # Verify reconstruction
    reconstructed = contract(U, R, axes=(1, 0))
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_flow_lv_mode_default():
    """Test LV mode with default flow (should normalize to <<)."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=49)
    
    # Default flow "><" normalizes to "<<" for LV mode
    L, V = decomp(T, axes=0, mode="LV")
    
    # LV mode with "><" and "<<" both produce (IN, OUT) bonds
    assert L.indices[1].direction == Direction.IN
    assert V.indices[0].direction == Direction.OUT
    
    # Verify reconstruction
    reconstructed = contract(L, V, axes=(1, 0))
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_flow_lv_mode_explicit():
    """Test LV mode with explicit flow values."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=50)
    
    # Test with "<<" and "><" flow (both normalize to << for LV mode)
    L_in, V_in = decomp(T, axes=0, mode="LV", flow="<<")
    assert L_in.indices[1].direction == Direction.IN
    assert V_in.indices[0].direction == Direction.OUT
    
    # Test with ">>" flow (different from <<)
    L_out, V_out = decomp(T, axes=0, mode="LV", flow=">>")
    assert L_out.indices[1].direction == Direction.OUT
    assert V_out.indices[0].direction == Direction.IN
    
    # Both should reconstruct correctly
    recon_in = contract(L_in, V_in, axes=(1, 0))
    recon_out = contract(L_out, V_out, axes=(1, 0))
    
    assert (T - recon_in).norm() / T.norm() < 1e-12
    assert (T - recon_out).norm() / T.norm() < 1e-12
    assert_blocks_equal(T, recon_in, rtol=1e-10, atol=1e-12)
    assert_blocks_equal(T, recon_out, rtol=1e-10, atol=1e-12)


def test_decomp_flow_lv_mode_in_index():
    """Test LV mode with left_index IN (natural flow is <<)."""
    group = U1Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=51)
    
    # Default flow "><" normalizes to "<<"
    L, V = decomp(T, axes=0, mode="LV")
    assert L.indices[1].direction == Direction.IN
    assert V.indices[0].direction == Direction.OUT
    
    # Verify reconstruction
    reconstructed = contract(L, V, axes=(1, 0))
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_flow_qr_mode_default():
    """Test QR mode with default flow (should normalize to >>)."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=300)
    
    # QR with default flow "><" (should normalize to ">>")
    Q, R = decomp(T, axes=0, mode="QR")
    
    # Check flow: "><" normalizes to ">>" which means bonds point outward
    # Q's bond is OUT (pointing out from Q), R's bond is IN (pointing into R from outside)
    assert Q.indices[1].direction == Direction.OUT
    assert R.indices[0].direction == Direction.IN
    
    # Reconstruct
    reconstructed = contract(Q, R, axes=(1, 0))
    
    # Verify accuracy
    assert (T - reconstructed).norm() / T.norm() < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_flow_qr_mode_explicit():
    """Test QR mode with explicit flow values."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=301)
    
    # QR with flow ">>" (bonds point outward: Q bond is OUT, R bond is IN)
    Q1, R1 = decomp(T, axes=0, mode="QR", flow=">>")
    assert Q1.indices[1].direction == Direction.OUT
    assert R1.indices[0].direction == Direction.IN
    
    # QR with flow "<<" (bonds point inward: Q bond is IN, R bond is OUT)
    Q2, R2 = decomp(T, axes=0, mode="QR", flow="<<")
    assert Q2.indices[1].direction == Direction.IN
    assert R2.indices[0].direction == Direction.OUT
    
    # Both should reconstruct correctly
    recon1 = contract(Q1, R1, axes=(1, 0))
    recon2 = contract(Q2, R2, axes=(1, 0))
    
    assert (T - recon1).norm() / T.norm() < 1e-12
    assert (T - recon2).norm() / T.norm() < 1e-12
    assert_blocks_equal(T, recon1, rtol=1e-10, atol=1e-12)
    assert_blocks_equal(T, recon2, rtol=1e-10, atol=1e-12)


def test_decomp_flow_multiindex_svd():
    """Test flow parameter with multi-index tensor in SVD mode."""
    group = U1Group()
    indices = [
        Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2))),
        Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2))),
        Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    ]
    
    T = Tensor.random(indices, itags=["a", "b", "c"], seed=52)
    
    # Test all three flows
    for flow in ["><", ">>", "<<"]:
        U, S, Vh = decomp(T, axes=0, mode="SVD", flow=flow)
        
        # Verify reconstruction
        S_Vh = contract(S, Vh, axes=(1, 0))
        reconstructed = contract(U, S_Vh, axes=(1, 0))
        rel_error = (T - reconstructed).norm() / T.norm()
        assert rel_error < 1e-12
        assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_flow_multiindex_ur_lv():
    """Test flow parameter with multi-index tensor in UR and LV modes."""
    group = U1Group()
    indices = [
        Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2))),
        Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2))),
        Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    ]
    
    T = Tensor.random(indices, itags=["a", "b", "c"], seed=53)
    
    # Test UR mode with different flows
    for flow in ["><", ">>", "<<"]:
        U, R = decomp(T, axes=1, mode="UR", flow=flow)
        reconstructed = contract(U, R, axes=(1, 0))
        # Permute reconstructed to match T's index order (b, a, c) -> (a, b, c)
        reconstructed.permute([1, 0, 2], in_place=True)
        rel_error = (T - reconstructed).norm() / T.norm()
        assert rel_error < 1e-12
        assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)
    
    # Test LV mode with different flows
    for flow in ["><", ">>", "<<"]:
        L, V = decomp(T, axes=1, mode="LV", flow=flow)
        reconstructed = contract(L, V, axes=(1, 0))
        # Permute reconstructed to match T's index order (b, a, c) -> (a, b, c)
        reconstructed.permute([1, 0, 2], in_place=True)
        rel_error = (T - reconstructed).norm() / T.norm()
        assert rel_error < 1e-12
        assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_flow_invalid():
    """Test that invalid flow values raise errors."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=54)
    
    with pytest.raises(ValueError, match="Invalid flow"):
        decomp(T, axes=0, mode="SVD", flow="<>")
    
    with pytest.raises(ValueError, match="Invalid flow"):
        decomp(T, axes=0, mode="UR", flow="->")


def test_decomp_flow_charge_conservation():
    """Test that flow parameter preserves charge conservation."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(-2, 1), Sector(-1, 2), Sector(0, 2), Sector(1, 3), Sector(2, 2)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(-1, 2), Sector(0, 2), Sector(1, 3), Sector(2, 1)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=55)
    
    # Test all modes and flows preserve charge neutrality
    for mode in ["SVD", "UR", "LV"]:
        for flow in ["><", ">>", "<<"]:
            result = decomp(T, axes=0, mode=mode, flow=flow)
            
            # Check charge neutrality of all output tensors
            for tensor in result:
                assert_charge_neutral(tensor)


# Itag parameter tests

def test_decomp_itag_svd_single_string():
    """Test SVD mode with single string itag (both bonds use same tag)."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=56)
    
    U, S, Vh = decomp(T, axes=0, mode="SVD", itag="bond")
    
    # Both U and Vh should have "bond" as their bond tag
    assert U.itags[1] == "bond"
    assert Vh.itags[0] == "bond"
    assert S.itags[0] == "bond"
    assert S.itags[1] == "bond"
    
    # Verify reconstruction (need explicit pairs since both bonds have same tag)
    S_Vh = contract(S, Vh, axes=(1, 0))
    reconstructed = contract(U, S_Vh, axes=(1, 0))
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_itag_svd_tuple():
    """Test SVD mode with tuple itag (different tags for left and right)."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=57)
    
    U, S, Vh = decomp(T, axes=0, mode="SVD", itag=("bond_u", "bond_vh"))
    
    # U should have "bond_u", Vh should have "bond_vh"
    assert U.itags[1] == "bond_u"
    assert Vh.itags[0] == "bond_vh"
    assert S.itags[0] == "bond_u"
    assert S.itags[1] == "bond_vh"
    
    # Verify reconstruction with integer pairs
    S_Vh = contract(S, Vh, axes=(1, 0))
    reconstructed = contract(U, S_Vh, axes=(1, 0))
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_itag_ur_mode():
    """Test UR mode with custom itag."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=58)
    
    # Test with single string itag
    U, R = decomp(T, axes=0, mode="UR", itag="k")
    assert U.itags[1] == "k"
    assert R.itags[0] == "k"
    
    # Verify reconstruction (explicit pairs needed since both have same tag)
    reconstructed = contract(U, R, axes=(1, 0))
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)
    
    # Test with tuple itag
    U2, R2 = decomp(T, axes=0, mode="UR", itag=("i", "j"))
    assert U2.itags[1] == "i"
    assert R2.itags[0] == "i"  # R uses left tag for bond
    
    # Verify reconstruction
    reconstructed2 = contract(U2, R2, axes=(1, 0))
    rel_error2 = (T - reconstructed2).norm() / T.norm()
    assert rel_error2 < 1e-12
    assert_blocks_equal(T, reconstructed2, rtol=1e-10, atol=1e-12)


def test_decomp_itag_lv_mode():
    """Test LV mode with custom itag."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=59)
    
    # Test with single string itag
    L, V = decomp(T, axes=0, mode="LV", itag="m")
    assert L.itags[1] == "m"
    assert V.itags[0] == "m"
    
    # Verify reconstruction (explicit pairs needed since both have same tag)
    reconstructed = contract(L, V, axes=(1, 0))
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)
    
    # Test with tuple itag
    L2, V2 = decomp(T, axes=0, mode="LV", itag=("p", "q"))
    assert L2.itags[1] == "q"  # L uses right tag for bond
    assert V2.itags[0] == "q"
    
    # Verify reconstruction
    reconstructed2 = contract(L2, V2, axes=(1, 0))
    rel_error2 = (T - reconstructed2).norm() / T.norm()
    assert rel_error2 < 1e-12
    assert_blocks_equal(T, reconstructed2, rtol=1e-10, atol=1e-12)


def test_decomp_itag_qr_mode():
    """Test QR mode with custom itag."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=302)
    
    # Test with single string itag
    Q, R = decomp(T, axes=0, mode="QR", itag="qr_bond")
    assert Q.itags[1] == "qr_bond"
    assert R.itags[0] == "qr_bond"
    
    # Verify reconstruction
    reconstructed = contract(Q, R, axes=(1, 0))
    assert (T - reconstructed).norm() / T.norm() < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_itag_multiindex():
    """Test itag parameter with multi-index tensor."""
    group = U1Group()
    indices = [
        Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2))),
        Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2))),
        Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    ]
    
    T = Tensor.random(indices, itags=["a", "b", "c"], seed=60)
    
    # Test SVD mode with custom tags
    # Decomposing on axis 1 ("b") separates "b" from "a" and "c"
    U, S, Vh = decomp(T, axes=1, mode="SVD", itag=("left", "right"))
    assert U.itags == ("b", "left")  # U has (separated_index, bond)
    assert S.itags == ("left", "right")
    assert Vh.itags == ("right", "a", "c")  # Vh has (bond, *rest)
    
    # Verify reconstruction with integer pairs
    S_Vh = contract(S, Vh, axes=(1, 0))
    reconstructed = contract(U, S_Vh, axes=(1, 0))
    reconstructed.permute([1, 0, 2], in_place=True)  # Reorder (b, a, c) to (a, b, c)
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_itag_invalid():
    """Test that invalid itag values raise errors."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=61)
    
    # Invalid itag: tuple with wrong length
    with pytest.raises(ValueError, match="itag must be"):
        decomp(T, axes=0, mode="SVD", itag=("a", "b", "c"))
    
    # Invalid itag: wrong type
    with pytest.raises(ValueError, match="itag must be"):
        decomp(T, axes=0, mode="SVD", itag=123)


def test_decomp_rejects_unknown_itag():
    """Test that decomp rejects an itag that no index carries."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    T = Tensor.random([idx, idx.flip()], itags=["a", "b"], seed=11)

    with pytest.raises(ValueError, match="itag 'z' not found"):
        decomp(T, "z")


def test_decomp_rejects_ambiguous_itag():
    """Test that decomp rejects an itag shared by several indices."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    T = Tensor.random([idx, idx.flip()], itags=["a", "a"], seed=1)

    with pytest.raises(ValueError, match="Ambiguous axis specification"):
        decomp(T, "a")


# Multi-axis decomposition tests

def test_decomp_multi_axis_svd():
    """Test decomp with multiple axes in SVD mode."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(-1, 2)))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 1)))
    idx4 = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    T = Tensor.random([idx1, idx2, idx3, idx4], seed=42, itags=['a', 'b', 'c', 'd'])
    
    # Decompose on multiple axes
    U, S, Vh = decomp(T, axes=['a', 'b', 'c'], mode='SVD')
    
    # U should have the 3 original axes plus bond
    assert len(U.indices) == 4
    assert set(['a', 'b', 'c']).issubset(set(U.itags))
    
    # Vh should have bond and remaining axis
    assert len(Vh.indices) == 2
    assert 'd' in Vh.itags
    
    # S should have 2 indices
    assert len(S.indices) == 2
    
    # Check charge neutrality
    assert_charge_neutral(U)
    assert_charge_neutral(S)
    assert_charge_neutral(Vh)


def test_decomp_multi_axis_ur():
    """Test decomp with multiple axes in UR mode."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(0, 1),))
    idx3 = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    T = Tensor.random([idx1, idx2, idx3], seed=1, itags=['a', 'b', 'c'])
    
    # Decompose first two axes
    U, R = decomp(T, axes=[0, 1], mode='UR')
    
    # U should have 2 original axes plus bond
    assert len(U.indices) == 3
    assert 'a' in U.itags and 'b' in U.itags
    
    # R should have bond and remaining axis
    assert len(R.indices) == 2
    assert 'c' in R.itags
    
    # Verify reconstruction
    reconstructed = contract(U, R)
    assert set(reconstructed.itags) == {'a', 'b', 'c'}


def test_decomp_multi_axis_lv():
    """Test decomp with multiple axes in LV mode."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(0, 1),))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(0, 3),))
    idx4 = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    T = Tensor.random([idx1, idx2, idx3, idx4], seed=2, itags=['a', 'b', 'c', 'd'])
    
    # Decompose on 3 axes
    L, V = decomp(T, axes=['a', 'b', 'c'], mode='LV')
    
    # L should have 3 original axes plus bond
    assert len(L.indices) == 4
    assert set(['a', 'b', 'c']).issubset(set(L.itags))
    
    # V should have bond and remaining axis
    assert len(V.indices) == 2
    assert 'd' in V.itags


def test_decomp_multi_axis_qr():
    """Test decomp with multiple axes in QR mode."""
    group = U1Group()
    indices = [
        Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2))),
        Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2))),
        Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2))),
        Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    ]
    
    T = Tensor.random(indices, itags=["a", "b", "c", "d"], seed=401)
    
    # QR on axes [0, 2] (merges them into Q)
    Q, R = decomp(T, axes=[0, 2], mode="QR")
    
    # Q should have 3 indices: (a, c, bond)
    # R should have 3 indices: (bond, b, d)
    assert len(Q.indices) == 3
    assert len(R.indices) == 3
    assert 'a' in Q.itags and 'c' in Q.itags
    assert 'b' in R.itags and 'd' in R.itags
    
    # Reconstruct
    reconstructed = contract(Q, R)
    assert set(reconstructed.itags) == {'a', 'b', 'c', 'd'}


def test_decomp_multi_axis_by_positions():
    """Test decomp with multiple axes specified by integer positions."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    T = Tensor.random([idx, idx.flip(), idx, idx.flip()], seed=3, itags=['a', 'b', 'c', 'd'])
    
    # Decompose using positions
    U, S, Vh = decomp(T, axes=[0, 2], mode='SVD')
    
    # U should have positions 0, 2 plus bond
    assert len(U.indices) == 3
    assert 'a' in U.itags and 'c' in U.itags
    
    # Vh should have bond and positions 1, 3
    assert len(Vh.indices) == 3
    assert 'b' in Vh.itags and 'd' in Vh.itags


def test_decomp_multi_axis_reconstruction():
    """Test that multi-axis decomposition can reconstruct the original tensor."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(-1, 2), Sector(0, 2), Sector(1, 1), Sector(2, 1)))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(-2, 1), Sector(-1, 1), Sector(0, 1), Sector(1, 1)))
    idx3 = Index(Direction.IN, group, sectors=(Sector(-1, 1), Sector(0, 2), Sector(1, 1)))
    
    T = Tensor.random([idx1, idx2, idx3], seed=123, itags=['a', 'b', 'c'])
    
    # Decompose
    U, R = decomp(T, axes=['a', 'b'], mode='UR')
    
    # Reconstruct
    reconstructed = contract(U, R)
    
    # Should have same indices
    assert len(reconstructed.indices) == 3
    assert set(reconstructed.itags) == {'a', 'b', 'c'}
    
    # Permute to match original order
    tag_to_pos_orig = {tag: i for i, tag in enumerate(T.itags)}
    tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
    perm = [tag_to_pos_recon[tag] for tag in T.itags]
    reconstructed.permute(perm, in_place=True)
    
    # Data should match (up to numerical precision)
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_multi_axis_too_few_raises():
    """Test that decomp raises error when sequence has fewer than 2 axes."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    T = Tensor.random([idx, idx.flip()], seed=1, itags=['a', 'b'])
    
    with pytest.raises(ValueError, match="at least 2 axes"):
        decomp(T, axes=['a'], mode='SVD')


def test_decomp_single_axis_unchanged():
    """Test that single-axis behavior is unchanged."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(-1, 2)))
    
    T = Tensor.random([idx1, idx2], seed=50, itags=['a', 'b'])
    
    # Single axis by tag
    U1, S1, Vh1 = decomp(T, axes='a', mode='SVD')
    assert len(U1.indices) == 2
    assert 'a' in U1.itags
    
    # Single axis by position
    U2, S2, Vh2 = decomp(T, axes=0, mode='SVD')
    assert len(U2.indices) == 2
    assert 'a' in U2.itags


def test_decomp_multi_axis_with_flow():
    """Test multi-axis decomp with different flow parameters."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    T = Tensor.random([idx, idx.flip(), idx, idx.flip()], seed=4, itags=['a', 'b', 'c', 'd'])
    
    # Test different flows
    for flow in ["><", ">>", "<<"]:
        U, S, Vh = decomp(T, axes=[0, 1], mode='SVD', flow=flow)
        assert len(U.indices) == 3
        assert len(S.indices) == 2
        assert len(Vh.indices) == 3


def test_decomp_multi_axis_with_itag():
    """Test multi-axis decomp with custom bond tags."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    T = Tensor.random([idx, idx.flip(), idx], seed=5, itags=['a', 'b', 'c'])
    
    # Custom bond tag
    U, S, Vh = decomp(T, axes=[0, 1], mode='SVD', itag='custom_bond')
    
    assert 'custom_bond' in U.itags
    assert 'custom_bond' in S.itags
    assert 'custom_bond' in Vh.itags


def test_decomp_multi_axis_with_truncation():
    """Test multi-axis decomp with truncation."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2)))
    
    T = Tensor.random([idx, idx.flip(), idx], seed=6, itags=['a', 'b', 'c'])
    
    # Decompose with truncation
    U, S, Vh = decomp(T, axes=[0, 1], mode='SVD', trunc={"nkeep": 2})
    
    # Should still have correct structure
    assert len(U.indices) == 3
    assert 'a' in U.itags and 'b' in U.itags


def test_decomp_multi_axis_duplicate_itags():
    """Test multi-axis decomposition with duplicate itags using integer positions."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, (Sector(0, 2), Sector(1, 1)))
    idx2 = Index(Direction.IN, group, (Sector(0, 2),))
    idx3 = Index(Direction.OUT, group, (Sector(0, 3),))
    
    # Create tensor with duplicate itags
    T = Tensor.random([idx1, idx2, idx3], itags=['x', 'x', 'y'], seed=100)
    
    # Decompose using integer positions (avoids itag ambiguity)
    # This tests that explicit axes work even with duplicate itags
    U, S, Vh = decomp(T, axes=[0, 1], mode='SVD')
    
    # Check structure
    assert len(U.indices) == 3  # 2 merged axes + bond
    assert len(S.indices) == 2  # bond indices
    assert len(Vh.indices) == 2  # 1 remaining axis + bond
    
    # Check that U has the two original axes (with their duplicate itags)
    assert U.itags[0] == 'x'  # First merged axis
    assert U.itags[1] == 'x'  # Second merged axis
    assert U.itags[2] == '_bond_L'  # Bond index
    
    # Check that Vh has the remaining axis
    assert 'y' in Vh.itags
    
    # Verify reconstruction
    S_Vh = contract(S, Vh, axes=(1, 0))
    reconstructed = contract(U, S_Vh, axes=(2, 0))
    
    # Check that all blocks match
    assert_blocks_equal(reconstructed, T, atol=1e-10)


def test_decomp_multi_axis_preserves_index_order():
    """Test that multi-axis decomposition preserves the original index ordering."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, (Sector(0, 2),))
    idx2 = Index(Direction.IN, group, (Sector(0, 2),))
    idx3 = Index(Direction.OUT, group, (Sector(0, 3),))
    idx4 = Index(Direction.IN, group, (Sector(0, 2),))
    
    # Create a 4-index tensor
    T = Tensor.random([idx1, idx2, idx3, idx4], itags=['a', 'b', 'c', 'd'], seed=200)
    
    # Test 1: Merge axes [0, 2] (non-adjacent)
    U1, S1, Vh1 = decomp(T, axes=[0, 2], mode='SVD')
    
    # U should have indices in order: original axis 0, original axis 2, bond
    assert U1.itags[0] == 'a'  # Original axis 0
    assert U1.itags[1] == 'c'  # Original axis 2
    assert U1.itags[2] == '_bond_L'  # Bond
    
    # Vh should have remaining indices in order: original axes 1, 3, bond
    assert Vh1.itags[0] == '_bond_R'  # Bond
    assert Vh1.itags[1] == 'b'  # Original axis 1
    assert Vh1.itags[2] == 'd'  # Original axis 3
    
    # Test 2: Merge axes [1, 3] (non-adjacent)
    U2, R2 = decomp(T, axes=[1, 3], mode='UR')
    
    # U should preserve order of merged axes
    assert U2.itags[0] == 'b'  # Original axis 1
    assert U2.itags[1] == 'd'  # Original axis 3
    assert U2.itags[2] == '_bond_L'  # Bond
    
    # R should have remaining axes in order
    # UR mode uses '_bond_L' for both U and R
    assert R2.itags[0] == '_bond_L'  # Bond
    assert R2.itags[1] == 'a'  # Original axis 0
    assert R2.itags[2] == 'c'  # Original axis 2
    
    # Test 3: Merge three axes [0, 1, 3]
    L3, V3 = decomp(T, axes=[0, 1, 3], mode='LV')
    
    # L should preserve order of merged axes: 0, 1, 3
    assert L3.itags[0] == 'a'  # Original axis 0
    assert L3.itags[1] == 'b'  # Original axis 1
    assert L3.itags[2] == 'd'  # Original axis 3
    assert L3.itags[3] == '_bond_R'  # Bond (LV mode uses _bond_R)
    
    # V should have remaining axis
    # LV mode uses '_bond_R' for both L and V
    assert V3.itags[0] == '_bond_R'  # Bond
    assert V3.itags[1] == 'c'  # Original axis 2
    
    # Verify reconstruction for Test 1
    S1_Vh1 = contract(S1, Vh1, axes=(1, 0))
    recon1 = contract(U1, S1_Vh1, axes=(2, 0))
    # recon1 has itags ('a', 'c', 'b', 'd'), need to permute to ('a', 'b', 'c', 'd')
    recon1.permute([0, 2, 1, 3], in_place=True)
    assert_blocks_equal(recon1, T, rtol=1e-10, atol=1e-12)


def test_decomp_truncation_combined_thresh_nkeep():
    """Test decomp with both thresh and nkeep truncation modes (SVD)."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(-1, 3), Sector(0, 5), Sector(1, 4)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(-1, 4), Sector(0, 6), Sector(1, 5)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=777)
    
    # Apply both: first filter singular values >= 0.5, then keep top 5
    U, S, Vh = decomp(T, axes=0, mode='SVD', trunc={"thresh": 0.5, "nkeep": 5})
    
    # Extract singular values from diagonal S tensor
    all_sv = []
    for key, block in S.data.items():
        sv = torch.diag(block)
        all_sv.extend(sv)
    
    # Should have at most 5 values (nkeep)
    assert len(all_sv) <= 5
    
    # All should be >= 0.5 (thresh)
    assert torch.all(torch.tensor(all_sv) >= 0.5).item()
    
    # Verify reconstruction still works
    S_Vh = contract(S, Vh, axes=(1, 0))
    reconstructed = contract(U, S_Vh, axes=(1, 0))
    
    # Check dimensions match
    assert len(reconstructed.indices) == len(T.indices)


def test_decomp_truncation_combined_ur_mode():
    """Test decomp UR mode with both thresh and nkeep truncation."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 4), Sector(1, 3)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 5), Sector(1, 4)))
    
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=888)
    
    # Apply both truncations in UR mode
    U, R = decomp(T, axes=0, mode='UR', trunc={"thresh": 0.3, "nkeep": 6})
    
    # Check that bond dimension is at most 6
    bond_dim = sum(sector.dim for sector in U.indices[1].sectors)
    assert bond_dim <= 6
    
    # Verify reconstruction works
    reconstructed = contract(U, R, axes=(1, 0))
    assert len(reconstructed.indices) == len(T.indices)


# ===== High-Order Tensor Tests =====

def test_decomp_high_order_multiple_charges():
    """Test high-order tensor with multiple charge blocks."""
    group = U1Group()
    indices = [
        Index(Direction.OUT, group, sectors=(Sector(-2, 1), Sector(-1, 2), Sector(0, 2), Sector(1, 2), Sector(2, 2))),
        Index(Direction.IN, group, sectors=(Sector(-1, 2), Sector(0, 2), Sector(1, 2), Sector(2, 1))),
        Index(Direction.OUT, group, sectors=(Sector(-1, 1), Sector(0, 2), Sector(1, 2))),
        Index(Direction.IN, group, sectors=(Sector(-2, 1), Sector(0, 2), Sector(2, 1)))
    ]
    
    T = Tensor.random(indices, itags=["a", "b", "c", "d"], seed=1100)
    
    # Test LV mode
    L, V = decomp(T, axes=0, mode="LV")
    
    # Check that we have multiple charge sectors
    bond_charges = set(L.indices[1].charges())
    assert len(bond_charges) > 1, "Should have multiple charge sectors"
    
    # Reconstruct
    reconstructed = contract(L, V, axes=(1, 0))
    
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-12
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_high_order_all_modes():
    """Test all decomp modes on high-order tensor."""
    group = U1Group()
    indices = [
        Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2))),
        Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2))),
        Index(Direction.OUT, group, sectors=(Sector(0, 2),)),
        Index(Direction.IN, group, sectors=(Sector(0, 2),))
    ]
    
    T = Tensor.random(indices, itags=["a", "b", "c", "d"], seed=1300)
    
    # Test all three modes give equivalent results
    U_ur, R = decomp(T, axes=1, mode="UR")
    recon_ur = contract(U_ur, R, axes=(1, 0))
    
    U_svd, S, Vh_svd = decomp(T, axes=1, mode="SVD")
    S_Vh = contract(S, Vh_svd, axes=(1, 0))
    recon_svd = contract(U_svd, S_Vh, axes=(1, 0))
    
    L, V_lv = decomp(T, axes=1, mode="LV")
    recon_lv = contract(L, V_lv, axes=(1, 0))
    
    # All reconstructions should match (after permuting to same order)
    # Current order is (b, a, c, d), need (a, b, c, d)
    recon_ur.permute([1, 0, 2, 3], in_place=True)
    recon_svd.permute([1, 0, 2, 3], in_place=True)
    recon_lv.permute([1, 0, 2, 3], in_place=True)
    
    assert (recon_ur - recon_svd).norm() / T.norm() < 1e-12
    assert (recon_svd - recon_lv).norm() / T.norm() < 1e-12


# High-Order U(1) Stress Tests

def _make_u1_6th_order_decomp(seed: int = 1):
    """6-index U(1) tensor with complex charge structure for stress tests."""
    group = U1Group()
    return Tensor.random([
        Index(Direction.OUT, group, sectors=(
            Sector(-3, 1), Sector(-2, 2), Sector(-1, 2), Sector(0, 3), Sector(1, 2), Sector(2, 2), Sector(3, 1)
        )),
        Index(Direction.IN, group, sectors=(
            Sector(-2, 2), Sector(-1, 3), Sector(0, 4), Sector(1, 3), Sector(2, 2)
        )),
        Index(Direction.OUT, group, sectors=(
            Sector(-1, 2), Sector(0, 2), Sector(1, 2), Sector(2, 1)
        )),
        Index(Direction.IN, group, sectors=(
            Sector(-3, 1), Sector(-1, 2), Sector(0, 2), Sector(1, 2), Sector(3, 1)
        )),
        Index(Direction.OUT, group, sectors=(
            Sector(-2, 1), Sector(0, 3), Sector(2, 1)
        )),
        Index(Direction.IN, group, sectors=(
            Sector(-2, 1), Sector(-1, 1), Sector(0, 2), Sector(1, 1), Sector(2, 1)
        )),
    ], itags=["a", "b", "c", "d", "e", "f"], seed=seed)


def test_decomp_6th_order_svd_ur_lv_modes():
    """Stress test: SVD, UR, and LV modes on a 6th-order tensor with complex charge structure."""
    T = _make_u1_6th_order_decomp(seed=8000)

    # --- SVD mode: axes [0, 2, 4] → U(a, c, e, bond_L), S, Vh(bond_R, b, d, f) ---
    U, S, Vh = decomp(T, axes=[0, 2, 4], mode="SVD", flow=">>")

    # Output tensor order and tag propagation
    assert len(U.indices) == 4 and len(Vh.indices) == 4 and len(S.data) > 0
    assert 'a' in U.itags and 'c' in U.itags and 'e' in U.itags
    assert 'b' in Vh.itags and 'd' in Vh.itags and 'f' in Vh.itags

    # Bond arrow directions for flow=">>"
    assert U.indices[-1].direction == Direction.OUT
    assert Vh.indices[0].direction == Direction.IN

    # Bond index richness and block count
    bond_charges = set(U.indices[-1].charges())
    assert len(bond_charges) >= 4, f"SVD: should have at least 4 bond charges, got {len(bond_charges)}"
    assert len(U.data) >= 8 and len(Vh.data) >= 8 and len(S.data) >= 8

    # Symmetry preservation
    assert_charge_neutral(U)
    assert_charge_neutral(Vh)

    # Custom itag forwarding
    U2, S2, Vh2 = decomp(T, axes=[0, 2, 4], mode="SVD", itag=("_bond_L_", "_bond_R_"))
    assert "_bond_L_" in U2.itags and "_bond_R_" in Vh2.itags

    # Reconstruction accuracy: U @ S @ Vh = T
    reconstructed = contract(contract(U, S), Vh)
    tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
    reconstructed.permute([tag_to_pos_recon[tag] for tag in T.itags], in_place=True)
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-11, f"SVD reconstruction error too large: {rel_error}"
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)

    # --- UR mode: axes [1, 3, 5] → U(b, d, f, bond_L), R(bond_R, a, c, e) ---
    U, R = decomp(T, axes=[1, 3, 5], mode="UR", flow="<<")

    # Output tensor order and tag propagation
    assert len(U.indices) == 4 and len(R.indices) == 4
    assert 'b' in U.itags and 'd' in U.itags and 'f' in U.itags
    assert 'a' in R.itags and 'c' in R.itags and 'e' in R.itags

    # Bond arrow directions for flow="<<"
    assert U.indices[-1].direction == Direction.IN
    assert R.indices[0].direction == Direction.OUT

    # Bond index richness and block count
    bond_charges_u = set(U.indices[-1].charges())
    bond_charges_r = set(R.indices[0].charges())
    assert bond_charges_u == bond_charges_r, "UR: bond charges should match"
    assert len(bond_charges_u) >= 4, f"UR: should have at least 4 bond charges, got {len(bond_charges_u)}"
    assert len(U.data) >= 8 and len(R.data) >= 8

    # Symmetry preservation
    assert_charge_neutral(U)
    assert_charge_neutral(R)

    # nkeep truncation caps total bond dimension
    U_trunc, R_trunc = decomp(T, axes=[1, 3, 5], mode="UR", trunc={"nkeep": 50})
    bond_dim_trunc = sum(sector.dim for sector in U_trunc.indices[-1].sectors)
    assert bond_dim_trunc <= 50, f"Truncated bond dimension should be <= 50, got {bond_dim_trunc}"

    # Reconstruction accuracy: U @ R = T
    reconstructed = contract(U, R)
    tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
    reconstructed.permute([tag_to_pos_recon[tag] for tag in T.itags], in_place=True)
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-11, f"UR reconstruction error too large: {rel_error}"
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)

    # --- LV mode: axes [0, 2, 4] → L(a, c, e, bond_L), Vh(bond_R, b, d, f) ---
    L, Vh = decomp(T, axes=[0, 2, 4], mode="LV", flow=">>")

    # Output tensor order and tag propagation
    assert len(L.indices) == 4 and len(Vh.indices) == 4
    assert 'a' in L.itags and 'c' in L.itags and 'e' in L.itags
    assert 'b' in Vh.itags and 'd' in Vh.itags and 'f' in Vh.itags

    # Bond arrow directions for flow=">>"
    assert L.indices[-1].direction == Direction.OUT
    assert Vh.indices[0].direction == Direction.IN

    # Bond index richness and block count
    bond_charges_l = set(L.indices[-1].charges())
    bond_charges_vh = set(Vh.indices[0].charges())
    assert bond_charges_l == bond_charges_vh, "LV: bond charges should match"
    assert len(bond_charges_l) >= 4, f"LV: should have at least 4 bond charges, got {len(bond_charges_l)}"
    assert len(L.data) >= 8 and len(Vh.data) >= 8

    # Symmetry preservation
    assert_charge_neutral(L)
    assert_charge_neutral(Vh)

    # Alternate flow reverses bond arrow directions
    L2, Vh2 = decomp(T, axes=[0, 2, 4], mode="LV", flow="<<")
    assert L2.indices[-1].direction == Direction.IN and Vh2.indices[0].direction == Direction.OUT

    # Custom itag forwarding
    L3, Vh3 = decomp(T, axes=[0, 2, 4], mode="LV", itag="_custom_lv_bond_")
    assert "_custom_lv_bond_" in L3.itags and "_custom_lv_bond_" in Vh3.itags

    # Reconstruction accuracy: L @ Vh = T
    reconstructed = contract(L, Vh)
    tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
    reconstructed.permute([tag_to_pos_recon[tag] for tag in T.itags], in_place=True)
    rel_error = (T - reconstructed).norm() / T.norm()
    assert rel_error < 1e-11, f"LV reconstruction error too large: {rel_error}"
    assert_blocks_equal(T, reconstructed, rtol=1e-10, atol=1e-12)


def test_decomp_6th_order_qr_mode():
    """Stress test: QR mode on a 6th-order tensor with complex charge structure."""
    # Axes [0, 2, 4] → Q(a, c, e, bond), R(bond, b, d, f)
    T6 = _make_u1_6th_order_decomp(seed=9999)
    Q, R = decomp(T6, axes=[0, 2, 4], mode="QR", flow="<<")

    # Output tensor order and tag propagation
    assert len(Q.indices) == 4 and len(R.indices) == 4
    assert 'a' in Q.itags and 'c' in Q.itags and 'e' in Q.itags
    assert 'b' in R.itags and 'd' in R.itags and 'f' in R.itags

    # Bond arrow directions for flow="<<"
    assert Q.indices[-1].direction == Direction.IN
    assert R.indices[0].direction == Direction.OUT

    # Bond index richness and block count
    bond_charges_q = set(Q.indices[-1].charges())
    bond_charges_r = set(R.indices[0].charges())
    assert bond_charges_q == bond_charges_r, "6th-order QR: bond charges should match"
    assert len(bond_charges_q) >= 4, f"6th-order QR: should have at least 4 bond charges, got {len(bond_charges_q)}"
    assert len(Q.data) >= 8 and len(R.data) >= 8

    # Symmetry preservation
    assert_charge_neutral(Q)
    assert_charge_neutral(R)

    # Custom itag forwarding
    Q2, R2 = decomp(T6, axes=[0, 2, 4], mode="QR", itag="_custom_qr_")
    assert "_custom_qr_" in Q2.itags and "_custom_qr_" in R2.itags

    # Reconstruction accuracy: Q @ R = T
    reconstructed = contract(Q, R)
    tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
    reconstructed.permute([tag_to_pos_recon[tag] for tag in T6.itags], in_place=True)
    rel_error = (T6 - reconstructed).norm() / T6.norm()
    assert rel_error < 1e-11, f"6th-order QR reconstruction error too large: {rel_error}"
    assert_blocks_equal(T6, reconstructed, rtol=1e-10, atol=1e-12)


# Tests for SU(2) tensor decomposition

def _make_su2_3rd_order_decomp(seed: int = 1):
    """3rd-order SU(2) tensor with (OUT, IN, OUT) index structure."""
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 2)))
    idx2 = Index(Direction.IN,  group, sectors=(Sector(0, 1), Sector(1, 2), Sector(2, 2)))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 1), Sector(2, 2)))
    T = Tensor.random([idx1, idx2, idx3], itags=["a", "b", "c"], seed=seed)
    populate_random_weights(T, seed=seed + 1000)
    return T


def test_decomp_su2_svd_mode():
    """decomp() SVD mode reconstructs the SU(2) tensor for all decomposed axes."""
    T = _make_su2_3rd_order_decomp(seed=11)

    for axis in range(len(T.indices)):
        U, S_tensor, Vh = decomp(T, axes=axis, mode="SVD")
        reconstructed = contract(U, contract(S_tensor, Vh))

        tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
        perm = [tag_to_pos_recon[tag] for tag in T.itags]
        reconstructed.permute(perm, in_place=True)

        assert_physical_tensors_equal(T, reconstructed, atol=1e-10,
                                      msg=f"SU(2) SVD mode reconstruction axis={axis}")


def _make_su2_4th_order_decomp(seed: int = 1):
    """4th-order SU(2) tensor with (OUT, IN, OUT, IN) index structure."""
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 2)))
    idx2 = Index(Direction.IN,  group, sectors=(Sector(0, 1), Sector(1, 2), Sector(2, 1)))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 1), Sector(2, 2)))
    idx4 = Index(Direction.IN,  group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 1)))
    T = Tensor.random([idx1, idx2, idx3, idx4], itags=["a", "b", "c", "d"], seed=seed)
    populate_random_weights(T, seed=seed + 1000)
    return T


def _make_su2_5th_order_decomp(seed: int = 1):
    """5th-order SU(2) tensor with (OUT, IN, OUT, IN, OUT) index structure."""
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 2)))
    idx2 = Index(Direction.IN,  group, sectors=(Sector(0, 1), Sector(1, 1), Sector(2, 2)))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2), Sector(2, 1)))
    idx4 = Index(Direction.IN,  group, sectors=(Sector(0, 1), Sector(1, 1), Sector(2, 1)))
    idx5 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 2)))
    T = Tensor.random([idx1, idx2, idx3, idx4, idx5], itags=["a", "b", "c", "d", "e"], seed=seed)
    populate_random_weights(T, seed=seed + 1000)
    return T


def _make_su2_6th_order_decomp(seed: int = 1):
    """6th-order SU(2) tensor with (OUT, IN, OUT, IN, OUT, IN) index structure."""
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 2)))
    idx2 = Index(Direction.IN,  group, sectors=(Sector(0, 1), Sector(1, 1), Sector(2, 2)))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2), Sector(2, 1)))
    idx4 = Index(Direction.IN,  group, sectors=(Sector(0, 1), Sector(1, 1), Sector(2, 1)))
    idx5 = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2), Sector(2, 2)))
    idx6 = Index(Direction.IN,  group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 1)))
    T = Tensor.random([idx1, idx2, idx3, idx4, idx5, idx6], itags=["a", "b", "c", "d", "e", "f"], seed=seed)
    populate_random_weights(T, seed=seed + 1000)
    return T


def test_decomp_su2_ur_mode():
    """decomp() UR mode reconstructs the SU(2) tensor."""
    T = _make_su2_3rd_order_decomp(seed=12)

    U, R = decomp(T, axes=0, mode="UR")
    reconstructed = contract(U, R, axes=(1, 0))

    tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
    perm = [tag_to_pos_recon[tag] for tag in T.itags]
    reconstructed.permute(perm, in_place=True)

    assert_physical_tensors_equal(T, reconstructed, atol=1e-10,
                                  msg="SU(2) UR mode reconstruction")


def test_decomp_su2_lv_mode():
    """decomp() LV mode reconstructs the SU(2) tensor."""
    T = _make_su2_3rd_order_decomp(seed=13)

    L, V = decomp(T, axes=0, mode="LV")
    reconstructed = contract(L, V, axes=(1, 0))

    tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
    perm = [tag_to_pos_recon[tag] for tag in T.itags]
    reconstructed.permute(perm, in_place=True)

    assert_physical_tensors_equal(T, reconstructed, atol=1e-10,
                                  msg="SU(2) LV mode reconstruction")


def test_decomp_su2_qr_mode():
    """decomp() QR mode reconstructs the SU(2) tensor."""
    T = _make_su2_3rd_order_decomp(seed=14)

    Q, R = decomp(T, axes=0, mode="QR")
    reconstructed = contract(Q, R, axes=(1, 0))

    tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
    perm = [tag_to_pos_recon[tag] for tag in T.itags]
    reconstructed.permute(perm, in_place=True)

    assert_physical_tensors_equal(T, reconstructed, atol=1e-10,
                                  msg="SU(2) QR mode reconstruction")


def test_decomp_su2_svd_4th_order():
    """decomp() SVD mode reconstructs a 4th-order SU(2) tensor for all decomposed axes."""
    T = _make_su2_4th_order_decomp(seed=14)

    for axis in range(len(T.indices)):
        U, S_tensor, Vh = decomp(T, axes=axis, mode="SVD")
        reconstructed = contract(U, contract(S_tensor, Vh))

        tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
        perm = [tag_to_pos_recon[tag] for tag in T.itags]
        reconstructed.permute(perm, in_place=True)

        assert_physical_tensors_equal(T, reconstructed, atol=1e-10,
                                      msg=f"SU(2) SVD 4th-order reconstruction axis={axis}")


def test_decomp_su2_svd_5th_order():
    """decomp() SVD mode reconstructs a 5th-order SU(2) tensor for all decomposed axes."""
    T = _make_su2_5th_order_decomp(seed=15)

    for axis in range(len(T.indices)):
        U, S_tensor, Vh = decomp(T, axes=axis, mode="SVD")
        reconstructed = contract(U, contract(S_tensor, Vh))

        tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
        perm = [tag_to_pos_recon[tag] for tag in T.itags]
        reconstructed.permute(perm, in_place=True)

        assert_physical_tensors_equal(T, reconstructed, atol=1e-10,
                                      msg=f"SU(2) SVD 5th-order reconstruction axis={axis}")


def test_decomp_su2_6th_order_all_modes():
    """decomp() SVD, UR, and LV modes all reconstruct a 6th-order SU(2) tensor for all axes."""
    T = _make_su2_6th_order_decomp(seed=16)

    for axis in range(len(T.indices)):
        # SVD mode
        U, S_tensor, Vh = decomp(T, axes=axis, mode="SVD")
        reconstructed = contract(U, contract(S_tensor, Vh))
        tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
        perm = [tag_to_pos_recon[tag] for tag in T.itags]
        reconstructed.permute(perm, in_place=True)
        assert_physical_tensors_equal(T, reconstructed, atol=1e-10,
                                      msg=f"SU(2) SVD 6th-order reconstruction axis={axis}")

        # UR mode
        U, R = decomp(T, axes=axis, mode="UR")
        reconstructed = contract(U, R, axes=(1, 0))
        tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
        perm = [tag_to_pos_recon[tag] for tag in T.itags]
        reconstructed.permute(perm, in_place=True)
        assert_physical_tensors_equal(T, reconstructed, atol=1e-10,
                                      msg=f"SU(2) UR 6th-order reconstruction axis={axis}")

        # LV mode
        L, V = decomp(T, axes=axis, mode="LV")
        reconstructed = contract(L, V, axes=(1, 0))
        tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
        perm = [tag_to_pos_recon[tag] for tag in T.itags]
        reconstructed.permute(perm, in_place=True)
        assert_physical_tensors_equal(T, reconstructed, atol=1e-10,
                                      msg=f"SU(2) LV 6th-order reconstruction axis={axis}")

        # QR mode
        Q, R = decomp(T, axes=axis, mode="QR")
        reconstructed = contract(Q, R, axes=(1, 0))
        tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
        perm = [tag_to_pos_recon[tag] for tag in T.itags]
        reconstructed.permute(perm, in_place=True)
        assert_physical_tensors_equal(T, reconstructed, atol=1e-10,
                                      msg=f"SU(2) QR 6th-order reconstruction axis={axis}")


def test_decomp_su2_multi_axis():
    """decomp() SVD mode with multiple axes on the left reconstructs the SU(2) tensor."""
    # 4th-order tensor
    T4 = _make_su2_4th_order_decomp(seed=17)

    for axes in [[0, 1], [0, 2], [1, 2], [0, 1, 2]]:
        U, S_tensor, Vh = decomp(T4, axes=axes, mode="SVD")
        reconstructed = contract(U, contract(S_tensor, Vh))

        tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
        perm = [tag_to_pos_recon[tag] for tag in T4.itags]
        reconstructed.permute(perm, in_place=True)

        assert_physical_tensors_equal(T4, reconstructed, atol=1e-10,
                                      msg=f"SU(2) 4th-order multi-axis SVD reconstruction axes={axes}")

    # 6th-order tensor
    T6 = _make_su2_6th_order_decomp(seed=18)

    for axes in [[0, 1], [2, 3], [4, 5], [0, 1, 2], [2, 3, 4], [0, 1, 2, 3]]:
        U, S_tensor, Vh = decomp(T6, axes=axes, mode="SVD")
        reconstructed = contract(U, contract(S_tensor, Vh))

        tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
        perm = [tag_to_pos_recon[tag] for tag in T6.itags]
        reconstructed.permute(perm, in_place=True)

        assert_physical_tensors_equal(T6, reconstructed, atol=1e-10,
                                      msg=f"SU(2) 6th-order multi-axis SVD reconstruction axes={axes}")


# ===== U(1) × SU(2) Product Group Tests =====

def _make_u1su2_6th_order_decomp(seed: int = 1):
    """6th-order U(1)×SU(2) tensor for decomposition stress tests."""
    group = ProductGroup([U1Group(), SU2Group()])
    idx1 = Index(Direction.OUT, group, sectors=(
        Sector((0, 0), 1), Sector((1, 2), 1), Sector((-1, 2), 1), Sector((0, 1), 1)
    ))
    idx2 = Index(Direction.IN, group, sectors=(
        Sector((0, 0), 1), Sector((1, 2), 1), Sector((-1, 2), 1), Sector((0, 1), 1)
    ))
    idx3 = Index(Direction.OUT, group, sectors=(
        Sector((0, 0), 1), Sector((0, 2), 2), Sector((1, 0), 1), Sector((-1, 0), 1)
    ))
    idx4 = Index(Direction.IN, group, sectors=(
        Sector((0, 0), 1), Sector((0, 2), 2), Sector((1, 0), 1), Sector((-1, 0), 1)
    ))
    idx5 = Index(Direction.OUT, group, sectors=(
        Sector((0, 0), 1), Sector((1, 2), 1), Sector((-1, 2), 1)
    ))
    idx6 = Index(Direction.IN, group, sectors=(
        Sector((0, 0), 1), Sector((1, 2), 1), Sector((-1, 2), 1)
    ))
    return Tensor.random([idx1, idx2, idx3, idx4, idx5, idx6],
                         itags=["a", "b", "c", "d", "e", "f"], seed=seed)


def test_decomp_u1su2_6th_order_all_modes():
    """decomp() SVD, UR, and LV modes reconstruct a 6th-order U(1)×SU(2) tensor for all axes."""
    T = _make_u1su2_6th_order_decomp(seed=20)

    for axis in range(len(T.indices)):
        # SVD mode
        U, S_tensor, Vh = decomp(T, axes=axis, mode="SVD")
        reconstructed = contract(U, contract(S_tensor, Vh))
        tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
        reconstructed.permute([tag_to_pos_recon[tag] for tag in T.itags], in_place=True)
        assert_physical_tensors_equal(T, reconstructed, atol=1e-10,
                                      msg=f"U(1)×SU(2) SVD 6th-order reconstruction axis={axis}")

        # UR mode
        U, R = decomp(T, axes=axis, mode="UR")
        reconstructed = contract(U, R, axes=(1, 0))
        tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
        reconstructed.permute([tag_to_pos_recon[tag] for tag in T.itags], in_place=True)
        assert_physical_tensors_equal(T, reconstructed, atol=1e-10,
                                      msg=f"U(1)×SU(2) UR 6th-order reconstruction axis={axis}")

        # LV mode
        L, V = decomp(T, axes=axis, mode="LV")
        reconstructed = contract(L, V, axes=(1, 0))
        tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
        reconstructed.permute([tag_to_pos_recon[tag] for tag in T.itags], in_place=True)
        assert_physical_tensors_equal(T, reconstructed, atol=1e-10,
                                      msg=f"U(1)×SU(2) LV 6th-order reconstruction axis={axis}")

        # QR mode
        Q, R = decomp(T, axes=axis, mode="QR")
        reconstructed = contract(Q, R, axes=(1, 0))
        tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
        reconstructed.permute([tag_to_pos_recon[tag] for tag in T.itags], in_place=True)
        assert_physical_tensors_equal(T, reconstructed, atol=1e-10,
                                      msg=f"U(1)×SU(2) QR 6th-order reconstruction axis={axis}")


def test_decomp_u1su2_multi_axis():
    """decomp() SVD mode with multiple axes reconstructs the U(1)×SU(2) tensor."""
    T = _make_u1su2_6th_order_decomp(seed=21)

    for axes in [[0, 1], [2, 3], [4, 5], [0, 1, 2], [2, 3, 4], [0, 1, 2, 3]]:
        U, S_tensor, Vh = decomp(T, axes=axes, mode="SVD")
        reconstructed = contract(U, contract(S_tensor, Vh))

        tag_to_pos_recon = {tag: i for i, tag in enumerate(reconstructed.itags)}
        reconstructed.permute([tag_to_pos_recon[tag] for tag in T.itags], in_place=True)

        assert_physical_tensors_equal(T, reconstructed, atol=1e-10,
                                      msg=f"U(1)×SU(2) multi-axis SVD reconstruction axes={axes}")


# ===== Cross-group and dtype matrix tests =====
#
# Decomposition is otherwise exercised almost entirely with U(1) indices and
# real dtypes. These cases sweep the supported groups against every dtype so
# that a dtype surviving construction but breaking reconstruction cannot pass
# unnoticed.

_GROUP_NAMES = ["U1", "Z2", "SU2", "U1xSU2"]
_DECOMP_DTYPES = [torch.float32, torch.float64, torch.complex64, torch.complex128]


def _matrix_for(group_name, dtype, seed):
    """Build a 2nd order tensor of the requested group and dtype."""
    from nicole import Z2Group

    layouts = {
        "U1": (U1Group(), (Sector(0, 2), Sector(1, 2))),
        "Z2": (Z2Group(), (Sector(0, 2), Sector(1, 2))),
        "SU2": (SU2Group(), (Sector(0, 2), Sector(1, 2))),
        "U1xSU2": (
            ProductGroup([U1Group(), SU2Group()]),
            (Sector((0, 0), 2), Sector((1, 1), 2)),
        ),
    }
    group, sectors = layouts[group_name]
    idx = Index(Direction.OUT, group, sectors=sectors)
    return Tensor.random([idx, idx.flip()], itags=["a", "b"], dtype=dtype, seed=seed)


def _reconstruction_tolerance(dtype):
    """Return a tolerance matching the working precision of a dtype."""
    return 1e-3 if dtype in (torch.float32, torch.complex64) else 1e-9


def _assert_reconstructed(original, reconstructed, tol, msg):
    """Compare a reconstruction, by physical tensor when intertwiners exist."""
    if original.intw is None:
        assert_blocks_equal(original, reconstructed, rtol=tol, atol=tol)
    else:
        assert_physical_tensors_equal(original, reconstructed,
                                      rtol=tol, atol=tol, msg=msg)


@pytest.mark.parametrize("group_name", _GROUP_NAMES)
@pytest.mark.parametrize("dtype", _DECOMP_DTYPES)
def test_decomp_svd_reconstruction_across_groups_and_dtypes(group_name, dtype):
    """Test that SVD mode reconstructs the input for every group and dtype."""
    T = _matrix_for(group_name, dtype, seed=31)
    U, S, Vh = decomp(T, axes=0, mode="SVD")
    reconstructed = contract(U, contract(S, Vh))

    tag_to_position = {tag: i for i, tag in enumerate(reconstructed.itags)}
    reconstructed.permute([tag_to_position[tag] for tag in T.itags], in_place=True)

    tol = _reconstruction_tolerance(dtype)
    _assert_reconstructed(T, reconstructed, tol,
                          f"{group_name} SVD reconstruction in {dtype}")


@pytest.mark.parametrize("group_name", _GROUP_NAMES)
@pytest.mark.parametrize("dtype", _DECOMP_DTYPES)
def test_decomp_svd_keeps_every_factor_dtype_coherent(group_name, dtype):
    """Test that each SVD factor declares the dtype its blocks actually hold."""
    T = _matrix_for(group_name, dtype, seed=32)
    U, S, Vh = decomp(T, axes=0, mode="SVD")

    for factor in (U, S, Vh):
        assert_dtype_coherent(factor)


@pytest.mark.parametrize("group_name", _GROUP_NAMES)
@pytest.mark.parametrize("mode", ["UR", "LV", "QR"])
def test_decomp_two_factor_modes_reconstruct_across_groups(group_name, mode):
    """Test that the two-factor modes reconstruct the input for every group."""
    T = _matrix_for(group_name, torch.float64, seed=33)
    first, second = decomp(T, axes=0, mode=mode)
    reconstructed = contract(first, second)

    tag_to_position = {tag: i for i, tag in enumerate(reconstructed.itags)}
    reconstructed.permute([tag_to_position[tag] for tag in T.itags], in_place=True)

    _assert_reconstructed(T, reconstructed, 1e-9, f"{group_name} {mode} reconstruction")


@pytest.mark.parametrize("group_name", _GROUP_NAMES)
@pytest.mark.parametrize("mode", ["UR", "LV", "QR"])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_decomp_two_factor_modes_stay_dtype_coherent_when_complex(group_name, mode, dtype):
    """Test that the two-factor modes keep complex factors coherent and reconstructing.

    SVD mode once returned an `S` that declared a complex dtype while holding
    real singular values, which made the reconstruction contraction fail. UR,
    LV, and QR build their factors from the same singular values, so they are
    checked against both halves of that failure.
    """
    T = _matrix_for(group_name, dtype, seed=34)
    first, second = decomp(T, axes=0, mode=mode)

    for factor in (first, second):
        assert_dtype_coherent(factor)

    reconstructed = contract(first, second)
    tag_to_position = {tag: i for i, tag in enumerate(reconstructed.itags)}
    reconstructed.permute([tag_to_position[tag] for tag in T.itags], in_place=True)

    tol = _reconstruction_tolerance(dtype)
    _assert_reconstructed(T, reconstructed, tol,
                          f"{group_name} {mode} reconstruction in {dtype}")
