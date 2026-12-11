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


"""Tests for tensor contraction operations: contract and trace."""

import math
import torch
import pytest

from nicole import Direction, Tensor, contract, identity, trace, permute, Index, Sector
from nicole import U1Group, Z2Group, SU2Group, ProductGroup
from ..utils import (
    assert_charge_neutral, assert_blocks_equal, assert_data_weights_equal,
    assert_physical_tensors_equal, populate_random_weights,
)


# Basic contraction tests

def test_contract_two_tensors_manual_pairs():
    """Test two-tensor contraction with manual pairs matches block-wise computation."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2), Sector(-1, 2)))
    idx_b_left = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    idx_b_right = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    idx_c = Index(Direction.IN, group, sectors=(Sector(0, 3), Sector(1, 2), Sector(2, 2)))

    A = Tensor.random([idx_a, idx_b_left], seed=20, itags=["a", "b"])
    B = Tensor.random([idx_b_right, idx_c], seed=21, itags=["b", "c"])

    result = contract(A, B, axes=(1, 0))
    assert_charge_neutral(result)

    # Manual blockwise contraction
    manual = {}
    for (qa, qb_left), block_a in A.data.items():
        for (qb_right, qc), block_b in B.data.items():
            if idx_b_left.group.equal(qb_left, qb_right):
                out_key = (qa, qc)
                contracted = torch.tensordot(block_a, block_b, dims=([1], [0]))
                manual[out_key] = manual.get(out_key, 0) + contracted

    assert set(result.data.keys()) == set(manual.keys())
    for key in manual:
        assert torch.allclose(result.data[key], manual[key], rtol=1e-10, atol=1e-12)


def test_contract_automatic_detection():
    """Test automatic contraction pair detection."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    idx_b_out = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(2, 1)))
    idx_c_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(-1, 1)))

    idx_c_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(-1, 1)))
    idx_b_in = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(2, 1)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 2)))

    A = Tensor.random([idx_a, idx_b_out, idx_c_out], seed=101, itags=["a", "b", "c"])
    B = Tensor.random([idx_c_in, idx_b_in, idx_d], seed=102, itags=["c", "b", "d"])

    # Automatic detection will find matching itags with opposite directions
    result = contract(A, B)
    assert list(result.itags) == ["a", "d"]
    assert_charge_neutral(result)

    manual = {}
    for (qa, qb, qc), block_a in A.data.items():
        for (qc2, qb2, qd), block_b in B.data.items():
            if group.equal(qb, qb2) and group.equal(qc, qc2):
                out_key = (qa, qd)
                contracted = torch.tensordot(block_a, block_b, dims=([1, 2], [1, 0]))
                manual[out_key] = manual.get(out_key, 0) + contracted

    assert set(result.data.keys()) == set(manual)
    for key in manual:
        assert torch.allclose(result.data[key], manual[key], rtol=1e-10, atol=1e-12)


def test_contract_high_order_two_pairs():
    """Test high-order tensor contraction with two index pairs - manual verification."""
    group = U1Group()
    # A: 4 indices (a, b, c, d) - contract b and d with B
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2), Sector(-1, 2)))
    idx_b_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    idx_c = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx_d_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 2)))
    
    # B: 4 indices (d, e, b, f) - contract d and b with A
    idx_d_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 2)))
    idx_e = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    idx_b_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    idx_f = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2)))
    
    A = Tensor.random([idx_a, idx_b_out, idx_c, idx_d_out], seed=1001, itags=["a", "b", "c", "d"])
    B = Tensor.random([idx_d_in, idx_e, idx_b_in, idx_f], seed=1002, itags=["d", "e", "b", "f"])
    
    # Automatic detection should contract b and d
    result = contract(A, B)
    assert set(result.itags) == {"a", "c", "e", "f"}
    assert_charge_neutral(result)
    
    # Manual block-wise computation
    manual = {}
    for (qa, qb, qc, qd), block_a in A.data.items():
        for (qd2, qe, qb2, qf), block_b in B.data.items():
            # Check if charges match for contraction
            if group.equal(qb, qb2) and group.equal(qd, qd2):
                out_key = (qa, qc, qe, qf)
                # A: (a, b, c, d), B: (d, e, b, f)
                # Contract: b (axis 1 of A) with b (axis 2 of B)
                #           d (axis 3 of A) with d (axis 0 of B)
                # Result order: (a, c, e, f)
                contracted = torch.einsum('abcd,debf->acef', block_a, block_b)
                
                if out_key not in manual:
                    manual[out_key] = contracted
                else:
                    manual[out_key] = manual[out_key] + contracted
    
    # Verify results match
    assert set(result.data.keys()) == set(manual.keys()), \
        f"Block keys mismatch: result has {set(result.data.keys())}, manual has {set(manual.keys())}"
    for key in manual:
        assert torch.allclose(result.data[key], manual[key], rtol=1e-10, atol=1e-12)


def test_contract_high_order_three_pairs():
    """Test high-order tensor contraction with three index pairs - manual verification."""
    group = U1Group()
    # A: 5 indices (a, b, c, d, e) - contract b, c, e with B
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2)))
    idx_b_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    idx_c_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    idx_e_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(2, 2)))
    
    # B: 5 indices (e, f, c, b, g) - contract e, c, b with A
    idx_e_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(2, 2)))
    idx_f = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2), Sector(-1, 2)))
    idx_c_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx_b_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    idx_g = Index(Direction.IN, group, sectors=(Sector(0, 3), Sector(1, 2)))
    
    A = Tensor.random([idx_a, idx_b_out, idx_c_out, idx_d, idx_e_out], seed=2001, itags=["a", "b", "c", "d", "e"])
    B = Tensor.random([idx_e_in, idx_f, idx_c_in, idx_b_in, idx_g], seed=2002, itags=["e", "f", "c", "b", "g"])
    
    # Contract b, c, e
    result = contract(A, B)
    assert set(result.itags) == {"a", "d", "f", "g"}
    assert_charge_neutral(result)
    
    # Manual block-wise computation
    manual = {}
    for (qa, qb, qc, qd, qe), block_a in A.data.items():
        for (qe2, qf, qc2, qb2, qg), block_b in B.data.items():
            # Check if charges match for contraction
            if group.equal(qb, qb2) and group.equal(qc, qc2) and group.equal(qe, qe2):
                out_key = (qa, qd, qf, qg)
                # A: (a, b, c, d, e), B: (e, f, c, b, g)
                # Contract: b (axis 1 of A) with b (axis 3 of B)
                #           c (axis 2 of A) with c (axis 2 of B)
                #           e (axis 4 of A) with e (axis 0 of B)
                # Result order: (a, d, f, g)
                contracted = torch.einsum('abcde,efcbg->adfg', block_a, block_b)
                
                if out_key not in manual:
                    manual[out_key] = contracted
                else:
                    manual[out_key] = manual[out_key] + contracted
    
    # Verify results match
    assert set(result.data.keys()) == set(manual.keys()), \
        f"Block keys mismatch: result has {set(result.data.keys())}, manual has {set(manual.keys())}"
    for key in manual:
        assert torch.allclose(result.data[key], manual[key], rtol=1e-10, atol=1e-12)


def test_contract_high_order_asymmetric():
    """Test high-order asymmetric contraction (3-index x 6-index) - manual verification."""
    group = U1Group()
    # A: 3 indices (a, b, c) - contract a and c with B
    idx_a_out = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2), Sector(-1, 2)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 3), Sector(1, 2), Sector(-1, 2)))
    idx_c_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 2)))
    
    # B: 6 indices (c, d, e, a, f, g) - contract c and a with A
    idx_c_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 2)))
    idx_d = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx_e = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    idx_a_in = Index(Direction.IN, group, sectors=(Sector(0, 3), Sector(1, 2), Sector(-1, 2)))
    idx_f = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2)))
    idx_g = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    
    A = Tensor.random([idx_a_out, idx_b, idx_c_out], seed=3001, itags=["a", "b", "c"])
    B = Tensor.random([idx_c_in, idx_d, idx_e, idx_a_in, idx_f, idx_g], seed=3002, itags=["c", "d", "e", "a", "f", "g"])
    
    # Contract a and c
    result = contract(A, B)
    assert set(result.itags) == {"b", "d", "e", "f", "g"}
    assert_charge_neutral(result)
    
    # Manual block-wise computation
    manual = {}
    for (qa, qb, qc), block_a in A.data.items():
        for (qc2, qd, qe, qa2, qf, qg), block_b in B.data.items():
            # Check if charges match for contraction
            if group.equal(qa, qa2) and group.equal(qc, qc2):
                out_key = (qb, qd, qe, qf, qg)
                # A: (a, b, c), B: (c, d, e, a, f, g)
                # Contract: a (axis 0 of A) with a (axis 3 of B)
                #           c (axis 2 of A) with c (axis 0 of B)
                # Result order: (b, d, e, f, g)
                contracted = torch.einsum('abc,cdeafg->bdefg', block_a, block_b)
                
                if out_key not in manual:
                    manual[out_key] = contracted
                else:
                    manual[out_key] = manual[out_key] + contracted
    
    # Verify results match
    assert set(result.data.keys()) == set(manual.keys()), \
        f"Block keys mismatch: result has {set(result.data.keys())}, manual has {set(manual.keys())}"
    for key in manual:
        assert torch.allclose(result.data[key], manual[key], rtol=1e-10, atol=1e-12)


def test_contract_named_vs_positional():
    """Test that named axis automatic detection matches position-based pairs."""
    group = U1Group()
    idx_left = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2), Sector(-1, 2)))
    idx_mid_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 2)))
    idx_right_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-2, 2)))

    idx_mid_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 2)))
    idx_end = Index(Direction.IN, group, sectors=(Sector(0, 3), Sector(1, 2), Sector(2, 2)))

    A = Tensor.random([idx_left, idx_mid_out, idx_right_in], seed=201, itags=["L", "M", "R"])
    B = Tensor.random([idx_right_in.dual(), idx_mid_in, idx_end], seed=202, itags=["R", "M", "E"])

    # Automatic detection
    named = contract(A, B)
    positional = contract(A, B, axes=([2, 1], [0, 1]))

    assert list(named.itags) == list(positional.itags)
    assert_blocks_equal(named, positional)


def test_contract_with_perm():
    """Test contraction with permutation parameter."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_b_out = Index(Direction.OUT, group, sectors=(Sector(0, 1),))
    idx_b_in = Index(Direction.IN, group, sectors=(Sector(0, 1),))
    idx_c = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx_a, idx_b_out], seed=1, itags=["a", "b"])
    B = Tensor.random([idx_b_in, idx_c], seed=2, itags=["b", "c"])
    
    result = contract(A, B, axes=(1, 0), perm=[1, 0])
    
    assert list(result.itags) == ["c", "a"]


# Associativity and composition tests

def test_contract_three_tensor_associativity():
    """Test that tensor contraction is associative."""
    group = U1Group()
    idx_x = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2), Sector(-1, 2)))
    idx_y_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    idx_y_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    idx_z_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 2)))
    idx_z_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 2)))
    idx_w = Index(Direction.IN, group, sectors=(Sector(0, 3), Sector(1, 2), Sector(2, 2)))

    A = Tensor.random([idx_x, idx_y_out], seed=301, itags=["X", "Y"])
    B = Tensor.random([idx_y_in, idx_z_out], seed=302, itags=["Y", "Z"])
    C = Tensor.random([idx_z_in, idx_w], seed=303, itags=["Z", "W"])

    # Automatic detection
    left = contract(contract(A, B), C)
    right = contract(A, contract(B, C))

    assert list(left.itags) == list(right.itags)
    assert_blocks_equal(left, right)


def test_contract_with_identity():
    """Test that contracting with identity matches direct contraction."""
    group = U1Group()
    idx_left = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2), Sector(-1, 2)))
    idx_mid_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    idx_mid_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    idx_right = Index(Direction.IN, group, sectors=(Sector(0, 3), Sector(1, 2), Sector(2, 2)))

    A = Tensor.random([idx_left, idx_mid_in], seed=401, itags=["L", "M"])
    B = Tensor.random([idx_mid_out, idx_right], seed=402, itags=["M", "R"])

    # Use matching itags for the identity
    I = identity(idx_mid_out, itags=("M", "M"))
    step = contract(A, I)
    bridge = contract(step, B)

    direct = contract(A, B)

    assert list(bridge.itags) == list(direct.itags)
    assert_blocks_equal(bridge, direct)


def test_contract_after_permuting():
    """Test contraction after permuting axes."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    idx_b = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(2, 1)))
    idx_c = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(2, 1)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 2),))

    A = Tensor.random([idx_a, idx_b], seed=801, itags=["a", "b"])
    B = Tensor.random([idx_c, idx_d], seed=802, itags=["b", "d"])  # Use "b" instead of "c"

    # permute B so matching axis moves
    permuted_B = permute(B, [1, 0])
    res1 = contract(A, B)  # Automatic detection
    res2 = contract(A, permuted_B)  # Automatic detection

    assert list(res1.itags) == list(res2.itags)
    assert_blocks_equal(res1, res2)


# Edge cases and error handling

def test_contract_empty_result_mismatched_dimensions():
    """Test contraction with mismatched dimensions gives empty result."""
    group = U1Group()
    idx_left = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_mid_out = Index(Direction.OUT, group, sectors=(Sector(0, 3),))
    idx_mid_in_bad = Index(Direction.IN, group, sectors=(Sector(0, 4),))
    idx_right = Index(Direction.IN, group, sectors=(Sector(0, 2),))

    A = Tensor.random([idx_left, idx_mid_out], seed=501, itags=["L", "M"])
    B_bad = Tensor.random([idx_mid_in_bad, idx_right], seed=503, itags=["M", "R"])

    # Automatic detection for bad dimensions (will have empty result)
    result_bad = contract(A, B_bad)
    assert result_bad.data == {}


def test_contract_empty_result_no_matching_charge():
    """Test contraction with no matching charges gives empty result."""
    group = U1Group()
    idx_left = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_mid_out = Index(Direction.OUT, group, sectors=(Sector(1, 1),))
    idx_mid_in = Index(Direction.IN, group, sectors=(Sector(0, 1),))
    idx_right = Index(Direction.IN, group, sectors=(Sector(0, 2),))

    A = Tensor.random([idx_left, idx_mid_out], seed=701, itags=["L", "M"])
    B = Tensor.random([idx_mid_in, idx_right], seed=702, itags=["M", "R"])

    # Automatic detection
    result = contract(A, B)
    assert result.data == {}


def test_contract_no_pairs_raises():
    """Test that contract without valid pairs raises error."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx, idx.flip()], seed=1, itags=["a", "c"])
    B = Tensor.random([idx, idx.flip()], seed=2, itags=["b", "d"])
    
    with pytest.raises(ValueError, match="No valid contraction pairs"):
        contract(A, B)


def test_contract_ambiguous_automatic_raises():
    """Test that ambiguous automatic contraction raises error."""
    group = U1Group()
    idx_out = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_in = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    # Both indices have same itag and opposite directions - should be fine with 1:1
    A = Tensor.random([idx_out, idx_in], seed=1, itags=["x", "y"])
    B = Tensor.random([idx_out, idx_out.flip()], seed=2, itags=["y", "z"])
    
    # This should work fine (1 match per index)
    result = contract(A, B)
    assert result is not None


def test_contract_large_block_shapes():
    """Test contraction with large block shapes."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 4), Sector(1, 3), Sector(-1, 3)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 4), Sector(1, 3), Sector(-1, 3)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2), Sector(-1, 2)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 3), Sector(1, 2), Sector(-1, 2)))

    A = Tensor.random([idx_a, idx_b], seed=901, itags=["a", "b"])
    B = Tensor.random([idx_b.dual(), idx_c, idx_d], seed=902, itags=["b", "c", "d"])

    # Automatic detection
    result = contract(A, B)
    assert result.itags[0] == "a"
    assert result.itags[1] == "c"
    assert result.itags[2] == "d"
    assert_charge_neutral(result)


def test_contract_rejects_axes_of_wrong_length():
    """Test that contract rejects an axes tuple that is not a pair."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    T = Tensor.random([idx, idx.flip()], itags=["a", "b"], seed=11)

    with pytest.raises(ValueError, match="axes must be a tuple of length 2"):
        contract(T, T, axes=(0,))


def test_contract_rejects_unequal_axes_sequences():
    """Test that contract rejects axes sequences of differing length."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    T = Tensor.random([idx, idx.flip()], itags=["a", "b"], seed=11)

    with pytest.raises(ValueError, match="axes sequences must have same length"):
        contract(T, T, axes=([0, 1], [0]))


@pytest.mark.parametrize("axes, side", [((5, 0), "A"), ((0, 5), "B")])
def test_contract_rejects_out_of_range_axis(axes, side):
    """Test that contract rejects an axis outside the index range of either operand."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    T = Tensor.random([idx, idx.flip()], itags=["a", "b"], seed=11)

    with pytest.raises(ValueError, match=f"out of range for tensor {side}"):
        contract(T, T, axes=axes)


def test_contract_rejects_mismatched_itags():
    """Test that contract rejects a manual pair whose itags differ."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    A = Tensor.random([idx, idx.flip()], itags=["a", "b"], seed=1)
    B = Tensor.random([idx, idx.flip()], itags=["c", "d"], seed=2)

    with pytest.raises(ValueError, match="mismatched itags"):
        contract(A, B, axes=(1, 0))


def test_contract_rejects_same_direction_pair():
    """Test that contract rejects a manual pair whose indices point the same way."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    A = Tensor.random([idx, idx.flip()], itags=["a", "b"], seed=1)
    B = Tensor.random([idx, idx.flip()], itags=["a", "b"], seed=2)

    with pytest.raises(ValueError, match="has same direction"):
        contract(A, B, axes=(0, 0))


def test_contract_rejects_mismatched_groups():
    """Test that contract rejects a pair of indices carrying different symmetry groups."""
    u1_idx = Index(Direction.IN, U1Group(), sectors=(Sector(0, 2),))
    z2_idx = Index(Direction.OUT, Z2Group(), sectors=(Sector(0, 2),))
    A = Tensor.random([u1_idx, u1_idx.flip()], itags=["a", "b"], seed=1)
    B = Tensor.random([z2_idx, z2_idx.flip()], itags=["a", "b"], seed=2)

    with pytest.raises(ValueError, match="matching groups on paired indices"):
        contract(A, B, axes=(0, 0))


def test_contract_rejects_ambiguous_pairing_from_a():
    """Test that automatic contraction fails when one A index matches two B indices."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    A = Tensor.random([idx, idx], itags=["x", "y"], seed=1)
    B = Tensor.random([idx.flip(), idx.flip()], itags=["x", "x"], seed=2)

    with pytest.raises(ValueError, match="index 0 \\(itag 'x'\\) in tensor A"):
        contract(A, B)


def test_contract_rejects_ambiguous_pairing_from_b():
    """Test that automatic contraction fails when one B index matches two A indices."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    A = Tensor.random([idx, idx], itags=["x", "x"], seed=1)
    B = Tensor.random([idx.flip(), idx.flip()], itags=["x", "y"], seed=2)

    with pytest.raises(ValueError, match="index 0 \\(itag 'x'\\) in tensor B"):
        contract(A, B)


def test_contract_rejects_excl_of_wrong_length():
    """Test that contract rejects an excl argument that is not a pair of sequences."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    T = Tensor.random([idx, idx.flip()], itags=["a", "b"], seed=11)

    with pytest.raises(ValueError, match="excl must be a tuple of two sequences"):
        contract(T, T, excl=((0,),))


# Tests for excl parameter

def test_contract_excl_exclude_from_A():
    """Test excl parameter excluding axes from tensor A only."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    idx_b_out = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(2, 1)))
    idx_c_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(-1, 1)))
    
    idx_b_in = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(2, 1)))
    idx_c_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(-1, 1)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 2)))
    
    A = Tensor.random([idx_a, idx_b_out, idx_c_out], seed=301, itags=["a", "b", "c"])
    B = Tensor.random([idx_b_in, idx_c_in, idx_d], seed=302, itags=["b", "c", "d"])
    
    # Exclude A's axis 2 ("c"), so only "b" should be contracted
    result = contract(A, B, excl=((2,), ()))
    
    # Result should have: a, c (from A), c, d (from B) - "c" appears twice
    assert list(result.itags) == ["a", "c", "c", "d"]
    assert_charge_neutral(result)
    
    # Verify equivalence with manual axes
    manual_result = contract(A, B, axes=(1, 0))
    assert result.itags == manual_result.itags
    assert_blocks_equal(result, manual_result)


def test_contract_excl_exclude_from_B():
    """Test excl parameter excluding axes from tensor B only."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    idx_b_out = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(2, 1)))
    idx_c_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(-1, 1)))
    
    idx_b_in = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(2, 1)))
    idx_c_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(-1, 1)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 2)))
    
    A = Tensor.random([idx_a, idx_b_out, idx_c_out], seed=303, itags=["a", "b", "c"])
    B = Tensor.random([idx_b_in, idx_c_in, idx_d], seed=304, itags=["b", "c", "d"])
    
    # Exclude B's axis 1 ("c"), so only "b" should be contracted
    result = contract(A, B, excl=((), (1,)))
    
    # Result should have: a, c (from A), c, d (from B) - "c" appears twice
    assert list(result.itags) == ["a", "c", "c", "d"]
    assert_charge_neutral(result)
    
    # Verify equivalence with manual axes
    manual_result = contract(A, B, axes=(1, 0))
    assert result.itags == manual_result.itags
    assert_blocks_equal(result, manual_result)


def test_contract_excl_exclude_from_both():
    """Test excl parameter excluding axes from both tensors."""
    group = U1Group()
    # Create tensors with 3 matching pairs: a, b, c
    idx_a_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    idx_b_out = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(2, 1)))
    idx_c_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(-1, 1)))
    
    idx_a_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 1)))
    idx_b_in = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(2, 1)))
    idx_c_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(-1, 1)))
    
    A = Tensor.random([idx_a_out, idx_b_out, idx_c_out], seed=305, itags=["a", "b", "c"])
    B = Tensor.random([idx_a_in, idx_b_in, idx_c_in], seed=306, itags=["a", "b", "c"])
    
    # Exclude A's axis 0 ("a") and B's axis 2 ("c"), so only "b" will contract
    result = contract(A, B, excl=((0,), (2,)))
    
    # Result should have: a (from A), c (from A), a (from B), c (from B)
    # Order: ["a", "c", "a", "c"] - only b contracted
    assert list(result.itags) == ["a", "c", "a", "c"]
    assert_charge_neutral(result)
    
    # Verify equivalence with manual axes
    manual_result = contract(A, B, axes=(1, 1))
    assert result.itags == manual_result.itags


def test_contract_excl_empty_exclusion():
    """Test that empty exclusion is equivalent to automatic mode."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    idx_b_out = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(2, 1)))
    idx_b_in = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(2, 1)))
    idx_c = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(-1, 1)))
    
    A = Tensor.random([idx_a, idx_b_out], seed=307, itags=["a", "b"])
    B = Tensor.random([idx_b_in, idx_c], seed=308, itags=["b", "c"])
    
    # Empty exclusion should match automatic mode
    result_excl = contract(A, B, excl=((), ()))
    result_auto = contract(A, B)
    
    assert result_excl.itags == result_auto.itags
    assert_blocks_equal(result_excl, result_auto)


def test_contract_excl_single_contraction():
    """Test excl parameter leaving only one contraction pair."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    idx_b_out = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(2, 1)))
    idx_c_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(-1, 1)))
    
    idx_b_in = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(2, 1)))
    idx_c_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(-1, 1)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 2)))
    
    A = Tensor.random([idx_a, idx_b_out, idx_c_out], seed=309, itags=["a", "b", "c"])
    B = Tensor.random([idx_b_in, idx_c_in, idx_d], seed=310, itags=["b", "c", "d"])
    
    # Exclude A's axis 2 and B's axis 1, leaving only b-b contraction
    result = contract(A, B, excl=((2,), (1,)))
    
    # Result should have: a, c (from A), c, d (from B)
    assert set(result.itags) == {"a", "c", "d"}
    # Note: "c" appears from A only since we excluded B's "c" axis
    
    # Verify equivalence with manual axes
    manual_result = contract(A, B, axes=(1, 0))
    assert sorted(result.itags) == sorted(manual_result.itags)


def test_contract_axes_single_pair_concise_syntax():
    """Test axes parameter with concise (int, int) syntax for single pair."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2)))
    idx_b_left = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx_b_right = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx_c = Index(Direction.IN, group, sectors=(Sector(0, 3), Sector(1, 2)))

    A = Tensor.random([idx_a, idx_b_left], seed=20, itags=["a", "b"])
    B = Tensor.random([idx_b_right, idx_c], seed=21, itags=["b", "c"])

    # Test concise syntax: axes=(1, 0)
    result_concise = contract(A, B, axes=(1, 0))
    assert list(result_concise.itags) == ["a", "c"]
    assert_charge_neutral(result_concise)
    
    # Test verbose syntax: axes=(1, 0)
    result_verbose = contract(A, B, axes=(1, 0))
    assert list(result_verbose.itags) == ["a", "c"]
    
    # Both should give same result
    assert result_concise.itags == result_verbose.itags
    assert_blocks_equal(result_concise, result_verbose)


def test_contract_axes_concise_with_permutation():
    """Test concise axes syntax with permutation."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_b_out = Index(Direction.OUT, group, sectors=(Sector(0, 1),))
    idx_b_in = Index(Direction.IN, group, sectors=(Sector(0, 1),))
    idx_c = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx_a, idx_b_out], seed=1, itags=["a", "b"])
    B = Tensor.random([idx_b_in, idx_c], seed=2, itags=["b", "c"])
    
    result = contract(A, B, axes=(1, 0), perm=[1, 0])
    
    assert list(result.itags) == ["c", "a"]


def test_contract_axes_excl_mutually_exclusive():
    """Test that specifying both axes and excl raises an error."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_b_out = Index(Direction.OUT, group, sectors=(Sector(0, 1),))
    idx_b_in = Index(Direction.IN, group, sectors=(Sector(0, 1),))
    idx_c = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx_a, idx_b_out], seed=311, itags=["a", "b"])
    B = Tensor.random([idx_b_in, idx_c], seed=312, itags=["b", "c"])
    
    # Should raise ValueError when both axes and excl are specified
    with pytest.raises(ValueError, match="Cannot specify both 'axes' and 'excl'"):
        contract(A, B, axes=(1, 0), excl=((0,), ()))


def test_contract_excl_no_valid_pairs():
    """Test that excluding all potential pairs raises an error."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_b_out = Index(Direction.OUT, group, sectors=(Sector(0, 1),))
    idx_b_in = Index(Direction.IN, group, sectors=(Sector(0, 1),))
    idx_c = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx_a, idx_b_out], seed=313, itags=["a", "b"])
    B = Tensor.random([idx_b_in, idx_c], seed=314, itags=["b", "c"])
    
    # Exclude the only matching pair
    with pytest.raises(ValueError, match="No valid contraction pairs found"):
        contract(A, B, excl=((1,), ()))


def test_contract_excl_with_permutation():
    """Test excl parameter with permutation."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_b_out = Index(Direction.OUT, group, sectors=(Sector(0, 1),))
    idx_c_out = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    idx_b_in = Index(Direction.IN, group, sectors=(Sector(0, 1),))
    idx_c_in = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1),))
    
    A = Tensor.random([idx_a, idx_b_out, idx_c_out], seed=315, itags=["a", "b", "c"])
    B = Tensor.random([idx_b_in, idx_c_in, idx_d], seed=316, itags=["b", "c", "d"])
    
    # Exclude A's axis 1 ("b"), so only "c" gets contracted, then permute result
    result = contract(A, B, excl=((1,), ()), perm=[1, 0, 2, 3])
    
    # Result before perm: ["a", "b", "b", "d"], after perm (swap first two): ["b", "a", "b", "d"]
    assert list(result.itags) == ["b", "a", "b", "d"]
    assert_charge_neutral(result)


# ProductGroup integration tests for contraction

def test_contract_product_group():
    """Test contracting two tensors with ProductGroup."""
    group = ProductGroup([U1Group(), U1Group()])
    
    # A: OUT, OUT with charges
    left_a = Index(Direction.OUT, group, sectors=(
        Sector((0, 0), 2),
        Sector((1, 0), 1),
    ))
    right_a = Index(Direction.OUT, group, sectors=(
        Sector((0, 0), 1),
        Sector((0, 1), 2),
    ))
    
    # B: IN, OUT with charges (contract first index with A's second)
    left_b = Index(Direction.IN, group, sectors=(
        Sector((0, 0), 1),
        Sector((0, 1), 2),
    ))
    right_b = Index(Direction.OUT, group, sectors=(
        Sector((0, 0), 3),
        Sector((1, 0), 1),
    ))
    
    A = Tensor.random([left_a, right_a], seed=42, itags=["a", "mid"])
    B = Tensor.random([left_b, right_b], seed=43, itags=["mid", "b"])
    
    # Contract automatically on matching "mid" tag
    C = contract(A, B)
    
    assert len(C.indices) == 2
    assert C.itags == ("a", "b")
    assert_charge_neutral(C)


def test_contract_product_group_manual_pairs():
    """Test manual contraction with ProductGroup."""
    group = ProductGroup([U1Group(), U1Group()])
    
    left = Index(Direction.OUT, group, sectors=(Sector((0, 0), 2), Sector((1, -1), 1)))
    right = Index(Direction.IN, group, sectors=(Sector((0, 0), 2), Sector((1, -1), 1)))
    
    A = Tensor.random([left, left.dual()], seed=10, itags=["x", "y"])
    B = Tensor.random([right, right.dual()], seed=11, itags=["x", "z"])
    
    # Contract using manual axes
    C = contract(A, B, axes=(0, 0))
    
    assert len(C.indices) == 2  # y and z remain
    assert C.itags == ("y", "z")
    assert_charge_neutral(C)


def test_contract_produces_scalar():
    """Test that full contraction produces a scalar."""
    group = U1Group()
    idx_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    idx_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 1)))
    
    A = Tensor.random([idx_out, idx_in], seed=1, itags=["a", "b"])
    B = Tensor.random([idx_in.flip(), idx_out.flip()], seed=2, itags=["b", "a"])
    
    # Contract all indices automatically (matching itags with opposite directions)
    scalar = contract(A, B)
    
    assert scalar.is_scalar()
    assert len(scalar.indices) == 0
    assert len(scalar.itags) == 0
    assert () in scalar.data


def test_scalar_result_operations():
    """Test operations on scalar results from contractions."""
    group = U1Group()
    idx_out = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_in = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx_out, idx_in], seed=10, itags=["a", "b"])
    B = Tensor.random([idx_in.flip(), idx_out.flip()], seed=20, itags=["b", "a"])
    
    # Get two scalars from contractions
    s1 = contract(A, B)
    s2 = contract(B, A)
    
    # Operations on scalar results
    s_sum = s1 + s2
    assert s_sum.is_scalar()
    
    s_diff = s1 - s2
    assert s_diff.is_scalar()
    
    s_scaled = s1 * 2.0
    assert s_scaled.is_scalar()


# SU(2) contraction tests

def test_contract_su2_basic_2nd_order():
    """Test basic SU(2) contraction with 2nd order tensors (basic CG)."""
    group = SU2Group()
    
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    
    A = Tensor.random([idx_a, idx_b], seed=100, itags=["a", "b"])
    B = Tensor.random([idx_b.flip(), idx_c], seed=101, itags=["b", "c"])
    populate_random_weights(A, seed=102)
    populate_random_weights(B, seed=103)
    
    # A(a*, b) ⊗ B(b*, c*) → C(a*, c*) via basic CG coefficients
    C = contract(A, B, axes=(1, 0))
    
    assert C.intw is not None, "Result should have intw dictionary for SU(2)"
    assert len(C.indices) == 2
    assert list(C.itags) == ["a", "c"]
    assert_charge_neutral(C)
    
    # Each block has trailing OM dimension for fusion components
    for key, block in C.data.items():
        assert block.ndim == 3, f"Block should be 3D with OM dimension, got {block.ndim}D"
        assert key in C.intw, "Every block should have a corresponding Bridge"
        bridge = C.intw[key]
        assert bridge.num_components == block.shape[-1], "Number of components should match"


def test_contract_su2_basic_3rd_order():
    """Test basic SU(2) contraction with 3rd order tensors (basic CG)."""
    group = SU2Group()
    
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 2)))
    
    A = Tensor.random([idx_a, idx_b, idx_c], seed=110, itags=["a", "b", "c"])
    B = Tensor.random([idx_b.flip(), idx_d, idx_c.flip()], seed=111, itags=["b", "d", "c"])
    populate_random_weights(A, seed=112)
    populate_random_weights(B, seed=113)
    
    # A(a*, b, c*) ⊗ B(b*, d, c) → C(a*, d) via double contraction
    C = contract(A, B, axes=([1, 2], [0, 2]))
    
    assert C.intw is not None, "Result should have intw dictionary for SU(2)"
    assert len(C.indices) == 2
    assert list(C.itags) == ["a", "d"]
    assert_charge_neutral(C)
    
    for key, block in C.data.items():
        assert block.ndim == 3, f"Block should be 3D with OM dimension"
        assert key in C.intw, "Every block should have a corresponding Bridge"
        bridge = C.intw[key]
        assert bridge.num_components == block.shape[-1], "Number of components should match"


def test_contract_su2_basic_5th_order():
    """Test basic SU(2) contraction with 5th order tensors (high-order CG)."""
    group = SU2Group()
    
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_e = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_f = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_g = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    
    A = Tensor.random([idx_a, idx_b, idx_c, idx_d, idx_e], seed=120, itags=["a", "b", "c", "d", "e"])
    B = Tensor.random([idx_b.flip(), idx_f, idx_c.flip()], seed=121, itags=["b", "f", "c"])
    populate_random_weights(A, seed=122)
    populate_random_weights(B, seed=123)
    
    # Contract two pairs: A's (b,c) with B's (b,c)
    C = contract(A, B, axes=([1, 2], [0, 2]))
    
    # Verify result structure
    assert C.intw is not None, "Result should have intw dictionary for SU(2)"
    assert len(C.indices) == 4
    assert list(C.itags) == ["a", "d", "e", "f"]
    assert_charge_neutral(C)
    
    # Check blocks have correct shape for high-order tensor
    for key, block in C.data.items():
        assert block.ndim == 5, f"Block should be 5D (4 physical + 1 OM dimension)"
        assert key in C.intw, "Every block should have a corresponding Bridge"
        bridge = C.intw[key]
        assert bridge.num_components == block.shape[-1], "Number of components should match"


def test_contract_su2_with_identity_2nd_order():
    """Test contracting 2nd order SU(2) tensor with identity (basic CG)."""
    group = SU2Group()
    
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    A = Tensor.random([idx_a, idx_b], seed=200, itags=["a", "b"])
    populate_random_weights(A, seed=201)
    
    # I(a, c*) acts as a relabeling operator: a → c
    I = identity(idx_a.flip(), itags=["a", "c"])
    
    # A(a*, b) ⊗ I(a, c*) → result(b, c*) with ||result|| = ||A||
    result = contract(A, I)
    
    assert len(result.indices) == 2
    assert list(result.itags) == ["b", "c"]
    assert result.intw is not None
    assert_charge_neutral(result)
    
    norm_result = result.norm()
    norm_A = A.norm()
    assert math.isclose(norm_result, norm_A, rel_tol=1e-10, abs_tol=1e-12), \
        f"Norm should be preserved: {norm_result} vs {norm_A}"


def test_contract_su2_with_identity_3rd_order():
    """Test contracting 3rd order SU(2) tensor with identity (basic CG)."""
    group = SU2Group()
    
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    
    A = Tensor.random([idx_a, idx_b, idx_c], seed=210, itags=["a", "b", "c"])
    populate_random_weights(A, seed=211)
    
    # I(a, a2*) relabels index a to a2
    I = identity(idx_a.flip(), itags=["a", "a2"])
    
    # A(a*, b, c*) ⊗ I(a, a2*) → result(b, c*, a2*) with ||result|| = ||A||
    result = contract(A, I)
    
    assert len(result.indices) == 3
    assert list(result.itags) == ["b", "c", "a2"]
    assert result.intw is not None
    assert_charge_neutral(result)
    
    norm_result = result.norm()
    norm_A = A.norm()
    assert math.isclose(norm_result, norm_A, rel_tol=1e-10, abs_tol=1e-12), \
        f"Norm should be preserved: {norm_result} vs {norm_A}"


def test_contract_su2_with_identity_5th_order():
    """Test contracting 5th order SU(2) tensor with identity (high-order CG)."""
    group = SU2Group()
    
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_e = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    A = Tensor.random([idx_a, idx_b, idx_c, idx_d, idx_e], seed=220, itags=["a", "b", "c", "d", "e"])
    populate_random_weights(A, seed=221)
    
    # I(a, a2*) relabels index a to a2
    I = identity(idx_a.flip(), itags=["a", "a2"])
    
    # A(a*, b, c*, d, e*) ⊗ I(a, a2*) → result(b, c*, d, e*, a2*) with ||result|| = ||A||
    result = contract(A, I)
    
    assert len(result.indices) == 5
    assert list(result.itags) == ["b", "c", "d", "e", "a2"]
    assert result.intw is not None
    assert_charge_neutral(result)
    
    norm_result = result.norm()
    norm_A = A.norm()
    assert math.isclose(norm_result, norm_A, rel_tol=1e-10, abs_tol=1e-12), \
        f"Norm should be preserved: {norm_result} vs {norm_A}"


def test_contract_su2_multiple_sectors_2nd_order():
    """Test SU(2) contraction with multiple sectors in 2nd order tensors (basic CG)."""
    group = SU2Group()
    
    # Index a has 3 sectors (j=0,1,2), b has 2 sectors (j=0,1)
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3), Sector(2, 4)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    
    A = Tensor.random([idx_a, idx_b], seed=300, itags=["a", "b"])
    B = Tensor.random([idx_b.flip(), idx_c], seed=301, itags=["b", "c"])
    populate_random_weights(A, seed=302)
    populate_random_weights(B, seed=303)
    
    # A(a*, b) ⊗ B(b*, c*) → C(a*, c*) with multiple fusion channels
    C = contract(A, B, axes=(1, 0))
    
    assert C.intw is not None
    assert_charge_neutral(C)
    
    for key, block in C.data.items():
        assert block.ndim == 3, "Block should be 3D"
        bridge = C.intw[key]
        assert bridge.num_components == block.shape[-1]
        assert bridge.num_components > 0
        assert bridge.om_dimension > 0


def test_contract_su2_multiple_sectors_3rd_order():
    """Test SU(2) contraction with multiple sectors in 3rd order tensors (basic CG)."""
    group = SU2Group()
    
    # Index a has 3 sectors, testing multiple fusion channels
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3), Sector(2, 4)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 2)))
    
    A = Tensor.random([idx_a, idx_b, idx_c], seed=310, itags=["a", "b", "c"])
    B = Tensor.random([idx_b.flip(), idx_d], seed=311, itags=["b", "d"])
    populate_random_weights(A, seed=312)
    populate_random_weights(B, seed=313)
    
    # A(a*, b, c*) ⊗ B(b*, d) → C(a*, c*, d) with rich sector structure
    C = contract(A, B, axes=(1, 0))
    
    assert C.intw is not None
    assert_charge_neutral(C)
    
    for key, block in C.data.items():
        assert block.ndim == 4, "Block should be 4D (3 physical + 1 component)"
        bridge = C.intw[key]
        assert bridge.num_components == block.shape[-1]
        assert bridge.num_components > 0
        assert bridge.om_dimension > 0


def test_contract_su2_multiple_sectors_5th_order():
    """Test SU(2) contraction with multiple sectors in 5th order tensors (high-order CG)."""
    group = SU2Group()
    
    # Rich sector structure: a has 3, d has 3, testing complex fusion trees
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3), Sector(2, 4)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 2), Sector(2, 3)))
    idx_e = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_f = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    
    A = Tensor.random([idx_a, idx_b, idx_c, idx_d, idx_e], seed=320, itags=["a", "b", "c", "d", "e"])
    B = Tensor.random([idx_b.flip(), idx_f], seed=321, itags=["b", "f"])
    populate_random_weights(A, seed=322)
    populate_random_weights(B, seed=323)
    
    # A(a*, b, c*, d, e*) ⊗ B(b*, f) → C(a*, c*, d, e*, f) with high-order fusion
    C = contract(A, B, axes=(1, 0))
    
    assert C.intw is not None
    assert_charge_neutral(C)
    
    for key, block in C.data.items():
        assert block.ndim == 6, "Block should be 6D (5 physical + 1 component)"
        bridge = C.intw[key]
        assert bridge.num_components == block.shape[-1]
        assert bridge.num_components > 0
        assert bridge.om_dimension > 0


def test_contract_su2_charge_conservation():
    """Test that SU(2) contraction respects charge conservation."""
    group = SU2Group()
    
    # Create tensors with specific charges that constrain fusion channels
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(2, 4)))  # j=0, j=2
    idx_b = Index(Direction.IN, group, sectors=(Sector(1, 3),))  # j=1 only
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1),))  # j=0 only
    
    A = Tensor.random([idx_a, idx_b], seed=400, itags=["a", "b"])
    B = Tensor.random([idx_b.flip(), idx_c], seed=401, itags=["b", "c"])
    populate_random_weights(A, seed=402)
    populate_random_weights(B, seed=403)
    
    # A(a*, b) ⊗ B(b*, c*) → C(a*, c*) with angular momentum conservation
    C = contract(A, B, axes=(1, 0))
    
    # Angular momentum conservation: j_a + j_b ≥ j_result and |j_a - j_b| ≤ j_result
    assert_charge_neutral(C)


def test_contract_su2_preserves_dtype():
    """Test that SU(2) contraction preserves dtype correctly."""
    group = SU2Group()
    
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx_a, idx_b], seed=500, dtype=torch.float32, itags=["a", "b"])
    B = Tensor.random([idx_b.flip(), idx_a.flip()], seed=501, dtype=torch.float32, itags=["b", "a"])
    populate_random_weights(A, seed=502)
    populate_random_weights(B, seed=503)
    
    C = contract(A, B)
    
    # Both blocks and weights should maintain float32
    assert C.dtype == torch.float32, "Result should maintain float32 dtype"
    
    for bridge in C.intw.values() if C.intw else []:
        assert bridge.weights.dtype == torch.float32


def test_contract_su2_promotes_dtype():
    """Test that SU(2) contraction promotes dtype when mixing float32 and float64."""
    group = SU2Group()
    
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx_a, idx_b], seed=600, dtype=torch.float32, itags=["a", "b"])
    B = Tensor.random([idx_b.flip(), idx_a.flip()], seed=601, dtype=torch.float64, itags=["b", "a"])
    populate_random_weights(A, seed=602)
    populate_random_weights(B, seed=603)
    
    C = contract(A, B)
    
    assert C.dtype == torch.float64, "Result should be promoted to float64"


def test_contract_su2_product_group():
    """Test SU(2) contraction with ProductGroup (Z2 x SU2)."""
    z2 = Z2Group()
    su2 = SU2Group()
    group = ProductGroup([z2, su2])
    
    # Charges are tuples (z2_charge, su2_spin)
    idx_a = Index(Direction.OUT, group, sectors=(Sector((0, 0), 2), Sector((1, 1), 3)))
    idx_b = Index(Direction.IN, group, sectors=(Sector((0, 0), 2), Sector((1, 1), 3)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector((0, 0), 1), Sector((1, 1), 2)))
    
    A = Tensor.random([idx_a, idx_b], seed=700, itags=["a", "b"])
    B = Tensor.random([idx_b.flip(), idx_c], seed=701, itags=["b", "c"])
    populate_random_weights(A, seed=702)
    populate_random_weights(B, seed=703)
    
    # Contract b: SU(2) in product group should handle intw correctly
    C = contract(A, B, axes=(1, 0))
    
    assert C.intw is not None, "ProductGroup with SU(2) should have intw"
    assert_charge_neutral(C)
    
    for key, block in C.data.items():
        assert block.ndim == 3, "Block should be 3D with OM dimension"
        assert key in C.intw


def test_contract_su2_associativity_2nd_order():
    """Test associativity with 2nd order SU(2) tensors (basic CG): (A⊗B)⊗C = A⊗(B⊗C)."""
    group = SU2Group()
    
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_e = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx_a, idx_b], seed=600, itags=["a", "b"])
    B = Tensor.random([idx_b.flip(), idx_c], seed=601, itags=["b", "c"])
    C = Tensor.random([idx_c.flip(), idx_e], seed=602, itags=["c", "e"])
    populate_random_weights(A, seed=603)
    populate_random_weights(B, seed=604)
    populate_random_weights(C, seed=605)
    
    # Compute (A⊗B)⊗C
    AB = contract(A, B, axes=(1, 0))
    ABC_left = contract(AB, C, axes=(1, 0))
    
    # Compute A⊗(B⊗C)
    BC = contract(B, C, axes=(1, 0))
    ABC_right = contract(A, BC, axes=(1, 0))
    
    # Both association orders should give identical results
    assert list(ABC_left.itags) == list(ABC_right.itags) == ["a", "e"]
    assert_charge_neutral(ABC_left)
    assert_charge_neutral(ABC_right)
    
    assert_physical_tensors_equal(ABC_left, ABC_right)


def test_contract_su2_associativity_3rd_order():
    """Test associativity with 3rd order SU(2) tensors (basic CG): (A⊗B)⊗C = A⊗(B⊗C)."""
    group = SU2Group()
    
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_e = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_f = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx_a, idx_b, idx_c], seed=610, itags=["a", "b", "c"])
    B = Tensor.random([idx_b.flip(), idx_d, idx_e], seed=611, itags=["b", "d", "e"])
    C = Tensor.random([idx_e.flip(), idx_f], seed=612, itags=["e", "f"])
    populate_random_weights(A, seed=613)
    populate_random_weights(B, seed=614)
    populate_random_weights(C, seed=615)
    
    # Compute (A⊗B)⊗C
    AB = contract(A, B, axes=(1, 0))
    ABC_left = contract(AB, C, axes=(3, 0))
    
    # Compute A⊗(B⊗C)
    BC = contract(B, C, axes=(2, 0))
    ABC_right = contract(A, BC, axes=(1, 0))
    
    # Both association orders should give identical results
    assert list(ABC_left.itags) == list(ABC_right.itags) == ["a", "c", "d", "f"]
    assert_charge_neutral(ABC_left)
    assert_charge_neutral(ABC_right)
    
    assert_physical_tensors_equal(ABC_left, ABC_right)


def test_contract_su2_associativity_5th_order():
    """Test associativity with 5th order SU(2) tensors (high-order CG): (A⊗B)⊗C = A⊗(B⊗C)."""
    group = SU2Group()
    
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_e = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_f = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    idx_g = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_h = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_i = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    A = Tensor.random([idx_a, idx_b, idx_c, idx_d, idx_e], seed=620, itags=["a", "b", "c", "d", "e"])
    B = Tensor.random([idx_b.flip(), idx_f, idx_g], seed=621, itags=["b", "f", "g"])
    C = Tensor.random([idx_f.flip(), idx_h, idx_i], seed=622, itags=["f", "h", "i"])
    populate_random_weights(A, seed=623)
    populate_random_weights(B, seed=624)
    populate_random_weights(C, seed=625)
    
    # Compute (A⊗B)⊗C
    AB = contract(A, B, axes=(1, 0))
    ABC_left = contract(AB, C, axes=(4, 0))
    
    # Compute A⊗(B⊗C)
    BC = contract(B, C, axes=(1, 0))
    ABC_right = contract(A, BC, axes=(1, 0))
    
    # Both association orders should give identical results
    assert list(ABC_left.itags) == list(ABC_right.itags) == ["a", "c", "d", "e", "g", "h", "i"]
    assert_charge_neutral(ABC_left)
    assert_charge_neutral(ABC_right)
    
    assert_physical_tensors_equal(ABC_left, ABC_right)


def test_contract_su2_identity_preserves_norm_2nd_order():
    """Test that 2nd order SU(2) contraction with identity preserves norm (basic CG)."""
    group = SU2Group()
    
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3), Sector(2, 4)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    
    # I(a*, a2*) ⊗ A(a, c*) → result(a2*, c*) with ||result|| = ||A||
    I = identity(idx_a, itags=["a", "a2"])
    A = Tensor.random([idx_a.flip(), idx_c], seed=800, itags=["a", "c"])
    populate_random_weights(A, seed=801)
    
    result = contract(I, A)
    
    assert math.isclose(result.norm(), A.norm(), rel_tol=1e-10, abs_tol=1e-12), \
        f"Identity contraction should preserve norm: {result.norm()} vs {A.norm()}"
    assert_charge_neutral(result)


def test_contract_su2_identity_preserves_norm_3rd_order():
    """Test that 3rd order SU(2) contraction with identity preserves norm (basic CG)."""
    group = SU2Group()
    
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3), Sector(2, 4)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    
    # I(a*, a2*) ⊗ A(a, b, c*) → result(a2*, b, c*) with ||result|| = ||A||
    I = identity(idx_a, itags=["a", "a2"])
    A = Tensor.random([idx_a.flip(), idx_b, idx_c], seed=810, itags=["a", "b", "c"])
    populate_random_weights(A, seed=811)
    
    result = contract(I, A)
    
    assert math.isclose(result.norm(), A.norm(), rel_tol=1e-10, abs_tol=1e-12), \
        f"Identity contraction should preserve norm: {result.norm()} vs {A.norm()}"
    assert_charge_neutral(result)


def test_contract_su2_identity_preserves_norm_5th_order():
    """Test that 5th order SU(2) contraction with identity preserves norm (high-order CG)."""
    group = SU2Group()
    
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3), Sector(2, 4)))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_e = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    # I(a*, a2*) ⊗ A(a, b, c*, d, e*) → result(a2*, b, c*, d, e*) with ||result|| = ||A||
    I = identity(idx_a, itags=["a", "a2"])
    A = Tensor.random([idx_a.flip(), idx_b, idx_c, idx_d, idx_e], seed=820, itags=["a", "b", "c", "d", "e"])
    populate_random_weights(A, seed=821)
    
    result = contract(I, A)
    
    assert math.isclose(result.norm(), A.norm(), rel_tol=1e-10, abs_tol=1e-12), \
        f"Identity contraction should preserve norm: {result.norm()} vs {A.norm()}"
    assert_charge_neutral(result)


def test_contract_su2_automatic_detection():
    """Test automatic contraction pair detection for SU(2) tensors."""
    group = SU2Group()
    
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    idx_b_out = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_c_out = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    idx_c_in = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    idx_b_in = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1),))
    
    # A(a*, b*, c*) and B(c, b, d) share itags "b" and "c"
    A = Tensor.random([idx_a, idx_b_out, idx_c_out], seed=900, itags=["a", "b", "c"])
    B = Tensor.random([idx_c_in, idx_b_in, idx_d], seed=901, itags=["c", "b", "d"])
    populate_random_weights(A, seed=902)
    populate_random_weights(B, seed=903)
    
    # Automatic detection should find matching itags (b, c) and contract them
    result = contract(A, B)
    
    assert list(result.itags) == ["a", "d"]
    assert_charge_neutral(result)
    assert result.intw is not None


# Charge-indexed block-pairing tests
#
# These stress the block-pair discovery mechanism in contract() (a hash index
# keyed on group.dual of the contracted-axis charges, replacing a brute-force
# O(N_A * N_B) scan) by using many distinct charge sectors per index, so that
# only a small fraction of candidate block pairs are actually compatible.

def test_contract_many_u1_sectors_matches_manual_reference():
    """Test single-pair contraction with many U(1) sectors against a brute-force reference."""
    group = U1Group()
    charges = range(-15, 15)  # 30 distinct sectors per index
    idx_a = Index(Direction.OUT, group, sectors=tuple(Sector(q, 2) for q in charges))
    idx_mid_left = Index(Direction.IN, group, sectors=tuple(Sector(q, 2) for q in charges))
    idx_mid_right = Index(Direction.OUT, group, sectors=tuple(Sector(q, 2) for q in charges))
    idx_c = Index(Direction.IN, group, sectors=tuple(Sector(q, 2) for q in charges))

    A = Tensor.random([idx_a, idx_mid_left], seed=910, itags=["a", "mid"])
    B = Tensor.random([idx_mid_right, idx_c], seed=911, itags=["mid", "c"])

    result = contract(A, B, axes=(1, 0))
    assert_charge_neutral(result)

    manual = {}
    for (qa, qmid_left), block_a in A.data.items():
        for (qmid_right, qc), block_b in B.data.items():
            if group.equal(qmid_left, qmid_right):
                out_key = (qa, qc)
                contracted = torch.tensordot(block_a, block_b, dims=([1], [0]))
                manual[out_key] = manual.get(out_key, 0) + contracted

    assert set(result.data.keys()) == set(manual.keys())
    for key in manual:
        assert torch.allclose(result.data[key], manual[key], rtol=1e-10, atol=1e-12)


def test_contract_su2_many_sectors():
    """Test SU(2) contraction with many spin sectors, stressing the shared pairing index."""
    group = SU2Group()

    # 8 spin sectors per contracted axis (2j = 0..14).
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(2, 3)))
    idx_b = Index(Direction.IN, group, sectors=tuple(Sector(two_j, 2) for two_j in range(0, 16, 2)))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(2, 2)))

    A = Tensor.random([idx_a, idx_b], seed=922, itags=["a", "b"])
    B = Tensor.random([idx_b.flip(), idx_c], seed=923, itags=["b", "c"])
    populate_random_weights(A, seed=924)
    populate_random_weights(B, seed=925)

    C = contract(A, B, axes=(1, 0))

    assert C.intw is not None
    assert_charge_neutral(C)
    for key, block in C.data.items():
        assert block.ndim == 3
        bridge = C.intw[key]
        assert bridge.num_components == block.shape[-1]
        assert bridge.num_components > 0
        assert bridge.om_dimension > 0


def test_contract_many_product_group_sectors_matches_manual_reference():
    """Test contraction with many ProductGroup sectors (low hit rate) against a reference."""
    group = ProductGroup([U1Group(), U1Group()])
    charges = [(q1, q2) for q1 in range(-5, 5) for q2 in range(-3, 3)]  # 60 sectors

    idx_a = Index(Direction.OUT, group, sectors=tuple(Sector(q, 1) for q in charges))
    idx_mid_left = Index(Direction.IN, group, sectors=tuple(Sector(q, 1) for q in charges))
    idx_mid_right = Index(Direction.OUT, group, sectors=tuple(Sector(q, 1) for q in charges))
    idx_c = Index(Direction.IN, group, sectors=tuple(Sector(q, 1) for q in charges))

    A = Tensor.random([idx_a, idx_mid_left], seed=912, itags=["a", "mid"])
    B = Tensor.random([idx_mid_right, idx_c], seed=913, itags=["mid", "c"])

    result = contract(A, B, axes=(1, 0))
    assert_charge_neutral(result)

    manual = {}
    for (qa, qmid_left), block_a in A.data.items():
        for (qmid_right, qc), block_b in B.data.items():
            if group.equal(qmid_left, qmid_right):
                out_key = (qa, qc)
                contracted = torch.tensordot(block_a, block_b, dims=([1], [0]))
                manual[out_key] = manual.get(out_key, 0) + contracted

    assert set(result.data.keys()) == set(manual.keys())
    for key in manual:
        assert torch.allclose(result.data[key], manual[key], rtol=1e-10, atol=1e-12)


def test_contract_many_sectors_two_pairs_matches_manual_reference():
    """Test two-index-pair contraction with many sectors per axis against a reference."""
    group = U1Group()
    charges = range(-6, 6)  # 12 sectors per contracted axis
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 3),))
    idx_b_out = Index(Direction.OUT, group, sectors=tuple(Sector(q, 1) for q in charges))
    idx_c = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    idx_d_out = Index(Direction.OUT, group, sectors=tuple(Sector(q, 1) for q in charges))

    idx_d_in = Index(Direction.IN, group, sectors=tuple(Sector(q, 1) for q in charges))
    idx_e = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_b_in = Index(Direction.IN, group, sectors=tuple(Sector(q, 1) for q in charges))
    idx_f = Index(Direction.OUT, group, sectors=(Sector(0, 3),))

    A = Tensor.random([idx_a, idx_b_out, idx_c, idx_d_out], seed=914, itags=["a", "b", "c", "d"])
    B = Tensor.random([idx_d_in, idx_e, idx_b_in, idx_f], seed=915, itags=["d", "e", "b", "f"])

    result = contract(A, B)
    assert set(result.itags) == {"a", "c", "e", "f"}
    assert_charge_neutral(result)

    manual = {}
    for (qa, qb, qc, qd), block_a in A.data.items():
        for (qd2, qe, qb2, qf), block_b in B.data.items():
            if group.equal(qb, qb2) and group.equal(qd, qd2):
                out_key = (qa, qc, qe, qf)
                contracted = torch.einsum('abcd,debf->acef', block_a, block_b)
                manual[out_key] = manual.get(out_key, 0) + contracted

    assert set(result.data.keys()) == set(manual.keys())
    for key in manual:
        assert torch.allclose(result.data[key], manual[key], rtol=1e-10, atol=1e-12)


def test_contract_many_sectors_three_pairs_matches_manual_reference():
    """Test three-index-pair contraction with many sectors per axis against a reference."""
    group = U1Group()
    charges = range(-4, 4)  # 8 sectors per contracted axis
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_b_out = Index(Direction.OUT, group, sectors=tuple(Sector(q, 1) for q in charges))
    idx_c_out = Index(Direction.OUT, group, sectors=tuple(Sector(q, 1) for q in charges))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    idx_e_out = Index(Direction.OUT, group, sectors=tuple(Sector(q, 1) for q in charges))

    idx_e_in = Index(Direction.IN, group, sectors=tuple(Sector(q, 1) for q in charges))
    idx_f = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_c_in = Index(Direction.IN, group, sectors=tuple(Sector(q, 1) for q in charges))
    idx_b_in = Index(Direction.IN, group, sectors=tuple(Sector(q, 1) for q in charges))
    idx_g = Index(Direction.IN, group, sectors=(Sector(0, 2),))

    A = Tensor.random(
        [idx_a, idx_b_out, idx_c_out, idx_d, idx_e_out], seed=916, itags=["a", "b", "c", "d", "e"]
    )
    B = Tensor.random(
        [idx_e_in, idx_f, idx_c_in, idx_b_in, idx_g], seed=917, itags=["e", "f", "c", "b", "g"]
    )

    result = contract(A, B)
    assert set(result.itags) == {"a", "d", "f", "g"}
    assert_charge_neutral(result)

    manual = {}
    for (qa, qb, qc, qd, qe), block_a in A.data.items():
        for (qe2, qf, qc2, qb2, qg), block_b in B.data.items():
            if group.equal(qb, qb2) and group.equal(qc, qc2) and group.equal(qe, qe2):
                out_key = (qa, qd, qf, qg)
                contracted = torch.einsum('abcde,efcbg->adfg', block_a, block_b)
                manual[out_key] = manual.get(out_key, 0) + contracted

    assert set(result.data.keys()) == set(manual.keys())
    for key in manual:
        assert torch.allclose(result.data[key], manual[key], rtol=1e-10, atol=1e-12)


def test_contract_outer_product_zero_contracted_axes():
    """Test contraction with an explicitly empty axes list (pure outer product)."""
    group = U1Group()
    idx_a1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx_a2 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    idx_b1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(-1, 2)))
    idx_b2 = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(-1, 2)))

    A = Tensor.random([idx_a1, idx_a2], seed=918, itags=["a1", "a2"])
    B = Tensor.random([idx_b1, idx_b2], seed=919, itags=["b1", "b2"])

    result = contract(A, B, axes=([], []))

    assert list(result.itags) == ["a1", "a2", "b1", "b2"]

    manual = {}
    for keyA, block_a in A.data.items():
        for keyB, block_b in B.data.items():
            manual[keyA + keyB] = torch.tensordot(block_a, block_b, dims=([], []))

    assert set(result.data.keys()) == set(manual.keys())
    for key in manual:
        assert torch.allclose(result.data[key], manual[key], rtol=1e-10, atol=1e-12)


def test_contract_many_sectors_sparse_no_match():
    """Test that many disjoint charge sectors yield an empty result with no spurious matches."""
    group = U1Group()
    idx_left = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_mid_out = Index(Direction.OUT, group, sectors=tuple(Sector(q, 1) for q in range(0, 20)))
    idx_mid_in = Index(Direction.IN, group, sectors=tuple(Sector(q, 1) for q in range(100, 120)))
    idx_right = Index(Direction.IN, group, sectors=(Sector(0, 2),))

    A = Tensor.random([idx_left, idx_mid_out], seed=920, itags=["L", "M"])
    B = Tensor.random([idx_mid_in, idx_right], seed=921, itags=["M", "R"])

    result = contract(A, B)
    assert result.data == {}


# Complex dtype tests across symmetry groups
#
# Contraction is covered for every group but otherwise only with real dtypes.
# These cases repeat the core invariants in single and double complex precision.

_CONTRACT_LAYOUTS = {
    "U1": (U1Group, (Sector(0, 2), Sector(1, 2))),
    "Z2": (Z2Group, (Sector(0, 2), Sector(1, 2))),
    "SU2": (SU2Group, (Sector(0, 2), Sector(1, 2))),
    "U1xSU2": (
        lambda: ProductGroup([U1Group(), SU2Group()]),
        (Sector((0, 0), 2), Sector((1, 1), 2)),
    ),
}


def _complex_pair(group_name, dtype, seed):
    """Build two contractible 2nd order tensors of the requested group and dtype."""
    factory, sectors = _CONTRACT_LAYOUTS[group_name]
    group = factory()
    idx = Index(Direction.OUT, group, sectors=sectors)
    A = Tensor.random([idx, idx.flip()], itags=["a", "b"], dtype=dtype, seed=seed)
    B = Tensor.random([idx, idx.flip()], itags=["b", "c"], dtype=dtype, seed=seed + 1)
    return A, B


@pytest.mark.parametrize("group_name", sorted(_CONTRACT_LAYOUTS))
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_contract_preserves_complex_dtype_across_groups(group_name, dtype):
    """Test that contracting complex tensors keeps the dtype and charge neutrality."""
    A, B = _complex_pair(group_name, dtype, seed=41)
    contracted = contract(A, B)

    assert contracted.dtype == dtype
    assert contracted.itags == ("a", "c")
    assert_charge_neutral(contracted)
    for block in contracted.data.values():
        assert block.dtype == dtype


@pytest.mark.parametrize("group_name", sorted(_CONTRACT_LAYOUTS))
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_complex_contraction_is_associative_across_groups(group_name, dtype):
    """Test that complex contraction gives the same tensor whichever pair goes first."""
    A, B = _complex_pair(group_name, dtype, seed=43)
    factory, sectors = _CONTRACT_LAYOUTS[group_name]
    idx = Index(Direction.OUT, factory(), sectors=sectors)
    C = Tensor.random([idx, idx.flip()], itags=["c", "d"], dtype=dtype, seed=45)

    left_first = contract(contract(A, B), C)
    right_first = contract(A, contract(B, C))

    tol = 1e-4 if dtype == torch.complex64 else 1e-10
    if A.intw is None:
        assert_blocks_equal(left_first, right_first, rtol=tol, atol=tol)
    else:
        assert_physical_tensors_equal(left_first, right_first, rtol=tol, atol=tol,
                                      msg=f"{group_name} complex associativity")


# Trace tests

def test_trace_automatic():
    """Test trace with automatic pairing and verify numeric correctness."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(
        Sector(0, 3), Sector(1, 2), Sector(-1, 1)
    ))
    idx_b = Index(Direction.IN, group, sectors=(
        Sector(0, 3), Sector(1, 2), Sector(-1, 1)
    ))
    idx_c = Index(Direction.OUT, group, sectors=(
        Sector(0, 2), Sector(1, 1), Sector(2, 2)
    ))
    idx_d = Index(Direction.IN, group, sectors=(
        Sector(0, 2), Sector(1, 1), Sector(2, 2)
    ))

    tensor = Tensor.random([idx_a, idx_b, idx_c, idx_d], seed=30, itags=["x", "x", "y", "y"])
    # Automatic mode: should trace both pairs
    traced = trace(tensor)
    assert len(traced.indices) == 0
    assert traced.is_scalar()
    
    # Verify by contracting with identity tensors (sequential)
    # For identical tags, automatic contraction works correctly
    id_x = identity(idx_a, itags=("x", "x"))
    contracted_x = contract(tensor, id_x)
    id_y = identity(contracted_x.indices[0], itags=("y", "y"))
    contracted_both = contract(contracted_x, id_y)
    
    # Automatic trace should match identity contraction
    assert math.isclose(traced.item(), contracted_both.item())


def test_trace_explicit_multi_pair():
    """Test explicit multi-pair trace and verify order independence."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(
        Sector(0, 3), Sector(1, 2), Sector(-1, 2), Sector(2, 1)
    ))
    idx_b = Index(Direction.IN, group, sectors=(
        Sector(0, 3), Sector(1, 2), Sector(-1, 2), Sector(2, 1)
    ))
    idx_c = Index(Direction.OUT, group, sectors=(
        Sector(0, 2), Sector(1, 2), Sector(-1, 2), Sector(-2, 1)
    ))
    idx_d = Index(Direction.IN, group, sectors=(
        Sector(0, 2), Sector(1, 2), Sector(-1, 2), Sector(-2, 1)
    ))

    tensor = Tensor.random([idx_a, idx_b, idx_c, idx_d], seed=601, itags=["a", "b", "c", "d"])
    
    # Multi-pair trace with explicit axes
    traced_multi = trace(tensor, axes=[(0, 1), (2, 3)])
    assert traced_multi.is_scalar()
    
    # Sequential trace in order: first (0,1), then (0,1) [indices shift after first trace]
    traced_seq1 = trace(trace(tensor, axes=(0, 1)), axes=(0, 1))
    assert traced_seq1.is_scalar()
    
    # Sequential trace in different order: first (2,3), then (0,1) [indices shift after first trace]
    traced_seq2 = trace(trace(tensor, axes=(2, 3)), axes=(0, 1))
    assert traced_seq2.is_scalar()
    
    # All three methods should give identical results
    assert math.isclose(traced_multi.item(), traced_seq1.item())
    assert math.isclose(traced_multi.item(), traced_seq2.item())


def test_trace_manual_single_pair():
    """Test trace with manually specified single pair."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(
        Sector(0, 3), Sector(1, 2), Sector(-1, 2), Sector(2, 1)
    ))
    idx_b = Index(Direction.IN, group, sectors=(
        Sector(0, 3), Sector(1, 2), Sector(-1, 2), Sector(2, 1)
    ))
    idx_c = Index(Direction.OUT, group, sectors=(
        Sector(0, 2), Sector(1, 3), Sector(-1, 1), Sector(2, 2)
    ))
    idx_d = Index(Direction.IN, group, sectors=(
        Sector(0, 2), Sector(1, 3), Sector(-1, 1), Sector(2, 2)
    ))

    tensor = Tensor.random([idx_a, idx_b, idx_c, idx_d], seed=30, itags=["a", "b", "c", "d"])
    # Manual mode: trace only axes (0, 1)
    traced = trace(tensor, axes=(0, 1))
    assert traced.indices == (idx_c, idx_d)

    manual = {}
    for (qa, qb, qc, qd), block in tensor.data.items():
        if qa == qb:
            # torch.diagonal moves diagonal to last axis, sum over it to get trace
            diag = torch.diagonal(block, dim1=0, dim2=1).sum(dim=-1)
            key = (qc, qd)
            if key in manual:
                manual[key] += diag
            else:
                manual[key] = diag

    assert set(traced.data.keys()) == set(manual.keys())
    for key, expected in manual.items():
        assert torch.allclose(traced.data[key], expected)


def test_trace_exclusion_by_index():
    """Test trace with exclusion by integer index."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 1)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 1)))

    tensor = Tensor.random([idx_a, idx_b, idx_c, idx_d], seed=30, itags=["x", "x", "y", "y"])
    # Exclude first pair (0, 1), should trace only second pair (2, 3)
    traced = trace(tensor, excl=[0, 1])
    assert len(traced.indices) == 2
    assert traced.indices == (idx_a, idx_b)


def test_trace_manual_multiple_pairs():
    """Test trace with multiple manually specified pairs and identity verification."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(
        Sector(0, 3), Sector(1, 2), Sector(-1, 2), Sector(2, 1)
    ))
    idx_b = Index(Direction.IN, group, sectors=(
        Sector(0, 3), Sector(1, 2), Sector(-1, 2), Sector(2, 1)
    ))
    idx_c = Index(Direction.OUT, group, sectors=(
        Sector(0, 2), Sector(1, 2), Sector(-1, 2), Sector(-2, 1)
    ))
    idx_d = Index(Direction.IN, group, sectors=(
        Sector(0, 2), Sector(1, 2), Sector(-1, 2), Sector(-2, 1)
    ))

    # Use matching itags for identity verification
    tensor = Tensor.random([idx_a, idx_b, idx_c, idx_d], seed=601, itags=["x", "x", "y", "y"])
    traced = trace(tensor, axes=[(0, 1), (2, 3)])
    
    # Result should be scalar (all indices traced)
    assert len(traced.indices) == 0
    assert traced.is_scalar()
    
    # Verify with identity contraction (sequential)
    id_x = identity(idx_a, itags=("x", "x"))
    contracted_x = contract(tensor, id_x)
    id_y = identity(contracted_x.indices[0], itags=("y", "y"))
    contracted_all = contract(contracted_x, id_y)
    
    # Both methods should give the same result
    assert math.isclose(traced.item(), contracted_all.item())


def test_trace_exclusion_by_tag():
    """Test trace with exclusion by itag name and verify numeric correctness."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(
        Sector(0, 3), Sector(1, 2), Sector(-1, 1)
    ))
    idx_b = Index(Direction.IN, group, sectors=(
        Sector(0, 3), Sector(1, 2), Sector(-1, 1)
    ))
    idx_c = Index(Direction.OUT, group, sectors=(
        Sector(0, 2), Sector(1, 1), Sector(2, 2)
    ))
    idx_d = Index(Direction.IN, group, sectors=(
        Sector(0, 2), Sector(1, 1), Sector(2, 2)
    ))

    tensor = Tensor.random([idx_a, idx_b, idx_c, idx_d], seed=30, itags=["x", "x", "y", "y"])
    # Exclude "x" tags, should trace only "y" pair
    traced = trace(tensor, excl="x")
    assert len(traced.indices) == 2
    assert traced.indices == (idx_a, idx_b)
    
    # Verify numeric correctness: only y pair should be traced
    manual = {}
    for (qa, qb, qc, qd), block in tensor.data.items():
        if qc == qd:
            # Trace over y pair (axes 2, 3 -> axes 2, 3 in block)
            diag = torch.diagonal(block, dim1=2, dim2=3).sum(dim=-1)
            key = (qa, qb)
            if key in manual:
                manual[key] += diag
            else:
                manual[key] = diag
    
    assert set(traced.data.keys()) == set(manual.keys())
    for key, expected in manual.items():
        assert torch.allclose(traced.data[key], expected)


def test_trace_exclusion_single_int():
    """Test trace with single integer exclusion."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 1)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 1)))

    tensor = Tensor.random([idx_a, idx_b, idx_c, idx_d], seed=30, itags=["x", "x", "y", "y"])
    # Exclude axis 0, so pair (0,1) cannot form, only (2,3) should be traced
    traced = trace(tensor, excl=0)
    assert len(traced.indices) == 2
    assert traced.indices == (idx_a, idx_b)


def test_trace_exclusion_multiple():
    """Test trace with multiple exclusions."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    idx_c = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 1)))
    idx_d = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(1, 1)))
    idx_e = Index(Direction.OUT, group, sectors=(Sector(0, 1),))
    idx_f = Index(Direction.IN, group, sectors=(Sector(0, 1),))

    tensor = Tensor.random([idx_a, idx_b, idx_c, idx_d, idx_e, idx_f], 
                           seed=601, itags=["x", "x", "y", "y", "z", "z"])
    # Exclude pairs x and y, should trace only z pair
    traced = trace(tensor, excl=[0, 1, 2, 3])
    assert len(traced.indices) == 4
    assert traced.indices == (idx_a, idx_b, idx_c, idx_d)


def test_trace_raises_with_both_axes_and_excl():
    """Test that trace raises error when both axes and excl are specified."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    tensor = Tensor.random([idx, idx.flip()], seed=1, itags=["a", "b"])
    
    with pytest.raises(ValueError, match="Cannot specify both"):
        trace(tensor, axes=(0, 1), excl=0)


def test_trace_raises_same_direction_manual_axes():
    """Test that trace raises ValueError when manually specified axes share the same direction.

    Previously, same-direction pairs were silently skipped in block iteration,
    producing an empty tensor instead of signalling the error. Now an explicit
    ValueError must be raised upfront.
    """
    group = U1Group()
    idx_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))

    # Two OUT indices — cannot be a valid trace pair
    tensor = Tensor.random([idx_out, idx_out, idx_out.flip()], seed=7, itags=["a", "a", "b"])

    with pytest.raises(ValueError, match="same direction"):
        trace(tensor, axes=(0, 1))


def test_trace_product_group():
    """Test trace operation with ProductGroup and verify numeric correctness."""
    group = ProductGroup([U1Group(), Z2Group()])
    
    left = Index(Direction.OUT, group, sectors=(
        Sector((0, 0), 3),
        Sector((1, 1), 2),
        Sector((-1, 1), 1),
        Sector((2, 0), 2),
    ))
    right = Index(Direction.IN, group, sectors=(
        Sector((0, 0), 3),
        Sector((1, 1), 2),
        Sector((-1, 1), 1),
        Sector((2, 0), 2),
    ))
    
    T = Tensor.random([left, right], seed=99, itags=["x", "x"])
    
    # Trace over both indices (automatic mode)
    result = trace(T)
    
    assert result.is_scalar()
    assert len(result.indices) == 0
    assert_charge_neutral(result)
    
    # Verify numeric correctness
    manual_scalar = 0.0
    for (ql, qr), block in T.data.items():
        if ql == qr:
            manual_scalar += torch.diagonal(block).sum(dim=-1) if block.ndim > 2 else torch.diagonal(block).sum()
    
    assert math.isclose(result.item(), manual_scalar.item())


def test_trace_produces_scalar():
    """Test that tracing all indices produces a scalar (0D tensor) with numeric verification."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(
        Sector(0, 3), Sector(1, 2), Sector(-1, 1), Sector(2, 2)
    ))
    idx_b = Index(Direction.IN, group, sectors=(
        Sector(0, 3), Sector(1, 2), Sector(-1, 1), Sector(2, 2)
    ))
    
    tensor = Tensor.random([idx_a, idx_b], seed=30, itags=["x", "x"])
    
    # Trace all indices (automatic mode)
    scalar = trace(tensor)
    
    assert scalar.is_scalar()
    assert len(scalar.indices) == 0
    assert len(scalar.itags) == 0
    assert () in scalar.data
    
    # Verify it's a valid scalar value
    value = scalar.item()
    assert isinstance(value, (int, float, complex))
    
    # Verify numeric correctness
    manual_scalar = 0.0
    for (qa, qb), block in tensor.data.items():
        if qa == qb:
            manual_scalar += torch.diagonal(block).sum(dim=-1) if block.ndim > 2 else torch.diagonal(block).sum()
    
    assert math.isclose(value, manual_scalar.item())


def test_trace_multiple_pairs_produces_scalar():
    """Test that tracing multiple pairs can produce a scalar with numeric verification."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(
        Sector(0, 3), Sector(1, 2), Sector(-1, 1)
    ))
    idx_b = Index(Direction.IN, group, sectors=(
        Sector(0, 3), Sector(1, 2), Sector(-1, 1)
    ))
    idx_c = Index(Direction.OUT, group, sectors=(
        Sector(0, 2), Sector(1, 1), Sector(2, 2)
    ))
    idx_d = Index(Direction.IN, group, sectors=(
        Sector(0, 2), Sector(1, 1), Sector(2, 2)
    ))
    
    tensor = Tensor.random([idx_a, idx_b, idx_c, idx_d], seed=601, itags=["x", "x", "y", "y"])
    
    # Trace all pairs (automatic mode)
    scalar = trace(tensor)
    
    assert scalar.is_scalar()
    assert len(scalar.indices) == 0
    
    # Verify by contracting with identity tensors (sequential)
    # For identical tags, automatic contraction works correctly
    id_x = identity(idx_a, itags=("x", "x"))
    contracted_x = contract(tensor, id_x)
    id_y = identity(contracted_x.indices[0], itags=("y", "y"))
    contracted_both = contract(contracted_x, id_y)
    
    # Also verify with multi-pair trace
    traced_multi = trace(tensor, axes=[(0, 1), (2, 3)])
    
    # All three methods should match: automatic trace, identity contraction, and multi-pair trace
    assert math.isclose(scalar.item(), traced_multi.item())
    assert math.isclose(scalar.item(), contracted_both.item())


def test_trace_ambiguous_raises():
    """Test that ambiguous automatic pairing raises an error."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    
    # Create tensor with 3 indices with same tag "x": 2 OUT, 1 IN
    # This is ambiguous: which OUT should pair with the IN?
    tensor = Tensor.random([idx, idx, idx.flip()], seed=42, itags=["x", "x", "x"])
    
    with pytest.raises(ValueError, match="Ambiguous automatic trace"):
        trace(tensor)


def test_trace_manual_pair_syntax():
    """Test trace with single pair using tuple syntax."""
    group = U1Group()
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 2),))
    idx_b = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    tensor = Tensor.random([idx_a, idx_b], seed=31, itags=["a", "b"])
    
    # Trace using single pair tuple syntax
    scalar = trace(tensor, axes=(0, 1))
    
    assert scalar.is_scalar()
    assert len(scalar.indices) == 0


def test_trace_with_no_pairs_returns_the_input():
    """Test that tracing an empty list of pairs hands back the same tensor."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    T = Tensor.random([idx, idx.flip()], itags=["a", "a"], seed=1)

    assert trace(T, axes=[]) is T


@pytest.mark.proto_only
def test_detect_trace_pairs_defaults_to_no_exclusions():
    """Test that the pair detector works when called without an exclusion set."""
    from nicole.proto.contract import _detect_trace_pairs

    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    T = Tensor.random([idx, idx.flip()], itags=["a", "a"], seed=1)

    assert _detect_trace_pairs(T) == [(0, 1)]


@pytest.mark.parametrize("pairs", [[(0, 1), (2, 3)], [(2, 3), (0, 1)]])
def test_trace_multiple_pairs_adjusts_remaining_axes(pairs):
    """Test that multi-pair tracing renumbers the remaining pairs in either order."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    T = Tensor.random([idx, idx.flip(), idx, idx.flip()],
                      itags=["a", "a", "b", "b"], seed=2)

    traced = trace(T, axes=pairs)
    sequential = trace(trace(T, axes=pairs[0]), axes=(0, 1))

    assert traced.is_scalar()
    assert math.isclose(traced.item(), sequential.item(), rel_tol=1e-12)


def test_trace_skips_blocks_whose_paired_axes_have_unequal_dims():
    """Test that tracing skips a block whose paired axes share a charge but not a dim."""
    group = U1Group()
    left = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    right = Index(Direction.OUT, group, sectors=(Sector(0, 3),))
    T = Tensor.zeros([left, right], itags=["a", "a"])

    traced = trace(T, axes=(0, 1))

    assert traced.is_scalar()
    assert traced.data == {}


def test_trace_rejects_automatic_pairing_without_pairs():
    """Test that automatic tracing fails when no two indices pair up."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    T = Tensor.random([idx, idx.flip()], itags=["a", "b"], seed=1)

    with pytest.raises(ValueError, match="No valid trace pairs found\\."):
        trace(T)


def test_trace_rejects_exclusion_removing_every_pair():
    """Test that automatic tracing fails when the only pair is excluded."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    T = Tensor.random([idx, idx.flip()], itags=["a", "a"], seed=1)

    with pytest.raises(ValueError, match="after applying exclusions"):
        trace(T, excl=0)


def test_trace_rejects_unknown_exclusion_itag():
    """Test that tracing rejects an exclusion itag absent from the tensor."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    T = Tensor.random([idx, idx.flip()], itags=["a", "b"], seed=11)

    with pytest.raises(ValueError, match="Exclusion itag 'z' not found"):
        trace(T, excl="z")


def test_trace_rejects_out_of_range_exclusion_axis():
    """Test that tracing rejects an exclusion axis outside the index range."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    T = Tensor.random([idx, idx.flip()], itags=["a", "b"], seed=11)

    with pytest.raises(IndexError, match="Exclusion axis 7 out of range"):
        trace(T, excl=7)


# Contract/trace consistency tests

def test_contract_trace_consistency_high_order():
    """Test consistency: direct 3-index contraction vs 2-index contraction + trace.
    
    Two 5-index tensors contracted on 3 indices can be computed in two ways:
    1. Direct 3-index contraction: contract all 3 pairs at once
    2. Sequential: contract 2 pairs first, then trace the remaining pair
    
    Both approaches should give identical results.
    """
    group = U1Group()
    
    # A: 5 indices (a, b, c, d, e) - will contract b, c, d with B
    idx_a = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2), Sector(-1, 2)))
    idx_b_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    idx_c_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx_d_out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(2, 2)))
    idx_e = Index(Direction.IN, group, sectors=(Sector(0, 3), Sector(1, 2)))
    
    # B: 5 indices (b, c, d, f, g) - will contract b, c, d with A
    idx_b_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    idx_c_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    idx_d_in = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(2, 2)))
    idx_f = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(-1, 2)))
    idx_g = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2)))
    
    A = Tensor.random([idx_a, idx_b_out, idx_c_out, idx_d_out, idx_e], 
                      seed=4001, itags=["a", "b", "c", "d", "e"])
    B = Tensor.random([idx_b_in, idx_c_in, idx_d_in, idx_f, idx_g], 
                      seed=4002, itags=["b", "c", "d", "f", "g"])
    
    # Method 1: Direct 3-index contraction
    # Contract b, c, d all at once using automatic detection
    direct_result = contract(A, B)
    
    assert set(direct_result.itags) == {"a", "e", "f", "g"}
    assert_charge_neutral(direct_result)
    
    # Method 2: Contract 2 indices first, then trace the third
    # First contract only b and c (using manual axes to avoid contracting d)
    # A indices: 0=a, 1=b, 2=c, 3=d, 4=e
    # B indices: 0=b, 1=c, 2=d, 3=f, 4=g
    partial_result = contract(A, B, axes=([1, 2], [0, 1]))  # Contract b and c only
    
    # After contracting b and c, we have:
    # - From A: a, d_out, e (d_out not contracted)
    # - From B: d_in, f, g (d_in not contracted)
    # Result should have: a, d_out, e, d_in, f, g
    # where d_out and d_in have matching tags "d" but weren't contracted
    
    # Now trace over the remaining d pair using automatic detection
    traced_result = trace(partial_result)
    
    assert set(traced_result.itags) == {"a", "e", "f", "g"}
    assert_charge_neutral(traced_result)
    
    # Verify both methods give identical results
    assert_blocks_equal(direct_result, traced_result)


# ── SU(2) trace tests ─────────────────────────────────────────────────────────

def test_trace_su2_basic():
    """Test that tracing a pair of SU(2) indices returns a tensor with correct structure."""
    group = SU2Group()
    sectors = (Sector(0, 1), Sector(1, 2), Sector(2, 3))

    idx_a = Index(Direction.OUT, group, sectors=sectors)
    idx_b = Index(Direction.IN,  group, sectors=sectors)
    idx_c = Index(Direction.OUT, group, sectors=sectors)
    idx_d = Index(Direction.IN,  group, sectors=sectors)

    T = Tensor.random([idx_a, idx_b, idx_c, idx_d], seed=8001, itags=["a", "b", "c", "d"])
    populate_random_weights(T, seed=8001)

    # Trace over the matching pair (a, b)
    result = trace(T, axes=[(0, 1)])

    assert len(result.indices) == 2
    assert result.intw is not None
    assert_charge_neutral(result)

    # The trace is equivalent to contracting T with the reversed identity on the traced indices.
    # idx_a.flip() gives the IN direction, so identity(idx_a.flip()) has edges (IN, OUT),
    # which pair with T's (OUT, IN) in an opposite-direction contraction.
    I_ab = identity(idx_a.flip(), itags=["a", "b"])
    expected = contract(I_ab, T, axes=([0, 1], [0, 1]))

    assert_physical_tensors_equal(result, expected)


def test_trace_su2_produces_scalar():
    """Test that tracing all SU(2) indices produces a correct scalar."""
    group = SU2Group()
    sectors = (Sector(0, 1), Sector(1, 2))

    idx_a = Index(Direction.OUT, group, sectors=sectors)
    idx_b = Index(Direction.IN,  group, sectors=sectors)

    T = Tensor.random([idx_a, idx_b], seed=8002, itags=["a", "a"])
    populate_random_weights(T, seed=8002)

    result = trace(T)

    assert result.is_scalar()
    assert len(result.indices) == 0

    # Must match contracting T with the reversed identity (IN, OUT edges pair with T's OUT, IN).
    I = identity(idx_a.flip(), itags=["a", "a"])
    expected = contract(I, T, axes=([0, 1], [0, 1]))

    assert math.isclose(result.item(), expected.item(), rel_tol=1e-10, abs_tol=1e-12)


def test_trace_su2_4th_order_produces_scalar():
    """Test that tracing both pairs of a 4th-order SU(2) tensor produces a correct scalar."""
    group = SU2Group()
    sectors = (Sector(0, 1), Sector(1, 2))

    idx_a = Index(Direction.OUT, group, sectors=sectors)
    idx_b = Index(Direction.IN,  group, sectors=sectors)
    idx_c = Index(Direction.OUT, group, sectors=sectors)
    idx_d = Index(Direction.IN,  group, sectors=sectors)

    T = Tensor.random([idx_a, idx_b, idx_c, idx_d], seed=8005, itags=["a", "a", "c", "c"])
    populate_random_weights(T, seed=8005)

    result = trace(T)

    assert result.is_scalar()
    assert len(result.indices) == 0

    # Must match contracting T with reversed identities on both traced pairs.
    I_a = identity(idx_a.flip(), itags=["a", "a"])
    I_c = identity(idx_c.flip(), itags=["c", "c"])
    expected = contract(contract(I_a, T, axes=([0, 1], [0, 1])), I_c, axes=([0, 1], [0, 1]))

    assert math.isclose(result.item(), expected.item(), rel_tol=1e-10, abs_tol=1e-12)


def test_trace_su2_explicit_multi_pair():
    """Test SU(2) explicit multi-pair trace and verify order independence."""
    group = SU2Group()
    sectors = (Sector(0, 1), Sector(1, 2))

    idx_a = Index(Direction.OUT, group, sectors=sectors)
    idx_b = Index(Direction.IN,  group, sectors=sectors)
    idx_c = Index(Direction.OUT, group, sectors=sectors)
    idx_d = Index(Direction.IN,  group, sectors=sectors)

    T = Tensor.random([idx_a, idx_b, idx_c, idx_d], seed=8006, itags=["a", "b", "c", "d"])
    populate_random_weights(T, seed=8006)

    # Multi-pair trace with explicit axes
    traced_multi = trace(T, axes=[(0, 1), (2, 3)])
    assert traced_multi.is_scalar()

    # Sequential trace: first (0, 1), then (0, 1) [c, d shift to positions 0, 1]
    traced_seq1 = trace(trace(T, axes=(0, 1)), axes=(0, 1))
    assert traced_seq1.is_scalar()

    # Sequential trace in different order: first (2, 3), then (0, 1) [a, b shift to positions 0, 1]
    traced_seq2 = trace(trace(T, axes=(2, 3)), axes=(0, 1))
    assert traced_seq2.is_scalar()

    # All three methods must give the same scalar
    assert math.isclose(traced_multi.item(), traced_seq1.item(), rel_tol=1e-10, abs_tol=1e-12)
    assert math.isclose(traced_multi.item(), traced_seq2.item(), rel_tol=1e-10, abs_tol=1e-12)


def test_trace_su2_consistency_with_contract():
    """Test SU(2): contracting 3 indices at once equals contracting 2 then tracing 1."""
    group = SU2Group()
    sectors = (Sector(0, 1), Sector(1, 2))

    idx_b_out = Index(Direction.OUT, group, sectors=sectors)
    idx_c_out = Index(Direction.OUT, group, sectors=sectors)
    idx_d_out = Index(Direction.OUT, group, sectors=sectors)
    idx_a    = Index(Direction.OUT, group, sectors=sectors)
    idx_e    = Index(Direction.IN,  group, sectors=sectors)

    idx_b_in = Index(Direction.IN,  group, sectors=sectors)
    idx_c_in = Index(Direction.IN,  group, sectors=sectors)
    idx_d_in = Index(Direction.IN,  group, sectors=sectors)
    idx_f    = Index(Direction.OUT, group, sectors=sectors)
    idx_g    = Index(Direction.IN,  group, sectors=sectors)

    A = Tensor.random([idx_a, idx_b_out, idx_c_out, idx_d_out, idx_e],
                      seed=8003, itags=["a", "b", "c", "d", "e"])
    B = Tensor.random([idx_b_in, idx_c_in, idx_d_in, idx_f, idx_g],
                      seed=8004, itags=["b", "c", "d", "f", "g"])
    populate_random_weights(A, seed=8003)
    populate_random_weights(B, seed=8004)

    # Method 1: contract all 3 pairs at once
    direct = contract(A, B, axes=([1, 2, 3], [0, 1, 2]))

    # Method 2: contract 2, then trace the third
    partial = contract(A, B, axes=([1, 2], [0, 1]))
    # After contracting A's [b,c] with B's [b,c], the result has [a, d_out, e, d_in, f, g]
    # d_out is at position 1 (OUT), d_in is at position 3 (IN)
    traced  = trace(partial, axes=[(1, 3)])

    assert set(direct.data.keys()) == set(traced.data.keys())
    assert_physical_tensors_equal(direct, traced)
