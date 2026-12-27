# Copyright (C) 2025 Changkai Zhang.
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


"""Integration tests for end-to-end workflows."""

import math

import pytest
import torch

from nicole import (
    Direction,
    Index,
    Sector,
    Tensor,
    contract,
    decomp,
    identity,
    isometry,
)

# isort: off
from nicole import U1Group, Z2Group
# isort: on

from ..utils import assert_charge_neutral


def _u1(direction, *sectors):
    """A U1 index of `(charge, dim)` sectors."""
    return Index(direction, U1Group(), sectors=tuple(Sector(q, d) for q, d in sectors))


# =======================================================
#       construct, contract, decompose, reconstruct
# =======================================================

def test_workflow_construct_contract_svd_reconstruct():
    """Construct, contract, decompose by SVD and contract the factors back."""
    sectors = ((0, 3), (1, 2), (-1, 2))
    idx_a, idx_b, idx_c = (_u1(d, *sectors) for d in (Direction.OUT, Direction.IN, Direction.OUT))
    A = Tensor.random([idx_a, idx_b], seed=1, itags=["a", "b"])
    B = Tensor.random([idx_b.dual(), idx_c], seed=2, itags=["b", "c"])

    C = contract(A, B)
    assert_charge_neutral(C)
    U, S, Vh = decomp(C, axes=0, mode="SVD")
    for factor in (U, S, Vh):
        assert_charge_neutral(factor)

    reconstructed = contract(U, contract(S, Vh, axes=(1, 0)), axes=(1, 0))
    assert (C - reconstructed).norm() / C.norm() < 1e-12


@pytest.mark.parametrize("group", [U1Group(), Z2Group()], ids=["U1", "Z2"])
def test_workflow_ur_reconstructs_a_contraction(group):
    """A UR decomposition of a contracted matrix contracts back to it."""
    sectors = (Sector(0, 2), Sector(1, 1))
    idx1, idx2 = Index(Direction.OUT, group, sectors), Index(Direction.IN, group, sectors)
    A = Tensor.random([idx1, idx2], seed=1, itags=["a", "b"])
    B = Tensor.random([idx2.dual(), idx1], seed=2, itags=["b", "c"])
    C = contract(A, B)

    U, R = decomp(C, axes=0, mode="UR")
    assert (C - contract(U, R, axes=(1, 0))).norm() / C.norm() < 1e-12


def test_workflow_ur_of_a_single_large_sector():
    T = Tensor.random([_u1(Direction.OUT, (0, 10)), _u1(Direction.IN, (0, 10))],
                      seed=1, itags=["a", "b"])
    U, R = decomp(T, axes=0, mode="UR")
    assert (T - contract(U, R, axes=(1, 0))).norm() / T.norm() < 1e-12


# =======================================================
#                         networks
# =======================================================

def test_workflow_mps_like_contraction():
    """Contracting a three-site MPS leaves its physical indices."""
    phys = _u1(Direction.OUT, (0, 2), (1, 1))
    bond1 = _u1(Direction.OUT, (0, 3), (1, 2))
    bond2 = _u1(Direction.OUT, (0, 3), (1, 2))
    M1 = Tensor.random([phys, bond1], seed=1, itags=["p1", "b1"])
    M2 = Tensor.random([bond1.dual(), phys, bond2], seed=2, itags=["b1", "p2", "b2"])
    M3 = Tensor.random([bond2.dual(), phys], seed=3, itags=["b2", "p3"])

    M123 = contract(contract(M1, M2), M3)
    assert M123.itags == ("p1", "p2", "p3")
    assert_charge_neutral(M123)


def test_workflow_mpo_applied_to_a_state():
    """An MPO contracts with a state on the shared physical index."""
    phys = _u1(Direction.IN, (0, 2), (1, 1))
    bond = _u1(Direction.OUT, (0, 3))
    W = Tensor.random([phys.flip(), phys, bond], seed=1, itags=["p_out", "p", "b"])
    psi = Tensor.random([phys.flip(), bond], seed=2, itags=["p", "b"])

    applied = contract(W, psi)
    assert len(applied.indices) == 3
    assert_charge_neutral(applied)
    assert applied.norm() > 0


def test_workflow_contraction_order_does_not_matter():
    """A ring of three matrices contracts to the same scalar in either order."""
    idx = _u1(Direction.OUT, (0, 2))
    A = Tensor.random([idx, idx.dual()], seed=1, itags=["a", "b"])
    B = Tensor.random([idx, idx.dual()], seed=2, itags=["b", "c"])
    C = Tensor.random([idx, idx.dual()], seed=3, itags=["c", "a"])

    left = contract(contract(A, B), C)
    right = contract(A, contract(B, C))
    assert left.is_scalar() and right.is_scalar()
    assert math.isclose(left.item(), right.item(), rel_tol=1e-12)


def test_workflow_large_tensor_contraction():
    sectors = [(q, 2) for q in range(5)]
    idx1, idx2, idx3 = (_u1(d, *sectors) for d in (Direction.OUT, Direction.IN, Direction.OUT))
    A = Tensor.random([idx1, idx2], seed=1, itags=["a", "b"])
    B = Tensor.random([idx2.dual(), idx3], seed=2, itags=["b", "c"])

    C = contract(A, B)
    assert C.norm() > 0
    assert_charge_neutral(C)


# =======================================================
#                identities and isometries
# =======================================================

def test_workflow_identity_insertion_preserves_the_norm():
    idx = _u1(Direction.OUT, (0, 2), (1, 3))
    T = Tensor.random([idx, idx.dual()], seed=1, itags=["a", "b"])
    with_identity = contract(T, identity(idx, itags=("b", "c")))
    assert math.isclose(with_identity.norm(), T.norm())


def test_workflow_isometry_fuses_two_indices():
    """The fused index of an isometry is incoming by default."""
    iso = isometry(_u1(Direction.OUT, (0, 2), (1, 1)), _u1(Direction.OUT, (0, 1), (-1, 1)),
                   itags=("a", "b", "ab"))
    assert len(iso.indices) == 3
    assert iso.indices[2].direction == Direction.IN
    assert_charge_neutral(iso)
    assert iso.norm() > 0


# =======================================================
#                   chains of operations
# =======================================================

def test_workflow_permute_contract_permute():
    A = Tensor.random([_u1(Direction.OUT, (0, 2), (1, 2)), _u1(Direction.OUT, (0, 2), (-1, 2))],
                      seed=1, itags=["a", "b"])
    B = Tensor.random([A.indices[1].dual(), _u1(Direction.IN, (0, 2), (1, 2))],
                      seed=2, itags=["b", "c"])
    C = contract(A.permute([1, 0]), B).permute([1, 0])
    assert C.itags == ("c", "a")
    assert_charge_neutral(C)


def test_workflow_arithmetic_chain():
    idx = _u1(Direction.OUT, (0, 2), (1, 3))
    A, B, C = (Tensor.random([idx, idx.flip()], seed=s, itags=["a", "b"]) for s in (1, 2, 3))
    combined = 2 * A + 3 * B - 0.5 * C
    for key in combined.data:
        expected = 2 * A.data[key] + 3 * B.data[key] - 0.5 * C.data[key]
        assert torch.allclose(combined.data[key], expected)


def test_workflow_conjugation_flips_every_direction():
    idx_a, idx_b = _u1(Direction.OUT, (0, 2), (1, 2)), _u1(Direction.IN, (0, 2), (1, 2))
    T = Tensor.random([idx_a, idx_b], dtype=torch.complex128, seed=1, itags=["a", "b"])
    T_conj = T.conj()
    assert T_conj.dtype.is_complex
    assert T_conj.indices[0].direction == idx_a.direction.reverse()
    assert T_conj.indices[1].direction == idx_b.direction.reverse()


def test_workflow_retag_then_contract():
    idx = _u1(Direction.OUT, (0, 2))
    A = Tensor.random([idx, idx.dual()], seed=1, itags=["old1", "old2"])
    B = Tensor.random([idx.dual(), idx], seed=2, itags=["x", "y"])
    A.retag(["x", "z"])
    C = contract(A, B)
    assert set(C.itags) == {"z", "y"}
    assert_charge_neutral(C)


def test_workflow_norm_survives_permutation_and_conjugation():
    idx = _u1(Direction.OUT, (0, 2), (1, 3))
    T = Tensor.random([idx, idx.dual()], seed=1, itags=["a", "b"])
    norm = T.norm()
    swapped = T.permute([1, 0])
    for out in (swapped, swapped.permute([1, 0]), T.conj()):
        assert math.isclose(out.norm(), norm)


def test_workflow_mixed_dtypes_promote():
    idx = _u1(Direction.OUT, (0, 2))
    A = Tensor.random([idx, idx.flip()], dtype=torch.float32, seed=1, itags=["a", "b"])
    B = Tensor.random([idx, idx.flip()], dtype=torch.float64, seed=2, itags=["a", "b"])
    C = A + B
    assert C.dtype == torch.float64
    assert (C * (1 + 1j)).dtype.is_complex
