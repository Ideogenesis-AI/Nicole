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


"""Unitarity of the isometries `isometry` and `isometry_n` under contraction.

- Contracting an isometry with its conjugate over the inputs leaves the identity
  of the fused index, for every choice of input directions.
- Fusing indices of a tensor with an isometry and unfusing them restores it.
- Contraction with an isometry is linear.
"""

import itertools

import pytest
import torch

from nicole import (
    Direction,
    Index,
    Sector,
    Tensor,
    allclose,
    contract,
    identity,
    isometry,
    isometry_n,
)

from ..builders import GROUPS, operands, tolerance
from ..utils import assert_charge_neutral, populate_random_weights

OUT, IN = Direction.OUT, Direction.IN


def _inputs(group_name, directions):
    """Indices from the palette of a group, with the given directions. From four
    inputs on, each keeps two sectors of dimension one, since the fused index
    grows as the product of the inputs."""
    T = operands(group_name, "abcde"[:len(directions)], components=None)[0]
    indices = []
    for idx, d in zip(T.indices, directions):
        if len(directions) >= 4:
            idx = Index(idx.direction, idx.group,
                        sectors=tuple(Sector(s.charge, 1) for s in idx.sectors[:2]))
        indices.append(idx if idx.direction == d else idx.flip())
    return indices


def _assert_identity_on_fused(V, n):
    """The conjugate of `V` contracted with `V` over its `n` inputs is the identity
    of the fused index."""
    X = contract(V.conj(), V, axes=(list(range(n)), list(range(n))))
    assert len(X.indices) == 2
    assert_charge_neutral(X)
    expected = identity(X.indices[0], itags=X.itags, dtype=X.dtype)
    assert allclose(X, expected, rtol=1e-10, atol=1e-12)


# =======================================================
#                      orthonormality
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("directions", list(itertools.product([OUT, IN], repeat=2)),
                         ids=lambda d: "".join("o" if x == OUT else "i" for x in d))
def test_isometry_is_orthonormal(group_name, directions):
    """V^H V is the identity of the fused index for every pair of directions."""
    V = isometry(*_inputs(group_name, directions), itags=("a", "b", "f"))
    _assert_identity_on_fused(V, 2)


_N_DIRECTIONS = (
    list(itertools.product([OUT, IN], repeat=3))
    + [(OUT,) * 4, (OUT, IN, OUT, IN), (IN, OUT, IN, OUT), (IN,) * 4]
    + [(OUT,) * 5, (OUT, IN, OUT, IN, OUT), (IN,) * 5]
)


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("directions", _N_DIRECTIONS,
                         ids=lambda d: "".join("o" if x == OUT else "i" for x in d))
def test_isometry_n_is_orthonormal(group_name, directions):
    """V^H V is the identity of the fused index for 3, 4 and 5 inputs."""
    n = len(directions)
    V = isometry_n(_inputs(group_name, directions), itags=list("abcde"[:n]) + ["f"])
    _assert_identity_on_fused(V, n)


# =======================================================
#                    fusion round trip
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", [3, 4, 5])
def test_isometry_fusion_round_trip(group_name, order):
    """Fusing the first two axes of a tensor with `isometry` and unfusing them
    restores the tensor."""
    (A,) = operands(group_name, "abcde"[:order], seed=1)
    V = isometry(A.indices[0], A.indices[1], itags=("a", "b", "f"))

    fused = contract(V.conj(), A, axes=([0, 1], [0, 1]))
    assert len(fused.indices) == order - 1
    unfused = contract(V, fused, axes=(2, 0))

    for X in (fused, unfused):
        assert_charge_neutral(X)
    assert allclose(unfused, A, **tolerance(A.dtype))


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("n, order", [(3, 4), (4, 5), (3, 5)])
def test_isometry_n_fusion_round_trip(group_name, n, order):
    """Fusing the first `n` axes of a tensor with `isometry_n` and unfusing them
    restores the tensor. The inputs of V are flipped against its indices, so V
    fuses and its conjugate unfuses."""
    (A,) = operands(group_name, "abcde"[:order], seed=2)
    V = isometry_n(A.indices[:n], itags=list(A.itags[:n]) + ["f"])

    fused = contract(V, A, axes=(list(range(n)), list(range(n))))
    assert len(fused.indices) == order - n + 1
    unfused = contract(V.conj(), fused, axes=(n, 0))

    for X in (fused, unfused):
        assert_charge_neutral(X)
    assert allclose(unfused, A, **tolerance(A.dtype))


# =======================================================
#                        linearity
# =======================================================

def _on_fused(group_name, V, order, seed, dtype):
    """Random tensor whose first index pairs with the fused index of V."""
    rest = operands(group_name, "cde", components=None)[0].indices[:order - 1]
    T = Tensor.random([V.indices[2].flip(), *rest], seed=seed, dtype=dtype,
                      itags=["f"] + list("cde"[:order - 1]))
    if T.intw is not None:
        populate_random_weights(T, seed=seed + 1000)
    return T


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", [2, 3, 4])
def test_contraction_with_isometry_is_linear(group_name, order):
    """V (A + B) = V A + V B, and V (alpha A) = alpha (V A)."""
    a, b = _inputs(group_name, (OUT, OUT))
    V = isometry(a, b, itags=("a", "b", "f"), dtype=torch.complex128)
    A = _on_fused(group_name, V, order, seed=3, dtype=torch.complex128)
    B = _on_fused(group_name, V, order, seed=4, dtype=torch.complex128)
    alpha = 2.5 - 1.0j
    tol = tolerance(torch.complex128)

    VA = contract(V, A, axes=(2, 0))
    assert allclose(contract(V, A + B, axes=(2, 0)), VA + contract(V, B, axes=(2, 0)), **tol)
    assert allclose(contract(V, alpha * A, axes=(2, 0)), alpha * VA, **tol)
