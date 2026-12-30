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


"""Tests for `identity`, `isometry` and `isometry_n`.

Each function has an arguments section, with its itags, dtype, directions and
refusals, and a correctness section built on dense references over every group
of `builders`. In the dense form, `identity` is the identity matrix on the
states of its index, and `isometry` and `isometry_n` are square unitary matrices
from the product of their unfused indices to the fused one. Generic blocks carry
one component whose weight is the square root of the irrep dimension of the
fused charge, which makes those dense forms orthonormal.
"""

import math

import pytest
import torch

# isort: off
from nicole import U1Group, Z2Group, SU2Group
# isort: on

from nicole import (
    Direction,
    Index,
    Sector,
    Tensor,
    contract,
    identity,
    isometry,
    isometry_n,
)

from ..builders import ABELIAN_GROUPS, GENERIC_GROUPS, GROUPS, dense, make_index, tolerance

OUT, IN = Direction.OUT, Direction.IN

DTYPES = [torch.float32, torch.float64, torch.complex64, torch.complex128]


def _parts(group_name, count, directions=(OUT, IN, OUT, IN)):
    """`count` palette indices of `group_name` with the given directions."""
    return [make_index(group_name, letter, direction)
            for letter, direction in zip("abcd", directions[:count])]


def _assert_unitary(T, tol):
    """The dense form of `T`, with every axis but the last flattened, is a
    square unitary matrix."""
    (array,) = dense(T)
    matrix = array.reshape(-1, array.shape[-1])
    assert matrix.shape[0] == matrix.shape[1]
    eye = torch.eye(matrix.shape[1], dtype=matrix.dtype)
    assert torch.allclose(matrix.mH @ matrix, eye, **tol)
    assert torch.allclose(matrix @ matrix.mH, eye, **tol)


def _assert_unit_weights(T):
    """Each generic block has one component of weight `sqrt(irrep_dim)` of its
    last charge."""
    group = T.indices[0].group
    for key, bridge in T.intw.items():
        assert bridge.num_components == 1
        assert T.data[key].shape[-1] == 1
        assert math.isclose(bridge.weights[0, 0].real.item(),
                            math.sqrt(group.irrep_dim(key[-1])), rel_tol=1e-6)


def _u1(*sectors, direction=OUT):
    """U(1) index with sectors given as `(charge, dim)` pairs."""
    return Index(direction, U1Group(), tuple(Sector(q, d) for q, d in sectors))


# =======================================================
#                   identity: arguments
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("direction", [OUT, IN])
def test_identity_pairs_the_index_with_its_flip(group_name, direction):
    """The axes are the index and its flip, tagged `_init_` by default."""
    idx = make_index(group_name, "a", direction)
    ident = identity(idx)
    assert ident.indices == (idx, idx.flip())
    assert ident.itags == ("_init_", "_init_")
    assert identity(idx, itags=("p", "p_dual")).itags == ("p", "p_dual")


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_identity_dtype(group_name, dtype):
    """Blocks and weights take the requested dtype."""
    ident = identity(make_index(group_name, "a"), dtype=dtype)
    assert ident.dtype == dtype
    assert all(block.dtype == dtype for block in ident.data.values())
    if ident.intw is not None:
        assert all(bridge.weights.dtype == dtype for bridge in ident.intw.values())


def test_identity_accepts_an_explicit_device():
    """An explicit device holds every block."""
    ident = identity(_u1((0, 2), (1, 2)), device="cpu")
    assert ident.device == torch.device("cpu")
    assert all(block.device.type == "cpu" for block in ident.data.values())


# =======================================================
#                  identity: correctness
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("direction", [OUT, IN])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_identity_is_the_dense_identity(group_name, direction, dtype):
    """In the dense form, `identity` is the identity matrix on every state, so
    its squared norm counts the states."""
    idx = make_index(group_name, "a", direction, wide=True)
    ident = identity(idx, dtype=dtype, itags=("a", "b"))
    (array,) = dense(ident)
    assert torch.allclose(array, torch.eye(idx.num_states, dtype=dtype))
    assert math.isclose(ident.norm() ** 2, idx.num_states, rel_tol=1e-12)


@pytest.mark.parametrize("group_name", GROUPS)
def test_identity_blocks(group_name):
    """One diagonal block per sector holds the identity matrix; generic blocks
    add one component of weight `sqrt(irrep_dim)`."""
    idx = make_index(group_name, "a", wide=True)
    ident = identity(idx)
    assert set(ident.data) == {(q, q) for q in idx.charges()}
    for (q, _), block in ident.data.items():
        eye = torch.eye(idx.sector_dim_map()[q], dtype=block.dtype)
        assert torch.equal(block, eye if ident.intw is None else eye.unsqueeze(-1))
    if group_name in GENERIC_GROUPS:
        assert all(bridge.om_dimension == 1 for bridge in ident.intw.values())
        _assert_unit_weights(ident)
    else:
        assert ident.intw is None


@pytest.mark.parametrize("group_name", GROUPS)
def test_identity_is_neutral_under_contraction(group_name):
    """Contracting a tensor with `identity` on one axis leaves it unchanged."""
    a, b = _parts(group_name, 2)
    T = Tensor.random([a, b], seed=1, itags=["a", "b"])
    applied = contract(T, identity(b.flip(), itags=("b", "c")))
    applied.retag({"c": "b"})
    computed, expected = dense(applied, T)
    assert torch.allclose(computed, expected)


@pytest.mark.parametrize(
    "group, sectors, norm_squared",
    [
        (SU2Group(), ((1, 2),), 2 * 2),
        (SU2Group(), ((0, 1),), 1),
        (SU2Group(), ((1, 2), (2, 3), (3, 4)), 2 * 2 + 3 * 3 + 4 * 4),
    ],
    ids=["spin-half", "spin-zero", "several-spins"],
)
def test_identity_norm_examples(group, sectors, norm_squared):
    """Worked examples of the squared norm, the sum of `dim * irrep_dim`."""
    idx = Index(OUT, group, tuple(Sector(q, d) for q, d in sectors))
    assert math.isclose(identity(idx).norm() ** 2, norm_squared, rel_tol=1e-12)


# =======================================================
#                   isometry: arguments
# =======================================================

def test_isometry_itags():
    """Itags default to `_init_` and are kept when given."""
    a, b = _parts("U1", 2)
    assert isometry(a, b).itags == ("_init_",) * 3
    assert isometry(a, b, itags=("a", "b", "ab")).itags == ("a", "b", "ab")


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_isometry_dtype(group_name, dtype):
    """Blocks and weights take the requested dtype."""
    V = isometry(*_parts(group_name, 2), dtype=dtype)
    assert V.dtype == dtype
    assert all(block.dtype == dtype for block in V.data.values())
    if V.intw is not None:
        assert all(bridge.weights.dtype == dtype for bridge in V.intw.values())


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("first", [OUT, IN])
def test_isometry_fused_direction(group_name, first):
    """The fused index points opposite to the first index by default, or as given,
    and the unfused indices are kept."""
    a, b = _parts(group_name, 2, (first, IN))
    assert isometry(a, b).indices[2].direction == first.reverse()
    for direction in (OUT, IN):
        V = isometry(a, b, fused_direction=direction)
        assert V.indices[:2] == (a, b)
        assert V.indices[2].direction == direction


def test_isometry_rejects_different_groups():
    """Both indices must have the same group."""
    a = _u1((0, 2))
    b = Index(OUT, Z2Group(), (Sector(0, 2),))
    with pytest.raises(ValueError, match="same symmetry group"):
        isometry(a, b)


# =======================================================
#                  isometry: correctness
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("directions", [(OUT, OUT), (OUT, IN), (IN, IN)])
@pytest.mark.parametrize("fused", [OUT, IN])
def test_isometry_is_unitary(group_name, directions, fused):
    """The dense isometry is a square unitary matrix from the product of the two
    indices to the fused one."""
    a, b = _parts(group_name, 2, directions)
    V = isometry(a, b, itags=("a", "b", "f"), fused_direction=fused)
    _assert_unitary(V, tolerance(V.dtype))
    assert math.isclose(V.norm() ** 2, a.num_states * b.num_states, rel_tol=1e-12)


@pytest.mark.parametrize("group_name", GROUPS)
def test_isometry_blocks_select_rows(group_name):
    """Each block holds zeros and ones, and sends each product multiplet to one
    multiplet of the fused index; generic blocks have unit weights."""
    V = isometry(*_parts(group_name, 2))
    for block in V.data.values():
        matrix = block.reshape(block.shape[0] * block.shape[1], -1)
        assert torch.all((matrix == 0) | (matrix == 1))
        assert torch.all(matrix.sum(dim=1) == 1)
        assert torch.all(matrix.sum(dim=0) <= 1)
    if group_name in GENERIC_GROUPS:
        _assert_unit_weights(V)


@pytest.mark.parametrize(
    "first, second, keys",
    [
        (((1, 2),), ((1, 2),), {(1, 1, 0), (1, 1, 2)}),
        (((1, 2), (2, 3)), ((1, 2), (2, 3)),
         {(1, 1, 0), (1, 1, 2), (1, 2, 1), (1, 2, 3), (2, 1, 1), (2, 1, 3),
          (2, 2, 0), (2, 2, 2), (2, 2, 4)}),
    ],
    ids=["half-half", "shared-channels"],
)
def test_isometry_su2_examples(first, second, keys):
    """Every fusion channel has a block, and pairs fusing to the same spin share
    its fused sector."""
    a = Index(IN, SU2Group(), tuple(Sector(q, d) for q, d in first))
    b = Index(IN, SU2Group(), tuple(Sector(q, d) for q, d in second))
    V = isometry(a, b)
    assert set(V.data) == keys
    fused = V.indices[2].sector_dim_map()
    for (qa, qb, qf), block in V.data.items():
        assert block.shape == (a.sector_dim_map()[qa], b.sector_dim_map()[qb], fused[qf], 1)


def test_isometry_u1_dimensions():
    """The fused U(1) index holds every product state."""
    V = isometry(_u1((0, 2), (1, 3)), _u1((0, 4), (-1, 5)))
    assert V.indices[2].dim == 2 * 4 + 2 * 5 + 3 * 4 + 3 * 5


# =======================================================
#                  isometry_n: arguments
# =======================================================

def test_isometry_n_itags():
    """Itags default to `_init_`, and must count every axis when given."""
    parts = _parts("U1", 3)
    assert isometry_n(parts).itags == ("_init_",) * 4
    assert isometry_n(parts, itags=("a", "b", "c", "f")).itags == ("a", "b", "c", "f")
    for itags in (("a", "b"), ("a", "b", "c", "d", "e")):
        with pytest.raises(ValueError, match="itags must have length 4"):
            isometry_n(parts, itags=itags)


@pytest.mark.parametrize("parts", [[], [_u1((0, 2))]], ids=["none", "one"])
def test_isometry_n_rejects_fewer_than_two_indices(parts):
    """At least two indices are fused."""
    with pytest.raises(ValueError, match="at least 2 indices"):
        isometry_n(parts)


def test_isometry_n_rejects_different_groups():
    """Every index must have the same group."""
    with pytest.raises(ValueError, match="same symmetry group"):
        isometry_n([_u1((0, 2)), Index(OUT, Z2Group(), (Sector(0, 2),))])


@pytest.mark.parametrize("dtype", DTYPES)
def test_isometry_n_dtype(dtype):
    """Blocks take the requested dtype."""
    assert isometry_n(_parts("U1", 2), dtype=dtype).dtype == dtype


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("count", [2, 3])
def test_isometry_n_directions(group_name, count):
    """Unfused axes flip the given indices, and the fused axis points as asked,
    outward by default."""
    parts = _parts(group_name, count)
    assert isometry_n(parts).indices[-1].direction == OUT
    for direction in (OUT, IN):
        W = isometry_n(parts, direction=direction)
        assert W.indices[:count] == tuple(index.flip() for index in parts)
        assert W.indices[-1].direction == direction


# =======================================================
#                 isometry_n: correctness
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("direction", [OUT, IN])
def test_isometry_n_is_unitary(group_name, count, direction):
    """The dense isometry is a square unitary matrix from the product of the
    indices to the fused one."""
    parts = _parts(group_name, count)
    W = isometry_n(parts, itags=tuple("abc"[:count]) + ("f",), direction=direction)
    _assert_unitary(W, tolerance(W.dtype))
    assert math.isclose(W.norm() ** 2, math.prod(p.num_states for p in parts), rel_tol=1e-12)


@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
def test_isometry_n_of_four_abelian_indices_is_unitary(group_name):
    """Abelian isometries fuse any number of indices."""
    W = isometry_n(_parts(group_name, 4), itags=("a", "b", "c", "d", "f"))
    _assert_unitary(W, tolerance(W.dtype))


@pytest.mark.parametrize("group_name", GROUPS)
def test_isometry_n_of_two_indices_is_the_isometry_of_their_flips(group_name):
    """With two indices, `isometry_n` matches `isometry` of the flipped indices."""
    a, b = _parts(group_name, 2)
    W = isometry_n([a, b], itags=("a", "b", "f"))
    V = isometry(a.flip(), b.flip(), itags=("a", "b", "f"), fused_direction=OUT)
    assert W.indices == V.indices
    computed, expected = dense(W, V)
    assert torch.allclose(computed, expected)


def test_isometry_n_fuses_in_the_given_order():
    """Rows of the fused index run over the indices in their given order, the
    first slowest, whatever their dimensions."""
    W = isometry_n([_u1((0, 3)), _u1((0, 2)), _u1((0, 1), (1, 2))])
    block = W.data[(0, 0, 0, 0)]
    assert block.shape == (3, 2, 1, 6)
    assert torch.equal(block, torch.eye(6, dtype=block.dtype).reshape(3, 2, 1, 6))
