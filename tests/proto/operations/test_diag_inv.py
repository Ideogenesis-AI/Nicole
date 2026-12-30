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


"""Tests for `diag`, which embeds diagonal blocks in a matrix, and `inv`, which
inverts a diagonal matrix.

Each function has two sections. The first pins down the arguments: itags, dtype
and device of `diag`, the label and the directions that `inv` accepts, and
every refusal. The second checks the output against the dense matrix, across
the Abelian and generic groups of `builders`: the dense `diag` is the diagonal
matrix of the values, each repeated over the irrep of its sector, and the dense
`inv` is the inverse of the dense input. `inv` is also an involution, and the
product of a matrix with its inverse is the identity.
"""

import pytest
import torch

# isort: off
from nicole import U1Group, ProductGroup
# isort: on

from nicole import Direction, Index, Sector, Tensor, contract, diag, inv

from ..builders import GENERIC_GROUPS, GROUPS, dense, make_group, operands, tolerance
from ..utils import assert_charge_neutral, assert_dtype_coherent

DIRECTIONS = [pytest.param(Direction.IN, id="in"), pytest.param(Direction.OUT, id="out")]


def _bond(group_name, direction=Direction.IN):
    """Index of several sectors, as a bond returned by a decomposition."""
    idx = operands(group_name, "ab")[0].indices[1]
    return idx if idx.direction == direction else idx.flip()


def _values(bond, seed=0, dtype=torch.float64):
    """Random diagonal values for every sector of `bond`, keyed as by `svd`."""
    gen = torch.Generator().manual_seed(seed)
    return {(s.charge, s.charge): (torch.rand(s.dim, generator=gen, dtype=torch.float64) + 0.5)
            .to(dtype) for s in bond.sectors}


def _dense_diagonal(values, bond):
    """Dense diagonal matrix of `values`, each repeated over the irrep of its
    sector, in the sorted order of the charges."""
    group = bond.group
    entries = [values[(q, q)].repeat_interleave(group.irrep_dim(q))
               for q in sorted(s.charge for s in bond.sectors)]
    return torch.diag(torch.cat(entries))


# =======================================================
#                     diag: arguments
# =======================================================

# itags, dtype and device

def test_diag_defaults():
    """The output is labeled `Diagonal`, has the itags `_bond_L` and `_bond_R`,
    and the indices `(bond.flip(), bond)`."""
    bond = _bond("U1")
    D = diag(_values(bond), bond)
    assert D.label == "Diagonal"
    assert D.itags == ("_bond_L", "_bond_R")
    assert D.indices == (bond.flip(), bond)


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_diag_takes_custom_itags(group_name):
    """A tuple of two itags names the output axes."""
    bond = _bond(group_name)
    assert diag(_values(bond), bond, itags=("left", "right")).itags == ("left", "right")


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize(
    "given, requested, expected",
    [
        (torch.float64, None, torch.float64),
        (torch.complex128, None, torch.complex128),
        (torch.float64, torch.float32, torch.float32),
        (torch.float64, torch.complex128, torch.complex128),
        (torch.float32, torch.float64, torch.float64),
    ],
)
def test_diag_dtype(group_name, given, requested, expected):
    """The dtype follows the values unless one is requested, and then reaches the
    blocks and the weights."""
    bond = _bond(group_name)
    values = _values(bond, dtype=given)
    D = diag(values, bond, dtype=requested)
    assert D.dtype == expected
    assert_dtype_coherent(D)
    for key, vec in values.items():
        block = D.data[key] if D.intw is None else D.data[key][..., 0]
        assert torch.allclose(block, torch.diag(vec).to(expected))


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_diag_places_blocks_on_the_requested_device(group_name):
    """A requested device reaches the blocks."""
    bond = _bond(group_name)
    D = diag(_values(bond), bond, device="cpu")
    assert D.device == torch.device("cpu")
    assert all(block.device == torch.device("cpu") for block in D.data.values())


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_diag_of_no_blocks(group_name):
    """No values give a diagonal tensor without blocks."""
    D = diag({}, _bond(group_name))
    assert D.data == {}
    assert D.label == "Diagonal"
    assert D.dtype == torch.float64


# refusals

@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize(
    "case, match",
    [
        ("matrix-values", "1-dimensional.*shape"),
        ("one-itag", "tuple of two strings"),
        ("list-of-itags", "tuple of two strings"),
    ],
)
def test_diag_rejects(group_name, case, match):
    """Values that are not vectors, and itags that are not a pair in a tuple, are
    refused."""
    bond = _bond(group_name)
    values = _values(bond)
    itags = None
    if case == "matrix-values":
        key = next(iter(values))
        values[key] = torch.diag(values[key])
    else:
        itags = ("only_one",) if case == "one-itag" else ["left", "right"]
    with pytest.raises(ValueError, match=match):
        diag(values, bond, itags=itags)


# =======================================================
#                    diag: correctness
# =======================================================

# dense reference

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128], ids=["float64", "complex128"])
def test_diag_matches_dense_reference(group_name, direction, dtype):
    """The dense output is the diagonal matrix of the values, each repeated over
    the irrep of its sector, so it conserves charge and has one block per
    sector."""
    bond = _bond(group_name, direction)
    values = _values(bond, seed=1, dtype=dtype)
    D = diag(values, bond, itags=("i", "j"))
    assert set(D.data) == set(values)
    assert_charge_neutral(D)
    (computed,) = dense(D)
    assert torch.allclose(computed, _dense_diagonal(values, bond), **tolerance(dtype))


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_diag_weights_are_the_square_roots_of_the_irrep_dimensions(group_name):
    """Each generic block has one component of weight `sqrt(irrep_dim(q))`."""
    bond = _bond(group_name)
    D = diag(_values(bond), bond)
    group = bond.group
    for (q, _), bridge in D.intw.items():
        assert bridge.num_components == 1
        assert bridge.num_external == 2
        assert bridge.weights.shape == (1, 1)
        expected = torch.sqrt(torch.tensor(group.irrep_dim(q), dtype=torch.float64))
        assert torch.allclose(bridge.weights[0, 0], expected, rtol=1e-12, atol=1e-14)


def test_diag_in_a_product_of_two_u1():
    """Keys of a product group pair a charge with itself."""
    group = ProductGroup([U1Group(), U1Group()])
    bond = Index(Direction.IN, group, (Sector((0, 0), 2), Sector((1, -1), 1)))
    values = {((0, 0), (0, 0)): torch.tensor([2.5, 1.2], dtype=torch.float64),
              ((1, -1), (1, -1)): torch.tensor([0.9], dtype=torch.float64)}
    D = diag(values, bond, itags=("i", "j"))
    (computed,) = dense(D)
    assert torch.allclose(computed, _dense_diagonal(values, bond))


# =======================================================
#                      inv: arguments
# =======================================================

# label and directions

def _matrix(blocks, label="Tensor", directions=(Direction.OUT, Direction.IN)):
    """U(1) matrix holding `blocks` by charge, with the given axis directions."""
    group = make_group("U1")
    bond = Index(Direction.IN, group, tuple(Sector(q, b.shape[0]) for q, b in blocks.items()))
    data = {(q, q): b.to(torch.float64) for q, b in blocks.items()}
    T = Tensor(indices=(bond.flip(), bond), itags=("i", "j"), data=data, dtype=torch.float64,
               label=label)
    if directions[0] == Direction.IN:
        T.invert(0)
    if directions[1] == Direction.OUT:
        T.invert(1)
    return T


@pytest.mark.parametrize("label", ["Diagonal", "Tensor"])
def test_inv_keeps_the_label(label):
    """A diagonal matrix inverts whatever its label, and keeps it."""
    D = _matrix({0: torch.diag(torch.tensor([2.0, 4.0])), 1: torch.diag(torch.tensor([1.0, 5.0]))},
                label=label)
    D_inv = inv(D)
    assert D_inv.label == label
    assert torch.allclose(
        D_inv.data[(0, 0)], torch.diag(torch.tensor([0.5, 0.25], dtype=torch.float64))
    )


@pytest.mark.parametrize(
    "directions",
    [(Direction.OUT, Direction.IN), (Direction.IN, Direction.IN), (Direction.OUT, Direction.OUT)],
    ids=["out-in", "in-in", "out-out"],
)
def test_inv_swaps_and_flips_the_indices(directions):
    """The inverse holds the flipped indices in swapped order, whatever the
    directions of the input, and its product with the input is the identity."""
    D = _matrix({-1: torch.diag(torch.tensor([1.5, 2.5])), 0: torch.diag(torch.tensor([2.0, 4.0])),
                 1: torch.tensor([[3.0]])}, label="Diagonal", directions=directions)
    D_inv = inv(D)
    assert D_inv.itags == ("j", "i")
    assert D_inv.indices == (D.indices[1].flip(), D.indices[0].flip())
    product = contract(D, D_inv, axes=(1, 0))
    for block in product.data.values():
        assert torch.allclose(block, torch.eye(block.shape[0], dtype=block.dtype), atol=1e-14)


def test_inv_inverts_values_just_above_machine_epsilon():
    """A value above machine epsilon still inverts."""
    small = torch.finfo(torch.float64).eps * 100
    D_inv = inv(_matrix({0: torch.diag(torch.tensor([small, 1.0]))}, label="Diagonal"))
    assert torch.allclose(
        D_inv.data[(0, 0)], torch.diag(torch.tensor([1 / small, 1.0], dtype=torch.float64))
    )


# refusals

@pytest.mark.parametrize(
    "case, error, match",
    [
        ("third-order", ValueError, "exactly 2 indices"),
        ("off-diagonal", ValueError, "non-zero off-diagonal elements"),
        ("non-square", ValueError, "square matrix blocks"),
        ("zero", ZeroDivisionError, r"zero elements.*diagonal positions \[1\]"),
        ("below-epsilon", ZeroDivisionError, r"zero elements.*diagonal positions \[0\]"),
    ],
)
def test_inv_rejects(case, error, match):
    """Tensors that are not matrices, matrices that are not diagonal or square,
    and diagonals with a zero, down to machine epsilon, are refused."""
    group = make_group("U1")
    if case == "third-order":
        idx = Index(Direction.OUT, group, (Sector(0, 2),))
        T = Tensor.random([idx, idx.flip(), idx], itags=["i", "j", "k"], seed=1)
    elif case == "off-diagonal":
        T = _matrix({0: torch.tensor([[1.0, 0.5], [0.0, 2.0]])})
    elif case == "non-square":
        rows = Index(Direction.OUT, group, (Sector(0, 2),))
        cols = Index(Direction.IN, group, (Sector(0, 3),))
        T = Tensor(indices=(rows, cols), itags=("i", "j"), data={(0, 0): torch.zeros(2, 3)})
    elif case == "zero":
        T = _matrix({0: torch.diag(torch.tensor([1.0, 0.0, 3.0]))}, label="Diagonal")
    else:
        eps = torch.finfo(torch.float64).eps
        T = _matrix({0: torch.diag(torch.tensor([eps / 10, 1.0]))}, label="Diagonal")
    with pytest.raises(error, match=match):
        inv(T)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_inv_rejects_a_zero_in_a_generic_diagonal(group_name):
    """A generic diagonal with a zero value is refused."""
    bond = _bond(group_name)
    values = _values(bond)
    key = next(iter(values))
    values[key][0] = 0.0
    with pytest.raises(ZeroDivisionError, match="zero elements"):
        inv(diag(values, bond))


# =======================================================
#                     inv: correctness
# =======================================================

# dense reference

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128], ids=["float64", "complex128"])
@pytest.mark.parametrize("label", ["Diagonal", "Tensor"])
def test_inv_matches_dense_reference(group_name, direction, dtype, label):
    """The dense inverse is the inverse of the dense matrix, and generic blocks
    keep their weights."""
    bond = _bond(group_name, direction)
    D = diag(_values(bond, seed=2, dtype=dtype), bond, itags=("i", "j"))
    D.label = label
    D_inv = inv(D)
    assert D_inv.dtype == dtype
    assert_charge_neutral(D_inv)
    computed, reference = dense(D_inv, D)
    assert torch.allclose(computed, torch.linalg.inv(reference), **tolerance(dtype))
    if D.intw is not None:
        for (q, r), bridge in D.intw.items():
            assert torch.equal(D_inv.intw[(r, q)].weights, bridge.weights)
            assert D_inv.intw[(r, q)] is not bridge


# laws

@pytest.mark.parametrize("group_name", GROUPS)
def test_inv_is_an_involution(group_name):
    """Inverting twice restores the matrix."""
    bond = _bond(group_name)
    D = diag(_values(bond, seed=3), bond, itags=("i", "j"))
    twice = inv(inv(D))
    assert twice.itags == D.itags
    assert twice.indices == D.indices
    computed, reference = dense(twice, D)
    assert torch.allclose(computed, reference, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("group_name", GROUPS)
def test_inv_times_the_matrix_is_the_identity(group_name):
    """Contracting a diagonal matrix with its inverse gives the identity on every
    sector."""
    bond = _bond(group_name)
    D = diag(_values(bond, seed=4), bond, itags=("i", "j"))
    product = contract(D, inv(D), axes=(1, 0))
    (computed,) = dense(product)
    assert torch.allclose(computed, torch.eye(computed.shape[0], dtype=computed.dtype),
                          atol=1e-13)
