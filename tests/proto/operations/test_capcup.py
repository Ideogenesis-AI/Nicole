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


"""Tests for `capcup`, which inverts both directions of a bond between two
tensors.

`capcup(A, axis_a, B, axis_b)` inverts the bond on both sides and, for a generic
group, absorbs the Frobenius-Schur phase `(-1)^{2j}` of the bond into the
weights of `B` when both bond axes have the same role in their fusion trees,
both leading or both terminal.

The arguments section holds the refusals. The correctness section first checks
what changes: the directions of the bond, the keys and data of both tensors,
and the weights of `B`. It then checks the purpose of `capcup`: every
contraction over the bond is unchanged, for every position of the bond on
either operand, across the Abelian and generic groups of `builders`, and so is a
full contraction to a scalar.
"""

import pytest
import torch

# isort: off
from nicole import U1Group, ProductGroup
# isort: on

from nicole import Direction, Index, Sector, Tensor, capcup, contract

from ..builders import GENERIC_GROUPS, GROUPS, dense, make_group, operands, tolerance

# Orders of the two operands of a contraction over one bond. The bond takes
# every position on either operand.
ORDERS = [(2, 2), (3, 3), (4, 2)]

DIRECTIONS = [pytest.param("a", id="bond-out-in-A"), pytest.param("b", id="bond-in-in-A")]


def _bonded(group_name, order_a, order_b, axis_a, axis_b, bond, seed=0, small=False):
    """Two random tensors sharing one bond, tagged `bond`, at `axis_a` of the first
    and `axis_b` of the second, with every other itag distinct. `small` selects the
    small palettes, which exist for the generic groups only."""
    free = [letter for letter in "cdefghij" if letter != bond]
    letters_a = free[:order_a - 1]
    letters_b = free[order_a - 1:order_a + order_b - 2]
    letters_a.insert(axis_a, bond)
    letters_b.insert(axis_b, bond)
    A, B = operands(
        group_name, "".join(letters_a) + "," + "".join(letters_b), seed=seed, small=small
    )
    A.retag({bond: "bond"})
    B.retag({bond: "bond"})
    return A, B


def _positions(order_a, order_b):
    """Every pair of bond positions on two operands of the given orders."""
    return [(i, j) for i in range(order_a) for j in range(order_b)]


def _fs_phase(group_name, charge):
    """Frobenius-Schur phase `(-1)^{2j}` of the SU(2) part of `charge`."""
    twice_j = charge if group_name == "SU2" else charge[-1]
    return (-1) ** twice_j


# =======================================================
#                    capcup: arguments
# =======================================================

# refusals

def _refused(case):
    """Operands and axes that `capcup` refuses, by `case`."""
    if case == "mismatched-itags":
        A, B = _bonded("U1", 2, 2, 0, 0, "a")
        B.retag({"bond": "other"})
        return A, 0, B, 0
    group = make_group("U1")
    out = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    A = Tensor.random([out, out.flip()], seed=0, itags=["x", "y"])
    B = Tensor.random([out, out.flip()], seed=1, itags=["x", "y"])
    axis = 0 if case == "both-out" else 1
    return A, axis, B, axis


@pytest.mark.parametrize(
    "case, match",
    [
        ("mismatched-itags", "tags do not match"),
        ("both-out", "opposite directions"),
        ("both-in", "opposite directions"),
    ],
)
def test_capcup_rejects(case, match):
    """Bond axes of different itags, or of the same direction, are refused."""
    A, axis_a, B, axis_b = _refused(case)
    with pytest.raises(ValueError, match=match):
        capcup(A, axis_a, B, axis_b)


def test_capcup_rejects_an_axis_out_of_range():
    """An axis past the end of a tensor is refused."""
    A, B = _bonded("U1", 2, 2, 0, 0, "a")
    with pytest.raises(IndexError):
        capcup(A, 99, B, 0)


# =======================================================
#                   capcup: correctness
# =======================================================

# directions, keys and data

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("axis_a, axis_b", _positions(3, 3))
def test_capcup_inverts_the_bond_only(group_name, axis_a, axis_b):
    """Both bonds become their duals, keys carry the dual charges there, the
    other indices stay, `A` keeps its blocks and weights, and `B` keeps its
    blocks."""
    A, B = _bonded(group_name, 3, 3, axis_a, axis_b, "a", seed=1)
    group = A.indices[0].group
    before_a, before_b = A.clone(), B.clone()
    assert capcup(A, axis_a, B, axis_b) is None

    for T, before, axis in ((A, before_a, axis_a), (B, before_b, axis_b)):
        for i, (old, new) in enumerate(zip(before.indices, T.indices)):
            assert new == (old.dual() if i == axis else old)
        for key, block in before.data.items():
            new_key = tuple(group.dual(q) if i == axis else q for i, q in enumerate(key))
            assert torch.equal(T.data[new_key], block)
            if T.intw is not None and T is A:
                assert torch.equal(T.intw[new_key].weights, before.intw[key].weights)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("axis_a, axis_b", [(0, 0), (0, 2), (2, 0), (2, 2), (1, 2), (1, 0)])
def test_capcup_phase_follows_the_roles_of_the_bond_axes(group_name, axis_a, axis_b):
    """The weights of `B` take the Frobenius-Schur phase of the bond if and only
    if both bond axes are leading or both are terminal."""
    A, B = _bonded(group_name, 3, 3, axis_a, axis_b, "a", seed=2)
    group = B.indices[0].group
    weights = {key: bridge.weights.clone() for key, bridge in B.intw.items()}
    capcup(A, axis_a, B, axis_b)

    same_role = (axis_a == 2) == (axis_b == 2)
    for key, old in weights.items():
        phase = _fs_phase(group_name, key[axis_b]) if same_role else 1
        new_key = tuple(group.dual(q) if i == axis_b else q for i, q in enumerate(key))
        assert torch.equal(B.intw[new_key].weights, old * phase)


# contractions over the bond

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize(
    "order_a, order_b, axis_a, axis_b",
    [(m, n, i, j) for m, n in ORDERS for i, j in _positions(m, n)],
)
@pytest.mark.parametrize("bond", DIRECTIONS)
def test_capcup_preserves_the_contraction(group_name, order_a, order_b, axis_a, axis_b, bond):
    """Contracting over the bond gives the same tensor before and after `capcup`,
    wherever the bond sits on either operand and whichever way it points."""
    A, B = _bonded(group_name, order_a, order_b, axis_a, axis_b, bond, seed=3)
    before = contract(A, B, axes=(axis_a, axis_b))
    capcup(A, axis_a, B, axis_b)
    after = contract(A, B, axes=(axis_a, axis_b))
    assert after.itags == before.itags
    computed, expected = dense(after, before)
    assert torch.allclose(computed, expected, **tolerance(A.dtype))


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("axis_a", [0, 2, 4], ids=["first", "middle", "last"])
@pytest.mark.parametrize("axis_b", [0, 1])
@pytest.mark.parametrize("bond", DIRECTIONS)
def test_capcup_preserves_a_fifth_order_contraction(group_name, axis_a, axis_b, bond):
    """A fifth-order tensor contracted with a matrix over the bond is unchanged by
    `capcup`, with the bond first, in the middle or last on the fifth-order side."""
    A, B = _bonded(
        group_name, 5, 2, axis_a, axis_b, bond, seed=5, small=group_name in GENERIC_GROUPS
    )
    before = contract(A, B, axes=(axis_a, axis_b))
    capcup(A, axis_a, B, axis_b)
    after = contract(A, B, axes=(axis_a, axis_b))
    assert after.itags == before.itags
    computed, expected = dense(after, before)
    assert torch.allclose(computed, expected, **tolerance(A.dtype))


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("letters_b", ["acd", "cad", "dca"])
@pytest.mark.parametrize("bond", ["a", "d"], ids=["leading-in-A", "terminal-in-A"])
def test_capcup_preserves_a_full_contraction(group_name, letters_b, bond):
    """Contracting every axis to a scalar gives the same value before and after
    `capcup` on one of the pairs, wherever it sits on either operand."""
    A, B = operands(group_name, "acd," + letters_b, seed=4)
    before = contract(A, B).item()
    capcup(A, A.itags.index(bond), B, B.itags.index(bond))
    assert contract(A, B).item() == pytest.approx(before, rel=1e-10, abs=1e-12)


def test_capcup_in_a_product_of_two_u1():
    """U1xU1 bonds invert component-wise, and order-3 contractions over them are unchanged."""
    group = ProductGroup([U1Group(), U1Group()])
    bond = Index(Direction.OUT, group, sectors=(Sector((0, 0), 2), Sector((1, -1), 1),
                                                Sector((-1, 1), 1)))
    free_a = Index(Direction.IN, group, sectors=(Sector((0, 0), 1), Sector((1, -1), 2)))
    free_b = Index(Direction.OUT, group, sectors=(Sector((0, 0), 2), Sector((1, -1), 1)))
    A = Tensor.random([bond, free_a, free_b], seed=5, itags=["bond", "x", "y"])
    B = Tensor.random([bond.flip(), free_b, free_a], seed=6, itags=["bond", "z", "w"])
    keys = set(A.data)
    before = contract(A, B)
    capcup(A, 0, B, 0)
    assert set(A.data) == {((-q[0], -q[1]), *rest) for q, *rest in keys}
    computed, expected = dense(contract(A, B), before)
    assert torch.allclose(computed, expected)
