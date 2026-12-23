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


"""Consistency of contraction with the other operations of the library.

Each test states an agreement between two routes through different functions:

- `contract` is linear in each operand, sesquilinear under `conj`, and commutes
  with `permute`.
- Contracting a pair equals leaving it free and tracing it, and tracing a pair
  equals contracting it with an identity.
- Scalars produced by contraction support arithmetic.
- `insert_index` at the far end equals inserting in front and permuting, and an
  outer product equals a contraction over inserted trivial indices.
- `contract` distributes over `oplus` on an axis that is not merged.
- `einsum` equals the stepwise `contract`, `trace` and `permute` it stands for.

Each operation on its own is tested under `tests/proto/operations`.
"""

import math

import pytest
import torch

from nicole import Direction, allclose, contract, einsum, identity, oplus, trace

from ..builders import (
    ABELIAN_GROUPS,
    GENERIC_GROUPS,
    GROUPS,
    align_itags,
    dense,
    operands,
    random_tensor,
    tolerance,
)
from ..utils import assert_charge_neutral

# Two operands paired by their shared letters: one pair of matrices, two pairs
# between 3rd-order tensors, and two pairs out of a 5th-order tensor.
CONTRACTIONS = ["ab,bc", "abc,bcd", "abcde,bdf"]


# =======================================================
#                  linearity of contract
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("subscripts", CONTRACTIONS)
def test_contract_distributes_over_addition(group_name, subscripts):
    """A (B + C) = A B + A C, and (A + B) C = A C + B C."""
    A, B = operands(group_name, subscripts, seed=1)
    A2, B2 = operands(group_name, subscripts, seed=3)
    tol = tolerance(A.dtype)

    assert allclose(contract(A, B + B2), contract(A, B) + contract(A, B2), **tol)
    assert allclose(contract(A + A2, B), contract(A, B) + contract(A2, B), **tol)


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("subscripts", CONTRACTIONS)
@pytest.mark.parametrize("alpha, dtype", [(2.5, torch.float64), (-0.5 + 1.5j, torch.complex128)],
                         ids=["real", "complex"])
def test_contract_is_homogeneous(group_name, subscripts, alpha, dtype):
    """(alpha A) B = alpha (A B) = A (alpha B)."""
    A, B = operands(group_name, subscripts, seed=5, dtype=dtype)
    scaled = alpha * contract(A, B)
    tol = tolerance(dtype)

    assert allclose(contract(alpha * A, B), scaled, **tol)
    assert allclose(contract(A, alpha * B), scaled, **tol)


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", [2, 3, 4])
def test_inner_product_is_sesquilinear(group_name, order):
    """<alpha A + beta B | C> = conj(alpha) <A|C> + conj(beta) <B|C>."""
    A, B, C = (random_tensor(group_name, order, seed=s, dtype=torch.complex128)
               for s in (7, 8, 9))
    alpha, beta = 1.5 - 0.5j, -0.8 + 0.3j

    def inner(X, Y):
        scalar = contract(X.conj(), Y)
        assert scalar.is_scalar()
        return scalar.item()

    combined = inner(alpha * A + beta * B, C)
    separate = alpha.conjugate() * inner(A, C) + beta.conjugate() * inner(B, C)
    assert abs(combined - separate) <= 1e-10 * max(1.0, abs(separate))


# =======================================================
#                   contract and permute
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize(
    "subscripts, perm",
    [
        ("abc,bd", [2, 0, 1]),
        ("abcd,bde", [2, 0, 1, 3]),
        ("abcde,bdf", [4, 0, 1, 3, 2]),
    ],
)
def test_contract_commutes_with_permute(group_name, subscripts, perm):
    """Permuting an operand before contracting it reorders the free axes of the
    result and leaves its values."""
    A, B = operands(group_name, subscripts, seed=11)
    direct = contract(A, B)
    permuted = contract(A.permute(perm), B)

    assert sorted(permuted.itags) == sorted(direct.itags)
    assert allclose(align_itags(permuted, direct.itags), direct, **tolerance(A.dtype))


# =======================================================
#                    contract and trace
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("subscripts", ["abc,bcd", "abcde,bcdfg"])
def test_contract_equals_partial_contract_then_trace(group_name, subscripts):
    """Contracting every shared pair at once equals contracting all but the last
    and tracing the pair left over."""
    A, B = operands(group_name, subscripts, seed=13)
    left, right = subscripts.split(",")
    shared = [letter for letter in left if letter in right]

    direct = contract(A, B)
    partial = contract(A, B, axes=([left.index(x) for x in shared[:-1]],
                                   [right.index(x) for x in shared[:-1]]))
    traced = trace(partial)

    assert_charge_neutral(traced)
    assert allclose(align_itags(traced, direct.itags), direct, **tolerance(A.dtype))


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("subscripts", ["aabc", "abacd", "abcadb"])
def test_trace_equals_contracting_with_identities(group_name, subscripts):
    """Tracing a pair equals contracting it with an identity, pair by pair."""
    (T,) = operands(group_name, subscripts, seed=15)
    traced = trace(T)

    stepwise = T
    for letter in sorted({x for x in subscripts if subscripts.count(x) == 2}):
        first = stepwise.itags.index(letter)
        second = stepwise.itags.index(letter, first + 1)
        ident = identity(stepwise.indices[first].flip(), itags=(letter, letter))
        stepwise = contract(stepwise, ident, axes=([first, second], [0, 1]))

    assert stepwise.itags == traced.itags
    assert allclose(stepwise, traced, **tolerance(T.dtype))


# =======================================================
#                         scalars
# =======================================================

@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_scalar_results_support_arithmetic(group_name):
    """Scalars from contractions add, subtract and scale as numbers do."""
    A, B = operands(group_name, "ab,ba", seed=17)
    s1, s2 = contract(A, B), contract(B, A)
    v1, v2 = s1.item(), s2.item()
    assert math.isclose(v1, v2, rel_tol=1e-10)

    for combined, expected in ((s1 + s2, v1 + v2), (s1 - s2, v1 - v2), (s1 * 2.0, 2.0 * v1)):
        assert combined.is_scalar()
        assert math.isclose(combined.item(), expected, rel_tol=1e-10, abs_tol=1e-12)


# =======================================================
#                insert_index and contract
# =======================================================

@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("order", [2, 3, 4, 6])
@pytest.mark.parametrize("last", [Direction.OUT, Direction.IN], ids=["last-out", "last-in"])
@pytest.mark.parametrize("inserted", [Direction.OUT, Direction.IN],
                         ids=["insert-out", "insert-in"])
def test_terminal_insert_equals_leading_insert_then_permute(group_name, order, last, inserted):
    """Inserting an index at the far end equals inserting it in front and
    permuting it to the end.

    A terminal insertion demotes the previous terminal edge to a leading role,
    which takes a recoupling phase. Equality checks that `Bridge.insert_edge`
    accounts for it through the R-symbol.
    """
    T = random_tensor(group_name, order, seed=19)
    if T.indices[-1].direction != last:
        T = T.conj()

    terminal = T.clone()
    terminal.insert_index(order, inserted, itag="x")
    leading = T.clone()
    leading.insert_index(0, inserted, itag="x")
    leading = leading.permute(list(range(1, order + 1)) + [0])

    assert terminal.itags == leading.itags
    assert allclose(terminal, leading, **tolerance(T.dtype))


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("subscripts, wide", [
    ("ab,cd", True), ("ab,cde", True), ("abc,ef", True), ("abc,def", "abd"),
])
def test_outer_product_equals_contraction_over_trivial_indices(group_name, subscripts, wide):
    """`contract` over no axes equals contracting a trivial index inserted at the
    end of one operand with one inserted in front of the other. Abelian indices
    carry many sectors, so that the product has many blocks."""
    A, B = operands(group_name, subscripts, seed=21, wide=group_name in ABELIAN_GROUPS and wide)
    outer = contract(A, B, axes=([], []))

    A_x, B_x = A.clone(), B.clone()
    A_x.insert_index(len(A.indices), Direction.OUT, itag="x")
    B_x.insert_index(0, Direction.IN, itag="x")
    mediated = contract(A_x, B_x, axes=(len(A.indices), 0))

    assert outer.itags == mediated.itags
    for X in (outer, mediated):
        assert_charge_neutral(X)
    assert allclose(outer, mediated, **tolerance(A.dtype))


# =======================================================
#                    oplus and contract
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("subscripts", ["ab,bc", "abc,bd"])
def test_contract_distributes_over_oplus(group_name, subscripts):
    """Contracting a direct sum over an axis that is not merged equals the direct
    sum of the contractions."""
    A, D = operands(group_name, subscripts, seed=23)
    (B,) = operands(group_name, subscripts.split(",")[0], seed=24, wide="a")
    summed = contract(oplus(A, B, axes="a"), D)
    separate = oplus(contract(A, D), contract(B, D), axes="a")
    assert summed.itags == separate.itags
    computed, expected = dense(summed, separate)
    assert torch.allclose(computed, expected, **tolerance(A.dtype))


# =======================================================
#            einsum and the stepwise operations
# =======================================================

def _outer(A, B):
    return contract(A, B, axes=([], []))


# Equation, and the stepwise route through `contract`, `trace` and `permute`.
# Operands pair by itag, since `operands` tags each axis by its letter.
_STEPWISE = [
    ("abc->cab", lambda A: A.permute([2, 0, 1])),
    ("abcd->dcba", lambda A: A.permute([3, 2, 1, 0])),
    ("aabc->bc", lambda A: trace(A)),
    ("abccde->abde", lambda A: trace(A)),
    ("abcadb->cd", lambda A: trace(A)),
    ("ab,bc->ac", lambda A, B: contract(A, B)),
    ("ab,bc->ca", lambda A, B: contract(A, B)),
    ("abc,cbd->ad", lambda A, B: contract(A, B)),
    ("abcd,cbe->ade", lambda A, B: contract(A, B)),
    ("ab,cd->acbd", _outer),
    ("ab,bc,cd->ad", lambda A, B, C: contract(contract(A, B), C)),
    ("abc,bde,dcf->aef", lambda A, B, C: contract(contract(A, B), C)),
    ("abc,bde,dcf,fg->aeg", lambda A, B, C, D: contract(contract(contract(A, B), C), D)),
    ("aabc,cd->bd", lambda A, B: contract(trace(A), B)),
]


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("equation, stepwise", _STEPWISE, ids=[e for e, _ in _STEPWISE])
def test_einsum_equals_the_stepwise_operations(group_name, equation, stepwise):
    """A generic einsum equals the sequence of contractions, traces and
    permutations it describes. Abelian einsum is checked against a dense
    reference in `test_einsum.py`."""
    inputs, output = equation.split("->")
    tensors = operands(group_name, inputs, seed=23)
    expected = align_itags(stepwise(*tensors), list(output))
    computed = einsum(equation, *tensors)

    assert computed.itags == tuple(output)
    assert_charge_neutral(computed)
    assert allclose(computed, expected, **tolerance(computed.dtype))
