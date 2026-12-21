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


"""Tests for the einsum function.

The first section pins down how an equation is read: which itags the result
carries, which inputs are refused and with what message, and how the operands
are promoted. The second states what an equation computes, over one table of
permutations, traces and contractions:

- Abelian results equal the blockwise `torch.einsum` of the operands, and
  generic results the `torch.einsum` of their dense expansion through the CG
  bases of `yuzuha`.
- Generic results are unchanged by reversing the output and permuting back, and
  by reversing the order of the operands.

Agreement of einsum with the `contract`, `trace` and `permute` calls it
dispatches to lives in `tests/proto/integration/test_consistency.py`.
"""

import pytest
import torch

from nicole import Direction, Index, Sector, Tensor, U1Group, allclose, einsum

from ..builders import (
    ABELIAN_GROUPS,
    GENERIC_GROUPS,
    assert_matches_reference,
    blockwise_einsum,
    dense_einsum,
    inverse,
    operands,
    random_tensor,
    tolerance,
)
from ..utils import assert_charge_neutral, assert_dtype_coherent

# Equations of every kind that einsum dispatches, by the operation they exercise.
PERMUTATIONS = [
    pytest.param("ab->ab", id="identity"),
    pytest.param("ab->ba", id="transpose"),
    pytest.param("abc->cab", id="cycle"),
    pytest.param("abcd->dcba", id="reverse-4"),
    pytest.param("abcdef->fdbeca", id="shuffle-6"),
]
TRACES = [
    pytest.param("aa->", id="full"),
    pytest.param("aabc->bc", id="leading"),
    pytest.param("aabc->cb", id="leading-permuted"),
    pytest.param("abccde->abde", id="middle-6"),
    pytest.param("aabb->", id="two-pairs"),
    pytest.param("abcadb->dc", id="interleaved"),
]
CONTRACTIONS = [
    pytest.param("ab,bc->ac", id="matmul"),
    pytest.param("ab,bc->ca", id="matmul-permuted"),
    pytest.param("ab,ba->", id="scalar"),
    pytest.param("ab,cd->abcd", id="outer"),
    pytest.param("ab,cd->cdab", id="outer-permuted"),
    pytest.param("abc,cbd->ad", id="crossed-pairs"),
    pytest.param("abcd,cbe->ade", id="crossed-4x3"),
    pytest.param("ab,bc,cd->ad", id="chain"),
    pytest.param("abc,bde,dcf->aef", id="chain-crossed"),
    pytest.param("abcd,bedf,efgh->acgh", id="chain-4"),
    pytest.param("abc,bde,dcf,fg->aeg", id="four-operands"),
    pytest.param("aabc,cd->bd", id="trace-then-contract"),
    pytest.param("ab,bccd->ad", id="trace-in-second"),
]
EQUATIONS = PERMUTATIONS + TRACES + CONTRACTIONS
MULTI_OPERAND = CONTRACTIONS


def _evaluate(group_name, equation, dtype=torch.float64, seed=0):
    """Operands of `equation` and its einsum."""
    tensors = operands(group_name, equation.split("->")[0], seed=seed, dtype=dtype)
    return tensors, einsum(equation, *tensors)


# =======================================================
#                    einsum: arguments
# =======================================================

# output itags

@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize("equation", EQUATIONS)
def test_einsum_result_carries_the_output_itags(group_name, equation):
    """The result has one axis per output letter, tagged with the itag of the
    input axis of that letter, and conserves charge."""
    _, T = _evaluate(group_name, equation)
    output = equation.split("->")[1]
    assert T.itags == tuple(output)
    assert_charge_neutral(T)
    if not output:
        assert T.is_scalar()


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_einsum_letters_are_independent_of_itags(group_name):
    """Subscript letters only name the axes of the equation: the result carries
    the itags of the operands, whatever letters stand for them."""
    A, B = operands(group_name, "ab,bc", seed=4)
    expected = einsum("ab,bc->ca", A, B)

    relabeled = einsum("xy,yz->zx", A, B)
    assert relabeled.itags == ("c", "a")
    assert allclose(relabeled, expected)

    (T,) = operands(group_name, "aabc", seed=5)
    T.retag(["x", "y", "b", "c"])
    traced = einsum("iibc->cb", T)
    assert traced.itags == ("c", "b")


# storage

def test_einsum_permutation_shares_storage_with_its_input():
    """A pure permutation returns permuted views of the input blocks, as
    `Tensor.permute` does."""
    (A,) = operands("U1", "ab", seed=13)
    transposed = einsum("ab->ba", A)

    for key, block in transposed.data.items():
        source = A.data[(key[1], key[0])]
        assert block.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()


# refusals

def _error_case(case, group_name):
    """Equation and operands of one refused einsum."""
    T = random_tensor(group_name, 2, seed=11)
    if case == "letter-three-times":
        return "aaa->", [random_tensor(group_name, 3, seed=11)]
    if case == "trace-same-direction":
        idx = T.indices[0]
        S = Tensor.random([idx, idx, idx.flip(), idx.flip()], itags=["a", "a", "b", "b"], seed=7)
        return "aabb->", [S]
    if case == "mismatched-itags":
        A, B = operands(group_name, "ab,bc", seed=1)
        B.retag({"b": "p"})
        return "ab,bc->ac", [A, B]
    if case == "contract-same-direction":
        return "ab,ab->", [T, T]
    if case == "vector-result":
        return "abc,bc->a", operands(group_name, "abc,bc", seed=1)
    if case == "no-operands":
        return "ab->ab", []
    return {
        "missing-arrow": "ab",
        "too-many-subscripts": "ab,bc->ac",
        "subscript-too-long": "abc->abc",
        "unknown-output-letter": "ab->az",
    }[case], [T]


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize(
    "case, match",
    [
        ("missing-arrow", "must contain '->'"),
        ("too-many-subscripts", r"2 subscript\(s\) but 1 tensor\(s\)"),
        ("subscript-too-long", "has length 3 but the tensor has order 2"),
        ("letter-three-times", "'a' appears 3 times"),
        ("unknown-output-letter", "'z' is not in list"),
        ("no-operands", "at least one input tensor"),
        ("trace-same-direction", "same direction"),
        ("mismatched-itags", "mismatched itags"),
        ("contract-same-direction", "has same direction"),
        ("vector-result", None),
    ],
)
def test_einsum_rejects(group_name, case, match):
    """Malformed equations raise their own message, and refusals of the
    underlying trace or contraction propagate unchanged."""
    equation, tensors = _error_case(case, group_name)
    assert all(T.data for T in tensors)
    with pytest.raises(ValueError, match=match):
        einsum(equation, *tensors)


# dtype promotion

@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize(
    "dtypes, expected",
    [
        ((torch.float64, torch.complex128, torch.float64), torch.complex128),
        ((torch.float32, torch.float64, torch.float32), torch.float64),
        ((torch.float32, torch.complex64, torch.float32), torch.complex64),
        ((torch.complex64, torch.float64, torch.float32), torch.complex128),
        ((torch.float32, torch.float32, torch.float32), torch.float32),
    ],
)
def test_einsum_promotes_every_operand(group_name, dtypes, expected):
    """The result takes the promoted dtype of all operands, in its blocks and
    its intertwiner weights, and equals the einsum of the promoted operands."""
    tensors = operands(group_name, "ab,bc,cd", seed=6)
    mixed = [T.to(dtype=dtype) for T, dtype in zip(tensors, dtypes)]
    promoted = [T.to(dtype=expected) for T in mixed]

    T = einsum("ab,bc,cd->ad", *mixed)
    assert T.dtype is expected
    assert_dtype_coherent(T)
    assert allclose(T, einsum("ab,bc,cd->ad", *promoted), **tolerance(expected))


def test_einsum_promotes_before_the_first_contraction():
    """Promotion happens once over every operand, not pairwise down the chain.

    Contracting left to right would evaluate the float32 pair at float32 and
    only then widen, costing about float32 epsilon in the answer. Promoting
    everything up front keeps the whole chain at float64.
    """
    group = U1Group()
    idx_i = Index(Direction.OUT, group, sectors=(Sector(0, 8), Sector(1, 8)))
    idx_j = Index(Direction.IN, group, sectors=(Sector(0, 8), Sector(1, 8)))

    A = Tensor.random([idx_i, idx_j], dtype=torch.float32, seed=412, itags=["i", "j"])
    B = Tensor.random([idx_j.flip(), idx_i.flip()], dtype=torch.float32,
                      seed=413, itags=["j", "k"])
    C = Tensor.random([idx_i, idx_j], seed=414, itags=["k", "l"])

    chained = einsum("ij,jk,kl->il", A, B, C)
    widened = einsum("ij,jk,kl->il", A.to(dtype=torch.float64), B.to(dtype=torch.float64), C)

    assert chained.dtype is torch.float64
    assert allclose(chained, widened, rtol=1e-12, atol=1e-14)


# =======================================================
#                   einsum: correctness
# =======================================================

# references

@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
@pytest.mark.parametrize("equation", EQUATIONS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_einsum_matches_blockwise_reference(group_name, equation, dtype):
    """An Abelian einsum equals the blockwise `torch.einsum` of its operands."""
    tensors, T = _evaluate(group_name, equation, dtype=dtype, seed=20)
    assert_matches_reference(T, blockwise_einsum(equation, *tensors), **tolerance(dtype))


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("equation", EQUATIONS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_einsum_generic_matches_dense_reference(group_name, equation, dtype):
    """A generic einsum, expanded to a dense array through the CG bases, is the
    `torch.einsum` of the dense operands."""
    tensors, T = _evaluate(group_name, equation, dtype=dtype, seed=20)
    computed, reference = dense_einsum(equation, T, *tensors)
    assert reference.abs().max() > 0
    assert torch.allclose(computed, reference, **tolerance(dtype))


# symmetries of the equation

@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("equation", EQUATIONS)
def test_einsum_output_order_is_a_permutation(group_name, equation):
    """Asking for the reversed output and permuting back gives the same tensor,
    so the output subscript only orders the axes."""
    tensors, T = _evaluate(group_name, equation, seed=30)
    inputs, output = equation.split("->")
    reversed_T = einsum(f"{inputs}->{output[::-1]}", *tensors)

    order = list(range(len(output)))[::-1]
    assert allclose(reversed_T.permute(inverse(order)), T)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("equation", MULTI_OPERAND)
def test_einsum_is_independent_of_operand_order(group_name, equation):
    """Listing the operands in reverse changes the order of the contractions but
    not the result."""
    tensors, T = _evaluate(group_name, equation, seed=40)
    inputs, output = equation.split("->")
    reversed_inputs = ",".join(inputs.split(",")[::-1])

    assert allclose(einsum(f"{reversed_inputs}->{output}", *tensors[::-1]), T)
