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


"""Tests for tensor contraction operations: contract and trace.

Each function has two sections. The first pins down its arguments: every form
of `axes`, `excl` and `perm` is compared numerically with the explicit form it
abbreviates, and every refusal is listed in one table. The second states what
the operation computes, across the Abelian and generic groups of `builders`:

- Abelian results equal the blockwise `torch.einsum` of the operands, and
  generic results the `torch.einsum` of their dense expansion through the CG
  bases of `yuzuha`.
- Every group obeys the laws that need nothing but contraction and the trusted
  helpers: associativity, neutrality of the identity, symmetry under swapping
  the operands, and the full contraction with a conjugate giving the squared
  norm.

Agreement of contraction with other operations, such as trace, arithmetic or
`insert_index`, lives in `tests/proto/integration/test_consistency.py`.
"""

import math

import pytest
import torch

# isort: off
from nicole import U1Group, Z2Group
# isort: on

from nicole import (
    Direction,
    Index,
    Sector,
    Tensor,
    allclose,
    contract,
    identity,
    trace,
)

from ..builders import (
    ABELIAN_GROUPS,
    GENERIC_GROUPS,
    GROUPS,
    assert_matches_reference,
    blockwise_einsum,
    dense_einsum,
    make_group,
    operands,
    paired_subscripts,
    parametrize_positions,
    random_tensor,
    tolerance,
    traced_subscripts,
)
from ..utils import assert_charge_neutral, assert_dtype_coherent

pytest_generate_tests = parametrize_positions

# Layouts of two operands, as subscripts whose shared letters are contracted.
LAYOUTS = [
    pytest.param("ab,bc", id="matrix"),
    pytest.param("abcd,debf", id="two-crossed-pairs"),
    pytest.param("abcde,efcbg", id="three-pairs"),
    pytest.param("abc,cdeafg", id="asymmetric"),
    pytest.param("ab,cd", id="outer"),
    pytest.param("abc,bca", id="scalar"),
]

# Chains of three operands contracted automatically in either association.
CHAINS = [
    pytest.param("ab,bc,cd", id="matrices"),
    pytest.param("abc,bcd,adef", id="crossed"),
    pytest.param("abcde,bdf,fcg", id="high-order"),
]

# Charges that a 2nd-order tensor of each group can carry on both axes, and a
# charge that the first one cannot pair with.
_CHARGES = {"U1": (0, 1), "SU2": (0, 2)}


def _explicit_axes(subscripts):
    """The axes that pair the shared letters of two subscripts, in the order of
    the first, and the letters of the result."""
    a, b = subscripts.split(",")
    shared = [letter for letter in a if letter in b]
    axes = ([a.index(letter) for letter in shared], [b.index(letter) for letter in shared])
    out = "".join(letter for letter in a + b if letter not in shared)
    return axes, out


def _assert_generic_layout(T):
    """Every block of a generic tensor has one trailing axis of components,
    matched by its intertwiner."""
    if T.intw is None:
        return
    assert set(T.intw) == set(T.data)
    for key, block in T.data.items():
        assert block.ndim == len(T.indices) + 1
        assert block.shape[-1] == T.intw[key].num_components


def _generic_cases(layouts, costly):
    """Cases `(group_name, *layout, dtype)` of a generic reference, at real and
    complex double precision.

    Z2xSU2 has the most blocks at high order, so its `costly` layouts run at
    complex precision only. The real dtype still meets those layouts in SU2 and
    U1xSU2, and Z2xSU2 at lower orders.
    """
    dtypes = {"float64": torch.float64, "complex128": torch.complex128}
    return [
        pytest.param(group_name, *layout.values, dtype, id=f"{name}-{layout.id}-{group_name}")
        for group_name in GENERIC_GROUPS for layout in layouts
        for name, dtype in dtypes.items()
        if not (group_name == "Z2xSU2" and layout.id in costly and not dtype.is_complex)
    ]


# =======================================================
#                   contract: arguments
# =======================================================

# forms of axes, excl and perm

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_contract_axes_forms_agree(group_name, dtype):
    """Automatic pairing, both orders of the pairs, and exclusions of free axes
    give the tensor of the explicit pairs, including crossed pairs."""
    A, B = operands(group_name, "abcd,debf", seed=3, dtype=dtype)
    expected = contract(A, B, axes=([1, 3], [2, 0]))
    assert expected.itags == ("a", "c", "e", "f")

    forms = [
        contract(A, B),
        contract(A, B, axes=([3, 1], [0, 2])),
        contract(A, B, excl=((), ())),
        contract(A, B, excl=((0,), (1,))),
    ]
    for contracted in forms:
        assert contracted.itags == expected.itags
        assert allclose(contracted, expected, **tolerance(dtype))


@pytest.mark.parametrize("group_name", GROUPS)
def test_contract_single_pair_forms_agree(group_name):
    """A single pair given as two integers, as two sequences, or found
    automatically gives the same tensor."""
    A, B = operands(group_name, "ab,bc", seed=5)
    expected = contract(A, B, axes=(1, 0))
    assert expected.itags == ("a", "c")
    for contracted in (contract(A, B, axes=([1], [0])), contract(A, B)):
        assert allclose(contracted, expected, **tolerance(A.dtype))


@pytest.mark.parametrize("group_name", ["U1", "SU2", "U1xSU2"])
@pytest.mark.parametrize(
    "excl, axes, itags",
    [
        pytest.param(((2,), ()), (1, 0), ("a", "c", "c", "d"), id="exclude-from-A"),
        pytest.param(((), (1,)), (1, 0), ("a", "c", "c", "d"), id="exclude-from-B"),
        pytest.param(((1,), ()), (2, 1), ("a", "b", "b", "d"), id="exclude-other-from-A"),
        pytest.param(((1,), (0,)), (2, 1), ("a", "b", "b", "d"), id="exclude-from-both"),
    ],
)
def test_contract_excl_contracts_the_remaining_pairs(group_name, excl, axes, itags):
    """Excluding a shared axis from either operand contracts the other pairs,
    exactly as naming them explicitly does."""
    A, B = operands(group_name, "abc,bcd", seed=7)
    contracted = contract(A, B, excl=excl)
    assert contracted.itags == itags
    assert allclose(contracted, contract(A, B, axes=axes), **tolerance(A.dtype))


@pytest.mark.parametrize("group_name", ["U1", "SU2", "Z2xSU2"])
@pytest.mark.parametrize("perm", [[1, 0, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]])
def test_contract_perm_permutes_the_result(group_name, perm):
    """`perm` reorders the result as a separate permutation would, after
    explicit pairs and after automatic pairing with exclusions."""
    A, B = operands(group_name, "abcd,debf", seed=9)
    expected = contract(A, B, axes=([1, 3], [2, 0])).permute(perm)
    for contracted in (contract(A, B, axes=([1, 3], [2, 0]), perm=perm),
                       contract(A, B, excl=((0,), ()), perm=perm)):
        assert contracted.itags == expected.itags
        assert allclose(contracted, expected, **tolerance(A.dtype))


@pytest.mark.parametrize("group_name", ["U1", "SU2", "U1xZ2"])
def test_contract_pairs_by_itag_regardless_of_position(group_name):
    """Automatic pairing follows itags, so permuting an operand moves only the
    free axes it contributes."""
    A, B = operands(group_name, "abcd,debf", seed=11)
    order = [3, 1, 0, 2]
    contracted = contract(A, B.permute(order))
    expected = contract(A, B)
    assert contracted.itags == ("a", "c", "f", "e")
    assert allclose(contracted, expected.permute([0, 1, 3, 2]), **tolerance(A.dtype))


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_contract_explicit_axes_resolve_ambiguity(group_name):
    """Explicit axes contract a pairing that automatic detection refuses as
    ambiguous, as a retagged operand would."""
    idx = random_tensor(group_name, 2).indices[0]
    A = Tensor.random([idx, idx], itags=["x", "y"], seed=1)
    B = Tensor.random([idx.flip(), idx.flip()], itags=["x", "x"], seed=2)
    assert A.data and B.data

    contracted = contract(A, B, axes=(0, 1))
    B_retagged = B.permute([0, 1])
    B_retagged.retag(["z", "x"])
    assert allclose(contracted, contract(A, B_retagged), **tolerance(A.dtype))


# refusals

def _error_operands(case, group_name):
    """Operands and keyword arguments of one refused contraction."""
    T = random_tensor(group_name, 2, seed=11)
    if case == "no-pairs":
        A, B = operands(group_name, "ac,bd", seed=1)
        return A, B, {}
    if case in ("ambiguous-from-A", "ambiguous-from-B"):
        idx = T.indices[0]
        tags_a, tags_b = ["x", "y"], ["x", "x"]
        if not case.endswith("A"):
            tags_a, tags_b = tags_b, tags_a
        A = Tensor.random([idx, idx], itags=tags_a, seed=1)
        B = Tensor.random([idx.flip(), idx.flip()], itags=tags_b, seed=2)
        return A, B, {}
    if case == "mismatched-itags":
        A, B = operands(group_name, "ab,cd", seed=1)
        return A, B, {"axes": (1, 0)}
    if case == "excl-removes-every-pair":
        A, B = operands(group_name, "ab,bc", seed=1)
        return A, B, {"excl": ((1,), ())}
    kwargs = {
        "axes-wrong-length": {"axes": (0,)},
        "axes-unequal-sequences": {"axes": ([0, 1], [0])},
        "axis-out-of-range-A": {"axes": (5, 0)},
        "axis-out-of-range-B": {"axes": (0, 5)},
        "negative-axis-A": {"axes": (-1, 0)},
        "negative-axis-B": {"axes": (0, -1)},
        "same-direction": {"axes": (0, 0)},
        "excl-wrong-length": {"excl": ((0,),)},
        "axes-and-excl": {"axes": (1, 0), "excl": ((), ())},
    }[case]
    return T, T, kwargs


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize(
    "case, match",
    [
        ("no-pairs", r"^No valid contraction pairs found\. "),
        ("ambiguous-from-A", r"index 0 \(itag 'x'\) in tensor A"),
        ("ambiguous-from-B", r"index 0 \(itag 'x'\) in tensor B"),
        ("mismatched-itags", "mismatched itags"),
        ("excl-removes-every-pair", "No valid contraction pairs found after applying exclusions"),
        ("axes-wrong-length", "axes must be a tuple of length 2"),
        ("axes-unequal-sequences", "axes sequences must have same length"),
        ("axis-out-of-range-A", "out of range for tensor A"),
        ("axis-out-of-range-B", "out of range for tensor B"),
        ("negative-axis-A", "out of range for tensor A"),
        ("negative-axis-B", "out of range for tensor B"),
        ("same-direction", "has same direction"),
        ("excl-wrong-length", "excl must be a tuple of two sequences"),
        ("axes-and-excl", "Cannot specify both 'axes' and 'excl'"),
    ],
)
def test_contract_rejects(group_name, case, match):
    """Every refused combination of operands and arguments raises its message."""
    A, B, kwargs = _error_operands(case, group_name)
    with pytest.raises(ValueError, match=match):
        contract(A, B, **kwargs)


def test_contract_rejects_mismatched_groups():
    """Paired indices of different symmetry groups are refused."""
    u1_idx = Index(Direction.IN, U1Group(), sectors=(Sector(0, 2),))
    z2_idx = Index(Direction.OUT, Z2Group(), sectors=(Sector(0, 2),))
    A = Tensor.random([u1_idx, u1_idx.flip()], itags=["a", "b"], seed=1)
    B = Tensor.random([z2_idx, z2_idx.flip()], itags=["a", "b"], seed=2)

    with pytest.raises(ValueError, match="matching groups on paired indices"):
        contract(A, B, axes=(0, 0))


# =======================================================
#                  contract: correctness
# =======================================================

# references

@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
@pytest.mark.parametrize("subscripts", LAYOUTS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_contract_matches_blockwise_reference(group_name, subscripts, dtype):
    """An Abelian contraction is the blockwise `torch.einsum` of its operands."""
    A, B = operands(group_name, subscripts, seed=13, dtype=dtype)
    axes, out = _explicit_axes(subscripts)
    contracted = contract(A, B, axes=axes)

    assert contracted.itags == tuple(out)
    assert contracted.is_scalar() == (out == "")
    assert_charge_neutral(contracted)
    reference = blockwise_einsum(f"{subscripts}->{out}", A, B)
    assert_matches_reference(contracted, reference, **tolerance(dtype))


@pytest.mark.parametrize("group_name, subscripts, dtype",
                         _generic_cases(LAYOUTS, {"asymmetric", "three-pairs"}))
def test_contract_generic_matches_dense_reference(group_name, subscripts, dtype):
    """A generic contraction, expanded to a dense array through the CG bases, is
    the `torch.einsum` of the dense operands."""
    A, B = operands(group_name, subscripts, seed=13, dtype=dtype)
    axes, out = _explicit_axes(subscripts)
    contracted = contract(A, B, axes=axes)

    assert contracted.itags == tuple(out)
    _assert_generic_layout(contracted)
    computed, reference = dense_einsum(f"{subscripts}->{out}", contracted, A, B)
    assert reference.abs().max() > 0
    assert torch.allclose(computed, reference, **tolerance(dtype))


@pytest.mark.parametrize("group_name", ["U1", "U1xZ2"])
@pytest.mark.parametrize(
    "subscripts, wide",
    [("ab,bc", True), ("abcd,debf", "bd"), ("abcde,efcbg", "b")],
    ids=["matrix", "two-crossed-pairs", "three-pairs"],
)
def test_contract_many_sectors_matches_blockwise_reference(group_name, subscripts, wide):
    """With many sectors on the contracted indices, only a few block pairs are
    compatible, and the charge-indexed pairing finds exactly those."""
    A, B = operands(group_name, subscripts, seed=17, wide=wide)
    axes, out = _explicit_axes(subscripts)
    reference = blockwise_einsum(f"{subscripts}->{out}", A, B)
    assert_matches_reference(contract(A, B, axes=axes), reference, **tolerance(A.dtype))


def _sectors(charges, dims):
    """Sectors of parallel charges and dims."""
    return tuple(Sector(q, d) for q, d in zip(charges, dims))


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize("mismatch", ["dimension", "charge", "many-disjoint-charges"])
def test_contract_without_compatible_blocks_is_empty(group_name, mismatch):
    """Paired sectors that differ in dimension or charge contribute nothing, so
    contracting operands that both hold blocks gives no block at all."""
    group = make_group(group_name)
    q0, q1 = _CHARGES[group_name]
    if mismatch == "dimension":
        mid_a, mid_b = _sectors([q0], [3]), _sectors([q0], [4])
    elif mismatch == "charge":
        mid_a, mid_b = _sectors([q1], [2]), _sectors([q0], [2])
    else:
        mid_a = _sectors([q * q1 for q in range(0, 20, 2)], [1] * 10)
        mid_b = _sectors([q * q1 for q in range(1, 21, 2)], [1] * 10)
    A = Tensor.random([Index(Direction.OUT, group, sectors=mid_a),
                       Index(Direction.IN, group, sectors=mid_a)], itags=["L", "M"], seed=1)
    B = Tensor.random([Index(Direction.OUT, group, sectors=mid_b),
                       Index(Direction.IN, group, sectors=mid_b)], itags=["M", "R"], seed=2)
    assert A.data and B.data

    contracted = contract(A, B)
    assert contracted.itags == ("L", "R")
    assert contracted.data == {}


# position sweeps

def test_contract_matches_dense_reference_at_any_axis_positions(contraction_case):
    """A generic contraction matches the dense reference wherever its axes sit in
    the coupling trees of the operands, and in whatever order they are matched.

    The cases are those of `contraction_layouts`, in both direction patterns.
    """
    group_name, flip, order_a, order_b, axes_a, axes_b = contraction_case
    subscripts, out = paired_subscripts(order_a, order_b, (axes_a, axes_b), flip)
    A, B = operands(group_name, subscripts, seed=17, components=(1, 2), small=True)
    contracted = contract(A, B, axes=(list(axes_a), list(axes_b)))

    computed, reference = dense_einsum(f"{subscripts}->{out}", contracted, A, B)
    assert reference.abs().max() > 0
    assert torch.allclose(computed, reference, **tolerance(torch.float64))


# laws

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("subscripts", CHAINS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex64, torch.complex128])
def test_contract_is_associative(group_name, subscripts, dtype):
    """Contracting a chain in either association gives the same tensor."""
    A, B, C = operands(group_name, subscripts, seed=19, dtype=dtype)
    left_first = contract(contract(A, B), C)
    right_first = contract(A, contract(B, C))

    assert left_first.itags == right_first.itags
    assert allclose(left_first, right_first, **tolerance(dtype))
    for contracted in (left_first, right_first):
        assert_charge_neutral(contracted)
        _assert_generic_layout(contracted)


def _assert_identity_is_neutral(T):
    """Contracting each axis of `T` with an identity, on either side, gives `T`
    with that axis moved to the far end."""
    order = len(T.indices)
    for axis in range(order):
        tag = T.itags[axis]
        rest = [i for i in range(order) if i != axis]

        on_right = contract(T, identity(T.indices[axis].flip(), itags=(tag, tag)))
        assert allclose(on_right, T.permute(rest + [axis]), **tolerance(T.dtype))

        on_left = contract(identity(T.indices[axis], itags=(tag, tag)), T)
        assert allclose(on_left, T.permute([axis] + rest), **tolerance(T.dtype))


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", [2, 3, 5])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_contract_with_identity_leaves_the_tensor(group_name, order, dtype):
    """Contracting any axis with an identity, on either side, leaves the values
    of the tensor, with that axis moved to the far end."""
    _assert_identity_is_neutral(random_tensor(group_name, order, seed=23, dtype=dtype))


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_contract_with_identity_over_many_sectors(group_name):
    """Neutrality of the identity holds with many sectors per index."""
    (T,) = operands(group_name, "ab", seed=25, wide=True)
    _assert_identity_is_neutral(T)


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("subscripts", LAYOUTS)
def test_contract_is_symmetric_in_its_operands(group_name, subscripts):
    """Swapping the operands swaps the blocks of free axes of the result."""
    A, B = operands(group_name, subscripts, seed=29)
    axes, _ = _explicit_axes(subscripts)
    contracted = contract(A, B, axes=axes)
    swapped = contract(B, A, axes=(axes[1], axes[0]))

    n_a = len(A.indices) - len(axes[0])
    n_b = len(B.indices) - len(axes[1])
    order = list(range(n_b, n_b + n_a)) + list(range(n_b))
    assert swapped.permute(order).itags == contracted.itags
    assert allclose(swapped.permute(order), contracted, **tolerance(A.dtype))


# Permutations of the conjugate in the full contraction. A nontrivial one pairs
# the axes of the two operands in different orders, which takes the R-symbol
# correction of the scalar branch of `contract`.
CONJUGATE_PERMUTATIONS = [
    pytest.param([0, 1], id="2-trivial"),
    pytest.param([1, 0], id="2-swap"),
    pytest.param([0, 1, 2], id="3-trivial"),
    pytest.param([2, 0, 1], id="3-cycle"),
    pytest.param([0, 1, 2, 3], id="4-trivial"),
    pytest.param([2, 3, 0, 1], id="4-blocks"),
    pytest.param([0, 1, 2, 3, 4], id="5-trivial"),
    pytest.param([2, 4, 0, 3, 1], id="5-scattered"),
]


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("perm", CONJUGATE_PERMUTATIONS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_contract_with_conjugate_gives_squared_norm(group_name, perm, dtype):
    """The full contraction of a tensor with its permuted conjugate, on either
    side, is the squared norm."""
    T = random_tensor(group_name, len(perm), seed=31, dtype=dtype, components=(3, 6))
    T_conj = T.conj().permute(perm)
    squared_norm = T.norm() ** 2

    for scalar in (contract(T_conj, T, axes=(list(range(len(perm))), perm)),
                   contract(T, T_conj, axes=(perm, list(range(len(perm)))))):
        assert scalar.is_scalar()
        value = scalar.item()
        assert math.isclose(value.real, squared_norm, rel_tol=1e-10, abs_tol=1e-12)
        assert abs(value.imag) < 1e-10 * squared_norm


# dtypes

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64,
                                   torch.complex128])
def test_contract_preserves_dtype(group_name, dtype):
    """Blocks and intertwiner weights of the result keep the operand dtype."""
    A, B = operands(group_name, "abcd,debf", seed=37, dtype=dtype)
    contracted = contract(A, B)
    assert contracted.dtype == dtype
    assert_dtype_coherent(contracted)


@pytest.mark.parametrize("group_name", ["U1", "SU2", "U1xSU2"])
@pytest.mark.parametrize(
    "dtype_a, dtype_b",
    [
        (torch.float32, torch.float64),
        (torch.float64, torch.float32),
        (torch.float32, torch.complex64),
        (torch.float64, torch.complex64),
        (torch.complex64, torch.complex128),
    ],
)
def test_contract_promotes_dtype(group_name, dtype_a, dtype_b):
    """Operands of different dtypes contract at their promoted dtype, weights
    included, whether the result is a tensor or a scalar."""
    promoted = torch.promote_types(dtype_a, dtype_b)
    for subscripts in ("abcd,debf", "abc,bca"):
        # Indices depend on the letters alone, so operands of separate calls pair up.
        A = operands(group_name, subscripts, seed=41, dtype=dtype_a)[0]
        B = operands(group_name, subscripts, seed=41, dtype=dtype_b)[1]
        contracted = contract(A, B)
        assert contracted.dtype == promoted
        assert_dtype_coherent(contracted)


# =======================================================
#                     trace: arguments
# =======================================================

# forms of axes and excl

# A 6th-order tensor whose itags pair `a` at axes 0 and 4, and `b` at 1 and 5.
_TRACE_SUBSCRIPTS = "abcdab"


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_trace_pair_forms_agree(group_name, dtype):
    """Automatic pairing, both orders of the pairs, reversed pairs, and tracing
    one pair after the other give the same tensor."""
    (T,) = operands(group_name, _TRACE_SUBSCRIPTS, seed=43, dtype=dtype)
    expected = trace(T, axes=[(0, 4), (1, 5)])
    assert expected.itags == ("c", "d")

    forms = [
        trace(T),
        trace(T, axes=[(1, 5), (0, 4)]),
        trace(T, axes=[(4, 0), (5, 1)]),
        trace(trace(T, axes=(0, 4)), axes=(0, 3)),
        trace(trace(T, axes=(1, 5)), axes=(0, 3)),
        trace(T, excl="c"),
        trace(T, excl=[2, 3]),
    ]
    for traced in forms:
        assert traced.itags == expected.itags
        assert allclose(traced, expected, **tolerance(dtype))


@pytest.mark.parametrize("group_name", ["U1", "SU2", "U1xSU2"])
@pytest.mark.parametrize(
    "excl",
    [
        pytest.param("b", id="itag"),
        pytest.param(1, id="axis"),
        pytest.param(5, id="partner-axis"),
        pytest.param([1, 5], id="axes"),
        pytest.param(["b", "c"], id="itags"),
    ],
)
def test_trace_excl_leaves_the_excluded_pair(group_name, excl):
    """Excluding an itag, either axis of its pair, or both, traces the other pair."""
    (T,) = operands(group_name, _TRACE_SUBSCRIPTS, seed=47)
    traced = trace(T, excl=excl)
    expected = trace(T, axes=(0, 4))
    assert traced.itags == ("b", "c", "d", "b")
    assert allclose(traced, expected, **tolerance(T.dtype))


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_trace_single_pair_forms_agree(group_name):
    """A single pair given as a tuple or as a list of one tuple traces alike."""
    (T,) = operands(group_name, _TRACE_SUBSCRIPTS, seed=53)
    assert allclose(trace(T, axes=(1, 5)), trace(T, axes=[(1, 5)]), **tolerance(T.dtype))


def test_trace_with_no_pairs_returns_the_input():
    """Tracing an empty list of pairs hands back the same tensor."""
    (T,) = operands("U1", "aa", seed=1)
    assert trace(T, axes=[]) is T


@pytest.mark.proto_only
def test_detect_trace_pairs_defaults_to_no_exclusions():
    """The pair detector works when called without an exclusion set."""
    from nicole.proto.contract import _detect_trace_pairs

    (T,) = operands("U1", "aa", seed=1)
    assert _detect_trace_pairs(T) == [(0, 1)]


# refusals

def _trace_error_tensor(case, group_name):
    """Tensor and keyword arguments of one refused trace."""
    if case == "ambiguous":
        idx = random_tensor(group_name, 2).indices[0]
        T = Tensor.random([idx, idx, idx.flip(), idx.flip()], itags=["x", "x", "x", "y"], seed=42)
        return T, {}
    if case == "same-direction":
        idx = random_tensor(group_name, 2).indices[0]
        T = Tensor.random([idx, idx, idx.flip(), idx.flip()], itags=["a", "a", "b", "b"], seed=7)
        return T, {"axes": (0, 1)}
    if case in ("no-pairs", "unknown-excl-itag", "excl-out-of-range"):
        T = random_tensor(group_name, 2, seed=11)
        kwargs = {"no-pairs": {}, "unknown-excl-itag": {"excl": "z"},
                  "excl-out-of-range": {"excl": 7}}[case]
        return T, kwargs
    (T,) = operands(group_name, "aa", seed=1)
    return T, {"excl-removes-every-pair": {"excl": 0},
               "axes-and-excl": {"axes": (0, 1), "excl": 0}}[case]


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize(
    "case, error, match",
    [
        ("axes-and-excl", ValueError, "Cannot specify both 'axes' and 'excl'"),
        ("same-direction", ValueError, "same direction"),
        ("ambiguous", ValueError, "Ambiguous automatic trace"),
        ("no-pairs", ValueError, r"No valid trace pairs found\."),
        ("excl-removes-every-pair", ValueError, "after applying exclusions"),
        ("unknown-excl-itag", ValueError, "Exclusion itag 'z' not found"),
        ("excl-out-of-range", IndexError, "Exclusion axis 7 out of range"),
    ],
)
def test_trace_rejects(group_name, case, error, match):
    """Every refused combination of tensor and arguments raises its message."""
    T, kwargs = _trace_error_tensor(case, group_name)
    assert T.data
    with pytest.raises(error, match=match):
        trace(T, **kwargs)


# =======================================================
#                    trace: correctness
# =======================================================

# references

# Traced tensors, as subscripts whose repeated letters pair up, and the letters
# left over.
TRACES = [
    pytest.param("aa", "", id="matrix-to-scalar"),
    pytest.param("abab", "", id="two-pairs-to-scalar"),
    pytest.param("abba", "", id="nested-pairs-to-scalar"),
    pytest.param("abcdab", "cd", id="leading-pairs"),
    pytest.param("cabdba", "cd", id="nested-pairs"),
    pytest.param("acbdab", "cd", id="interleaved-pairs"),
]


@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
@pytest.mark.parametrize("subscripts, out", TRACES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_trace_matches_blockwise_reference(group_name, subscripts, out, dtype):
    """An Abelian trace sums the diagonals of the blocks whose paired axes carry
    equal charges, as the blockwise `torch.einsum` does."""
    (T,) = operands(group_name, subscripts, seed=59, dtype=dtype)
    traced = trace(T)

    assert traced.itags == tuple(out)
    assert traced.is_scalar() == (out == "")
    assert_charge_neutral(traced)
    reference = blockwise_einsum(f"{subscripts}->{out}", T)
    assert_matches_reference(traced, reference, **tolerance(dtype))


@pytest.mark.parametrize(
    "group_name, subscripts, out, dtype",
    _generic_cases(TRACES, {"leading-pairs", "nested-pairs", "interleaved-pairs"}),
)
def test_trace_generic_matches_dense_reference(group_name, subscripts, out, dtype):
    """A generic trace, expanded to a dense array through the CG bases, is the
    `torch.einsum` trace of the dense tensor."""
    (T,) = operands(group_name, subscripts, seed=59, dtype=dtype)
    traced = trace(T)

    assert traced.itags == tuple(out)
    computed, reference = dense_einsum(f"{subscripts}->{out}", traced, T)
    assert reference.abs().max() > 0
    assert torch.allclose(computed, reference, **tolerance(dtype))


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_trace_skips_blocks_whose_paired_axes_have_unequal_dims(group_name):
    """A block whose paired axes share a charge but not a dimension contributes
    nothing to the trace."""
    group = make_group(group_name)
    q0, _ = _CHARGES[group_name]
    left = Index(Direction.IN, group, sectors=(Sector(q0, 2),))
    right = Index(Direction.OUT, group, sectors=(Sector(q0, 3),))
    T = Tensor.random([left, right], itags=["a", "a"], seed=3)
    assert T.data

    traced = trace(T, axes=(0, 1))
    assert traced.is_scalar()
    assert traced.data == {}


# position sweeps

def test_trace_matches_dense_reference_at_any_axis_positions(trace_case):
    """A generic trace matches the dense reference wherever its two axes sit in
    the coupling tree, and in either order.

    The cases are those of `trace_layouts`, in both direction patterns.
    """
    group_name, flip, order, pair = trace_case
    subscripts, out = traced_subscripts(order, pair, flip)
    (T,) = operands(group_name, subscripts, seed=19, components=(1, 2), small=True)
    traced = trace(T, axes=pair)

    computed, reference = dense_einsum(f"{subscripts}->{out}", traced, T)
    assert reference.abs().max() > 0
    assert torch.allclose(computed, reference, **tolerance(torch.float64))


# order of the pairs

@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("subscripts", ["abab", "abba", "abcdab", "cabdba", "acbdab"])
def test_trace_generic_is_independent_of_pair_order(group_name, subscripts):
    """A generic trace of several pairs does not depend on which pair goes first,
    nor on the order of the two axes within a pair."""
    (T,) = operands(group_name, subscripts, seed=61)
    first = subscripts.index("a"), subscripts.rindex("a")
    second = subscripts.index("b"), subscripts.rindex("b")
    expected = trace(T)
    _assert_generic_layout(expected)
    for pairs in ([first, second], [second, first], [first[::-1], second[::-1]]):
        assert allclose(trace(T, axes=pairs), expected, **tolerance(T.dtype))
