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


"""Tests for the tensor maneuvers: allclose, conj, permute, transpose, retag,
invert, insert_index, squeeze and trim_zero_blocks.

Each function has two sections. The first pins down its arguments: the forms
they take, what the method, in-place and functional variants share with their
input, and every refusal. The second states what the maneuver computes, across
the Abelian and generic groups of `builders`:

- conj, permute, transpose, insert_index and squeeze are checked against the
  same operation on the dense expansion of the tensor through the CG bases of
  `yuzuha`, which holds for every group and every intertwiner gauge.
- invert, which has no dense counterpart of its own, keeps the data and the
  weights, relabels the charges by their duals, preserves inner products, and
  undoes itself.
- allclose compares the physical tensors, so it ignores the intertwiner gauge.
- trim_zero_blocks drops exactly the blocks that are negligible against the
  norm, and leaves the dense tensor unchanged.
"""

import pytest
import torch
import yuzuha

from nicole import (
    Direction,
    Index,
    Sector,
    Tensor,
    allclose,
    conj,
    permute,
    transpose,
)

# isort: off
from nicole import U1Group, ProductGroup
# isort: on

from ..builders import (
    ABELIAN_GROUPS,
    GENERIC_GROUPS,
    GROUPS,
    dense,
    inverse,
    make_group,
    operands,
    random_tensor,
    tolerance,
)
from ..utils import assert_charge_neutral, assert_dtype_coherent

# The submodule paths of the active engine exist only once the dispatcher has
# aliased them at runtime, so they are imported where they are used.

# Permutations of every order the dense references run at, by the way they
# move the axes.
PERMUTATIONS = [
    pytest.param([0, 1], id="2-identity"),
    pytest.param([1, 0], id="2-swap"),
    pytest.param([2, 0, 1], id="3-cycle"),
    pytest.param([0, 2, 1], id="3-swap-last"),
    pytest.param([3, 2, 1, 0], id="4-reverse"),
    pytest.param([2, 0, 3, 1], id="4-scattered"),
    pytest.param([4, 0, 3, 1, 2], id="5-scattered"),
    pytest.param([1, 2, 3, 4, 0], id="5-rotate"),
]

ORDERS = [2, 3, 5]
MODES = ["method", "in-place", "functional"]


def _trivial_index(group_name, direction):
    """Index of a single sector with the neutral charge and dimension one."""
    group = make_group(group_name)
    return Index(direction, group, sectors=(Sector(group.neutral, 1),))


def _with_trivial(group_name, order, position, direction, seed=0):
    """Random tensor of `order` nontrivial indices, with a trivial index tagged
    `z` at `position`."""
    T = random_tensor(group_name, order, seed=seed, dtype=torch.complex128)
    indices = list(T.indices)
    indices.insert(position, _trivial_index(group_name, direction))
    itags = list(T.itags)
    itags.insert(position, "z")
    return Tensor.random(indices, seed=seed, itags=itags, dtype=torch.complex128)


def _pointers(T):
    """Storage pointer of every block of `T`, by key."""
    return {key: block.data_ptr() for key, block in T.data.items()}


def _assert_identical(A, B):
    """`A` and `B` hold equal indices, itags and blocks exactly, and equal weights
    up to the rounding of a recoupling."""
    assert A.indices == B.indices
    assert A.itags == B.itags
    assert set(A.data) == set(B.data)
    for key in A.data:
        assert torch.equal(A.data[key], B.data[key])
    assert (A.intw is None) == (B.intw is None)
    if A.intw is not None:
        for key in A.intw:
            assert A.intw[key].cgspec == B.intw[key].cgspec
            assert torch.allclose(A.intw[key].weights, B.intw[key].weights, rtol=0.0, atol=1e-14)


# =======================================================
#                   allclose: arguments
# =======================================================

# refusals

def _allclose_error_operands(case):
    """Operands of one refused comparison."""
    A = random_tensor("U1", 2, seed=1)
    if case in ("non-tensor-second", "non-tensor-first"):
        return (A, 42) if case.endswith("second") else ("hello", A)
    if case == "different-order":
        return A, random_tensor("U1", 3, seed=1)
    if case == "different-sectors":
        idx = Index(Direction.OUT, make_group("U1"), sectors=(Sector(0, 3),))
        return A, Tensor.random([idx, idx.flip()], seed=1, itags=["a", "b"])
    idx_u1 = Index(Direction.IN, make_group("U1"), sectors=(Sector(1, 2),))
    idx_su2 = Index(Direction.IN, make_group("SU2"), sectors=(Sector(1, 2),))
    return (Tensor.random([idx_u1, idx_u1.flip()], seed=1, itags=["a", "b"]),
            Tensor.random([idx_su2, idx_su2.flip()], seed=1, itags=["a", "b"]))


@pytest.mark.parametrize(
    "case, error, match",
    [
        ("non-tensor-second", TypeError, "requires two Tensor arguments"),
        ("non-tensor-first", TypeError, "requires two Tensor arguments"),
        ("different-order", ValueError, "different order"),
        ("different-sectors", ValueError, "incompatible index structure"),
        ("different-groups", ValueError, "incompatible index structure"),
    ],
)
def test_allclose_rejects(case, error, match):
    """Non-tensors and tensors of different indices cannot be compared."""
    A, B = _allclose_error_operands(case)
    with pytest.raises(error, match=match):
        allclose(A, B)


# =======================================================
#                  allclose: correctness
# =======================================================

# tolerances

def _scaled(T, factor):
    """Copy of `T` whose blocks are multiplied by `factor`."""
    S = T.clone()
    for key in S.data:
        S.data[key] = S.data[key] * factor
    return S


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_allclose_follows_the_relative_tolerance(group_name, dtype):
    """A tensor is allclose to itself and to a copy within `rtol`, and not to a
    copy beyond it."""
    T = random_tensor(group_name, 3, seed=2, dtype=dtype)
    rtol = 1e-6
    assert allclose(T, T)
    assert allclose(T, T.clone())
    assert allclose(T, _scaled(T, 1 + rtol / 2), rtol=rtol, atol=0.0)
    assert not allclose(T, _scaled(T, 1 + 2 * rtol), rtol=rtol, atol=0.0)


@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
def test_allclose_follows_the_absolute_tolerance(group_name):
    """A shift of every entry below `atol` is allclose, and one above it is not."""
    T = random_tensor(group_name, 2, seed=3)
    atol = 1e-6
    for shift, expected in ((atol / 2, True), (atol * 2, False)):
        S = T.clone()
        for key in S.data:
            S.data[key] = S.data[key] + shift
        assert allclose(T, S, rtol=0.0, atol=atol) is expected


def test_allclose_compares_scalars():
    """Scalars, built from a value or from a block, are allclose within the
    tolerance."""
    built = Tensor(indices=(), itags=(), data={(): torch.tensor(3.0, dtype=torch.float64)},
                   dtype=torch.float64)
    assert built.label == "Scalar"
    assert allclose(built, Tensor.from_scalar(3.0 + 1e-9))
    assert not allclose(built, Tensor.from_scalar(3.1))


# structure

@pytest.mark.parametrize("group_name", GROUPS)
def test_allclose_needs_the_same_blocks(group_name):
    """Different content, a missing block, or a missing intertwiner on one side
    makes two tensors of the same indices differ."""
    A = random_tensor(group_name, 3, seed=4)
    assert not allclose(A, random_tensor(group_name, 3, seed=5))

    fewer = A.clone()
    del fewer.data[next(iter(fewer.data))]
    if fewer.intw is not None:
        fewer.intw = {key: fewer.intw[key] for key in fewer.data}
    assert not allclose(A, fewer)

    if A.intw is not None:
        bare = A.clone()
        bare.intw = None
        assert not allclose(A, bare)


# gauge

@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_allclose_ignores_the_intertwiner_gauge(group_name):
    """Generic tensors whose blocks and weights differ by inverse factors, or by
    a regularization, are the same physical tensor."""
    from nicole.symmetry.delegate import Bridge

    A = random_tensor(group_name, 4, seed=7, components=(3, 6))
    rescaled = A.clone()
    for key in rescaled.data:
        rescaled.data[key] = rescaled.data[key] * 2.0
        bridge = rescaled.intw[key]
        rescaled.intw[key] = Bridge(bridge.cgspec, bridge.weights / 2.0)
    assert allclose(A, rescaled)

    regularized = A.clone()
    regularized.regularize()
    assert allclose(A, regularized)


# =======================================================
#                     conj: arguments
# =======================================================

# variants

def _conjugated(T, mode):
    """Conjugate of `T` by the method, in place, or by the function."""
    if mode == "method":
        return T.conj()
    if mode == "in-place":
        return T.conj(in_place=True)
    return conj(T)


@pytest.mark.parametrize("group_name", ["U1", "SU2", "U1xSU2"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("mode", MODES)
def test_conj_variants_share_storage_as_documented(group_name, dtype, mode):
    """The method returns a new tensor and the in-place call the tensor itself,
    both over the storage of the input; the function copies every block."""
    T = random_tensor(group_name, 3, seed=11, dtype=dtype)
    pointers = _pointers(T)
    expected = T.clone()

    C = _conjugated(T, mode)
    assert (C is T) == (mode == "in-place")
    assert C.itags == expected.itags
    for key, pointer in pointers.items():
        assert (C.data[key].data_ptr() == pointer) == (mode != "functional")
        assert torch.equal(C.data[key], expected.data[key].conj())
    if mode != "in-place":
        _assert_identical(T, expected)


def test_conj_method_is_a_view_of_complex_blocks():
    """A complex block of the conjugate follows later writes to the input."""
    T = random_tensor("U1", 2, seed=12, dtype=torch.complex128)
    C = T.conj()
    key = next(iter(T.data))
    T.data[key][:] = 1j
    assert torch.equal(C.data[key], torch.full_like(C.data[key], -1j))


# =======================================================
#                    conj: correctness
# =======================================================

# dense reference

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", ORDERS)
def test_conj_matches_dense_reference(group_name, order):
    """The dense conjugate is the complex conjugate of the dense tensor."""
    T = random_tensor(group_name, order, seed=13, dtype=torch.complex128)
    C, D = dense(T.conj(), T)
    assert torch.allclose(C, D.conj(), **tolerance(T.dtype))


# structure

@pytest.mark.parametrize("group_name", GROUPS)
def test_conj_flips_directions_and_keeps_keys(group_name):
    """Every index is flipped, block keys stay, and a generic intertwiner flips
    each edge and absorbs the Frobenius-Schur phase of its specification."""
    T = random_tensor(group_name, 4, seed=14, dtype=torch.complex128)
    C = T.conj()
    assert C.indices == tuple(idx.flip() for idx in T.indices)
    assert set(C.data) == set(T.data)
    assert_charge_neutral(C)
    if T.intw is None:
        assert C.intw is None
        return
    for key, bridge in T.intw.items():
        phase, _ = yuzuha.compute_conjugate(bridge.cgspec)
        assert torch.equal(C.intw[key].weights, bridge.weights * phase)
        flipped = [-d for d in bridge.cgspec.get_directions()]
        assert list(C.intw[key].cgspec.get_directions()) == flipped


# involution

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("mode", MODES)
def test_conj_is_an_involution(group_name, mode):
    """Conjugating twice restores the blocks, weights and directions exactly."""
    T = random_tensor(group_name, 3, seed=15, dtype=torch.complex128)
    expected = T.clone()
    _assert_identical(_conjugated(_conjugated(T, mode), mode), expected)


# =======================================================
#                    permute: arguments
# =======================================================

# variants

def _permuted(T, order, mode):
    """`T` permuted by the method, in place, or by the function."""
    if mode == "method":
        return T.permute(order)
    if mode == "in-place":
        return T.permute(order, in_place=True)
    return permute(T, order)


@pytest.mark.parametrize("group_name", ["U1", "SU2", "U1xSU2"])
@pytest.mark.parametrize("mode", MODES)
def test_permute_variants_share_storage_as_documented(group_name, mode):
    """The method returns a new tensor and the in-place call the tensor itself,
    both over views of the input blocks; the function copies every block."""
    T = random_tensor(group_name, 4, seed=21)
    order = [2, 0, 3, 1]
    pointers = _pointers(T)
    expected = T.clone()

    P = _permuted(T, order, mode)
    assert (P is T) == (mode == "in-place")
    assert P.itags == tuple(expected.itags[i] for i in order)
    for key, pointer in pointers.items():
        new_key = tuple(key[i] for i in order)
        assert (P.data[new_key].data_ptr() == pointer) == (mode != "functional")
    if mode != "in-place":
        _assert_identical(T, expected)


def test_permute_in_place_chains():
    """In-place permutations chain on the same tensor."""
    T = random_tensor("U1", 3, seed=22)
    assert T.permute([2, 0, 1], in_place=True).permute([2, 0, 1], in_place=True) is T
    assert T.itags == ("b", "c", "a")


def test_permute_in_place_refreshes_the_sorted_keys():
    """The sorted keys follow an in-place permutation."""
    T = random_tensor("U1", 3, seed=23)
    assert T.sorted_keys
    T.permute([2, 0, 1], in_place=True)
    assert set(T.sorted_keys) == set(T.data)


# refusals

@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("order", [[0, 0], [0, 2], [0], [0, 1, 2]],
                         ids=["repeated", "out-of-range", "too-short", "too-long"])
def test_permute_rejects_an_invalid_order(mode, order):
    """An order that is not a permutation of the axes is refused."""
    T = random_tensor("U1", 2, seed=24)
    with pytest.raises(ValueError, match="Invalid permutation order"):
        _permuted(T, order, mode)


# =======================================================
#                   permute: correctness
# =======================================================

# dense reference

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", PERMUTATIONS)
def test_permute_matches_dense_reference(group_name, order):
    """The dense permuted tensor is the dense tensor with its axes permuted, and
    blocks and weights keep the dtype."""
    dtype = torch.complex128
    T = random_tensor(group_name, len(order), seed=25, dtype=dtype)
    P = T.permute(order)
    assert P.itags == tuple(T.itags[i] for i in order)
    assert P.indices == tuple(T.indices[i] for i in order)
    assert_charge_neutral(P)
    assert_dtype_coherent(P)
    computed, reference = dense(P, T)
    assert torch.allclose(computed, reference.permute(order), **tolerance(dtype))


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_permute_matches_dense_reference_over_many_sectors(group_name):
    """The reference holds with many sectors on every index."""
    (T,) = operands(group_name, "abc", seed=26, wide=True)
    order = [2, 0, 1]
    computed, reference = dense(T.permute(order), T)
    assert torch.allclose(computed, reference.permute(order), **tolerance(T.dtype))


# laws

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", PERMUTATIONS)
def test_permute_composes(group_name, order):
    """Permuting by an order and then by its inverse restores the tensor, and two
    permutations in a row are their composition."""
    T = random_tensor(group_name, len(order), seed=27)
    assert allclose(T.permute(order).permute(inverse(order)), T, **tolerance(T.dtype))
    shift = list(range(1, len(order))) + [0]
    composed = [order[i] for i in shift]
    assert allclose(T.permute(order).permute(shift), T.permute(composed), **tolerance(T.dtype))


# =======================================================
#                   transpose: arguments
# =======================================================

# variants

@pytest.mark.parametrize("mode", MODES)
def test_transpose_variants_share_storage_as_documented(mode):
    """The method returns a new tensor and the in-place call the tensor itself,
    both over views of the input blocks; the function copies every block."""
    T = random_tensor("SU2", 3, seed=31)
    pointers = _pointers(T)
    expected = T.clone()

    if mode == "method":
        R = T.transpose()
    elif mode == "in-place":
        R = T.transpose(in_place=True)
    else:
        R = transpose(T)
    assert (R is T) == (mode == "in-place")
    assert R.itags == expected.itags[::-1]
    for key, pointer in pointers.items():
        assert (R.data[key[::-1]].data_ptr() == pointer) == (mode != "functional")
    if mode != "in-place":
        _assert_identical(T, expected)


# =======================================================
#                  transpose: correctness
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", ORDERS)
def test_transpose_reverses_the_axes(group_name, order):
    """Transposition is the permutation that reverses the axes, and an involution."""
    T = random_tensor(group_name, order, seed=32)
    R = T.transpose()
    reverse = list(range(order))[::-1]
    computed, reference = dense(R, T)
    assert torch.allclose(computed, reference.permute(reverse), **tolerance(T.dtype))
    assert allclose(transpose(T), T.permute(reverse), **tolerance(T.dtype))
    assert allclose(R.transpose(), T, **tolerance(T.dtype))


# =======================================================
#                     retag: arguments
# =======================================================

# forms

@pytest.mark.parametrize(
    "args, itags",
    [
        pytest.param(({"a": "x", "c": "z"},), ("x", "b", "z"), id="mapping"),
        pytest.param(({"q": "x"},), ("a", "b", "c"), id="mapping-unknown-itag"),
        pytest.param((["x", "y", "z"],), ("x", "y", "z"), id="full-replacement"),
        pytest.param(([0, 2], ["x", "z"]), ("x", "b", "z"), id="positions"),
        pytest.param((1, "y"), ("a", "y", "c"), id="single-position"),
        pytest.param(([1], "y"), ("a", "y", "c"), id="position-list-single-itag"),
        pytest.param((1, ["y"]), ("a", "y", "c"), id="single-position-itag-list"),
    ],
)
def test_retag_forms(args, itags):
    """A mapping renames the itags it names, a sequence of strings replaces every
    itag, and positions with new itags replace those positions only."""
    T = random_tensor("U1", 3, seed=41)
    assert T.retag(*args) is None
    assert T.itags == itags


# refusals

@pytest.mark.parametrize(
    "args, error, match",
    [
        ((0, ["x", "y"]), ValueError, "Number of axes must match number of new tags"),
        (([0, 1], "x"), ValueError, "Number of axes must match number of new tags"),
        ((["x", "y"],), ValueError, r"Number of new tags \(2\) must match number of indices"),
        (([5], ["x"]), IndexError, "out of range"),
        (([-1], ["x"]), IndexError, "out of range"),
        ((1.5, "x"), TypeError, "must be an integer or sequence of integers"),
        ((["a"], ["x"]), TypeError, "must be integers"),
        ((42,), TypeError, "Expected a sequence of strings"),
    ],
    ids=["one-axis-two-tags", "two-axes-one-tag", "wrong-count", "out-of-range",
         "negative", "non-integer-axis", "string-axis", "non-sequence"],
)
def test_retag_rejects(args, error, match):
    """Every malformed retagging is refused and leaves the itags alone."""
    T = random_tensor("U1", 3, seed=42)
    with pytest.raises(error, match=match):
        T.retag(*args)
    assert T.itags == ("a", "b", "c")


# =======================================================
#                    retag: correctness
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
def test_retag_changes_only_the_itags(group_name):
    """Retagging keeps the indices, blocks and weights, and automatic pairing
    follows the new itags."""
    from nicole import contract

    A, B = operands(group_name, "abc,cd", seed=43)
    expected = A.clone()
    A.retag({"c": "k"})
    B.retag(0, "k")

    expected.retag(["a", "b", "k"])
    _assert_identical(A, expected)
    assert contract(A, B).itags == ("a", "b", "d")


# =======================================================
#                    invert: arguments
# =======================================================

# positions

@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_invert_position_forms_agree(group_name):
    """A single position, a list of one, and the positions one at a time invert
    alike."""
    T = random_tensor(group_name, 3, seed=51)
    single, listed, stepwise, joint = T.clone(), T.clone(), T.clone(), T.clone()
    single.invert(1)
    listed.invert([1])
    _assert_identical(single, listed)

    stepwise.invert(0)
    stepwise.invert(2)
    joint.invert([0, 2])
    _assert_identical(stepwise, joint)


def test_invert_on_a_scalar_is_a_no_op():
    """Inverting no positions of a scalar changes nothing."""
    scalar = Tensor.from_scalar(2.0)
    assert scalar.invert([]) is None
    assert scalar.item() == 2.0
    assert scalar.indices == ()


# refusals

@pytest.mark.parametrize("positions", [2, -1, [0, 5]], ids=["past-end", "negative", "in-list"])
def test_invert_rejects_out_of_range_positions(positions):
    """A position outside the axes is refused."""
    T = random_tensor("U1", 2, seed=52)
    with pytest.raises(IndexError, match="out of range"):
        T.invert(positions)


# =======================================================
#                   invert: correctness
# =======================================================

# structure

_INVERTED = [[0], [1], [0, 2], [0, 1, 2, 3]]


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("positions", _INVERTED, ids=lambda p: ".".join(map(str, p)))
def test_invert_dualizes_the_positions(group_name, positions):
    """The inverted indices are duals, block keys carry the dual charges there,
    blocks and weights are kept, and generic edges reverse there only."""
    T = random_tensor(group_name, 4, seed=53)
    group = T.indices[0].group
    V = T.clone()
    V.invert(positions)

    for i, (old, new) in enumerate(zip(T.indices, V.indices)):
        assert new == (old.dual() if i in positions else old)
    assert_charge_neutral(V)
    for key, block in T.data.items():
        new_key = tuple(group.dual(q) if i in positions else q for i, q in enumerate(key))
        assert torch.equal(V.data[new_key], block)
        if T.intw is not None:
            assert torch.equal(V.intw[new_key].weights, T.intw[key].weights)
            old_dirs = T.intw[key].cgspec.get_directions()
            new_dirs = V.intw[new_key].cgspec.get_directions()
            for i, (d_old, d_new) in enumerate(zip(old_dirs, new_dirs)):
                assert d_new == (-d_old if i in positions else d_old)


def test_invert_dualizes_each_component_of_a_product_charge():
    """In U1xU1, the dual of a key negates both components of its charges."""
    group = ProductGroup([U1Group(), U1Group()])
    idx = Index(Direction.OUT, group, sectors=(Sector((0, 0), 1), Sector((1, -1), 2)))
    T = Tensor.random([idx, idx.flip()], seed=56, itags=["a", "b"])
    V = T.clone()
    V.invert(0)
    assert set(V.data) == {((-q[0], -q[1]), r) for q, r in T.data}
    assert_charge_neutral(V)


# inner products and involution

def _inner(A, B):
    """Inner product of `A` and `B` through their dense arrays."""
    dense_a, dense_b = dense(A, B)
    return (dense_a.conj() * dense_b).sum()


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("positions", _INVERTED, ids=lambda p: ".".join(map(str, p)))
def test_invert_preserves_inner_products_and_undoes_itself(group_name, positions):
    """Inverting the same positions of two tensors keeps their inner product, and
    inverting twice restores a tensor exactly."""
    A = random_tensor(group_name, 4, seed=54, dtype=torch.complex128)
    B = random_tensor(group_name, 4, seed=55, dtype=torch.complex128)
    expected = _inner(A, B)
    A_inv, B_inv = A.clone(), B.clone()
    A_inv.invert(positions)
    B_inv.invert(positions)
    assert torch.allclose(_inner(A_inv, B_inv), expected, **tolerance(A.dtype))

    A_inv.invert(positions)
    _assert_identical(A_inv, A)


# =======================================================
#                 insert_index: arguments
# =======================================================

# itag, group and label

def test_insert_index_defaults_and_keeps_the_metadata():
    """The new index takes the itag `_init_` unless one is given, the group of
    the tensor, and the label, dtype and sorted keys follow."""
    T = random_tensor("U1xZ2", 2, seed=61, dtype=torch.complex64)
    T.label = "MyTensor"
    assert T.sorted_keys
    assert T.insert_index(1, Direction.OUT) is None
    T.insert_index(0, Direction.IN, itag="z")

    assert T.itags == ("z", "a", "_init_", "b")
    assert T.indices[0].group == T.indices[1].group
    assert T.label == "MyTensor"
    assert T.dtype == torch.complex64
    assert all(len(key) == 4 for key in T.sorted_keys)


# refusals

@pytest.mark.parametrize("position", [3, -1], ids=["past-end", "negative"])
def test_insert_index_rejects_out_of_range_positions(position):
    """A position outside 0 to the order is refused."""
    T = random_tensor("U1", 2, seed=62)
    with pytest.raises(ValueError, match=r"Position .* out of range \[0, 2\]"):
        T.insert_index(position, Direction.OUT)


def test_insert_index_rejects_a_scalar():
    """A scalar has no group to give the new index."""
    with pytest.raises(ValueError, match="Cannot insert index into scalar tensor"):
        Tensor.from_scalar(1.0).insert_index(0, Direction.OUT)


# =======================================================
#                insert_index: correctness
# =======================================================

# dense reference

def _inserted(T, position, direction):
    """Copy of `T` with a trivial index tagged `z` inserted at `position`."""
    I = T.clone()
    I.insert_index(position, direction, itag="z")
    return I


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", [2, 4])
@pytest.mark.parametrize("direction", [Direction.OUT, Direction.IN], ids=["out", "in"])
def test_insert_index_matches_dense_reference(group_name, order, direction):
    """At every position, the dense tensor gains an axis of length one there,
    the new index is trivial, and generic blocks keep their outer multiplicity."""
    T = random_tensor(group_name, order, seed=63, dtype=torch.complex128)
    for position in range(order + 1):
        I = _inserted(T, position, direction)
        assert I.indices[position] == _trivial_index(group_name, direction)
        assert_charge_neutral(I)
        computed, reference = dense(I, T)
        assert torch.allclose(computed, reference.unsqueeze(position), **tolerance(T.dtype))
        if T.intw is not None:
            neutral = I.indices[position].sectors[0].charge
            for key, bridge in T.intw.items():
                new_key = key[:position] + (neutral,) + key[position:]
                assert I.intw[new_key].weights.shape == bridge.weights.shape


# =======================================================
#                    squeeze: arguments
# =======================================================

# refusals

def _squeeze_error_tensor(case):
    """Tensor whose index 0 `squeeze` refuses to remove."""
    group = make_group("U1")
    real = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3)))
    if case == "would-leave-one-index":
        return Tensor.zeros([_trivial_index("U1", Direction.OUT), real])
    sectors = {
        "dimension": (Sector(0, 2),),
        "charge": (Sector(1, 1),),
        "several-sectors": (Sector(0, 1), Sector(1, 1)),
    }[case]
    idx = Index(Direction.OUT, group, sectors=sectors)
    return Tensor.zeros([idx, real, real.flip()], itags=["z", "a", "b"])


@pytest.mark.parametrize(
    "case, match",
    [
        ("dimension", "is not trivial"),
        ("charge", "is not trivial"),
        ("several-sectors", "is not trivial"),
        ("would-leave-one-index", "would leave 1 index"),
    ],
)
def test_squeeze_rejects(case, match):
    """Only a trivial index can be removed, and never down to a single index."""
    T = _squeeze_error_tensor(case)
    with pytest.raises(ValueError, match=match):
        T.squeeze(0)


@pytest.mark.parametrize("position", [-1, 3], ids=["negative", "past-end"])
def test_squeeze_rejects_out_of_range_positions(position):
    """A position outside the axes is refused."""
    T = _inserted(random_tensor("U1", 2, seed=71), 0, Direction.OUT)
    with pytest.raises(ValueError, match="out of range"):
        T.squeeze(position)


# sorted keys

@pytest.mark.proto_only
def test_squeeze_clears_the_sorted_keys():
    """Squeezing clears the cache of sorted keys."""
    T = _inserted(random_tensor("U1", 2, seed=72), 0, Direction.OUT)
    assert T.sorted_keys
    assert T._sorted_keys is not None
    T.squeeze(0)
    assert T._sorted_keys is None


# =======================================================
#                   squeeze: correctness
# =======================================================

# round trip

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", [2, 4])
@pytest.mark.parametrize("direction", [Direction.OUT, Direction.IN], ids=["out", "in"])
def test_squeeze_undoes_insert_index(group_name, order, direction):
    """Squeezing an inserted index restores the tensor exactly, at every position."""
    T = random_tensor(group_name, order, seed=73)
    T.label = "MyTensor"
    for position in range(order + 1):
        S = _inserted(T, position, direction)
        assert S.squeeze(position) is None
        _assert_identical(S, T)
        assert S.label == "MyTensor"


# dense reference

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", [2, 4])
@pytest.mark.parametrize("direction", [Direction.OUT, Direction.IN], ids=["out", "in"])
def test_squeeze_matches_dense_reference(group_name, order, direction):
    """Squeezing a trivial index that a tensor was built with drops an axis of
    length one from the dense tensor, at every position."""
    for position in range(order + 1):
        T = _with_trivial(group_name, order, position, direction, seed=74)
        S = T.clone()
        S.squeeze(position)
        assert S.itags == tuple(t for t in T.itags if t != "z")
        computed, reference = dense(S, T)
        assert torch.allclose(computed, reference.squeeze(position), **tolerance(T.dtype))


# =======================================================
#               trim_zero_blocks: arguments
# =======================================================

# eps

def _two_blocks(large, small):
    """U(1) matrix of two 1x1 blocks with the given values."""
    idx = Index(Direction.IN, make_group("U1"), sectors=(Sector(0, 1), Sector(1, 1)))
    data = {(0, 0): torch.tensor([[large]]), (1, 1): torch.tensor([[small]])}
    return Tensor(indices=(idx, idx.flip()), itags=("a", "b"), data=data, dtype=torch.float64)


def test_trim_zero_blocks_eps_is_relative_to_the_norm():
    """The threshold is `eps` times the norm: a residual survives the default eps
    beside a block of order one, falls to a larger eps, and falls to the default
    eps beside a much larger block."""
    machine_eps = torch.finfo(torch.float64).eps
    T = _two_blocks(1.0, 5 * machine_eps)
    assert T.trim_zero_blocks() is None
    assert set(T.data) == {(0, 0), (1, 1)}

    T.trim_zero_blocks(eps=10 * machine_eps)
    assert set(T.data) == {(0, 0)}

    T = _two_blocks(1e14, 1e-3)
    T.trim_zero_blocks()
    assert set(T.data) == {(0, 0)}


# =======================================================
#              trim_zero_blocks: correctness
# =======================================================

# negligible blocks

_MACHINE_EPS = torch.finfo(torch.float64).eps


@pytest.mark.parametrize(
    "values, removed",
    [
        pytest.param([1e-20, 1e-20, 1e-20, 1e-20], True, id="tiny"),
        pytest.param([-_MACHINE_EPS / 2, -_MACHINE_EPS / 3, -_MACHINE_EPS / 4,
                      -_MACHINE_EPS / 5], True, id="tiny-negative"),
        pytest.param([_MACHINE_EPS / 2, -_MACHINE_EPS / 3, -_MACHINE_EPS / 4,
                      _MACHINE_EPS / 5], True, id="tiny-mixed-signs"),
        pytest.param([2.0, -_MACHINE_EPS / 3, _MACHINE_EPS / 2, -_MACHINE_EPS / 5], False,
                     id="one-large-value"),
        pytest.param([_MACHINE_EPS / 2 + 1j * _MACHINE_EPS / 3, _MACHINE_EPS / 4,
                      1j * _MACHINE_EPS / 5, _MACHINE_EPS / 6], True, id="tiny-complex"),
    ],
)
@pytest.mark.parametrize("group_name", GROUPS)
def test_trim_zero_blocks_removes_negligible_data(group_name, values, removed):
    """A block whose every value is negligible is removed with its intertwiner,
    the sectors it alone used are pruned, and the dense tensor is unchanged."""
    dtype = torch.complex128 if any(isinstance(v, complex) for v in values) else torch.float64
    T = random_tensor(group_name, 3, seed=81, dtype=dtype)
    key = max(T.data, key=lambda k: T.data[k].numel())
    pattern = torch.tensor(values, dtype=dtype)
    T.data[key] = pattern.repeat(T.data[key].numel() // 4 + 1)[:T.data[key].numel()] \
        .reshape(T.data[key].shape)
    expected = T.clone()

    T.trim_zero_blocks()
    assert (key not in T.data) is removed
    assert set(T.data) == set(expected.data) - ({key} if removed else set())
    if T.intw is not None:
        assert set(T.intw) == set(T.data)
    for axis, idx in enumerate(T.indices):
        assert {s.charge for s in idx.sectors} == {k[axis] for k in T.data}
    computed, reference = dense(T, expected)
    assert torch.allclose(computed, reference, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_trim_zero_blocks_removes_blocks_of_zero_weights(group_name):
    """A generic block whose weights vanish is removed even though its data does
    not, and every other block stays."""
    T = random_tensor(group_name, 3, seed=82)
    zeroed = list(T.data)[::2]
    for key in zeroed:
        T.intw[key].weights[:] = 0.0
    T.trim_zero_blocks()
    assert set(T.data) == set(T.intw)
    assert not set(zeroed) & set(T.data)
    assert len(T.data) > 0


@pytest.mark.parametrize("group_name", GROUPS)
def test_trim_zero_blocks_keeps_a_tensor_without_negligible_blocks(group_name):
    """Nothing is removed from a tensor whose blocks are all significant."""
    T = random_tensor(group_name, 4, seed=83)
    expected = T.clone()
    T.trim_zero_blocks()
    _assert_identical(T, expected)


# edge cases

def test_trim_zero_blocks_empties_a_zero_tensor():
    """An identically zero tensor loses every block."""
    idx = Index(Direction.OUT, make_group("U1"), sectors=(Sector(0, 2), Sector(1, 2)))
    T = Tensor.zeros([idx, idx.flip()], itags=["a", "b"])
    T.trim_zero_blocks()
    assert T.data == {}
    assert T.norm() == 0.0


def test_trim_zero_blocks_keeps_an_index_with_no_surviving_sector():
    """An index whose sectors no remaining block references is left as it is."""
    group = make_group("U1")
    idx = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    T = Tensor.random([idx, idx.flip()], seed=6)
    T.data[(0, 0)] = torch.zeros_like(T.data[(0, 0)])
    unrelated = Index(Direction.OUT, group, sectors=(Sector(5, 2),))
    T.indices = (unrelated, T.indices[1])

    T.trim_zero_blocks()

    assert T.indices[0] is unrelated
