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


"""Tests for the high-level decomposition `decomp`.

The first section pins down the arguments: every form of `axes`, the spelling of
`mode`, the itags that each `itag` gives every factor, the bond directions that
each `flow` gives, and one table of refusals. The second states what the factors
are, across the groups of `builders`, a table of row selections and every mode:

- The factors contract back to the input, and the orthogonal ones are isometries.
- SVD, UR and LV are built from one SVD, and RSVD at full rank reproduces it.
- Truncation keeps the globally largest singular values, and the error of the
  truncated product is the weight of the values it drops.

The low-level `svd`, `qr` and `eig` are tested in `test_factorize.py`.
"""

import math

import pytest
import torch

from nicole import Direction, Index, Sector, Tensor, U1Group, allclose, contract, decomp, identity

from ..builders import GROUPS, align_itags, parametrize_positions, random_tensor, swept_tensor
from ..utils import assert_charge_neutral, assert_dtype_coherent

pytest_generate_tests = parametrize_positions

MODES = ["SVD", "RSVD", "UR", "LV", "QR"]
FLOWS = ["><", ">>", "<<"]

# Rows of a random tensor of a given order, by position or itag.
AXIS_CASES = [
    pytest.param(2, 0, id="matrix-first"),
    pytest.param(2, 1, id="matrix-second"),
    pytest.param(3, "b", id="middle-by-itag"),
    pytest.param(4, 3, id="last"),
    pytest.param(4, [0, 2], id="two-apart"),
    pytest.param(4, ["d", "b"], id="two-by-itag-unsorted"),
    pytest.param(5, [0, 1, 3], id="three"),
    pytest.param(6, 4, id="order-6-single"),
    pytest.param(6, [1, 3, 5], id="order-6-three"),
    pytest.param(6, [0, 1, 2, 3], id="order-6-four"),
]

# Bond directions on the first and the last factor, for a mode and a flow. SVD
# places S between them, whose indices point against both.
_FLOW_DIRECTIONS = {
    "SVD": {"><": ("OUT", "OUT"), ">>": ("OUT", "IN"), "<<": ("IN", "OUT")},
    "UR": {"><": ("OUT", "IN"), ">>": ("OUT", "IN"), "<<": ("IN", "OUT")},
    "LV": {"><": ("IN", "OUT"), ">>": ("OUT", "IN"), "<<": ("IN", "OUT")},
}
_FLOW_DIRECTIONS["RSVD"] = _FLOW_DIRECTIONS["SVD"]
_FLOW_DIRECTIONS["QR"] = _FLOW_DIRECTIONS["UR"]

# A target rank above any total rank, which makes RSVD a complete decomposition.
_FULL_RANK = {"nkeep": 10**6, "seed": 0}


def _decomp(T, axes, mode, **kwargs):
    """`decomp`, at full rank when the mode is RSVD and no truncation is given."""
    if mode.upper() == "RSVD" and "trunc" not in kwargs:
        kwargs["trunc"] = _FULL_RANK
    return decomp(T, axes, mode=mode, **kwargs)


def _row_positions(T, axes):
    """Sorted positions of the rows `axes` of `T`."""
    axes = axes if isinstance(axes, list) else [axes]
    return sorted(a if isinstance(a, int) else T.itags.index(a) for a in axes)


def _product(factors):
    """Contract the factors of a decomposition along their bonds."""
    X = factors[0]
    for F in factors[1:]:
        X = contract(X, F, axes=(len(X.indices) - 1, 0))
    return X


def _tolerance(dtype):
    """Tolerances of a reconstruction at a dtype."""
    if dtype in (torch.float32, torch.complex64):
        return {"rtol": 1e-3, "atol": 1e-4}
    return {"rtol": 1e-9, "atol": 1e-10}


def _assert_reconstructs(T, factors, dtype=torch.float64):
    """The contracted factors equal `T`."""
    X = align_itags(_product(factors), T.itags)
    assert allclose(X, T, **_tolerance(dtype))


def _singular_values(S):
    """Singular values on the diagonal of an `S` factor, with the charge of each."""
    values = []
    for key, block in S.data.items():
        mat = block if S.intw is None else block.squeeze(-1)
        values.extend((float(v), key[0]) for v in torch.diagonal(mat).abs())
    return values


# =======================================================
#                    decomp: arguments
# =======================================================

# forms of axes and mode

@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize("mode", MODES)
def test_decomp_axes_forms_agree(group_name, mode):
    """A position and an itag select the same row, and so do positions and
    itags of several rows in any order and mixture."""
    T = random_tensor(group_name, 4, seed=3)
    for forms in ([1, "b"], [[1, 3], ["d", "b"], ["b", 3], (3, 1)]):
        expected = _decomp(T, forms[0], mode)
        for axes in forms[1:]:
            factors = _decomp(T, axes, mode)
            for F, E in zip(factors, expected):
                assert F.itags == E.itags
                assert allclose(F, E)


@pytest.mark.parametrize("spelling, mode", [
    ("svd", "SVD"), ("rsvd", "RSVD"), ("ur", "UR"), ("Ur", "UR"), ("lV", "LV"), ("qr", "QR"),
])
@pytest.mark.parametrize("axes", [0, [0, 1]])
def test_decomp_mode_is_case_insensitive(spelling, mode, axes):
    """A mode in any case gives the factors of its upper-case spelling."""
    T = random_tensor("U1", 3, seed=4)
    for F, E in zip(_decomp(T, axes, spelling), _decomp(T, axes, mode)):
        assert F.indices == E.indices
        assert allclose(F, E)


# itags and flow

@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("itag", [None, "k", ("l", "r")], ids=["default", "string", "pair"])
@pytest.mark.parametrize("order, axes", [(3, 1), (4, [2, 0])], ids=["single", "two"])
def test_decomp_factor_itags(group_name, mode, itag, order, axes):
    """The first factor carries the rows in their order in the input and then
    the bond, and the last carries the bond and then the columns. SVD tags its
    bond ends apart, UR and QR use the left tag on both ends, and LV the right."""
    T = random_tensor(group_name, order, seed=5)
    factors = _decomp(T, axes, mode, itag=itag)
    assert len(factors) == (3 if mode in ("SVD", "RSVD") else 2)

    left, right = ("_bond_L", "_bond_R") if itag is None else \
        (itag, itag) if isinstance(itag, str) else itag
    first_tag, last_tag = {"UR": (left, left), "QR": (left, left), "LV": (right, right)} \
        .get(mode, (left, right))
    rows = _row_positions(T, axes)
    cols = [i for i in range(order) if i not in rows]

    assert factors[0].itags == tuple(T.itags[i] for i in rows) + (first_tag,)
    assert factors[-1].itags == (last_tag,) + tuple(T.itags[i] for i in cols)
    if len(factors) == 3:
        assert factors[1].itags == (left, right)


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("flow", FLOWS)
@pytest.mark.parametrize("row_direction", ["OUT", "IN"])
def test_decomp_flow_sets_the_bond_directions(group_name, mode, flow, row_direction):
    """Each flow fixes the bond directions whatever the direction of the row
    index, and the factors still contract back to the input."""
    T = random_tensor(group_name, 3, seed=6)
    if row_direction == "IN":
        T = T.permute([1, 0, 2])
    assert T.indices[0].direction == Direction[row_direction]

    factors = _decomp(T, 0, mode, flow=flow)
    first, last = (Direction[d] for d in _FLOW_DIRECTIONS[mode][flow])
    assert factors[0].indices[-1].direction == first
    assert factors[-1].indices[0].direction == last
    if len(factors) == 3:
        S = factors[1]
        assert (S.indices[0].direction, S.indices[1].direction) == (first.reverse(), last.reverse())
    _assert_reconstructs(T, factors)


# repeated itags

def test_decomp_positions_resolve_repeated_itags():
    """Rows given by position work on a tensor whose itags repeat."""
    T = random_tensor("U1", 3, seed=7)
    T.retag(["x", "x", "y"])
    U, S, Vh = decomp(T, [0, 1])
    assert U.itags == ("x", "x", "_bond_L")
    assert Vh.itags == ("_bond_R", "y")
    assert allclose(_product((U, S, Vh)), T, **_tolerance(T.dtype))


# refusals

def _error_case(case, group_name):
    """Tensor and arguments of one refused decomposition."""
    T = random_tensor(group_name, 3, seed=8)
    if case == "ambiguous-itag":
        T.retag(["a", "a", "c"])
        return T, {"axes": "a"}
    return T, {
        "invalid-mode": {"axes": 0, "mode": "invalid"},
        "invalid-flow": {"axes": 0, "flow": "<>"},
        "itag-triple": {"axes": 0, "itag": ("a", "b", "c")},
        "itag-number": {"axes": 0, "itag": 123},
        "itag-list": {"axes": 0, "itag": ["l", "r"]},
        "unknown-itag": {"axes": "z"},
        "axis-out-of-range": {"axes": 5},
        "negative-axis": {"axes": -1},
        "axis-type": {"axes": 1.5},
        "one-row-sequence": {"axes": ["a"]},
        "every-axis": {"axes": [0, 1, 2]},
        "duplicate-rows": {"axes": [0, 0]},
        "duplicate-rows-mixed": {"axes": [0, "a"]},
        "unknown-row-itag": {"axes": ["a", "z"]},
        "row-out-of-range": {"axes": [0, 7]},
        "row-type": {"axes": [0, 1.5]},
        "rsvd-without-trunc": {"axes": 0, "mode": "RSVD"},
        "rsvd-thresh-only": {"axes": 0, "mode": "RSVD", "trunc": {"thresh": 0.1}},
    }[case]


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize(
    "case, error, match",
    [
        ("invalid-mode", ValueError, "Invalid mode 'invalid'"),
        ("invalid-flow", ValueError, "Invalid flow '<>'"),
        ("itag-triple", ValueError, "itag must be None, a string, or a tuple of two strings"),
        ("itag-number", ValueError, "itag must be None, a string, or a tuple of two strings"),
        ("itag-list", ValueError, "itag must be None, a string, or a tuple of two strings"),
        ("unknown-itag", ValueError, "itag 'z' not found"),
        ("ambiguous-itag", ValueError, "Ambiguous axis specification"),
        ("axis-out-of-range", ValueError, r"Axis index 5 out of range \[0, 3\)"),
        ("negative-axis", ValueError, r"Axis index -1 out of range"),
        ("axis-type", TypeError, "Axis must be int or str"),
        ("one-row-sequence", ValueError, "must specify at least 2 axes"),
        ("every-axis", ValueError, "Cannot decompose over every axis"),
        ("duplicate-rows", ValueError, "Duplicate axes specified"),
        ("duplicate-rows-mixed", ValueError, "Duplicate axes specified"),
        ("unknown-row-itag", ValueError, "Axis tag 'z' not found"),
        ("row-out-of-range", ValueError, r"Axis position 7 out of range \[0, 3\)"),
        ("row-type", TypeError, "Axis must be int or str"),
        ("rsvd-without-trunc", ValueError, r"requires trunc=\{'nkeep': \.\.\.\}"),
        ("rsvd-thresh-only", ValueError, r"requires trunc=\{'nkeep': \.\.\.\}"),
    ],
)
def test_decomp_rejects(group_name, case, error, match):
    """Every refused combination of tensor and arguments raises its message."""
    T, kwargs = _error_case(case, group_name)
    with pytest.raises(error, match=match):
        decomp(T, **kwargs)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "trunc, error, match",
    [
        ([1], TypeError, "trunc must be a dict"),
        ({"rank": 1}, ValueError, "Invalid truncation mode"),
        ({"nkeep": 2, "n_iter": 4}, ValueError, "Invalid truncation mode"),
    ],
    ids=["not-a-dict", "unknown-key", "misspelled-tuning"],
)
def test_decomp_rejects_malformed_trunc(mode, trunc, error, match):
    """Every mode checks `trunc`, QR included, though QR never truncates."""
    T = random_tensor("U1", 3, seed=9)
    with pytest.raises(error, match=match):
        decomp(T, 0, mode=mode, trunc=trunc)


# =======================================================
#                   decomp: correctness
# =======================================================

# reconstruction

def _assert_isometry(F, axes):
    """Contracting `F` with its conjugate over `axes` leaves the identity of the
    remaining bond."""
    if axes[0] == 0:
        X = contract(F.conj(), F, axes=(axes, axes))
    else:
        X = contract(F, F.conj(), axes=(axes, axes))
    expected = identity(X.indices[0], itags=X.itags, dtype=X.dtype)
    assert allclose(X, expected, rtol=1e-9, atol=1e-10)


# UR and LV are an SVD followed by a contraction, which
# `test_decomp_modes_share_one_svd` checks up to order 6, so the cases of order 6
# run the three distinct kernels only. Z2xSU2 has the most blocks at order 6, so
# there it runs one case per kernel, each with a different number of rows: every
# kernel and every number of rows still meets Z2xSU2 at order 6, and every
# pairing of them meets SU2 and U1xSU2.
_Z2XSU2_ORDER_6 = {("SVD", "order-6-four"), ("RSVD", "order-6-single"), ("QR", "order-6-three")}

_RECONSTRUCTION_CASES = [
    pytest.param(group_name, *case.values, mode, id=f"{mode}-{case.id}-{group_name}")
    for case in AXIS_CASES for mode in MODES for group_name in GROUPS
    if case.values[0] < 6
    or mode in ("SVD", "RSVD", "QR")
    and (group_name != "Z2xSU2" or (mode, case.id) in _Z2XSU2_ORDER_6)
]


@pytest.mark.parametrize("group_name, order, axes, mode", _RECONSTRUCTION_CASES)
def test_decomp_reconstructs_with_isometric_factors(group_name, order, axes, mode):
    """The factors conserve charge and contract back to the input. U and Q have
    orthonormal columns over the rows, and Vh and V orthonormal rows over the
    columns."""
    T = random_tensor(group_name, order, seed=10 + order, dtype=torch.complex128)
    factors = _decomp(T, axes, mode)
    for F in factors:
        assert_charge_neutral(F)
    _assert_reconstructs(T, factors)

    n_rows = len(_row_positions(T, axes))
    if mode in ("SVD", "RSVD", "UR", "QR"):
        _assert_isometry(factors[0], list(range(n_rows)))
    if mode in ("SVD", "RSVD", "LV"):
        _assert_isometry(factors[-1], list(range(1, order - n_rows + 1)))


# position sweeps

@pytest.mark.parametrize("mode", MODES)
def test_decomp_reconstructs_at_any_row_positions(row_case, mode):
    """The factors of a generic tensor contract back to it wherever its rows sit
    in the coupling tree.

    The cases are those of `row_layouts`, in both direction patterns.
    """
    group_name, flip, order, rows = row_case
    T = swept_tensor(group_name, order, flip, seed=23)
    _assert_reconstructs(T, _decomp(T, list(rows) if len(rows) > 1 else rows[0], mode))


# modes and factors

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order, axes", [(3, 1), (4, [0, 2]), (6, [1, 3, 5])],
                         ids=["single", "two", "order-6-three"])
def test_decomp_modes_share_one_svd(group_name, order, axes):
    """UR returns the U of SVD and the product of its S and Vh, and LV the
    product of its U and S and its Vh, under the flows that match."""
    T = random_tensor(group_name, order, seed=30 + order)

    U, S, Vh = decomp(T, axes, mode="SVD", flow=">>")
    U_ur, R = decomp(T, axes, mode="UR")
    assert allclose(U_ur, U)
    assert allclose(R, contract(S, Vh, axes=(1, 0)))

    U, S, Vh = decomp(T, axes, mode="SVD", flow="<<")
    L, V = decomp(T, axes, mode="LV")
    assert allclose(L, contract(U, S, axes=(len(U.indices) - 1, 0)))
    assert allclose(V, Vh)


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("flow", FLOWS)
def test_decomp_svd_s_is_diagonal_and_descending(group_name, flow):
    """S is a diagonal tensor whose values, in magnitude, descend in each sector."""
    T = random_tensor(group_name, 4, seed=35)
    _, S, _ = decomp(T, [0, 1], flow=flow)
    assert S.label == "Diagonal"
    for block in S.data.values():
        mat = block if S.intw is None else block.squeeze(-1)
        assert torch.equal(mat, torch.diag(torch.diagonal(mat)))
        values = torch.diagonal(mat).abs()
        assert torch.all(values[:-1] >= values[1:])


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64,
                                   torch.complex128])
def test_decomp_keeps_the_dtype(group_name, mode, dtype):
    """Every factor declares the dtype of the input and holds it in its blocks
    and intertwiner weights, and the factors reconstruct at that precision."""
    T = random_tensor(group_name, 3, seed=40, dtype=dtype)
    factors = _decomp(T, [0, 2], mode)
    for F in factors:
        assert F.dtype is dtype
        assert_dtype_coherent(F)
    _assert_reconstructs(T, factors, dtype)


# truncation

def _spectrum(T, axes):
    """Singular values of the untruncated decomposition, largest first."""
    _, S, _ = decomp(T, axes)
    return sorted(_singular_values(S), reverse=True)


def _expected_kept(spectrum, trunc):
    """Values that `trunc` keeps: those above `thresh`, then the `nkeep` largest."""
    kept = [entry for entry in spectrum if entry[0] >= trunc.get("thresh", -math.inf)]
    return kept[:trunc.get("nkeep", len(kept))]


def _truncations(spectrum):
    """A `nkeep` that drops the smallest value, a `thresh` that keeps the larger
    half, at least two values, and both at once, where `nkeep` drops one more,
    so that each cuts something different and none drops every value."""
    values = [v for v, _ in spectrum]
    half = max(2, len(values) // 2)
    middle = 0.5 * (values[half] + values[half - 1])
    return [{"nkeep": len(values) - 1}, {"thresh": middle},
            {"thresh": middle, "nkeep": half - 1}]


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("axes", [0, [0, 2]], ids=["single", "two"])
def test_decomp_truncation_keeps_the_largest_values(group_name, axes):
    """`nkeep` keeps the globally largest singular values, `thresh` those above
    it in every sector, and both apply `thresh` first. UR and LV keep the same
    bond, and the truncated product misses the input by exactly the weight of
    the dropped values, each counted with the dimension of its irrep."""
    T = random_tensor(group_name, 4, seed=50)
    spectrum = _spectrum(T, axes)
    group = T.indices[0].group

    for trunc in _truncations(spectrum):
        U, S, Vh = decomp(T, axes, trunc=trunc)
        kept = sorted(_singular_values(S), reverse=True)
        expected = _expected_kept(spectrum, trunc)
        assert len(kept) == len(expected) < len(spectrum)
        assert torch.allclose(torch.tensor([v for v, _ in kept]),
                              torch.tensor([v for v, _ in expected]), rtol=1e-10)
        assert sorted(q for _, q in kept) == sorted(q for _, q in expected)

        for mode, flow in (("UR", ">>"), ("LV", "<<")):
            first, _ = decomp(T, axes, mode=mode, trunc=trunc)
            U_flow, _, _ = decomp(T, axes, flow=flow, trunc=trunc)
            assert first.indices[-1] == U_flow.indices[-1]

        dropped = sum(v**2 * group.irrep_dim(q) for v, q in spectrum) \
            - sum(v**2 * group.irrep_dim(q) for v, q in kept)
        error = T - align_itags(_product((U, S, Vh)), T.itags)
        assert error.norm()**2 == pytest.approx(dropped, rel=1e-8, abs=1e-10)


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_decomp_rsvd_matches_svd_under_truncation(group_name):
    """RSVD under `nkeep` keeps the bond and the singular values of SVD on a
    spectrum it resolves, and its truncated factors stay isometries."""
    T = random_tensor(group_name, 4, seed=60)
    U, S, _ = decomp(T, [0, 1], trunc={"nkeep": 5})
    U_r, S_r, Vh_r = decomp(T, [0, 1], mode="RSVD", trunc={"nkeep": 5, "seed": 2})

    assert U_r.indices[-1].sectors == U.indices[-1].sectors
    assert allclose(S_r, S, rtol=1e-9, atol=1e-11)
    _assert_isometry(U_r, [0, 1])
    _assert_isometry(Vh_r, [1, 2])


def test_decomp_qr_ignores_a_well_formed_trunc():
    """QR never truncates, so a valid `trunc` leaves its factors unchanged."""
    T = random_tensor("U1", 3, seed=70)
    Q, R = decomp(T, 0, mode="QR", trunc={"nkeep": 1, "thresh": 10.0})
    Q0, R0 = decomp(T, 0, mode="QR")
    assert allclose(Q, Q0) and allclose(R, R0)


def test_decomp_qr_mode_runs_no_svd():
    """QR mode does not fail where only an SVD would.

    LAPACK's SVD does not converge on a NaN matrix of at least three rows and
    columns, where its QR decomposition returns NaN without complaint.
    """
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 3),))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 3),))
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=3)
    for block in T.data.values():
        block.fill_(float("nan"))

    with pytest.raises(torch.linalg.LinAlgError):
        decomp(T, axes=0, mode="SVD")
    _, R = decomp(T, axes=0, mode="QR")
    assert all(block.isnan().any() for block in R.data.values())
