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


"""Tests for the low-level factorizations `svd`, `qr` and `eig`.

The first section pins down their arguments and outputs: the forms they return,
the itags and bond conventions of the factors, the layout of generic blocks, and
one table of refusals. The second states what they compute:

- Abelian factors equal a dense torch factorization of each charge sector.
- For every group the factors reconstruct the input, U, Q and Vh are isometries,
  and R is upper triangular.
- Truncation keeps the globally largest singular values and reports the weight
  it drops, under the exact engine and the randomized one.
- `eig` satisfies `T U = U diag(D)` in every sector, sorts and truncates by
  `order`, and honors `is_hermitian`.

The high-level `decomp` is tested in `test_decomp.py`.
"""

import math

import pytest
import torch
from nicole.decomp import eig, qr, svd

from nicole import Direction, Index, Sector, Tensor, U1Group, allclose, contract, diag, identity

from ..builders import (
    ABELIAN_GROUPS,
    GENERIC_GROUPS,
    GROUPS,
    align_itags,
    make_group,
    parametrize_positions,
    random_tensor,
    swept_tensor,
)
from ..utils import assert_charge_neutral, assert_dtype_coherent

pytest_generate_tests = parametrize_positions

# Order of a random tensor and the axis split from the others.
AXIS_CASES = [
    pytest.param(2, 0, id="matrix-rows"),
    pytest.param(2, 1, id="matrix-columns"),
    pytest.param(3, 1, id="middle"),
    pytest.param(4, "c", id="by-itag"),
    pytest.param(5, 4, id="last"),
    pytest.param(6, 3, id="order-6"),
]
DTYPES = [torch.float32, torch.float64, torch.complex64, torch.complex128]


def _position(T, axis):
    """Position of an axis given by position or itag."""
    return axis if isinstance(axis, int) else T.itags.index(axis)


def _sector_matrices(T, axis):
    """Matrix of each charge of an axis of a tensor, its blocks flattened past
    that axis and laid side by side in the order of `T.data`."""
    position = _position(T, axis)
    M = T.permute([position] + [i for i in range(len(T.indices)) if i != position])
    rows = {}
    for key, block in M.data.items():
        rows.setdefault(key[0], []).append(block.reshape(block.shape[0], -1))
    return {q: torch.cat(blocks, dim=1) for q, blocks in rows.items()}


def _svd_product(U, S, Vh):
    """Contract the factors of `svd`, with the singular values on a diagonal."""
    bond = U.indices[1]
    middle = diag(S, bond, itags=(U.itags[1], Vh.itags[0]))
    return contract(contract(U, middle, axes=(1, 0)), Vh, axes=(1, 0))


def _tolerance(dtype):
    """Tolerances of a factorization at a dtype."""
    if dtype in (torch.float32, torch.complex64):
        return {"rtol": 1e-3, "atol": 1e-4}
    return {"rtol": 1e-9, "atol": 1e-10}


def _assert_reconstructs(T, product, dtype=torch.float64):
    """`product` equals `T` up to the order of its axes."""
    assert allclose(align_itags(product, T.itags), T, **_tolerance(dtype))


def _assert_isometry(F, axes):
    """Contracting `F` with its conjugate over `axes` leaves the identity of the
    remaining bond."""
    if axes[0] == 0:
        X = contract(F.conj(), F, axes=(axes, axes))
    else:
        X = contract(F, F.conj(), axes=(axes, axes))
    expected = identity(X.indices[0], itags=X.itags, dtype=X.dtype)
    assert allclose(X, expected, rtol=1e-9, atol=1e-10)


def _flat_values(blocks):
    """Values of a dict of 1D arrays, largest first."""
    return sorted((float(v) for array in blocks.values() for v in array), reverse=True)


def _weighted_square(group, blocks):
    """Sum of squared values, each counted with the dimension of its irrep."""
    return sum(group.irrep_dim(key[0]) * float((s**2).sum()) for key, s in blocks.items())


# =======================================================
#                  svd and qr: arguments
# =======================================================

# outputs

def test_svd_returns_singular_values_by_key():
    """`svd` returns U, a dict of 1D singular values keyed `(q, q)`, and Vh, and
    adds a dict of auxiliary data on request."""
    T = random_tensor("U1", 3, seed=1)
    U, S, Vh = svd(T, 0)
    assert isinstance(U, Tensor) and isinstance(Vh, Tensor) and isinstance(S, dict)
    for key, s in S.items():
        assert key[0] == key[1] and s.ndim == 1 and len(s) > 0

    *factors, info = svd(T, 0, requires_info=True)
    assert len(factors) == 3
    assert set(info) == {"discarded_weight", "engine", "fallbacks"}
    assert isinstance(info["discarded_weight"], float)
    assert info["engine"] == "exact" and info["fallbacks"] == {}


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("func", ["svd", "qr"])
@pytest.mark.parametrize("order, axis", AXIS_CASES)
def test_factor_itags_and_bond(group_name, func, order, axis):
    """The first factor carries the split axis and the bond, which points against
    it and holds the row charges of the input. The second carries the bond and
    the other axes in their order."""
    T = random_tensor(group_name, order, seed=2)
    position = _position(T, axis)
    if func == "svd":
        left, _, right = svd(T, axis)
        tags = ("_bond_L", "_bond_R")
    else:
        left, right = qr(T, axis)
        tags = ("_bond", "_bond")

    others = tuple(t for i, t in enumerate(T.itags) if i != position)
    assert left.itags == (T.itags[position], tags[0])
    assert right.itags == (tags[1],) + others

    row, bond = T.indices[position], left.indices[1]
    assert left.indices[0] == row
    assert bond.direction == row.direction.reverse()
    assert right.indices[0] == bond.flip()
    assert set(bond.charges()) == {key[position] for key in T.data}


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_factors_have_the_generic_layout(group_name):
    """A generic U or Q has one component per block, at the weight of the
    identity, while Vh and R keep the intertwiner keys of the input, R its very
    weights."""
    T = random_tensor(group_name, 3, seed=3)
    U, _, Vh = svd(T, 0)
    Q, R = qr(T, 0)
    group = make_group(group_name)

    for F in (U, Q):
        for key, block in F.data.items():
            bridge = F.intw[key]
            assert block.ndim == 3 and block.shape[-1] == 1
            assert bridge.weights.shape == (1, 1)
            assert math.isclose(bridge.weights[0, 0].item(), math.sqrt(group.irrep_dim(key[0])))
    assert set(Vh.intw) == set(T.intw) == set(R.intw)
    for key, bridge in R.intw.items():
        assert torch.allclose(bridge.weights, T.intw[key].weights.to(bridge.weights.dtype))
    for axis in (1, 2):
        assert svd(T, axis)[2].intw and qr(T, axis)[1].intw


# refusals

def _axis_error_tensor(case, group_name):
    """Tensor and axis of one refused `svd` or `qr`."""
    T = random_tensor(group_name, 3, seed=4)
    if case == "ambiguous-itag":
        T.retag(["a", "b", "a"])
        return T, "a"
    return T, {"out-of-range": 5, "negative": -1, "unknown-itag": "nonexistent",
               "not-an-axis": 1.5}[case]


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize("func", [svd, qr], ids=["svd", "qr"])
@pytest.mark.parametrize(
    "case, error, match",
    [
        ("out-of-range", ValueError, r"Axis index 5 out of range \[0, 3\)"),
        ("negative", ValueError, "Axis index -1 out of range"),
        ("unknown-itag", ValueError, "itag 'nonexistent' not found"),
        ("ambiguous-itag", ValueError, "Ambiguous axis specification"),
        ("not-an-axis", TypeError, "Axis must be int or str"),
    ],
)
def test_factorizations_reject_axes(group_name, func, case, error, match):
    """`svd` and `qr` refuse an axis that does not resolve to one index."""
    T, axis = _axis_error_tensor(case, group_name)
    with pytest.raises(error, match=match):
        func(T, axis)


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"trunc": ("nkeep", 3)}, TypeError, "trunc must be a dict"),
        ({"trunc": {"invalid_mode": 3}}, ValueError, "Invalid truncation mode"),
        (
            {"trunc": {"nkeep": 5, "n_iter": 4}, "engine": "random"},
            ValueError,
            "Invalid truncation mode",
        ),
        ({"engine": "approximate"}, ValueError, "Invalid engine 'approximate'"),
        ({"engine": "random"}, ValueError, r"requires trunc=\{'nkeep': \.\.\.\}"),
        (
            {"engine": "random", "trunc": {"thresh": 0.1}},
            ValueError,
            r"requires trunc=\{'nkeep': \.\.\.\}",
        ),
    ],
    ids=["trunc-not-a-dict", "unknown-trunc-key", "misspelled-tuning", "unknown-engine",
         "random-without-trunc", "random-thresh-only"],
)
def test_svd_rejects(kwargs, error, match):
    """`svd` refuses a malformed `trunc` and an engine it cannot run."""
    T = random_tensor("U1", 3, seed=5)
    with pytest.raises(error, match=match):
        svd(T, 0, **kwargs)


# dtypes

@pytest.mark.parametrize("dtype, value_dtype", [
    (torch.float32, torch.float32), (torch.float64, torch.float64),
    (torch.complex64, torch.float32), (torch.complex128, torch.float64),
])
@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_factor_dtypes(group_name, dtype, value_dtype):
    """U, Vh, Q and R keep the dtype of the input, and singular values are real
    at its precision."""
    T = random_tensor(group_name, 3, seed=6, dtype=dtype)
    U, S, Vh = svd(T, 0)
    Q, R = qr(T, 0)
    for F in (U, Vh, Q, R):
        assert F.dtype is dtype
        assert_dtype_coherent(F)
    assert all(s.dtype is value_dtype for s in S.values())
    _assert_reconstructs(T, _svd_product(U, S, Vh), dtype)
    _assert_reconstructs(T, contract(Q, R, axes=(1, 0)), dtype)


# =======================================================
#                 svd and qr: correctness
# =======================================================

# reconstruction

@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
@pytest.mark.parametrize("order, axis", AXIS_CASES)
def test_abelian_factors_match_dense_references(group_name, order, axis):
    """Each charge sector of an Abelian tensor has the singular values of a dense
    SVD of its matrix, a bond as wide as its rank, U and Q with orthonormal
    columns, and the R of a dense QR up to signs."""
    T = random_tensor(group_name, order, seed=7)
    matrices = _sector_matrices(T, axis)
    U, S, _ = svd(T, axis)
    Q, R = qr(T, axis)
    R_rows = _sector_matrices(R, 0)

    assert set(S) == {(q, q) for q in matrices}
    for q, mat in matrices.items():
        rank = min(mat.shape)
        assert torch.allclose(S[(q, q)], torch.linalg.svdvals(mat), rtol=1e-10, atol=1e-12)
        for F in (U, Q):
            block = F.data[(q, q)]
            assert block.shape == (mat.shape[0], rank)
            assert torch.allclose(block.mH @ block, torch.eye(rank, dtype=block.dtype),
                                  atol=1e-12)
        _, R_dense = torch.linalg.qr(mat, mode="reduced")
        assert torch.allclose(R_rows[q].abs(), R_dense.abs(), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order, axis", AXIS_CASES)
def test_svd_reconstructs_with_isometric_factors(group_name, order, axis):
    """U diag(S) Vh is the input, U has orthonormal columns and Vh orthonormal
    rows, singular values descend in each sector, and every factor conserves
    charge. Each value stands for a multiplet, so the squared values weighted by
    irrep dimension sum to the squared norm."""
    T = random_tensor(group_name, order, seed=8, dtype=torch.complex128)
    U, S, Vh = svd(T, axis)

    _assert_reconstructs(T, _svd_product(U, S, Vh))
    _assert_isometry(U, [0])
    _assert_isometry(Vh, list(range(1, order)))
    for F in (U, Vh):
        assert_charge_neutral(F)
    for s in S.values():
        assert torch.all(s >= 0) and torch.all(s[:-1] >= s[1:])
    assert math.isclose(_weighted_square(T.indices[0].group, S), T.norm()**2, rel_tol=1e-10)


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order, axis", AXIS_CASES)
def test_qr_reconstructs_with_isometric_q_and_triangular_r(group_name, order, axis):
    """QR is the input, Q has orthonormal columns, and R is upper triangular in
    each sector once its blocks are laid side by side."""
    T = random_tensor(group_name, order, seed=9, dtype=torch.complex128)
    Q, R = qr(T, axis)

    _assert_reconstructs(T, contract(Q, R, axes=(1, 0)))
    _assert_isometry(Q, [0])
    for F in (Q, R):
        assert_charge_neutral(F)
    for mat in _sector_matrices(R, 0).values():
        assert torch.equal(torch.tril(mat, diagonal=-1), torch.zeros_like(mat))


# position sweeps

def test_svd_and_qr_reconstruct_at_any_axis_position(axis_case):
    """The factors of a generic tensor contract back to it wherever the row axis
    sits in the coupling tree.

    The cases are those of `axis_layouts`, in both direction patterns.
    """
    group_name, flip, order, axis = axis_case
    T = swept_tensor(group_name, order, flip, seed=29)
    _assert_reconstructs(T, _svd_product(*svd(T, axis)))
    _assert_reconstructs(T, contract(*qr(T, axis), axes=(1, 0)))


# reduced qr

@pytest.mark.parametrize("rows, cols", [(10, 3), (3, 10), (5, 5), (1, 1)],
                         ids=["thin", "wide", "square", "minimal"])
def test_qr_is_reduced(rows, cols):
    """QR is reduced: Q is as wide and R as tall as the smaller dimension."""
    group = U1Group()
    T = Tensor.random([Index(Direction.OUT, group, sectors=(Sector(0, rows),)),
                       Index(Direction.IN, group, sectors=(Sector(0, cols),))],
                      itags=["a", "b"], seed=10)
    Q, R = qr(T, 0)
    rank = min(rows, cols)
    assert Q.data[(0, 0)].shape == (rows, rank)
    assert R.data[(0, 0)].shape == (rank, cols)
    _assert_reconstructs(T, contract(Q, R, axes=(1, 0)))


# truncation

def _svd_truncation(case, spectrum):
    """Truncation of a named case, sized from a descending spectrum. `thresh`
    keeps the larger half, at least two values, and with both `nkeep` drops one
    more, so no case drops every value."""
    half = max(2, len(spectrum) // 2)
    middle = 0.5 * (spectrum[half] + spectrum[half - 1])
    return {
        "nkeep-1": {"nkeep": 1},
        "nkeep-all-but-one": {"nkeep": len(spectrum) - 1},
        "thresh": {"thresh": middle},
        "both": {"thresh": middle, "nkeep": half - 1},
        "nkeep-above-rank": {"nkeep": 10**6},
    }[case]


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("case", ["nkeep-1", "nkeep-all-but-one", "thresh", "both",
                                  "nkeep-above-rank"])
def test_svd_truncation(group_name, case):
    """Truncation keeps the values a global `nkeep` and a per-sector `thresh`
    select, `thresh` first, and drops a sector it empties from the bond. The
    discarded weight is the weighted squared share of the dropped values, the
    squared norm the truncated product loses, and zero when nothing is cut."""
    T = random_tensor(group_name, 4, seed=11)
    group = T.indices[0].group
    _, S_full, _ = svd(T, 0)
    spectrum = _flat_values(S_full)
    trunc = _svd_truncation(case, spectrum)

    U, S, Vh, info = svd(T, 0, trunc=trunc, requires_info=True)
    expected = [v for v in spectrum if v >= trunc.get("thresh", -math.inf)]
    expected = expected[:trunc.get("nkeep", len(expected))]
    assert torch.allclose(torch.tensor(_flat_values(S)), torch.tensor(expected), rtol=1e-10)
    assert U.indices[1].dim == len(expected)
    for key, s in S.items():
        assert len(s) > 0 and torch.allclose(s, S_full[key][:len(s)], rtol=1e-10)

    total = _weighted_square(group, S_full)
    dropped = 1.0 - _weighted_square(group, S) / total
    assert 0.0 <= info["discarded_weight"] < 1.0
    assert info["discarded_weight"] == pytest.approx(dropped, rel=1e-8, abs=1e-14)
    if len(expected) == len(spectrum):
        assert info["discarded_weight"] == 0.0
    kept_norm = _svd_product(U, S, Vh).norm()**2
    assert info["discarded_weight"] == pytest.approx(1.0 - kept_norm / T.norm()**2,
                                                     rel=1e-8, abs=1e-14)


# =======================================================
#                  svd: randomized engine
# =======================================================

def _graded_tensor(seed=7):
    """3rd-order U(1) tensor whose sectors have comfortably different sizes."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 8), Sector(1, 10), Sector(2, 6)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 7), Sector(1, 9)))
    idx3 = Index(Direction.IN, group, sectors=(Sector(0, 5), Sector(1, 6)))
    return Tensor.random([idx1, idx2, idx3], itags=["a", "b", "c"], seed=seed)


@pytest.mark.parametrize("group_name, dtype, nkeep", [
    ("U1", torch.float64, 6), ("U1", torch.complex128, 6), ("SU2", torch.float64, 2),
])
def test_random_engine_matches_the_exact_one(group_name, dtype, nkeep):
    """On a spectrum it resolves, the randomized engine keeps the bond, the
    singular values and the discarded weight of the exact engine, with isometric
    factors, and is lossless at full rank. Each `nkeep` is below the full rank."""
    T = _graded_tensor() if group_name == "U1" else random_tensor(group_name, 3, seed=12)
    T = T.to(dtype=dtype)
    U, S, _, info = svd(T, 0, trunc={"nkeep": nkeep}, requires_info=True)
    U_r, S_r, Vh_r, info_r = svd(T, 0, trunc={"nkeep": nkeep, "seed": 5}, engine="random",
                                 requires_info=True)

    assert U_r.indices[1] == U.indices[1]
    assert torch.allclose(torch.tensor(_flat_values(S_r)), torch.tensor(_flat_values(S)),
                          rtol=1e-10, atol=1e-12)
    assert info_r["engine"] == "random"
    assert info["discarded_weight"] > 0.0
    assert info_r["discarded_weight"] == pytest.approx(info["discarded_weight"], rel=1e-8)
    _assert_isometry(U_r, [0])
    _assert_isometry(Vh_r, [1, 2])
    for F in (U_r, Vh_r):
        assert_charge_neutral(F)

    full = sum(len(s) for s in svd(T, 0)[1].values())
    *factors, info_full = svd(T, 0, trunc={"nkeep": full, "seed": 3}, engine="random",
                              requires_info=True)
    _assert_reconstructs(T, _svd_product(*factors))
    assert info_full["discarded_weight"] == pytest.approx(0.0, abs=1e-12)


def test_random_engine_is_reproducible_by_seed():
    """The same seed gives bit-identical singular values, and another seed the
    same values within tolerance."""
    T = _graded_tensor()
    first = svd(T, 0, trunc={"nkeep": 9, "seed": 17}, engine="random")[1]
    again = svd(T, 0, trunc={"nkeep": 9, "seed": 17}, engine="random")[1]
    other = svd(T, 0, trunc={"nkeep": 9, "seed": 99}, engine="random")[1]
    assert _flat_values(first) == _flat_values(again)
    assert torch.allclose(torch.tensor(_flat_values(first)), torch.tensor(_flat_values(other)),
                          rtol=1e-8)


def test_random_engine_keeps_every_sector_on_a_tight_budget():
    """The global `nkeep` caps the total even when every sector is granted one
    value by the budget."""
    T = _graded_tensor()
    _, S, _ = svd(T, 0, engine="random", trunc={"nkeep": 2, "seed": 1, "oversample": 0})
    assert sum(len(s) for s in S.values()) == 2


def test_oversampling_rescues_a_misallocated_budget():
    """Oversampling repairs a dimension-based misallocation of the rank budget.

    The uniform ratio allocates rank by sector dimension, so a sector that is
    large but spectrally negligible draws budget away from a small dominant one.
    The oversampled triplets go into the global selection, which lets the
    under-served sector reclaim what the budget denied it.
    """
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 60), Sector(1, 12)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 60), Sector(1, 12)))
    T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=3)

    # Impose a decaying spectrum, scaled so the wide sector is the negligible one.
    for key, block in T.data.items():
        U, _, Vh = torch.linalg.svd(block, full_matrices=False)
        scale = 1e-3 if block.shape[0] == 60 else 1.0
        s = scale * torch.logspace(0, -3, min(block.shape), dtype=block.dtype)
        T.data[key] = (U * s) @ Vh

    *_, info_exact = svd(T, axis=0, trunc={"nkeep": 14}, requires_info=True)
    *_, info_bare = svd(
        T, axis=0, engine="random", requires_info=True,
        trunc={"nkeep": 14, "seed": 1, "oversample": 0},
    )
    *_, info_oversampled = svd(
        T, axis=0, engine="random", requires_info=True,
        trunc={"nkeep": 14, "seed": 1},
    )

    # Confined to the per-sector target, the budget loses real weight here...
    assert info_bare["discarded_weight"] > 100 * info_exact["discarded_weight"]
    # ...while the default oversampling recovers the exact answer.
    assert info_oversampled["discarded_weight"] == pytest.approx(
        info_exact["discarded_weight"], rel=1e-6
    )


def test_exact_engine_ignores_randomized_tuning():
    """The randomized keys share the trunc dict but mean nothing to the exact engine."""
    T = _graded_tensor()
    plain = svd(T, 0, trunc={"nkeep": 9})[1]
    tuned = svd(T, 0, trunc={"nkeep": 9, "seed": 1, "niter": 7, "oversample": 3})[1]
    assert _flat_values(plain) == _flat_values(tuned)


def test_random_engine_is_differentiable():
    """Gradients flow back through the randomized path to the data leaves."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 8), Sector(1, 10)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 7), Sector(1, 9)))

    # Autograd is disabled globally on import, so it has to be switched back on.
    with torch.enable_grad():
        T = Tensor.random([idx1, idx2], itags=["a", "b"], seed=31, requires_grad=True)
        U, _, _ = svd(T, axis=0, trunc={"nkeep": 6, "seed": 31}, engine="random")
        loss = sum((block.abs() ** 2).sum() for block in U.data.values())
        loss.backward()

    assert any(block.grad is not None and block.grad.abs().sum() > 0
               for block in T.data.values())


# =======================================================
#                      eig: arguments
# =======================================================

# itags

def _square(group_name, seed, dtype=torch.float64, hermitian=False):
    """Random square matrix of a group, Hermitian on request."""
    row = random_tensor(group_name, 2).indices[0]
    row = Index(row.direction, row.group,
                sectors=tuple(Sector(s.charge, s.dim + 2) for s in row.sectors))
    T = Tensor.random([row, row.flip()], itags=["i", "j"], seed=seed, dtype=dtype)
    if hermitian:
        for key, block in T.data.items():
            mat = block if T.intw is None else block.squeeze(-1)
            mat = (mat + mat.mH) / 2
            T.data[key] = mat if T.intw is None else mat.unsqueeze(-1)
    return T


def _diagonal(spectra):
    """U(1) matrix whose sector of charge q is the diagonal of `spectra[q]`."""
    group = U1Group()
    row = Index(Direction.OUT, group,
                sectors=tuple(Sector(q, len(values)) for q, values in spectra.items()))
    data = {(q, q): torch.diag(torch.tensor(values, dtype=torch.float64))
            for q, values in spectra.items()}
    return Tensor(indices=(row, row.flip()), itags=("i", "j"), data=data, dtype=torch.float64)


def test_eig_itags():
    """U carries the row itag and the bond, tagged `_bond_eig` unless `itag`
    names it."""
    T = _square("U1", seed=20)
    assert eig(T)[0].itags == ("i", "_bond_eig")
    assert eig(T, itag="eig_bond")[0].itags == ("i", "eig_bond")


# refusals

def _eig_error_tensor(case):
    """Tensor and arguments of one refused `eig`."""
    T = _square("U1", seed=21)
    if case == "not-a-matrix":
        return random_tensor("U1", 3), {}
    if case == "same-directions":
        row = T.indices[0]
        return Tensor.random([row, row], itags=["i", "j"], seed=22), {}
    return T, {
        "trunc-not-a-dict": {"trunc": 5},
        "unknown-trunc-key": {"trunc": {"cutoff": 1e-8}},
        "randomized-tuning-key": {"trunc": {"nkeep": 2, "seed": 1}},
    }[case]


@pytest.mark.parametrize(
    "case, error, match",
    [
        ("not-a-matrix", ValueError, "eig requires a square matrix, got 3 indices"),
        ("same-directions", ValueError, "Indices must have opposite directions"),
        ("trunc-not-a-dict", TypeError, "trunc must be a dict"),
        ("unknown-trunc-key", ValueError, "Invalid truncation mode"),
        ("randomized-tuning-key", ValueError, "Invalid truncation mode"),
    ],
)
def test_eig_rejects(case, error, match):
    """`eig` refuses anything but a matrix of opposite directions, and any `trunc`
    other than a dict of `nkeep` and `thresh`."""
    T, kwargs = _eig_error_tensor(case)
    with pytest.raises(error, match=match):
        eig(T, **kwargs)


# dtypes and layout

@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize(
    "dtype, is_hermitian, vector_dtype, value_dtype",
    [
        (torch.float32, True, torch.float32, torch.float32),
        (torch.float64, True, torch.float64, torch.float64),
        (torch.complex64, True, torch.complex64, torch.float32),
        (torch.complex128, True, torch.complex128, torch.float64),
        (torch.float32, False, torch.complex128, torch.complex128),
        (torch.float64, False, torch.complex128, torch.complex128),
        (torch.complex64, False, torch.complex128, torch.complex128),
        (torch.complex128, False, torch.complex128, torch.complex128),
    ],
)
def test_eig_dtypes(group_name, dtype, is_hermitian, vector_dtype, value_dtype):
    """The Hermitian solver keeps the dtype of the input for the eigenvectors and
    returns real eigenvalues at its precision. The general solver returns both
    at double complex precision."""
    T = _square(group_name, seed=23, dtype=dtype, hermitian=is_hermitian)
    U, D = eig(T, is_hermitian=is_hermitian)
    assert U.dtype is vector_dtype
    assert_dtype_coherent(U)
    assert all(d.dtype is value_dtype for d in D.values())


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("trunc", [None, {"nkeep": 2}], ids=["full", "truncated"])
def test_eig_has_the_generic_layout(group_name, trunc):
    """A generic U has one component per block at the weight of the identity, and
    an intertwiner for exactly its blocks, truncated or not."""
    T = _square(group_name, seed=24)
    U, D = eig(T, order="descend", trunc=trunc)
    assert set(U.intw) == set(U.data) == set(D)
    for key, block in U.data.items():
        assert block.ndim == 3 and block.shape[-1] == 1
        assert U.intw[key].weights.shape == (1, 1)
        assert math.isclose(U.intw[key].weights[0, 0].real.item(),
                            math.sqrt(T.group.irrep_dim(key[0])), rel_tol=1e-6)


# =======================================================
#                     eig: correctness
# =======================================================

# eigenvalue equation

def _reduced(T, key):
    """Matrix of a block, without the trailing component axis of a generic one."""
    block = T.data[key]
    return block if T.intw is None else block.squeeze(-1)


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize(
    "hermitian, is_hermitian, dtype",
    [
        (True, True, torch.float64),
        (True, True, torch.complex128),
        (True, False, torch.float64),
        (False, False, torch.float64),
        (False, False, torch.complex128),
    ],
    ids=["hermitian-eigh", "complex-hermitian-eigh", "hermitian-eig", "general",
         "complex-general"],
)
def test_eig_satisfies_the_eigenvalue_equation(group_name, hermitian, is_hermitian, dtype):
    """`T U = U diag(D)` holds in every sector, which conserves charge. The
    Hermitian solver gives real eigenvalues and unitary eigenvectors that
    reconstruct `U diag(D) U^H`, and keeps the imaginary part of complex ones."""
    T = _square(group_name, seed=25, dtype=dtype, hermitian=hermitian)
    U, D = eig(T, is_hermitian=is_hermitian)
    assert_charge_neutral(U)
    assert set(D) == {(key[0], key[0]) for key in T.data}

    for key in T.data:
        mat = _reduced(T, key).to(U.dtype)
        vectors = _reduced(U, key)
        values = torch.diag(D[key].to(U.dtype))
        assert torch.allclose(mat @ vectors, vectors @ values, atol=1e-10)
        if is_hermitian:
            eye = torch.eye(vectors.shape[1], dtype=vectors.dtype)
            assert torch.allclose(vectors.mH @ vectors, eye, atol=1e-10)
            assert torch.allclose(vectors @ values @ vectors.mH, mat, atol=1e-10)
    if is_hermitian and dtype.is_complex:
        assert max(block.imag.abs().max().item() for block in U.data.values()) > 1e-6


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_eig_general_solver_does_not_orthonormalize(group_name):
    """The eigenvectors of a matrix that is not normal are not orthonormal."""
    T = _square(group_name, seed=26)
    U, _ = eig(T)
    assert any(
        not torch.allclose(_reduced(U, key).mH @ _reduced(U, key),
                           torch.eye(_reduced(U, key).shape[1], dtype=U.dtype), atol=1e-10)
        for key in U.data
    )


def test_eig_reconstructs_through_the_tensor_api():
    """A Hermitian SU(2) matrix equals `U diag(D) U^H` contracted as tensors."""
    T = _square("SU2", seed=27, hermitian=True)
    reference = T.clone()
    U, D = eig(T, is_hermitian=True)

    middle = diag(D, U.indices[1], itags=(U.itags[1], U.itags[1]))
    product = contract(U, contract(middle, U.conj(), axes=(1, 1)), axes=(1, 0))
    product.retag(reference.itags)
    assert allclose(product, reference, rtol=1e-8, atol=1e-8)


# truncation and order

_SPECTRA = {0: [-2.0, 0.0, 5.0], 1: [-3.0, 1.0]}


@pytest.mark.parametrize(
    "order, trunc, expected",
    [
        ("ascend", {"nkeep": 3}, [-3.0, -2.0, 0.0]),
        ("descend", {"nkeep": 3}, [5.0, 1.0, 0.0]),
        ("ascend", {"thresh": -1.0}, [-3.0, -2.0]),
        ("descend", {"thresh": 0.5}, [5.0, 1.0]),
        ("ascend", {"thresh": 0.0}, [-3.0, -2.0, 0.0]),
        ("descend", {"thresh": 0.0}, [5.0, 1.0, 0.0]),
        ("ascend", {"thresh": 0.5, "nkeep": 2}, [-3.0, -2.0]),
        ("descend", {"thresh": -2.5, "nkeep": 4}, [5.0, 1.0, 0.0, -2.0]),
        ("descend", {"thresh": 2.0}, [5.0]),
        ("ascend", {"nkeep": 1}, [-3.0]),
        ("ascend", {"thresh": -10.0}, []),
        ("descend", {"nkeep": 100}, [5.0, 1.0, 0.0, -2.0, -3.0]),
    ],
)
def test_eig_truncation_follows_the_order(order, trunc, expected):
    """`thresh` keeps the values at or beyond it in the direction of `order`, in
    every sector, and `nkeep` then keeps the first values of that order across
    all sectors. A sector emptied by truncation leaves the bond."""
    U, D = eig(_diagonal(_SPECTRA), order=order, trunc=trunc)
    kept = sorted((float(v) for d in D.values() for v in d.real),
                  reverse=(order == "descend"))
    assert kept == expected
    assert U.indices[1].dim == len(expected)
    assert set(U.data) == set(D) and all(len(d) > 0 for d in D.values())


@pytest.mark.parametrize("order", ["ascend", "descend"])
def test_eig_sorts_each_sector_by_real_part(order):
    """Each sector lists its eigenvalues by real part in the direction of `order`,
    complex ones included."""
    _, D = eig(_diagonal(_SPECTRA), order=order)
    for q, values in _SPECTRA.items():
        assert D[(q, q)].real.tolist() == sorted(values, reverse=(order == "descend"))

    group = U1Group()
    row = Index(Direction.OUT, group, sectors=(Sector(0, 3),))
    cycle = torch.tensor([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=torch.complex128)
    T = Tensor(indices=(row, row.flip()), itags=("i", "j"), data={(0, 0): cycle},
               dtype=torch.complex128)
    real = eig(T, order=order)[1][(0, 0)].real
    steps = real[1:] - real[:-1]
    assert torch.all(steps >= -1e-12 if order == "ascend" else steps <= 1e-12)


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("order", ["ascend", "descend"])
def test_eig_nkeep_keeps_the_extreme_eigenvalues(group_name, order):
    """On a random Hermitian matrix, `nkeep` keeps the first eigenvalues of
    `order` across every sector."""
    T = _square(group_name, seed=28, hermitian=True)
    _, D_full = eig(T.clone(), order=order, is_hermitian=True)
    _, D = eig(T, order=order, trunc={"nkeep": 2}, is_hermitian=True)
    descending = order == "descend"
    full = sorted((float(v) for d in D_full.values() for v in d), reverse=descending)
    kept = sorted((float(v) for d in D.values() for v in d), reverse=descending)
    assert len(full) > 2
    assert torch.allclose(torch.tensor(kept), torch.tensor(full[:2]), atol=1e-10)
