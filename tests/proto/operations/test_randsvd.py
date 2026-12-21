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


"""Tests for the internals of the randomized SVD engine and the fallback ladder.

The public behavior of `engine="random"` is tested on every engine in
`test_factorize.py`. What remains here are the per-sector rank budget, the
randomized matrix helper, the handling of the global RNG, and the fallback
ladder that answers a non-converging driver.
"""

import logging
import math

import pytest
import torch

from nicole import Direction, Index, Sector, Tensor, U1Group, contract, decomp
from nicole.proto.decomp import _rsvd_budget, _rsvd_matrix, _svd_robust, svd

# These tests reach the randomized engine and the fallback ladder through
# private helpers, the global torch RNG, and by patching `torch.linalg.svd` in
# Python, none of which is observable on another engine.
pytestmark = pytest.mark.proto_only


def _make_u1_tensor(seed: int = 7):
    """3rd-order U(1) tensor whose sectors have comfortably different sizes."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 8), Sector(1, 10), Sector(2, 6)))
    idx2 = Index(Direction.IN, group, sectors=(Sector(0, 7), Sector(1, 9)))
    idx3 = Index(Direction.IN, group, sectors=(Sector(0, 5), Sector(1, 6)))
    return Tensor.random([idx1, idx2, idx3], itags=["a", "b", "c"], seed=seed)


# =======================================================
#                  per-sector rank budget
# =======================================================

def test_rsvd_budget_covers_nkeep():
    """Ceiling allocation always leaves the global selection enough candidates."""
    ranks = {(0,): 20, (1,): 60, (2,): 100, (3,): 40}

    for nkeep in (1, 5, 40, 137, 220):
        budget = _rsvd_budget(ranks, nkeep)

        assert sum(budget.values()) >= min(nkeep, sum(ranks.values()))
        for q, full_rank in ranks.items():
            assert 1 <= budget[q] <= full_rank


def test_rsvd_budget_is_a_uniform_ratio():
    """Every sector is reduced by the same ratio of its own full rank."""
    ranks = {(0,): 20, (1,): 60, (2,): 100, (3,): 40}
    nkeep = 40
    rho = nkeep / sum(ranks.values())

    budget = _rsvd_budget(ranks, nkeep)

    for q, full_rank in ranks.items():
        assert budget[q] == min(full_rank, max(1, math.ceil(rho * full_rank)))


def test_rsvd_budget_floor_keeps_every_sector():
    """A tiny budget still leaves one singular value per sector."""
    ranks = {(0,): 100, (1,): 2, (2,): 50}

    budget = _rsvd_budget(ranks, 1)

    assert all(k >= 1 for k in budget.values())


# =======================================================
#                seeding and the global RNG
# =======================================================

def test_rsvd_seed_does_not_disturb_global_rng():
    """Seeding is forked, so the caller's RNG stream continues unbroken."""
    T = _make_u1_tensor()

    torch.manual_seed(123)
    expected = torch.randn(4)

    torch.manual_seed(123)
    svd(T, axis=0, trunc={"nkeep": 5, "seed": 17}, engine="random")
    actual = torch.randn(4)

    assert torch.equal(expected, actual)


def test_rsvd_without_seed_leaves_rng_advanced():
    """Without a seed there is no fork, so the global generator is simply used."""
    T = _make_u1_tensor()

    torch.manual_seed(321)
    before = torch.randn(2)

    torch.manual_seed(321)
    svd(T, axis=0, trunc={"nkeep": 5}, engine="random")
    after = torch.randn(2)

    assert not torch.equal(before, after)


# =======================================================
#                     fallback ladder
# =======================================================

def test_fallback_recovers_from_non_convergence(monkeypatch, caplog):
    """A non-converging driver is answered by the randomized full-rank route."""
    T = _make_u1_tensor()
    real_svd = torch.linalg.svd
    state = {"failures": 0}

    def flaky_svd(mat, *args, **kwargs):
        # Fail only on the sector matrices, so the randomized fallback's own
        # internal call on the projected matrix can still succeed.
        if mat.ndim == 2 and mat.shape[0] != mat.shape[1]:
            state["failures"] += 1
            raise torch.linalg.LinAlgError("linalg.svd: did not converge")
        return real_svd(mat, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", flaky_svd)

    with caplog.at_level(logging.DEBUG, logger="nicole.decomp"):
        *_, info = svd(T, axis=0, requires_info=True)

    assert state["failures"] > 0
    assert info["fallbacks"], "the ladder should have recorded the sectors it rescued"
    assert all(steps == ["full_rank_rsvd"] for steps in info["fallbacks"].values())
    assert any("did not converge" in record.getMessage() for record in caplog.records)


def test_fallback_result_is_still_correct(monkeypatch):
    """The decomposition recovered by the fallback reconstructs the tensor."""
    T = _make_u1_tensor()
    real_svd = torch.linalg.svd

    def flaky_svd(mat, *args, **kwargs):
        if mat.ndim == 2 and mat.shape[0] != mat.shape[1]:
            raise torch.linalg.LinAlgError("linalg.svd: did not converge")
        return real_svd(mat, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", flaky_svd)
    U, S, Vh = decomp(T, axes=0, mode="SVD")
    monkeypatch.undo()

    reconstructed = contract(contract(U, S, axes=(1, 0)), Vh, axes=(1, 0))
    assert (T - reconstructed).norm() / T.norm() < 1e-10


def test_fallback_exhausted_reraises(monkeypatch):
    """When nothing works, the original failure surfaces with context."""
    mat = torch.randn(6, 4, dtype=torch.float64)

    def always_fails(*args, **kwargs):
        raise torch.linalg.LinAlgError("linalg.svd: did not converge")

    monkeypatch.setattr(torch.linalg, "svd", always_fails)

    with pytest.raises(torch.linalg.LinAlgError, match="no fallback succeeded"):
        _svd_robust(mat, sector=(1,))


def test_fallback_is_silent_without_logging_configured(monkeypatch, capsys):
    """An unconfigured library logger emits nothing and raises nothing."""
    T = _make_u1_tensor()
    real_svd = torch.linalg.svd

    def flaky_svd(mat, *args, **kwargs):
        if mat.ndim == 2 and mat.shape[0] != mat.shape[1]:
            raise torch.linalg.LinAlgError("linalg.svd: did not converge")
        return real_svd(mat, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", flaky_svd)
    svd(T, axis=0)
    monkeypatch.undo()

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_svd_robust_reports_no_fallback_on_success():
    """A healthy matrix goes through the direct call and records nothing."""
    mat = torch.randn(8, 5, dtype=torch.float64)

    U, s, Vh, fallbacks = _svd_robust(mat)

    assert fallbacks == []
    assert torch.allclose(U @ torch.diag(s) @ Vh, mat, atol=1e-12)


# =======================================================
#                 randomized matrix helper
# =======================================================

def test_rsvd_matrix_returns_the_oversampled_triplets():
    """Oversampled triplets are returned, since they cost nothing to keep."""
    mat = torch.randn(40, 25, dtype=torch.float64)

    _, s_bare, _ = _rsvd_matrix(mat, 5, oversample=0)
    _, s_oversampled, _ = _rsvd_matrix(mat, 5, oversample=10)

    assert len(s_bare) == 5
    assert len(s_oversampled) == 15


def test_rsvd_matrix_clamps_rank_to_full_rank():
    """A target beyond the matrix rank is capped, not an error."""
    mat = torch.randn(10, 4, dtype=torch.float64)

    _, s, _ = _rsvd_matrix(mat, 50, oversample=10)

    assert len(s) == 4


def test_rsvd_matrix_full_rank_is_exact():
    """At full rank the randomized route reproduces the exact spectrum."""
    mat = torch.randn(30, 18, dtype=torch.float64)

    _, s_random, _ = _rsvd_matrix(mat, 18, oversample=0)
    s_exact = torch.linalg.svdvals(mat)

    assert torch.allclose(s_random, s_exact, rtol=1e-9, atol=1e-11)
