# Copyright (C) 2026 Changkai Zhang.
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


"""Tests for `nicole._engine.decomp`.

What the functions compute is compared against the prototype in `tests/align/`. These
tests cover what only the bindings decide: the module layout, the forms of the outcomes
and of the arguments, the generator a seed draws from, the records of the logger, and
the class of the error of a failed convergence.
"""

import logging
import math
import sys

import pytest
import torch

from ...conftest import require_rust_engine

engine = require_rust_engine()
decomp_module = sys.modules["nicole._engine.decomp"]
Direction = engine.Direction
Index = engine.Index
Sector = engine.Sector
Tensor = engine.Tensor

FUNCTIONS = ["svd", "qr", "eig", "decomp"]


def u1_tensor(seed=0, itags=("i", "j", "k")):
    """A random U(1) tensor of three indices and several blocks."""
    group = engine.U1Group()
    sectors = (Sector(0, 2), Sector(1, 3))
    directions = (Direction.OUT, Direction.IN, Direction.IN)
    indices = [Index(direction, group, sectors) for direction in directions]
    return Tensor.random(indices, seed=seed, itags=list(itags))


def su2_matrix(seed=0):
    """A random SU(2) matrix, whose unit weights are not the canonical ones."""
    sectors = (Sector(0, 2), Sector(1, 1), Sector(2, 2))
    index = Index(Direction.OUT, engine.SU2Group(), sectors)
    return Tensor.random([index, index.flip()], seed=seed, itags=["a", "a"])


def nan_tensor():
    """A U(1) tensor whose every block is NaN, on which no SVD converges."""
    tensor = u1_tensor()
    for block in tensor.data.values():
        block.fill_(math.nan)
    return tensor


# =======================================================
#                      module layout
# =======================================================

def test_module_is_importable_by_its_path():
    """The submodule is registered under its full name, and exports its functions."""
    assert decomp_module.__name__ == "nicole._engine.decomp"
    assert decomp_module.__all__ == FUNCTIONS
    assert engine.decomp is decomp_module.decomp
    for name in ["svd", "qr", "eig"]:
        assert not hasattr(engine, name)


def test_module_has_the_constants_and_logger_of_the_prototype():
    """The parameters of the randomized SVD and the library logger are attributes."""
    assert decomp_module.RSVD_OVERSAMPLE == 10
    assert decomp_module.RSVD_NITER == 2
    assert decomp_module.logger is logging.getLogger("nicole.decomp")


def test_module_has_the_names_the_prototype_imports():
    """The names the prototype's module imports are its attributes, unexported."""
    assert decomp_module.BlockKey is engine.blocks.BlockKey
    assert decomp_module.Index is Index
    assert decomp_module.Tensor is Tensor
    assert decomp_module.Direction is Direction
    assert decomp_module.Sector is Sector
    assert decomp_module.dg is engine.symmetry.delegate


# =======================================================
#                  forms of the outcomes
# =======================================================

def test_svd_returns_factors_and_plain_blocks():
    """The singular values are plain tensors keyed by pairs of charges."""
    tensor = u1_tensor()
    U, S, Vh = decomp_module.svd(tensor, 0)
    assert U.group is tensor.group and Vh.group is tensor.group
    assert U.itags == ("i", "_bond_L") and Vh.itags[0] == "_bond_R"
    assert all(isinstance(key, tuple) and len(key) == 2 for key in S)
    assert all(type(block) is torch.Tensor and block.dim() == 1 for block in S.values())


def test_svd_reports_its_information_on_request():
    """The information names the engine, and lists no fallback when none ran."""
    tensor = u1_tensor()
    *_, info = decomp_module.svd(tensor, 0, {"nkeep": 3}, requires_info=True)
    assert set(info) == {"discarded_weight", "engine", "fallbacks"}
    assert isinstance(info["discarded_weight"], float) and 0 < info["discarded_weight"] < 1
    assert info["engine"] == "exact" and info["fallbacks"] == {}
    *_, info = decomp_module.svd(
        tensor, 0, {"nkeep": 3, "seed": 0}, requires_info=True, engine="random"
    )
    assert info["engine"] == "random"
    assert len(decomp_module.svd(tensor, 0, engine="exact")) == 3


def test_eig_returns_a_tensor_and_plain_blocks():
    """The eigenvalues are plain tensors keyed by pairs of charges, and real for a
    Hermitian matrix."""
    matrix = su2_matrix()
    U, D = decomp_module.eig(matrix + matrix.conj().permute([1, 0]), "e", is_hermitian=True)
    assert U.group is matrix.group and U.itags == ("a", "e")
    assert all(block.dtype == torch.float64 for block in D.values())
    _, D = decomp_module.eig(matrix)
    assert all(block.dtype == torch.complex128 for block in D.values())


def test_eig_regularizes_its_matrix_in_place():
    """The matrix keeps its identity, and its weights become the canonical ones, even
    when the decomposition then fails."""
    matrix = su2_matrix()
    identity = id(matrix)
    decomp_module.eig(matrix)
    assert id(matrix) == identity
    weights = [bridge.weights.item() for bridge in matrix.intw.values()]
    assert weights == pytest.approx([1.0, math.sqrt(2), math.sqrt(3)])

    matrix = su2_matrix()
    with pytest.raises(ValueError, match="Invalid truncation mode"):
        decomp_module.eig(matrix, trunc={"rank": 1})
    assert matrix.intw[(1, 1)].weights.item() == 1.0


def test_decomp_returns_two_or_three_factors():
    """SVD gives three tensors, and the other modes two."""
    tensor = u1_tensor()
    assert len(engine.decomp(tensor, 0)) == 3
    for mode in ["UR", "LV", "QR"]:
        assert len(engine.decomp(tensor, 0, mode)) == 2


# =======================================================
#                  forms of the arguments
# =======================================================

def test_svd_takes_keywords_only_after_the_truncation():
    """`requires_info` and `engine` are keyword-only, as in the prototype."""
    with pytest.raises(TypeError):
        decomp_module.svd(u1_tensor(), 0, None, True)


def test_svd_refuses_an_unknown_engine():
    """The engine is `"exact"` or `"random"`."""
    with pytest.raises(ValueError, match="Invalid engine 'fast'. Must be 'exact' or 'random'"):
        decomp_module.svd(u1_tensor(), 0, engine="fast")


def test_truncations_of_the_wrong_form_are_refused():
    """A truncation is a dictionary of known keys and a non-negative `nkeep`."""
    tensor = u1_tensor()
    with pytest.raises(ValueError, match="trunc must be a dict"):
        decomp_module.svd(tensor, 0, [("nkeep", 1)])
    with pytest.raises(ValueError, match=r"Invalid truncation mode\(s\): \{'rank'\}"):
        decomp_module.svd(tensor, 0, {"rank": 1})
    with pytest.raises(ValueError, match="nkeep must be a non-negative integer, got -2"):
        engine.decomp(tensor, 0, trunc={"nkeep": -2})
    with pytest.raises(ValueError, match="Must be 'nkeep' or 'thresh'"):
        decomp_module.eig(su2_matrix(), trunc={"seed": 0})


def test_randomized_parameters_are_clamped_and_a_seed_may_be_none():
    """A negative oversampling or number of iterations counts as none, as in torch."""
    tensor = u1_tensor()
    trunc = {"nkeep": 4, "seed": 0}
    clamped = {**trunc, "oversample": -3, "niter": -1}
    zero = {**trunc, "oversample": 0, "niter": 0}
    _, S, _ = decomp_module.svd(tensor, 0, clamped, engine="random")
    _, expected, _ = decomp_module.svd(tensor, 0, zero, engine="random")
    assert all(torch.equal(S[key], expected[key]) for key in expected)
    decomp_module.svd(tensor, 0, {"nkeep": 4, "seed": None}, engine="random")


def test_eig_refuses_an_unknown_order():
    """The order is `"ascend"` or `"descend"`."""
    with pytest.raises(ValueError, match="Invalid order 'up'. Must be 'ascend' or 'descend'"):
        decomp_module.eig(su2_matrix(), order="up")


def test_decomp_accepts_modes_in_any_case_and_axes_in_any_sequence():
    """A mode is case-insensitive, and several axes come as a list or a tuple."""
    tensor = u1_tensor()
    assert engine.decomp(tensor, 0, "qr") == engine.decomp(tensor, 0, "QR")
    assert engine.decomp(tensor, [0, "k"]) == engine.decomp(tensor, (0, 2))
    with pytest.raises(ValueError, match="Invalid mode 'Lu'"):
        engine.decomp(tensor, 0, "Lu")


def test_decomp_accepts_one_tag_or_a_pair():
    """One tag names both sides of the bond, and a pair each side."""
    tensor = u1_tensor()
    U, _, Vh = engine.decomp(tensor, 0, itag="x")
    assert (U.itags[-1], Vh.itags[0]) == ("x", "x")
    U, _, Vh = engine.decomp(tensor, 0, itag=("x", "y"))
    assert (U.itags[-1], Vh.itags[0]) == ("x", "y")
    with pytest.raises(ValueError, match="itag must be None, a string, or a tuple of two"):
        engine.decomp(tensor, 0, itag=["x", "y"])


def test_decomp_refuses_positions_out_of_range_and_axes_of_other_types():
    """A position past either end is refused as out of range, and an axis neither an
    `int` nor a `str` as of the wrong type."""
    tensor = u1_tensor()
    for axis in [3, -1, -4]:
        with pytest.raises(ValueError, match=rf"Axis index {axis} out of range \[0, 3\)"):
            engine.decomp(tensor, axis)
    with pytest.raises(TypeError, match="Axis must be int or str, got <class 'float'>"):
        engine.decomp(tensor, 0.5)


# =======================================================
#                        generators
# =======================================================

def test_a_seed_reproduces_the_randomized_svd_and_spares_the_global_generator():
    """Two runs of one seed agree, and the generator of the caller is left as it was."""
    tensor = u1_tensor()
    trunc = {"nkeep": 3, "seed": 5}
    state = torch.get_rng_state()
    _, first, _ = decomp_module.svd(tensor, 0, trunc, engine="random")
    _, second, _ = decomp_module.svd(tensor, 0, trunc, engine="random")
    assert torch.equal(torch.get_rng_state(), state)
    assert all(torch.equal(first[key], second[key]) for key in first)


def test_without_a_seed_the_randomized_svd_draws_from_the_global_generator():
    """The global generator advances, and a manual seed reproduces the draw."""
    tensor = u1_tensor()
    trunc = {"nkeep": 3, "oversample": 0, "niter": 0}
    torch.manual_seed(11)
    U, _, _ = decomp_module.svd(tensor, 0, trunc, engine="random")
    torch.manual_seed(11)
    again, _, _ = decomp_module.svd(tensor, 0, trunc, engine="random")
    assert U == again
    state = torch.get_rng_state()
    decomp_module.svd(tensor, 0, trunc, engine="random")
    assert not torch.equal(torch.get_rng_state(), state)


# =======================================================
#                    failed convergence
# =======================================================

def test_a_failed_svd_raises_the_error_of_torch_and_logs_the_ladder(caplog):
    """Every step of the fallback ladder is logged, and the last failure is raised as a
    `torch.linalg.LinAlgError`."""
    with (
        caplog.at_level(logging.DEBUG, logger="nicole.decomp"),
        pytest.raises(torch.linalg.LinAlgError, match="no fallback succeeded"),
    ):
        decomp_module.svd(nan_tensor(), 0)
    messages = [record.getMessage() for record in caplog.records]
    assert all(record.name == "nicole.decomp" for record in caplog.records)
    assert messages[0].startswith("torch.linalg.svd did not converge (sector ")
    assert messages[-1].startswith("The full-rank randomized SVD also failed (sector ")


def test_nothing_is_logged_above_the_debug_level(caplog):
    """The records are at the DEBUG level, and silent by default."""
    with (
        caplog.at_level(logging.INFO, logger="nicole.decomp"),
        pytest.raises(torch.linalg.LinAlgError),
    ):
        engine.decomp(nan_tensor(), 0)
    assert caplog.records == []


def test_a_failed_hermitian_eig_raises_the_error_of_torch():
    """A non-convergent `eigh` is a `torch.linalg.LinAlgError`, as in torch.

    LAPACK converges on a NaN matrix of two rows, so the sector has three.
    """
    index = Index(Direction.OUT, engine.U1Group(), (Sector(0, 3),))
    matrix = Tensor.random([index, index.flip()], seed=0, itags=["a", "a"])
    for block in matrix.data.values():
        block.fill_(math.nan)
    with pytest.raises(torch.linalg.LinAlgError, match="linalg.eigh"):
        decomp_module.eig(matrix, is_hermitian=True)
