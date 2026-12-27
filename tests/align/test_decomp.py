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


"""Alignment of the decompositions: `svd`, `qr`, `eig`, and `decomp`.

Tensors are the random tensors of the alignment of `Tensor`. Both implementations call
the same LAPACK kernels on the same matrices in the same order, and the randomized SVD
draws from the same generator, so the factors agree bit for bit, keys in order
included. The one exception is a Hermitian matrix built by a sum, whose keys come in an
order of their own on each side; its eigenpairs are compared as sets of keys.
"""

from __future__ import annotations

import sys
from types import ModuleType
from typing import Any
from collections.abc import Callable

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from .harness import (
    ENGINE,
    PROTOTYPE,
    Raised,
    assert_bitwise_equal,
    assert_same_outcome,
    outcome_of,
)
from .strategies import IndexSpec, build_index, seeds, specs
from .test_contract import u1_pair
from .test_tensor import DTYPES, assert_same_tensor, families, few, random_tensor, small_index


def factorize(nicole: ModuleType) -> ModuleType:
    """The submodule of an implementation that holds `svd`, `qr`, and `eig`."""
    return sys.modules[f"{nicole.__name__}.decomp"]


def assert_same_factors(recipe: Callable[[ModuleType], Any], ordered: bool = True) -> None:
    """Require a recipe to end alike on both implementations.

    Either both raise an exception of the same class and message, or both return the
    same value: tensors as `assert_same_tensor` compares them, dictionaries of blocks
    with the same keys and the same blocks bit for bit, and anything else equal.
    """
    prototype = outcome_of(lambda: recipe(PROTOTYPE))
    engine = outcome_of(lambda: recipe(ENGINE))
    if isinstance(prototype, Raised) or isinstance(engine, Raised):
        assert engine == prototype
        return
    assert_same_value(prototype, engine, ordered)


def assert_same_value(prototype: Any, engine: Any, ordered: bool) -> None:
    """Require two outcomes of a decomposition to be the same, recursively."""
    if isinstance(prototype, tuple):
        assert isinstance(engine, tuple) and len(engine) == len(prototype)
        for expected, actual in zip(prototype, engine):
            assert_same_value(expected, actual, ordered)
    elif isinstance(prototype, dict):
        assert isinstance(engine, dict)
        if ordered:
            assert list(engine) == list(prototype)
        else:
            assert set(engine) == set(prototype)
        for key, value in prototype.items():
            if isinstance(value, torch.Tensor):
                assert_bitwise_equal(value, engine[key])
            else:
                assert engine[key] == value, key
    elif isinstance(prototype, torch.Tensor):
        assert_bitwise_equal(prototype, engine)
    elif isinstance(prototype, (int, float, str)):
        assert engine == prototype
    else:
        assert_same_tensor(prototype, engine, ordered)


# Truncations of every mode, the bounds included.
nkeeps = st.integers(0, 6)
threshes = st.sampled_from([0.0, 0.1, 0.5, 1.0, 10.0])
truncations = st.one_of(
    st.none(),
    st.fixed_dictionaries({"nkeep": nkeeps}),
    st.fixed_dictionaries({"thresh": threshes}),
    st.fixed_dictionaries({"nkeep": nkeeps, "thresh": threshes}),
)


@st.composite
def axes_of(draw: Callable, family: list[IndexSpec]) -> Any:
    """One axis of a family, by position or by tag."""
    axis = draw(st.sampled_from(range(len(family))))
    return draw(st.sampled_from([axis, f"t{axis}"]))


# =======================================================
#                           SVD
# =======================================================

@few
@given(families(), seeds, st.sampled_from(DTYPES), truncations, st.data())
def test_svd(family, seed, dtype, trunc, data):
    """The exact SVD agrees, with its information, for every truncation."""
    axis = data.draw(axes_of(family))

    def recipe(nicole):
        tensor = random_tensor(nicole, family, seed, dtype)
        return factorize(nicole).svd(tensor, axis, trunc, requires_info=True)

    assert_same_factors(recipe)


@few
@given(families(), seeds, st.sampled_from(DTYPES), nkeeps, seeds, st.data())
def test_randomized_svd(family, seed, dtype, nkeep, seed_rsvd, data):
    """The randomized SVD of a given seed draws alike, of every budget and parameters."""
    axis = data.draw(axes_of(family))
    trunc = {
        "nkeep": nkeep,
        "seed": seed_rsvd,
        "oversample": data.draw(st.integers(0, 3)),
        "niter": data.draw(st.integers(0, 2)),
    }

    def recipe(nicole):
        tensor = random_tensor(nicole, family, seed, dtype)
        return factorize(nicole).svd(tensor, axis, trunc, requires_info=True, engine="random")

    assert_same_factors(recipe)


# =======================================================
#                            QR
# =======================================================

@few
@given(families(), seeds, st.sampled_from(DTYPES), st.data())
def test_qr(family, seed, dtype, data):
    """The QR decomposition agrees."""
    axis = data.draw(axes_of(family))
    assert_same_factors(
        lambda nicole: factorize(nicole).qr(random_tensor(nicole, family, seed, dtype), axis)
    )


# =======================================================
#                    eigendecomposition
# =======================================================

@st.composite
def squares(draw: Callable) -> list[IndexSpec]:
    """An index and its flip, the indices of a square matrix."""
    group, direction, sectors = draw(small_index(draw(specs)))
    return [(group, direction, sectors), (group, -direction, sectors)]


def square(nicole: ModuleType, family: list[IndexSpec], seed: int, dtype: torch.dtype) -> Any:
    """The random square matrix of an index and its flip, tagged alike at both ends."""
    indices = [build_index(nicole, spec) for spec in family]
    return nicole.Tensor.random(indices, dtype=dtype, seed=seed, itags=["a", "a"])


orders = st.sampled_from(["ascend", "descend"])


@few
@given(squares(), seeds, st.sampled_from(DTYPES), orders, truncations)
def test_eig(family, seed, dtype, order, trunc):
    """The general eigendecomposition agrees, and regularizes its input alike."""

    def recipe(nicole):
        matrix = square(nicole, family, seed, dtype)
        return factorize(nicole).eig(matrix, "e", order, trunc), matrix

    assert_same_factors(recipe)


@few
@given(squares(), seeds, st.sampled_from(DTYPES), orders, truncations)
def test_hermitian_eig(family, seed, dtype, order, trunc):
    """The Hermitian eigendecomposition of a matrix plus its adjoint agrees."""

    def recipe(nicole):
        matrix = square(nicole, family, seed, dtype)
        matrix = matrix + matrix.conj().permute([1, 0])
        return factorize(nicole).eig(matrix, None, order, trunc, is_hermitian=True), matrix

    assert_same_factors(recipe, ordered=False)


# =======================================================
#                      decompositions
# =======================================================

modes = st.sampled_from(["SVD", "RSVD", "UR", "LV", "QR", "svd", "qr"])
flows = st.sampled_from([">>", "<<", "><"])
itags = st.sampled_from([None, "x", ("x", "y")])


@few
@given(families(), seeds, st.sampled_from(DTYPES), modes, flows, itags, nkeeps, st.data())
def test_decomp(family, seed, dtype, mode, flow, itag, nkeep, data):
    """Every mode of decomposition along one axis agrees, for every flow and tags."""
    axis = data.draw(axes_of(family))
    trunc = data.draw(st.sampled_from([None, {"nkeep": nkeep, "seed": seed}]))

    def recipe(nicole):
        tensor = random_tensor(nicole, family, seed, dtype)
        return nicole.decomp(tensor, axis, mode, flow, itag, trunc)

    assert_same_factors(recipe)


@few
@given(families(min_size=3), seeds, modes, flows, itags, nkeeps, st.data())
def test_decomp_of_several_axes(family, seed, mode, flow, itag, nkeep, data):
    """A decomposition along two drawn axes of three agrees, by position or by tag."""
    axes = data.draw(st.lists(st.sampled_from(range(3)), min_size=2, max_size=2, unique=True))
    axes = data.draw(st.sampled_from([axes, [f"t{axis}" for axis in axes], tuple(axes)]))
    trunc = {"nkeep": nkeep, "seed": seed}

    def recipe(nicole):
        tensor = random_tensor(nicole, family, seed)
        return nicole.decomp(tensor, axes, mode, flow, itag, trunc)

    assert_same_factors(recipe)


# =======================================================
#                         refusals
# =======================================================

@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda n, f, a, b: f.svd(a, 0, [1]), id="svd trunc type"),
        pytest.param(lambda n, f, a, b: f.svd(a, 0, {"rank": 1}), id="svd trunc key"),
        pytest.param(lambda n, f, a, b: f.svd(a, 0, engine="fast"), id="svd engine"),
        pytest.param(lambda n, f, a, b: f.svd(a, 0, engine="random"), id="svd random no nkeep"),
        pytest.param(lambda n, f, a, b: f.svd(a, "x"), id="svd tag"),
        pytest.param(lambda n, f, a, b: f.svd(a, 5), id="svd axis"),
        pytest.param(lambda n, f, a, b: f.svd(a, -3), id="svd negative axis"),
        pytest.param(lambda n, f, a, b: f.svd(b, "i"), id="svd ambiguous tag"),
        pytest.param(lambda n, f, a, b: f.qr(a, "x"), id="qr tag"),
        pytest.param(lambda n, f, a, b: f.qr(a, 2), id="qr axis"),
        pytest.param(lambda n, f, a, b: f.eig(a, trunc={"rank": 1}), id="eig trunc key"),
        pytest.param(lambda n, f, a, b: n.decomp(a, 0, "LU"), id="decomp mode"),
        pytest.param(lambda n, f, a, b: n.decomp(a, 0, flow="->"), id="decomp flow"),
        pytest.param(lambda n, f, a, b: n.decomp(a, 0, itag=1), id="decomp itag"),
        pytest.param(lambda n, f, a, b: n.decomp(a, 0, itag=("x",)), id="decomp itag pair"),
        pytest.param(lambda n, f, a, b: n.decomp(a, [0]), id="decomp one axis"),
        pytest.param(lambda n, f, a, b: n.decomp(a, "x"), id="decomp tag"),
        pytest.param(lambda n, f, a, b: n.decomp(a, 5), id="decomp axis"),
        pytest.param(lambda n, f, a, b: n.decomp(a, -1), id="decomp negative axis"),
        pytest.param(lambda n, f, a, b: n.decomp(a, -3), id="decomp negative axis past"),
        pytest.param(lambda n, f, a, b: n.decomp(a, 0.5), id="decomp float axis"),
        pytest.param(lambda n, f, a, b: n.decomp(b, "i"), id="decomp ambiguous tag"),
        pytest.param(lambda n, f, a, b: n.decomp(a, [0, 1]), id="decomp every axis"),
        pytest.param(lambda n, f, a, b: n.decomp(a, 0, "RSVD"), id="decomp rsvd no nkeep"),
    ],
)
def test_refusals(call):
    """A malformed call is refused alike, message included."""

    def recipe(nicole):
        a = u1_pair(nicole, ["i", "j"])
        b = u1_pair(nicole, ["i", "i"])
        return call(nicole, factorize(nicole), a, b)

    assert_same_outcome(recipe)


@pytest.mark.parametrize("directions", [(1, 1, -1), (1, 1)], ids=["three", "one direction"])
def test_eig_refuses_what_is_not_a_square_matrix(directions):
    """A tensor of three indices, or of two pointing the same way, is refused alike."""

    def recipe(nicole):
        sectors = (nicole.Sector(0, 1), nicole.Sector(1, 2))
        indices = [nicole.Index(nicole.Direction(d), nicole.U1Group(), sectors) for d in directions]
        tags = ["a", "b", "c"][: len(indices)]
        return factorize(nicole).eig(nicole.Tensor.random(indices, seed=0, itags=tags))

    assert_same_outcome(recipe)


def test_refusals_of_the_engine_alone():
    """Where the prototype computes something regardless, the engine refuses.

    A negative `nkeep` is taken by the prototype as a slice from the end, and an order
    other than `"ascend"` as descending.
    """
    tensor = u1_pair(ENGINE, ["i", "j"])
    module = factorize(ENGINE)
    with pytest.raises(ValueError, match="nkeep must be a non-negative integer, got -1"):
        module.svd(tensor, 0, {"nkeep": -1})
    with pytest.raises(ValueError, match="Invalid order 'up'. Must be 'ascend' or 'descend'"):
        module.eig(u1_pair(ENGINE, ["i", "i"]), order="up")
