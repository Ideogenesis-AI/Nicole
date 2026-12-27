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


"""Alignment of `identity`, `isometry`, and `isometry_n`.

The indices are the small indices of the alignment of `Tensor`, of one drawn group.
Both implementations place the same weights of the same bridges in blocks built in the
same order, so the outcomes agree bit for bit, keys in order included.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from .harness import assert_same_outcome
from .strategies import IndexSpec, build_index, directions, specs
from .test_tensor import DTYPES, assert_same, few, small_index


@st.composite
def index_lists(draw: Callable, min_size: int = 1, max_size: int = 3) -> list[IndexSpec]:
    """Small indices of one drawn group."""
    group = draw(specs)
    return draw(st.lists(small_index(group), min_size=min_size, max_size=max_size))


# =======================================================
#                         identity
# =======================================================

@few
@given(index_lists(max_size=1), st.sampled_from([*DTYPES, torch.int64]))
def test_identity(indices, dtype):
    """The identity of an index agrees, of each dtype, integers included, and of given
    tags."""
    (spec,) = indices
    assert_same(lambda nicole: nicole.identity(build_index(nicole, spec), dtype=dtype))
    assert_same(lambda nicole: nicole.identity(build_index(nicole, spec), itags=("a", "b")))


# =======================================================
#                         isometry
# =======================================================

@few
@given(index_lists(min_size=2, max_size=2), st.sampled_from(DTYPES), st.none() | directions)
def test_isometry(indices, dtype, fused):
    """The isometry of two indices agrees, of each dtype and fused direction."""
    first, second = indices

    def recipe(nicole, **options):
        direction = None if fused is None else nicole.Direction(fused)
        return nicole.isometry(
            build_index(nicole, first),
            build_index(nicole, second),
            dtype=dtype,
            fused_direction=direction,
            **options,
        )

    assert_same(recipe)
    assert_same(lambda nicole: recipe(nicole, itags=("a", "b", "c")))


# =======================================================
#                        isometry_n
# =======================================================

@few
@given(index_lists(min_size=2, max_size=3), directions)
def test_isometry_n(indices, direction):
    """The isometry of two or three indices agrees, of each direction."""

    def recipe(nicole, **options):
        return nicole.isometry_n(
            [build_index(nicole, spec) for spec in indices],
            direction=nicole.Direction(direction),
            **options,
        )

    assert_same(recipe)
    assert_same(
        lambda nicole: recipe(nicole, itags=[f"t{axis}" for axis in range(len(indices) + 1)])
    )


# =======================================================
#                         refusals
# =======================================================

@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda n, i, j: n.identity(i, itags=("a",)), id="identity itags"),
        pytest.param(lambda n, i, j: n.isometry(i, j, itags=("a", "b")), id="isometry itags"),
        pytest.param(
            lambda n, i, j: n.isometry(i, n.Index(i.direction, n.Z2Group(), i.sectors)), id="groups"
        ),
        pytest.param(lambda n, i, j: n.isometry_n([i]), id="one index"),
        pytest.param(lambda n, i, j: n.isometry_n([i, j], itags=["a"]), id="isometry_n itags"),
    ],
)
def test_refusals(call):
    """A malformed call is refused alike, message included."""

    def recipe(nicole):
        group = nicole.U1Group()
        sectors = (nicole.Sector(0, 1), nicole.Sector(1, 2))
        first = nicole.Index(nicole.Direction.OUT, group, sectors)
        return call(nicole, first, first.flip())

    assert_same_outcome(recipe)
