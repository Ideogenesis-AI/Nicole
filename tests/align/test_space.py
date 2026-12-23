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


"""Alignment of `load_space`.

Every preset is loaded on both implementations, the spin presets for several spins. The
space, the vacuum, and every operator agree, the operators bit for bit, keys in order
included.
"""

from __future__ import annotations

import math

import pytest

from .harness import assert_same_outcome, on_both
from .test_index import describe
from .test_tensor import assert_same_tensor

SPINS = [0, 0.5, 1, 1.5, 2, 3.5]

PRESETS = [
    *[pytest.param("Spin", "U1", {"J": j}, id=f"Spin U1 J={j}") for j in SPINS],
    *[pytest.param("Spin", "SU2", {"J": j}, id=f"Spin SU2 J={j}") for j in SPINS],
    pytest.param("Ferm", "U1", None, id="Ferm U1"),
    pytest.param("Ferm", "Z2", None, id="Ferm Z2"),
    pytest.param("Band", "U1,U1", None, id="Band U1,U1"),
    pytest.param("Band", "Z2,U1", None, id="Band Z2,U1"),
    pytest.param("Band", "U1,SU2", None, id="Band U1,SU2"),
    pytest.param("Band", "Z2,SU2", None, id="Band Z2,SU2"),
]


# =======================================================
#                         presets
# =======================================================

@pytest.mark.parametrize("preset, preserv, option", PRESETS)
def test_presets(preset, preserv, option):
    """The space, the operators in order, and the vacuum agree."""
    (prototype_space, prototype), (engine_space, engine) = on_both(
        lambda nicole: nicole.load_space(preset, preserv, option)
    )
    assert describe(engine_space) == describe(prototype_space)
    assert list(engine) == list(prototype)
    for name, operator in prototype.items():
        if name == "vac":
            assert describe(engine[name]) == describe(operator)
        else:
            assert_same_tensor(operator, engine[name])


# =======================================================
#                         refusals
# =======================================================

@pytest.mark.parametrize(
    "preset, preserv, option",
    [
        pytest.param("Foo", "U1", None, id="preset"),
        pytest.param("Spin", "Z2", {"J": 1}, id="Spin symmetry"),
        pytest.param("Ferm", "SU2", None, id="Ferm symmetry"),
        pytest.param("Band", "SU2,U1", None, id="Band symmetry"),
        pytest.param("Spin", "U1", None, id="missing J"),
        pytest.param("Spin", "U1", {}, id="empty option"),
        pytest.param("Spin", "SU2", {"J": "1"}, id="J of a str"),
        pytest.param("Spin", "U1", {"J": -1}, id="negative int J"),
        pytest.param("Spin", "U1", {"J": -0.5}, id="negative float J"),
        pytest.param("Spin", "U1", {"J": 0.3}, id="fractional J"),
        pytest.param("Spin", "U1", {"J": math.inf}, id="infinite J"),
        pytest.param("Spin", "U1", {"J": math.nan}, id="NaN J"),
    ],
)
def test_refusals(preset, preserv, option):
    """A preset, a symmetry, or a spin that does not exist is refused alike, message
    included."""
    assert_same_outcome(lambda nicole: nicole.load_space(preset, preserv, option))
