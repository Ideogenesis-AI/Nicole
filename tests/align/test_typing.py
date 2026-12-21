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


"""Alignment of the shared value types: `Charge`, `Direction`, and `Sector`.

A `Sector` of the engine and one of the prototype are instances of different classes,
so recipes compare what a sector exposes: its fields, text form, hash, and equality
with another sector of the same implementation.
"""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from .harness import assert_same_outcome

# Charges as the groups use them, and other hashable values a sector also keeps.
charges = st.one_of(
    st.integers(-(2**40), 2**40),
    st.tuples(st.integers(-5, 5), st.integers(0, 5)),
    st.text(max_size=3),
    st.none(),
)

# Dimensions on both sides of the positive range, within 64 bits.
dims = st.integers(-3, 3) | st.integers(-(2**62), 2**62)


# =======================================================
#                          Charge
# =======================================================

def test_charge():
    """`Charge` is the same alias in both."""
    assert_same_outcome(lambda nicole: nicole.Charge)


# =======================================================
#                        Direction
# =======================================================

@given(st.integers(-3, 3))
def test_direction_from_value(value):
    """A value is a direction in both, or in neither, with the same message."""
    assert_same_outcome(lambda nicole: repr(nicole.Direction(value)))


def test_direction_members():
    """The members, their values, and their text forms agree."""
    assert_same_outcome(
        lambda nicole: [(m.name, int(m), str(m), repr(m)) for m in nicole.Direction]
    )
    assert_same_outcome(lambda nicole: [repr(m.reverse()) for m in nicole.Direction])
    assert_same_outcome(lambda nicole: [m == int(m) for m in nicole.Direction])


# =======================================================
#                          Sector
# =======================================================

@given(charges, dims)
def test_sector_construction(charge, dim):
    """A sector is built, or refused with the same message, and exposes the same fields."""
    assert_same_outcome(
        lambda nicole: (nicole.Sector(charge, dim).charge, nicole.Sector(charge, dim).dim)
    )
    assert_same_outcome(lambda nicole: repr(nicole.Sector(charge=charge, dim=dim)))


@given(charges, st.integers(1, 2**62))
def test_sector_hash(charge, dim):
    """A sector hashes as in the prototype."""
    assert_same_outcome(lambda nicole: hash(nicole.Sector(charge, dim)))


@given(charges, st.integers(1, 3), charges, st.integers(1, 3))
def test_sector_equality(a, m, b, n):
    """Two sectors are equal in the engine exactly when they are in the prototype."""
    assert_same_outcome(lambda nicole: nicole.Sector(a, m) == nicole.Sector(b, n))
    assert_same_outcome(lambda nicole: nicole.Sector(a, m) != nicole.Sector(b, n))
