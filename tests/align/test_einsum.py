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


"""Alignment of `einsum` and the functional `permute`.

The operands are those of the alignment of `contract`, each axis named by the letter
of its tag, so an equation spells out the contractions and traces aligned there, and
the output a drawn order of the letters that remain.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from .harness import ENGINE, PROTOTYPE, assert_same_outcome
from .strategies import seeds
from .test_contract import pair, partners, tagged, traceable, u1_pair
from .test_tensor import DTYPES, assert_same, families, few, random_tensor


def letters(itags):
    """The subscript of tags `t0`, `t1`, ..., the letter of `tk` the k-th of the alphabet."""
    return "".join("abcdefgh"[int(itag[1:])] for itag in itags)


# =======================================================
#                       contraction
# =======================================================

@few
@given(partners(), seeds, seeds, st.sampled_from(DTYPES), st.sampled_from(DTYPES), st.data())
def test_contraction(partnered, seed_a, seed_b, dtype_a, dtype_b, data):
    """A product over some letters, the others in a drawn output order, agrees."""
    family, order = partnered
    kept = data.draw(st.sets(st.sampled_from(range(len(family))), max_size=len(family) - 1))
    subscript_a = letters(f"t{axis}" for axis in range(len(family)))
    # The kept letters of the partner are renamed, so the output can keep both.
    subscript_b = "".join(
        subscript_a[axis].upper() if axis in kept else subscript_a[axis] for axis in order
    )
    remaining = [
        c for c in subscript_a + subscript_b if c.upper() in {subscript_a[k].upper() for k in kept}
    ]
    output = "".join(data.draw(st.permutations(remaining)))

    def recipe(nicole):
        a, b = pair(nicole, family, order, (seed_a, seed_b), (dtype_a, dtype_b))
        for axis in kept:
            b.retag({f"t{axis}": f"u{axis}"})
        return nicole.einsum(f"{subscript_a},{subscript_b}->{output}", a, b)

    assert_same(recipe)


# =======================================================
#                          trace
# =======================================================

@few
@given(traceable(), seeds, st.data())
def test_trace(spec, seed, data):
    """Repeated letters trace alike, the output in a drawn order."""
    family, itags = spec
    subscript = letters(itags)
    remaining = [c for c in subscript if subscript.count(c) == 1]
    output = "".join(data.draw(st.permutations(remaining)))
    assert_same(
        lambda nicole: nicole.einsum(f"{subscript}->{output}", tagged(nicole, family, itags, seed))
    )


# =======================================================
#                       permutation
# =======================================================

@few
@given(families(), seeds, st.data())
def test_permute(family, seed, data):
    """The functional `permute` agrees, alone and as the output order of an equation."""
    order = data.draw(st.permutations(range(len(family))))
    subscript = letters(f"t{axis}" for axis in range(len(family)))
    output = "".join(subscript[axis] for axis in order)
    assert_same(lambda nicole: nicole.permute(random_tensor(nicole, family, seed), order))
    assert_same(
        lambda nicole: nicole.einsum(f"{subscript}->{output}", random_tensor(nicole, family, seed))
    )


# =======================================================
#                         refusals
# =======================================================

@pytest.mark.parametrize(
    "equation",
    ["ij", "ij,jk->ik", "ijk->ijk", "ij->iz", "ij->i", "ij->iji"],
)
def test_refusals(equation):
    """A malformed equation is refused alike, message included."""
    assert_same_outcome(lambda nicole: nicole.einsum(equation, u1_pair(nicole, ["i", "j"])))


def test_refusal_without_tensors():
    """An equation without operands is refused alike."""
    assert_same_outcome(lambda nicole: nicole.einsum("->"))


# =======================================================
#                    unchanged operands
# =======================================================

def test_unchanged_operand_is_returned_itself():
    """An equation that changes nothing returns its operand, on both."""
    for nicole in (PROTOTYPE, ENGINE):
        tensor = u1_pair(nicole, ["i", "j"])
        assert nicole.einsum("ij->ij", tensor) is tensor
        assert nicole.einsum("ij->", tensor) is tensor
        assert nicole.einsum("ij->ji", tensor) is not tensor
