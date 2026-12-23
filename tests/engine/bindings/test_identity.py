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


"""Tests for `nicole._engine.identity`.

What the functions compute is compared against the prototype in `tests/align/`. These
tests cover what only the bindings decide: the module layout, the defaults of the
keywords, and the group object of an outcome.
"""

import sys

import pytest
import torch

from ...conftest import require_rust_engine

engine = require_rust_engine()
identity_module = sys.modules["nicole._engine.identity"]
Direction = engine.Direction
Index = engine.Index
Sector = engine.Sector

FUNCTIONS = ["identity", "isometry", "isometry_n"]


def index(direction=Direction.OUT, group=None):
    """A U(1) index of two sectors."""
    return Index(direction, group or engine.U1Group(), (Sector(0, 1), Sector(1, 2)))


# =======================================================
#                          module
# =======================================================

def test_module_is_importable_by_its_path():
    """The submodule is registered under its full name, with every function exported."""
    assert identity_module.__name__ == "nicole._engine.identity"
    assert identity_module.__all__ == FUNCTIONS
    for name in FUNCTIONS:
        assert getattr(engine, name) is getattr(identity_module, name)


def test_module_has_the_names_the_prototype_imports():
    """The names the prototype's module imports are its attributes, unexported."""
    assert identity_module.Index is Index
    assert identity_module.combine_indices is engine.index.combine_indices
    assert identity_module.Tensor is engine.Tensor
    assert identity_module.Charge is engine.Charge
    assert identity_module.Direction is Direction
    assert identity_module.dg is engine.symmetry.delegate


# =======================================================
#                  forms of the arguments
# =======================================================

def test_keywords_default_as_in_the_prototype():
    """The blocks are double on the CPU, and the direction of an `isometry_n` is OUT."""
    first, second = index(), index(Direction.IN)
    for tensor in [
        engine.identity(first),
        engine.isometry(first, second),
        engine.isometry_n([first, second]),
    ]:
        assert tensor.dtype == torch.float64
        assert tensor.device == torch.device("cpu")
    assert engine.isometry_n([first, second]).indices[-1].direction == Direction.OUT


def test_keywords_are_keyword_only():
    """Only the indices are passed by position."""
    with pytest.raises(TypeError):
        engine.identity(index(), torch.float32)
    with pytest.raises(TypeError):
        engine.isometry(index(), index(), torch.float32)


def test_keywords_are_applied():
    """The dtype, the tags, and the fused direction reach the tensor returned."""
    first, second = index(), index(Direction.IN)
    unit = engine.identity(first, dtype=torch.complex128, itags=("a", "b"))
    assert (unit.dtype, unit.itags) == (torch.complex128, ("a", "b"))
    fused = engine.isometry(first, second, itags=("a", "b", "c"), fused_direction=Direction.IN)
    assert fused.itags == ("a", "b", "c")
    assert fused.indices[-1].direction == Direction.IN
    fused = engine.isometry_n([first, second], itags=["a", "b", "c"], direction=Direction.IN)
    assert fused.indices[-1].direction == Direction.IN


# =======================================================
#                         outcomes
# =======================================================

def test_outcomes_share_the_group_object_of_their_indices():
    """Every tensor returned carries the very group object of its indices."""
    group = engine.SU2Group()
    first, second = index(group=group), index(Direction.IN, group)
    for tensor in [
        engine.identity(first),
        engine.isometry(first, second),
        engine.isometry_n([first, second, first]),
    ]:
        assert tensor.group is group


# =======================================================
#                         refusals
# =======================================================

def test_tags_of_the_wrong_number_are_refused():
    """There is one tag per index of the tensor returned."""
    with pytest.raises(
        ValueError, match=r"Number of itags \(1\) must match number of indices \(2\)"
    ):
        engine.identity(index(), itags=("a",))
    with pytest.raises(ValueError, match="Need at least 2 indices to fuse, got 0"):
        engine.isometry_n([])
