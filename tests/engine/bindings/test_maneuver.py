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


"""Tests for `nicole._engine.maneuver`: the functional `permute`.

What the function computes is compared against the prototype in `tests/align/`. These
tests cover what only the bindings decide: the module layout, the storage of the blocks
returned, and the group object of an outcome.
"""

import sys

import pytest

from ...conftest import require_rust_engine

engine = require_rust_engine()
maneuver_module = sys.modules["nicole._engine.maneuver"]
permute = engine.permute
Direction = engine.Direction
Index = engine.Index
Sector = engine.Sector
Tensor = engine.Tensor


def u1_tensor():
    """A random U(1) tensor of two blocks."""
    group = engine.U1Group()
    sectors = (Sector(0, 1), Sector(1, 2))
    indices = [Index(direction, group, sectors) for direction in (Direction.IN, Direction.OUT)]
    return Tensor.random(indices, seed=0, itags=["i", "j"])


def test_module_is_importable_by_its_path():
    """The submodule is registered under its full name, with `permute` exported."""
    assert maneuver_module.__name__ == "nicole._engine.maneuver"
    assert maneuver_module.__all__ == ["permute"]
    assert permute is maneuver_module.permute


def test_module_has_the_names_the_prototype_imports():
    """The names the prototype's module imports are its attributes, unexported."""
    assert maneuver_module.BlockKey is engine.blocks.BlockKey
    assert maneuver_module.BlockSchema is engine.blocks.BlockSchema
    assert maneuver_module.Index is Index
    assert maneuver_module.Tensor is Tensor
    assert maneuver_module.Charge is engine.Charge
    assert maneuver_module.Direction is Direction
    assert maneuver_module.Sector is Sector
    assert maneuver_module.dg is engine.symmetry.delegate


def test_permuted_blocks_are_copies():
    """The blocks returned own their storage, where the method returns views."""
    tensor = u1_tensor()
    copied = permute(tensor, [1, 0])
    viewed = tensor.permute([1, 0])
    assert copied == viewed
    assert copied.group is tensor.group
    for key, block in copied.data.items():
        assert block.untyped_storage().data_ptr() != viewed.data[key].untyped_storage().data_ptr()


def test_orders_of_the_wrong_form_are_refused():
    """An order that is not a permutation of the axes is refused."""
    with pytest.raises(ValueError, match="Invalid permutation order"):
        permute(u1_tensor(), [0, 0])
    with pytest.raises(OverflowError):
        permute(u1_tensor(), [-1, 0])
