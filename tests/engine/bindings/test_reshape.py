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


"""Tests for `nicole._engine.reshape`.

What the functions compute is compared against the prototype in `tests/align/`. These
tests cover what only the bindings decide: the module layout, the forms of the slots
and of the support, the group object of an outcome, and the forms of the arguments
accepted.
"""

import sys

import pytest
import torch

from ...conftest import require_rust_engine

engine = require_rust_engine()
reshape_module = sys.modules["nicole._engine.reshape"]
Direction = engine.Direction
Index = engine.Index
Sector = engine.Sector
Tensor = engine.Tensor
ReshapeMap = engine.ReshapeMap

FUNCTIONS = ["merge_axes", "split_axis"]


def three_index_tensor():
    """A random U(1) tensor of three indices, two of which can be merged."""
    group = engine.U1Group()
    sectors = (Sector(0, 1), Sector(1, 2))
    directions = (Direction.IN, Direction.IN, Direction.OUT)
    indices = [Index(direction, group, sectors) for direction in directions]
    return Tensor.random(indices, seed=3, itags=["i", "j", "k"])


# =======================================================
#                      module layout
# =======================================================

def test_module_is_importable_by_its_path():
    """The submodule is registered under its full name, and exports its names."""
    assert reshape_module.__name__ == "nicole._engine.reshape"
    assert reshape_module.__all__ == ["ReshapeSlot", "ReshapeMap", "MERGED_TAG", *FUNCTIONS]
    assert reshape_module.ReshapeMap is ReshapeMap
    assert reshape_module.MERGED_TAG == "_merged_"
    for name in FUNCTIONS:
        assert getattr(engine, name) is getattr(reshape_module, name)
    assert not hasattr(engine, "ReshapeSlot")


def test_module_has_the_names_the_prototype_imports():
    """The names the prototype's module imports are its attributes, unexported."""
    assert reshape_module.BlockKey is engine.blocks.BlockKey
    assert reshape_module.BlockSchema is engine.blocks.BlockSchema
    assert reshape_module.Index is Index
    assert reshape_module.Tensor is Tensor
    assert reshape_module.Charge is engine.Charge
    assert reshape_module.Direction is Direction
    assert reshape_module.Sector is Sector
    assert reshape_module.dg is engine.symmetry.delegate


# =======================================================
#                  forms of the outcomes
# =======================================================

def test_outcomes_share_the_group_object_of_their_operands():
    """The merged tensor, the map, its indices, and the split tensor carry the very group
    object of the tensor merged."""
    tensor = three_index_tensor()
    merged, reshape_map = engine.merge_axes(tensor, ["i", "j"])
    assert merged.group is tensor.group
    assert reshape_map.group is tensor.group
    assert reshape_map.fused.group is tensor.group
    assert all(index.group is tensor.group for index in reshape_map.indices)
    assert reshape_map.isometry().group is tensor.group
    assert engine.split_axis(merged, 0, reshape_map).group is tensor.group


def test_slots_are_tuples_of_named_fields():
    """A slot has the fields of the prototype's named tuple, compares and hashes by them,
    and the lookups return tuples of slots."""
    tensor = three_index_tensor()
    _, reshape_map = engine.merge_axes(tensor, ["i", "j"])
    slot = reshape_map.slots[0]
    match slot:
        case reshape_module.ReshapeSlot(charges, path, dims, fused_charge, offset, component):
            assert isinstance(charges, tuple) and isinstance(path, tuple)
            assert isinstance(dims, tuple) and isinstance(fused_charge, int)
            assert offset == 0 and component == 0
        case _:
            pytest.fail("the pattern did not match")
    assert slot.rows == dims[0] * dims[1]
    assert slot == reshape_map.slots_of(slot.charges)[0]
    assert hash(slot) == hash(reshape_map.slots_of(slot.charges)[0])
    assert slot in reshape_map.slots_in(slot.fused_charge)
    assert reshape_map.slots_of((5, 5)) == ()
    assert repr(slot).startswith("ReshapeSlot(charges=")


def test_a_compact_map_has_a_frozen_support():
    """The support is `None` for a full layout, and a frozen set of pairs otherwise."""
    tensor = three_index_tensor()
    _, full = engine.merge_axes(tensor, ["i", "j"])
    _, compact = engine.merge_axes(tensor, ["i", "j"], compact=True)
    assert full.support is None
    assert isinstance(compact.support, frozenset)
    assert all(isinstance(pair, tuple) and len(pair) == 2 for pair in compact.support)


# =======================================================
#                  forms of the arguments
# =======================================================

def test_build_takes_a_default_direction_and_a_support_of_any_iterable():
    """The direction defaults to OUT, and a support may come as a list."""
    tensor = three_index_tensor()
    indices, itags = tensor.indices[:2], tensor.itags[:2]
    reshape_map = ReshapeMap.build(indices, itags)
    assert reshape_map.fused.direction == Direction.OUT
    assert reshape_map == ReshapeMap.build(list(indices), list(itags), Direction.OUT)
    pairs = sorted({(slot.charges, slot.fused_charge) for slot in reshape_map.slots})
    restricted = ReshapeMap.build(indices, itags, support=pairs[:1])
    assert restricted.support == frozenset(pairs[:1])


def test_isometry_takes_keywords_only():
    """The dtype, device, and tag of the isometry, and the options of its bridges, are
    keyword-only."""
    tensor = three_index_tensor()
    _, reshape_map = engine.merge_axes(tensor, ["i", "j"])
    isometry = reshape_map.isometry(dtype=torch.complex128, fused_tag="m")
    assert isometry.dtype == torch.complex128 and isometry.itags == ("i", "j", "m")
    with pytest.raises(TypeError):
        reshape_map.isometry(torch.float64)
    slot = reshape_map.slots[0]
    with pytest.raises(TypeError):
        reshape_map.isometry_bridge(slot.charges, slot.fused_charge, True)


def test_merge_axes_takes_keywords_and_refuses_other_axes():
    """The tag, direction, and compactness are keyword-only, and an axis is an int or a
    str."""
    tensor = three_index_tensor()
    merged, _ = engine.merge_axes(tensor, [0, "j"], merged_tag="m", direction=Direction.IN)
    assert merged.itags == ("m", "k")
    assert merged.indices[0].direction == Direction.IN
    with pytest.raises(TypeError):
        engine.merge_axes(tensor, [0, 1], "m")
    with pytest.raises(TypeError, match="Axis must be int or str, got <class 'float'>"):
        engine.merge_axes(tensor, [0, 1.5])


def test_split_axis_takes_a_position_or_a_tag():
    """The split axis is an int or a str, and nothing else."""
    tensor = three_index_tensor()
    merged, reshape_map = engine.merge_axes(tensor, ["i", "j"], merged_tag="m")
    assert engine.split_axis(merged, 0, reshape_map) == engine.split_axis(
        merged, "m", reshape_map
    )
    with pytest.raises(TypeError, match="Axis must be int or str, got <class 'float'>"):
        engine.split_axis(merged, 0.0, reshape_map)
