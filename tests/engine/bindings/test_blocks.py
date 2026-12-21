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


"""Tests for `nicole._engine.blocks`: `BlockSchema` as Python objects.

What the schema computes is compared against the prototype in `tests/align/`. These tests
cover what only the bindings decide: the module layout, the objects the methods return,
and the conversion of arguments.
"""

import sys
import typing

import pytest
import torch

from ...conftest import require_rust_engine

engine = require_rust_engine()
blocks = engine.blocks
BlockSchema = blocks.BlockSchema
Bridge = engine.symmetry.delegate.Bridge
Direction = engine.Direction
Index = engine.Index
Sector = engine.Sector


def u1_index(direction=Direction.OUT):
    """A U(1) index of charges 0 and 1, of dimensions 2 and 3."""
    return Index(direction, engine.U1Group(), (Sector(0, 2), Sector(1, 3)))


def doublet_pair():
    """A bridge of an incoming and an outgoing spin-1/2 edge."""
    return Bridge.from_block(engine.SU2Group(), (1, 1), [Direction.IN, Direction.OUT])


# =======================================================
#                          module
# =======================================================

def test_module_is_importable_by_its_path():
    """The submodule is registered in `sys.modules` under its full name."""
    assert sys.modules["nicole._engine.blocks"] is blocks
    assert blocks.__all__ == ["BlockKey", "BlockSchema"]


def test_module_has_the_names_the_prototype_imports():
    """The types the prototype's module imports are its attributes, unexported."""
    assert blocks.Index is engine.Index
    assert blocks.Bridge is Bridge
    assert blocks.Charge is engine.Charge
    assert blocks.Direction is engine.Direction


def test_block_schema_is_a_namespace_of_static_methods():
    """The class can be instantiated, as the prototype's, and its methods are static."""
    assert type(BlockSchema()) is BlockSchema
    assert BlockSchema().shape_for_key([u1_index()], (0,)) == (2,)


def test_block_key_is_a_tuple_of_charges():
    """`BlockKey` is the alias the prototype defines."""
    assert blocks.BlockKey == typing.Tuple[engine.Charge, ...]


# =======================================================
#                           keys
# =======================================================

def test_iter_admissible_keys_is_a_lazy_iterator():
    """The keys come one at a time, as tuples, the last index varying fastest."""
    keys = BlockSchema.iter_admissible_keys([u1_index(), u1_index()])
    assert iter(keys) is keys
    assert next(keys) == (0, 0)
    assert list(keys) == [(0, 1), (1, 0), (1, 1)]


def test_iter_admissible_keys_of_no_indices_is_the_empty_key():
    """No indices admit exactly the empty key."""
    assert list(BlockSchema.iter_admissible_keys([])) == [()]


def test_shape_for_key_is_a_tuple():
    """The shape is a tuple of the sector dimensions, then the components when given."""
    assert BlockSchema.shape_for_key([u1_index(), u1_index()], (1, 0)) == (3, 2)
    assert BlockSchema.shape_for_key([u1_index()], (1,), 4) == (3, 4)


def test_keys_are_read_in_the_group_of_their_index():
    """A charge of the wrong form is a `TypeError`, an absent one a `KeyError`."""
    with pytest.raises(TypeError, match="U1 charge must be an int"):
        BlockSchema.shape_for_key([u1_index()], ("x",))
    with pytest.raises(KeyError, match="Charge 3 not present in index at position 0"):
        BlockSchema.shape_for_key([u1_index()], (3,))


@pytest.mark.parametrize(
    "method", [BlockSchema.charge_totals, BlockSchema.charge_avail, BlockSchema.charges_conserved]
)
def test_keys_have_one_charge_per_index(method):
    """A key longer or shorter than the indices is refused."""
    with pytest.raises(ValueError, match="Key length does not match number of indices"):
        method([u1_index(), u1_index(Direction.IN)], (0,))


def test_charge_totals_and_avail_convert_their_outcomes():
    """A total is a plain charge, and the channels are a tuple of them."""
    indices = [u1_index(), u1_index(Direction.IN)]
    assert BlockSchema.charge_totals(indices, (1, 0)) == 1
    assert BlockSchema.charge_avail(indices, (1, 0)) == (1,)
    assert BlockSchema.charges_conserved(indices, (1, 1)) is True


def test_indices_are_indices_of_the_engine():
    """Every index is an `Index` of the engine."""
    with pytest.raises(TypeError, match="indices must be Index objects of the engine, got int"):
        BlockSchema.shape_for_key([1], (0,))


def test_validate_blocks_requires_tensors():
    """Every block is a torch tensor."""
    with pytest.raises(TypeError, match="Blocks must be torch tensors"):
        BlockSchema.validate_blocks([u1_index()], {(0,): [[1.0, 2.0]]})


def test_validate_blocks_accepts_bridges_of_the_engine():
    """Blocks with a trailing axis of components are checked against their bridges."""
    assert (
        BlockSchema.validate_blocks([u1_index()], {(0,): torch.ones(2, 1)}, {(0,): doublet_pair()})
        is None
    )
    with pytest.raises(TypeError, match="intw values must be Bridge objects"):
        BlockSchema.validate_blocks([u1_index()], {(0,): torch.ones(2, 1)}, {(0,): 1})


# =======================================================
#                         bridges
# =======================================================

def test_bridge_collinear_gives_a_float_or_a_complex():
    """The factor is a `float` for real weights and a `complex` for complex ones."""
    bridge = doublet_pair()
    assert BlockSchema.bridge_collinear(bridge, bridge) == (True, 1.0)
    complex_bridge = bridge.to(dtype=torch.complex128)
    scaled = Bridge(complex_bridge.cgspec, complex_bridge.weights * 1j)
    compatible, factor = BlockSchema.bridge_collinear(complex_bridge, scaled)
    assert compatible
    assert type(factor) is complex


def test_block_add_derives_from_the_bridge_of_the_first_block():
    """The sum keeps the specification of the bridge of `a`, or of `b` when `a` is absent."""
    bridge = doublet_pair()
    data, summed = BlockSchema.block_add(torch.ones(2, 1), bridge, torch.ones(2, 1), bridge)
    assert torch.equal(data, torch.full((2, 1), 2.0))
    assert summed.cgspec is bridge.cgspec
    _, alone = BlockSchema.block_add(None, None, torch.ones(2, 1), bridge)
    assert alone.cgspec is bridge.cgspec
    assert alone is not bridge


def test_block_add_requires_a_bridge_for_each_block():
    """A block without its bridge is refused, as are two absent blocks."""
    with pytest.raises(ValueError, match="At least one data block must be provided"):
        BlockSchema.block_add(None, None, None, None)
    with pytest.raises(TypeError, match="bridge_a must be a Bridge of the engine"):
        BlockSchema.block_add(torch.ones(2, 1), None, None, None)
    with pytest.raises(TypeError, match="data_b must be a torch.Tensor, got <class 'list'>"):
        BlockSchema.block_add(torch.ones(2, 1), doublet_pair(), [1.0], doublet_pair())


def test_block_compress_returns_the_arguments_where_nothing_changes():
    """A bridge of one component comes back as the very objects given."""
    bridge = doublet_pair()
    data = torch.ones(2, 1, dtype=torch.float64)
    compressed_data, compressed = BlockSchema.block_compress(data, bridge)
    assert compressed_data is data
    assert compressed is bridge


def test_block_compress_requires_tensor_data():
    """The data is a torch tensor."""
    with pytest.raises(TypeError, match="data must be a torch.Tensor, got <class 'list'>"):
        BlockSchema.block_compress([1.0], doublet_pair())
