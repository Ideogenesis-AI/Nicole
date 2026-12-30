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


"""Tests for `nicole._engine.tensor`: `Tensor` and the views of its fields.

What the tensor computes is compared against the prototype in `tests/align/`. These tests
cover what only the bindings decide: the module layout, the live views of `data` and
`intw`, the identity of the objects returned, and the conversion of arguments.
"""

import copy
import pickle
import sys
from collections.abc import MutableMapping

import pytest
import torch

from ...conftest import require_rust_engine

engine = require_rust_engine()
tensor_module = engine.tensor
Tensor = engine.Tensor
Bridge = engine.symmetry.delegate.Bridge
Direction = engine.Direction
Index = engine.Index
Sector = engine.Sector


def u1_pair():
    """Two U(1) indices of charges 0 and 1, which admit two blocks."""
    group = engine.U1Group()
    return (
        Index(Direction.IN, group, (Sector(0, 1), Sector(1, 2))),
        Index(Direction.OUT, group, (Sector(0, 2), Sector(1, 1))),
    )


def su2_pair():
    """Two SU(2) indices of spins 0 and 1/2."""
    group = engine.SU2Group()
    return (
        Index(Direction.IN, group, (Sector(0, 1), Sector(1, 2))),
        Index(Direction.OUT, group, (Sector(0, 1), Sector(1, 1))),
    )


def u1_tensor(seed=0):
    """A random U(1) tensor of two blocks."""
    return Tensor.random(list(u1_pair()), seed=seed)


# =======================================================
#                          module
# =======================================================

def test_module_is_importable_by_its_path():
    """The submodule is registered in `sys.modules` under its full name."""
    assert sys.modules["nicole._engine.tensor"] is tensor_module
    assert tensor_module.__all__ == ["Tensor"]
    assert engine.Tensor is tensor_module.Tensor


def test_module_has_the_names_the_prototype_imports():
    """The names the prototype's module imports are its attributes, unexported."""
    assert tensor_module.Index is Index
    assert tensor_module.union_indices is engine.index.union_indices
    assert tensor_module.Direction is Direction
    assert tensor_module.Sector is Sector
    assert tensor_module.BlockSchema is engine.blocks.BlockSchema
    assert tensor_module.SymmetryGroup is engine.symmetry.SymmetryGroup
    assert tensor_module.dg is engine.symmetry.delegate


def test_importing_turns_autograd_off():
    """Gradients are tracked only where `requires_grad` asks for them, as in the prototype."""
    assert not torch.is_grad_enabled()


# =======================================================
#                       construction
# =======================================================

def test_construction_keeps_the_given_indices_and_copies_the_blocks():
    """The tensor returns the `Index` objects it was given and owns its dict of blocks."""
    indices = u1_pair()
    blocks = {(0, 0): torch.zeros(1, 2), (1, 1): torch.zeros(2, 1)}
    tensor = Tensor(list(indices), ["a", "b"], blocks, label="T")
    assert tensor.indices == indices
    assert all(given is kept for given, kept in zip(indices, tensor.indices))
    assert tensor.indices is tensor.indices
    assert tensor.group is indices[0].group
    blocks.clear()
    assert len(tensor.data) == 2
    assert tensor.itags == ("a", "b")
    assert tensor.label == "T"
    assert tensor.dtype is torch.float32


def test_match_args_are_the_dataclass_fields():
    """Positional patterns match the fields in the order of the prototype's dataclass."""
    assert Tensor.__match_args__ == ("indices", "itags", "data", "intw", "dtype", "label")
    match Tensor.from_scalar(2.0):
        case Tensor(indices, itags, data):
            assert indices == () and itags == () and len(data) == 1
        case _:
            pytest.fail("the pattern did not match")


@pytest.mark.parametrize(
    ("data", "itags", "message"),
    [
        ({(0, 0): [[0.0]]}, ["a", "b"], "Blocks must be torch tensors"),
        ({0: torch.zeros(1, 2)}, ["a", "b"], "block keys must be tuples of charges, got int"),
        ({}, ["a", 1], "itags must be strings, got int"),
    ],
)
def test_construction_converts_its_arguments(data, itags, message):
    """Arguments of the wrong types raise `TypeError` naming what was expected."""
    with pytest.raises(TypeError, match=message):
        Tensor(list(u1_pair()), itags, data)


def test_seeded_tensors_repeat():
    """A seed draws the same blocks again, from a generator of its own."""
    assert u1_tensor(seed=3) == u1_tensor(seed=3)
    assert u1_tensor(seed=3) != u1_tensor(seed=4)


def test_zeros_and_scalars_take_their_options():
    """Constructors honor the dtype, the tags, the device, and the label."""
    tensor = Tensor.zeros(list(u1_pair()), dtype=torch.float32, itags=["x", "y"], device="cpu")
    assert tensor.dtype is torch.float32
    assert tensor.itags == ("x", "y")
    assert tensor.device == torch.device("cpu")
    scalar = Tensor.from_scalar(1 + 2j, dtype=torch.complex64, label="z")
    assert scalar.item() == 1 + 2j
    assert scalar.label == "z"
    assert scalar.is_scalar()


# =======================================================
#                          views
# =======================================================

def test_views_are_live_mutable_mappings():
    """`data` is one view object per tensor, and edits through it show in the tensor."""
    tensor = u1_tensor()
    view = tensor.data
    assert view is tensor.data
    assert isinstance(view, MutableMapping)
    view[(0, 0)] = torch.zeros(1, 2, dtype=torch.float64)
    del view[(1, 1)]
    assert tensor.norm() == 0.0
    assert list(tensor.data) == [(0, 0)]


def test_views_read_keys_as_tuples_of_charges():
    """A key that cannot be read is absent, and storing under it raises `TypeError`."""
    view = u1_tensor().data
    assert (0, 0) in view
    assert "abc" not in view
    assert view.get("abc", "missing") == "missing"
    with pytest.raises(KeyError):
        view["abc"]
    with pytest.raises(KeyError):
        del view[(5, 5)]
    with pytest.raises(TypeError, match="block keys must be tuples"):
        view["abc"] = torch.zeros(1)


def test_views_have_the_dict_methods():
    """The mapping methods behave as those of the dict the prototype stores."""
    tensor = u1_tensor()
    view = tensor.data
    first = view[(0, 0)]
    assert view.keys() == {(0, 0), (1, 1)}
    assert view.keys() == tensor.clone().data.keys()
    assert [key for key, _ in view.items()] == [(0, 0), (1, 1)]
    assert all(isinstance(value, torch.Tensor) for value in view.values())
    assert view.setdefault((0, 0), torch.ones(1, 2)) is not None
    assert torch.equal(view[(0, 0)], first)
    key, block = view.popitem()
    assert key == (1, 1) and block.shape == (2, 1)
    restored = view.setdefault((1, 1), block)
    assert restored is block
    assert torch.equal(view.pop((1, 1)), block)
    assert view.pop((1, 1), None) is None
    with pytest.raises(KeyError):
        view.pop((1, 1))
    with pytest.raises(TypeError, match="pop expected at most 2 arguments, got 3"):
        view.pop((1, 1), None, None)
    view.update({(1, 1): block})
    view.update([((1, 1), block)])
    assert len(view) == 2
    assert view != {}
    copy = view.copy()
    assert type(copy) is dict and list(copy) == [(0, 0), (1, 1)]
    assert repr(view).startswith("{(0, 0): tensor(")
    view.clear()
    assert len(view) == 0
    with pytest.raises(KeyError, match="popitem\\(\\): data is empty"):
        view.popitem()


def test_updates_store_every_pair_or_none():
    """An update that fails on one pair leaves the tensor as it was."""
    tensor = u1_tensor()
    before = tensor.clone()
    with pytest.raises(TypeError):
        tensor.data.update({(0, 0): torch.zeros(1, 2), (1, 1): "block"})
    with pytest.raises(TypeError):
        tensor.data.update(key=torch.zeros(1))
    assert tensor == before


def test_iteration_runs_over_a_snapshot_of_the_keys():
    """Editing the tensor while iterating its view neither raises nor shows."""
    tensor = u1_tensor()
    seen = []
    for key in tensor.data:
        seen.append(key)
        tensor.data.pop((1, 1), None)
    assert seen == [(0, 0), (1, 1)]


def test_intertwiners_are_bridges_in_a_view():
    """A generic tensor has a view of bridges; an Abelian one has none."""
    assert u1_tensor().intw is None
    tensor = Tensor.random(list(su2_pair()), seed=0)
    view = tensor.intw
    assert view is tensor.intw
    bridge = view[(1, 1)]
    assert isinstance(bridge, Bridge)
    view[(1, 1)] = bridge
    with pytest.raises(TypeError):
        view[(1, 1)] = torch.zeros(1)
    tensor.intw = None
    assert tensor.intw is None
    with pytest.raises(ValueError, match="no longer has intertwiners"):
        len(view)


# =======================================================
#                         setters
# =======================================================

def test_setters_replace_whole_fields():
    """Assigning a field replaces it unchecked, as assigning a dataclass field does."""
    tensor = Tensor.random(list(su2_pair()), seed=0)
    intw = dict(tensor.intw)
    tensor.data = {(0, 0): torch.zeros(1, 1, 1, dtype=torch.float64)}
    assert list(tensor.data) == [(0, 0)]
    tensor.intw = intw
    assert list(tensor.intw) == [(0, 0), (1, 1)]
    tensor.itags = ["p", "q"]
    assert tensor.itags == ("p", "q")
    indices = su2_pair()
    tensor.indices = indices
    assert tensor.indices[0] is indices[0]
    tensor.label = "renamed"
    assert tensor.label == "renamed"


# =======================================================
#               dtype, device, and autograd
# =======================================================

def test_unchanged_tensors_are_returned_as_they_are():
    """`to`, `cpu`, and `real` return the tensor itself when nothing changes."""
    tensor = u1_tensor()
    assert tensor.to() is tensor
    assert tensor.to("cpu", torch.float64) is tensor
    assert tensor.cpu() is tensor
    assert tensor.real is tensor
    cast = tensor.to(dtype=torch.complex64)
    assert cast is not tensor and cast.dtype is torch.complex64
    assert cast.indices == tensor.indices
    with pytest.raises(ValueError, match="would discard the imaginary part"):
        cast.to(dtype=torch.float32)
    assert cast.imag.norm() == 0.0


def test_empty_tensors_report_the_default_device():
    """A tensor without blocks is on the default device of torch."""
    empty = Tensor(list(u1_pair()), ["a", "b"], {})
    assert empty.device == torch.get_default_device()
    assert not empty.requires_grad


def test_gradients_reach_the_blocks():
    """`requires_grad` flags the blocks, and `backward` fills their gradients."""
    scalar = Tensor.from_scalar(2.0)
    scalar.requires_grad = True
    assert scalar.requires_grad
    with torch.enable_grad():
        (scalar * 3).backward()
    assert scalar.data[()].grad.item() == 3.0


# =======================================================
#                        arithmetic
# =======================================================

def test_operators_return_not_implemented_for_other_types():
    """A tensor meets only tensors and Python numbers."""
    tensor = u1_tensor()
    assert (tensor == 1) is False
    with pytest.raises(TypeError):
        tensor + 1
    with pytest.raises(TypeError):
        tensor - "a"
    with pytest.raises(TypeError):
        tensor * "a"
    with pytest.raises(TypeError):
        tensor / "a"
    with pytest.raises(OverflowError):
        tensor * 2**64


def test_scaling_by_numbers():
    """Products and quotients by numbers scale the norm, and a zero quotient raises."""
    tensor = u1_tensor()
    assert (2 * tensor).norm() == pytest.approx(2 * tensor.norm())
    assert (tensor / 4).norm() == pytest.approx(tensor.norm() / 4)
    assert (-tensor + tensor).norm() == 0.0
    with pytest.raises(ZeroDivisionError):
        tensor / 0


def test_tensors_are_unhashable():
    """As the prototype's dataclass with equality, a tensor has no hash."""
    with pytest.raises(TypeError, match="unhashable"):
        hash(u1_tensor())


# =======================================================
#                        structure
# =======================================================

def test_in_place_operations_return_the_tensor_itself():
    """With `in_place`, the tensor is edited and returned; without, a new one is."""
    tensor = u1_tensor()
    indices = tensor.indices
    conjugate = tensor.conj()
    assert conjugate is not tensor and tensor.indices is indices
    assert tensor.conj(in_place=True) is tensor
    assert tensor.indices == conjugate.indices
    assert tensor.permute([1, 0], in_place=True) is tensor
    assert tensor.transpose(in_place=True) is tensor
    assert tensor.indices == conjugate.indices


def test_edits_accept_one_position_or_several():
    """`invert` takes an int or a sequence, and `insert_index` an optional tag."""
    tensor = u1_tensor()
    tensor.invert(0)
    tensor.invert([0])
    assert tensor.indices == u1_pair()
    tensor.insert_index(1, Direction.IN, "t")
    assert tensor.itags == ("_init_", "t", "_init_")
    tensor.squeeze(1)
    assert len(tensor.indices) == 2


def test_random_fill_repeats_with_a_seed():
    """`rand_fill` draws from a generator seeded as the constructor's is."""
    tensor = u1_tensor()
    tensor.rand_fill(seed=5)
    other = u1_tensor(seed=1)
    other.rand_fill(seed=5)
    assert tensor == other
    empty = Tensor(list(u1_pair()), ["a", "b"], {})
    empty.rand_fill()
    assert len(empty.data) == 0


@pytest.mark.parametrize(
    ("args", "error", "message"),
    [
        (([0.5], ["x"]), TypeError, "Index positions \\(axes\\) must be integers"),
        ((object(), ["x"]), TypeError, "first argument must be an integer or sequence"),
        ((object(),), TypeError, "Expected a sequence of strings"),
        (([-1], ["x"]), IndexError, "Index position \\(axis\\) out of range"),
        (([0, 1], ["x"]), ValueError, "Number of axes must match number of new tags"),
    ],
)
def test_retag_refuses_malformed_arguments(args, error, message):
    """Each mode of `retag` checks the types and counts of its arguments."""
    with pytest.raises(error, match=message):
        u1_tensor().retag(*args)


def test_retag_modes():
    """Tags rename by a mapping, at positions, or all at once."""
    tensor = u1_tensor()
    tensor.retag(["a", "b"])
    tensor.retag({"a": "x"})
    tensor.retag(1, "y")
    assert tensor.itags == ("x", "y")


# =======================================================
#               text and access by position
# =======================================================

def test_show_prints_the_selected_blocks(capsys):
    """`show` prints the summary of the blocks at the given positions."""
    tensor = u1_tensor()
    tensor.show(2)
    shown = capsys.readouterr().out
    assert shown.rstrip("\n").splitlines()[-1].lstrip().startswith("2.")
    assert str(tensor) == repr(tensor)


def test_clone_shares_the_index_objects():
    """The indices are immutable, so a clone shares them, even before they are read."""
    tensor = u1_tensor()
    cloned = tensor.clone()
    assert all(a is b for a, b in zip(tensor.indices, cloned.indices, strict=True))


# =======================================================
#                    copies and pickle
# =======================================================

def _pickled(tensor):
    """The tensor after a round trip through pickle."""
    return pickle.loads(pickle.dumps(tensor))


@pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy, _pickled])
@pytest.mark.parametrize("pair", [u1_pair, su2_pair])
def test_tensor_survives_pickle_and_copies(duplicate, pair):
    """A copy is an equal tensor of the same fields, an SU(2) one included."""
    tensor = Tensor.random(list(pair()), itags=["a", "b"], seed=0)
    tensor.label = "T"
    twin = duplicate(tensor)
    assert twin is not tensor
    assert twin == tensor
    assert (twin.itags, twin.label, twin.dtype) == (tensor.itags, tensor.label, tensor.dtype)
    assert (twin.intw is None) == (tensor.intw is None)


def test_scalars_and_empty_tensors_survive_pickle():
    """A tensor without indices or without blocks keeps its label and dtype."""
    scalar = _pickled(Tensor.from_scalar(1 + 2j, dtype=torch.complex128, label="z"))
    assert scalar.item() == 1 + 2j and scalar.label == "z"
    assert scalar.dtype is torch.complex128
    empty = _pickled(Tensor(list(u1_pair()), ["a", "b"], {}, dtype=torch.float32))
    assert len(empty.data) == 0 and empty.dtype is torch.float32


def test_shallow_copies_share_the_blocks_and_not_the_mappings():
    """`copy.copy` shares the storage, and a block stored in the copy stays in it."""
    tensor = Tensor.random(list(su2_pair()), seed=0)
    twin = copy.copy(tensor)
    assert all(a is b for a, b in zip(tensor.indices, twin.indices, strict=True))
    assert twin.data[(1, 1)].data_ptr() == tensor.data[(1, 1)].data_ptr()
    assert twin.intw[(1, 1)].weights.data_ptr() == tensor.intw[(1, 1)].weights.data_ptr()
    del twin.data[(1, 1)]
    assert (1, 1) in tensor.data


def test_deep_copies_own_their_storage_and_share_the_indices():
    """`copy.deepcopy` copies the blocks and the weights, and keeps the immutable indices."""
    tensor = Tensor.random(list(su2_pair()), seed=0)
    twin = copy.deepcopy(tensor)
    assert all(a is b for a, b in zip(tensor.indices, twin.indices, strict=True))
    assert twin.data[(1, 1)].data_ptr() != tensor.data[(1, 1)].data_ptr()
    assert twin.intw[(1, 1)].weights.data_ptr() != tensor.intw[(1, 1)].weights.data_ptr()
    twin.data[(1, 1)].zero_()
    assert tensor.data[(1, 1)].norm() > 0
    pair = copy.deepcopy([tensor, tensor])
    assert pair[0] is pair[1]


def test_deep_copies_follow_torch_on_autograd():
    """A leaf block is copied into a leaf with its gradient, and a computed one raises."""
    leaf = Tensor.from_scalar(2.0)
    leaf.requires_grad = True
    with torch.enable_grad():
        (leaf * 3).backward()
    twin = copy.deepcopy(leaf)
    assert twin.requires_grad and twin.data[()].is_leaf
    assert twin.data[()].grad.item() == 3.0
    with torch.enable_grad():
        computed = leaf * 3
    with pytest.raises(RuntimeError, match="graph leaves"):
        copy.deepcopy(computed)


@pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy, _pickled])
def test_bridge_survives_pickle_and_copies(duplicate):
    """A bridge goes through the edges of its `yuzuha.CGSpec`, which does not pickle."""
    bridge = Tensor.random(list(su2_pair()), seed=0).intw[(1, 1)]
    twin = duplicate(bridge)
    assert twin == bridge
    assert twin.cgspec == bridge.cgspec


def test_blocks_are_reached_by_position():
    """Positions count from one in display order."""
    tensor = u1_tensor()
    assert tensor.sorted_keys == ((0, 0), (1, 1))
    assert tensor.key(2) == (1, 1)
    assert torch.equal(tensor.block(2), tensor.data[(1, 1)])
    with pytest.raises(IndexError, match="Block index 3 out of range"):
        tensor.key(3)
    for position in (0, -1):
        with pytest.raises(IndexError, match=rf"^Block index {position} out of range \[1, 2\]$"):
            tensor.key(position)
        with pytest.raises(IndexError, match=rf"^Block index {position} out of range \[1, 2\]$"):
            tensor.block(position)
    with pytest.raises(ValueError, match="Scalar tensor has no symmetry group"):
        _ = Tensor.from_scalar(1.0).group
