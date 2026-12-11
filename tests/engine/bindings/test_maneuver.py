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


"""Tests for `nicole._engine.maneuver`.

What the functions compute is compared against the prototype in `tests/align/`. These
tests cover what only the bindings decide: the module layout, the storage of the blocks
returned, the group object of an outcome, and the forms of the arguments accepted.
"""

import sys

import pytest
import torch

from ...conftest import require_rust_engine

engine = require_rust_engine()
maneuver_module = sys.modules["nicole._engine.maneuver"]
Direction = engine.Direction
Index = engine.Index
Sector = engine.Sector
Tensor = engine.Tensor

FUNCTIONS = [
    "allclose",
    "conj",
    "permute",
    "transpose",
    "filter_blocks",
    "oplus",
    "diag",
    "inv",
    "merge_axes",
    "capcup",
]


def u1_tensor(seed=0, itags=("i", "j")):
    """A random U(1) tensor of two blocks."""
    group = engine.U1Group()
    sectors = (Sector(0, 1), Sector(1, 2))
    indices = [Index(direction, group, sectors) for direction in (Direction.IN, Direction.OUT)]
    return Tensor.random(indices, seed=seed, itags=list(itags))


def three_index_tensor():
    """A random U(1) tensor of three indices, two of which can be merged."""
    group = engine.U1Group()
    sectors = (Sector(0, 1), Sector(1, 2))
    directions = (Direction.IN, Direction.IN, Direction.OUT)
    indices = [Index(direction, group, sectors) for direction in directions]
    return Tensor.random(indices, seed=3, itags=["i", "j", "k"])


def storages(tensor):
    """The addresses of the storages of the blocks of a tensor."""
    return {block.untyped_storage().data_ptr() for block in tensor.data.values()}


# Module layout


def test_module_is_importable_by_its_path():
    """The submodule is registered under its full name, with every function exported."""
    assert maneuver_module.__name__ == "nicole._engine.maneuver"
    assert maneuver_module.__all__ == FUNCTIONS
    for name in FUNCTIONS:
        assert getattr(engine, name) is getattr(maneuver_module, name)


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


# Storage and group of the outcomes


@pytest.mark.parametrize(
    "function, method",
    [
        (lambda t: engine.permute(t, [1, 0]), lambda t: t.permute([1, 0])),
        (engine.transpose, lambda t: t.transpose()),
        (engine.conj, lambda t: t.conj()),
    ],
    ids=["permute", "transpose", "conj"],
)
def test_functional_forms_copy_the_blocks(function, method):
    """The functions return copies, where the methods return views."""
    tensor = u1_tensor()
    copied, viewed = function(tensor), method(tensor)
    assert copied == viewed
    assert copied.group is tensor.group
    assert storages(copied).isdisjoint(storages(viewed))


def test_outcomes_share_the_group_object_of_their_operands():
    """Every tensor returned carries the very group object of its operand."""
    tensor = u1_tensor()
    group = tensor.group
    other = Tensor.random(
        [Index(d, group, (Sector(0, 1), Sector(2, 1))) for d in (Direction.IN, Direction.OUT)],
        seed=1,
        itags=["i", "j"],
    )
    triple = three_index_tensor()
    merged, isometry = engine.merge_axes(triple, ["i", "j"])
    assert merged.group is triple.group
    assert isometry.group is triple.group
    outcomes = [
        engine.filter_blocks(tensor, 1),
        engine.oplus(tensor, other),
        engine.inv(engine.diag({(0, 0): torch.ones(1)}, tensor.indices[0])),
    ]
    for outcome in outcomes:
        assert outcome.group is group


# Forms of the arguments


def test_allclose_refuses_other_objects():
    """Only two tensors are compared, as in the prototype."""
    with pytest.raises(TypeError, match="allclose requires two Tensor arguments"):
        engine.allclose(u1_tensor(), 1)


def test_allclose_accepts_tolerances():
    """The tolerances are passed by position or by name."""
    tensor = u1_tensor()
    assert engine.allclose(tensor, tensor, 0.0, 0.0)
    assert engine.allclose(tensor, tensor * (1 + 1e-6), rtol=1e-5)
    assert not engine.allclose(tensor, tensor * (1 + 1e-3), rtol=1e-5, atol=0.0)


def test_filter_blocks_accepts_an_id_or_a_sequence():
    """A single block id is the same as a sequence of one."""
    tensor = u1_tensor()
    assert engine.filter_blocks(tensor, 2) == engine.filter_blocks(tensor, [2])
    with pytest.raises(IndexError, match=r"Block index -1 out of range \[1, 2\]"):
        engine.filter_blocks(tensor, -1)


def test_oplus_accepts_one_axis_or_a_sequence():
    """An axis is given by position or by tag, alone or in a sequence."""
    a, b = u1_tensor(0), u1_tensor(1)
    stacked = engine.oplus(a, b, 0)
    assert engine.oplus(a, b, "i") == stacked
    assert engine.oplus(a, b, [0]) == stacked
    assert engine.oplus(a, b, ("i",)) == stacked


def test_oplus_refuses_axes_of_other_forms():
    """A negative position, or an item that is not an axis, is refused."""
    a, b = u1_tensor(0), u1_tensor(1)
    with pytest.raises(ValueError, match=r"Invalid axis -5, must be in range \[0, 2\)"):
        engine.oplus(a, b, -5)
    with pytest.raises(ValueError, match="Invalid axis 1.5"):
        engine.oplus(a, b, [1.5])


def test_diag_checks_the_bond_tags():
    """The tags of the bond are a pair of strings."""
    index = u1_tensor().indices[0]
    with pytest.raises(ValueError, match="itags must be a tuple of two strings"):
        engine.diag({(0, 0): torch.ones(1)}, index, itags=("a",))
    tensor = engine.diag({(0, 0): torch.ones(1)}, index, itags=("a", "b"))
    assert tensor.itags == ("a", "b")


def test_merge_axes_takes_keywords_and_refuses_other_axes():
    """The tag and direction are keyword-only, and an axis is an int or a str."""
    tensor = three_index_tensor()
    merged, _ = engine.merge_axes(tensor, [0, "j"], merged_tag="m", direction=Direction.IN)
    assert merged.itags == ("m", "k")
    assert merged.indices[0].direction == Direction.IN
    with pytest.raises(TypeError):
        engine.merge_axes(tensor, [0, 1], "m")
    with pytest.raises(TypeError, match="Axis must be int or str, got <class 'float'>"):
        engine.merge_axes(tensor, [0, 1.5])


def test_capcup_inverts_a_bond_of_two_tensors_in_place():
    """Both tensors are modified, and keep their Python identity."""
    a, b = u1_tensor(0, ("x", "i")), u1_tensor(1, ("j", "x"))
    a_id, b_id = id(a), id(b)
    assert engine.capcup(a, 0, b, 1) is None
    assert (a.indices[0].direction, b.indices[1].direction) == (Direction.OUT, Direction.IN)
    assert (id(a), id(b)) == (a_id, b_id)


def test_capcup_inverts_a_bond_within_one_tensor():
    """Passing one tensor twice inverts a bond between two of its own axes."""
    tensor = Tensor.random(
        [
            Index(d, engine.U1Group(), (Sector(0, 1), Sector(1, 2)))
            for d in (Direction.IN, Direction.OUT)
        ],
        seed=2,
        itags=["x", "x"],
    )
    engine.capcup(tensor, 0, tensor, 1)
    assert [index.direction for index in tensor.indices] == [Direction.OUT, Direction.IN]


def test_capcup_refuses_negative_axes():
    """A bond axis is a position from the start, and the tensors are left untouched."""
    a, b = u1_tensor(0, ("x", "i")), u1_tensor(1, ("j", "x"))
    before = (a.indices, b.indices)
    with pytest.raises(IndexError, match="Bond axis -1 out of range for tensor A of 2 indices"):
        engine.capcup(a, -1, b, 1)
    assert (a.indices, b.indices) == before


def test_orders_of_the_wrong_form_are_refused():
    """An order that is not a permutation of the axes is refused."""
    with pytest.raises(ValueError, match="Invalid permutation order"):
        engine.permute(u1_tensor(), [0, 0])
    with pytest.raises(OverflowError):
        engine.permute(u1_tensor(), [-1, 0])
