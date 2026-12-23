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


"""Tests for `nicole._engine.contract`: `contract` and `trace`.

What the functions compute is compared against the prototype in `tests/align/`. These
tests cover what only the bindings decide: the module layout, the forms the arguments
take, the identity of the objects returned, and the group object of an outcome.
"""

import sys

import pytest

from ...conftest import require_rust_engine

engine = require_rust_engine()
contract_module = sys.modules["nicole._engine.contract"]
contract = engine.contract
trace = engine.trace
Direction = engine.Direction
Index = engine.Index
Sector = engine.Sector
Tensor = engine.Tensor


def u1(itags, directions=(Direction.IN, Direction.OUT), group=None):
    """A random U(1) tensor of the given tags and directions, of charges 0 and 1."""
    group = group or engine.U1Group()
    sectors = (Sector(0, 1), Sector(1, 2))
    indices = [Index(direction, group, sectors) for direction in directions]
    return Tensor.random(indices, seed=0, itags=list(itags))


# =======================================================
#                          module
# =======================================================

def test_module_is_importable_by_its_path():
    """The submodule is registered under its full name, and the top-level `contract` is
    the function, as in the prototype."""
    assert contract_module.__name__ == "nicole._engine.contract"
    assert contract_module.__all__ == ["contract", "trace"]
    assert contract is contract_module.contract
    assert trace is contract_module.trace


def test_module_has_the_names_the_prototype_imports():
    """The names the prototype's module imports are its attributes, unexported."""
    delegate = engine.symmetry.delegate
    assert contract_module.BlockKey is engine.blocks.BlockKey
    assert contract_module.BlockSchema is engine.blocks.BlockSchema
    assert contract_module.Index is Index
    assert contract_module.Bridge is delegate.Bridge
    assert contract_module.compute_xsymbol is delegate.compute_xsymbol
    assert contract_module.compute_rsymbol is delegate.compute_rsymbol
    assert contract_module.Tensor is Tensor
    assert contract_module.Charge is engine.Charge
    assert contract_module.Direction is Direction


def test_parameters_are_named_as_in_the_prototype():
    """The tensors are passed by the names of the prototype."""
    a, b = u1("ij"), u1("jk")
    assert contract(A=a, B=b).itags == ("i", "k")
    assert trace(T=u1("ii")).is_scalar()


# =======================================================
#                     contraction axes
# =======================================================

def test_axes_take_a_pair_or_a_pair_of_sequences():
    """A single pair of axes, and a pair of lists or tuples of them, select the same pairs."""
    a, b = u1("ij"), u1("jk")
    expected = contract(a, b)
    for axes in [(1, 0), ([1], [0]), ((1,), (0,)), [[1], [0]]]:
        assert contract(a, b, axes=axes) == expected


def test_axes_of_the_wrong_form_are_refused():
    """Axes that are not two items, or not integers, are refused."""
    a, b = u1("ij"), u1("jk")
    with pytest.raises(ValueError, match="axes must be a tuple of length 2, got length 1"):
        contract(a, b, axes=(1,))
    with pytest.raises(TypeError):
        contract(a, b, axes=("j", "j"))
    with pytest.raises(TypeError):
        contract(a, b, axes=1)


def test_negative_axes_are_out_of_range():
    """A negative axis is out of range of its tensor, as the prototype reports it."""
    a, b = u1("ij"), u1("jk")
    with pytest.raises(ValueError, match=r"Index position \(axis\) -1 out of range for tensor A"):
        contract(a, b, axes=(-1, 0))
    with pytest.raises(ValueError, match=r"Index position \(axis\) -2 out of range for tensor B"):
        contract(a, b, axes=([1], [-2]))


def test_exclusions_take_two_iterables():
    """Each side of `excl` is any iterable of axes; one out of range is refused."""
    a = u1("ij")
    b = u1("jk")
    expected = contract(a, b)
    assert contract(a, b, excl=([0], ())) == expected
    assert contract(a, b, excl=({0}, iter([1]))) == expected
    with pytest.raises(ValueError, match="excl must be a tuple of two sequences, got length 3"):
        contract(a, b, excl=((), (), ()))
    with pytest.raises(IndexError, match="Exclusion axis -1 out of range for tensor A"):
        contract(a, b, excl=([-1], ()))
    with pytest.raises(IndexError, match="Exclusion axis 2 out of range for tensor B"):
        contract(a, b, excl=((), [2]))


def test_permutation_orders_the_outcome():
    """`perm` reorders the outcome, as `Tensor.permute` does."""
    a, b = u1("ij"), u1("jk")
    assert contract(a, b, perm=[1, 0]) == contract(a, b).permute([1, 0])
    with pytest.raises(OverflowError):
        contract(a, b, perm=[-1, 0])


# =======================================================
#                        trace axes
# =======================================================

def test_trace_axes_take_a_pair_or_a_sequence_of_pairs():
    """A single pair, and a sequence of pairs as tuples or lists, trace alike."""
    tensor = u1("ii")
    expected = trace(tensor)
    for axes in [(0, 1), [(0, 1)], [[0, 1]], ((0, 1),)]:
        assert trace(tensor, axes=axes) == expected


def test_trace_pairs_of_the_wrong_form_are_refused():
    """A pair of other than two axes, or a negative axis, is refused."""
    tensor = u1("ii")
    with pytest.raises(ValueError, match="Trace pairs must hold two axes, got 3"):
        trace(tensor, axes=[(0, 1, 2)])
    with pytest.raises(IndexError, match=r"Trace axes \(0, -1\) out of range for a tensor of 2"):
        trace(tensor, axes=(0, -1))
    with pytest.raises(TypeError):
        trace(tensor, axes=[0, 1])


def test_trace_exclusions_take_axes_and_tags():
    """An axis, a tag, or an iterable of them excludes; anything else is refused."""
    group = engine.U1Group()
    index = Index(Direction.OUT, group, (Sector(0, 1), Sector(1, 1)))
    indices = [index, index.flip(), index, index.flip()]
    tensor = Tensor.random(indices, seed=0, itags=["i", "i", "j", "j"])
    expected = trace(tensor, axes=(2, 3))
    for excl in [0, "i", [0], ("i", 1), iter(["i"])]:
        assert trace(tensor, excl=excl) == expected
    with pytest.raises(IndexError, match="Exclusion axis -1 out of range"):
        trace(tensor, excl=-1)
    with pytest.raises(TypeError, match="Exclusions must be axes or tags, got float"):
        trace(tensor, excl=[0.5])


# =======================================================
#                         outcomes
# =======================================================

def test_trace_without_pairs_returns_the_tensor_itself():
    """No pairs to trace leave the tensor as it is, the same object."""
    tensor = u1("ij")
    assert trace(tensor, axes=[]) is tensor


def test_outcomes_inherit_the_group_object():
    """The outcome carries the group object of the first operand that has one."""
    group = engine.U1Group()
    a = u1("ij", group=group)
    b = u1("kl", group=engine.U1Group())
    outer = contract(a, b, axes=([], []))
    assert outer.group is group
    assert all(index.group is group for index in outer.indices)

    scalar = Tensor.from_scalar(2.0)
    scaled = contract(scalar, b, axes=([], []))
    assert scaled.group is b.group
    assert contract(a, a.conj()).is_scalar()
