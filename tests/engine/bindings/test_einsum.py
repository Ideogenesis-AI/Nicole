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


"""Tests for `nicole._engine.einsum`: `einsum`.

What the function computes is compared against the prototype in `tests/align/`. These
tests cover what only the bindings decide: the module layout, the operands it takes, the
identity of the objects returned, and the group object of an outcome.
"""

import sys

import pytest
import torch

from ...conftest import require_rust_engine

engine = require_rust_engine()
einsum_module = sys.modules["nicole._engine.einsum"]
einsum = engine.einsum
Direction = engine.Direction
Index = engine.Index
Sector = engine.Sector
Tensor = engine.Tensor


def u1(itags, directions=(Direction.IN, Direction.OUT), dtype=torch.float64):
    """A random U(1) tensor of the given tags and directions, of charges 0 and 1."""
    group = engine.U1Group()
    sectors = (Sector(0, 1), Sector(1, 2))
    indices = [Index(direction, group, sectors) for direction in directions]
    return Tensor.random(indices, dtype=dtype, seed=0, itags=list(itags))


# =======================================================
#                          module
# =======================================================

def test_module_is_importable_by_its_path():
    """The submodule is registered under its full name, and the top-level `einsum` is the
    function, as in the prototype."""
    assert einsum_module.__name__ == "nicole._engine.einsum"
    assert einsum_module.__all__ == ["einsum"]
    assert einsum is einsum_module.einsum


def test_module_has_the_names_the_prototype_imports():
    """The names the prototype's module imports are its attributes, unexported."""
    assert einsum_module.contract is engine.contract
    assert einsum_module.trace is engine.trace
    assert einsum_module.Tensor is Tensor


# =======================================================
#                  forms of the arguments
# =======================================================

def test_operands_must_be_tensors():
    """An operand other than a tensor is refused, naming its type."""
    with pytest.raises(TypeError, match="einsum operands must be tensors, got int"):
        einsum("ij->ij", 1)


# =======================================================
#                         outcomes
# =======================================================

def test_unchanged_operands_are_returned_themselves():
    """An equation that leaves its operand as it is returns the same object."""
    tensor = u1("ij")
    assert einsum("ij->ij", tensor) is tensor
    assert einsum("ij->", tensor) is tensor
    assert einsum("ij->ji", tensor) is not tensor


def test_outcomes_inherit_the_group_object():
    """The outcome carries the group object of the first operand."""
    a, b = u1("ij"), u1("jk", dtype=torch.float32)
    product = einsum("ij,jk->ik", a, b)
    assert product.group is a.group
    assert product.dtype == torch.float64
    assert einsum("ij->ji", b).group is b.group
