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


"""Shared machinery of the alignment suite.

An alignment test has one shape: write the computation once, as a function of
the implementation to use, run it on both, and require identical output.

    def recipe(nicole):
        return nicole.some_operation(...)

    prototype, engine = on_both(recipe)
    assert_bitwise_equal(prototype, engine)

Importing this module skips the importing test module when the compiled
extension is unusable, so no alignment test needs a guard of its own.
"""

from __future__ import annotations

from types import ModuleType
from typing import Callable, Tuple, TypeVar

import numpy as np
import torch

import nicole.proto

from ..conftest import require_rust_engine

T = TypeVar("T")

# The two implementations under comparison. The prototype is the reference.
PROTOTYPE: ModuleType = nicole.proto
ENGINE: ModuleType = require_rust_engine()


def on_both(recipe: Callable[[ModuleType], T]) -> Tuple[T, T]:
    """Run one recipe against the prototype and against the engine.

    Parameters
    ----------
    recipe:
        A function that takes an implementation of the Nicole API as its only
        argument and performs the computation under test with it. It must reach
        Nicole through that argument alone, so both runs differ in nothing but
        the implementation.

    Returns
    -------
    Tuple[T, T]
        What the recipe returned on the prototype, then on the engine.
    """
    # The prototype runs first, so a recipe that is wrong in itself fails on
    # the reference implementation, where the traceback is plain Python.
    return recipe(PROTOTYPE), recipe(ENGINE)


def assert_bitwise_equal(prototype: torch.Tensor, engine: torch.Tensor) -> None:
    """Require two dense tensors to be the same, bit for bit.

    The comparison is stricter than `torch.equal`: it also requires the same
    dtype, shape, and device, tells `0.0` from `-0.0`, and accepts a NaN only
    against a NaN of the same bit pattern. Both implementations run the same
    kernels in the same order, so nothing less is expected of them.

    Parameters
    ----------
    prototype:
        Tensor computed by the prototype, the reference value.
    engine:
        Tensor computed by the engine.

    Raises
    ------
    AssertionError
        When the tensors differ, naming the first property that does.
    """
    assert isinstance(prototype, torch.Tensor), f"prototype value is {type(prototype).__name__}"
    assert isinstance(engine, torch.Tensor), f"engine value is {type(engine).__name__}"
    assert engine.dtype == prototype.dtype, f"dtype: {engine.dtype} != {prototype.dtype}"
    assert engine.shape == prototype.shape, (
        f"shape: {tuple(engine.shape)} != {tuple(prototype.shape)}"
    )
    assert engine.device == prototype.device, f"device: {engine.device} != {prototype.device}"

    expected = _raw_elements(prototype)
    actual = _raw_elements(engine)
    differing = np.flatnonzero((expected != actual).any(axis=1))
    if differing.size == 0:
        return

    # Report the first differing element by its position in the tensor.
    flat = int(differing[0])
    position = tuple(int(i) for i in np.unravel_index(flat, tuple(prototype.shape)))
    raise AssertionError(
        f"{differing.size} of {expected.shape[0]} elements differ; first at {position}: "
        f"engine {engine.detach().cpu()[position].item()!r} != "
        f"prototype {prototype.detach().cpu()[position].item()!r}"
    )


def _raw_elements(tensor: torch.Tensor) -> np.ndarray:
    """View a tensor as one row of bytes per element, in row-major order."""
    # `resolve_conj` and `contiguous` materialize lazy conjugation and strides,
    # so the bytes are those of the values the tensor denotes.
    array = tensor.detach().resolve_conj().cpu().contiguous().numpy()
    return (
        np.ascontiguousarray(array).reshape(-1).view(np.uint8).reshape(array.size, array.itemsize)
    )
