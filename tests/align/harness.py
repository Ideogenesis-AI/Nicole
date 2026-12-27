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

A recipe whose outcome may be an exception, or a plain Python value, is checked
in one step with `assert_same_outcome(recipe)`. A recipe on a value the engine
refuses by its form, where the prototype fails as its arithmetic happens to, is
checked with `assert_refused_alike(recipe)`.

Importing this module skips the importing test module when the compiled
extension is unusable, so no alignment test needs a guard of its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType
from typing import TypeVar
from collections.abc import Callable

import numpy as np
import torch
from hypothesis import reject

import nicole.proto

from ..conftest import require_rust_engine

T = TypeVar("T")

# The two implementations under comparison. The prototype is the reference.
PROTOTYPE: ModuleType = nicole.proto
ENGINE: ModuleType = require_rust_engine()


def on_both(recipe: Callable[[ModuleType], T]) -> tuple[T, T]:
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


@dataclass(frozen=True)
class Raised:
    """An exception that ended a recipe, recorded as the recipe's outcome.

    Attributes
    ----------
    exception:
        The class of the exception.
    message:
        The exception as text, as `str` gives it.
    """

    exception: type[Exception]
    message: str


def outcome_of(call: Callable[[], T]) -> T | Raised:
    """Run a call, and return what it returned or a record of what it raised.

    Parameters
    ----------
    call:
        The computation to run, without arguments.

    Returns
    -------
    Union[T, Raised]
        The value of the call, or a `Raised` record when it raised an `Exception`.
    """
    try:
        return call()
    except Exception as error:  # noqa: BLE001
        return Raised(type(error), str(error))


def assert_same_outcome(recipe: Callable[[ModuleType], object], *, messages: bool = True) -> None:
    """Require one recipe to end the same way on the prototype and on the engine.

    Either both runs return, and the values are equal and of the same type, or
    both raise an exception of the same class.

    Parameters
    ----------
    recipe:
        A function of the implementation, as for `on_both`. An exception it
        raises is part of its outcome.
    messages:
        Whether two exceptions must also read the same. Pass `False` where the
        prototype's message comes from Python itself, such as the text of a
        failed operator, which the engine does not reproduce.

    Raises
    ------
    AssertionError
        When the outcomes differ, giving both.
    """
    prototype = outcome_of(lambda: recipe(PROTOTYPE))
    engine = outcome_of(lambda: recipe(ENGINE))
    report = f"engine {engine!r}, prototype {prototype!r}"

    if isinstance(prototype, Raised) or isinstance(engine, Raised):
        assert isinstance(prototype, Raised) and isinstance(engine, Raised), report
        assert engine.exception is prototype.exception, report
        assert not messages or engine.message == prototype.message, report
        return
    assert type(engine) is type(prototype), report
    assert engine == prototype, report


def assert_refused_alike(recipe: Callable[[ModuleType], object]) -> None:
    """Require the engine to refuse a recipe where the prototype does.

    Where the prototype raises, the engine must raise too, an exception of the
    same class or a `TypeError`, since the engine refuses a value of the wrong
    form before computing on it. Where the prototype returns, the example says
    nothing about the engine, and is rejected.

    Parameters
    ----------
    recipe:
        A function of the implementation, as for `on_both`.

    Raises
    ------
    AssertionError
        When the engine returns, or raises an exception of another class.
    hypothesis.errors.UnsatisfiedAssumption
        When the prototype returns, which makes Hypothesis discard the example.
    """
    prototype = outcome_of(lambda: recipe(PROTOTYPE))
    if not isinstance(prototype, Raised):
        reject()
    engine = outcome_of(lambda: recipe(ENGINE))
    report = f"engine {engine!r}, prototype {prototype!r}"
    assert isinstance(engine, Raised), report
    assert engine.exception in (prototype.exception, TypeError), report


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
