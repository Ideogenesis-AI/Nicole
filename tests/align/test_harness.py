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


"""Tests for the alignment harness."""

import re
import struct

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.errors import Unsatisfiable

import nicole
import nicole.proto

from .harness import (
    ENGINE,
    PROTOTYPE,
    Raised,
    assert_bitwise_equal,
    assert_refused_alike,
    assert_same_outcome,
    on_both,
    outcome_of,
)

DTYPES = [torch.float32, torch.float64, torch.complex64, torch.complex128]

# A second NaN, differing from the default one in its payload bits.
OTHER_NAN = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]


def sample(dtype: torch.dtype) -> torch.Tensor:
    """Build a small tensor with distinct, nonzero entries."""
    values = torch.arange(1, 13, dtype=torch.float64).reshape(3, 4) / 7
    if dtype.is_complex:
        values = torch.complex(values, values.flip(0))
    return values.to(dtype)


# =======================================================
#                 the two implementations
# =======================================================

def test_prototype_is_the_python_package():
    """The reference implementation is `nicole.proto`."""
    assert PROTOTYPE is nicole.proto


def test_engine_is_the_compiled_extension():
    """The implementation under test is `nicole._engine`."""
    assert ENGINE.__name__ == "nicole._engine"
    assert ENGINE is not PROTOTYPE


def test_implementations_do_not_depend_on_the_active_engine():
    """The suite compares the same two modules whichever engine the session runs on."""
    assert nicole.get_engine() in ("python", "rust")
    assert PROTOTYPE.__name__ == "nicole.proto"


# =======================================================
#                         on_both
# =======================================================

def test_on_both_returns_the_prototype_value_then_the_engine_value():
    """The pair is ordered as reference first, engine second."""
    assert on_both(lambda implementation: implementation.__name__) == (
        "nicole.proto",
        "nicole._engine",
    )


def test_on_both_runs_the_recipe_once_per_implementation():
    """The recipe sees each implementation exactly once, prototype first."""
    seen = []
    on_both(seen.append)
    assert seen == [PROTOTYPE, ENGINE]


def test_on_both_propagates_a_failing_recipe_from_the_prototype():
    """A recipe that fails on the reference never reaches the engine."""
    seen = []

    def recipe(implementation):
        seen.append(implementation)
        raise ValueError("broken recipe")

    with pytest.raises(ValueError, match="broken recipe"):
        on_both(recipe)
    assert seen == [PROTOTYPE]


# =======================================================
#                        outcome_of
# =======================================================

def test_outcome_of_a_returning_call_is_its_value():
    """A call that returns yields its value, unwrapped."""
    assert outcome_of(lambda: (1, 2)) == (1, 2)


def test_outcome_of_a_raising_call_records_the_exception():
    """A call that raises yields the class and the text of the exception."""
    assert outcome_of(lambda: int("x")) == Raised(
        ValueError, "invalid literal for int() with base 10: 'x'"
    )


def test_outcome_of_lets_non_exceptions_through():
    """Interrupts and exits are not outcomes, and pass on."""

    def interrupt():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        outcome_of(interrupt)


# =======================================================
#                   assert_same_outcome
# =======================================================

def by_implementation(prototype, engine):
    """A recipe that ends as `prototype` on the reference, and as `engine` on the engine.

    Each argument is a value to return, or an exception to raise.
    """

    def recipe(implementation):
        outcome = prototype if implementation is PROTOTYPE else engine
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return recipe


def test_equal_values_are_the_same_outcome():
    """Two equal values of one type pass."""
    assert_same_outcome(by_implementation((0, 2), (0, 2)))


def test_same_exceptions_are_the_same_outcome():
    """Two exceptions of one class and text pass."""
    assert_same_outcome(by_implementation(ValueError("bad"), ValueError("bad")))


def test_messages_can_be_left_out_of_the_comparison():
    """With `messages=False`, the class of the exceptions is enough."""
    assert_same_outcome(by_implementation(TypeError("a"), TypeError("b")), messages=False)


@pytest.mark.parametrize(
    "prototype, engine, report",
    [
        ((0, 2), (0, 4), "engine (0, 4), prototype (0, 2)"),
        (1, True, "engine True, prototype 1"),
        (ValueError("bad"), TypeError("bad"), "TypeError"),
        (ValueError("bad"), ValueError("worse"), "worse"),
        (ValueError("bad"), 1, "engine 1"),
        (1, ValueError("bad"), "prototype 1"),
    ],
)
def test_different_outcomes_are_reported(prototype, engine, report):
    """Values that differ in value or type, and exceptions that differ, fail with both."""
    with pytest.raises(AssertionError, match=re.escape(report)):
        assert_same_outcome(by_implementation(prototype, engine))


def test_a_value_against_an_exception_fails_without_messages():
    """Leaving messages out does not let an exception pass for a value."""
    with pytest.raises(AssertionError):
        assert_same_outcome(by_implementation(TypeError("a"), None), messages=False)


# =======================================================
#                   assert_refused_alike
# =======================================================

@pytest.mark.parametrize(
    "prototype, engine",
    [
        (IndexError("empty"), IndexError("other")),
        (IndexError("empty"), TypeError("U1 charge must be an int")),
        (TypeError("a"), TypeError("b")),
    ],
)
def test_refusals_of_the_same_class_or_by_form_pass(prototype, engine):
    """The engine may refuse with the prototype's class, or with a `TypeError`."""
    assert_refused_alike(by_implementation(prototype, engine))


@pytest.mark.parametrize(
    "prototype, engine, report",
    [
        (IndexError("empty"), 0, "engine 0"),
        (TypeError("a"), ValueError("b"), "ValueError"),
    ],
)
def test_other_engine_outcomes_are_reported(prototype, engine, report):
    """An engine that returns, or raises another class, fails with both outcomes."""
    with pytest.raises(AssertionError, match=re.escape(report)):
        assert_refused_alike(by_implementation(prototype, engine))


def test_a_returning_prototype_rejects_the_example():
    """Where the prototype computes a value, the example is discarded, unrun on the engine."""
    calls = []

    def recipe(implementation):
        calls.append(implementation)
        return 1

    @settings(max_examples=5, database=None)
    @given(st.none())
    def every_example_rejected(_):
        assert_refused_alike(recipe)

    with pytest.raises(Unsatisfiable):
        every_example_rejected()
    assert calls and all(implementation is PROTOTYPE for implementation in calls)


# =======================================================
#                   assert_bitwise_equal
# =======================================================

# accepted pairs

@pytest.mark.parametrize("dtype", DTYPES)
def test_identical_tensors_are_equal(dtype):
    """A tensor equals an independent copy of itself."""
    tensor = sample(dtype)
    assert_bitwise_equal(tensor, tensor.clone())


def test_layout_does_not_matter():
    """Only the values count, not the strides they are stored with."""
    tensor = sample(torch.float64)
    transposed = tensor.t().contiguous().t()
    assert not transposed.is_contiguous()
    assert_bitwise_equal(tensor, transposed)


def test_lazy_conjugation_is_resolved():
    """A lazily conjugated tensor equals its materialized value."""
    tensor = sample(torch.complex128)
    assert tensor.conj().is_conj()
    assert_bitwise_equal(tensor.conj().resolve_conj(), tensor.conj())


def test_gradient_tracking_does_not_matter():
    """Values are compared; the autograd graph is not."""
    tensor = sample(torch.float64)
    assert_bitwise_equal(tensor, tensor.clone().requires_grad_())


def test_empty_tensors_are_equal():
    """Tensors without elements are equal when shape and dtype agree."""
    assert_bitwise_equal(torch.empty(0, 3), torch.empty(0, 3))


def test_scalar_tensors_are_compared():
    """Zero-dimensional tensors are handled like any other."""
    assert_bitwise_equal(torch.tensor(1.5), torch.tensor(1.5))
    with pytest.raises(AssertionError, match=r"first at \(\)"):
        assert_bitwise_equal(torch.tensor(1.5), torch.tensor(2.5))


def test_matching_nans_are_equal():
    """A NaN equals a NaN of the same bit pattern, unlike under `torch.equal`."""
    tensor = torch.tensor([1.0, float("nan")], dtype=torch.float64)
    assert not torch.equal(tensor, tensor.clone())
    assert_bitwise_equal(tensor, tensor.clone())


# rejected pairs

def test_dtype_mismatch_is_reported():
    """Equal values in different precisions are not equal."""
    tensor = torch.ones(2, dtype=torch.float64)
    with pytest.raises(AssertionError, match="dtype: torch.float32 != torch.float64"):
        assert_bitwise_equal(tensor, tensor.to(torch.float32))


def test_shape_mismatch_is_reported():
    """The same elements in another shape are not equal."""
    tensor = sample(torch.float64)
    with pytest.raises(AssertionError, match=r"shape: \(4, 3\) != \(3, 4\)"):
        assert_bitwise_equal(tensor, tensor.reshape(4, 3))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a second device")
def test_device_mismatch_is_reported():
    """The same values on another device are not equal."""
    tensor = sample(torch.float32)
    with pytest.raises(AssertionError, match="device: mps:0 != cpu"):
        assert_bitwise_equal(tensor, tensor.to("mps"))


@pytest.mark.parametrize("value", [1.5, [1.5], None])
def test_non_tensor_values_are_reported(value):
    """Anything that is not a dense tensor is refused, on either side."""
    tensor = torch.tensor(1.5)
    with pytest.raises(AssertionError, match="engine value is"):
        assert_bitwise_equal(tensor, value)
    with pytest.raises(AssertionError, match="prototype value is"):
        assert_bitwise_equal(value, tensor)


@pytest.mark.parametrize("dtype", DTYPES)
def test_smallest_possible_difference_is_reported(dtype):
    """A difference of one unit in the last place is enough."""
    tensor = sample(dtype)
    changed = tensor.clone()
    real = torch.view_as_real(changed) if dtype.is_complex else changed
    real.view(-1)[5] = torch.nextafter(real.view(-1)[5], torch.tensor(float("inf")).to(real.dtype))

    assert torch.allclose(tensor, changed)
    with pytest.raises(AssertionError, match="1 of 12 elements differ"):
        assert_bitwise_equal(tensor, changed)


def test_sign_of_zero_is_reported():
    """`0.0` and `-0.0` are different, unlike under `torch.equal`."""
    positive = torch.tensor([0.0, 1.0])
    negative = torch.tensor([-0.0, 1.0])
    assert torch.equal(positive, negative)
    with pytest.raises(AssertionError, match="1 of 2 elements differ"):
        assert_bitwise_equal(positive, negative)


def test_nan_payload_is_reported():
    """Two NaNs with different bit patterns are different."""
    default = torch.tensor([float("nan")], dtype=torch.float64)
    other = torch.tensor([OTHER_NAN], dtype=torch.float64)
    assert bool(other.isnan())
    with pytest.raises(AssertionError, match="1 of 1 elements differ"):
        assert_bitwise_equal(default, other)


def test_report_locates_the_first_difference():
    """The message gives the count, the position, and both values."""
    tensor = sample(torch.float64)
    changed = tensor.clone()
    changed[1, 2] = -1.0
    changed[2, 3] = -2.0

    with pytest.raises(AssertionError) as excinfo:
        assert_bitwise_equal(tensor, changed)

    message = str(excinfo.value)
    assert "2 of 12 elements differ" in message
    assert "first at (1, 2)" in message
    assert "engine -1.0" in message
    assert f"prototype {tensor[1, 2].item()!r}" in message
