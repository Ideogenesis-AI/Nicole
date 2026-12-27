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


"""Alignment of `serialize` and `deserialize`.

Tensors are the random tensors of the alignment of `Tensor`. The payloads agree entry for
entry, in order, their blocks and weights bit for bit, and a payload of either
implementation restores, in the other, the tensor that implementation would have built.
Malformed payloads are refused alike.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from .harness import ENGINE, PROTOTYPE, assert_bitwise_equal, assert_same_outcome, on_both
from .strategies import seeds
from .test_tensor import DTYPES, assert_same, assert_same_tensor, families, few, random_tensor


def assert_same_payload(prototype: Any, engine: Any) -> None:
    """Require two payloads to agree: of the same types, dict entries in order, and
    tensors bit for bit."""
    assert type(engine) is type(prototype)
    if isinstance(prototype, dict):
        assert list(engine) == list(prototype)
        for key in prototype:
            assert_same_payload(prototype[key], engine[key])
    elif isinstance(prototype, (list, tuple)):
        assert len(engine) == len(prototype)
        for expected, actual in zip(prototype, engine):
            assert_same_payload(expected, actual)
    elif isinstance(prototype, torch.Tensor):
        assert_bitwise_equal(prototype, engine)
    else:
        assert engine == prototype


# =======================================================
#                       round trips
# =======================================================

@few
@given(families(), seeds, st.sampled_from(DTYPES))
def test_payloads_agree(family, seed, dtype):
    """The payloads of the same tensor agree entry for entry."""
    prototype, engine = on_both(
        lambda nicole: nicole.serialize(random_tensor(nicole, family, seed, dtype))
    )
    assert_same_payload(prototype, engine)


@few
@given(families(), seeds, st.sampled_from(DTYPES))
def test_round_trip(family, seed, dtype):
    """A tensor restored from its payload agrees."""
    assert_same(
        lambda nicole: nicole.deserialize(
            nicole.serialize(random_tensor(nicole, family, seed, dtype))
        )
    )


@few
@given(families(), seeds, st.sampled_from(DTYPES))
def test_payloads_load_in_the_other_implementation(family, seed, dtype):
    """Either implementation restores the tensor from a payload of the other."""
    prototype = random_tensor(PROTOTYPE, family, seed, dtype)
    engine = random_tensor(ENGINE, family, seed, dtype)
    assert_same_tensor(prototype, ENGINE.deserialize(PROTOTYPE.serialize(prototype)))
    assert_same_tensor(PROTOTYPE.deserialize(ENGINE.serialize(engine)), engine)


@pytest.mark.filterwarnings("ignore:Casting complex values to real discards the imaginary part")
@few
@given(families(), seeds, st.sampled_from(DTYPES), st.sampled_from(DTYPES))
def test_restoring_converts_to_the_named_dtype(family, seed, dtype, target):
    """A payload whose dtype is edited restores in that dtype alike."""

    def recipe(nicole):
        payload = nicole.serialize(random_tensor(nicole, family, seed, dtype))
        payload["dtype"] = str(target).removeprefix("torch.")
        return nicole.deserialize(payload)

    assert_same(recipe)


@pytest.mark.parametrize("dtype", DTYPES)
def test_scalars(dtype):
    """A scalar has the same payload, and loads in the other implementation."""
    prototype, engine = on_both(
        lambda nicole: nicole.serialize(nicole.Tensor.from_scalar(1.5, dtype=dtype))
    )
    assert_same_payload(prototype, engine)
    assert_same_tensor(PROTOTYPE.deserialize(engine), ENGINE.deserialize(prototype))


# =======================================================
#                         refusals
# =======================================================

def u1_payload(nicole) -> dict[str, Any]:
    """The payload of a small U(1) tensor."""
    index = nicole.Index(nicole.Direction.OUT, nicole.U1Group(), (nicole.Sector(0, 2),))
    tensor = nicole.Tensor.random([index, index.flip()], seed=0, itags=["a", "b"])
    return nicole.serialize(tensor)


def edit_version(version: Any) -> Callable[[dict[str, Any]], None]:
    """An edit setting the version."""
    return lambda payload: payload.update(version=version)


def edit_group(group: dict[str, Any]) -> Callable[[dict[str, Any]], None]:
    """An edit setting the group of the second index."""
    return lambda payload: payload["indices"][1].update(group=group)


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(edit_version(2), id="later version"),
        pytest.param(edit_version("1"), id="version as a string"),
        pytest.param(lambda payload: payload.pop("version"), id="no version"),
        pytest.param(lambda payload: payload.update(dtype="float65"), id="unknown dtype"),
        pytest.param(edit_group({"type": "SO3"}), id="unknown group"),
        pytest.param(edit_group({"type": 3}), id="group type not a string"),
        pytest.param(
            edit_group({"type": "Product", "components": []}), id="product without components"
        ),
        pytest.param(
            edit_group({"type": "Product", "components": [{"type": "SU2"}, {"type": "SU2"}]}),
            id="product of two unitary groups",
        ),
        pytest.param(
            edit_group(
                {"type": "Product", "components": [{"type": "Product", "components": []}]}
            ),
            id="nested product",
        ),
        pytest.param(edit_group({"type": "Z2"}), id="index of another group"),
        pytest.param(lambda payload: payload["data"][0].update(key=(5, 5)), id="unknown key"),
    ],
)
def test_refusals(edit):
    """Each edit of a payload is accepted or refused alike, with the same message."""

    def recipe(nicole):
        payload = u1_payload(nicole)
        edit(payload)
        nicole.deserialize(payload)

    assert_same_outcome(recipe)
