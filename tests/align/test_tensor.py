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


"""Alignment of `Tensor`.

Tensors are drawn as random tensors of a few small indices of one group, which both
implementations sample from the same seed, so every comparison is bit for bit: the
blocks, the weights of the intertwiners, the norm, and the text of `str`, which also
holds the formatting of numbers to that of Python.

The sum of two tensors visits the keys in an order of its own on each side, a set's
on the prototype and the order of the operands on the engine, so sums are compared
key by key. Their norms accumulate the blocks in those orders, so they agree to within
rounding, and the text that shows them is compared without its norm. Every other
operation keeps the order of its keys alike.
"""

from __future__ import annotations

import contextlib
import copy
import io
import math
import pickle
import re
from collections.abc import Callable
from types import ModuleType
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from .harness import assert_bitwise_equal, assert_same_outcome, on_both
from .strategies import IndexSpec, Spec, build_index, directions, seeds, specs
from .test_delegate import describe as describe_bridge

# A generic example builds its bridges through yuzuha, and the first use of a symbol
# computes it, so the time an example takes says nothing about either implementation.
few = settings(max_examples=25, deadline=None)

# The norm the text of a tensor shows.
NORM = re.compile(r"@ norm = \S+")

# The dtypes of random tensors: real and complex, in both precisions.
DTYPES = (torch.float64, torch.float32, torch.complex128, torch.complex64)

# The dtypes torch promotes between, for scalars of each.
PROMOTED = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128,
)


# =======================================================
#                         tensors
# =======================================================

def small_charges(spec: Spec) -> st.SearchStrategy:
    """Valid charges of a spec, few enough that random indices share many."""
    elementary = {
        "U1Group": st.integers(-2, 2),
        "Z2Group": st.sampled_from([0, 1]),
        "SU2Group": st.integers(0, 3),
    }
    if isinstance(spec, str):
        return elementary[spec]
    return st.tuples(*(elementary[name] for name in spec))


@st.composite
def small_index(draw: Callable, group: Spec) -> IndexSpec:
    """An index of one to three distinct small charges, each of dimension one or two."""
    sectors = draw(
        st.lists(
            st.tuples(small_charges(group), st.integers(1, 2)),
            min_size=1,
            max_size=3,
            unique_by=lambda sector: sector[0],
        )
    )
    return group, draw(directions), tuple(sectors)


def neutral(spec: Spec) -> Any:
    """The neutral charge of the group of a spec."""
    return 0 if isinstance(spec, str) else (0,) * len(spec)


@st.composite
def families(draw: Callable, min_size: int = 2, max_size: int = 3) -> list[IndexSpec]:
    """Indices of one group, as many as drawn between the bounds, that admit blocks.

    The second index carries the charges of the first, of dimensions of its own, in the
    opposite direction, and the third the neutral charge with others, so the charges of
    the first and the second, with the neutral one, are conserved. The indices come in
    a drawn order.
    """
    group = draw(specs)
    size = draw(st.integers(min_size, max_size))
    first = draw(small_index(group))
    family = [first][:size]
    if size >= 2:
        sectors = tuple((charge, draw(st.integers(1, 2))) for charge, _ in first[2])
        family.append((group, -first[1], sectors))
    if size >= 3:
        extra = draw(small_index(group))
        sectors = ((neutral(group), 1),) + tuple(
            sector for sector in extra[2] if sector[0] != neutral(group)
        )
        family.append((group, extra[1], sectors))
    return draw(st.permutations(family))


def random_tensor(
    nicole: ModuleType, family: list[IndexSpec], seed: int, dtype: torch.dtype = torch.float64
) -> Any:
    """The random tensor of a family, tagged by position."""
    indices = [build_index(nicole, spec) for spec in family]
    itags = [f"t{axis}" for axis in range(len(indices))]
    return nicole.Tensor.random(indices, dtype=dtype, seed=seed, itags=itags)


def describe(tensor: Any) -> tuple:
    """What a tensor exposes besides its blocks, as plain values comparable across
    implementations."""
    indices = tuple(
        (
            index.group.name,
            int(index.direction),
            tuple((sector.charge, sector.dim) for sector in index.sectors),
        )
        for index in tensor.indices
    )
    return (
        indices,
        tuple(tensor.itags),
        tensor.dtype,
        tensor.label,
        tensor.device,
        tensor.requires_grad,
        tensor.intw is None,
    )


def assert_same_tensor(prototype: Any, engine: Any, ordered: bool = True) -> None:
    """Require two tensors to be the same: their structure, their keys, in order unless
    `ordered` is false, their blocks and weights bit for bit, and their text.

    Where the keys may come in another order, the norms are required to agree to within
    rounding, and the texts apart from the norms they show.
    """
    assert describe(engine) == describe(prototype)
    if ordered:
        assert list(engine.data) == list(prototype.data)
    else:
        assert set(engine.data) == set(prototype.data)
    for key, block in prototype.data.items():
        assert_bitwise_equal(block, engine.data[key])
    if prototype.intw is not None:
        assert set(engine.intw) == set(prototype.intw)
        for key, bridge in prototype.intw.items():
            assert describe_bridge(engine.intw[key]) == describe_bridge(bridge)
            assert_bitwise_equal(bridge.weights, engine.intw[key].weights)
    if ordered:
        assert str(engine) == str(prototype)
        return
    tolerance = 16 * torch.finfo(prototype.dtype).eps
    assert math.isclose(engine.norm(), prototype.norm(), rel_tol=tolerance, abs_tol=tolerance)
    assert NORM.sub("", str(engine)) == NORM.sub("", str(prototype))


def assert_same(recipe: Callable[[ModuleType], Any], ordered: bool = True) -> None:
    """Require a recipe of a tensor to give the same tensor on both implementations."""
    prototype, engine = on_both(recipe)
    assert_same_tensor(prototype, engine, ordered)


# =======================================================
#                       construction
# =======================================================

@few
@given(families(min_size=0), seeds, st.sampled_from(DTYPES))
def test_random(family, seed, dtype):
    """A random tensor of a seed agrees, blocks, intertwiners, and text."""
    if len(family) == 1:
        family = family * 2
    assert_same(lambda nicole: random_tensor(nicole, family, seed, dtype))


@few
@given(families(), st.sampled_from(DTYPES))
def test_zeros(family, dtype):
    """A tensor of zeros agrees, sectors pruned alike."""

    def recipe(nicole):
        return nicole.Tensor.zeros([build_index(nicole, spec) for spec in family], dtype=dtype)

    assert_same(recipe)


@few
@given(families(), seeds, seeds, st.sampled_from(DTYPES))
def test_rand_fill(family, seed, fill, dtype):
    """Refilling a tensor from a seed agrees."""

    def recipe(nicole):
        tensor = random_tensor(nicole, family, seed, dtype)
        tensor.rand_fill(seed=fill)
        return tensor

    assert_same(recipe)


@pytest.mark.parametrize(
    ("value", "dtype"),
    [
        (3, torch.int64),
        (-2, torch.int32),
        (True, torch.bool),
        (2.5, torch.float64),
        (2.5, torch.float32),
        (1 + 2j, torch.complex128),
        (0.25, torch.complex64),
        (7, torch.float64),
    ],
)
def test_from_scalar(value, dtype):
    """A scalar agrees, its value and type included.

    The text of a boolean scalar is left out: the prototype computes the norm of every
    tensor it prints, which torch refuses for booleans.
    """
    if dtype is not torch.bool:
        assert_same(lambda nicole: nicole.Tensor.from_scalar(value, dtype=dtype))
    assert_same_outcome(lambda nicole: nicole.Tensor.from_scalar(value, dtype=dtype).item())


def test_from_scalar_refuses_a_complex_value_of_a_real_dtype():
    """A complex value of a real dtype is a `TypeError` on both."""
    assert_same_outcome(lambda nicole: nicole.Tensor.from_scalar(1j), messages=False)


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda n, i: n.Tensor([i], ["a"], {}), id="one index"),
        pytest.param(lambda n, i: n.Tensor([i, i.flip()], ["a"], {}), id="tags"),
        pytest.param(
            lambda n, i: n.Tensor([i, n.Index(n.Direction.IN, n.Z2Group())], ["a", "b"], {}),
            id="groups",
        ),
        pytest.param(lambda n, i: n.Tensor([], [], {(0,): torch.tensor(1.0)}), id="scalar key"),
        pytest.param(
            lambda n, i: n.Tensor([], [], {(): torch.tensor(1.0), (1,): torch.tensor(2.0)}),
            id="scalar blocks",
        ),
        pytest.param(
            lambda n, i: n.Tensor([i, i.flip()], ["a", "b"], {(0, 0): torch.zeros(3, 2)}),
            id="shape",
        ),
        pytest.param(
            lambda n, i: n.Tensor([i, i], ["a", "b"], {(1, 1): torch.zeros(1, 1)}),
            id="conservation",
        ),
    ],
)
def test_construction_refusals(build):
    """A tensor of inconsistent fields is refused alike, message included."""

    def recipe(nicole):
        index = nicole.Index(
            nicole.Direction.OUT, nicole.U1Group(), (nicole.Sector(0, 2), nicole.Sector(1, 1))
        )
        build(nicole, index)

    assert_same_outcome(recipe)


@pytest.mark.parametrize("left", PROMOTED, ids=str)
def test_sum_promotes_as_torch(left):
    """The sum of two scalars takes the dtype torch promotes theirs to, with the value."""
    for right in PROMOTED:

        def recipe(nicole):
            total = nicole.Tensor.from_scalar(1, dtype=left) + nicole.Tensor.from_scalar(
                1, dtype=right  # noqa: B023
            )
            return total.dtype, total.item()

        # `assert_same_outcome` invokes `recipe` synchronously inside this iteration.
        assert_same_outcome(recipe)


# =======================================================
#                    copies and pickle
# =======================================================

def pickled(tensor: Any) -> Any:
    """The tensor after a round trip through pickle."""
    return pickle.loads(pickle.dumps(tensor))


@few
@given(families(min_size=0), seeds, st.sampled_from([copy.copy, copy.deepcopy, pickled]))
def test_copies(family, seed, duplicate):
    """A shallow copy, a deep copy, and a round trip through pickle agree, generic
    tensors included."""
    if len(family) == 1:
        family = family * 2
    assert_same(lambda nicole: duplicate(random_tensor(nicole, family, seed)))


def test_copies_share_storage_alike():
    """A shallow copy shares the blocks and the weights in dicts of its own, and a deep
    copy owns them."""

    def recipe(nicole):
        index = nicole.Index(
            nicole.Direction.OUT, nicole.SU2Group(), (nicole.Sector(0, 1), nicole.Sector(1, 2))
        )
        tensor = nicole.Tensor.random([index, index.flip()], seed=0)
        key = (1, 1)
        shared = tuple(
            (
                twin.data[key].data_ptr() == tensor.data[key].data_ptr(),
                twin.intw[key].weights.data_ptr() == tensor.intw[key].weights.data_ptr(),
            )
            for twin in (copy.copy(tensor), copy.deepcopy(tensor))
        )
        shallow = copy.copy(tensor)
        del shallow.data[key]
        del shallow.intw[key]
        return shared, key in tensor.data, key in tensor.intw

    assert_same_outcome(recipe)


def test_deep_copies_follow_torch_on_autograd():
    """A block that tracks gradients is copied into a leaf with its gradient, and one
    computed from others is refused, message included."""

    def leaf(nicole):
        scalar = nicole.Tensor.from_scalar(2.0)
        scalar.requires_grad = True
        with torch.enable_grad():
            (scalar * 3).backward()
        block = copy.deepcopy(scalar).data[()]
        return block.requires_grad, block.is_leaf, block.grad.item()

    def computed(nicole):
        scalar = nicole.Tensor.from_scalar(2.0)
        scalar.requires_grad = True
        with torch.enable_grad():
            copy.deepcopy(scalar * 3)

    assert_same_outcome(leaf)
    assert_same_outcome(computed)


# =======================================================
#                     norm and display
# =======================================================

@few
@given(families(), seeds, st.sampled_from(DTYPES))
def test_norm(family, seed, dtype):
    """The norm agrees exactly, of an Abelian or a generic tensor."""
    assert_same_outcome(lambda nicole: random_tensor(nicole, family, seed, dtype).norm())


@given(st.floats(allow_nan=True, allow_infinity=True) | st.sampled_from([-0.0, 1e16, 1e-5]))
def test_scalar_text(value):
    """The text of a scalar shows its value as Python's `%g` does."""
    assert_same_outcome(lambda nicole: str(nicole.Tensor.from_scalar(value)))


@given(
    st.floats(allow_nan=False, allow_infinity=True, width=64),
    st.floats(allow_nan=False, allow_infinity=False, width=64),
    st.booleans(),
)
def test_entry_text(re, im, complex_entry):
    """The text of a block of one entry shows it as Python's `%g` does, real or complex."""
    value = complex(re, im) if complex_entry else re
    dtype = torch.complex128 if complex_entry else torch.float64

    def recipe(nicole):
        index = nicole.Index(nicole.Direction.OUT, nicole.U1Group(), (nicole.Sector(0, 1),))
        block = torch.tensor([[value]], dtype=dtype)
        return str(nicole.Tensor([index, index.flip()], ["a", "b"], {(0, 0): block}))

    assert_same_outcome(recipe)


@pytest.mark.parametrize("dim", [1, 12, 40, 400])
def test_sizes_text(dim):
    """The sizes of blocks read alike, in bytes, kilobytes, or megabytes."""

    def recipe(nicole):
        index = nicole.Index(nicole.Direction.OUT, nicole.U1Group(), (nicole.Sector(0, dim),))
        return str(nicole.Tensor.zeros([index, index.flip()]))

    assert_same_outcome(recipe)


def test_text_lists_at_most_nine_blocks():
    """A tensor of many blocks lists the first nine, and counts the others."""

    def recipe(nicole):
        index = nicole.Index(
            nicole.Direction.OUT,
            nicole.U1Group(),
            tuple(nicole.Sector(charge, 1) for charge in range(12)),
        )
        tensor = nicole.Tensor.zeros([index, index.flip()])
        return str(tensor), tensor.sorted_keys

    assert_same_outcome(recipe)


@few
@given(families(min_size=3, max_size=3), seeds)
def test_show(family, seed):
    """The text of selected blocks agrees."""

    def recipe(nicole):
        tensor = random_tensor(nicole, family, seed)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            tensor.show(list(range(len(tensor.data), 0, -1)))
        return output.getvalue()

    assert_same_outcome(recipe)


# =======================================================
#                        arithmetic
# =======================================================

@few
@given(families(), seeds, seeds, st.sampled_from(DTYPES), st.sampled_from(DTYPES))
def test_sum_and_difference(family, seed_a, seed_b, dtype_a, dtype_b):
    """The sum and the difference of two tensors agree, of their promoted dtype."""
    for operation in (lambda a, b: a + b, lambda a, b: a - b):

        def recipe(nicole):
            a = random_tensor(nicole, family, seed_a, dtype_a)
            b = random_tensor(nicole, family, seed_b, dtype_b)
            return operation(a, b)  # noqa: B023

        # `assert_same` invokes `recipe` synchronously inside this iteration.
        assert_same(recipe, ordered=False)


@few
@given(families(), seeds)
def test_sum_with_itself(family, seed):
    """The sum of a tensor and itself agrees, its generic blocks compressed alike."""

    def recipe(nicole):
        tensor = random_tensor(nicole, family, seed)
        return tensor + tensor

    assert_same(recipe, ordered=False)


@few
@given(
    families(),
    seeds,
    st.sampled_from(DTYPES),
    st.sampled_from([2, -1, 0, True, 0.5, -3.25, 1j, 2 - 0.5j]),
)
def test_scaling(family, seed, dtype, factor):
    """The product with a number, its quotient, and the negation agree."""
    for operation in (lambda t: t * factor, lambda t: factor * t, lambda t: -t):
        # `assert_same` invokes the lambda synchronously inside this iteration.
        assert_same(
            lambda nicole: operation(random_tensor(nicole, family, seed, dtype))  # noqa: B023
        )
    if factor != 0:
        assert_same(lambda nicole: random_tensor(nicole, family, seed, dtype) / factor)


def test_quotient_by_zero():
    """Dividing by zero is Python's `ZeroDivisionError` on both."""
    assert_same_outcome(lambda nicole: nicole.Tensor.from_scalar(1.0) / 0)


@few
@given(families(), seeds, seeds)
def test_equality(family, seed_a, seed_b):
    """Equality agrees, of a tensor with its clone and with another."""

    def recipe(nicole):
        a = random_tensor(nicole, family, seed_a)
        b = random_tensor(nicole, family, seed_b)
        return a == a.clone(), a == b, a == b.to(dtype=torch.complex128)

    assert_same_outcome(recipe)


# =======================================================
#                        structure
# =======================================================

@few
@given(families(), seeds, st.sampled_from(DTYPES))
def test_conj(family, seed, dtype):
    """The conjugate agrees."""
    assert_same(lambda nicole: random_tensor(nicole, family, seed, dtype).conj())


@few
@given(families(), seeds, st.randoms(use_true_random=False))
def test_permute(family, seed, rng):
    """A permutation of the axes agrees, generic weights recoupled alike."""
    order = list(range(len(family)))
    rng.shuffle(order)
    assert_same(lambda nicole: random_tensor(nicole, family, seed).permute(order))
    assert_same(lambda nicole: random_tensor(nicole, family, seed).transpose())


@few
@given(families(), seeds, st.data())
def test_invert(family, seed, data):
    """Inverting indices agrees."""
    positions = data.draw(st.lists(st.integers(0, len(family) - 1), unique=True))

    def recipe(nicole):
        tensor = random_tensor(nicole, family, seed)
        tensor.invert(positions)
        return tensor

    assert_same(recipe)


@few
@given(families(), seeds, st.sampled_from([torch.float64, torch.complex128]))
def test_real_and_imag(family, seed, dtype):
    """The real and the imaginary part agree."""
    assert_same(lambda nicole: random_tensor(nicole, family, seed, dtype).real)
    assert_same(lambda nicole: random_tensor(nicole, family, seed, dtype).imag)


def with_second_component(nicole: ModuleType, tensor: Any, seed: int) -> Any:
    """A tensor whose generic blocks each gain a component of seeded data and weights.

    A sum gives a block several components only where the bridges of its terms are not
    collinear, which never happens for a matrix, so the components are added directly.
    """
    generator = torch.Generator().manual_seed(seed)
    for key in list(tensor.intw or {}):
        block, bridge = tensor.data[key], tensor.intw[key]
        extra = torch.randn(block.shape, generator=generator, dtype=torch.float64)
        row = torch.randn(1, bridge.weights.shape[1], generator=generator, dtype=torch.float64)
        tensor.data[key] = torch.cat([block, extra.to(block.dtype)], dim=-1)
        tensor.intw[key] = nicole.symmetry.delegate.Bridge(
            bridge.cgspec, torch.cat([bridge.weights, row.to(bridge.weights.dtype)])
        )
    return tensor


@few
@given(families(), seeds, seeds)
def test_regularize(family, seed_a, seed_b):
    """Regularizing a tensor whose generic blocks have two components agrees."""

    def recipe(nicole):
        tensor = with_second_component(nicole, random_tensor(nicole, family, seed_a), seed_b)
        tensor.regularize()
        return tensor

    assert_same(recipe)


@few
@given(families(), seeds, st.data())
def test_insert_index_and_squeeze(family, seed, data):
    """Inserting a trivial index, and squeezing it out again, agrees."""
    position = data.draw(st.integers(0, len(family)))
    direction = data.draw(directions)

    def inserted(nicole):
        tensor = random_tensor(nicole, family, seed)
        tensor.insert_index(position, nicole.Direction(direction), "new")
        return tensor

    def squeezed(nicole):
        tensor = inserted(nicole)
        tensor.squeeze(position)
        return tensor

    assert_same(inserted)
    assert_same(squeezed)


@few
@given(families(), seeds, st.data())
def test_trim_zero_blocks(family, seed, data):
    """Trimming agrees, with some blocks zeroed and the sectors normalized after."""
    zeroed = data.draw(st.sets(st.integers(0, 8)))

    def recipe(nicole):
        tensor = random_tensor(nicole, family, seed)
        for i, key in enumerate(list(tensor.data)):
            if i in zeroed:
                tensor.data[key] = torch.zeros_like(tensor.data[key])
        tensor.trim_zero_blocks()
        tensor.normalize_sectors()
        return tensor

    assert_same(recipe)


@pytest.mark.parametrize(
    ("mapping_or_axes", "new_tags"),
    [
        ({"t0": "x", "t9": "y"}, None),
        ([1, 0], ["p", "q"]),
        (1, "r"),
        (["u", "v"], None),
        ("uv", None),
        ([0], ["a", "b"]),
        ([2], ["a"]),
        (["a"], None),
        ([0.5], ["a"]),
        (object(), "a"),
        (3, None),
    ],
)
def test_retag(mapping_or_axes, new_tags):
    """Retagging agrees, refusals and their messages included."""

    def recipe(nicole):
        index = nicole.Index(nicole.Direction.OUT, nicole.U1Group(), (nicole.Sector(0, 1),))
        tensor = nicole.Tensor.zeros([index, index.flip()], itags=["t0", "t1"])
        tensor.retag(mapping_or_axes, new_tags)
        return tensor.itags

    assert_same_outcome(recipe)


def test_to_keeps_the_tensor_when_nothing_changes():
    """`to` returns the tensor itself unless the device or the dtype changes."""

    def recipe(nicole):
        index = nicole.Index(nicole.Direction.OUT, nicole.U1Group(), (nicole.Sector(0, 1),))
        tensor = nicole.Tensor.zeros([index, index.flip()])
        cast = tensor.to(dtype=torch.complex64)
        return (
            tensor.to() is tensor,
            tensor.to("cpu") is tensor,
            tensor.to(dtype=torch.float64) is tensor,
            cast is tensor,
            cast.dtype,
            math.isclose(cast.norm(), 0.0),
        )

    assert_same_outcome(recipe)


def test_to_refuses_to_discard_an_imaginary_part():
    """Casting a complex tensor to a real dtype is refused alike."""

    def recipe(nicole):
        return nicole.Tensor.from_scalar(1j, dtype=torch.complex128).to(dtype=torch.float64)

    assert_same_outcome(recipe)
