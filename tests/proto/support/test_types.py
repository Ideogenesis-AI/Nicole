# Copyright (C) 2025 Changkai Zhang.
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


"""Tests for core types: Direction, Sector, Charge, and the dtype helpers.

`Direction` and `Sector` are public and run on both engines. The dtype helpers
of `nicole.proto.typing` are prototype internals, so their tests are marked
`proto_only`. Each helper is checked against a table of dtypes.
"""

import pytest
import torch

from nicole import Direction, Index, Sector, Tensor, U1Group
from nicole.proto.typing import (
    complex_dtype_for,
    normalize_dtype_for_device,
    promote_tensors,
    real_dtype_for,
    scalar_result_dtype,
)

_REAL = (torch.float16, torch.float32, torch.float64)
_COMPLEX = (torch.complex32, torch.complex64, torch.complex128)


def _pair(seed, dtype=torch.float64):
    """A random U1 matrix with itags `a` and `b`."""
    index = Index(Direction.OUT, U1Group(), sectors=(Sector(0, 2), Sector(1, 3)))
    return Tensor.random([index, index.flip()], seed=seed, itags=["a", "b"], dtype=dtype)


# =======================================================
#                        Direction
# =======================================================

def test_direction_values():
    assert Direction.IN == 1
    assert Direction.OUT == -1


@pytest.mark.parametrize("direction, reversed_", [(Direction.IN, Direction.OUT),
                                                  (Direction.OUT, Direction.IN)])
def test_direction_reverse_is_an_involution(direction, reversed_):
    assert direction.reverse() == reversed_
    assert direction.reverse().reverse() == direction


# =======================================================
#                    Sector: arguments
# =======================================================

@pytest.mark.parametrize("dim", [0, -5])
def test_sector_rejects_a_dimension_below_one(dim):
    with pytest.raises(ValueError, match="dimension must be positive"):
        Sector(charge=0, dim=dim)


def test_sector_is_frozen():
    s = Sector(charge=0, dim=5)
    with pytest.raises(AttributeError):
        s.charge = 1  # type: ignore
    with pytest.raises(AttributeError):
        s.dim = 10  # type: ignore


# =======================================================
#                   Sector: correctness
# =======================================================

@pytest.mark.parametrize("charge", [0, 42, (1, 2), (1, 2, 3), "A", 3.14],
                         ids=["zero", "int", "pair", "triple", "str", "float"])
def test_sector_keeps_any_hashable_charge(charge):
    s = Sector(charge=charge, dim=3)
    assert s.charge == charge
    assert s.dim == 3


def test_sectors_compare_and_hash_by_charge_and_dimension():
    s = Sector(charge=0, dim=5)
    assert s == Sector(charge=0, dim=5)
    assert s != Sector(charge=1, dim=5)
    assert s != Sector(charge=0, dim=3)
    assert len({s, Sector(1, 3), Sector(0, 5)}) == 2
    assert {s: "first", Sector(1, 3): "second"}[Sector(0, 5)] == "first"


# =======================================================
#                      dtype helpers
# =======================================================

# complex_dtype_for and real_dtype_for

@pytest.mark.proto_only
@pytest.mark.parametrize(
    "dtype, expected",
    [*zip(_REAL, _COMPLEX), *zip(_COMPLEX, _COMPLEX),
     (torch.bfloat16, torch.complex64), (torch.int32, torch.complex128),
     (torch.int64, torch.complex128), (torch.bool, torch.complex128)],
    ids=str,
)
def test_complex_dtype_for(dtype, expected):
    """A real dtype maps to the complex dtype of its precision, a complex dtype to
    itself; bfloat16 has no counterpart of its width, and integers fall back to
    complex128."""
    assert complex_dtype_for(dtype) is expected


@pytest.mark.proto_only
@pytest.mark.parametrize(
    "dtype, expected",
    [*zip(_COMPLEX, _REAL), *zip(_REAL, _REAL), (torch.int64, torch.int64)],
    ids=str,
)
def test_real_dtype_for(dtype, expected):
    """A complex dtype maps to the real dtype of its precision; any other dtype is
    returned unchanged, so the helper is total."""
    assert real_dtype_for(dtype) is expected


@pytest.mark.proto_only
@pytest.mark.parametrize("dtype", _REAL, ids=str)
def test_complex_and_real_dtype_for_invert_each_other(dtype):
    assert real_dtype_for(complex_dtype_for(dtype)) is dtype


# scalar_result_dtype

@pytest.mark.proto_only
@pytest.mark.parametrize(
    "dtype, scalar, expected",
    [
        (torch.float32, 1 + 0j, torch.complex64),
        (torch.float64, 1 + 0j, torch.complex128),
        (torch.complex64, 1 + 0j, torch.complex64),
        (torch.float32, 2.0, torch.float32),
        (torch.float64, 2, torch.float64),
        (torch.complex128, 2.0, torch.complex128),
        (torch.int64, 2, torch.int64),
    ],
    ids=str,
)
def test_scalar_result_dtype(dtype, scalar, expected):
    """A complex scalar widens to the complex dtype of the same precision, and a
    real scalar leaves a floating dtype alone."""
    assert scalar_result_dtype(dtype, scalar) is expected


@pytest.mark.proto_only
def test_scalar_result_dtype_widens_an_integer_under_a_float():
    assert scalar_result_dtype(torch.int64, 2.0) is torch.get_default_dtype()


# promote_tensors

@pytest.mark.proto_only
def test_promote_tensors_returns_matching_operands_themselves():
    """Matching dtypes short-circuit: the real path neither casts nor allocates."""
    a, b = _pair(1), _pair(2)
    promoted = promote_tensors(a, b)
    assert promoted[0] is a
    assert promoted[1] is b
    assert promote_tensors(a)[0] is a


@pytest.mark.proto_only
def test_promote_tensors_casts_only_the_operand_that_needs_it():
    a, b = _pair(1), _pair(2, dtype=torch.complex128)
    promoted_a, promoted_b = promote_tensors(a, b)
    assert promoted_a.dtype is torch.complex128
    assert promoted_a is not a
    assert promoted_b is b


# normalize_dtype_for_device

@pytest.mark.proto_only
@pytest.mark.parametrize(
    "device, dtype, expected",
    [
        ("mps", torch.float64, torch.float32),
        ("mps", torch.complex128, torch.complex64),
        ("mps", torch.float32, torch.float32),
        ("mps", torch.complex64, torch.complex64),
        (torch.device("mps"), torch.float64, torch.float32),
        *[("cpu", d, d) for d in (torch.float32, torch.float64, torch.complex64, torch.complex128)],
        (torch.device("cpu"), torch.float64, torch.float64),
    ],
    ids=str,
)
def test_normalize_dtype_for_device(device, dtype, expected):
    """MPS demotes the double precisions it lacks; CPU demotes nothing. A device
    descriptor needs no hardware, so the table runs everywhere."""
    assert normalize_dtype_for_device(dtype, device) is expected
