# Copyright (C) 2025-2026 Changkai Zhang.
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


"""Tests for device management and GPU support.

The CPU sections run everywhere and over every group. The CUDA and MPS sections
need the hardware and are skipped without it. MPS lacks the double precisions,
so every constructor and `Tensor.to` demote float64 and complex128 there.
"""

import cmath
import subprocess
import sys

import pytest
import torch

from nicole import (
    Direction,
    Index,
    Sector,
    Tensor,
    diag,
    identity,
    isometry,
    oplus,
)
from nicole.proto.blocks import BlockSchema
from nicole.proto.symmetry import delegate as dg

# isort: off
from nicole import U1Group, SU2Group
# isort: on

from ..builders import GROUPS, dense, random_tensor, tolerance
from ..utils import assert_blocks_equal, assert_dtype_coherent, populate_random_weights

CPU = torch.device("cpu")

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")

_DEMOTED = [(torch.float64, torch.float32), (torch.complex128, torch.complex64),
            (torch.float32, torch.float32)]


def _u1_pair():
    group = U1Group()
    return [Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 3))),
            Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(-1, 3)))]


def _assert_on(T, device_type, dtype=None):
    """Assert that every block and weight of `T` lives on `device_type`."""
    assert T.device.type == device_type
    for block in T.data.values():
        assert block.device.type == device_type
    if T.intw is not None:
        for bridge in T.intw.values():
            assert bridge.weights.device.type == device_type
    if dtype is not None:
        assert T.dtype == dtype
        assert_dtype_coherent(T)


# =======================================================
#                      default device
# =======================================================

def test_default_device_is_cpu():
    torch.set_default_device("cpu")
    assert torch.get_default_device() == CPU
    _assert_on(Tensor.zeros(_u1_pair()), "cpu")


def test_import_does_not_change_the_default_device():
    """Importing nicole leaves the caller's default device alone.

    This runs in a subprocess, since the import has to happen after the default
    device is set. The 'meta' device stands in for a real accelerator, so the
    check runs anywhere.
    """
    script = (
        "import torch; torch.set_default_device('meta');"
        "import nicole; print(torch.get_default_device())"
    )
    completed = subprocess.run([sys.executable, "-c", script],
                               capture_output=True, text=True, check=True)
    assert completed.stdout.strip() == "meta"


def test_constructors_follow_the_default_or_given_device():
    original = torch.get_default_device()
    try:
        torch.set_default_device(CPU)
        assert Tensor.zeros(_u1_pair()).device == CPU
    finally:
        torch.set_default_device(original)
    assert Tensor.zeros(_u1_pair(), device="cpu").device == CPU
    assert Tensor.random(_u1_pair(), seed=42, device="cpu").device == CPU
    assert Tensor.from_scalar(3.14, device="cpu").device == CPU


def test_a_tensor_without_blocks_reports_the_default_device():
    group = U1Group()
    T = Tensor.zeros([Index(Direction.OUT, group, sectors=(Sector(1, 2),)),
                      Index(Direction.IN, group, sectors=(Sector(0, 3),))])
    assert not T.data
    assert T.device == torch.get_default_device()


# =======================================================
#                   Tensor.to: arguments
# =======================================================

def test_to_rejects_a_lossy_demotion():
    """Discarding an imaginary part is never implicit."""
    T = random_tensor("U1", 2, seed=42, dtype=torch.complex128)
    with pytest.raises(ValueError, match=r"\.real or \.imag"):
        T.to(dtype=torch.float64)


# =======================================================
#                  Tensor.to: correctness
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
def test_to_the_current_device_and_dtype_returns_self(group_name):
    T = random_tensor(group_name, 3, seed=42)
    assert T.to("cpu") is T
    assert T.to(dtype=torch.float64) is T
    assert T.to() is T
    moved = T.cpu()
    assert_blocks_equal(T, moved)
    assert (moved.intw is None) == (T.intw is None)


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("dtype", [torch.complex128, torch.float32, torch.complex64])
def test_to_casts_blocks_and_weights(group_name, dtype):
    """A cast reaches the intertwiner weights as well as the blocks, keeps the
    device, and changes no value beyond the precision of the target."""
    T = random_tensor(group_name, 3, seed=42)
    cast = T.to(dtype=dtype)
    _assert_on(cast, "cpu", dtype)
    dense_cast, dense_t = dense(cast, T)
    torch.testing.assert_close(dense_cast, dense_t.to(dtype), **tolerance(dtype))


@pytest.mark.parametrize("group_name", GROUPS)
def test_to_complex_and_back_through_real_recovers_the_tensor(group_name):
    T = random_tensor(group_name, 3, seed=42)
    back = T.to(dtype=torch.complex128).real
    assert back.dtype == torch.float64
    assert_blocks_equal(T, back)


# =======================================================
#                operations keep the device
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
def test_operations_keep_the_device(group_name):
    a, b = random_tensor(group_name, 2, seed=42), random_tensor(group_name, 2, seed=43)
    for out in (a + b, a - b, a * 2.0, a.clone()):
        _assert_on(out, "cpu")


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("axes", [None, 0], ids=["all", "first"])
def test_oplus_with_an_empty_operand_keeps_the_device(group_name, axes):
    """The output lives with the blocks, whichever operand holds them.

    A tensor without blocks reports the default device, which must not decide
    where the output goes. The 'meta' device stands in for a default other than
    the device of the blocks, so the check runs anywhere.
    """
    T = random_tensor(group_name, 2, seed=42)
    empty = Tensor(indices=T.indices, itags=T.itags, data={},
                   intw=None if T.intw is None else {}, dtype=T.dtype)
    original = torch.get_default_device()
    try:
        torch.set_default_device("meta")
        outputs = [oplus(empty, T, axes), oplus(T, empty, axes)]
    finally:
        torch.set_default_device(original)
    for out in outputs:
        assert set(out.data) == set(T.data)
        _assert_on(out, "cpu")


# =======================================================
#                           CUDA
# =======================================================

@requires_cuda
@pytest.mark.parametrize("group_name", ["U1", "SU2"])
def test_to_cuda_and_back(group_name):
    T = random_tensor(group_name, 2, seed=42)
    on_gpu = T.to("cuda")
    _assert_on(on_gpu, "cuda")
    _assert_on(T.cuda(), "cuda")
    _assert_on(T, "cpu")
    if T.intw is not None:
        assert on_gpu.intw is not T.intw
    assert_blocks_equal(T, on_gpu.cpu())


@requires_cuda
def test_constructors_and_operations_on_cuda():
    a = Tensor.random(_u1_pair(), seed=42, device="cuda")
    b = Tensor.random(_u1_pair(), seed=43, device="cuda")
    _assert_on(Tensor.zeros(_u1_pair(), device="cuda"), "cuda")
    for out in (a + b, a - b, a * 2.0, a.clone()):
        _assert_on(out, "cuda")


# =======================================================
#                           MPS
# =======================================================

# constructors

@requires_mps
@pytest.mark.parametrize("requested, held", _DEMOTED, ids=str)
@pytest.mark.parametrize("build", [
    lambda dtype: Tensor.random(_u1_pair(), dtype=dtype, device="mps"),
    lambda dtype: Tensor.zeros(_u1_pair(), dtype=dtype, device="mps"),
    lambda dtype: identity(_u1_pair()[1], dtype=dtype, device="mps"),
    lambda dtype: identity(Index(Direction.OUT, SU2Group(), (Sector(0, 2), Sector(1, 2))),
                           dtype=dtype, device="mps"),
], ids=["random", "zeros", "identity", "identity-SU2"])
def test_mps_constructors_demote_the_dtype(build, requested, held):
    _assert_on(build(requested), "mps", held)


@requires_mps
def test_mps_scalar_isometry_and_diag_demote_the_dtype():
    scalar = Tensor.from_scalar(3.14159, dtype=torch.float64, device="mps")
    _assert_on(scalar, "mps", torch.float32)
    assert abs(scalar.item() - 3.14159) < 1e-6
    value = Tensor.from_scalar(1.5 + 2.5j, dtype=torch.complex128, device="mps")
    _assert_on(value, "mps", torch.complex64)
    assert abs(value.item() - (1.5 + 2.5j)) < 1e-6

    index = Index(Direction.OUT, U1Group(), sectors=(Sector(0, 2), Sector(1, 2)))
    _assert_on(isometry(index, index, dtype=torch.float64, device="mps"), "mps", torch.float32)
    bond = Index(Direction.IN, U1Group(), (Sector(0, 2), Sector(1, 3)))
    blocks = {(0, 0): torch.tensor([2.0, 1.5]), (1, 1): torch.tensor([1.0, 0.8, 0.3])}
    _assert_on(diag(blocks, bond, dtype=torch.float64, device="mps"), "mps", torch.float32)


@pytest.mark.proto_only
@requires_mps
def test_mps_bridge_from_block_demotes_the_dtype():
    bridge = dg.Bridge.from_block(SU2Group(), (1, 1), [Direction.IN, Direction.OUT],
                                  dtype=torch.float64, device="mps")
    assert bridge.weights.dtype == torch.float32
    assert bridge.weights.device.type == "mps"


# Tensor.to

@requires_mps
@pytest.mark.parametrize("requested, held", _DEMOTED[:2], ids=str)
def test_mps_to_demotes_the_dtype(requested, held):
    T = Tensor.random(_u1_pair(), seed=42, dtype=requested, device="cpu")
    on_mps = T.to("mps")
    _assert_on(on_mps, "mps", held)
    assert_blocks_equal(T.to(dtype=held), on_mps.cpu())


# kernels without complex support

@requires_mps
def test_mps_regularize_of_a_complex_higher_order_tensor():
    """MPS has no complex kernel for `norm`, so the row normalization takes the
    moduli of the weights first. On CPU the two spellings agree, which leaves
    this the only test that can tell them apart."""
    group = SU2Group()
    T = Tensor.random([
        Index(Direction.IN, group, sectors=(Sector(1, 2), Sector(2, 3))),
        Index(Direction.IN, group, sectors=(Sector(1, 2),)),
        Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2), Sector(2, 3))),
    ], seed=306, itags=["a", "b", "c"])
    populate_random_weights(T, seed=306)
    T = T.to("mps", dtype=torch.complex64)
    T.regularize()
    for bridge in T.intw.values():
        assert bridge.weights.device.type == "mps"
        rows = bridge.weights.abs().norm(dim=1)
        assert torch.allclose(rows, torch.ones_like(rows), atol=1e-5)


@pytest.mark.proto_only
@requires_mps
def test_mps_bridge_collinear_of_complex_weights():
    """Like regularize, the collinearity check normalizes through the moduli."""
    directions = [Direction.IN, Direction.IN, Direction.OUT, Direction.OUT]
    bridge = dg.Bridge.from_block(SU2Group(), (1, 1, 1, 1), directions,
                                  dtype=torch.complex64, device="mps")
    om_dim = bridge.weights.shape[1]
    assert om_dim > 1
    weights = torch.randn(1, om_dim, dtype=torch.complex64, device="mps")
    phase = torch.exp(torch.tensor(1j * 0.7, dtype=torch.complex64, device="mps"))
    compatible, scale = BlockSchema.bridge_collinear(
        dg.Bridge(bridge.cgspec, weights), dg.Bridge(bridge.cgspec, weights * phase),
        rtol=1e-5, atol=1e-7,
    )
    assert compatible is True
    assert cmath.isclose(scale, complex(phase.item()), rel_tol=1e-4)
