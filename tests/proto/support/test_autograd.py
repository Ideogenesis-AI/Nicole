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


"""Tests for autograd control.

Gradient mode follows torch, and `requires_grad` reaches every block. Through a
linear operation, the gradient of a linear loss must reproduce the change of the
loss along any direction; this pins the gradient values of permutation,
contraction and trace over every group. Nonlinear operations are checked for a
connected graph.
"""

import pytest
import torch

from nicole import Tensor, contract, decomp, trace

from ..builders import GENERIC_GROUPS, GROUPS, operands, random_tensor, tolerance


def _pairing(T, weights):
    """The real part of the sum over blocks of `T` times `weights`."""
    terms = [(T.data[k] * weights[k]).sum() for k in T.data if k in weights]
    return torch.real(torch.stack(terms).sum())


def _direction(T, seed):
    """A detached copy of `T` with random blocks and the same intertwiners."""
    D = T.clone()
    D.requires_grad = False
    gen = torch.Generator().manual_seed(seed)
    for key, block in D.data.items():
        D.data[key] = torch.randn(block.shape, dtype=block.dtype, generator=gen)
    return D


def _assert_linear_gradient(f, T, seed=0):
    """Assert that the gradient of `Re <W, f(T)>` gives `Re <W, f(D)>` along a
    random direction `D`, as it must for a linear `f`. Torch stores the gradient
    of a real loss in a complex block `z` as `dL/dRe z + i dL/dIm z`, so the
    change along `D` is `Re sum(conj(grad) D)`."""
    with torch.enable_grad():
        T.requires_grad = True
        out = f(T)
        gen = torch.Generator().manual_seed(seed)
        weights = {
            k: torch.randn(b.shape, dtype=b.dtype, generator=gen) for k, b in out.data.items()
        }
        _pairing(out, weights).backward()
    D = _direction(T, seed + 1)
    predicted = torch.real(sum(
        (T.data[k].grad.conj() * D.data[k]).sum() for k in T.data if T.data[k].grad is not None
    ))
    torch.testing.assert_close(predicted, _pairing(f(D), weights), **tolerance(T.dtype))


def _assert_connected(T, *outs):
    """Assert that a loss over `outs` reaches the blocks of `T`, with gradients
    of the shape of the blocks."""
    for out in outs:
        assert any(block.grad_fn is not None for block in out.data.values())
    torch.stack([b.sum() for out in outs for b in out.data.values()]).sum().backward()
    grads = [block.grad for block in T.data.values()]
    assert any(g is not None for g in grads)
    for block in T.data.values():
        if block.grad is not None:
            assert block.grad.shape == block.shape


# =======================================================
#                      gradient mode
# =======================================================

def test_autograd_is_disabled_by_default():
    assert not torch.is_grad_enabled()
    T = random_tensor("U1", 2, seed=42)
    assert not T.requires_grad
    for block in T.data.values():
        assert not block.requires_grad


def test_enable_grad_nests_and_restores_on_exception():
    with torch.enable_grad():
        assert torch.is_grad_enabled()
        with torch.enable_grad():
            assert torch.is_grad_enabled()
        assert torch.is_grad_enabled()
    assert not torch.is_grad_enabled()
    with pytest.raises(ValueError):
        with torch.enable_grad():
            raise ValueError("Test exception")
    assert not torch.is_grad_enabled()


# =======================================================
#                      requires_grad
# =======================================================

@pytest.mark.parametrize("group_name", GROUPS)
def test_requires_grad_reaches_every_block(group_name):
    """Construction and the setter switch tracking for every block at once; the
    intertwiner weights, which are fixed constants, never track."""
    T = random_tensor(group_name, 3, seed=42)
    assert not T.requires_grad
    T.requires_grad = True
    assert T.requires_grad
    assert all(block.requires_grad for block in T.data.values())
    if T.intw is not None:
        assert not any(bridge.weights.requires_grad for bridge in T.intw.values())
    T.requires_grad = False
    assert not T.requires_grad
    assert not any(block.requires_grad for block in T.data.values())


@pytest.mark.parametrize("group_name", GROUPS)
def test_random_takes_requires_grad(group_name):
    with torch.enable_grad():
        T = operands(group_name, "ab", seed=42, components=None)[0]
        T = Tensor.random(T.indices, seed=42, itags=T.itags, requires_grad=True)
    assert all(block.requires_grad for block in T.data.values())


def test_requires_grad_is_false_without_blocks():
    scalar = Tensor.from_scalar(1.0, requires_grad=True)
    scalar.data.clear()
    assert scalar.requires_grad is False


def test_moving_to_the_cpu_keeps_tracking():
    with torch.enable_grad():
        T = random_tensor("U1", 2, seed=42)
        T.requires_grad = True
        for block in T.cpu().data.values():
            assert block.requires_grad
            assert block.device == torch.device("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_moving_to_cuda_keeps_tracking():
    with torch.enable_grad():
        T = random_tensor("U1", 2, seed=42)
        T.requires_grad = True
        for block in T.cuda().data.values():
            assert block.requires_grad
            assert block.device.type == "cuda"


# =======================================================
#                   backward: arguments
# =======================================================

def test_backward_rejects_a_tensor_that_is_not_a_scalar():
    with torch.enable_grad():
        T = random_tensor("U1", 2, seed=42)
        T.requires_grad = True
        with pytest.raises(ValueError, match="backward.*can only be called on scalars"):
            T.backward()


def test_backward_rejects_a_scalar_block_of_several_elements():
    """The constructor enforces shape () for `data[()]`, but the block can be
    replaced afterwards."""
    with torch.enable_grad():
        scalar = Tensor.from_scalar(1.0)
        scalar.data[()] = torch.tensor([1.0, 2.0], requires_grad=True)
        with pytest.raises(ValueError, match="backward.*requires a scalar"):
            scalar.backward()


def test_backward_needs_a_graph():
    with pytest.raises(RuntimeError):
        (Tensor.from_scalar(5.0) * 2.0).backward()


def test_backward_of_a_complex_scalar_needs_an_explicit_gradient():
    """Torch creates no implicit gradient for a complex output."""
    with torch.enable_grad():
        scalar = Tensor.from_scalar(3.0 + 4.0j, dtype=torch.complex128, requires_grad=True)
        with pytest.raises(RuntimeError, match="grad can be implicitly created only for real"):
            (scalar * 2.0).backward()


# =======================================================
#                  backward: correctness
# =======================================================

@pytest.mark.parametrize(
    "values, f, grads",
    [
        ((5.0,), lambda x: x * 2.0, (2.0,)),
        ((0.0,), lambda x: x * 5.0, (5.0,)),
        ((2.0,), lambda x: x * 3.0 * 4.0, (12.0,)),
        ((3.0, 4.0), lambda a, b: a * 2.0 + b * 3.0, (2.0, 3.0)),
    ],
    ids=["scale", "zero", "chain", "sum"],
)
def test_backward_of_scalar_expressions(values, f, grads):
    with torch.enable_grad():
        scalars = [Tensor.from_scalar(v, requires_grad=True) for v in values]
        f(*scalars).backward()
    for scalar, grad in zip(scalars, grads):
        assert scalar.data[()].grad.item() == grad


@pytest.mark.parametrize("group_name", GROUPS)
def test_backward_through_full_contraction_and_trace(group_name):
    """A scalar from a full contraction or a full trace has the gradient of the
    other operand, or of the identity."""
    with torch.enable_grad():
        A, B = operands(group_name, "ab,ab", seed=46)
        A.requires_grad = True
        contract(A, B).backward()
        grad_a = {k: b.grad for k, b in A.data.items()}

        T = operands(group_name, "aa", seed=47)[0]
        T.requires_grad = True
        trace(T).backward()
    assert any(g is not None for g in grad_a.values())
    assert all(block.grad is not None for block in T.data.values())


# =======================================================
#               gradients through operations
# =======================================================

# linear operations

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_gradient_through_permute(group_name, dtype):
    T = random_tensor(group_name, 3, seed=44, dtype=dtype)
    _assert_linear_gradient(lambda X: X.permute([2, 0, 1]), T)


@pytest.mark.parametrize("group_name", GROUPS)
def test_gradient_through_contraction(group_name):
    A, B = operands(group_name, "abc,cd", seed=42)
    _assert_linear_gradient(lambda X: contract(X, B), A)
    _assert_linear_gradient(lambda X: contract(A, X), B)


@pytest.mark.parametrize("group_name", GROUPS)
def test_gradient_through_trace(group_name):
    T = operands(group_name, "abcb", seed=42)[0]
    _assert_linear_gradient(lambda X: trace(X, axes=(1, 3)), T)


@pytest.mark.parametrize("group_name", GROUPS)
def test_gradient_through_chained_operations(group_name):
    A, B = operands(group_name, "ab,bc", seed=42)
    _assert_linear_gradient(lambda X: contract(X, B).permute([1, 0]) * 2.0, A)


# decomposition

@pytest.mark.parametrize("group_name", ["U1", *GENERIC_GROUPS])
def test_gradient_through_svd(group_name):
    """The factors of an SVD stay connected to the decomposed tensor."""
    with torch.enable_grad():
        T = random_tensor(group_name, 3, seed=45)
        T.requires_grad = True
        U, _S, Vh = decomp(T, axes="a", mode="SVD")
        _assert_connected(T, U, Vh)
