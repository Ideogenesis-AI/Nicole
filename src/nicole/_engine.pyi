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

"""Type stubs for `nicole._engine`, the compiled Rust engine.

The module is built from `engine/bindings/`. Every name it exports is declared
here, and `tests/engine/bindings/` checks that the two stay in agreement. Names
with a leading underscore exist only in the stubs, by the convention of
typeshed: `_Group` stands for the abstract base classes, which live in the
submodule `symmetry.base`, and `_ReshapeSlot` for the class of the submodule
`reshape`; neither is exported at the top level.
"""

from collections.abc import (
    Hashable,
    Iterable,
    Mapping,
    MutableMapping,
    Sequence,
)
from collections.abc import (
    Set as AbstractSet,
)
from enum import IntEnum
from typing import Any, TypeAlias

import torch

# Version of the engine, equal to the version of the `nicole` package.
__version__: str

# Version of torch the engine was compiled against, without a local segment.
TORCH_VERSION: str

# Any hashable value, as in the prototype. The groups of the engine use an
# `int`, or a tuple of them for a product group.
Charge: TypeAlias = Hashable

class Direction(IntEnum):
    """Orientation flag used by tensor indices."""

    IN = 1
    OUT = -1

    def reverse(self) -> Direction: ...

class Sector:
    """Charge sector descriptor pairing a conserved charge with its dimension."""

    __match_args__ = ("charge", "dim")

    def __init__(self, charge: Charge, dim: int) -> None: ...
    @property
    def charge(self) -> Charge: ...
    @property
    def dim(self) -> int: ...
    def __hash__(self) -> int: ...

class Index:
    """Symmetry-aware tensor index capturing direction, group, and charge sectors."""

    __match_args__ = ("direction", "group", "sectors")

    def __init__(self, direction: int, group: _Group, sectors: Iterable[Sector] = ()) -> None: ...
    @property
    def direction(self) -> Direction: ...
    @property
    def group(self) -> _Group: ...
    @property
    def sectors(self) -> tuple[Sector, ...]: ...
    @property
    def dim(self) -> int: ...
    @property
    def num_states(self) -> int: ...
    def flip(self) -> Index: ...
    def dual(self) -> Index: ...
    def sector_dim_map(self) -> dict[Charge, int]: ...
    def charges(self) -> tuple[Charge, ...]: ...
    def __hash__(self) -> int: ...

# A key of the blocks of a tensor, one charge per index.
_BlockKey: TypeAlias = tuple[Charge, ...]

# A device as torch accepts one.
_Device: TypeAlias = str | torch.device

# A number a tensor is scaled by, or a scalar is made of.
_Number: TypeAlias = int | float | complex

class Tensor:
    """Block-sparse tensor backed by symmetry-aware indices and dense blocks."""

    __match_args__ = ("indices", "itags", "data", "intw", "dtype", "label")

    def __init__(
        self,
        indices: Iterable[Index],
        itags: Iterable[str],
        data: Mapping[_BlockKey, torch.Tensor],
        intw: Mapping[_BlockKey, Any] | None = None,
        dtype: torch.dtype | None = None,
        label: str = "Tensor",
    ) -> None: ...
    @staticmethod
    def zeros(
        indices: Iterable[Index],
        dtype: torch.dtype = ...,
        itags: Iterable[str] | None = None,
        device: _Device | None = None,
        requires_grad: bool = False,
    ) -> Tensor: ...
    @staticmethod
    def random(
        indices: Iterable[Index],
        dtype: torch.dtype = ...,
        seed: int | None = None,
        itags: Iterable[str] | None = None,
        device: _Device | None = None,
        requires_grad: bool = False,
    ) -> Tensor: ...
    @staticmethod
    def from_scalar(
        value: _Number,
        dtype: torch.dtype = ...,
        label: str = "Scalar",
        device: _Device | None = None,
        requires_grad: bool = False,
    ) -> Tensor: ...
    indices: tuple[Index, ...]
    itags: tuple[str, ...]
    data: MutableMapping[_BlockKey, torch.Tensor]
    intw: MutableMapping[_BlockKey, Any] | None
    label: str
    requires_grad: bool
    @property
    def dtype(self) -> torch.dtype: ...
    @property
    def device(self) -> torch.device: ...
    @property
    def real(self) -> Tensor: ...
    @property
    def imag(self) -> Tensor: ...
    @property
    def sorted_keys(self) -> tuple[_BlockKey, ...]: ...
    @property
    def group(self) -> _Group: ...
    def is_scalar(self) -> bool: ...
    def item(self) -> _Number: ...
    def show(self, block_ids: int | Sequence[int]) -> None: ...
    def to(
        self, device: _Device | None = None, dtype: torch.dtype | None = None
    ) -> Tensor: ...
    def cpu(self) -> Tensor: ...
    def cuda(self) -> Tensor: ...
    def backward(self) -> None: ...
    def norm(self) -> float: ...
    def clone(self) -> Tensor: ...
    def key(self, i: int) -> _BlockKey: ...
    def block(self, i: int) -> torch.Tensor: ...
    def rand_fill(self, seed: int | None = None) -> None: ...
    def insert_index(self, position: int, direction: int, itag: str | None = None) -> None: ...
    def squeeze(self, position: int) -> None: ...
    def normalize_sectors(self) -> None: ...
    def trim_zero_blocks(self, eps: float | None = None) -> None: ...
    def regularize(self, cutoff: float = 1e-14) -> None: ...
    def invert(self, positions: int | Sequence[int]) -> None: ...
    def retag(
        self,
        mapping_or_axes: Mapping[str, str] | Sequence[str] | int | Sequence[int],
        new_tags: str | Sequence[str] | None = None,
    ) -> None: ...
    def conj(self, in_place: bool = False) -> Tensor: ...
    def permute(self, order: Sequence[int], in_place: bool = False) -> Tensor: ...
    def transpose(self, in_place: bool = False) -> Tensor: ...
    def __add__(self, other: Tensor) -> Tensor: ...
    def __sub__(self, other: Tensor) -> Tensor: ...
    def __mul__(self, scalar: _Number) -> Tensor: ...
    def __rmul__(self, scalar: _Number) -> Tensor: ...
    def __truediv__(self, scalar: _Number) -> Tensor: ...
    def __neg__(self) -> Tensor: ...

class _ReshapeSlot:
    """Row range that one combination of sectors and one fusion path occupy."""

    __match_args__ = ("charges", "path", "dims", "fused_charge", "offset", "component")

    @property
    def charges(self) -> _BlockKey: ...
    @property
    def path(self) -> tuple[Charge, ...]: ...
    @property
    def dims(self) -> tuple[int, ...]: ...
    @property
    def fused_charge(self) -> Charge: ...
    @property
    def offset(self) -> int: ...
    @property
    def component(self) -> int: ...
    @property
    def rows(self) -> int: ...
    def __hash__(self) -> int: ...

class ReshapeMap:
    """Layout of a fused index in terms of the indices it merges."""

    @classmethod
    def build(
        cls,
        indices: Sequence[Index],
        itags: Sequence[str],
        direction: Direction = ...,
        support: Iterable[tuple[_BlockKey, Charge]] | None = None,
    ) -> ReshapeMap: ...
    @property
    def indices(self) -> tuple[Index, ...]: ...
    @property
    def itags(self) -> tuple[str, ...]: ...
    @property
    def fused(self) -> Index: ...
    @property
    def slots(self) -> tuple[_ReshapeSlot, ...]: ...
    @property
    def support(self) -> AbstractSet[tuple[_BlockKey, Charge]] | None: ...
    @property
    def group(self) -> _Group: ...
    def slots_of(self, charges: _BlockKey) -> tuple[_ReshapeSlot, ...]: ...
    def slots_in(self, fused_charge: Charge) -> tuple[_ReshapeSlot, ...]: ...
    def isometry_bridge(
        self,
        charges: _BlockKey,
        fused_charge: Charge,
        *,
        conj: bool = False,
        dtype: torch.dtype = ...,
        device: _Device | None = None,
    ) -> Any: ...
    def isometry(
        self,
        *,
        dtype: torch.dtype = ...,
        device: _Device | None = None,
        fused_tag: str = ...,
    ) -> Tensor: ...

class _Group:
    """The methods every symmetry group has, from `SymmetryGroup`."""

    @property
    def name(self) -> str: ...
    @property
    def neutral(self) -> Charge: ...
    @property
    def is_abelian(self) -> bool: ...
    def dual(self, q: Charge) -> Charge: ...
    def equal(self, a: Charge, b: Charge) -> bool: ...
    def validate_charge(self, q: Any) -> None: ...
    def irrep_dim(self, q: Charge) -> int: ...
    def __hash__(self) -> int: ...

class U1Group(_Group):
    """U(1) with integer-valued charges (e.g., particle number)."""

    def fuse_unique(self, *qs: Charge) -> Charge: ...

class Z2Group(_Group):
    """Z2 with charges 0/1 (parity)."""

    def fuse_unique(self, *qs: Charge) -> Charge: ...

class SU2Group(_Group):
    """SU(2) symmetry group with integer-valued quantum numbers, twice the spin."""

    def fuse_channels(self, *qs: Charge) -> tuple[Charge, ...]: ...

class ProductGroup(_Group):
    """Product of multiple independent symmetry groups."""

    def __init__(self, components: Iterable[_Group]) -> None: ...
    @property
    def components(self) -> tuple[_Group, ...]: ...
    @property
    def num_components(self) -> int: ...
    def get_component(self, i: int) -> _Group: ...
    def fuse_unique(self, *qs: Charge) -> Charge: ...
    def fuse_channels(self, *qs: Charge) -> tuple[Charge, ...]: ...

def allclose(A: Tensor, B: Tensor, rtol: float = 1e-5, atol: float = 1e-8) -> bool: ...
def contract(
    A: Tensor,
    B: Tensor,
    axes: tuple[int, int] | tuple[Sequence[int], Sequence[int]] | None = None,
    excl: tuple[Iterable[int], Iterable[int]] | None = None,
    perm: Sequence[int] | None = None,
) -> Tensor: ...
def einsum(equation: str, *tensors: Tensor) -> Tensor: ...
def trace(
    T: Tensor,
    axes: tuple[int, int] | Iterable[Sequence[int]] | None = None,
    excl: int | str | Iterable[int | str] | None = None,
) -> Tensor: ...
def permute(tensor: Tensor, order: Sequence[int]) -> Tensor: ...
def transpose(tensor: Tensor) -> Tensor: ...
def conj(tensor: Tensor) -> Tensor: ...
def diag(
    S_blocks: Mapping[tuple[Charge, ...], torch.Tensor],
    bond_index: Index,
    itags: tuple[str, str] | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Tensor: ...
def inv(tensor: Tensor) -> Tensor: ...
def oplus(
    A: Tensor,
    B: Tensor,
    axes: int | str | Sequence[int | str] | None = None,
) -> Tensor: ...
def capcup(A: Tensor, axis_a: int, B: Tensor, axis_b: int) -> None: ...
def decomp(
    T: Tensor,
    axes: int | str | Sequence[int | str],
    mode: str = "SVD",
    flow: str = "><",
    itag: str | tuple[str, str] | None = None,
    trunc: dict[str, int | float] | None = None,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]: ...
def identity(
    index: Index,
    *,
    dtype: torch.dtype = ...,
    device: torch.device | str | None = None,
    itags: tuple[str, str] | None = None,
) -> Tensor: ...
def isometry(
    first: Index,
    second: Index,
    *,
    dtype: torch.dtype = ...,
    device: torch.device | str | None = None,
    itags: tuple[str, str, str] | None = None,
    fused_direction: Direction | None = None,
) -> Tensor: ...
def isometry_n(
    indices: Sequence[Index],
    *,
    dtype: torch.dtype = ...,
    device: torch.device | str | None = None,
    itags: Sequence[str] | None = None,
    direction: Direction = ...,
) -> Tensor: ...
def filter_blocks(tensor: Tensor, block_indices: int | Sequence[int]) -> Tensor: ...
def merge_axes(
    tensor: Tensor,
    axes: Sequence[int | str],
    *,
    merged_tag: str | None = None,
    direction: Direction = ...,
    compact: bool = False,
) -> tuple[Tensor, ReshapeMap]: ...
def split_axis(tensor: Tensor, axis: int | str, reshape_map: ReshapeMap) -> Tensor: ...
def load_space(
    preset: str,
    preserv: str,
    option: Mapping[str, Any] | None = None,
) -> tuple[Index, dict[str, Tensor | Index]]: ...
def serialize(tensor: Tensor) -> dict[str, Any]: ...
def deserialize(data: Mapping[str, Any], device: _Device = "cpu") -> Tensor: ...
