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
submodule `symmetry.base` and are not exported at the top level.
"""

from enum import IntEnum
from typing import Any, Dict, Hashable, Iterable, Tuple, TypeAlias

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
    def sectors(self) -> Tuple[Sector, ...]: ...
    @property
    def dim(self) -> int: ...
    @property
    def num_states(self) -> int: ...
    def flip(self) -> Index: ...
    def dual(self) -> Index: ...
    def sector_dim_map(self) -> Dict[Charge, int]: ...
    def charges(self) -> Tuple[Charge, ...]: ...
    def __hash__(self) -> int: ...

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

    def fuse_channels(self, *qs: Charge) -> Tuple[Charge, ...]: ...

class ProductGroup(_Group):
    """Product of multiple independent symmetry groups."""

    def __init__(self, components: Iterable[_Group]) -> None: ...
    @property
    def components(self) -> Tuple[_Group, ...]: ...
    @property
    def num_components(self) -> int: ...
    def get_component(self, i: int) -> _Group: ...
    def fuse_unique(self, *qs: Charge) -> Charge: ...
    def fuse_channels(self, *qs: Charge) -> Tuple[Charge, ...]: ...
