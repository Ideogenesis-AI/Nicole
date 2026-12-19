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


"""Python prototype of the Nicole public API.

This package is the reference implementation: new features land here first,
and its behavior specifies what the Rust engine must reproduce. Users import
from `nicole`, which republishes these names when the prototype is the active
engine; `nicole.proto` addresses the prototype directly whichever engine is
active.
"""

from importlib.metadata import version

from .contract import contract, trace
from .decomp import decomp
from .einsum import einsum
from .identity import identity, isometry, isometry_n
from .index import Index, Sector
from .maneuver import allclose
from .maneuver import conj, permute, transpose
from .maneuver import oplus, diag, inv, capcup
from .maneuver import filter_blocks
from .reshape import ReshapeMap, merge_axes, split_axis
from .serialize import serialize, deserialize
from .space import load_space
from .symmetry.abelian import U1Group, Z2Group
from .symmetry.unitary import SU2Group
from .symmetry.product import ProductGroup
from .tensor import Tensor
from .typing import Charge, Direction

__version__ = version("nicole")

__all__ = [
    "Charge",
    "Direction",
    "Sector",
    "Index",
    "Tensor",
    "ReshapeMap",
    "U1Group",
    "Z2Group",
    "SU2Group",
    "ProductGroup",
    "allclose",
    "contract",
    "einsum",
    "trace",
    "permute",
    "transpose",
    "conj",
    "diag",
    "inv",
    "oplus",
    "capcup",
    "decomp",
    "identity",
    "isometry",
    "isometry_n",
    "filter_blocks",
    "merge_axes",
    "split_axis",
    "load_space",
    "serialize",
    "deserialize",
]


