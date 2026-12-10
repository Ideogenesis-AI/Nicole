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


"""Hypothesis strategies shared by the alignment suite, and the builders they feed.

Inputs are drawn as plain descriptions, which `build` turns into objects of either
implementation, so one draw serves both runs of a recipe.

Groups
------
A group is described by a spec: the name of an elementary group, or a tuple of such
names for a product.

Charges
-------
Charges of a group are drawn from three domains:

- Valid charges, which `validate_charge` accepts.
- Lattice charges: integers, or tuples of them, that a group may still reject, such
  as a negative SU(2) label or a tuple of the wrong length. The prototype computes on
  them all the same, and the engine must reproduce it, exceptions included.

  A product of exactly two components is the exception. The prototype replaces its
  `dual` and fusion methods by specialized ones there, which agree with the generic
  methods only on tuples of the right length with nonnegative SU(2) labels. The
  engine has the generic methods alone, so lattice charges of a pair stay within
  that range.
- Foreign values, which are not integers at all. The prototype computes on them as
  far as Python lets it, and raises whatever its arithmetic meets, such as an
  `IndexError` from indexing an empty string. The engine reads a charge before
  computing, and refuses a value of the wrong form with a `TypeError`. Recipes on
  them are checked with `harness.assert_refused_alike`.

The integers stay well inside 64 bits, where the arithmetic of both agrees.

Indices
-------
An index is described by the spec of its group, the value of its direction, and a
tuple of `(charge, dim)` pairs, and built in either implementation by `build_index`.

Bridges
-------
A bridge is described by the doubled spins of its edges, the values of their
directions, and the seed of its weights, and built in either implementation by
`build_bridge`. The spins couple to a singlet, so yuzuha accepts them; the weights are
drawn by torch from the seed, so both implementations receive the same values.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any, Callable, Optional, Tuple, Union

import torch
from hypothesis import strategies as st

Spec = Union[str, tuple]
IndexSpec = Tuple[Spec, int, Tuple[Tuple[Any, int], ...]]
BridgeSpec = Tuple[Tuple[int, ...], Tuple[int, ...], int]

ABELIAN = ("U1Group", "Z2Group")
ELEMENTARY = ABELIAN + ("SU2Group",)

# Bounds of the integers in charges, far enough from 64 bits that no sum of a
# few of them overflows.
BOUND = 2**40


def build(nicole: ModuleType, spec: Spec) -> Any:
    """Build the group a spec describes, in one implementation."""
    if isinstance(spec, str):
        return getattr(nicole, spec)()
    return nicole.ProductGroup([getattr(nicole, name)() for name in spec])


# Products the prototype accepts: Abelian components, then at most one SU(2).
product_specs = st.one_of(
    st.lists(st.sampled_from(ABELIAN), min_size=1, max_size=4).map(tuple),
    st.lists(st.sampled_from(ABELIAN), max_size=3).map(lambda abelian: (*abelian, "SU2Group")),
)

specs = st.one_of(st.sampled_from(ELEMENTARY), product_specs)


def valid_charges(spec: Spec) -> st.SearchStrategy:
    """Charges the group of a spec accepts."""
    elementary = {
        "U1Group": st.integers(-BOUND, BOUND),
        "Z2Group": st.sampled_from([0, 1]),
        "SU2Group": st.integers(0, 40),
    }
    if isinstance(spec, str):
        return elementary[spec]
    return st.tuples(*(elementary[name] for name in spec))


def lattice_charges(spec: Spec) -> st.SearchStrategy:
    """Integer charges of the form of a spec, and of nearby lengths for a product.

    SU(2) labels stay small, since the channels of a fusion number about as many as
    the labels are large.
    """
    small = st.integers(-6, 40)
    entries = {
        "U1Group": st.integers(-BOUND, BOUND) | small,
        "Z2Group": st.integers(-BOUND, BOUND) | small,
        "SU2Group": small,
    }
    if isinstance(spec, str):
        return entries[spec]
    if len(spec) == 2:
        entries["SU2Group"] = st.integers(0, 40)
        return st.tuples(*(entries[name] for name in spec))
    # A tuple of another length shifts entries across components, and a product
    # with SU(2) reads its last entry as the label, so every entry stays small.
    return st.tuples(*(entries[name] for name in spec)) | st.lists(
        small, min_size=len(spec) - 1, max_size=len(spec) + 1
    ).map(tuple)


def charges(spec: Spec) -> st.SearchStrategy:
    """Valid charges of a spec, mixed with lattice ones."""
    return valid_charges(spec) | lattice_charges(spec)


# Values that are neither integers nor tuples of them.
foreign = st.one_of(
    st.none(),
    st.text(max_size=3),
    st.lists(st.integers(-3, 3), max_size=2),
    st.tuples(st.text(max_size=1)),
    st.tuples(st.integers(0, 1), st.none()),
)


@st.composite
def spec_and_charges(draw: Callable, min_size: int = 0, max_size: int = 4) -> tuple:
    """A spec with a list of its charges."""
    spec = draw(specs)
    return spec, tuple(draw(st.lists(charges(spec), min_size=min_size, max_size=max_size)))


# Indices

directions = st.sampled_from([1, -1])
dims = st.integers(1, 4)


def build_index(nicole: ModuleType, spec: IndexSpec) -> Any:
    """Build the index a spec describes, in one implementation."""
    group, direction, sectors = spec
    return nicole.Index(
        nicole.Direction(direction),
        build(nicole, group),
        tuple(nicole.Sector(charge, dim) for charge, dim in sectors),
    )


@st.composite
def index_specs(draw: Callable, group: Optional[Spec] = None, max_size: int = 4) -> IndexSpec:
    """An index of distinct valid charges, of a drawn group unless `group` is given."""
    group = draw(specs) if group is None else group
    sectors = draw(
        st.lists(st.tuples(valid_charges(group), dims), max_size=max_size, unique_by=lambda s: s[0])
    )
    return group, draw(directions), tuple(sectors)


# Bridges

# Bound of the doubled spins of an edge, which keeps the OM dimensions small.
MAX_TWO_J = 3

seeds = st.integers(0, 2**16)
num_components = st.integers(1, 3)


def coupled_totals(spins: Tuple[int, ...]) -> list[int]:
    """The doubled spins that edges of the given doubled spins couple to, ascending."""
    reachable = {spins[0]}
    for two_j in spins[1:]:
        reachable = {
            total for part in reachable for total in range(abs(part - two_j), part + two_j + 1, 2)
        }
    return sorted(reachable)


@st.composite
def bridge_specs(
    draw: Callable, min_size: int = 2, max_size: int = 4, first: Optional[int] = None
) -> BridgeSpec:
    """A bridge of edges that couple to a singlet, the first of spin `first` if given."""
    size = draw(st.integers(min_size, max_size))
    leading = draw(st.lists(st.integers(0, MAX_TWO_J), min_size=size - 1, max_size=size - 1))
    if first is not None:
        leading[0] = first
    spins = (*leading, draw(st.sampled_from(coupled_totals(tuple(leading)))))
    edge_directions = draw(st.lists(directions, min_size=size, max_size=size))
    return spins, tuple(edge_directions), draw(seeds)


def build_bridge(
    nicole: ModuleType,
    spec: BridgeSpec,
    components: int = 1,
    dtype: torch.dtype = torch.float64,
) -> Any:
    """Build the bridge a spec describes, in one implementation, with random weights."""
    spins, edge_directions, seed = spec
    delegate = nicole.symmetry.delegate
    unit = delegate.Bridge.from_block(
        nicole.SU2Group(), spins, [nicole.Direction(direction) for direction in edge_directions]
    )
    generator = torch.Generator().manual_seed(seed)
    weights = torch.randn(
        components, unit.om_dimension, generator=generator, dtype=torch.float64
    ).to(dtype)
    return delegate.Bridge(unit.cgspec, weights)
