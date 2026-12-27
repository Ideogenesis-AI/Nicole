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


"""Builders of random tensors and dense references for systematic tests.

Tensors are described by einsum-style subscripts. Each letter names an axis and
becomes its itag. The first occurrence of a letter, across all operands, creates
an index drawn from a per-group palette; every later occurrence is the flipped
copy of that index. Operands built from `"abcd,debf"` therefore pair up exactly
on `b` and `d`, a single operand built from `"aab"` traces on `a`, and a chain
`"ab,bc,cd"` contracts link by link.

Groups
------
ABELIAN_GROUPS, GENERIC_GROUPS, GROUPS:
    Names of the groups the builders know, by family.
make_group:
    The group of a name.

Builders
--------
make_index:
    The palette index of a letter.
operands:
    Random tensors laid out by subscripts.
random_tensor:
    A single random tensor of a given order.

Axis positions
--------------
contraction_layouts, trace_layouts, row_layouts, axis_layouts:
    Axes of a contraction, a trace or a decomposition, either a selection that
    covers every role the positions play in the coupling tree or all of them.
paired_subscripts, traced_subscripts:
    Subscripts that place shared or repeated letters at given axes.
swept_tensor:
    A random generic tensor of a given order for a position sweep.
parametrize_positions:
    The `pytest_generate_tests` hook of the position sweeps, for every generic
    group and both direction patterns.

References and helpers
----------------------
blockwise_einsum:
    Dense reference of an einsum equation over Abelian tensors.
assert_matches_reference:
    Compare an Abelian tensor with the blocks of a reference.
dense:
    Dense arrays of several tensors in one layout, for any group.
dense_einsum:
    Dense arrays of a computed tensor and of an einsum over its operands, for
    any group.
tolerance:
    Comparison tolerances of a dtype.
align_itags:
    Permute a tensor so that its itags follow a given order.
inverse:
    Inverse of a permutation.
"""

from __future__ import annotations

import functools
import itertools
import string
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING

import pytest
import torch
import yuzuha

from nicole import Direction, Index, Sector, Tensor

# isort: off
from nicole import U1Group, Z2Group, SU2Group, ProductGroup
# isort: on

from .utils import populate_random_weights

# The submodule paths of the active engine exist only once the dispatcher has
# aliased them at runtime, so static analyzers read them from the prototype.
if TYPE_CHECKING:
    from nicole.proto.symmetry.delegate import Bridge
else:
    from nicole.symmetry.delegate import Bridge


# =======================================================
#                          groups
# =======================================================

ABELIAN_GROUPS = ["U1", "Z2", "U1xZ2"]
GENERIC_GROUPS = ["SU2", "U1xSU2", "Z2xSU2"]
GROUPS = ABELIAN_GROUPS + GENERIC_GROUPS

_FACTORIES = {
    "U1": U1Group,
    "Z2": Z2Group,
    "U1xZ2": lambda: ProductGroup([U1Group(), Z2Group()]),
    "SU2": SU2Group,
    "U1xSU2": lambda: ProductGroup([U1Group(), SU2Group()]),
    "Z2xSU2": lambda: ProductGroup([Z2Group(), SU2Group()]),
}


# =======================================================
#                         builders
# =======================================================

# palettes

# Charges and sector dimensions of the index created for each letter, cycled by
# the position of the letter in the alphabet. SU(2) charges are doubled spins.
# Each palette mixes charges so that blocks of any order up to seven conserve
# charge, and the generic palettes keep dimensions small because every block of
# a generic tensor carries Clebsch-Gordan data as well.
_PALETTES: dict[str, list[tuple[tuple, tuple]]] = {
    "U1": [
        ((-1, 0, 1), (2, 3, 1)),
        ((-1, 0, 2), (1, 2, 2)),
        ((0, 1), (3, 2)),
        ((-2, 0, 1), (1, 2, 2)),
        ((-1, 0, 1), (2, 1, 3)),
        ((0, 1, 2), (2, 2, 1)),
    ],
    "Z2": [
        ((0, 1), (2, 3)),
        ((0, 1), (1, 2)),
        ((0, 1), (3, 2)),
        ((0, 1), (1, 2)),
        ((0, 1), (2, 1)),
        ((0, 1), (2, 2)),
    ],
    "SU2": [
        ((0, 1), (2, 1)),
        ((1, 2), (1, 2)),
        ((0, 1, 2), (2, 1, 1)),
        ((1, 3), (1, 2)),
        ((0, 2), (2, 1)),
        ((1, 2), (2, 1)),
    ],
}

# A product palette crosses a small set of charges of its first component with
# the palette of its second, so that a product tensor has blocks whenever both
# component tensors do. Sector dimensions cycle through `_PRODUCT_DIMS`.
_SMALL_U1 = [(0, 1), (-1, 0), (0, 1), (-1, 0), (0, 1), (-1, 0)]
_SMALL_Z2 = [(0, 1)] * 6
_PRODUCT_DIMS = (2, 1, 1, 2, 1)


def _product_palette(first: list[tuple], second: list[tuple[tuple, tuple]]):
    """Slot-wise grid of the charges of two component palettes."""
    palette = []
    for small, (charges, _) in zip(first, second):
        grid = tuple((x, y) for x in small for y in charges)
        palette.append((grid, tuple(_PRODUCT_DIMS[i % 5] for i in range(len(grid)))))
    return palette


_PALETTES["U1xZ2"] = _product_palette(_SMALL_U1, _PALETTES["Z2"])
_PALETTES["U1xSU2"] = _product_palette(_SMALL_U1, _PALETTES["SU2"])
_PALETTES["Z2xSU2"] = _product_palette(_SMALL_Z2, _PALETTES["SU2"])

# Palettes with many sectors per index, so that only a small fraction of block
# pairs is compatible. They stress the charge-indexed pairing of blocks.
_WIDE_PALETTES: dict[str, tuple[tuple, tuple]] = {
    "U1": (tuple(range(-12, 13)), (1, 2, 1, 3, 2) * 5),
    "Z2": ((0, 1), (4, 5)),
    "U1xZ2": (tuple((q, p) for q in range(-6, 7) for p in (0, 1)), (1, 2) * 13),
    "SU2": (tuple(range(8)), (1,) * 8),
    "U1xSU2": (tuple((q, s) for q in range(-2, 3) for s in range(4)), (1,) * 20),
    "Z2xSU2": (tuple((p, s) for p in (0, 1) for s in range(6)), (1,) * 12),
}

# Palettes of the generic groups with sectors of dimension one and few spins per
# index, for sweeps over axis positions whose cost lies in the recoupling.
_SMALL_SU2 = [(1, 2), (0, 1), (1, 2), (0, 1, 2), (1, 2), (0, 1)]
_SMALL_PALETTES: dict[str, list[tuple[tuple, tuple]]] = {
    "SU2": [(spins, (1,) * len(spins)) for spins in _SMALL_SU2],
    "U1xSU2": [(grid, (1,) * len(grid)) for grid in (
        tuple((x, s) for x in small for s in spins)
        for small, spins in zip(_SMALL_U1, _SMALL_SU2))],
    "Z2xSU2": [(grid, (1,) * len(grid)) for grid in (
        tuple((x, s) for x in small for s in spins)
        for small, spins in zip(_SMALL_Z2, _SMALL_SU2))],
}


# tensors

def make_group(group_name: str):
    """Return a fresh instance of the group named `group_name`."""
    return _FACTORIES[group_name]()


def make_index(group_name: str, letter: str, direction: Direction = Direction.OUT,
               wide: bool = False, small: bool = False) -> Index:
    """Index of the palette entry of `letter`, or of the wide or small palette."""
    if wide:
        charges, dims = _WIDE_PALETTES[group_name]
    else:
        palette = _SMALL_PALETTES[group_name] if small else _PALETTES[group_name]
        charges, dims = palette[string.ascii_lowercase.index(letter) % 6]
    sectors = tuple(Sector(q, d) for q, d in zip(charges, dims))
    return Index(direction, make_group(group_name), sectors=sectors)


def _populate(T: Tensor, seed: int, components: tuple[int, int]) -> None:
    """Give each block of a generic tensor several components with real weights."""
    populate_random_weights(T, seed=seed, min_components=components[0],
                            max_components=components[1])
    if T.dtype.is_complex:
        # Intertwiner weights are real at any dtype; conjugation relies on it.
        for key, bridge in T.intw.items():
            T.intw[key] = Bridge(bridge.cgspec, bridge.weights.real.to(T.dtype))


def operands(
    group_name: str,
    subscripts: str,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
    wide: bool | str = False,
    components: tuple[int, int] | None = (1, 4),
    small: bool = False,
) -> list[Tensor]:
    """Random tensors laid out by comma-separated einsum subscripts.

    Parameters
    ----------
    group_name:
        Name of the symmetry group, one of `GROUPS`.
    subscripts:
        One subscript string per operand, separated by commas, such as
        `"abcd,debf"`. Letters become itags. The first occurrence of a letter
        creates an index, outgoing at an even position of the alphabet and
        incoming otherwise, and later occurrences carry its flipped copy.
    seed:
        Seed of the first operand; operand `i` is seeded with `seed + i`.
    dtype:
        Dtype of every operand.
    wide:
        Letters whose indices come from the wide palette of the group, with many
        sectors, or `True` for every letter.
    components:
        Range of components per block of a generic tensor, as accepted by
        `populate_random_weights`, or `None` to keep the single component that
        `Tensor.random` draws.
    small:
        Draw the indices of a generic group from palettes of dimension-one
        sectors with few spins each, for tensors of high order.

    Returns
    -------
    List[Tensor]
        The operands, each with at least one block.
    """
    created: dict[str, Index] = {}
    tensors = []
    for i, letters in enumerate(subscripts.split(",")):
        indices = []
        for letter in letters:
            if letter in created:
                indices.append(created[letter].flip())
            else:
                parity = string.ascii_lowercase.index(letter) % 2
                direction = Direction.OUT if parity == 0 else Direction.IN
                is_wide = wide is True or (isinstance(wide, str) and letter in wide)
                created[letter] = make_index(group_name, letter, direction, is_wide, small)
                indices.append(created[letter])
        T = Tensor.random(indices, seed=seed + i, dtype=dtype, itags=list(letters))
        if T.intw is not None and components is not None:
            _populate(T, seed + 1000 + i, components)
        assert T.data, f"operand {letters!r} of {group_name} has no blocks"
        tensors.append(T)
    return tensors


def random_tensor(
    group_name: str,
    order: int,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
    components: tuple[int, int] | None = (1, 4),
) -> Tensor:
    """Random tensor of the given order, with itags `a, b, c, ...` and alternating
    directions, as laid out by `operands`."""
    return operands(group_name, string.ascii_lowercase[:order], seed, dtype,
                    components=components)[0]


# =======================================================
#                      axis positions
# =======================================================

# roles of the positions

def _position_class(position: int, order: int) -> str:
    """Role of an edge in the coupling tree of `order` edges.

    The first two edges couple first, the middle edges join one at a time, and
    the terminal edge carries the total spin.
    """
    if position == order - 1:
        return "terminal"
    if position < 2:
        return ("first", "second")[position]
    return "middle"


def _matching(positions: Sequence[int]) -> str:
    """Whether `positions` keep their order, reverse it, or cross otherwise."""
    pairs = list(itertools.pairwise(positions))
    if all(p < q for p, q in pairs):
        return "kept"
    if all(p > q for p, q in pairs):
        return "reversed"
    return "crossed"


def _cover(candidates: Iterable[tuple], features: Callable[..., set], exhaustive: bool
           ) -> list[tuple]:
    """Every candidate when `exhaustive`, else a greedy selection in which every
    feature of a candidate appears at least once."""
    if exhaustive:
        return list(candidates)
    pool = [(c, features(*c)) for c in candidates]
    covered: set = set()
    picked = []
    while pool:
        best, new = max(pool, key=lambda item: len(item[1] - covered))
        if not new - covered:
            break
        covered |= new
        picked.append(best)
    return picked


def _contraction_features(order_a: int, order_b: int, axes_a: tuple, axes_b: tuple) -> set:
    """The orders and number of pairs, the matching, the classes of each
    contracted pair, and those of each two consecutive pairs."""
    k = len(axes_a)
    pairs = list(zip(axes_a, axes_b))
    found = {("shape", order_a, order_b, k), ("matching", k, _matching(axes_b))}
    for i, j in pairs:
        found.add(("pair", k, _position_class(i, order_a), _position_class(j, order_b)))
    for (i1, j1), (i2, j2) in itertools.pairwise(pairs):
        found.add(("neighbors", _position_class(i1, order_a), _position_class(i2, order_a),
                   _position_class(j1, order_b), _position_class(j2, order_b), j1 < j2))
    return found


# layouts

@functools.cache
def contraction_layouts(max_order: int, max_result: int, exhaustive: bool = False
                        ) -> list[tuple[int, int, tuple[int, ...], tuple[int, ...]]]:
    """Contractions `(order_a, order_b, axes_a, axes_b)` between operands of
    orders 2 to `max_order` whose result has 0 or 2 to `max_result` indices.

    Representative layouts are chosen so that every pair of operand orders and
    number of contracted pairs occurs, and so does every combination of the
    classes of a contracted pair, of two consecutive pairs, and of the matching
    keeping, reversing or crossing the order of the axes. Exhaustive layouts are
    every choice and matching of the contracted axes.
    """
    candidates = (
        (order_a, order_b, axes_a, axes_b)
        for order_a in range(2, max_order + 1)
        for order_b in range(2, max_order + 1)
        for k in range(min(order_a, order_b) + 1)
        if order_a + order_b - 2 * k in range(2, max_result + 1) or order_a + order_b == 2 * k
        for axes_a in itertools.combinations(range(order_a), k)
        for axes_b in itertools.permutations(range(order_b), k)
    )
    return _cover(candidates, _contraction_features, exhaustive)


@functools.cache
def trace_layouts(max_order: int, exhaustive: bool = False) -> list[tuple[int, tuple[int, int]]]:
    """Traces `(order, pair)` of tensors of orders 2 to `max_order` that leave 0
    or at least 2 indices, covering every order and every combination of the
    classes, the adjacency and the order of the two axes, or exhaustive."""
    candidates = ((order, pair) for order in range(2, max_order + 1) if order != 3
                  for pair in itertools.permutations(range(order), 2))
    return _cover(
        candidates,
        lambda order, pair: {
            ("shape", order),
            ("pair", _position_class(pair[0], order), _position_class(pair[1], order),
             abs(pair[0] - pair[1]) == 1, pair[0] < pair[1]),
        },
        exhaustive,
    )


@functools.cache
def row_layouts(max_order: int, exhaustive: bool = False) -> list[tuple[int, tuple[int, ...]]]:
    """Rows `(order, rows)` of a decomposition of tensors of orders 2 to
    `max_order`, covering every order and number of rows and every combination
    of the classes of two consecutive rows and their adjacency, or exhaustive."""
    candidates = ((order, rows) for order in range(2, max_order + 1) for k in range(1, order)
                  for rows in itertools.combinations(range(order), k))

    def features(order, rows):
        found = {("shape", order, len(rows))}
        found |= {("row", _position_class(r, order)) for r in rows}
        found |= {("neighbors", _position_class(r, order), _position_class(s, order), s == r + 1)
                  for r, s in itertools.pairwise(rows)}
        return found

    return _cover(candidates, features, exhaustive)


def axis_layouts(max_order: int, exhaustive: bool = False) -> list[tuple[int, int]]:
    """Single axes `(order, axis)` of tensors of orders 2 to `max_order`, one of
    each class per order, or all of them."""
    layouts = []
    for order in range(2, max_order + 1):
        classes = set()
        for axis in range(order):
            position = _position_class(axis, order)
            if exhaustive or position not in classes:
                classes.add(position)
                layouts.append((order, axis))
    return layouts


# parametrization

# Highest operand order of the position sweeps, by group, and the most indices
# a swept contraction may leave. Product groups multiply the sectors of every
# index, so they stop earlier than pure SU(2).
_SWEEP_ORDERS = {"SU2": 6, "U1xSU2": 4, "Z2xSU2": 4}
_SWEEP_RESULT = 6


def _join(axes: Sequence[int]) -> str:
    """Axes written for a test id."""
    return ".".join(map(str, axes)) or "none"


def parametrize_positions(metafunc: pytest.Metafunc) -> None:
    """Parametrize the position sweeps of a test module, as its
    `pytest_generate_tests` hook.

    A test that takes `contraction_case`, `trace_case`, `row_case` or
    `axis_case` receives `(group_name, flip, order..., axes...)` for every
    generic group, with representative axes unless `--exhaustive` is given.
    """
    exhaustive = metafunc.config.getoption("exhaustive")
    for name in ("contraction_case", "trace_case", "row_case", "axis_case"):
        if name not in metafunc.fixturenames:
            continue
        cases = []
        for group_name, top in _SWEEP_ORDERS.items():
            if name == "contraction_case":
                layouts = [
                    ((order_a, order_b, axes_a, axes_b),
                     f"{order_a}x{order_b}-{_join(axes_a)}-{_join(axes_b)}")
                    for order_a, order_b, axes_a, axes_b
                    in contraction_layouts(top, _SWEEP_RESULT, exhaustive)]
            elif name == "trace_case":
                layouts = [((order, pair), f"{order}-{_join(pair)}")
                           for order, pair in trace_layouts(top + 1, exhaustive)]
            elif name == "row_case":
                layouts = [((order, rows), f"{order}-{_join(rows)}")
                           for order, rows in row_layouts(top, exhaustive)]
            else:
                layouts = [((order, axis), f"{order}-{axis}")
                           for order, axis in axis_layouts(top, exhaustive)]
            cases += [
                pytest.param((group_name, flip, *layout),
                             id=f"{group_name}-{stem}{'-flip' if flip else ''}")
                for layout, stem in layouts for flip in (False, True)
            ]
        metafunc.parametrize(name, cases)


def swept_tensor(group_name: str, order: int, flip: bool, seed: int) -> Tensor:
    """Random generic tensor of `order` for a position sweep, from the small
    palettes, with `flip` as in `paired_subscripts`."""
    letters = string.ascii_lowercase[int(flip):int(flip) + order]
    return operands(group_name, letters, seed, components=(1, 2), small=True)[0]


def paired_subscripts(order_a: int, order_b: int, axes: tuple[Sequence[int], Sequence[int]],
                      flip: bool = False) -> tuple[str, str]:
    """Subscripts of two operands whose shared letters sit at `axes`, and the
    letters of their contraction.

    With `flip`, the letters start one place later in the alphabet, which
    reverses the direction of every index and moves it to the next palette
    entry.
    """
    pool = iter(string.ascii_lowercase[int(flip):])
    first = [next(pool) for _ in range(order_a)]
    second: list[str | None] = [None] * order_b
    for i, j in zip(*axes):
        second[j] = first[i]
    second = [letter or next(pool) for letter in second]
    letters = first + second
    out = "".join(x for x in letters if letters.count(x) == 1)
    return f"{''.join(first)},{''.join(second)}", out


def traced_subscripts(order: int, pair: tuple[int, int], flip: bool = False
                      ) -> tuple[str, str]:
    """Subscript of a tensor of `order` that repeats a letter at `pair`, and
    the letters left by tracing it, with `flip` as in `paired_subscripts`."""
    pool = iter(string.ascii_lowercase[int(flip):])
    letters: list[str | None] = [None] * order
    letters[pair[0]] = letters[pair[1]] = next(pool)
    letters = [letter or next(pool) for letter in letters]
    out = "".join(x for x in letters if letters.count(x) == 1)
    return "".join(letters), out


# =======================================================
#                  references and helpers
# =======================================================

# Abelian reference

def blockwise_einsum(equation: str, *tensors: Tensor) -> dict[tuple, torch.Tensor]:
    """Dense reference of an einsum equation over Abelian tensors.

    Every combination of blocks whose repeated letters carry equal charges and
    equal dimensions contributes `torch.einsum` of the blocks to the output block
    keyed by the charges of the output letters. Paired axes of an Abelian
    contraction or trace carry equal charges in the block keys, so this is the
    blockwise definition of the operation.

    Parameters
    ----------
    equation:
        Equation such as `"abcd,debf->acef"`, with an explicit output.
    tensors:
        Abelian operands, one per input subscript.

    Returns
    -------
    Dict[tuple, torch.Tensor]
        The output blocks by key.
    """
    inputs, output = equation.split("->")
    subscripts = inputs.split(",")
    assert len(subscripts) == len(tensors)
    assert all(T.intw is None for T in tensors), "the reference holds for Abelian tensors"
    group = tensors[0].indices[0].group

    # Join the operands one at a time, keeping the charge and dimension of every
    # letter seen so far, so that incompatible combinations are dropped early.
    partial: list[tuple[dict[str, tuple], list[torch.Tensor]]] = [({}, [])]
    for letters, T in zip(subscripts, tensors):
        joined = []
        for bound, blocks in partial:
            for key, block in T.data.items():
                trial = dict(bound)
                compatible = True
                for axis, letter in enumerate(letters):
                    entry = (key[axis], block.shape[axis])
                    if letter in trial:
                        q, d = trial[letter]
                        if not group.equal(q, entry[0]) or d != entry[1]:
                            compatible = False
                            break
                    else:
                        trial[letter] = entry
                if compatible:
                    joined.append((trial, blocks + [block]))
        partial = joined

    reference: dict[tuple, torch.Tensor] = {}
    for bound, blocks in partial:
        out_key = tuple(bound[letter][0] for letter in output)
        contribution = torch.einsum(equation, *blocks)
        if out_key in reference:
            reference[out_key] = reference[out_key] + contribution
        else:
            reference[out_key] = contribution
    return reference


def assert_matches_reference(T: Tensor, reference: dict[tuple, torch.Tensor],
                             rtol: float, atol: float) -> None:
    """Assert that an Abelian tensor holds exactly the blocks of a reference,
    which must not be empty."""
    assert reference, "the reference has no blocks, so the comparison is vacuous"
    assert set(T.data) == set(reference), \
        f"block keys differ: {sorted(set(T.data) ^ set(reference), key=str)}"
    for key, expected in reference.items():
        assert torch.allclose(T.data[key], expected.to(T.dtype), rtol=rtol, atol=atol), \
            f"block {key} differs from the reference"


# dense reference

def _dense_layout(tensors: Sequence[Tensor]) -> dict[str, tuple[dict[tuple, tuple[int, int]], int]]:
    """Dense layout of every itag of `tensors`: the offset and size of each charge,
    in sorted order, and the total size.

    A tensor drawn at random keeps only the sectors that hold blocks, so the
    indices that share an itag may carry different sectors. The layout takes the
    union of them, each sector spanning its dimension times its irrep dimension.
    """
    sizes: dict[str, dict] = {}
    for T in tensors:
        for tag, idx in zip(T.itags, T.indices):
            for s in idx.sectors:
                sizes.setdefault(tag, {})[s.charge] = s.dim * idx.group.irrep_dim(s.charge)
    layout = {}
    for tag, by_charge in sizes.items():
        offsets, start = {}, 0
        for q in sorted(by_charge):
            offsets[q] = (start, by_charge[q])
            start += by_charge[q]
        layout[tag] = (offsets, start)
    return layout


def _to_dense(T: Tensor, layout: dict[str, tuple[dict[tuple, tuple[int, int]], int]]
              ) -> torch.Tensor:
    """Dense array of `T` in `layout`.

    A generic block expands as `sum_{k,o} R[a..., k] W[k, o] C[m..., o]`, with `R`
    the block, `W` the weights of its intertwiner and `C` the canonical basis of
    its CG specification from `yuzuha`. Each axis interleaves the multiplicity
    `a` and the magnetic number `m` of a sector, multiplicity first.
    """
    if T.is_scalar():
        return torch.tensor(T.item(), dtype=T.dtype)
    dense = torch.zeros([layout[tag][1] for tag in T.itags], dtype=T.dtype)
    order = len(T.indices)
    reduced = string.ascii_lowercase[:order]
    magnetic = string.ascii_uppercase[:order]
    expanded = "".join(a + m for a, m in zip(reduced, magnetic))
    for key, block in T.data.items():
        if T.intw is not None:
            bridge = T.intw[key]
            basis = torch.as_tensor(yuzuha.canonical_basis(bridge.cgspec).copy())
            block = torch.einsum(f"{reduced}k,ko,{magnetic}o->{expanded}", block,
                                 bridge.weights.to(T.dtype), basis.to(T.dtype))
        spans = [layout[tag][0][q] for tag, q in zip(T.itags, key)]
        target = tuple(slice(start, start + size) for start, size in spans)
        dense[target] += block.reshape([size for _, size in spans])
    return dense


def dense(*tensors: Tensor) -> tuple[torch.Tensor, ...]:
    """Dense arrays of `tensors` in one layout, keyed by itag.

    An axis spans the union of the sectors that its itag carries across all
    `tensors`, in sorted order of the charges, so arrays of tensors that share
    itags line up axis by axis whatever sectors each of them keeps. A generic
    block expands through its intertwiner weights and the canonical CG basis of
    `yuzuha`, which makes the array independent of the intertwiner gauge.
    """
    layout = _dense_layout(tensors)
    return tuple(_to_dense(T, layout) for T in tensors)


def dense_einsum(equation: str, computed: Tensor, *tensors: Tensor
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense arrays of a computed tensor and of `torch.einsum` over its operands.

    Contracting an incoming edge with an outgoing one sums over the magnetic
    number, so an einsum of the dense operands is the dense result. The
    reference holds for every group and is independent of the intertwiner
    gauge.

    Parameters
    ----------
    equation:
        Equation such as `"abcd,debf->acef"`, with an explicit output.
    computed:
        Tensor computed from the operands, with the output letters as itags.
    tensors:
        Operands, one per input subscript, with their letters as itags.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        The dense array of `computed`, and the dense reference.
    """
    layout = _dense_layout([computed, *tensors])
    reference = torch.einsum(equation, *(_to_dense(T, layout) for T in tensors))
    return _to_dense(computed, layout), reference


# helpers

def tolerance(dtype: torch.dtype) -> dict[str, float]:
    """Keyword tolerances `rtol` and `atol` for comparisons at a dtype."""
    if dtype in (torch.float32, torch.complex64):
        return {"rtol": 1e-4, "atol": 1e-5}
    return {"rtol": 1e-10, "atol": 1e-12}


def align_itags(T: Tensor, itags: Sequence[str]) -> Tensor:
    """Permute `T` so that its itags follow `itags`, which must be distinct."""
    return T.permute([T.itags.index(tag) for tag in itags])


def inverse(order: Sequence[int]) -> list[int]:
    """Inverse of a permutation given as a sequence."""
    inverted = [0] * len(order)
    for i, j in enumerate(order):
        inverted[j] = i
    return inverted
