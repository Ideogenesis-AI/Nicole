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
operands:
    Random tensors laid out by subscripts.
random_tensor:
    A single random tensor of a given order.

References and helpers
----------------------
blockwise_einsum:
    Dense reference of an einsum equation over Abelian tensors.
assert_matches_reference:
    Compare an Abelian tensor with the blocks of a reference.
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

import string
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, Union

import torch
import yuzuha

from nicole import Direction, Index, ProductGroup, Sector, SU2Group, Tensor, U1Group, Z2Group

from .utils import populate_random_weights

# The submodule paths of the active engine exist only once the dispatcher has
# aliased them at runtime, so static analyzers read them from the prototype.
if TYPE_CHECKING:
    from nicole.proto.symmetry.delegate import Bridge
else:
    from nicole.symmetry.delegate import Bridge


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

# Charges and sector dimensions of the index created for each letter, cycled by
# the position of the letter in the alphabet. SU(2) charges are doubled spins.
# Each palette mixes charges so that blocks of any order up to seven conserve
# charge, and the generic palettes keep dimensions small because every block of
# a generic tensor carries Clebsch-Gordan data as well.
_PALETTES: Dict[str, List[Tuple[tuple, tuple]]] = {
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


def _product_palette(first: List[tuple], second: List[Tuple[tuple, tuple]]):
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
_WIDE_PALETTES: Dict[str, Tuple[tuple, tuple]] = {
    "U1": (tuple(range(-12, 13)), (1, 2, 1, 3, 2) * 5),
    "Z2": ((0, 1), (4, 5)),
    "U1xZ2": (tuple((q, p) for q in range(-6, 7) for p in (0, 1)), (1, 2) * 13),
    "SU2": (tuple(range(8)), (1,) * 8),
    "U1xSU2": (tuple((q, s) for q in range(-2, 3) for s in range(4)), (1,) * 20),
    "Z2xSU2": (tuple((p, s) for p in (0, 1) for s in range(6)), (1,) * 12),
}


def make_group(group_name: str):
    """Return a fresh instance of the group named `group_name`."""
    return _FACTORIES[group_name]()


def _make_index(group_name: str, letter: str, direction: Direction, wide: bool) -> Index:
    """Index of the palette entry of `letter`."""
    if wide:
        charges, dims = _WIDE_PALETTES[group_name]
    else:
        charges, dims = _PALETTES[group_name][string.ascii_lowercase.index(letter) % 6]
    sectors = tuple(Sector(q, d) for q, d in zip(charges, dims))
    return Index(direction, make_group(group_name), sectors=sectors)


def _populate(T: Tensor, seed: int, components: Tuple[int, int]) -> None:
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
    wide: Union[bool, str] = False,
    components: Optional[Tuple[int, int]] = (1, 4),
) -> List[Tensor]:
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

    Returns
    -------
    List[Tensor]
        The operands, each with at least one block.
    """
    created: Dict[str, Index] = {}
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
                created[letter] = _make_index(group_name, letter, direction, is_wide)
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
    components: Optional[Tuple[int, int]] = (1, 4),
) -> Tensor:
    """Random tensor of the given order, with itags `a, b, c, ...` and alternating
    directions, as laid out by `operands`."""
    return operands(group_name, string.ascii_lowercase[:order], seed, dtype,
                    components=components)[0]


def blockwise_einsum(equation: str, *tensors: Tensor) -> Dict[tuple, torch.Tensor]:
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
    partial: List[Tuple[Dict[str, tuple], List[torch.Tensor]]] = [({}, [])]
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

    reference: Dict[tuple, torch.Tensor] = {}
    for bound, blocks in partial:
        out_key = tuple(bound[letter][0] for letter in output)
        contribution = torch.einsum(equation, *blocks)
        if out_key in reference:
            reference[out_key] = reference[out_key] + contribution
        else:
            reference[out_key] = contribution
    return reference


def assert_matches_reference(T: Tensor, reference: Dict[tuple, torch.Tensor],
                             rtol: float, atol: float) -> None:
    """Assert that an Abelian tensor holds exactly the blocks of a reference,
    which must not be empty."""
    assert reference, "the reference has no blocks, so the comparison is vacuous"
    assert set(T.data) == set(reference), \
        f"block keys differ: {sorted(set(T.data) ^ set(reference), key=str)}"
    for key, expected in reference.items():
        assert torch.allclose(T.data[key], expected.to(T.dtype), rtol=rtol, atol=atol), \
            f"block {key} differs from the reference"


def _dense_layout(tensors: Sequence[Tensor]) -> Dict[str, Tuple[Dict[tuple, Tuple[int, int]], int]]:
    """Dense layout of every itag of `tensors`: the offset and size of each charge,
    in sorted order, and the total size.

    A tensor drawn at random keeps only the sectors that hold blocks, so the
    indices that share an itag may carry different sectors. The layout takes the
    union of them, each sector spanning its dimension times its irrep dimension.
    """
    sizes: Dict[str, dict] = {}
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


def _to_dense(T: Tensor, layout: Dict[str, Tuple[Dict[tuple, Tuple[int, int]], int]]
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


def dense_einsum(equation: str, computed: Tensor, *tensors: Tensor
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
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


def tolerance(dtype: torch.dtype) -> Dict[str, float]:
    """Keyword tolerances `rtol` and `atol` for comparisons at a dtype."""
    if dtype in (torch.float32, torch.complex64):
        return {"rtol": 1e-4, "atol": 1e-5}
    return {"rtol": 1e-10, "atol": 1e-12}


def align_itags(T: Tensor, itags: Sequence[str]) -> Tensor:
    """Permute `T` so that its itags follow `itags`, which must be distinct."""
    return T.permute([T.itags.index(tag) for tag in itags])


def inverse(order: Sequence[int]) -> List[int]:
    """Inverse of a permutation given as a sequence."""
    inverted = [0] * len(order)
    for i, j in enumerate(order):
        inverted[j] = i
    return inverted
