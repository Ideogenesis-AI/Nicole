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


"""Tests for merging axes with `merge_axes` and splitting them back with
`split_axis`, through the `ReshapeMap` that records the merge.

Each function has two sections. The first pins down its arguments: the forms
of the axes, the tag and direction of the fused index, where the restored axes
land, and every refusal. The second checks what the function computes, across
the Abelian and generic groups, on 5th-order tensors with mixed directions:

- A merge equals contracting with `isometry_n`, and with a chain of `isometry`
  up to a unitary on the fused index, and its fused index has the sectors of
  `combine_indices`.
- Splitting undoes merging, and merging undoes splitting, exactly for an
  Abelian group and up to the gauge of the intertwiners for a generic one.
- Merges preserve contractions, conjugation, and gradients, and one reshape map
  serves every tensor that carries its fused index.

A section on decompositions over merged axes checks that the layout leaves no
block or singular value that is zero by symmetry, and a last section repeats
the round trips and references at high order.
"""

import math

import pytest
import torch

# isort: off
from nicole import U1Group, Z2Group, SU2Group, ProductGroup
# isort: on

from nicole.index import combine_indices
from nicole.symmetry.delegate import Bridge

from nicole import (
    Direction,
    Index,
    Sector,
    Tensor,
    allclose,
    contract,
    decomp,
    identity,
    isometry,
    isometry_n,
    merge_axes,
    split_axis,
)

from ..builders import GENERIC_GROUPS, GROUPS, inverse
from ..utils import assert_physical_tensors_equal, populate_random_weights

MERGE_AXES_CASES = [
    pytest.param(["a", "b"], id="leading-pair"),
    pytest.param(["d", "e"], id="terminal-pair"),
    pytest.param(["e", "b"], id="distant-pair"),
    pytest.param(["a", "c", "e"], id="three-scattered"),
    pytest.param(["a", "b", "c", "d"], id="leading-four"),
    pytest.param(["b", "c", "d", "e"], id="terminal-four"),
]

DIRECTIONS = [pytest.param(Direction.OUT, id="out"), pytest.param(Direction.IN, id="in")]

# Charges of the five indices of `_tensor`, by group. Each index has the
# dimensions of the matching entry of `_DIMS`, cut to its number of charges.
_CHARGES = {
    "U1": [(-1, 0, 1), (-1, 0, 2), (0, 1), (-2, 0, 1), (-1, 0, 1)],
    "Z2": [(0, 1)] * 5,
    "U1xZ2": [((-1, 1), (0, 0), (1, 1)), ((0, 0), (1, 0)), ((0, 1), (1, 1)),
              ((-1, 0), (0, 0), (0, 1)), ((0, 0), (1, 1))],
    "SU2": [(0, 1), (1, 2), (0, 1, 2), (1, 3), (0, 2)],
    "U1xSU2": [((0, 0), (1, 1)), ((0, 1), (-1, 1), (1, 2)), ((0, 0), (1, 1), (0, 2)),
               ((-1, 1), (0, 2)), ((0, 1), (1, 0))],
    "Z2xSU2": [((0, 0), (1, 1)), ((0, 1), (1, 2)), ((0, 0), (1, 1), (0, 2)),
               ((1, 1), (0, 3)), ((0, 1), (1, 0))],
}
_DIMS = {
    "abelian": [(2, 3, 1), (1, 2, 2), (3, 2), (1, 2, 2), (2, 1, 3)],
    "generic": [(2, 1, 2), (1, 2, 1), (2, 1, 1), (1, 2), (2, 1)],
}
_GROUPS = {
    "U1": U1Group, "Z2": Z2Group, "U1xZ2": lambda: ProductGroup([U1Group(), Z2Group()]),
    "SU2": SU2Group, "U1xSU2": lambda: ProductGroup([U1Group(), SU2Group()]),
    "Z2xSU2": lambda: ProductGroup([Z2Group(), SU2Group()]),
}


def _tensor(group_name, seed=0, dtype=torch.float64):
    """Random 5th-order tensor with itags `a` to `e` and mixed directions, with
    several components per generic block."""
    group = _GROUPS[group_name]()
    dims = _DIMS["abelian" if group.is_abelian else "generic"]
    directions = [Direction.OUT, Direction.IN, Direction.OUT, Direction.IN, Direction.OUT]
    indices = [
        Index(d, group, sectors=tuple(Sector(q, n) for q, n in zip(qs, ns)))
        for d, qs, ns in zip(directions, _CHARGES[group_name], dims)
    ]
    T = Tensor.random(indices, seed=seed, dtype=dtype, itags=["a", "b", "c", "d", "e"])
    if T.intw is not None:
        populate_random_weights(T, seed=seed, min_components=1, max_components=4)
        if dtype.is_complex:
            # Intertwiner weights are real at any dtype; conjugation relies on it.
            for key, bridge in T.intw.items():
                T.intw[key] = Bridge(bridge.cgspec, bridge.weights.real.to(dtype))
    assert T.data, "the drawn tensor must have blocks"
    return T


def _assert_same(T, U):
    """`U` equals `T` exactly for an Abelian group, and represents the same
    physical tensor for a generic one."""
    if T.intw is None:
        assert allclose(U, T, rtol=0, atol=0)
    else:
        assert_physical_tensors_equal(T, U)


def _split_order(T, axes):
    """Positions of the merged axes in order, followed by the others."""
    positions = sorted(T.itags.index(tag) for tag in axes)
    return positions, positions + [i for i in range(len(T.indices)) if i not in positions]


# =======================================================
#                  merge_axes: arguments
# =======================================================

# forms of axes

def test_merge_axes_forms_agree():
    """Axes by itag, by position, or mixed, merge alike, and the merged axis
    takes the place of the first of them."""
    T = _tensor("U1", seed=1)
    by_tag, _ = merge_axes(T, ["a", "b", "c"], merged_tag="abc")
    for axes in ([0, 1, 2], [0, "b", 2], ["c", "a", "b"]):
        merged, _ = merge_axes(T, axes, merged_tag="abc")
        assert merged.itags == ("abc", "d", "e")
        assert allclose(merged, by_tag, rtol=0, atol=0)


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_merge_axes_tag_direction_and_map(group_name, direction):
    """The fused index takes the requested direction and tag, `_merged_` by
    default, and the map records the merged indices and itags."""
    T = _tensor(group_name, seed=2)
    merged, reshape_map = merge_axes(T, ["a", "b", "c"], merged_tag="abc", direction=direction)
    assert merged.itags == ("abc", "d", "e")
    assert merged.indices[0] == reshape_map.fused
    assert reshape_map.fused.direction == direction
    assert reshape_map.indices == T.indices[:3]
    assert reshape_map.itags == ("a", "b", "c")
    assert merge_axes(T, [0, 1])[0].itags[0] == "_merged_"


@pytest.mark.parametrize("group_name", ["U1", "SU2"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128], ids=["float64", "complex128"])
def test_merge_axes_keeps_the_dtype(group_name, dtype):
    """The merged blocks keep the dtype of the tensor."""
    merged, _ = merge_axes(_tensor(group_name, seed=3, dtype=dtype), ["a", "b"])
    assert merged.dtype == dtype
    assert all(block.dtype == dtype for block in merged.data.values())


# refusals

@pytest.mark.parametrize(
    "axes, error, match",
    [
        (["a"], ValueError, "at least 2 axes"),
        ([], ValueError, "at least 2 axes"),
        (["a", "invalid_tag"], ValueError, "not found"),
        ([0, 5], ValueError, "out of range"),
        ([-1, 0], ValueError, "out of range"),
        (["a", "b", "a"], ValueError, "ambiguities"),
        ([0, 1.5], TypeError, "Axis must be int or str"),
        (["a", "b", "c", "d", "e"], ValueError, "every axis"),
    ],
    ids=["one-axis", "no-axes", "unknown-itag", "past-end", "negative", "repeated",
         "non-axis-type", "every-axis"],
)
def test_merge_axes_rejects(axes, error, match):
    """Fewer than two axes, every axis, unknown, repeated or malformed axes are
    refused."""
    T = _tensor("U1")
    with pytest.raises(error, match=match):
        merge_axes(T, axes)


# =======================================================
#                 merge_axes: correctness
# =======================================================

# isometries

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("axes", [["a", "b"], ["e", "b"], ["c", "d"]])
def test_merge_axes_matches_isometry_contraction(group_name, axes):
    """The merge of two axes equals contracting with `isometry`, which lays out
    sector pairs and their channels the same way, with the first index slowest."""
    T = _tensor(group_name, seed=3)
    merged, reshape_map = merge_axes(T, axes, merged_tag="m")

    positions, _ = _split_order(T, axes)
    first, second = (T.indices[i].flip() for i in positions)
    iso = isometry(first, second, itags=(T.itags[positions[0]], T.itags[positions[1]], "m"),
                   fused_direction=Direction.OUT)
    expected = contract(iso, T, axes=([0, 1], positions))
    assert expected.indices[0] == reshape_map.fused
    assert allclose(merged, expected, rtol=1e-10, atol=1e-12)


def _dense_isometry(reshape_map, dtype=torch.float64):
    """Materialize the isometry of a reshape map by splitting an identity.

    The result has the fused index first, tagged `m`, followed by the merged
    indices flipped, so contracting it with a tensor over the merged axes
    merges them."""
    eye = identity(reshape_map.fused, itags=("m", "x"), dtype=dtype)
    return split_axis(eye, "x", reshape_map)


def _chained_isometry(indices, itags, direction, dtype=torch.float64):
    """Fuse `indices` by contracting 2-to-1 isometries one after another.

    This builds an isometry independently of `ReshapeMap`, data included: the
    intertwiners combine through `contract` and the rows are laid out by each
    fusion step in turn, so the layout differs from the one of the map."""
    n = len(indices)
    chain = isometry(indices[0].flip(), indices[1].flip(), dtype=dtype,
                     itags=(itags[0], itags[1], "_f1_"),
                     fused_direction=direction if n == 2 else Direction.OUT)
    for i in range(2, n):
        step = isometry(chain.indices[-1].flip(), indices[i].flip(), dtype=dtype,
                        itags=(f"_f{i - 1}_", itags[i], f"_f{i}_"),
                        fused_direction=direction if i == n - 1 else Direction.OUT)
        chain = contract(chain, step, axes=(len(chain.indices) - 1, 0))
    chain.retag({f"_f{n - 1}_": itags[n]})
    return chain


def _assert_matches_isometries(T, axes, direction):
    """Check the merge against `isometry_n` and against a chain of `isometry`.

    `isometry_n` is the dense form of the map, so contracting with it gives the
    merged tensor exactly, and so does splitting an identity. The chain fuses
    the same indices into the same sectors with another layout, so it differs
    from `isometry_n` by a unitary `U` on the fused index, and the merged
    tensors differ by `U` too."""
    merged, reshape_map = merge_axes(T, axes, merged_tag="m", direction=direction)
    positions, _ = _split_order(T, axes)
    n = len(positions)
    merged_indices = [T.indices[i] for i in positions]
    P = isometry_n(merged_indices, dtype=T.dtype, itags=reshape_map.itags + ("m",),
                   direction=direction)
    assert allclose(contract(P, T, axes=(list(range(n)), positions)), merged,
                    rtol=1e-10, atol=1e-12)
    split_eye = _dense_isometry(reshape_map, dtype=T.dtype)
    assert allclose(split_eye.permute(list(range(1, n + 1)) + [0]), P, rtol=1e-10, atol=1e-12)

    chain = _chained_isometry(merged_indices, reshape_map.itags + ("o",), direction, T.dtype)
    U = contract(chain, P.conj(), axes=(list(range(n)), list(range(n))))
    assert U.itags == ("o", "m")
    assert allclose(contract(U, U.conj(), axes=([1], [1])),
                    identity(chain.indices[-1], itags=("o", "o"), dtype=T.dtype),
                    rtol=1e-10, atol=1e-12)
    expected = contract(chain, T, axes=(list(range(n)), positions))
    assert allclose(contract(U, merged, axes=([1], [0])), expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("axes", [["a", "c", "e"], ["c", "d", "e"], ["a", "b", "c", "d"],
                                  ["b", "c", "d", "e"]],
                         ids=["three-scattered", "terminal-three", "leading-four", "terminal-four"])
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_merge_axes_matches_isometries(group_name, axes, direction):
    """The merge of three or four axes equals contracting with `isometry_n`, and
    with a chain of `isometry` up to a unitary on the fused index."""
    _assert_matches_isometries(_tensor(group_name, seed=41), axes, direction)


# fused index

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("axes", MERGE_AXES_CASES)
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_merge_axes_fused_index(group_name, axes, direction):
    """The fused index has the sectors of a chain of `isometry`, whose layout
    differs but whose sector dimensions cannot. For an Abelian group, these are
    the sectors of `combine_indices`, and the slots of each fused sector tile it.
    A generic merge of three axes or more counts each fusion path apart, which
    `combine_indices` does not."""
    T = _tensor(group_name)
    _, reshape_map = merge_axes(T, axes, direction=direction)
    chain = _chained_isometry(list(reshape_map.indices), reshape_map.itags + ("o",), direction)
    assert reshape_map.fused == chain.indices[-1]
    if T.intw is not None:
        return

    # `combine_indices` follows the convention of the isometry, which faces the
    # merged indices, so it takes them flipped.
    expected = combine_indices(direction, *(idx.flip() for idx in reshape_map.indices))
    assert reshape_map.fused == expected
    for sector in reshape_map.fused.sectors:
        offset = 0
        for slot in reshape_map.slots_in(sector.charge):
            assert slot.offset == offset
            offset += slot.rows
        assert offset == sector.dim


def test_merge_axes_outer_multiplicity_su2():
    """Three spin-1/2 indices reach spin 1/2 along two paths, which take separate
    rows of the fused sector and separate rows of the isometry weights."""
    group = SU2Group()
    half = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    out = Index(Direction.IN, group, sectors=(Sector(1, 3), Sector(3, 1)))
    T = Tensor.random([half, half, half, out], seed=5, itags=["a", "b", "c", "d"])
    populate_random_weights(T, seed=5, min_components=2, max_components=3)

    merged, reshape_map = merge_axes(T, ["a", "b", "c"])
    paths = reshape_map.slots_in(1)
    assert [slot.path for slot in paths] == [(0, 1), (2, 1)]
    assert [slot.component for slot in paths] == [0, 1]
    assert [slot.offset for slot in paths] == [0, 8]
    assert reshape_map.fused.sector_dim_map() == {1: 16, 3: 8}
    assert reshape_map.isometry_bridge((1, 1, 1), 1).weights.shape[0] == 2

    _assert_same(T, split_axis(merged, 0, reshape_map))


# compact layout

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("axes", [["a", "b"], ["e", "b"], ["b", "c", "d", "e"]])
def test_merge_axes_compact_lays_out_filled_slots_only(group_name, axes):
    """A compact merge leaves out the slots of a combination of sectors that the
    tensor lacks, and still splits back to the tensor."""
    T = _tensor(group_name, seed=19)
    positions, order = _split_order(T, axes)
    missing = tuple(next(iter(T.data))[i] for i in positions)
    for key in [key for key in T.data if tuple(key[i] for i in positions) == missing]:
        del T.data[key]
        if T.intw is not None:
            del T.intw[key]
    assert T.data, "the tensor must keep some blocks"

    _, full_map = merge_axes(T, axes)
    merged, reshape_map = merge_axes(T, axes, compact=True)
    assert full_map.slots_of(missing) and not reshape_map.slots_of(missing)
    assert reshape_map.fused.dim < full_map.fused.dim

    unmerged = split_axis(merged, 0, reshape_map)
    unmerged.permute(inverse(order), in_place=True)
    _assert_same(T, unmerged)


# contractions and conjugates

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("axes", MERGE_AXES_CASES)
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_merge_both_sides_of_contraction(group_name, axes, direction):
    """Merging the contracted axes of each side, independently and into opposite
    directions, leaves the contraction unchanged, and so does merging a tensor
    and its conjugate alike."""
    T = _tensor(group_name, seed=23, dtype=torch.complex128)
    S = _tensor(group_name, seed=24, dtype=torch.complex128)
    merged_t, _ = merge_axes(T, axes, direction=direction)
    merged_s, _ = merge_axes(S.conj(), axes, direction=direction.reverse())

    positions, _ = _split_order(T, axes)
    expected = contract(T, S.conj(), axes=(positions, positions))
    actual = contract(merged_t, merged_s, axes=([0], [0]))
    assert allclose(actual, expected, rtol=1e-10, atol=1e-10)

    expected = contract(T, T.conj(), axes=(positions, positions))
    actual = contract(merged_t, merged_t.conj(), axes=([0], [0]))
    assert allclose(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("group_name", GROUPS)
def test_merge_axes_conjugate_layout(group_name):
    """Merging the conjugate into the flipped direction gives the flipped fused
    index with the same row layout, and the conjugate of the merged tensor."""
    T = _tensor(group_name, seed=5, dtype=torch.complex128)
    merged, reshape_map = merge_axes(T, ["a", "c", "d"], direction=Direction.OUT)
    merged_conj, reshape_map_conj = merge_axes(T.conj(), ["a", "c", "d"], direction=Direction.IN)

    assert reshape_map_conj.fused == reshape_map.fused.flip()
    if T.intw is None:
        # Paths hold direction-adjusted totals and differ; the row layout does not.
        def layout(f):
            return [(s.charges, s.dims, s.fused_charge, s.offset) for s in f.slots]

        assert layout(reshape_map_conj) == layout(reshape_map)
    assert allclose(merged_conj, merged.conj(), rtol=1e-10, atol=1e-12)


# =======================================================
#                  split_axis: arguments
# =======================================================

# positions

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("position", [0, 1, -1], ids=["leading", "second", "terminal"])
@pytest.mark.parametrize("axes", [["b", "d"], ["a", "b", "e"]], ids=["pair", "triple"])
def test_split_axis_at_every_position(group_name, position, axes):
    """The restored axes take the place of the split axis wherever it is, by
    position or itag, with the recoupling that moving them there requires."""
    T = _tensor(group_name, seed=17)
    merged, reshape_map = merge_axes(T, axes, merged_tag="m")
    position %= len(merged.indices)
    rest = list(range(1, len(merged.indices)))
    moved = merged.permute(rest[:position] + [0] + rest[position:])
    assert moved.itags[position] == "m"

    for axis in ("m", position):
        unmerged = split_axis(moved, axis, reshape_map)
        assert unmerged.itags[position:position + len(axes)] == reshape_map.itags
        unmerged.permute([unmerged.itags.index(tag) for tag in T.itags], in_place=True)
        _assert_same(T, unmerged)


@pytest.mark.parametrize("group_name", GROUPS)
def test_split_axis_along_the_flipped_fused_index(group_name):
    """Splitting along the flipped fused index restores flipped indices, so it
    splits the conjugate of the merged tensor into the conjugate."""
    T = _tensor(group_name, seed=9, dtype=torch.complex128)
    merged, reshape_map = merge_axes(T, ["b", "d"])

    unmerged_conj = split_axis(merged.conj(), 0, reshape_map)
    assert unmerged_conj.indices[:2] == tuple(idx.flip() for idx in reshape_map.indices)
    unmerged_conj.permute(inverse([1, 3, 0, 2, 4]), in_place=True)
    _assert_same(T.conj(), unmerged_conj)


# refusals

def test_split_axis_rejects_a_foreign_index():
    """An axis whose index is neither the fused index nor its flip is refused."""
    T = _tensor("U1")
    merged, reshape_map = merge_axes(T, ["a", "b"])
    with pytest.raises(ValueError, match="does not carry the fused index"):
        split_axis(merged, 1, reshape_map)


# =======================================================
#                 split_axis: correctness
# =======================================================

# round trips

@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("axes", MERGE_AXES_CASES)
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_merge_split_roundtrip(group_name, axes, direction):
    """Merging then splitting restores the tensor, with the axes regrouped, and
    the merged tensor keeps the norm."""
    T = _tensor(group_name, seed=7)
    merged, reshape_map = merge_axes(T, axes, merged_tag="m", direction=direction)

    positions, order = _split_order(T, axes)
    assert merged.itags == ("m",) + tuple(T.itags[i] for i in order[len(positions):])
    assert merged.indices[0].direction == direction
    assert math.isclose(merged.norm(), T.norm(), rel_tol=1e-10)

    unmerged = split_axis(merged, "m", reshape_map)
    assert unmerged.itags == tuple(T.itags[i] for i in order)
    unmerged.permute(inverse(order), in_place=True)
    _assert_same(T, unmerged)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("axes", MERGE_AXES_CASES)
def test_split_merge_roundtrip(group_name, axes):
    """Splitting then merging restores a tensor that carries the fused index, also
    when its blocks have more components than an output block can hold."""
    U, reshape_map = merge_axes(_tensor(group_name), axes, merged_tag="m")
    populate_random_weights(U, seed=31, min_components=3, max_components=6)

    remerged, _ = merge_axes(split_axis(U, "m", reshape_map), list(reshape_map.itags),
                             merged_tag="m")
    assert remerged.indices[0] == reshape_map.fused
    assert_physical_tensors_equal(U, remerged)


# reuse of the reshape map

def test_reshape_map_is_reusable_across_tensors():
    """A reshape map built for one tensor splits another merged over the same
    indices."""
    A, B = _tensor("U1", seed=21), _tensor("U1", seed=22)
    _, reshape_map_a = merge_axes(A, ["a", "b"])
    merged_b, reshape_map_b = merge_axes(B, ["a", "b"])
    assert reshape_map_a == reshape_map_b
    assert allclose(split_axis(merged_b, 0, reshape_map_a), B, rtol=0, atol=0)


@pytest.mark.parametrize("group_name", GROUPS)
@pytest.mark.parametrize("mode", ["SVD", "UR", "QR"])
def test_split_axis_on_decomposition_factors(group_name, mode):
    """One reshape map splits any tensor that carries the fused index: the left
    factor of a decomposition over the fused axis, and the right factor of one
    over the other axes, where the fused axis is terminal."""
    T = _tensor(group_name, seed=13)
    merged, reshape_map = merge_axes(T, ["a", "c", "e"], merged_tag="ace")
    factors = decomp(merged, 0, mode=mode)
    left = split_axis(factors[0], "ace", reshape_map)
    assert left.itags[:3] == ("a", "c", "e")
    rebuilt = left
    for factor in factors[1:]:
        rebuilt = contract(rebuilt, factor)
    rebuilt.permute(inverse([0, 2, 4, 1, 3]), in_place=True)
    assert allclose(rebuilt, T, rtol=1e-8, atol=1e-10)

    merged, reshape_map = merge_axes(T, ["b", "d", "e"], merged_tag="bde")
    factors = decomp(merged, ["a", "c"], mode=mode)
    assert factors[-1].itags[-1] == "bde"
    right = split_axis(factors[-1], "bde", reshape_map)
    assert right.itags[-3:] == ("b", "d", "e")
    rebuilt = factors[0]
    for factor in factors[1:-1]:
        rebuilt = contract(rebuilt, factor)
    rebuilt = contract(rebuilt, right)
    rebuilt.permute([rebuilt.itags.index(tag) for tag in T.itags], in_place=True)
    assert allclose(rebuilt, T, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("axes", MERGE_AXES_CASES)
def test_split_axis_environment(group_name, axes):
    """Splitting both fused axes of `merged @ merged.conj()` gives `T @ T.conj()`."""
    T = _tensor(group_name, seed=29, dtype=torch.complex128)
    merged, reshape_map = merge_axes(T, axes)
    positions, order = _split_order(T, axes)
    rest = order[len(positions):]

    others = list(range(1, len(merged.indices)))
    environment = contract(merged, merged.conj(), axes=(others, others))
    split = split_axis(split_axis(environment, 0, reshape_map), len(positions), reshape_map)
    assert allclose(split, contract(T, T.conj(), axes=(rest, rest)), rtol=1e-10, atol=1e-10)


# storage and gradients

@pytest.mark.parametrize("axes", [["a", "b"], ["d", "e"], ["a", "c", "e"]])
def test_merge_and_split_own_their_storage(axes):
    """Neither the merged nor the split tensor aliases the blocks of its input."""
    T = _tensor("U1")
    norm = T.norm()
    merged, reshape_map = merge_axes(T, axes)
    merged_norm = merged.norm()
    unmerged = split_axis(merged, 0, reshape_map)

    for block in merged.data.values():
        block.zero_()
    assert math.isclose(T.norm(), norm, rel_tol=1e-12)
    assert math.isclose(unmerged.norm(), norm, rel_tol=1e-12)

    for block in unmerged.data.values():
        block.zero_()
    merged_again, _ = merge_axes(T, axes)
    assert math.isclose(merged_again.norm(), merged_norm, rel_tol=1e-12)


def _physical_square_sum(tensor):
    """Sum of squares of the physical blocks `R @ W`, a function of the tensor
    alone and not of its gauge."""
    if tensor.intw is None:
        return sum((block.abs() ** 2).sum() for block in tensor.data.values())
    return sum(
        ((block.flatten(0, -2) @ tensor.intw[key].weights).abs() ** 2).sum()
        for key, block in tensor.data.items()
    )


@pytest.mark.parametrize("group_name", ["U1", "U1xSU2"])
def test_merge_split_autograd(group_name):
    """Gradients flow through merging and splitting unchanged."""
    with torch.enable_grad():
        T = _tensor(group_name, seed=19)
        T.requires_grad = True
        blocks = list(T.data.values())

        merged, reshape_map = merge_axes(T, ["a", "c", "d"])
        unmerged = split_axis(merged, 0, reshape_map)
        unmerged.permute(inverse([0, 2, 3, 1, 4]), in_place=True)
        through = torch.autograd.grad(_physical_square_sum(unmerged), blocks)
        direct = torch.autograd.grad(_physical_square_sum(T), blocks)

    for g_through, g_direct in zip(through, direct):
        assert torch.allclose(g_through, g_direct, rtol=1e-8, atol=1e-10)


# =======================================================
#             decompositions over merged axes
# =======================================================

@pytest.mark.parametrize("mode", ["SVD", "UR", "QR"])
def test_decomp_over_merged_axes_has_no_zero_blocks(mode):
    """A combination of sectors that the tensor lacks leaves no block in the first
    factor of a decomposition over several axes, though its fused sector exists."""
    group = U1Group()
    a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    c = Index(Direction.IN, group, sectors=(Sector(0, 3), Sector(1, 3), Sector(2, 3)))
    T = Tensor.random([a, a, c], seed=0, itags=["a", "b", "c"])
    for key in [key for key in T.data if key[:2] == (1, 0)]:
        del T.data[key]

    factors = decomp(T, ["a", "b"], mode=mode)
    assert all(key[:2] != (1, 0) for key in factors[0].data)
    rebuilt = factors[0]
    for factor in factors[1:]:
        rebuilt = contract(rebuilt, factor)
    assert allclose(rebuilt, T, rtol=1e-10, atol=1e-12)


def test_decomp_has_no_spurious_zero_singular_values():
    """Rows of a combination of sectors that the tensor lacks do not count towards
    the rank of a sector, so the bond holds no singular value that is zero by
    symmetry."""
    group = U1Group()
    a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    c = Index(Direction.IN, group, sectors=(Sector(0, 6), Sector(1, 6), Sector(2, 6)))
    T = Tensor.random([a, a, c], seed=0, itags=["a", "b", "c"])
    for key in [key for key in T.data if key[:2] == (1, 0)]:
        del T.data[key]

    U, S, Vh = decomp(T, ["a", "b"], mode="SVD", flow="<<")

    # Each fused sector keeps the 4 rows of the one combination present in it,
    # where the full layout would give the sector of charge 1 a rank of 6.
    assert U.indices[-1].sector_dim_map() == {0: 4, 1: 4, 2: 4}
    singular_values = torch.cat([torch.diagonal(block) for block in S.data.values()])
    assert singular_values.min() > 1e-8 * singular_values.max()
    assert allclose(contract(U, contract(S, Vh)), T, rtol=1e-10, atol=1e-12)


def test_decomp_has_no_spurious_zero_singular_values_generic():
    """The columns of an SU(2) decomposition hold only the fusion channels that
    the tensor fills, so the bond holds no singular value that is zero by
    symmetry."""
    group = SU2Group()
    a = Index(Direction.OUT, group, sectors=(Sector(0, 4), Sector(2, 4)))
    b = Index(Direction.IN, group, sectors=(Sector(1, 1),))
    c = Index(Direction.IN, group, sectors=(Sector(1, 1), Sector(3, 1)))
    T = Tensor.random([a, b, c], seed=0, itags=["a", "b", "c"])
    for key in [key for key in T.data if key[1:] == (1, 3)]:
        del T.data[key]
        del T.intw[key]

    U, S, Vh = decomp(T, "a", mode="SVD", flow="<<")

    # Spin 1 pairs with the single column of the channel 1/2 x 1/2, where the full
    # layout would add the column of the channel 1/2 x 3/2 that the tensor lacks.
    assert U.indices[-1].sector_dim_map() == {0: 1, 2: 1}
    singular_values = torch.cat([torch.diagonal(block[..., 0]) for block in S.data.values()])
    assert singular_values.min() > 1e-8 * singular_values.max()
    assert_physical_tensors_equal(T, contract(U, contract(S, Vh)))


# =======================================================
#                        high order
# =======================================================

# Seven SU(2) indices, spins up to 2, and up to six merged. Few blocks, but large
# outer multiplicities and long chains of fusion paths.

HIGH_ORDER_TAGS = ["a", "b", "c", "d", "e", "f", "g"]

HIGH_ORDER_CASES = [
    pytest.param(["a", "b", "c"], id="leading-three"),
    pytest.param(["e", "f", "g"], id="terminal-three"),
    pytest.param(["a", "d", "g"], id="ends-and-middle"),
    pytest.param(["b", "c", "e", "f"], id="inner-four"),
    pytest.param(["a", "b", "c", "d", "e", "f"], id="leading-six"),
    pytest.param(["b", "c", "d", "e", "f", "g"], id="terminal-six"),
]


def _high_order_tensor(seed=0, dtype=torch.float64):
    """Random 7th-order SU(2) tensor with spins up to 2 and outer multiplicities
    up to 18, whose merges of six axes run through more than 200 paths."""
    group = SU2Group()
    # An even number of half-integer spins, so that blocks can conserve charge.
    charges = [(1,), (1, 3), (2,), (1,), (0, 4), (1,), (2,)]
    directions = [Direction.OUT, Direction.IN, Direction.OUT, Direction.OUT,
                  Direction.IN, Direction.IN, Direction.OUT]
    indices = [
        Index(d, group, sectors=tuple(Sector(q, 2 if j == 0 else 1) for j, q in enumerate(qs)))
        for d, qs in zip(directions, charges)
    ]
    T = Tensor.random(indices, seed=seed, dtype=dtype, itags=HIGH_ORDER_TAGS)
    populate_random_weights(T, seed=seed, min_components=1, max_components=4)
    if dtype.is_complex:
        for key, bridge in T.intw.items():
            T.intw[key] = Bridge(bridge.cgspec, bridge.weights.real.to(dtype))
    assert T.data, "the drawn tensor must have blocks"
    return T


@pytest.mark.parametrize("axes", HIGH_ORDER_CASES)
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_merge_split_roundtrip_high_order(axes, direction):
    """Merging up to six of seven axes and splitting them back restores the tensor,
    whether the restored axes land first or, after a permutation, last."""
    T = _high_order_tensor(seed=43)
    merged, reshape_map = merge_axes(T, axes, merged_tag="m", direction=direction)
    assert math.isclose(merged.norm(), T.norm(), rel_tol=1e-10)

    for position in (0, len(merged.indices) - 1):
        rest = list(range(1, len(merged.indices)))
        moved = merged.permute(rest[:position] + [0] + rest[position:])
        unmerged = split_axis(moved, "m", reshape_map)
        unmerged.permute([unmerged.itags.index(tag) for tag in T.itags], in_place=True)
        assert_physical_tensors_equal(T, unmerged)


@pytest.mark.parametrize("axes", HIGH_ORDER_CASES)
def test_split_merge_roundtrip_high_order(axes):
    """Splitting a tensor with many components per block and merging it back."""
    U, reshape_map = merge_axes(_high_order_tensor(), axes, merged_tag="m")
    populate_random_weights(U, seed=47, min_components=3, max_components=6)
    remerged, _ = merge_axes(split_axis(U, "m", reshape_map), list(reshape_map.itags),
                             merged_tag="m")
    assert_physical_tensors_equal(U, remerged)


@pytest.mark.parametrize("axes", [["a", "b", "c"], ["a", "d", "g"], ["b", "c", "d", "e", "f", "g"]],
                         ids=["leading-three", "ends-and-middle", "terminal-six"])
def test_merge_both_sides_high_order(axes):
    """Merging both sides of a contraction independently leaves it unchanged."""
    T = _high_order_tensor(seed=53, dtype=torch.complex128)
    S = _high_order_tensor(seed=54, dtype=torch.complex128)
    positions = sorted(T.itags.index(tag) for tag in axes)

    merged_t, _ = merge_axes(T, axes)
    merged_s, _ = merge_axes(S.conj(), axes, direction=Direction.IN)
    assert allclose(contract(merged_t, merged_s, axes=([0], [0])),
                    contract(T, S.conj(), axes=(positions, positions)), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("axes", [["a", "b", "c"], ["a", "d", "g"], ["b", "c", "e", "f"]],
                         ids=["leading-three", "ends-and-middle", "inner-four"])
def test_merge_axes_matches_isometries_high_order(axes):
    """Against `isometry_n` and a chain of `isometry` at high order. The dense
    isometries this needs grow too fast for merges of more axes, which the tests
    above cover through their round trips and contractions."""
    _assert_matches_isometries(_high_order_tensor(seed=59), axes, Direction.OUT)
