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


"""Tests for merging axes and splitting them back:
    - merge_axes, split_axis, ReshapeMap
"""

import math
import torch
import pytest

from nicole import Direction, Index, Sector, Tensor
from nicole import allclose, contract, decomp, identity, isometry, isometry_n
from nicole import merge_axes, split_axis
from nicole import ProductGroup, U1Group, Z2Group, SU2Group
from nicole.index import combine_indices
from nicole.symmetry.delegate import Bridge
from ..utils import populate_random_weights, assert_physical_tensors_equal


# Merge axes tests

def test_merge_axes_basic():
    """Test basic merge_axes functionality with 3 axes."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(-1, 2), Sector(0, 2), Sector(2, 1)))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(-2, 1), Sector(0, 1), Sector(1, 2)))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(-1, 1), Sector(0, 3), Sector(1, 1)))
    idx4 = Index(Direction.IN, group, sectors=(Sector(-1, 1), Sector(0, 2), Sector(1, 1)))
    
    T = Tensor.random([idx1, idx2, idx3, idx4], seed=42, itags=['a', 'b', 'c', 'd'])
    
    merged, reshape_map = merge_axes(T, ['a', 'b', 'c'], merged_tag='abc')
    
    # Check merged tensor structure
    assert merged.itags == ('abc', 'd')
    assert merged.indices[0] == reshape_map.fused
    
    # The reshape map records the merged indices and their tags
    assert reshape_map.indices == (idx1, idx2, idx3)
    assert reshape_map.itags == ('a', 'b', 'c')


def test_merge_axes_with_int_positions():
    """Test merge_axes using integer axis positions."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(-1, 1), Sector(0, 2), Sector(1, 1)))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(-2, 1), Sector(0, 1), Sector(2, 1)))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(-1, 2), Sector(0, 3), Sector(1, 1)))
    idx4 = Index(Direction.IN, group, sectors=(Sector(-1, 1), Sector(0, 2), Sector(1, 1)))
    
    # Use 4 indices to avoid 1-index tensor after merging
    T = Tensor.random([idx1, idx2, idx3, idx4], seed=1, itags=['a', 'b', 'c', 'd'])
    
    merged, _ = merge_axes(T, [0, 1, 2], merged_tag='merged')
    
    assert merged.itags == ('merged', 'd')


def test_merge_axes_split_restores_tensor():
    """Test that split_axis restores the merged axes exactly."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(-2, 1), Sector(0, 2), Sector(1, 1)))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(-1, 2), Sector(0, 1), Sector(2, 1)))
    idx3 = Index(Direction.IN, group, sectors=(Sector(-2, 1), Sector(0, 2), Sector(1, 1)))
    
    T = Tensor.random([idx1, idx2, idx3], seed=123, itags=['a', 'b', 'c'])
    
    merged, reshape_map = merge_axes(T, [0, 1], merged_tag='ab')
    unmerged = split_axis(merged, 'ab', reshape_map)
    
    # The restored axes take the place of the merged one, in their original order
    assert unmerged.itags == ('a', 'b', 'c')
    assert unmerged.indices == T.indices
    
    # Splitting copies rows, so the blocks match bit for bit
    assert set(T.data.keys()) == set(unmerged.data.keys())
    for key in T.data.keys():
        assert torch.equal(T.data[key], unmerged.data[key])


def test_merge_axes_direction_parameter():
    """Test merge_axes with custom direction parameter."""
    group = U1Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(-1, 1), Sector(0, 2), Sector(1, 1)))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(-2, 1), Sector(0, 1), Sector(1, 2)))
    idx3 = Index(Direction.IN, group, sectors=(Sector(-1, 1), Sector(0, 2), Sector(1, 1)))
    
    T = Tensor.random([idx1, idx2, idx3], seed=1, itags=['a', 'b', 'c'])
    
    # Merge with Direction.IN
    merged_in, _ = merge_axes(T, [0, 1], merged_tag='ab', direction=Direction.IN)
    
    # Find the merged index
    merged_idx = merged_in.indices[merged_in.itags.index('ab')]
    assert merged_idx.direction == Direction.IN
    
    # Merge with Direction.OUT (default)
    merged_out, _ = merge_axes(T, [0, 1], merged_tag='ab', direction=Direction.OUT)
    merged_idx_out = merged_out.indices[merged_out.itags.index('ab')]
    assert merged_idx_out.direction == Direction.OUT


def test_merge_axes_too_few_axes_raises():
    """Test that merge_axes raises error with fewer than 2 axes."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(-1, 1), Sector(0, 2), Sector(1, 1)))
    T = Tensor.random([idx, idx.flip()], seed=1, itags=['a', 'b'])
    
    with pytest.raises(ValueError, match="at least 2 axes"):
        merge_axes(T, ['a'])
    
    with pytest.raises(ValueError, match="at least 2 axes"):
        merge_axes(T, [])


def test_merge_axes_invalid_tag_raises():
    """Test that merge_axes raises error for invalid tag."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(-1, 1), Sector(0, 2), Sector(1, 1)))
    T = Tensor.random([idx, idx.flip(), idx], seed=1, itags=['a', 'b', 'c'])
    
    with pytest.raises(ValueError, match="not found"):
        merge_axes(T, ['a', 'invalid_tag'])


def test_merge_axes_invalid_position_raises():
    """Test that merge_axes raises error for invalid position."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(-1, 1), Sector(0, 2), Sector(1, 1)))
    T = Tensor.random([idx, idx.flip()], seed=1, itags=['a', 'b'])
    
    with pytest.raises(ValueError, match="out of range"):
        merge_axes(T, [0, 5])
    
    with pytest.raises(ValueError, match="out of range"):
        merge_axes(T, [-1, 0])


def test_merge_axes_mixed_int_str():
    """Test merge_axes with mixed int and str specifications."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(-1, 1), Sector(0, 2), Sector(1, 1)))
    T = Tensor.random([idx, idx.flip(), idx, idx.flip()], seed=1, itags=['a', 'b', 'c', 'd'])
    
    merged, _ = merge_axes(T, [0, 'b', 2], merged_tag='abc')
    
    assert len(merged.indices) == 2
    assert 'abc' in merged.itags
    assert 'd' in merged.itags


def test_merge_axes_duplicate_axes():
    """Test that merge_axes raises error for duplicate axis specifications."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(-1, 1), Sector(0, 2), Sector(1, 1)))
    T = Tensor.random([idx, idx.flip(), idx], seed=1, itags=['a', 'b', 'c'])
    
    # Specifying same axis twice should raise an error
    with pytest.raises(ValueError, match="ambiguities"):
        merge_axes(T, ['a', 'b', 'a'], merged_tag='ab')


def test_merge_axes_default_merged_tag():
    """Test merge_axes with default merged tag."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(-1, 1), Sector(0, 2), Sector(1, 1)))
    T = Tensor.random([idx, idx.flip(), idx], seed=1, itags=['a', 'b', 'c'])
    
    merged, _ = merge_axes(T, [0, 1])
    
    assert '_merged_' in merged.itags


def test_merge_axes_z2_symmetry():
    """Test merge_axes with Z2 symmetry."""
    group = Z2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx3 = Index(Direction.IN, group, sectors=(Sector(0, 2),))
    
    T = Tensor.random([idx1, idx2, idx3], seed=42, itags=['a', 'b', 'c'])
    
    merged, reshape_map = merge_axes(T, ['a', 'b'], merged_tag='ab')
    
    assert merged.itags == ('ab', 'c')
    assert allclose(split_axis(merged, 0, reshape_map), T, rtol=0, atol=0)


def test_merge_axes_product_group():
    """Test merge_axes with ProductGroup and validate unfusing."""
    u1 = U1Group()
    z2 = Z2Group()
    group = ProductGroup([u1, z2])
    
    idx1 = Index(Direction.OUT, group, sectors=(
        Sector((-2, 0), 1), Sector((-1, 1), 2), Sector((0, 0), 2), Sector((1, 1), 1)))
    idx2 = Index(Direction.OUT, group, sectors=(
        Sector((-1, 0), 1), Sector((0, 0), 1), Sector((1, 1), 2), Sector((2, 0), 1)))
    idx3 = Index(Direction.IN, group, sectors=(
        Sector((-1, 0), 1), Sector((0, 0), 2), Sector((1, 1), 1)))
    
    T = Tensor.random([idx1, idx2, idx3], seed=42, itags=['a', 'b', 'c'])
    
    merged, reshape_map = merge_axes(T, [0, 1], merged_tag='ab')
    
    assert merged.itags == ('ab', 'c')
    
    # Validate splitting restores original
    unmerged = split_axis(merged, 'ab', reshape_map)
    assert unmerged.itags == ('a', 'b', 'c')
    
    # Verify data blocks match
    assert set(T.data.keys()) == set(unmerged.data.keys())
    for key in T.data.keys():
        assert torch.allclose(T.data[key], unmerged.data[key], rtol=1e-10, atol=1e-12)


def test_merge_axes_preserves_dtype():
    """Test that merge_axes preserves tensor dtype."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(-2, 1), Sector(0, 2), Sector(1, 1)))
    
    # Test with complex dtype
    T = Tensor.random([idx, idx.flip(), idx], seed=1, dtype=torch.complex128, itags=['a', 'b', 'c'])
    
    merged, reshape_map = merge_axes(T, [0, 1], merged_tag='ab')
    
    assert merged.dtype == torch.complex128
    assert all(block.dtype == torch.complex128 for block in merged.data.values())
    assert allclose(split_axis(merged, 0, reshape_map), T, rtol=0, atol=0)


def test_merge_axes_rejects_non_axis_type():
    """Test that merge_axes rejects an axis that is neither an int nor a str."""
    group = U1Group()
    idx = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(1, 2)))
    T = Tensor.random([idx, idx.flip()], itags=["a", "b"], seed=11)

    with pytest.raises(TypeError, match="Axis must be int or str"):
        merge_axes(T, [0, 1.5])


def test_merge_axes_every_axis_raises():
    """Test that merge_axes refuses to merge every axis, which would leave one index."""
    group = U1Group()
    idx = Index(Direction.OUT, group, sectors=(Sector(-1, 1), Sector(0, 2), Sector(1, 1)))
    T = Tensor.random([idx, idx.flip()], seed=1, itags=['a', 'b'])

    with pytest.raises(ValueError, match="every axis"):
        merge_axes(T, [0, 1])


# Abelian merge and split: round trips, layout, and reuse of the reshape map

def _abelian_index(group, direction, charges, dims):
    """Build an index of an Abelian group from parallel lists of charges and dims."""
    return Index(direction, group, sectors=tuple(Sector(q, d) for q, d in zip(charges, dims)))


def _abelian_tensor(group_name, seed=0, dtype=torch.float64):
    """Random 5th-order tensor of an Abelian group, with mixed directions."""
    if group_name == "U1":
        group = U1Group()
        charges = [(-1, 0, 1), (-1, 0, 2), (0, 1), (-2, 0, 1), (-1, 0, 1)]
    elif group_name == "Z2":
        group = Z2Group()
        charges = [(0, 1)] * 5
    else:
        group = ProductGroup([U1Group(), Z2Group()])
        charges = [((-1, 1), (0, 0), (1, 1)), ((0, 0), (1, 0)), ((0, 1), (1, 1)),
                   ((-1, 0), (0, 0), (0, 1)), ((0, 0), (1, 1))]
    dims = [(2, 3, 1), (1, 2, 2), (3, 2), (1, 2, 2), (2, 1, 3)]
    directions = [Direction.OUT, Direction.IN, Direction.OUT, Direction.IN, Direction.OUT]
    indices = [
        _abelian_index(group, d, q, n[:len(q)]) for d, q, n in zip(directions, charges, dims)
    ]
    return Tensor.random(indices, seed=seed, dtype=dtype, itags=['a', 'b', 'c', 'd', 'e'])


ABELIAN_GROUPS = ["U1", "Z2", "U1xZ2"]
MERGE_AXES_CASES = [
    pytest.param(['a', 'b'], id="leading-pair"),
    pytest.param(['d', 'e'], id="terminal-pair"),
    pytest.param(['e', 'b'], id="distant-pair"),
    pytest.param(['a', 'c', 'e'], id="three-scattered"),
    pytest.param(['a', 'b', 'c', 'd'], id="leading-four"),
    pytest.param(['b', 'c', 'd', 'e'], id="terminal-four"),
]


@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
@pytest.mark.parametrize("axes", MERGE_AXES_CASES)
@pytest.mark.parametrize("direction", [Direction.OUT, Direction.IN])
def test_merge_split_roundtrip_abelian(group_name, axes, direction):
    """Merging then splitting restores the tensor exactly, with the axes regrouped."""
    T = _abelian_tensor(group_name, seed=7)
    merged, reshape_map = merge_axes(T, axes, merged_tag='m', direction=direction)

    positions = sorted(T.itags.index(tag) for tag in axes)
    rest = [i for i in range(len(T.indices)) if i not in positions]
    assert merged.itags == ('m',) + tuple(T.itags[i] for i in rest)
    assert merged.indices[0].direction == direction
    assert math.isclose(merged.norm(), T.norm(), rel_tol=1e-12)

    unmerged = split_axis(merged, 'm', reshape_map)
    assert unmerged.itags == tuple(T.itags[i] for i in positions + rest)
    assert allclose(unmerged.permute(_inverse(positions + rest)), T, rtol=0, atol=0)


@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
@pytest.mark.parametrize("axes", MERGE_AXES_CASES)
@pytest.mark.parametrize("direction", [Direction.OUT, Direction.IN])
def test_merge_axes_fused_index_matches_combine_indices(group_name, axes, direction):
    """The fused index has the sectors of `combine_indices`, and fills every slot."""
    T = _abelian_tensor(group_name)
    _, reshape_map = merge_axes(T, axes, direction=direction)

    # `combine_indices` follows the convention of the isometry, which faces the
    # merged indices, so it takes them flipped.
    expected = combine_indices(direction, *(idx.flip() for idx in reshape_map.indices))
    assert reshape_map.fused == expected

    # The slots of each fused sector tile it without gaps or overlaps.
    for sector in reshape_map.fused.sectors:
        offset = 0
        for slot in reshape_map.slots_in(sector.charge):
            assert slot.offset == offset
            offset += slot.rows
        assert offset == sector.dim


@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
@pytest.mark.parametrize("axes", [['a', 'b'], ['e', 'b'], ['c', 'd']])
def test_merge_axes_matches_isometry_contraction(group_name, axes):
    """The direct merge of two axes equals contracting with `isometry`, which lays
    out sector pairs the same way, with the first index slowest."""
    T = _abelian_tensor(group_name, seed=3)
    merged, reshape_map = merge_axes(T, axes, merged_tag='m')

    positions = sorted(T.itags.index(tag) for tag in axes)
    first, second = (T.indices[i].flip() for i in positions)
    iso = isometry(first, second, itags=(T.itags[positions[0]], T.itags[positions[1]], 'm'),
                   fused_direction=Direction.OUT)
    expected = contract(iso, T, axes=([0, 1], positions))
    assert expected.indices[0] == reshape_map.fused
    assert allclose(merged, expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
@pytest.mark.parametrize("axes", MERGE_AXES_CASES)
def test_merge_axes_preserves_contractions(group_name, axes):
    """Contracting merged tensors over the fused axis equals contracting the originals."""
    T = _abelian_tensor(group_name, seed=11)
    merged, _ = merge_axes(T, axes)

    positions = sorted(T.itags.index(tag) for tag in axes)
    expected = contract(T, T.conj(), axes=(positions, positions))
    actual = contract(merged, merged.conj(), axes=([0], [0]))
    assert allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
def test_merge_axes_conjugate_layout(group_name):
    """Merging the conjugate into the flipped direction gives the flipped fused index
    with the same layout, so the two merged tensors are conjugates of each other."""
    T = _abelian_tensor(group_name, seed=5, dtype=torch.complex128)
    merged, reshape_map = merge_axes(T, ['a', 'c', 'd'], direction=Direction.OUT)
    merged_conj, reshape_map_conj = merge_axes(T.conj(), ['a', 'c', 'd'], direction=Direction.IN)

    assert reshape_map_conj.fused == reshape_map.fused.flip()

    # Paths hold direction-adjusted totals and differ; the row layout does not.
    def layout(f):
        return [(s.charges, s.dims, s.fused_charge, s.offset) for s in f.slots]

    assert layout(reshape_map_conj) == layout(reshape_map)
    assert allclose(merged_conj, merged.conj(), rtol=0, atol=0)


@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
def test_split_axis_flipped_fused_index(group_name):
    """Splitting along the flipped fused index restores flipped indices."""
    T = _abelian_tensor(group_name, seed=9, dtype=torch.complex128)
    merged, reshape_map = merge_axes(T, ['b', 'd'])

    unmerged_conj = split_axis(merged.conj(), 0, reshape_map)
    assert unmerged_conj.indices[:2] == tuple(idx.flip() for idx in reshape_map.indices)

    order = [1, 3, 0, 2, 4]
    assert allclose(unmerged_conj.permute(_inverse(order)), T.conj(), rtol=0, atol=0)


@pytest.mark.parametrize("group_name", ABELIAN_GROUPS)
@pytest.mark.parametrize("mode", ["SVD", "UR", "QR"])
def test_split_axis_on_decomposition_factor(group_name, mode):
    """One reshape map splits any tensor carrying the fused index, such as a
    factor of a decomposition of the merged tensor."""
    T = _abelian_tensor(group_name, seed=13)
    merged, reshape_map = merge_axes(T, ['a', 'c', 'e'], merged_tag='ace')

    factors = decomp(merged, 0, mode=mode)
    left = split_axis(factors[0], 'ace', reshape_map)
    assert left.itags[:3] == ('a', 'c', 'e')

    rebuilt = left
    for factor in factors[1:]:
        rebuilt = contract(rebuilt, factor)
    order = [0, 2, 4, 1, 3]
    assert allclose(rebuilt.permute(_inverse(order)), T, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("mode", ["SVD", "UR", "QR"])
def test_decomp_over_merged_axes_has_no_zero_blocks(mode):
    """A combination of sectors that the tensor lacks leaves no block in the first
    factor of a decomposition over several axes, though its fused sector exists."""
    group = U1Group()
    a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    c = Index(Direction.IN, group, sectors=(Sector(0, 3), Sector(1, 3), Sector(2, 3)))
    T = Tensor.random([a, a, c], seed=0, itags=['a', 'b', 'c'])
    for key in [key for key in T.data if key[:2] == (1, 0)]:
        del T.data[key]

    factors = decomp(T, ['a', 'b'], mode=mode)
    assert all(key[:2] != (1, 0) for key in factors[0].data)
    rebuilt = factors[0]
    for factor in factors[1:]:
        rebuilt = contract(rebuilt, factor)
    assert allclose(rebuilt, T, rtol=1e-10, atol=1e-12)


def test_decomp_has_no_spurious_zero_singular_values():
    """Rows of a combination of sectors that the tensor lacks do not count towards the
    rank of a sector, so the bond holds no singular value that is zero by symmetry."""
    group = U1Group()
    a = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 2)))
    c = Index(Direction.IN, group, sectors=(Sector(0, 6), Sector(1, 6), Sector(2, 6)))
    T = Tensor.random([a, a, c], seed=0, itags=['a', 'b', 'c'])
    for key in [key for key in T.data if key[:2] == (1, 0)]:
        del T.data[key]

    U, S, Vh = decomp(T, ['a', 'b'], mode="SVD", flow="<<")

    # Each fused sector keeps the 4 rows of the one combination present in it,
    # where the full layout would give the sector of charge 1 a rank of 6.
    assert U.indices[-1].sector_dim_map() == {0: 4, 1: 4, 2: 4}
    singular_values = torch.cat([torch.diagonal(block) for block in S.data.values()])
    assert singular_values.min() > 1e-8 * singular_values.max()
    assert allclose(contract(U, contract(S, Vh)), T, rtol=1e-10, atol=1e-12)


def test_decomp_has_no_spurious_zero_singular_values_generic():
    """The columns of an SU(2) decomposition hold only the fusion channels that the
    tensor fills, so the bond holds no singular value that is zero by symmetry."""
    group = SU2Group()
    a = Index(Direction.OUT, group, sectors=(Sector(0, 4), Sector(2, 4)))
    b = Index(Direction.IN, group, sectors=(Sector(1, 1),))
    c = Index(Direction.IN, group, sectors=(Sector(1, 1), Sector(3, 1)))
    T = Tensor.random([a, b, c], seed=0, itags=['a', 'b', 'c'])
    for key in [key for key in T.data if key[1:] == (1, 3)]:
        del T.data[key]
        del T.intw[key]

    U, S, Vh = decomp(T, 'a', mode="SVD", flow="<<")

    # Spin 1 pairs with the single column of the channel 1/2 x 1/2, where the full
    # layout would add the column of the channel 1/2 x 3/2 that the tensor lacks.
    assert U.indices[-1].sector_dim_map() == {0: 1, 2: 1}
    singular_values = torch.cat([torch.diagonal(block[..., 0]) for block in S.data.values()])
    assert singular_values.min() > 1e-8 * singular_values.max()
    assert_physical_tensors_equal(T, contract(U, contract(S, Vh)))


def test_split_axis_middle_position():
    """The restored axes take the place of the split axis when it is not first."""
    T = _abelian_tensor("U1", seed=17)
    merged, reshape_map = merge_axes(T, ['b', 'd'], merged_tag='bd')
    moved = merged.permute([1, 2, 0, 3])
    assert moved.itags == ('a', 'c', 'bd', 'e')

    unmerged = split_axis(moved, 'bd', reshape_map)
    assert unmerged.itags == ('a', 'c', 'b', 'd', 'e')
    assert allclose(unmerged.permute([0, 2, 1, 3, 4]), T, rtol=0, atol=0)


def test_split_axis_rejects_foreign_index():
    """split_axis refuses an axis whose index is not the fused index or its flip."""
    T = _abelian_tensor("U1")
    merged, reshape_map = merge_axes(T, ['a', 'b'])

    with pytest.raises(ValueError, match="does not carry the fused index"):
        split_axis(merged, 1, reshape_map)


@pytest.mark.parametrize("axes", [['a', 'b'], ['d', 'e'], ['a', 'c', 'e']])
def test_merge_and_split_own_their_storage(axes):
    """Neither the merged nor the split tensor aliases the blocks of its input."""
    T = _abelian_tensor("U1")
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


def test_merge_split_autograd_abelian():
    """Gradients flow through merging and splitting unchanged."""
    with torch.enable_grad():
        T = _abelian_tensor("U1", seed=19)
        T.requires_grad = True

        merged, reshape_map = merge_axes(T, ['a', 'c', 'd'])
        unmerged = split_axis(merged, 0, reshape_map)
        loss = sum((block ** 2).sum() for block in unmerged.data.values())
        loss.backward()

    for block in T.data.values():
        assert torch.allclose(block.grad, 2 * block.detach())


def test_reshape_map_is_reusable_across_tensors():
    """A reshape map built for one tensor splits another merged over the same indices."""
    A = _abelian_tensor("U1", seed=21)
    B = _abelian_tensor("U1", seed=22)
    merged_a, reshape_map_a = merge_axes(A, ['a', 'b'])
    merged_b, reshape_map_b = merge_axes(B, ['a', 'b'])

    assert reshape_map_a == reshape_map_b
    assert allclose(split_axis(merged_b, 0, reshape_map_a), B, rtol=0, atol=0)


def _inverse(order):
    """Inverse of a permutation given as a list."""
    inverse = [0] * len(order)
    for i, j in enumerate(order):
        inverse[j] = i
    return inverse


# SU(2) merge_axes tests

def test_merge_axes_su2_basic():
    """Test basic merge_axes with a 3rd-order SU(2) tensor."""
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(1, 2), Sector(2, 3)))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 3), Sector(3, 2)))
    idx3 = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(2, 3)))

    T = Tensor.random([idx1, idx2, idx3], seed=1, itags=['a', 'b', 'c'])
    populate_random_weights(T, seed=1)

    merged, reshape_map = merge_axes(T, [0, 1], merged_tag='ab')

    # Merged tensor has 2 indices (fused + free)
    assert len(merged.indices) == 2
    assert 'ab' in merged.itags
    assert 'c' in merged.itags

    # SU(2) tensor: intw must be populated
    assert merged.intw is not None
    assert len(merged.intw) > 0

    assert merged.indices[0] == reshape_map.fused


def test_merge_axes_su2_unfuse_roundtrip():
    """Test that split_axis recovers the same physical SU(2) tensor.

    For non-Abelian tensors the merge→unmerge may produce a different
    user-chosen outer multiplicity (num_components) while the physical content
    R@W stays identical. We verify this with both norm equality and
    assert_physical_tensors_equal.
    """
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(1, 2), Sector(2, 3)))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 3), Sector(3, 2)))
    idx3 = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(2, 3)))

    T = Tensor.random([idx1, idx2, idx3], seed=2, itags=['a', 'b', 'c'])
    populate_random_weights(T, seed=2)
    original_norm = T.norm()

    merged, reshape_map = merge_axes(T, [0, 1], merged_tag='ab')
    unmerged = split_axis(merged, 0, reshape_map)

    assert len(unmerged.indices) == 3
    assert set(unmerged.itags) == {'a', 'b', 'c'}

    # Norm preserved
    assert math.isclose(original_norm, unmerged.norm(), rel_tol=1e-12, abs_tol=1e-15)

    # Permute unmerged to match T's axis order, then compare physical tensors
    # block-by-block. Physical equality (R@W) holds even when num_components
    # differs between the two representations.
    tag_to_pos = {tag: i for i, tag in enumerate(unmerged.itags)}
    perm = [tag_to_pos[tag] for tag in T.itags]
    unmerged.permute(perm, in_place=True)
    assert_physical_tensors_equal(T, unmerged)


def test_merge_axes_su2_norm_preserved():
    """Test that merge_axes preserves the SU(2) tensor norm."""
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(1, 2), Sector(2, 3)))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 3), Sector(3, 2)))
    idx3 = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(2, 3)))

    T = Tensor.random([idx1, idx2, idx3], seed=3, itags=['a', 'b', 'c'])
    populate_random_weights(T, seed=3)
    original_norm = T.norm()

    merged, _ = merge_axes(T, [0, 1], merged_tag='ab')
    merged_norm = merged.norm()

    assert math.isclose(original_norm, merged_norm, rel_tol=1e-12, abs_tol=1e-15)


def test_merge_axes_su2_4th_order():
    """Test merge_axes on a 4th-order SU(2) tensor (non-trivial outer multiplicity)."""
    group = SU2Group()
    idx1 = Index(Direction.OUT, group, sectors=(Sector(1, 2), Sector(2, 3)))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 3), Sector(2, 2)))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 2)))
    idx4 = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(2, 3)))

    T = Tensor.random([idx1, idx2, idx3, idx4], seed=4, itags=['a', 'b', 'c', 'd'])
    populate_random_weights(T, seed=4)
    original_norm = T.norm()

    # Merge first three axes
    merged, reshape_map = merge_axes(T, [0, 1, 2], merged_tag='abc')

    assert len(merged.indices) == 2
    assert 'abc' in merged.itags
    assert merged.intw is not None

    # Roundtrip
    unmerged = split_axis(merged, 0, reshape_map)
    assert len(unmerged.indices) == 4

    assert math.isclose(original_norm, unmerged.norm(), rel_tol=1e-12, abs_tol=1e-15)

    tag_to_pos = {tag: i for i, tag in enumerate(unmerged.itags)}
    perm = [tag_to_pos[tag] for tag in T.itags]
    unmerged.permute(perm, in_place=True)
    assert_physical_tensors_equal(T, unmerged)


def test_merge_axes_su2_non_first_axes():
    """Test merge_axes on SU(2) when merging axes that are not at positions [0,1]."""
    group = SU2Group()
    idx1 = Index(Direction.IN, group, sectors=(Sector(0, 1), Sector(2, 3)))
    idx2 = Index(Direction.OUT, group, sectors=(Sector(1, 2), Sector(2, 3)))
    idx3 = Index(Direction.OUT, group, sectors=(Sector(1, 3), Sector(3, 2)))

    T = Tensor.random([idx1, idx2, idx3], seed=5, itags=['a', 'b', 'c'])
    populate_random_weights(T, seed=5)
    original_norm = T.norm()

    # Merge the last two axes (positions 1 and 2)
    merged, reshape_map = merge_axes(T, [1, 2], merged_tag='bc')

    assert len(merged.indices) == 2
    assert 'a' in merged.itags
    assert 'bc' in merged.itags
    assert merged.intw is not None

    # Norm must be preserved regardless of which axes are fused
    assert math.isclose(original_norm, merged.norm(), rel_tol=1e-12, abs_tol=1e-15)

    # Roundtrip
    unmerged = split_axis(merged, 0, reshape_map)
    assert len(unmerged.indices) == 3

    assert math.isclose(original_norm, unmerged.norm(), rel_tol=1e-12, abs_tol=1e-15)

    tag_to_pos = {tag: i for i, tag in enumerate(unmerged.itags)}
    perm = [tag_to_pos[tag] for tag in T.itags]
    unmerged.permute(perm, in_place=True)
    assert_physical_tensors_equal(T, unmerged)


def test_merge_axes_su2_product_group():
    """Test merge_axes with a U1×SU2 ProductGroup tensor."""
    u1 = U1Group()
    su2 = SU2Group()
    group = ProductGroup([u1, su2])

    idx1 = Index(Direction.OUT, group, sectors=(Sector((-1, 1), 2), Sector((0, 2), 3)))
    idx2 = Index(Direction.OUT, group, sectors=(Sector((0, 1), 2), Sector((1, 2), 2)))
    idx3 = Index(Direction.IN, group, sectors=(Sector((-1, 0), 1), Sector((0, 2), 3)))

    T = Tensor.random([idx1, idx2, idx3], seed=6, itags=['a', 'b', 'c'])
    populate_random_weights(T, seed=6)
    original_norm = T.norm()

    merged, reshape_map = merge_axes(T, [0, 1], merged_tag='ab')

    assert len(merged.indices) == 2
    assert merged.intw is not None

    # Norm preserved
    assert math.isclose(original_norm, merged.norm(), rel_tol=1e-12, abs_tol=1e-15)

    # Roundtrip
    unmerged = split_axis(merged, 0, reshape_map)
    assert len(unmerged.indices) == 3

    assert math.isclose(original_norm, unmerged.norm(), rel_tol=1e-12, abs_tol=1e-15)

    tag_to_pos = {tag: i for i, tag in enumerate(unmerged.itags)}
    perm = [tag_to_pos[tag] for tag in T.itags]
    unmerged.permute(perm, in_place=True)
    assert_physical_tensors_equal(T, unmerged)


# Generic merge and split: round trips, agreement with the isometry, and reuse

def _generic_tensor(group_name, seed=0, dtype=torch.float64):
    """Random 5th-order tensor of a generic group, with mixed directions and
    several components per block."""
    if group_name == "SU2":
        group = SU2Group()
        charges = [(0, 1), (1, 2), (0, 1, 2), (1, 3), (0, 2)]
    elif group_name == "U1xSU2":
        group = ProductGroup([U1Group(), SU2Group()])
        charges = [((0, 0), (1, 1)), ((0, 1), (-1, 1), (1, 2)), ((0, 0), (1, 1), (0, 2)),
                   ((-1, 1), (0, 2)), ((0, 1), (1, 0))]
    else:
        group = ProductGroup([Z2Group(), SU2Group()])
        charges = [((0, 0), (1, 1)), ((0, 1), (1, 2)), ((0, 0), (1, 1), (0, 2)),
                   ((1, 1), (0, 3)), ((0, 1), (1, 0))]
    dims = [(2, 1, 2), (1, 2, 1), (2, 1, 1), (1, 2), (2, 1)]
    directions = [Direction.OUT, Direction.IN, Direction.OUT, Direction.IN, Direction.OUT]
    indices = [
        Index(d, group, sectors=tuple(Sector(q, n) for q, n in zip(qs, ns)))
        for d, qs, ns in zip(directions, charges, dims)
    ]
    T = Tensor.random(indices, seed=seed, dtype=dtype, itags=['a', 'b', 'c', 'd', 'e'])
    populate_random_weights(T, seed=seed, min_components=1, max_components=4)
    if dtype.is_complex:
        # Intertwiner weights are real at any dtype; conjugation relies on it.
        for key, bridge in T.intw.items():
            T.intw[key] = Bridge(bridge.cgspec, bridge.weights.real.to(dtype))
    assert T.data, "the drawn tensor must have blocks"
    return T


GENERIC_GROUPS = ["SU2", "U1xSU2", "Z2xSU2"]


@pytest.mark.parametrize("group_name", ABELIAN_GROUPS + GENERIC_GROUPS)
@pytest.mark.parametrize("axes", [['a', 'b'], ['e', 'b'], ['b', 'c', 'd', 'e']])
def test_merge_axes_compact_lays_out_filled_slots_only(group_name, axes):
    """A compact merge leaves out the slots of a combination of sectors that the
    tensor lacks, and still splits back to the tensor."""
    if group_name in ABELIAN_GROUPS:
        T = _abelian_tensor(group_name, seed=19)
    else:
        T = _generic_tensor(group_name, seed=19)
    positions = sorted(T.itags.index(tag) for tag in axes)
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
    rest = [i for i in range(len(T.indices)) if i not in positions]
    unmerged.permute(_inverse(positions + rest), in_place=True)
    if T.intw is None:
        assert allclose(unmerged, T, rtol=0, atol=0)
    else:
        assert_physical_tensors_equal(T, unmerged)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("axes", MERGE_AXES_CASES)
@pytest.mark.parametrize("direction", [Direction.OUT, Direction.IN])
def test_merge_split_roundtrip_generic(group_name, axes, direction):
    """Merging then splitting restores the physical tensor, with the axes regrouped."""
    T = _generic_tensor(group_name, seed=7)
    merged, reshape_map = merge_axes(T, axes, merged_tag='m', direction=direction)

    positions = sorted(T.itags.index(tag) for tag in axes)
    rest = [i for i in range(len(T.indices)) if i not in positions]
    assert merged.itags == ('m',) + tuple(T.itags[i] for i in rest)
    assert math.isclose(merged.norm(), T.norm(), rel_tol=1e-10)

    unmerged = split_axis(merged, 'm', reshape_map)
    assert unmerged.itags == tuple(T.itags[i] for i in positions + rest)
    unmerged.permute(_inverse(positions + rest), in_place=True)
    assert_physical_tensors_equal(T, unmerged)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("axes", MERGE_AXES_CASES)
def test_split_merge_roundtrip_generic(group_name, axes):
    """Splitting then merging restores a tensor that carries the fused index, also
    when its blocks have more components than an output block can hold."""
    T = _generic_tensor(group_name)
    U, reshape_map = merge_axes(T, axes, merged_tag='m')
    populate_random_weights(U, seed=31, min_components=3, max_components=6)

    split = split_axis(U, 'm', reshape_map)
    remerged, _ = merge_axes(split, list(reshape_map.itags), merged_tag='m')
    assert remerged.indices[0] == reshape_map.fused
    assert_physical_tensors_equal(U, remerged)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("axes", [['a', 'b'], ['e', 'b'], ['c', 'd']])
def test_merge_axes_matches_isometry_contraction_generic(group_name, axes):
    """The direct merge of two axes equals contracting with `isometry`, which lays
    out sector pairs and their channels the same way."""
    T = _generic_tensor(group_name, seed=3)
    merged, reshape_map = merge_axes(T, axes, merged_tag='m')

    positions = sorted(T.itags.index(tag) for tag in axes)
    first, second = (T.indices[i].flip() for i in positions)
    iso = isometry(first, second, itags=(T.itags[positions[0]], T.itags[positions[1]], 'm'),
                   fused_direction=Direction.OUT)
    expected = contract(iso, T, axes=([0, 1], positions))
    assert expected.indices[0] == reshape_map.fused
    assert allclose(merged, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("axes", MERGE_AXES_CASES)
def test_merge_axes_fused_index_matches_chained_isometry(group_name, axes):
    """The fused index has the sectors of a chain of `isometry`, whose layout
    differs but whose sector dimensions cannot."""
    T = _generic_tensor(group_name)
    _, reshape_map = merge_axes(T, axes, direction=Direction.IN)
    tags = reshape_map.itags + ('o',)
    chain = _chained_isometry(list(reshape_map.indices), tags, Direction.IN)
    assert reshape_map.fused == chain.indices[-1]


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("axes", MERGE_AXES_CASES)
def test_merge_axes_preserves_contractions_generic(group_name, axes):
    """Contracting merged tensors over the fused axis equals contracting the originals."""
    T = _generic_tensor(group_name, seed=11)
    merged, _ = merge_axes(T, axes)

    positions = sorted(T.itags.index(tag) for tag in axes)
    expected = contract(T, T.conj(), axes=(positions, positions))
    actual = contract(merged, merged.conj(), axes=([0], [0]))
    assert allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_merge_axes_outer_multiplicity_su2():
    """Three spin-1/2 indices reach spin 1/2 along two paths, which take separate
    rows of the fused sector and separate rows of the isometry weights."""
    group = SU2Group()
    half = Index(Direction.OUT, group, sectors=(Sector(1, 2),))
    out = Index(Direction.IN, group, sectors=(Sector(1, 3), Sector(3, 1)))
    T = Tensor.random([half, half, half, out], seed=5, itags=['a', 'b', 'c', 'd'])
    populate_random_weights(T, seed=5, min_components=2, max_components=3)

    merged, reshape_map = merge_axes(T, ['a', 'b', 'c'])
    paths = reshape_map.slots_in(1)
    assert [slot.path for slot in paths] == [(0, 1), (2, 1)]
    assert [slot.component for slot in paths] == [0, 1]
    assert [slot.offset for slot in paths] == [0, 8]
    assert reshape_map.fused.sector_dim_map() == {1: 16, 3: 8}
    assert reshape_map.isometry_bridge((1, 1, 1), 1).weights.shape[0] == 2

    unmerged = split_axis(merged, 0, reshape_map)
    assert_physical_tensors_equal(T, unmerged)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_merge_axes_conjugate_layout_generic(group_name):
    """Merging the conjugate into the flipped direction gives the conjugate of the
    merged tensor, over the flipped fused index."""
    T = _generic_tensor(group_name, seed=5, dtype=torch.complex128)
    merged, reshape_map = merge_axes(T, ['a', 'c', 'd'], direction=Direction.OUT)
    merged_conj, reshape_map_conj = merge_axes(T.conj(), ['a', 'c', 'd'], direction=Direction.IN)

    assert reshape_map_conj.fused == reshape_map.fused.flip()
    assert allclose(merged_conj, merged.conj(), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("axes", MERGE_AXES_CASES)
@pytest.mark.parametrize("direction", [Direction.OUT, Direction.IN])
def test_merge_both_sides_of_contraction_generic(group_name, axes, direction):
    """Merging the contracted axes of each side, independently and into opposite
    directions, leaves the contraction unchanged."""
    T = _generic_tensor(group_name, seed=23, dtype=torch.complex128)
    S = _generic_tensor(group_name, seed=24, dtype=torch.complex128)
    merged_t, _ = merge_axes(T, axes, direction=direction)
    merged_s, _ = merge_axes(S.conj(), axes, direction=direction.reverse())

    positions = sorted(T.itags.index(tag) for tag in axes)
    expected = contract(T, S.conj(), axes=(positions, positions))
    actual = contract(merged_t, merged_s, axes=([0], [0]))
    assert allclose(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("axes", MERGE_AXES_CASES)
def test_split_axis_environment_generic(group_name, axes):
    """Splitting both fused axes of `merged @ merged.conj()` gives `T @ T.conj()`."""
    T = _generic_tensor(group_name, seed=29, dtype=torch.complex128)
    merged, reshape_map = merge_axes(T, axes)
    positions = sorted(T.itags.index(tag) for tag in axes)
    rest = [i for i in range(len(T.indices)) if i not in positions]

    others = list(range(1, len(merged.indices)))
    environment = contract(merged, merged.conj(), axes=(others, others))
    split = split_axis(split_axis(environment, 0, reshape_map), len(positions), reshape_map)
    assert allclose(split, contract(T, T.conj(), axes=(rest, rest)), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
def test_split_axis_flipped_fused_index_generic(group_name):
    """Splitting along the flipped fused index restores the conjugate."""
    T = _generic_tensor(group_name, seed=9, dtype=torch.complex128)
    merged, reshape_map = merge_axes(T, ['b', 'd'])

    unmerged_conj = split_axis(merged.conj(), 0, reshape_map)
    assert unmerged_conj.indices[:2] == tuple(idx.flip() for idx in reshape_map.indices)
    unmerged_conj.permute(_inverse([1, 3, 0, 2, 4]), in_place=True)
    assert_physical_tensors_equal(T.conj(), unmerged_conj)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("mode", ["SVD", "UR", "QR"])
def test_split_axis_on_decomposition_factor_generic(group_name, mode):
    """One reshape map splits a factor of a decomposition of the merged tensor."""
    T = _generic_tensor(group_name, seed=13)
    merged, reshape_map = merge_axes(T, ['a', 'c', 'e'], merged_tag='ace')

    factors = decomp(merged, 0, mode=mode)
    left = split_axis(factors[0], 'ace', reshape_map)
    assert left.itags[:3] == ('a', 'c', 'e')

    rebuilt = left
    for factor in factors[1:]:
        rebuilt = contract(rebuilt, factor)
    rebuilt.permute(_inverse([0, 2, 4, 1, 3]), in_place=True)
    assert allclose(rebuilt, T, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("mode", ["SVD", "UR", "QR"])
def test_split_axis_on_right_factor_generic(group_name, mode):
    """The fused axis of the right factor of a decomposition is its terminal one."""
    T = _generic_tensor(group_name, seed=37)
    merged, reshape_map = merge_axes(T, ['b', 'd', 'e'], merged_tag='bde')

    factors = decomp(merged, ['a', 'c'], mode=mode)
    right = factors[-1]
    assert right.itags[-1] == 'bde'
    right = split_axis(right, 'bde', reshape_map)
    assert right.itags[-3:] == ('b', 'd', 'e')

    rebuilt = factors[0]
    for factor in factors[1:-1]:
        rebuilt = contract(rebuilt, factor)
    rebuilt = contract(rebuilt, right)
    order = [rebuilt.itags.index(tag) for tag in T.itags]
    rebuilt.permute(order, in_place=True)
    assert allclose(rebuilt, T, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("position", [0, 1, -1], ids=["leading", "second", "terminal"])
@pytest.mark.parametrize("axes", [['b', 'd'], ['a', 'b', 'e']], ids=["pair", "triple"])
def test_split_axis_at_every_position_generic(group_name, position, axes):
    """The restored axes take the place of the split axis wherever it is, with
    the recoupling that moving them there requires."""
    T = _generic_tensor(group_name, seed=17)
    merged, reshape_map = merge_axes(T, axes, merged_tag='m')
    position %= len(merged.indices)
    rest = list(range(1, len(merged.indices)))
    moved = merged.permute(rest[:position] + [0] + rest[position:])
    assert moved.itags[position] == 'm'

    unmerged = split_axis(moved, 'm', reshape_map)
    n = len(axes)
    assert unmerged.itags[position:position + n] == reshape_map.itags
    unmerged.permute([unmerged.itags.index(tag) for tag in T.itags], in_place=True)
    assert_physical_tensors_equal(T, unmerged)


def _physical_square_sum(tensor):
    """Sum of squares of the physical blocks `R @ W`, a function of the tensor
    alone and not of its gauge."""
    return sum(
        ((block.flatten(0, -2) @ tensor.intw[key].weights).abs() ** 2).sum()
        for key, block in tensor.data.items()
    )


def test_merge_split_autograd_generic():
    """Gradients flow through merging and splitting for a generic group."""
    with torch.enable_grad():
        T = _generic_tensor("U1xSU2", seed=19)
        T.requires_grad = True
        blocks = list(T.data.values())

        merged, reshape_map = merge_axes(T, ['a', 'c', 'd'])
        unmerged = split_axis(merged, 0, reshape_map)
        unmerged.permute(_inverse([0, 2, 3, 1, 4]), in_place=True)
        through = torch.autograd.grad(_physical_square_sum(unmerged), blocks)
        direct = torch.autograd.grad(_physical_square_sum(T), blocks)

    for g_through, g_direct in zip(through, direct):
        assert torch.allclose(g_through, g_direct, rtol=1e-8, atol=1e-10)


# Generic merge against isometries, for three axes and more

def _dense_isometry(reshape_map, dtype=torch.float64):
    """Materialize the isometry of a reshape map by splitting an identity.

    The result has the fused index first, tagged 'm', followed by the merged
    indices flipped, so contracting it with a tensor over the merged axes
    merges them."""
    eye = identity(reshape_map.fused, itags=('m', 'x'), dtype=dtype)
    return split_axis(eye, 'x', reshape_map)


def _chained_isometry(indices, itags, direction, dtype=torch.float64):
    """Fuse `indices` by contracting 2-to-1 isometries one after another.

    This builds an isometry independently of `ReshapeMap`, data included: the
    intertwiners combine through `contract` and the rows are laid out by each
    fusion step in turn, so the layout differs from the one of the map."""
    n = len(indices)
    chain = isometry(indices[0].flip(), indices[1].flip(), dtype=dtype,
                     itags=(itags[0], itags[1], '_f1_'),
                     fused_direction=direction if n == 2 else Direction.OUT)
    for i in range(2, n):
        step = isometry(chain.indices[-1].flip(), indices[i].flip(), dtype=dtype,
                        itags=(f'_f{i - 1}_', itags[i], f'_f{i}_'),
                        fused_direction=direction if i == n - 1 else Direction.OUT)
        chain = contract(chain, step, axes=(len(chain.indices) - 1, 0))
    chain.retag({f'_f{n - 1}_': itags[n]})
    return chain


def _assert_matches_isometries(T, axes, direction):
    """Check the direct merge against `isometry_n` and against a chain of `isometry`.

    `isometry_n` is the dense form of the map, so contracting with it gives the
    merged tensor exactly, and so does splitting an identity. The chain fuses
    the same indices into the same sectors with another layout, so it differs
    from `isometry_n` by a unitary `U` on the fused index, and the merged
    tensors differ by `U` too."""
    merged, reshape_map = merge_axes(T, axes, merged_tag='m', direction=direction)
    positions = sorted(T.itags.index(tag) for tag in axes)
    n = len(positions)
    merged_indices = [T.indices[i] for i in positions]
    P = isometry_n(merged_indices, dtype=T.dtype, itags=reshape_map.itags + ('m',),
                   direction=direction)
    assert allclose(contract(P, T, axes=(list(range(n)), positions)), merged,
                    rtol=1e-10, atol=1e-12)
    split_eye = _dense_isometry(reshape_map, dtype=T.dtype)
    assert allclose(split_eye.permute(list(range(1, n + 1)) + [0]), P, rtol=1e-10, atol=1e-12)

    chain = _chained_isometry(merged_indices, reshape_map.itags + ('o',), direction, T.dtype)
    U = contract(chain, P.conj(), axes=(list(range(n)), list(range(n))))
    assert U.itags == ('o', 'm')
    assert allclose(contract(U, U.conj(), axes=([1], [1])),
                    identity(chain.indices[-1], itags=('o', 'o'), dtype=T.dtype),
                    rtol=1e-10, atol=1e-12)
    expected = contract(chain, T, axes=(list(range(n)), positions))
    assert allclose(contract(U, merged, axes=([1], [0])), expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("group_name", GENERIC_GROUPS)
@pytest.mark.parametrize("axes", [['a', 'c', 'e'], ['c', 'd', 'e'], ['a', 'b', 'c', 'd'],
                                  ['b', 'c', 'd', 'e']],
                         ids=["three-scattered", "terminal-three", "leading-four", "terminal-four"])
@pytest.mark.parametrize("direction", [Direction.OUT, Direction.IN])
def test_merge_axes_matches_isometries_generic(group_name, axes, direction):
    """The direct merge of three or four axes equals contracting with `isometry_n`,
    and with a chain of `isometry` up to a unitary on the fused index."""
    _assert_matches_isometries(_generic_tensor(group_name, seed=41), axes, direction)


# Generic merge at high order: seven indices, spins up to 2, up to six merged.
# Few blocks, but large outer multiplicities and long chains of fusion paths.

HIGH_ORDER_TAGS = ['a', 'b', 'c', 'd', 'e', 'f', 'g']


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


HIGH_ORDER_CASES = [
    pytest.param(['a', 'b', 'c'], id="leading-three"),
    pytest.param(['e', 'f', 'g'], id="terminal-three"),
    pytest.param(['a', 'd', 'g'], id="ends-and-middle"),
    pytest.param(['b', 'c', 'e', 'f'], id="inner-four"),
    pytest.param(['a', 'b', 'c', 'd', 'e', 'f'], id="leading-six"),
    pytest.param(['b', 'c', 'd', 'e', 'f', 'g'], id="terminal-six"),
]


@pytest.mark.parametrize("axes", HIGH_ORDER_CASES)
@pytest.mark.parametrize("direction", [Direction.OUT, Direction.IN])
def test_merge_split_roundtrip_high_order(axes, direction):
    """Merging up to six of seven axes and splitting them back restores the tensor,
    whether the restored axes land first or, after a permutation, last."""
    T = _high_order_tensor(seed=43)
    merged, reshape_map = merge_axes(T, axes, merged_tag='m', direction=direction)
    assert math.isclose(merged.norm(), T.norm(), rel_tol=1e-10)

    for position in (0, len(merged.indices) - 1):
        rest = list(range(1, len(merged.indices)))
        moved = merged.permute(rest[:position] + [0] + rest[position:])
        unmerged = split_axis(moved, 'm', reshape_map)
        unmerged.permute([unmerged.itags.index(tag) for tag in T.itags], in_place=True)
        assert_physical_tensors_equal(T, unmerged)


@pytest.mark.parametrize("axes", HIGH_ORDER_CASES)
def test_split_merge_roundtrip_high_order(axes):
    """Splitting a tensor with many components per block and merging it back."""
    U, reshape_map = merge_axes(_high_order_tensor(), axes, merged_tag='m')
    populate_random_weights(U, seed=47, min_components=3, max_components=6)
    remerged, _ = merge_axes(split_axis(U, 'm', reshape_map), list(reshape_map.itags),
                             merged_tag='m')
    assert_physical_tensors_equal(U, remerged)


@pytest.mark.parametrize("axes", [['a', 'b', 'c'], ['a', 'd', 'g'], ['b', 'c', 'd', 'e', 'f', 'g']],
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


@pytest.mark.parametrize("axes", [['a', 'b', 'c'], ['a', 'd', 'g'], ['b', 'c', 'e', 'f']],
                         ids=["leading-three", "ends-and-middle", "inner-four"])
def test_merge_axes_matches_isometries_high_order(axes):
    """Against `isometry_n` and a chain of `isometry` at high order. The
    dense isometries this needs grow too fast for merges of more axes, which the
    tests above cover through their round trips and contractions."""
    _assert_matches_isometries(_high_order_tensor(seed=59), axes, Direction.OUT)
