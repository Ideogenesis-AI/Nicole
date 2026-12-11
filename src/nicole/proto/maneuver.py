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


"""Standalone tensor maneuvers for structural and/or algebraic operations.

This module provides functional tensor maneuvers covering numerical equality,
conjugation, axis reordering, block selection, direct sums, diagonal matrix
construction, matrix inversion, and axis merging.

Functions
---------
allclose(A, B, rtol=1e-5, atol=1e-8)
    Return True if two tensors are numerically equal within the given tolerances.
conj(tensor)
    Return a new tensor with conjugated data and flipped index directions.
permute(tensor, order)
    Return a new tensor with permuted axes according to the provided order.
transpose(tensor, *order)
    Return a new tensor with transposed axes; defaults to reversing axis order.
filter_blocks(tensor, block_indices)
    Return a new tensor containing only the specified blocks with pruned sectors.
oplus(A, B, axes=None)
    Direct sum of two tensors with selective axis merging.
diag(S_blocks, bond_index, itags=None, dtype=None)
    Convert diagonal blocks (from SVD or eig) into a diagonal matrix tensor.
inv(tensor)
    Invert a diagonal matrix tensor.
merge_axes(tensor, axes, merged_tag=None, direction=OUT)
    Merge multiple tensor axes into one using isometry fusion, returning both
    the merged tensor and conjugate isometry for potential unfusing.
capcup(A, axis_a, B, axis_b)
    Invert both directions of a contraction pair (bond) between two tensors,
    applying Frobenius-Schur phase corrections to B for SU(2) tensors.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple, Union, Optional

import torch

from .blocks import BlockKey, BlockSchema
from .index import Index
from .tensor import Tensor
from .typing import Charge, Direction, Sector
from .typing import normalize_dtype_for_device
from .typing import promote_tensors
from .symmetry import delegate as dg


def allclose(A: Tensor, B: Tensor, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    """Return True if two tensors are numerically equal within the given tolerances.

    For Abelian tensors, compares each dense block with `torch.allclose`.
    For generic tensors, compares the physical tensors `R @ W` block-by-block,
    which is gauge-invariant with respect to the reduced representation.

    Parameters
    ----------
    A:
        First tensor.
    B:
        Second tensor.
    rtol:
        Relative tolerance passed to `torch.allclose`. Default: 1e-5.
    atol:
        Absolute tolerance passed to `torch.allclose`. Default: 1e-8.

    Returns
    -------
    bool
        `True` if all blocks are numerically equal within the given tolerances
        and the two tensors share the same index structure and block keys.
        `False` otherwise.

    Raises
    ------
    TypeError
        If either argument is not a `Tensor`.
    ValueError
        If the tensors have incompatible index structures.
    """
    if not isinstance(A, Tensor) or not isinstance(B, Tensor):
        raise TypeError(f"allclose requires two Tensor arguments, got {type(A)} and {type(B)}")
    if len(A.indices) != len(B.indices):
        raise ValueError(
            f"Cannot compare tensors of different order: {len(A.indices)} vs {len(B.indices)}"
        )
    if any(a != b for a, b in zip(A.indices, B.indices)):
        raise ValueError("Tensors have incompatible index structure")
    if set(A.data.keys()) != set(B.data.keys()):
        return False

    # One tensor has intertwiners and the other does not — structurally incompatible
    if (A.intw is None) != (B.intw is None):
        return False

    # Generic (non-Abelian): compare physical tensors R @ W to be gauge-invariant
    if A.intw is not None:
        for k in A.data:
            phys_a = A.data[k].flatten(0, -2) @ A.intw[k].weights
            phys_b = B.data[k].flatten(0, -2) @ B.intw[k].weights
            if not torch.allclose(phys_a, phys_b, rtol=rtol, atol=atol):
                return False
        return True

    # Abelian (and 0D scalar tensors): compare blocks directly
    return all(
        torch.allclose(A.data[k], B.data[k], rtol=rtol, atol=atol)
        for k in A.data
    )


def conj(tensor: Tensor) -> Tensor:
    """Return a new tensor with conjugated data and flipped index directions.
    
    Parameters
    ----------
    tensor:
        The input tensor to conjugate.
    
    Returns
    -------
    Tensor
        A new tensor instance with:
        - Conjugated dense blocks (if dtype is complex)
        - All index directions flipped
        - Intertwiners (if present) updated with flipped edge directions and
          FS phase absorbed into weights (±1, SU(2) only)
        - All other attributes preserved
    
    Notes
    -----
    This functional version creates a fully independent tensor by cloning all
    data blocks. For an efficient version that shares underlying tensors, use
    tensor.conj(in_place=False).
    """
    # Clone data for complete isolation
    if tensor.dtype.is_complex:
        new_data = {k: torch.conj(v).clone() for k, v in tensor.data.items()}
    else:
        new_data = {k: v.clone() for k, v in tensor.data.items()}
    
    # Flip all index directions
    new_indices = tuple(idx.flip() for idx in tensor.indices)
    
    # Update intw with flipped directions
    new_intw: Optional[Dict[BlockKey, dg.Bridge]] = None
    if tensor.intw is not None:
        new_intw: Dict[BlockKey, dg.Bridge] = {}
        for key, bridge in tensor.intw.items():
            new_intw[key] = bridge.conj()
    
    return Tensor(
        indices=new_indices, itags=tensor.itags, data=new_data, intw=new_intw,
        dtype=tensor.dtype, label=tensor.label
    )


def permute(tensor: Tensor, order: Sequence[int]) -> Tensor:
    """Return a new tensor with permuted axes according to the provided order.
    
    This functional version creates a fully independent tensor by cloning all
    data blocks. For an efficient version that shares underlying tensors, use
    tensor.permute(order, in_place=False).
    
    Parameters
    ----------
    tensor:
        The input tensor to permute.
    order:
        Sequence of integer axes specifying the new ordering. Must be a
        permutation of range(len(tensor.indices)).
    
    Returns
    -------
    Tensor
        A new tensor instance with reordered indices and cloned permuted blocks.
    
    Raises
    ------
    ValueError
        If order is not a valid permutation.
    
    Notes
    -----
    For non-Abelian (SU2) tensors, permutation involves R-symbols that transform
    the outer multiplicity (OM) indices. The weights are updated by matrix
    multiplication with the R-symbol: new_weights = old_weights @ R.
    
    Examples
    --------
    >>> from nicole import permute, Tensor
    >>> # Assuming t is a 3-index tensor with itags [a, b, c]
    >>> t_perm = permute(t, [2, 0, 1])  # Reorder to [c, a, b]
    """
    if sorted(order) != list(range(len(tensor.indices))):
        raise ValueError("Invalid permutation order")
    
    new_indices = tuple(tensor.indices[i] for i in order)
    new_itags = tuple(tensor.itags[i] for i in order)
    new_data: Dict[BlockKey, torch.Tensor] = {}
    
    # Permute data blocks (clone for independence)
    if tensor.intw is not None:
        # Non-Abelian: data has trailing OM axis, permute all but last
        order_with_om = tuple(order) + (len(order),)
        for key, arr in tensor.data.items():
            new_key = tuple(key[i] for i in order)
            new_data[new_key] = torch.permute(arr, order_with_om).clone()
    else:
        # Abelian: standard permutation
        for key, arr in tensor.data.items():
            new_key = tuple(key[i] for i in order)
            new_data[new_key] = torch.permute(arr, order).clone()
    
    # Update intw with R-symbols for non-Abelian case
    new_intw: Optional[Dict[BlockKey, dg.Bridge]] = None
    if tensor.intw is not None:
        new_intw: Dict[BlockKey, dg.Bridge] = {}
        for key, bridge in tensor.intw.items():
            # Compute R-symbol for this permutation
            r_symbol, spec_permuted = dg.compute_rsymbol(bridge, order)
            
            # Update weights: new_weights = old_weights @ R
            # R has shape (om_original, om_permuted)
            # weights has shape (num_components, om_original)
            # Result: (num_components, om_permuted)
            new_weights = bridge.weights @ r_symbol
            
            # Create new Bridge with permuted spec and updated weights
            new_key = tuple(key[i] for i in order)
            new_intw[new_key] = dg.Bridge(cgspec=spec_permuted, weights=new_weights)
    
    return Tensor(
        indices=new_indices, itags=new_itags, data=new_data, intw=new_intw,
        dtype=tensor.dtype, label=tensor.label
    )


def transpose(tensor: Tensor) -> Tensor:
    """Return a new tensor with all axes reversed.
    
    Parameters
    ----------
    tensor:
        The input tensor to transpose.
    
    Returns
    -------
    Tensor
        A new tensor instance with reversed axis order.
    
    Examples
    --------
    >>> from nicole import transpose, Tensor
    >>> # Assuming t is a 3-index tensor with itags [a, b, c]
    >>> t_T = transpose(t)  # Reverse order to [c, b, a]
    """
    order = tuple(reversed(range(len(tensor.indices))))
    return permute(tensor, order)


def filter_blocks(tensor: Tensor, block_indices: Union[int, Sequence[int]]) -> Tensor:
    """Return a new tensor containing only the specified blocks with pruned sectors.
    
    Parameters
    ----------
    tensor:
        The input tensor to extract blocks from.
    block_indices:
        Block index or sequence of block indices (1-indexed, matching display numbering)
        specifying which blocks to include in the new tensor. Can be a single integer
        or a sequence of integers.
    
    Returns
    -------
    Tensor
        A new tensor instance containing only the specified blocks with unused sectors
        removed from the indices. Other attributes (itags, dtype, label) are preserved.
        For SU(2) tensors, the corresponding intertwiner (intw) data is also extracted.

    Raises
    ------
    IndexError
        If any block index is out of range.
    
    Examples
    --------
    >>> from nicole import filter_blocks, Tensor
    >>> # Assuming t has 5 blocks numbered 1-5 in display
    >>> t_sub = filter_blocks(t, [1, 3, 5])  # Extract blocks 1, 3, and 5
    >>> t_single = filter_blocks(t, 2)  # Extract just block 2
    """
    # Convert single integer to sequence
    if isinstance(block_indices, int):
        block_indices = [block_indices]
    
    num_blocks = len(tensor.data)
    for i in block_indices:
        if i < 1 or i > num_blocks:
            raise IndexError(f"Block index {i} out of range [1, {num_blocks}]")
    
    new_data = {tensor.key(i): tensor.block(i).clone() for i in block_indices}
    
    # Extract intw for SU(2) tensors (clone weights for independence)
    new_intw: Optional[Dict[BlockKey, dg.Bridge]] = None
    if tensor.intw is not None:
        new_intw = {tensor.key(i): tensor.intw[tensor.key(i)].clone() for i in block_indices}

    # Prune unused sectors from indices
    pruned_indices = Tensor._prune_unused_sectors(tensor.indices, new_data)
    
    return Tensor(
        indices=pruned_indices, itags=tensor.itags, data=new_data, intw=new_intw,
        dtype=tensor.dtype, label=tensor.label,
    )


def oplus(
    A: Tensor,
    B: Tensor,
    axes: Optional[Union[int, str, Sequence[int], Sequence[str]]] = None
) -> Tensor:
    """Direct sum of two tensors with selective axis merging.
    
    Combines two tensors by merging their sector structures along specified
    axes and arranging blocks in a block-diagonal fashion. Axes not specified
    must have matching dimensions for any charge sectors shared by both tensors;
    sectors exclusive to one tensor are included in the output via union.
    
    For non-Abelian tensors, blocks are padded with zeros and combined using
    `block_add`, which merges intertwiner weights (collinear weights combine
    directly; non-collinear weights are concatenated). `block_compress` is
    then applied to remove any resulting linear dependence among components.
    
    Parameters
    ----------
    A : Tensor
        First tensor
    B : Tensor
        Second tensor
    axes : Optional[Union[int, str, Sequence[int], Sequence[str]]], default=None
        Axes to merge. Can be:
        - None: merge all axes (default)
        - Single integer: axis position (e.g., 0)
        - Sequence of integers: axis positions (e.g., [0, 2])
        - Single string: itag name (e.g., 'i')
        - Sequence of strings: itag names (e.g., ['i', 'k'])
        A sequence must name at least one axis. Axes not specified must have
        matching dimensions for any charge sectors shared by both A and B;
        sectors exclusive to one tensor are included in the output via union.
    
    Returns
    -------
    Tensor
        Direct sum with merged indices on specified axes
    
    Raises
    ------
    ValueError
        If `axes` is an empty sequence, if tensors have incompatible structure,
        or if shared sectors on non-merged axes have mismatched dimensions
    
    Examples
    --------
    >>> from nicole import Tensor, U1Group, Direction, Index, Sector, oplus
    >>> import torch
    >>> 
    >>> group = U1Group()
    >>> 
    >>> # Example 1: Default - merge all axes
    >>> idx_A0 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 3)))
    >>> idx_A1 = Index(Direction.IN, group, sectors=(Sector(0, 3), Sector(1, 2)))
    >>> A = Tensor.random([idx_A0, idx_A1], seed=1, itags=['i', 'j'])
    >>> 
    >>> idx_B0 = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(2, 2)))
    >>> idx_B1 = Index(Direction.IN, group, sectors=(Sector(0, 2), Sector(2, 1)))
    >>> B = Tensor.random([idx_B0, idx_B1], seed=2, itags=['i', 'j'])
    >>> 
    >>> C = oplus(A, B)  # Merges both axes
    >>> # C.indices[0] has sectors: [(0, 3), (1, 3), (2, 2)]
    >>> # C.indices[1] has sectors: [(0, 5), (1, 2), (2, 1)]
    >>> 
    >>> # Example 2: Selective - merge only first axis
    >>> idx_A1_match = Index(Direction.IN, group, sectors=(Sector(0, 5),))
    >>> idx_B1_match = Index(Direction.IN, group, sectors=(Sector(0, 5),))  # Must match!
    >>> A2 = Tensor.random([idx_A0, idx_A1_match], seed=3, itags=['i', 'j'])
    >>> B2 = Tensor.random([idx_B0, idx_B1_match], seed=4, itags=['i', 'j'])
    >>> 
    >>> C2 = oplus(A2, B2, axes=0)  # or axes='i', or axes=[0], or axes=['i']
    >>> # C2.indices[0] has sectors: [(0, 3), (1, 3), (2, 2)]  ← merged
    >>> # C2.indices[1] has sectors: [(0, 5)]  ← unchanged (matched exactly)
    
    Notes
    -----
    - Blocks are arranged in a block-diagonal fashion along merged axes
    - For merged axes, dimensions add for sectors with the same charge
    - Non-merged axes: shared charge sectors must have identical dimensions; sectors exclusive
      to one tensor are included in the output index via union
    - Charge conservation is maintained in the output tensor
    """
    # Step 1: Validate basic compatibility
    if len(A.indices) != len(B.indices):
        raise ValueError(
            f"Tensors must have the same number of indices, got {len(A.indices)} and {len(B.indices)}"
        )
    
    if len(A.indices) == 0:
        raise ValueError("Cannot apply direct sum to scalar tensors (0 indices)")
    
    # Step 2: Resolve axes argument
    n_axes = len(A.indices)
    
    if axes is None:
        # Default: merge all axes
        axes_int = list(range(n_axes))
    elif isinstance(axes, int):
        # Single integer axis
        axes_int = [axes]
    elif isinstance(axes, str):
        # Single string itag - convert to integer position
        try:
            axes_int = [A.itags.index(axes)]
        except ValueError:
            raise ValueError(f"Itag '{axes}' not found in tensor A")
    elif len(axes) > 0 and isinstance(axes[0], str):
        # Sequence of string itags - convert to integer positions
        axes_int = []
        for tag in axes:
            try:
                idx = A.itags.index(tag)
                axes_int.append(idx)
            except ValueError:
                raise ValueError(f"Itag '{tag}' not found in tensor A")
    else:
        # Sequence of integers
        axes_int = list(axes)

    # Without a merged axis, the blocks of A and B would overlap
    if not axes_int:
        raise ValueError("Direct sum requires at least one axis to merge, got none")
    
    # Validate axes range
    for ax in axes_int:
        if not isinstance(ax, int) or ax < 0 or ax >= n_axes:
            raise ValueError(f"Invalid axis {ax}, must be in range [0, {n_axes})")
    
    # Remove duplicates and sort
    axes_int = sorted(set(axes_int))
    merged_axes = set(axes_int)
    non_merged_axes = set(range(n_axes)) - merged_axes
    
    # Step 3: Validate index compatibility
    for i in range(n_axes):
        idx_A = A.indices[i]
        idx_B = B.indices[i]
        
        # Basic checks for all axes
        if idx_A.group != idx_B.group:
            raise ValueError(
                f"Index {i}: Tensors must have the same symmetry group, "
                f"got {type(idx_A.group).__name__} and {type(idx_B.group).__name__}"
            )
        
        if idx_A.direction != idx_B.direction:
            raise ValueError(
                f"Index {i}: Tensors must have the same direction, "
                f"got {idx_A.direction} and {idx_B.direction}"
            )
        
        # Non-merged axes: only sectors present in both A and B must agree in dimension.
        # Sectors exclusive to one tensor are independent contributions and impose no constraint.
        if i in non_merged_axes:
            dim_map_A = idx_A.sector_dim_map()
            dim_map_B = idx_B.sector_dim_map()
            shared_charges = set(idx_A.charges()) & set(idx_B.charges())
            for charge in shared_charges:
                if dim_map_A[charge] != dim_map_B[charge]:
                    raise ValueError(
                        f"Index {i} (non-merged): Shared charge sector {charge} must have "
                        f"identical dimensions, got {dim_map_A[charge]} and {dim_map_B[charge]}"
                    )
    
    # Bring both operands to a common dtype, so the padded buffers allocated
    # per block below need no further dtype decision.
    A, B = promote_tensors(A, B)

    # Step 4: Build output indices
    out_indices = []
    # Track sector information for each axis
    # merged_sector_info[axis][charge] = (dim_A, dim_B, dim_total)
    merged_sector_info: Dict[int, Dict[Charge, Tuple[int, int, int]]] = {}
    
    for i in range(n_axes):
        if i in merged_axes:
            # Merge sectors
            idx_A = A.indices[i]
            idx_B = B.indices[i]
            
            dim_map_A = idx_A.sector_dim_map()
            dim_map_B = idx_B.sector_dim_map()
            
            # Union of charges
            all_charges = set(idx_A.charges()) | set(idx_B.charges())
            
            sector_info = {}
            new_sectors = []
            
            for charge in sorted(all_charges):
                dim_A = dim_map_A.get(charge, 0)
                dim_B = dim_map_B.get(charge, 0)
                dim_total = dim_A + dim_B
                
                sector_info[charge] = (dim_A, dim_B, dim_total)
                new_sectors.append(Sector(charge, dim_total))
            
            merged_sector_info[i] = sector_info
            
            # Create new index with merged sectors
            new_index = Index(
                direction=idx_A.direction,
                group=idx_A.group,
                sectors=tuple(new_sectors)
            )
            out_indices.append(new_index)
        else:
            # Build output index from the union of sectors. Shared sectors use A's dimension
            # (validated equal to B's above); sectors exclusive to one tensor use their own.
            idx_A_i = A.indices[i]
            idx_B_i = B.indices[i]
            dim_map_A_i = idx_A_i.sector_dim_map()
            dim_map_B_i = idx_B_i.sector_dim_map()
            all_charges_i = set(idx_A_i.charges()) | set(idx_B_i.charges())
            union_sectors = tuple(
                Sector(c, dim_map_A_i[c] if c in dim_map_A_i else dim_map_B_i[c])
                for c in sorted(all_charges_i)
            )
            out_indices.append(Index(direction=idx_A_i.direction, group=idx_A_i.group,
                                     sectors=union_sectors))
    
    # Step 5: Build output blocks
    # We need to identify all valid charge combinations and place blocks
    
    # First, collect all possible charge keys from A and B
    all_charge_keys = set(A.data.keys()) | set(B.data.keys())
    
    out_data: Dict[BlockKey, torch.Tensor] = {}
    out_intw: Optional[Dict[BlockKey, dg.Bridge]] = None
    
    # Check if we need to handle SU(2) symmetry
    is_abelian = len(A.indices) == 0 or A.indices[0].group.is_abelian
    
    if is_abelian:
        # Abelian case: direct block placement
        for charge_key in all_charge_keys:
            # Determine output shape for this charge combination
            out_shape = []
            for i, charge in enumerate(charge_key):
                if i in merged_axes:
                    # Use merged dimension
                    _, _, dim_total = merged_sector_info[i][charge]
                    out_shape.append(dim_total)
                else:
                    # Use whichever tensor has this charge in its non-merged index; a charge
                    # exclusive to one tensor cannot appear in the other's blocks, so either
                    # dim_map is a valid source for the output dimension.
                    dim_map_A = A.indices[i].sector_dim_map()
                    dim_map_B = B.indices[i].sector_dim_map()
                    out_shape.append(dim_map_A[charge] if charge in dim_map_A else dim_map_B[charge])
            
            # Initialize output block with zeros
            out_block = torch.zeros(out_shape, dtype=A.dtype, device=A.device)
            
            # Place block from A if it exists
            if charge_key in A.data:
                block_A = A.data[charge_key]
                # Build slices for placing block_A
                slices_A = []
                for i, charge in enumerate(charge_key):
                    if i in merged_axes:
                        # Use offset 0:dim_A
                        dim_A, _, _ = merged_sector_info[i][charge]
                        slices_A.append(slice(0, dim_A))
                    else:
                        # Use full dimension
                        slices_A.append(slice(None))
                
                out_block[tuple(slices_A)] = block_A
            
            # Place block from B if it exists
            if charge_key in B.data:
                block_B = B.data[charge_key]
                # Build slices for placing block_B
                slices_B = []
                for i, charge in enumerate(charge_key):
                    if i in merged_axes:
                        # Use offset dim_A:dim_total
                        dim_A, dim_B, dim_total = merged_sector_info[i][charge]
                        slices_B.append(slice(dim_A, dim_total))
                    else:
                        # Use full dimension
                        slices_B.append(slice(None))
                
                out_block[tuple(slices_B)] = block_B
            
            # Only add non-zero blocks
            if torch.any(out_block != 0):
                out_data[charge_key] = out_block
    else:
        # Generic (non-Abelian) case: pad blocks and use block_add
        out_intw: Dict[BlockKey, dg.Bridge] = {}
        
        for charge_key in all_charge_keys:
            # Determine output shape for this charge combination
            out_shape = []
            for i, charge in enumerate(charge_key):
                if i in merged_axes:
                    # Use merged dimension (without OM axis yet)
                    _, _, dim_total = merged_sector_info[i][charge]
                    out_shape.append(dim_total)
                else:
                    # Use whichever tensor has this charge in its non-merged index.
                    dim_map_A = A.indices[i].sector_dim_map()
                    dim_map_B = B.indices[i].sector_dim_map()
                    out_shape.append(dim_map_A[charge] if charge in dim_map_A else dim_map_B[charge])
            
            # Pad A's block if it exists
            padded_A = None
            bridge_A = None
            if charge_key in A.data:
                block_A = A.data[charge_key]
                om_A = block_A.shape[-1]
                # Create padded block with OM dimension from A
                padded_shape = out_shape + [om_A]
                padded_A = torch.zeros(padded_shape, dtype=A.dtype, device=A.device)
                
                # Build slices for placing block_A
                slices_A = []
                for i, charge in enumerate(charge_key):
                    if i in merged_axes:
                        # Use offset 0:dim_A
                        dim_A, _, _ = merged_sector_info[i][charge]
                        slices_A.append(slice(0, dim_A))
                    else:
                        # Use full dimension
                        slices_A.append(slice(None))
                slices_A.append(slice(None))  # OM axis
                
                padded_A[tuple(slices_A)] = block_A
                bridge_A = A.intw[charge_key]
            
            # Pad B's block if it exists
            padded_B = None
            bridge_B = None
            if charge_key in B.data:
                block_B = B.data[charge_key]
                om_B = block_B.shape[-1]
                # Create padded block with OM dimension from B
                padded_shape = out_shape + [om_B]
                padded_B = torch.zeros(padded_shape, dtype=B.dtype, device=B.device)
                
                # Build slices for placing block_B
                slices_B = []
                for i, charge in enumerate(charge_key):
                    if i in merged_axes:
                        # Use offset dim_A:dim_total
                        dim_A, dim_B, dim_total = merged_sector_info[i][charge]
                        slices_B.append(slice(dim_A, dim_total))
                    else:
                        # Use full dimension
                        slices_B.append(slice(None))
                slices_B.append(slice(None))  # OM axis
                
                padded_B[tuple(slices_B)] = block_B
                bridge_B = B.intw[charge_key]
            
            # Combine using block_add; compress any resulting linear dependence
            # (e.g. when both inputs carry the same block).
            out_data[charge_key], out_intw[charge_key] = BlockSchema.block_add(
                padded_A, bridge_A, padded_B, bridge_B
            )
            out_data[charge_key], out_intw[charge_key] = BlockSchema.block_compress(
                out_data[charge_key], out_intw[charge_key]
            )
    
    # Step 6: Create and return output tensor
    return Tensor(
        indices=tuple(out_indices), itags=A.itags, data=out_data, intw=out_intw,
        dtype=A.dtype, label=A.label
    )


def diag(
    S_blocks: Dict[BlockKey, torch.Tensor],
    bond_index: Index,
    itags: Optional[Tuple[str, str]] = None,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
) -> Tensor:
    """Convert diagonal blocks (from SVD or eig) into a diagonal matrix tensor.
    
    Takes a dictionary of 1D arrays (such as singular values from SVD or eigenvalues
    from eig) and creates a diagonal matrix tensor where each 1D array becomes a
    diagonal matrix block.
    
    For Abelian groups, creates standard diagonal blocks.
    For generic groups (e.g., SU(2)), creates blocks with trailing reduced
    multiplicity dimension and intertwiner (Bridge) with proper normalization.
    
    Parameters
    ----------
    S_blocks : dict[BlockKey, torch.Tensor]
        Dictionary mapping block keys to 1D arrays. Each array contains the diagonal
        elements for that block. Typically from the S output of svd() or D from eig().
    bond_index : Index
        The bond index defining the sectors and dimensions. Both output indices will
        be based on this index (one normal, one flipped).
    itags : tuple of two str, optional
        Custom itags for the two output indices. If None, uses ("_bond_L", "_bond_R").
        Default: None.
    dtype : torch.dtype, optional
        Data type for the output tensor. If None, inferred from input arrays.
        Default: None.
    
    Returns
    -------
    Tensor
        Diagonal matrix tensor with two indices (bond_index.flip(), bond_index).
        For generic groups, includes intertwiner (intw) field with weights set to
        √(irrep_dim(q)). Label is set to "Diagonal".
    
    Raises
    ------
    ValueError
        If any data block is not 1-dimensional.
    
    Examples
    --------
    >>> from nicole import Tensor, Index, Sector, Direction, U1Group, decomp
    >>> import torch
    >>> # Perform SVD
    >>> T = Tensor.random([idx_i, idx_j], itags=["i", "j"])
    >>> U, S_blocks, Vh = svd(T, axis=0)  # Get S as dict
    >>> 
    >>> # Convert S_blocks to diagonal matrix
    >>> from nicole import diag
    >>> S_diag = diag(S_blocks, U.indices[1], itags=("left", "right"))
    >>> S_diag.itags
    ('left', 'right')
    >>> S_diag.label
    'Diagonal'
    
    >>> # Can now use S_diag in contractions
    >>> result = contract(U, S_diag)  # Equivalent to U @ S
    
    >>> # SU(2) case
    >>> from nicole import SU2Group
    >>> group = SU2Group()
    >>> idx = Index(Direction.OUT, group, sectors=(Sector(1, 3),))
    >>> S_blocks_su2 = {(1, 1): torch.tensor([2.0, 1.5, 0.5])}
    >>> S_diag_su2 = diag(S_blocks_su2, idx)
    >>> # S_diag_su2.data[(1, 1)].shape is (3, 3, 1) - includes OM dimension
    >>> # S_diag_su2.intw[(1, 1)].weights is √(irrep_dim(1)) = √2
    
    Notes
    -----
    This function is useful for converting the singular values dict S from svd() or
    eigenvalues dict D from eig() into full diagonal matrix form for explicit matrix
    operations like contraction.
    
    The output tensor will have:
    - Two indices: (bond_index.flip(), bond_index)
    - Block keys (q, q) for each charge q in S_blocks
    - Diagonal matrices as data blocks
    - For non-Abelian groups: trailing OM dimension and Bridge weights = √(irrep_dim)
    - Label "Diagonal" (overriding default "Tensor")
    """
    # Validate all blocks are 1D
    for key, arr in S_blocks.items():
        if arr.ndim != 1:
            raise ValueError(
                f"diag requires all data blocks to be 1-dimensional, "
                f"but block {key} has shape {arr.shape}"
            )
    
    # Determine output itags
    if itags is None:
        diag_itags = ("_bond_L", "_bond_R")
    else:
        if not isinstance(itags, tuple) or len(itags) != 2:
            length = len(itags) if isinstance(itags, (tuple, list)) else 'N/A'
            raise ValueError(
                f"itags must be a tuple of two strings, got {type(itags)} with length {length}"
            )
        diag_itags = itags
    
    # Determine dtype
    if dtype is None:
        # Infer from first block
        if S_blocks:
            sample_arr = next(iter(S_blocks.values()))
            dtype = sample_arr.dtype
        else:
            dtype = torch.float64

    # Determine device
    if device is None:
        device = torch.get_default_device()
    device = torch.device(device)
    
    # Normalize dtype for device compatibility (e.g., MPS doesn't support float64)
    dtype = normalize_dtype_for_device(dtype, device)
    
    # Every block of one S shares a dtype and device, so one sample settles the
    # loop below, where a per-block `to` is usually a no-op but never free.
    sample = next(iter(S_blocks.values()), None)
    dtype_or_device_differs = sample is not None and \
        (sample.dtype is not dtype or sample.device != device)
    
    # Check if group is Abelian or generic (non-Abelian)
    group = bond_index.group
    
    if group.is_abelian:
        # Abelian case: standard diagonal matrices
        diag_blocks: Dict[BlockKey, torch.Tensor] = {}
        for key, vec_array in S_blocks.items():
            # Create diagonal matrix from 1D array
            if dtype_or_device_differs:
                vec_array = vec_array.to(device=device, dtype=dtype)
            diag_matrix = torch.diag(vec_array)
            diag_blocks[key] = diag_matrix
        
        # Create output tensor with two indices
        return Tensor(
            indices=(bond_index.flip(), bond_index), itags=diag_itags, data=diag_blocks,
            dtype=dtype, label="Diagonal"
        )
    else:
        # Generic (non-Abelian) case: diagonal with intertwiner normalization
        diag_blocks: Dict[BlockKey, torch.Tensor] = {}
        intw: Dict[BlockKey, dg.Bridge] = {}
        
        left = bond_index.flip()
        right = bond_index
        
        for key, vec_array in S_blocks.items():
            # Create diagonal matrix from 1D array with trailing reduced multiplicity dimension
            if dtype_or_device_differs:
                vec_array = vec_array.to(device=device, dtype=dtype)
            diag_matrix = torch.diag(vec_array).unsqueeze(-1)
            diag_blocks[key] = diag_matrix
            
            # Create Bridge with actual index directions
            intw[key] = dg.Bridge.from_block(
                group, key, [left.direction, right.direction], dtype=dtype, device=device
            )
            
            # Apply normalization: weights = √(irrep_dim)
            # For 2 edges, om_dimension = 1, weights shape is (1, 1)
            irrep_dimension = group.irrep_dim(key[0])
            # Use torch.sqrt to maintain dtype precision
            intw[key].weights[0, 0] = torch.sqrt(torch.tensor(irrep_dimension, dtype=dtype))
        
        return Tensor(
            indices=(left, right), itags=diag_itags, data=diag_blocks, intw=intw,
            dtype=dtype, label="Diagonal"
        )


def inv(tensor: Tensor) -> Tensor:
    """Invert a diagonal matrix tensor.
    
    Takes a diagonal matrix tensor and returns its inverse by inverting each
    diagonal element. For charge conservation, the input tensor must have
    opposite index directions.
    
    Supports both Abelian groups (U1Group, Z2Group, etc.) and non-Abelian
    groups (SU2Group, ProductGroup with SU2Group). For non-Abelian tensors,
    blocks carry a trailing outer-multiplicity (OM) dimension and an intertwiner
    (intw) field; both are handled correctly and preserved in the output.
    
    Parameters
    ----------
    tensor : Tensor
        Input diagonal matrix tensor with exactly 2 indices. If labeled
        "Diagonal", the diagonal structure check is skipped.
    
    Returns
    -------
    Tensor
        Inverted diagonal matrix with the same structure as input, including
        the intertwiner field for non-Abelian tensors.
    
    Raises
    ------
    ValueError
        If tensor does not have exactly 2 indices, or if tensor is not diagonal
        (when label != "Diagonal").
    ZeroDivisionError
        If any diagonal element is zero (within machine epsilon).
    
    Examples
    --------
    >>> from nicole import Tensor, Index, Sector, Direction, U1Group, diag
    >>> from nicole.decomp import svd
    >>> import torch
    >>> # Create a diagonal tensor from SVD
    >>> T = Tensor.random([idx_i, idx_j], itags=["i", "j"])
    >>> U, S_blocks, Vh = svd(T, axis=0)
    >>> S_diag = diag(S_blocks, U.indices[1])
    >>> 
    >>> # Invert the diagonal matrix
    >>> S_inv = inv(S_diag)
    >>> 
    >>> # Verify: S @ S_inv should give identity
    >>> from nicole import contract
    >>> result = contract(S_diag, S_inv)
    
    >>> # Manual diagonal tensor (Abelian)
    >>> idx = Index(Direction.IN, U1Group(), (Sector(0, 2),))
    >>> D = Tensor(
    ...     indices=(idx.flip(), idx),
    ...     itags=("i", "j"),
    ...     data={(0, 0): torch.diag(torch.tensor([2.0, 4.0]))},
    ...     label="Diagonal"
    ... )
    >>> D_inv = inv(D)
    >>> D_inv.data[(0, 0)]
    array([[0.5 , 0.  ],
           [0.  , 0.25]])
    
    >>> # SU(2) diagonal tensor (non-Abelian)
    >>> from nicole import SU2Group
    >>> group = SU2Group()
    >>> idx = Index(Direction.IN, group, (Sector(1, 2),))
    >>> S_blocks_su2 = {(1, 1): torch.tensor([2.0, 0.5])}
    >>> S_diag_su2 = diag(S_blocks_su2, idx)
    >>> S_inv_su2 = inv(S_diag_su2)
    >>> # S_inv_su2.intw is preserved with same weights as S_diag_su2
    
    Notes
    -----
    The function inverts each diagonal matrix block independently by computing
    1/x for each diagonal element. Off-diagonal elements are assumed to be zero
    (only checked if label != "Diagonal").
    
    For non-Abelian (SU(2)) tensors, blocks have shape (n, n, 1) with a trailing
    OM dimension. The diagonal is extracted from block[:, :, 0], and the output
    block is reconstructed with the same trailing dimension. The intertwiner
    (Bridge) weights encode the irrep normalisation √(irrep_dim) and are
    unchanged by inversion; new Bridge objects are built with the transposed
    index directions.
    
    For numerical stability, elements with absolute value below machine epsilon
    for float64 will raise ZeroDivisionError.
    """
    # Validate tensor has exactly 2 indices
    if len(tensor.indices) != 2:
        raise ValueError(
            f"inv requires a tensor with exactly 2 indices, got {len(tensor.indices)}"
        )
    
    # Always swap and flip indices (transpose)
    inv_indices = (tensor.indices[1].flip(), tensor.indices[0].flip())
    inv_itags = (tensor.itags[1], tensor.itags[0])
    
    # Machine epsilon
    eps = torch.finfo(torch.float64).eps
    
    # Check diagonal structure (skip if labeled "Diagonal")
    if tensor.label != "Diagonal":
        for key, block in tensor.data.items():
            # Non-Abelian blocks carry a trailing OM axis: (n, n, om)
            matrix_2d = block[:, :, 0] if tensor.intw is not None else block
            if matrix_2d.ndim != 2 or matrix_2d.shape[0] != matrix_2d.shape[1]:
                raise ValueError(
                    f"inv requires square matrix blocks, but block {key} has shape {block.shape}"
                )
            off_diag = matrix_2d - torch.diag(torch.diag(matrix_2d))
            if torch.max(torch.abs(off_diag)).item() > eps:
                raise ValueError(
                    f"inv requires diagonal matrices, but block {key} has non-zero "
                    f"off-diagonal elements (max: {torch.max(torch.abs(off_diag)).item()})"
                )
    
    # Invert each diagonal block and transpose by swapping block keys
    inv_blocks: Dict[BlockKey, torch.Tensor] = {}
    inv_intw: Optional[Dict[BlockKey, dg.Bridge]] = {} if tensor.intw is not None else None
    
    for key, block in tensor.data.items():
        # Non-Abelian blocks carry a trailing OM axis: extract the 2D matrix slice
        matrix_2d = block[:, :, 0] if tensor.intw is not None else block
        diag_elements = torch.diag(matrix_2d)
        
        # Check for zeros
        if torch.any(torch.abs(diag_elements) < eps):
            zero_indices = torch.where(torch.abs(diag_elements) < eps)[0]
            raise ZeroDivisionError(
                f"Cannot invert diagonal matrix: block {key} has zero elements "
                f"at diagonal positions {zero_indices.tolist()}"
            )
        
        inv_diag = 1.0 / diag_elements
        swapped_key = (key[1], key[0])
        inv_blocks[swapped_key] = torch.diag(inv_diag)
        
        if tensor.intw is not None:
            inv_blocks[swapped_key] = inv_blocks[swapped_key].unsqueeze(-1)
            inv_intw[swapped_key] = dg.Bridge.from_block(
                tensor.group, swapped_key, [inv_indices[0].direction, inv_indices[1].direction],
                weights=tensor.intw[key].weights.clone(), dtype=tensor.dtype
            )
    
    # Create inverted tensor
    return Tensor(
        indices=inv_indices, itags=inv_itags, data=inv_blocks, intw=inv_intw,
        dtype=tensor.dtype, label=tensor.label
    )


def merge_axes(
    tensor: Tensor,
    axes: Sequence[Union[int, str]],
    *,
    merged_tag: Optional[str] = None,
    direction: Direction = Direction.OUT,
) -> Tuple[Tensor, Tensor]:
    """Merge multiple tensor axes into a single axis using isometry fusion.

    This function creates an n-to-1 isometry that fuses the specified axes,
    contracts it with the input tensor to perform the merging, and returns
    both the merged tensor and the conjugate of the isometry (which can be
    used to unfuse the axis later).

    Parameters
    ----------
    tensor:
        Input tensor whose axes should be merged.
    axes:
        Sequence of axes to merge. Each element can be either an integer
        position (0-indexed) or a string itag. Must specify at least 2 axes.
    merged_tag:
        Optional tag for the merged axis in the result. If None, uses "_merged_".
    direction:
        Direction for the merged axis. Defaults to Direction.OUT.

    Returns
    -------
    merged_tensor:
        Tensor with the specified axes merged into a single axis. The merged
        axis appears first, followed by the remaining unmerged axes in their
        original order.
    isometry_conj:
        Conjugate of the isometry used for merging. Can be contracted with
        the merged tensor to unfuse the axis back to the original indices.

    Raises
    ------
    ValueError:
        If fewer than 2 axes are specified, if axis specifications are invalid,
        or if axes don't exist in the tensor.
    TypeError:
        If axis specifications are neither int nor str.

    Examples
    --------
    Merge three axes of a tensor:

    >>> tensor = Tensor.random([idx1, idx2, idx3, idx4], itags=['a', 'b', 'c', 'd'])
    >>> merged, iso_conj = merge_axes(tensor, ['a', 'b', 'c'], merged_tag='abc')
    >>> merged.itags  # Merged index 'abc' appears first
    ('abc', 'd')

    Merge using integer positions:

    >>> merged, iso_conj = merge_axes(tensor, [0, 1, 2], merged_tag='merged')

    Unfuse the merged axis (approximately recover original):

    >>> from nicole import contract
    >>> unmerged = contract(merged, iso_conj)  # Should match original structure

    Notes
    -----
    - The merged axis will have direction opposite to what natural fusion produces
      unless specified otherwise via the `direction` parameter
    - The isometry conjugate has all its indices flipped, making it suitable for
      contracting with the merged tensor to reverse the operation
    - Axes are merged in the order they appear in the tensor, not the order
      specified in the `axes` parameter
    """
    # Import here to avoid circular dependency
    from .contract import contract
    from .identity import isometry_n

    # Validate input
    if len(axes) < 2:
        raise ValueError(f"Need at least 2 axes to merge, got {len(axes)}")

    # Check for duplicates in input
    if len(axes) != len(set(axes)):
        raise ValueError("Duplicate axes specified - there are ambiguities in the provided itags")

    # Convert axes to integer positions
    positions = []
    for ax in axes:
        if isinstance(ax, int):
            if ax < 0 or ax >= len(tensor.indices):
                raise ValueError(
                    f"Axis position {ax} out of range [0, {len(tensor.indices)})"
                )
            positions.append(ax)
        elif isinstance(ax, str):
            if ax not in tensor.itags:
                raise ValueError(f"Axis tag '{ax}' not found in tensor tags {tensor.itags}")
            positions.append(tensor.itags.index(ax))
        else:
            raise TypeError(f"Axis must be int or str, got {type(ax)}")


    # Sort positions to maintain tensor axis order
    sorted_positions = sorted(positions)

    # Extract indices and tags to merge
    indices_to_merge = [tensor.indices[i] for i in sorted_positions]
    tags_to_merge = [tensor.itags[i] for i in sorted_positions]

    # Determine merged tag
    if merged_tag is None:
        merged_tag = "_merged_"

    # Create isometry for fusion
    # The isometry will have opposite directions to enable contraction
    iso = isometry_n(
        indices_to_merge,
        itags=tuple(tags_to_merge) + (merged_tag,),
        direction=direction,
        dtype=tensor.dtype,
        device=tensor.device,
    )

    # Contract isometry with tensor to merge axes
    # The isometry indices are opposite to tensor indices, so they'll contract
    # Order: iso first, tensor second -> merged index comes first
    # Contract: first N indices of iso with the sorted_positions axes of tensor
    iso_axes = list(range(len(sorted_positions)))
    merged = contract(iso, tensor, axes=(iso_axes, sorted_positions))

    # Create conjugate of isometry for potential unfusing
    # This flips all directions and conjugates data
    iso_conj = iso.conj()

    return merged, iso_conj


def capcup(A: Tensor, axis_a: int, B: Tensor, axis_b: int) -> None:
    """Invert both directions of a contraction pair (bond) between two tensors.

    A contraction pair is a bond where one tensor has an outgoing index and the
    other has an incoming index carrying the same itag. `capcup` inverts both
    directions (equivalent to inserting a cap-cup metric on the bond) and, for
    SU(2) tensors, multiplies each block of B by the Frobenius-Schur (FS) phase
    (-1)^{2j} determined by the spin at that block's bond position. After
    this operation the bond direction is reversed but all tensor contractions
    that involve this bond yield the same numerical result.

    Parameters
    ----------
    A : Tensor
        First tensor.
    axis_a : int
        Integer position of the bond axis in A.
    B : Tensor
        Second tensor.
    axis_b : int
        Integer position of the bond axis in B.

    Raises
    ------
    ValueError
        If the two indices do not share the same itag, or do not have opposite
        directions (required for a contraction pair).

    Notes
    -----
    The FS phase is absorbed into B's intertwiner weights, which are much
    smaller than the data blocks (shape `(num_components, om_dimension)`
    vs. `(d1, ..., dn, num_components)`). For Abelian groups no phase
    is applied.

    In yuzuha's left-associative CG fusion tree the first (n−1) axes are
    *leading* axes and the last axis is the *terminal* axis (the total coupled
    representation). The FS phase (-1)^{2j} is applied if and only if
    both bonds are at the same axis type — both leading or both terminal —
    because only then does the combined X-symbol transformation require a
    non-trivial correction.
    """
    # Sanity checks
    if A.itags[axis_a] != B.itags[axis_b]:
        raise ValueError(
            f"Index tags do not match: '{A.itags[axis_a]}' vs '{B.itags[axis_b]}'"
        )
    if A.indices[axis_a].direction == B.indices[axis_b].direction:
        raise ValueError(
            f"Indices must have opposite directions for a contraction pair, "
            f"but both have direction {A.indices[axis_a].direction}"
        )

    # Absorb FS phase into B's intertwiner weights before inverting.
    # The phase (-1)^{2j} is applied iff both bonds are at the same axis type
    # (both leading or both terminal) in their respective CG fusion trees.
    group = B.indices[axis_b].group
    if not group.is_abelian:
        is_terminal_a = (axis_a == len(A.indices) - 1)
        is_terminal_b = (axis_b == len(B.indices) - 1)
        if is_terminal_a == is_terminal_b:
            for key in list(B.intw.keys()):
                phase = dg.fs_phase(group, key[axis_b])
                if not math.isclose(phase, 1.0):
                    bridge = B.intw[key]
                    B.intw[key] = dg.Bridge(bridge.cgspec, bridge.weights * phase)

    # Invert both bonds
    A.invert(axis_a)
    B.invert(axis_b)
