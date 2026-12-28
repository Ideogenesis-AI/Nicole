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


"""Utilities for constructing canonical identity and fusion tensors.

This module provides helpers that build symmetry-aware tensors commonly used in
tensor network algorithms: a 2nd order identity, a 3rd order fusion isometry,
and an n-to-1 isometry that fuses any number of indices sequentially.
All routines respect the block structure defined by Nicole indices and ensure
charge conservation across all generated blocks.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .index import Index, combine_indices
from .symmetry import delegate as dg
from .tensor import Tensor
from .typing import Charge, Direction, normalize_dtype_for_device


def identity(
    index: Index,
    *, # keyword-only parameters
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
    itags: tuple[str, str] | None = None
) -> Tensor:
    """Return a 2nd order identity tensor between `index` and its conjugate index.
    
    For Abelian groups, creates diagonal blocks with identity matrices.
    For generic groups (e.g., SU(2)), creates blocks with trailing reduced
    multiplicity dimension and intertwiner (Bridge) with proper normalization.

    Parameters
    ----------
    index:
        The index to be paired with its flipped counterpart.
    dtype:
        Data type for the identity matrices stored in each block.
    device:
        Device for the tensor blocks. If None, defaults to `torch.get_default_device()`.
    itags:
        Optional tuple of tags for the two tensor indices. Defaults to `("_init_", "_init_")`.

    Returns
    -------
    Tensor
        Tensor with two indices (original and flipped) whose blocks encode the
        identity matrices for each sector. For generic groups, includes
        intertwiner (intw) field with weights set to √(irrep_dim(q)).
    """
    if device is None:
        device = torch.get_default_device()
    device = torch.device(device)

    # Normalize dtype for device compatibility (e.g., MPS doesn't support float64)
    dtype = normalize_dtype_for_device(dtype, device)

    # Prepare the left index and its flipped partner.
    left = index
    right = index.flip()
    if itags is None:
        itags = ("_init_", "_init_")

    blocks: dict[tuple[Charge, Charge], torch.Tensor] = {}
    
    # Check if group is Abelian or generic (non-Abelian)
    group = left.group
    if group.is_abelian:
        # Abelian case: standard identity matrices
        for sector in left.sectors:
            q = sector.charge
            dim = sector.dim
            blocks[(q, q)] = torch.eye(dim, dtype=dtype, device=device)
        
        return Tensor(indices=(left, right), itags=itags, data=blocks, dtype=dtype)
    else:
        # Generic (non-Abelian) case: identity with intertwiner normalization
        intw: dict[tuple[Charge, Charge], dg.Bridge] = {}
        
        for sector in left.sectors:
            q = sector.charge
            dim = sector.dim
            
            # Reduced tensor: identity matrix with trailing reduced multiplicity dimension
            blocks[(q, q)] = torch.eye(dim, dtype=dtype, device=device).unsqueeze(-1)
            
            # Create Bridge with actual index directions
            bridge = dg.Bridge.from_block(
                group, (q, q), [left.direction, right.direction], dtype=dtype, device=device
            )
            
            # Apply normalization: weights = √(irrep_dim)
            # For 2 edges, om_dimension = 1, weights shape is (1, 1)
            # This ensures norm² = Σ_sectors (sector.dim * irrep_dim)
            irrep_dimension = group.irrep_dim(q)
            bridge.weights[0, 0] = torch.sqrt(torch.tensor(irrep_dimension, dtype=dtype))
            
            intw[(q, q)] = bridge
        
        return Tensor(indices=(left, right), itags=itags, data=blocks, intw=intw, dtype=dtype)


def isometry(
    first: Index,
    second: Index,
    *, # keyword-only parameters
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
    itags: tuple[str, str, str] | None = None,
    fused_direction: Direction | None = None
) -> Tensor:
    """Return a 3rd order tensor that fuses first ⊗ second into a fused index.
    
    For Abelian groups, creates a single block per charge combination.
    For generic groups (e.g., SU(2)), creates multiple blocks corresponding
    to different fusion channels, with intertwiner (Bridge) handling Clebsch-Gordan
    coefficients and proper normalization.

    Parameters
    ----------
    first, second:
        Input indices to be fused. They must share a symmetry group.
    dtype:
        Data type for the emitted fusion blocks.
    device:
        Device for the tensor blocks. If None, defaults to `torch.get_default_device()`.
    itags:
        Optional tuple of tags for the three tensor indices.
        Defaults to `("_init_", "_init_", "_init_")`.
    fused_direction:
        Optional direction for the fused index. Defaults to the dual of `first`.

    Returns
    -------
    Tensor
        Third order tensor whose third index represents the fusion of the first two.
        For generic groups, includes intertwiner (intw) field with Bridge
        objects containing CG specifications and normalization weights.

    Raises
    ------
    ValueError
        If the incoming indices do not belong to the same symmetry group.
    RuntimeError
        If internal bookkeeping detects a fusion shape mismatch.
    """
    if first.group != second.group:
        raise ValueError("Both indices must share the same symmetry group")
    group = first.group

    if device is None:
        device = torch.get_default_device()
    device = torch.device(device)
    
    # Normalize dtype for device compatibility (e.g., MPS doesn't support float64)
    dtype = normalize_dtype_for_device(dtype, device)
    
    # Determine orientation of the fused index; default to the dual of `first`.
    default_dir = first.direction.reverse()
    direction = fused_direction if fused_direction is not None else default_dir
    fused = combine_indices(direction, first, second)
    if itags is None:
        itags = ("_init_", "_init_", "_init_")

    # Branch between Abelian and non-Abelian groups
    if group.is_abelian:
        # Abelian case: original implementation
        offsets: dict[Charge, int] = {sector.charge: 0 for sector in fused.sectors}
        blocks: dict[tuple[Charge, Charge, Charge], torch.Tensor] = {}
        dim_fused_map = fused.sector_dim_map()

        for sa in first.sectors:
            qa = sa.charge
            da = sa.dim
            for sb in second.sectors:
                qb = sb.charge
                db = sb.dim
                
                # Compute fused charge in a direction-aware way (matching combine_indices logic)
                # Charges being fused (IN) contribute as-is, already fused (OUT) contribute dual
                contrib_a = qa if first.direction == Direction.IN else group.dual(qa)
                contrib_b = qb if second.direction == Direction.IN else group.dual(qb)
                total_contrib = group.fuse_unique(contrib_a, contrib_b)
                # Fused index: dual when direction is IN
                qf = group.dual(total_contrib) if direction == Direction.IN else total_contrib
                
                fused_dim = dim_fused_map[qf]
                offset = offsets[qf]
                arr = torch.zeros((da, db, fused_dim), dtype=dtype, device=device)
                # Fill a set of identity matrices at appropriate column offsets.
                for i in range(da):
                    base = offset + i * db
                    cols = slice(base, base + db)
                    arr[i, :, cols] = torch.eye(db, dtype=dtype, device=device)
                blocks[(qa, qb, qf)] = arr
                offsets[qf] = offset + da * db

        # Ensure each fused sector is completely populated.
        for q, offset in offsets.items():
            if offset != dim_fused_map[q]:
                raise RuntimeError("Fusion tensor construction mismatch")

        return Tensor(indices=(first, second, fused), itags=itags, data=blocks, dtype=dtype)
    
    else:
        # Generic (non-Abelian) case: multi-channel fusion with intertwiner
        offsets: dict[Charge, int] = {sector.charge: 0 for sector in fused.sectors}
        blocks: dict[tuple[Charge, Charge, Charge], torch.Tensor] = {}
        intw: dict[tuple[Charge, Charge, Charge], dg.Bridge] = {}
        dim_fused_map = fused.sector_dim_map()

        for sa in first.sectors:
            qa = sa.charge
            da = sa.dim
            for sb in second.sectors:
                qb = sb.charge
                db = sb.dim
                
                # Compute fused charges using direction-aware contributions
                contrib_a = qa if first.direction == Direction.IN else group.dual(qa)
                contrib_b = qb if second.direction == Direction.IN else group.dual(qb)
                
                # Generic (non-Abelian) case: get all fusion channels
                total_contribs = group.fuse_channels(contrib_a, contrib_b)
                
                for total_contrib in total_contribs:
                    # Apply direction transformation to get fused charge
                    qf = group.dual(total_contrib) if direction == Direction.IN else total_contrib
                    
                    fused_dim = dim_fused_map[qf]
                    offset = offsets[qf]
                    
                    # Reduced tensor: identity-like structure with trailing dimension
                    arr = torch.zeros((da, db, fused_dim, 1), dtype=dtype, device=device)
                    for i in range(da):
                        base = offset + i * db
                        cols = slice(base, base + db)
                        arr[i, :, cols, 0] = torch.eye(db, dtype=dtype, device=device)
                    blocks[(qa, qb, qf)] = arr
                    
                    # Create Bridge for CG fusion
                    directions = [first.direction, second.direction, direction]
                    bridge = dg.Bridge.from_block(
                        group, (qa, qb, qf), directions, dtype=dtype, device=device
                    )
                    
                    # Apply normalization: weights = √(irrep_dim) of fused charge
                    irrep_dimension = group.irrep_dim(qf)
                    bridge.weights[0, 0] = torch.sqrt(torch.tensor(irrep_dimension, dtype=dtype))
                    
                    intw[(qa, qb, qf)] = bridge
                    offsets[qf] = offset + da * db

        # Ensure each fused sector is completely populated.
        for q, offset in offsets.items():
            if offset != dim_fused_map[q]:
                raise RuntimeError("Fusion tensor construction mismatch")

        return Tensor(
            indices=(first, second, fused), itags=itags, data=blocks, intw=intw, dtype=dtype
        )


def isometry_n(
    indices: Sequence[Index],
    *, # keyword-only parameters
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
    itags: Sequence[str] | None = None,
    direction: Direction = Direction.OUT
) -> Tensor:
    """Return an (n+1)th order tensor that fuses n indices into a single fused index.

    The isometry is the dense form of the `ReshapeMap` of the indices: they are
    fused left-associatively in their given order, and each combination of
    sectors, with each fusion path for a generic group, embeds an identity at
    its row range of the fused index. Contracting it with a tensor thus gives
    what `merge_axes` returns, which avoids building this tensor.

    The resulting isometry has n indices with directions opposite to the input
    indices (to enable natural contraction), plus one fused index whose direction
    is specified by the `direction` parameter.

    Parameters
    ----------
    indices:
        Sequence of indices to be fused. Must contain at least 2 indices, and all
        indices must share the same symmetry group.
    dtype:
        Data type for the emitted fusion blocks.
    device:
        Device for the tensor blocks. If None, defaults to `torch.get_default_device()`.
    itags:
        Optional sequence of tags for all tensor indices (n unfused + 1 fused).
        Length must be `len(indices) + 1`. Defaults to all `"_init_"`.
    direction:
        Direction for the fused output index. Defaults to `Direction.OUT`.

    Returns
    -------
    Tensor
        Tensor with (n+1) indices: the first n indices have opposite directions
        to the input indices, and the last index is the fused index with the
        specified direction.

    Raises
    ------
    ValueError
        If fewer than 2 indices are provided, if indices don't share the same
        symmetry group, or if `itags` length doesn't match `len(indices) + 1`.
    """
    from .reshape import ReshapeMap

    n = len(indices)
    if n < 2:
        raise ValueError(f"Need at least 2 indices to fuse, got {n}")

    group = indices[0].group
    for i, idx in enumerate(indices[1:], start=1):
        if idx.group != group:
            raise ValueError(
                f"All indices must share the same symmetry group. "
                f"Index 0 has group {group}, but index {i} has group {idx.group}"
            )

    if itags is None:
        itags = ["_init_"] * (n + 1)
    elif len(itags) != n + 1:
        raise ValueError(
            f"itags must have length {n + 1} (n indices + 1 fused), got {len(itags)}"
        )

    if device is None:
        device = torch.get_default_device()
    device = torch.device(device)
    dtype = normalize_dtype_for_device(dtype, device)

    reshape_map = ReshapeMap.build(indices, itags[:n], direction)
    return reshape_map.isometry(dtype=dtype, device=device, fused_tag=itags[n])
