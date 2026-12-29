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


"""Merging axes of a tensor into one, and splitting them back.

Merging is a relabeling of states: every combination of sectors of the merged
indices, together with a path through the fusion tree, owns a contiguous range
of rows inside one sector of the fused index. `ReshapeMap` records that layout,
and `merge_axes` and `split_axis` move blocks in and out of their row ranges by
copying.

The layout depends on the merged indices, and for a compact merge on the slots
that the blocks of the tensor fill, so one `ReshapeMap` splits any tensor that
carries the fused index, such as a factor of a decomposition of the merged
tensor.

Fusion order
------------
Indices are fused left-associatively in their order in the tensor,
`((q1 ⊗ q2) ⊗ q3) ⊗ ...`. A path records the running total after each step,
so an Abelian group has a single path per combination of sectors, and a
generic group one per choice of intermediate totals.

Generic groups
--------------
For a generic group, the map stands for an isometry with its layout, built
block by block by chaining 2-to-1 fusions, each normalized as `isometry`: each
block embeds its fusion paths at their rows, so its data is an identity
embedding, and only its intertwiner needs computing. The data of a merged or
split block is still copied, while its intertwiner comes from the X-symbol of
contracting the isometry intertwiner with the block's own, at a cost
independent of the sector dimensions. A fused index pointing IN takes the
conjugate of the isometry of the flipped indices fused OUT, so that merging
the two sides of a contraction independently leaves the contraction unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from itertools import pairwise, product
from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    import yuzuha

from .blocks import BlockKey, BlockSchema
from .index import Index
from .symmetry import delegate as dg
from .tensor import Tensor
from .typing import Charge, Direction, Sector

# Tag of the merged axis when `merge_axes` is given none.
MERGED_TAG = "_merged_"


class ReshapeSlot(NamedTuple):
    """Row range that one combination of sectors and one fusion path occupy.

    Attributes
    ----------
    charges:
        Charges of the merged indices, one per index.
    path:
        Running totals of the direction-adjusted charges after each pairwise
        fusion step, the last of which determines `fused_charge`.
    dims:
        Sector dimensions of the merged indices, one per index.
    fused_charge:
        Charge of the fused index that holds the rows.
    offset:
        First row inside the sector `fused_charge` of the fused index.
    component:
        Row of the slot's path among the paths from `charges` to
        `fused_charge`, which is its row in the weights of the isometry bridge.
    """

    charges: tuple[Charge, ...]
    path: tuple[Charge, ...]
    dims: tuple[int, ...]
    fused_charge: Charge
    offset: int
    component: int

    @property
    def rows(self) -> int:
        """Number of rows the slot occupies."""
        return math.prod(self.dims)


@dataclass(frozen=True)
class ReshapeMap:
    """Layout of a fused index in terms of the indices it merges.

    Attributes
    ----------
    indices:
        Merged indices, as they appeared in the merged tensor, in tensor order.
    itags:
        Tags of the merged indices, restored by `split_axis`.
    fused:
        The fused index.
    slots:
        All slots, ordered by fused charge and then by offset.
    support:
        Pairs of a combination of sectors and a fused charge that the layout is
        restricted to, or `None` when it holds every pair the indices allow.

    Notes
    -----
    Without a support, the layout is a function of the merged indices and the
    direction of the fused index. Flipping every merged index together with the
    fused index leaves it unchanged, so merging a tensor and merging its
    conjugate give fused indices that are flips of each other with the same row
    layout. For a generic group, the isometry of a fused index pointing IN is
    the conjugate of the one of the flipped indices fused OUT, so merging the
    conjugate gives the conjugate of the merged tensor, and the two sides of a
    contraction can be merged independently.
    """

    indices: tuple[Index, ...]
    itags: tuple[str, ...]
    fused: Index
    slots: tuple[ReshapeSlot, ...]
    support: frozenset[tuple[tuple[Charge, ...], Charge]] | None = None

    if TYPE_CHECKING:
        _by_charges: dict[tuple[Charge, ...], tuple[ReshapeSlot, ...]] = field(
            init=False, repr=False, compare=False
        )
        _by_fused: dict[Charge, tuple[ReshapeSlot, ...]] = field(
            init=False, repr=False, compare=False
        )
        _chains: dict[tuple[tuple[Charge, ...], Charge], dg.Bridge] = field(
            init=False, repr=False, compare=False
        )
        _bridges: dict[
            tuple[tuple[Charge, ...], Charge, bool, torch.dtype, torch.device], dg.Bridge
        ] = field(init=False, repr=False, compare=False)
        _mirror: ReshapeMap | None = field(init=False, repr=False, compare=False)

    @property
    def group(self):
        """Symmetry group shared by every index of the map."""
        return self.fused.group

    @classmethod
    def build(
        cls,
        indices: Sequence[Index],
        itags: Sequence[str],
        direction: Direction = Direction.OUT,
        support: Collection[tuple[tuple[Charge, ...], Charge]] | None = None,
    ) -> ReshapeMap:
        """Lay out the fusion of `indices` into one index in `direction`.

        Parameters
        ----------
        indices:
            Indices to merge, at least two, sharing one symmetry group.
        itags:
            Tags of the merged indices, one per index.
        direction:
            Direction of the fused index.
        support:
            Pairs of a combination of sectors and a fused charge to lay out,
            with every fusion path between them. Defaults to every pair the
            indices allow.

        Returns
        -------
        ReshapeMap
            The layout of the fused index.

        Raises
        ------
        ValueError
            If fewer than two indices are given, if the indices do not share a
            group, or if the number of tags does not match.
        """
        indices = tuple(indices)
        itags = tuple(itags)
        if len(indices) < 2:
            raise ValueError(f"Need at least 2 indices to fuse, got {len(indices)}")
        if len(itags) != len(indices):
            raise ValueError(
                f"Need one itag per merged index, got {len(itags)} for {len(indices)}"
            )
        group = indices[0].group
        if any(idx.group != group for idx in indices[1:]):
            raise ValueError("All merged indices must share the same symmetry group")
        support = None if support is None else frozenset(support)

        # Direction-adjusted contributions, the convention of charge conservation:
        # an OUT charge counts as it is and an IN charge as its dual.
        def contribution(idx: Index, q: Charge) -> Charge:
            return q if idx.direction == Direction.OUT else group.dual(q)

        def channels(a: Charge, b: Charge) -> tuple[Charge, ...]:
            if group.is_abelian:
                return (group.fuse_unique(a, b),)  # type: ignore[attr-defined]
            return tuple(group.fuse_channels(a, b))  # type: ignore[attr-defined]

        # Enumerate slots in a fixed order: sector combinations in the order of
        # the sectors on each index (first index slowest), then paths in the
        # order the group lists its channels. Offsets grow in this order within
        # each fused sector.
        unordered: list[tuple[tuple[Charge, ...], tuple[Charge, ...], tuple[int, ...], Charge]] = []
        for sectors in product(*(idx.sectors for idx in indices)):
            charges = tuple(s.charge for s in sectors)
            dims = tuple(s.dim for s in sectors)
            contribs = [contribution(idx, q) for idx, q in zip(indices, charges)]
            paths: list[tuple[Charge, ...]] = [(contribs[0],)]
            for contrib in contribs[1:]:
                paths = [path + (total,) for path in paths for total in channels(path[-1], contrib)]
            for path in paths:
                total = path[-1]
                fused_charge = total if direction == Direction.OUT else group.dual(total)
                if support is None or (charges, fused_charge) in support:
                    unordered.append((charges, path[1:], dims, fused_charge))

        offsets: dict[Charge, int] = {}
        components: dict[tuple[tuple[Charge, ...], Charge], int] = {}
        slots: list[ReshapeSlot] = []
        for charges, path, dims, fused_charge in unordered:
            offset = offsets.get(fused_charge, 0)
            component = components.get((charges, fused_charge), 0)
            slots.append(ReshapeSlot(charges, path, dims, fused_charge, offset, component))
            offsets[fused_charge] = offset + math.prod(dims)
            components[(charges, fused_charge)] = component + 1

        # Sector order of the fused index follows `combine_indices`.
        fused_sectors = tuple(
            Sector(q, d) for q, d in sorted(offsets.items(), key=lambda item: str(item[0]))
        )
        fused = Index(direction=direction, group=group, sectors=fused_sectors)
        order = {q: i for i, q in enumerate(fused.charges())}
        slots.sort(key=lambda slot: (order[slot.fused_charge], slot.offset))
        return cls(
            indices=indices, itags=itags, fused=fused, slots=tuple(slots), support=support
        )

    def slots_of(self, charges: tuple[Charge, ...]) -> tuple[ReshapeSlot, ...]:
        """Return the slots of one combination of sectors, one per fusion path."""
        return self._by_charges.get(charges, ())

    def slots_in(self, fused_charge: Charge) -> tuple[ReshapeSlot, ...]:
        """Return the slots inside one sector of the fused index, by offset."""
        return self._by_fused.get(fused_charge, ())

    def isometry_bridge(
        self,
        charges: tuple[Charge, ...],
        fused_charge: Charge,
        *,
        conj: bool = False,
        dtype: torch.dtype = torch.float64,
        device: torch.device | None = None,
    ) -> dg.Bridge:
        """Return the intertwiner of the isometry block from `charges` to `fused_charge`.

        The isometry that this map stands for has, for a generic group, one
        block per combination of sectors and fused charge. Its data embeds each
        fusion path at the rows of its slot, as one component, so the block is
        known from its intertwiner alone, which this method returns. The edges
        are the merged indices flipped, followed by the fused index; with
        `conj`, every edge is flipped back, as the conjugate isometry has them.

        Parameters
        ----------
        charges:
            Charges of the merged indices.
        fused_charge:
            Charge of the fused index.
        conj:
            Whether to return the intertwiner of the conjugate isometry.
        dtype:
            Data type of the weights.
        device:
            Device of the weights. Defaults to the CPU.

        Returns
        -------
        Bridge
            Intertwiner with one weight row per fusion path, in the order of
            `ReshapeSlot.component`.
        """
        device = torch.device("cpu") if device is None else torch.device(device)
        cache_key = (charges, fused_charge, conj, dtype, device)
        bridge = self._bridges.get(cache_key)
        if bridge is None:
            chain = self._chains.get((charges, fused_charge))
            if chain is None:
                chain = self._chain_bridge(charges, fused_charge)
                self._chains[(charges, fused_charge)] = chain
            bridge = (chain.conj() if conj else chain).to(device=device, dtype=dtype)
            self._bridges[cache_key] = bridge
        return bridge

    def isometry(
        self,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | None = None,
        fused_tag: str = MERGED_TAG,
    ) -> Tensor:
        """Return the dense isometry that this map stands for.

        Contracting it with a tensor over the merged axes gives what
        `merge_axes` returns, and contracting its conjugate over the fused axis
        gives what `split_axis` returns, at the cost of a dense contraction.

        Parameters
        ----------
        dtype:
            Data type of the blocks.
        device:
            Device of the blocks. Defaults to the CPU.
        fused_tag:
            Tag of the fused index. Defaults to `"_merged_"`.

        Returns
        -------
        Tensor
            Tensor with the merged indices flipped, tagged with the merged
            itags, followed by the fused index.
        """
        device = torch.device("cpu") if device is None else torch.device(device)
        generic = not self.group.is_abelian
        fused_dims = self.fused.sector_dim_map()
        data: dict[BlockKey, torch.Tensor] = {}
        intw: dict[BlockKey, dg.Bridge] | None = {} if generic else None
        for slot in self.slots:
            key = slot.charges + (slot.fused_charge,)
            if key not in data:
                shape = slot.dims + (fused_dims[slot.fused_charge],)
                if generic:
                    assert intw is not None
                    bridge = self.isometry_bridge(
                        slot.charges, slot.fused_charge, dtype=dtype, device=device
                    )
                    intw[key] = bridge
                    shape += (bridge.weights.shape[0],)
                data[key] = torch.zeros(shape, dtype=dtype, device=device)
            # Each path embeds the rows of its slot, as one component.
            window = data[key].view((slot.rows,) + data[key].shape[len(slot.dims):])
            window = window[:, slot.offset:slot.offset + slot.rows]
            if generic:
                window = window[..., slot.component]
            window.copy_(torch.eye(slot.rows, dtype=dtype, device=device))
        return Tensor(
            indices=tuple(idx.flip() for idx in self.indices) + (self.fused,),
            itags=self.itags + (fused_tag,),
            data=data,
            intw=intw,
            dtype=dtype,
        )

    def _chain_bridge(self, charges: tuple[Charge, ...], fused_charge: Charge) -> dg.Bridge:
        """Build the isometry intertwiner by chaining 2-to-1 fusions on the weights.

        One index fuses at a time, with the normalization of `isometry`, and
        only the intertwiners are contracted: the data of every isometry block
        is an identity embedding and never needs to exist. Intermediate fused
        indices point OUT.

        A fused index pointing IN takes the conjugate of the isometry that fuses
        the flipped indices OUT. Merging a tensor and merging, into the flipped
        direction, a tensor that carries the flipped indices thus apply an
        isometry and its conjugate, whose contraction over the fused index is
        the identity; two isometries built independently would differ by
        Frobenius-Schur phases along the fusion paths.
        """
        if self.fused.direction == Direction.IN:
            return self._mirrored_bridge(charges, fused_charge)
        group = self.group
        flipped = [idx.direction.reverse() for idx in self.indices]
        n = len(self.indices)
        rows: list[torch.Tensor] = []
        spec = None
        for slot in self.slots_of(charges):
            if slot.fused_charge != fused_charge:
                continue
            # Charges of the fused edge after each step: OUT intermediates carry
            # the running total itself, the last step carries the fused charge.
            totals = slot.path[:-1] + (fused_charge,)
            directions = [Direction.OUT] * (n - 2) + [self.fused.direction]
            bridge = _fusion_bridge(
                group, (charges[0], charges[1], totals[0]),
                [flipped[0], flipped[1], directions[0]],
            )
            for i in range(2, n):
                step = _fusion_bridge(
                    group, (totals[i - 2], charges[i], totals[i - 1]),
                    [Direction.IN, flipped[i], directions[i - 1]],
                )
                x_symbol, step_spec = dg.compute_xsymbol(bridge, step, [i], [0])
                weights = torch.einsum("ia,jb,abc->ijc", bridge.weights, step.weights, x_symbol)
                bridge = dg.Bridge(cgspec=step_spec, weights=weights.reshape(1, -1))
            rows.append(bridge.weights)
            spec = bridge.cgspec
        assert spec is not None
        return dg.Bridge(cgspec=spec, weights=torch.cat(rows, dim=0))

    def _mirrored_bridge(self, charges: tuple[Charge, ...], fused_charge: Charge) -> dg.Bridge:
        """Conjugate the intertwiner of the map that fuses the flipped indices OUT.

        The two maps share charges, fused charges and offsets, and their paths
        are duals of each other, by which the weight rows are matched.
        """
        mirror = self._mirror
        if mirror is None:
            mirror = ReshapeMap.build(
                tuple(idx.flip() for idx in self.indices), self.itags, Direction.OUT,
                support=self.support,
            )
            object.__setattr__(self, "_mirror", mirror)
        dual = self.group.dual
        mirror_rows = {
            tuple(dual(q) for q in slot.path): slot.component
            for slot in mirror.slots_of(charges)
            if slot.fused_charge == fused_charge
        }
        rows = [
            mirror_rows[slot.path]
            for slot in self.slots_of(charges)
            if slot.fused_charge == fused_charge
        ]
        conjugate = mirror.isometry_bridge(charges, fused_charge).conj()
        return dg.Bridge(cgspec=conjugate.cgspec, weights=conjugate.weights[rows])

    def __post_init__(self) -> None:
        """Index the slots by sector combination and by fused charge."""
        by_charges: dict[tuple[Charge, ...], list[ReshapeSlot]] = {}
        by_fused: dict[Charge, list[ReshapeSlot]] = {}
        for slot in self.slots:
            by_charges.setdefault(slot.charges, []).append(slot)
            by_fused.setdefault(slot.fused_charge, []).append(slot)
        # The dataclass is frozen; the lookup tables and the cache of isometry
        # intertwiners are derived state.
        object.__setattr__(self, "_by_charges", {k: tuple(v) for k, v in by_charges.items()})
        object.__setattr__(self, "_by_fused", {k: tuple(v) for k, v in by_fused.items()})
        # Chained intertwiners in float64 on the CPU, and their conversions.
        object.__setattr__(self, "_chains", {})
        object.__setattr__(self, "_bridges", {})
        # For a fused index pointing IN, the map of the flipped indices fused OUT.
        object.__setattr__(self, "_mirror", None)


# --- Kernels ---


def _filled_slots(
    tensor: Tensor,
    positions: Sequence[int],
    rest: Sequence[int],
    reshape_map: ReshapeMap,
) -> frozenset[tuple[tuple[Charge, ...], Charge]]:
    """Pairs of a combination of sectors and a fused charge that blocks of `tensor` fill.

    A block fills a slot when the merged block it lands in conserves charge,
    the criterion by which the merge kernels place it.
    """
    indices = (reshape_map.fused,) + tuple(tensor.indices[i] for i in rest)
    filled = set()
    for key in tensor.data:
        charges = tuple(key[i] for i in positions)
        rest_key = tuple(key[i] for i in rest)
        for slot in reshape_map.slots_of(charges):
            if BlockSchema.charges_conserved(indices, (slot.fused_charge,) + rest_key):
                filled.add((charges, slot.fused_charge))
    return frozenset(filled)


def _merge_abelian(
    tensor: Tensor,
    positions: Sequence[int],
    rest: Sequence[int],
    reshape_map: ReshapeMap,
) -> dict[BlockKey, torch.Tensor]:
    """Copy each block of an Abelian tensor into its rows of the merged blocks."""
    perm = list(positions) + list(rest)
    fused_dims = reshape_map.fused.sector_dim_map()

    # Group the source blocks by target block first, so each target is allocated
    # once and filled by views of its row ranges.
    targets: dict[BlockKey, list[tuple[ReshapeSlot, torch.Tensor]]] = {}
    for key, arr in tensor.data.items():
        (slot,) = reshape_map.slots_of(tuple(key[i] for i in positions))
        target = (slot.fused_charge,) + tuple(key[i] for i in rest)
        targets.setdefault(target, []).append((slot, arr))

    data: dict[BlockKey, torch.Tensor] = {}
    for target, sources in targets.items():
        rest_shape = tuple(sources[0][1].shape[i] for i in rest)
        rows = fused_dims[target[0]]
        # Rows that no source block covers stay zero. A reshape would sometimes
        # avoid the copy, but it can return a view that aliases the input.
        shape = (rows,) + rest_shape
        filled = sum(slot.rows for slot, _ in sources) == rows
        block = sources[0][1].new_empty(shape) if filled else sources[0][1].new_zeros(shape)
        for slot, arr in sources:
            # The row range is contiguous, so it views as the merged dimensions
            # followed by the others, and the permuted block copies straight in.
            window = block[slot.offset:slot.offset + slot.rows].view(slot.dims + rest_shape)
            window.copy_(arr.permute(perm))
        data[target] = block
    return data


def _split_abelian(
    tensor: Tensor,
    position: int,
    reshape_map: ReshapeMap,
) -> dict[BlockKey, torch.Tensor]:
    """Cut each block of an Abelian tensor along the fused axis into its slots."""
    data: dict[BlockKey, torch.Tensor] = {}
    for key, arr in tensor.data.items():
        for slot in reshape_map.slots_in(key[position]):
            piece = arr.narrow(position, slot.offset, slot.rows).unflatten(position, slot.dims)
            new_key = key[:position] + slot.charges + key[position + 1:]
            data[new_key] = piece.clone(memory_format=torch.contiguous_format)
    return data


class _Contribution(NamedTuple):
    """Data and weights that one source block adds to a target block."""

    rows: slice
    data: torch.Tensor
    weights: torch.Tensor
    cgspec: yuzuha.CGSpec


def _merge_generic(
    tensor: Tensor,
    positions: Sequence[int],
    rest: Sequence[int],
    reshape_map: ReshapeMap,
    indices: tuple[Index, ...],
) -> tuple[dict[BlockKey, torch.Tensor], dict[BlockKey, dg.Bridge]]:
    """Merge a tensor of a generic group, coupling intertwiners by X-symbols.

    Contracting the isometry block of a slot with a source block puts the source
    data at the slot's rows, unchanged; only the intertwiners combine, through
    the X-symbol of the contraction. Each target block thus collects the data
    of its sources at disjoint rows, with one weight matrix per source.
    """
    n = len(positions)
    # The trailing component axis stays last.
    perm = list(positions) + list(rest) + [len(tensor.indices)]
    fused_dims = reshape_map.fused.sector_dim_map()

    assert tensor.intw is not None
    targets: dict[BlockKey, list[_Contribution]] = {}
    for key, arr in tensor.data.items():
        charges = tuple(key[i] for i in positions)
        rest_key = tuple(key[i] for i in rest)
        bridge = tensor.intw[key]
        moved = arr.permute(perm)
        # The source data flattened onto the rows of a slot.
        flat = moved.reshape((-1,) + tuple(moved.shape[n:]))
        couplings: dict[Charge, tuple[torch.Tensor, torch.Tensor, yuzuha.CGSpec]] = {}
        for slot in reshape_map.slots_of(charges):
            target = (slot.fused_charge,) + rest_key
            if not BlockSchema.charges_conserved(indices, target):
                continue
            if slot.fused_charge not in couplings:
                iso = reshape_map.isometry_bridge(
                    charges, slot.fused_charge, dtype=tensor.dtype, device=arr.device
                )
                x_symbol, spec = dg.compute_xsymbol(iso, bridge, list(range(n)), list(positions))
                couplings[slot.fused_charge] = (iso.weights, x_symbol, spec)
            iso_weights, x_symbol, spec = couplings[slot.fused_charge]
            # The slot's path is one row of the isometry weights.
            weights = torch.einsum(
                "a,jb,abc->jc", iso_weights[slot.component], bridge.weights, x_symbol
            )
            rows = slice(slot.offset, slot.offset + slot.rows)
            targets.setdefault(target, []).append(_Contribution(rows, flat, weights, spec))

    data: dict[BlockKey, torch.Tensor] = {}
    intw: dict[BlockKey, dg.Bridge] = {}
    for target, contributions in targets.items():
        shape = (fused_dims[target[0]],) + tuple(contributions[0].data.shape[1:-1])
        data[target], intw[target] = _assemble(contributions, shape, accumulate=False)
    return data, intw


def _split_generic(
    tensor: Tensor,
    position: int,
    reshape_map: ReshapeMap,
    indices: tuple[Index, ...],
    conj: bool,
) -> tuple[dict[BlockKey, torch.Tensor], dict[BlockKey, dg.Bridge]]:
    """Split a tensor of a generic group, coupling intertwiners by X-symbols.

    The output has the restored axes first and the other axes after them. Each
    slot of the split axis cuts its rows out of a source block; several slots,
    from different fused charges or paths, can land in one output block, where
    their contributions add up.
    """
    n = len(reshape_map.indices)
    others = [i for i in range(len(tensor.indices)) if i != position]
    assert tensor.intw is not None
    targets: dict[BlockKey, list[_Contribution]] = {}
    for key, arr in tensor.data.items():
        fused_charge = key[position]
        other_key = tuple(key[i] for i in others)
        bridge = tensor.intw[key]
        couplings: dict[tuple[Charge, ...], tuple[torch.Tensor, torch.Tensor, yuzuha.CGSpec]] = {}
        for slot in reshape_map.slots_in(fused_charge):
            target = slot.charges + other_key
            if not BlockSchema.charges_conserved(indices, target):
                continue
            if slot.charges not in couplings:
                iso = reshape_map.isometry_bridge(
                    slot.charges, fused_charge, conj=conj, dtype=tensor.dtype, device=arr.device
                )
                x_symbol, spec = dg.compute_xsymbol(iso, bridge, [n], [position])
                couplings[slot.charges] = (iso.weights, x_symbol, spec)
            iso_weights, x_symbol, spec = couplings[slot.charges]
            weights = torch.einsum(
                "a,jb,abc->jc", iso_weights[slot.component], bridge.weights, x_symbol
            )
            # Rows of the slot, unflattened and moved to the front.
            piece = arr.narrow(position, slot.offset, slot.rows).unflatten(position, slot.dims)
            piece = piece.movedim(tuple(range(position, position + n)), tuple(range(n)))
            targets.setdefault(target, []).append(
                _Contribution(slice(None), piece, weights, spec)
            )

    data: dict[BlockKey, torch.Tensor] = {}
    intw: dict[BlockKey, dg.Bridge] = {}
    for target, contributions in targets.items():
        shape = tuple(contributions[0].data.shape[:-1])
        data[target], intw[target] = _assemble(contributions, shape, accumulate=True)
    return data, intw


def _assemble(
    contributions: Sequence[_Contribution],
    shape: tuple[int, ...],
    accumulate: bool,
) -> tuple[torch.Tensor, dg.Bridge]:
    """Combine contributions into one block and its intertwiner.

    Each contribution stands for `data @ weights` in the outer multiplicity
    space of the block. When their components together fit in that space, they
    are stacked, each in its own component columns. Otherwise each is projected
    onto the canonical basis of the space, `data @ weights`, so the block keeps
    one component per basis vector and the identity as weights. Both forms
    represent the same tensor; `Tensor.regularize` compresses either one.

    Each contribution fills the rows `rows` of the block, along its first axis.
    With `accumulate`, contributions share their rows and add up; otherwise
    their rows are disjoint.
    """
    like = contributions[0].data
    spec = contributions[0].cgspec
    om = spec.om_dimension()
    total = sum(c.weights.shape[0] for c in contributions)
    stack = total <= om
    block = like.new_zeros(shape + ((total if stack else om),))
    column = 0
    for c in contributions:
        k = c.weights.shape[0]
        if stack:
            block[c.rows][..., column:column + k] = c.data
            column += k
        elif accumulate:
            block[c.rows] += c.data @ c.weights
        else:
            block[c.rows] = c.data @ c.weights
    if stack:
        weights = torch.cat([c.weights for c in contributions], dim=0)
    else:
        weights = torch.eye(om, dtype=like.dtype, device=like.device)
    return block, dg.Bridge(cgspec=spec, weights=weights)


def _fusion_bridge(
    group,
    key: tuple[Charge, Charge, Charge],
    directions: Sequence[Direction],
) -> dg.Bridge:
    """Intertwiner of one 2-to-1 fusion block, normalized as `isometry` does."""
    bridge = dg.Bridge.from_block(group, key, list(directions), device=torch.device("cpu"))
    bridge.weights[0, 0] = math.sqrt(group.irrep_dim(key[2]))
    return bridge


# --- Axis resolution ---


def _resolve_axes(tensor: Tensor, axes: Sequence[int | str]) -> list[int]:
    """Resolve axes, given by position or itag, to sorted positions, refusing duplicates."""
    n = len(tensor.indices)
    positions: list[int] = []
    for axis in axes:
        if not isinstance(axis, (int, str)):
            raise TypeError(f"Axis must be int or str, got {type(axis)}")
        if isinstance(axis, int):
            if axis < 0 or axis >= n:
                raise ValueError(f"Axis position {axis} out of range [0, {n})")
            positions.append(axis)
        elif axis not in tensor.itags:
            raise ValueError(f"Axis tag '{axis}' not found in tensor tags {tensor.itags}")
        else:
            positions.append(tensor.itags.index(axis))
    positions.sort()
    if len(axes) != len(set(axes)) or any(a == b for a, b in pairwise(positions)):
        raise ValueError("Duplicate axes specified - there are ambiguities in the provided itags")
    return positions


def merge_axes(
    tensor: Tensor,
    axes: Sequence[int | str],
    *,
    merged_tag: str | None = None,
    direction: Direction = Direction.OUT,
    compact: bool = False,
) -> tuple[Tensor, ReshapeMap]:
    """Merge several axes of a tensor into one.

    Each block is copied into its row range of the fused index, in one pass
    over the data. For a generic group, the intertwiners combine with those of
    the isometry through X-symbols, and the merged tensor is regularized.

    Parameters
    ----------
    tensor:
        Tensor whose axes are merged.
    axes:
        Axes to merge, at least two, each an integer position or an itag. The
        axes are fused in their order in the tensor, whatever their order here.
    merged_tag:
        Tag of the merged axis. Defaults to `"_merged_"`.
    direction:
        Direction of the merged axis. Defaults to `Direction.OUT`.
    compact:
        Whether to lay out only the slots that the blocks of `tensor` fill, so
        the fused index holds no rows that are zero by symmetry alone. The
        fused index then depends on the blocks of `tensor`, so merging another
        tensor with the same indices may give a different one. Defaults to
        `False`.

    Returns
    -------
    merged:
        Tensor with the merged axis first, followed by the other axes in their
        original order.
    reshape_map:
        Layout of the merged axis, which `split_axis` uses to restore the
        merged axes on any tensor that carries the fused index.

    Raises
    ------
    ValueError
        If fewer than two axes are given, if an axis is given twice, out of
        range, or not found, or if every axis of the tensor would be merged.
    TypeError
        If an axis is neither an `int` nor a `str`.

    Examples
    --------
    >>> merged, reshape_map = merge_axes(T, ['a', 'c'], merged_tag='ac')
    >>> merged.itags
    ('ac', 'b', 'd')
    >>> restored = split_axis(merged, 'ac', reshape_map)
    >>> restored.itags
    ('a', 'c', 'b', 'd')
    """
    if len(axes) < 2:
        raise ValueError(f"Need at least 2 axes to merge, got {len(axes)}")
    positions = _resolve_axes(tensor, axes)
    rest = [i for i in range(len(tensor.indices)) if i not in positions]
    if not rest:
        raise ValueError(
            "Cannot merge every axis of a tensor: at least one axis must remain unmerged"
        )

    merged_indices = [tensor.indices[i] for i in positions]
    merged_itags = [tensor.itags[i] for i in positions]
    reshape_map = ReshapeMap.build(merged_indices, merged_itags, direction)
    if compact:
        support = _filled_slots(tensor, positions, rest, reshape_map)
        reshape_map = ReshapeMap.build(merged_indices, merged_itags, direction, support)
    indices = (reshape_map.fused,) + tuple(tensor.indices[i] for i in rest)
    if tensor.intw is None:
        data, intw = _merge_abelian(tensor, positions, rest, reshape_map), None
    else:
        data, intw = _merge_generic(tensor, positions, rest, reshape_map, indices)

    merged_tag = MERGED_TAG if merged_tag is None else merged_tag
    merged = Tensor(
        indices=indices,
        itags=(merged_tag,) + tuple(tensor.itags[i] for i in rest),
        data=data,
        intw=intw,
        dtype=tensor.dtype,
        label=tensor.label,
    )
    if intw is not None:
        merged.regularize()
    return merged, reshape_map


def split_axis(tensor: Tensor, axis: int | str, reshape_map: ReshapeMap) -> Tensor:
    """Split a fused axis back into the axes it merged.

    The restored axes take the place of the split axis, in their original order
    and with their original itags. The split axis may carry the fused index of
    `reshape_map` or its flip; in the latter case the restored indices are flipped
    too, so splitting the conjugate of a merged tensor restores the conjugate.
    For a generic group, the split tensor is regularized.

    Parameters
    ----------
    tensor:
        Tensor that carries the fused index.
    axis:
        Position or itag of the axis to split.
    reshape_map:
        Layout returned by `merge_axes`.

    Returns
    -------
    Tensor
        Tensor with the axis split, with blocks that own their storage.

    Raises
    ------
    ValueError
        If the axis is out of range or not found, or if its index is neither
        the fused index of `reshape_map` nor its flip.
    TypeError
        If the axis is neither an `int` nor a `str`.

    Notes
    -----
    A slot of the fused index yields a block whenever the tensor has a block in
    its sector, even if the rows of the slot are zero. Use
    `Tensor.trim_zero_blocks` to drop those blocks.
    """
    (position,) = _resolve_axes(tensor, [axis])
    carried = tensor.indices[position]
    if carried == reshape_map.fused:
        restored = reshape_map.indices
    elif carried == reshape_map.fused.flip():
        restored = tuple(idx.flip() for idx in reshape_map.indices)
    else:
        raise ValueError(
            f"Axis {axis!r} does not carry the fused index of the reshape map or its flip"
        )
    if tensor.intw is None:
        data = _split_abelian(tensor, position, reshape_map)
        return Tensor(
            indices=tensor.indices[:position] + restored + tensor.indices[position + 1:],
            itags=tensor.itags[:position] + reshape_map.itags + tensor.itags[position + 1:],
            data=data,
            dtype=tensor.dtype,
            label=tensor.label,
        )

    # Generic groups split with the restored axes first, the order in which the
    # X-symbol couples them, and then move them into place by a permutation,
    # which applies the R-symbols.
    others = [i for i in range(len(tensor.indices)) if i != position]
    indices = restored + tuple(tensor.indices[i] for i in others)
    data, intw = _split_generic(
        tensor, position, reshape_map, indices, conj=carried == reshape_map.fused
    )
    split = Tensor(
        indices=indices,
        itags=reshape_map.itags + tuple(tensor.itags[i] for i in others),
        data=data,
        intw=intw,
        dtype=tensor.dtype,
        label=tensor.label,
    )
    n = len(restored)
    order = list(range(n, n + position)) + list(range(n)) + list(range(n + position, len(indices)))
    if order != list(range(len(indices))):
        split.permute(order, in_place=True)
    split.regularize()
    return split
