// Copyright (C) 2026 Changkai Zhang.
//
// This file is part of Nicole library.
//
// Nicole is free software: you can redistribute it and/or modify it
// under the terms of the GNU General Public License as published
// by the Free Software Foundation, either version 3 of the License,
// or (at your option) any later version.
//
// Nicole is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Nicole. If not, see <https://www.gnu.org/licenses/>.

//! Merging axes of a tensor into one, and splitting them back.
//!
//! Mirrors `nicole.proto.reshape`. Merging is a relabeling of states: every
//! combination of sectors of the merged indices, together with a path
//! through the fusion tree, owns a contiguous range of rows inside one
//! sector of the fused index. A [`ReshapeMap`] records that layout, and
//! [`merge_axes`] and [`split_axis`] move blocks in and out of their row
//! ranges by copying.
//!
//! Indices are fused left-associatively in their order in the tensor. A
//! path records the running total after each step, so an Abelian group has
//! a single path per combination of sectors, and a generic group one per
//! choice of intermediate totals.
//!
//! For a generic group, the map stands for an isometry, built block by
//! block by chaining 2-to-1 fusions, each normalized as
//! [`crate::identity::isometry`]: each block embeds its fusion paths at
//! their rows, so only its intertwiner needs computing. The intertwiner of
//! a merged or split block comes from the X-symbol of contracting that of
//! the isometry with the block's own. A fused index pointing IN takes the
//! conjugate of the isometry of the flipped indices fused OUT, so that
//! merging the two sides of a contraction independently leaves the
//! contraction unchanged.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::fmt::Display;
use std::iter;
use std::sync::{Mutex, MutexGuard, OnceLock};

use indexmap::IndexMap;
use indexmap::map::Entry as IndexEntry;
use tch::{Device, Kind, Tensor as Dense};
use yuzuha::CGSpec;

use crate::blocks::{BlockKey, charges_conserved, tuple_repr};
use crate::bridge::{Bridge, compute_xsymbol};
use crate::index::Index;
use crate::symmetry::SymmetryGroup;
use crate::tensor::{
    Blocks, DEFAULT_CUTOFF, DEFAULT_LABEL, Intertwiners, MISSING_INTW, Tensor, axis, sizes,
};
use crate::typing::{Axis, Charge, Direction, Sector};
use crate::{Error, Result};

/// The tag of the merged axis when [`merge_axes`] is given none.
pub const MERGED_TAG: &str = "_merged_";

/// Pairs of a combination of sectors and a fused charge that a layout is
/// restricted to.
pub type Support = HashSet<(BlockKey, Charge)>;

/// The row range that one combination of sectors and one fusion path
/// occupy.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReshapeSlot {
    /// The charges of the merged indices, one per index.
    pub charges: BlockKey,
    /// The running totals of the direction-adjusted charges after each
    /// pairwise fusion step, the last of which determines `fused_charge`.
    pub path: Vec<Charge>,
    /// The sector dimensions of the merged indices, one per index.
    pub dims: Vec<usize>,
    /// The charge of the fused index that holds the rows.
    pub fused_charge: Charge,
    /// The first row inside the sector `fused_charge` of the fused index.
    pub offset: usize,
    /// The row of the slot's path among the paths from `charges` to
    /// `fused_charge`, which is its row in the weights of the isometry
    /// bridge.
    pub component: usize,
}

impl ReshapeSlot {
    /// The number of rows the slot occupies.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.dims.iter().product()
    }
}

/// The key of an isometry intertwiner converted for use.
#[derive(Debug, PartialEq, Eq, Hash)]
struct BridgeKey {
    charges: BlockKey,
    fused_charge: Charge,
    conj: bool,
    kind: Kind,
    device: Device,
}

/// The intertwiners of the isometry computed so far.
#[derive(Debug, Default)]
struct Bridges {
    /// In `float64` on the CPU, by combination of sectors and fused charge.
    chains: HashMap<(BlockKey, Charge), Bridge>,
    /// In each conversion asked for.
    converted: HashMap<BridgeKey, Bridge>,
}

/// The layout of a fused index in terms of the indices it merges.
///
/// Without a support, the layout is a function of the merged indices and the
/// direction of the fused index. Flipping every merged index together with
/// the fused index leaves it unchanged, so merging a tensor and merging its
/// conjugate give fused indices that are flips of each other with the same
/// row layout.
///
/// The intertwiners of the isometry are computed on first use and kept, in
/// `float64` on the CPU and in each conversion asked for.
#[derive(Debug)]
pub struct ReshapeMap {
    indices: Vec<Index>,
    itags: Vec<String>,
    fused: Index,
    slots: Vec<ReshapeSlot>,
    support: Option<Support>,
    by_charges: HashMap<BlockKey, Vec<usize>>,
    by_fused: HashMap<Charge, Vec<usize>>,
    bridges: Mutex<Bridges>,
    /// For a fused index pointing IN, the map of the flipped indices fused
    /// OUT.
    mirror: OnceLock<Box<Self>>,
}

impl PartialEq for ReshapeMap {
    fn eq(&self, other: &Self) -> bool {
        self.indices == other.indices
            && self.itags == other.itags
            && self.fused == other.fused
            && self.slots == other.slots
            && self.support == other.support
    }
}

impl ReshapeMap {
    /// Lay out the fusion of `indices` into one index in `direction`.
    ///
    /// Slots are enumerated over the combinations of sectors, those of the
    /// first index varying slowest, and then over the fusion paths in the
    /// order the group lists its channels; offsets grow in this order within
    /// each fused sector. The sectors of the fused index are sorted by the
    /// text of their charges, as [`crate::index::combine_indices`] sorts
    /// them, and the slots by fused sector and offset. With `support`, only
    /// its pairs of a combination of sectors and a fused charge are laid out,
    /// with every fusion path between them.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for fewer than two indices, a number of tags other
    /// than that of the indices, and indices of different groups; the errors
    /// of the group's fusion rules and of [`Index::new`].
    pub fn build(
        indices: &[Index],
        itags: &[String],
        direction: Direction,
        support: Option<Support>,
    ) -> Result<Self> {
        if indices.len() < 2 {
            return Err(Error::Value(format!(
                "Need at least 2 indices to fuse, got {}",
                indices.len()
            )));
        }
        if itags.len() != indices.len() {
            return Err(Error::Value(format!(
                "Need one itag per merged index, got {} for {}",
                itags.len(),
                indices.len()
            )));
        }
        if indices[1..]
            .iter()
            .any(|index| index.group() != indices[0].group())
        {
            return Err(Error::Value(
                "All merged indices must share the same symmetry group".to_owned(),
            ));
        }

        let (mut slots, dims) = Self::lay_out(indices, direction, support.as_ref())?;
        let mut sectors: Vec<Sector> = dims
            .into_iter()
            .map(|(q, d)| Sector::from_parts(q, d))
            .collect();
        sectors.sort_by_cached_key(|sector| sector.charge().to_string());
        let fused = Index::new(direction, indices[0].group().clone(), sectors)?;
        {
            let order: HashMap<&Charge, usize> =
                fused.charges().enumerate().map(|(i, q)| (q, i)).collect();
            slots.sort_by_key(|slot| (order.get(&slot.fused_charge).copied(), slot.offset));
        }

        let mut by_charges: HashMap<BlockKey, Vec<usize>> = HashMap::new();
        let mut by_fused: HashMap<Charge, Vec<usize>> = HashMap::new();
        for (i, slot) in slots.iter().enumerate() {
            by_charges.entry(slot.charges.clone()).or_default().push(i);
            by_fused
                .entry(slot.fused_charge.clone())
                .or_default()
                .push(i);
        }
        Ok(Self {
            indices: indices.to_vec(),
            itags: itags.to_vec(),
            fused,
            slots,
            support,
            by_charges,
            by_fused,
            bridges: Mutex::default(),
            mirror: OnceLock::new(),
        })
    }

    /// The merged indices, as they appeared in the merged tensor, in tensor
    /// order.
    #[must_use]
    pub fn indices(&self) -> &[Index] {
        &self.indices
    }

    /// The tags of the merged indices, restored by [`split_axis`].
    #[must_use]
    pub fn itags(&self) -> &[String] {
        &self.itags
    }

    /// The fused index.
    #[must_use]
    pub const fn fused(&self) -> &Index {
        &self.fused
    }

    /// All slots, ordered by fused charge and then by offset.
    #[must_use]
    pub fn slots(&self) -> &[ReshapeSlot] {
        &self.slots
    }

    /// The pairs of a combination of sectors and a fused charge that the
    /// layout is restricted to, or `None` when it holds every pair the
    /// indices allow.
    #[must_use]
    pub const fn support(&self) -> Option<&Support> {
        self.support.as_ref()
    }

    /// The symmetry group shared by every index of the map.
    #[must_use]
    pub const fn group(&self) -> &SymmetryGroup {
        self.fused.group()
    }

    /// The slots of one combination of sectors, one per fusion path.
    pub fn slots_of<'a>(
        &'a self,
        charges: &[Charge],
    ) -> impl Iterator<Item = &'a ReshapeSlot> + use<'a> {
        self.by_charges
            .get(charges)
            .into_iter()
            .flatten()
            .map(|&i| &self.slots[i])
    }

    /// The slots inside one sector of the fused index, by offset.
    pub fn slots_in<'a>(
        &'a self,
        fused_charge: &Charge,
    ) -> impl Iterator<Item = &'a ReshapeSlot> + use<'a> {
        self.by_fused
            .get(fused_charge)
            .into_iter()
            .flatten()
            .map(|&i| &self.slots[i])
    }

    /// The intertwiner of the isometry block from `charges` to
    /// `fused_charge`, with one weight row per fusion path, in the order of
    /// [`ReshapeSlot::component`].
    ///
    /// The isometry that this map stands for has, for a generic group, one
    /// block per combination of sectors and fused charge. Its data embeds
    /// each fusion path at the rows of its slot, as one component, so the
    /// block is known from its intertwiner alone. The edges are the merged
    /// indices flipped, followed by the fused index; with `conj`, every edge
    /// is flipped back, as the conjugate isometry has them.
    ///
    /// # Errors
    ///
    /// [`Error::Key`] for a pair the map has no slot of, the errors of
    /// [`Bridge::from_block`], [`compute_xsymbol`], [`Bridge::conj`], and
    /// [`Bridge::to`], and [`Error::Runtime`] when libtorch cannot combine
    /// the weights.
    pub fn isometry_bridge(
        &self,
        charges: &[Charge],
        fused_charge: &Charge,
        conj: bool,
        kind: Kind,
        device: Device,
    ) -> Result<Bridge> {
        let key = BridgeKey {
            charges: charges.into(),
            fused_charge: fused_charge.clone(),
            conj,
            kind,
            device,
        };
        let mut bridges = lock(&self.bridges)?;
        if let Some(bridge) = bridges.converted.get(&key) {
            return Ok(bridge.clone());
        }
        let pair = (key.charges.clone(), key.fused_charge.clone());
        let chain = match bridges.chains.entry(pair) {
            Entry::Occupied(entry) => entry.get().clone(),
            Entry::Vacant(entry) => entry
                .insert(self.chain_bridge(charges, fused_charge)?)
                .clone(),
        };
        let bridge = if conj { chain.conj()? } else { chain }.to(device, kind)?;
        bridges.converted.insert(key, bridge.clone());
        Ok(bridge)
    }

    /// The dense isometry that this map stands for, of the merged indices
    /// flipped, tagged with the merged tags, followed by the fused index,
    /// tagged `fused_tag`.
    ///
    /// Contracting it with a tensor over the merged axes gives what
    /// [`merge_axes`] returns, and contracting its conjugate over the fused
    /// axis gives what [`split_axis`] returns, at the cost of a dense
    /// contraction.
    ///
    /// # Errors
    ///
    /// The errors of [`ReshapeMap::isometry_bridge`], and [`Error::Runtime`]
    /// when libtorch cannot create a block.
    pub fn isometry(&self, kind: Kind, device: Device, fused_tag: &str) -> Result<Tensor> {
        let generic = !self.group().is_abelian();
        let mut data = Blocks::new();
        let mut intw = generic.then(Intertwiners::new);
        for slot in &self.slots {
            let block = match data.entry(extended_key(&slot.charges, &slot.fused_charge)) {
                IndexEntry::Occupied(entry) => entry.into_mut(),
                IndexEntry::Vacant(entry) => {
                    let mut shape = slot.dims.clone();
                    shape.push(fused_dim(&self.fused, &slot.fused_charge)?);
                    if let Some(intw) = &mut intw {
                        let bridge = self.isometry_bridge(
                            &slot.charges,
                            &slot.fused_charge,
                            false,
                            kind,
                            device,
                        )?;
                        shape.push(bridge.num_components());
                        intw.insert(entry.key().clone(), bridge);
                    }
                    entry.insert(Dense::f_zeros(sizes(&shape)?, (kind, device))?)
                }
            };
            // Each path embeds the rows of its slot, as one component.
            let rows = axis(slot.rows())?;
            let window_shape: Vec<i64> = iter::once(rows)
                .chain(block.size()[slot.dims.len()..].iter().copied())
                .collect();
            let mut window =
                block
                    .f_view(window_shape.as_slice())?
                    .f_narrow(1, axis(slot.offset)?, rows)?;
            if generic {
                window = window.f_select(-1, axis(slot.component)?)?;
            }
            window.f_copy_(&Dense::f_eye(rows, (kind, device))?)?;
        }
        let indices = self
            .indices
            .iter()
            .map(Index::flip)
            .chain(iter::once(self.fused.clone()))
            .collect();
        let itags = self
            .itags
            .iter()
            .cloned()
            .chain(iter::once(fused_tag.to_owned()))
            .collect();
        Ok(Tensor::assemble(
            indices,
            itags,
            data,
            intw,
            kind,
            DEFAULT_LABEL.to_owned(),
        ))
    }

    /// The slots of `indices` fused in `direction`, restricted to `support`,
    /// in enumeration order, with the dimension each fused charge reaches.
    fn lay_out(
        indices: &[Index],
        direction: Direction,
        support: Option<&Support>,
    ) -> Result<(Vec<ReshapeSlot>, HashMap<Charge, usize>)> {
        let group = indices[0].group();
        let mut slots = Vec::new();
        let mut dims: HashMap<Charge, usize> = HashMap::new();
        let mut components: HashMap<(BlockKey, Charge), usize> = HashMap::new();
        for sectors in sector_combinations(indices) {
            let charges: BlockKey = sectors
                .iter()
                .map(|sector| sector.charge().clone())
                .collect();
            // The direction-adjusted contribution of each charge, the
            // convention of charge conservation: an OUT charge counts as it
            // is and an IN charge as its dual.
            let contributions = indices
                .iter()
                .zip(&charges)
                .map(|(index, q)| match index.direction() {
                    Direction::Out => Ok(q.clone()),
                    Direction::In => group.dual(q),
                })
                .collect::<Result<Vec<_>>>()?;
            for (path, total) in fusion_paths(group, &contributions[0], &contributions[1..])? {
                let fused_charge = match direction {
                    Direction::Out => total,
                    Direction::In => group.dual(&total)?,
                };
                let pair = (charges.clone(), fused_charge);
                if support.is_some_and(|support| !support.contains(&pair)) {
                    continue;
                }
                let offset = dims.entry(pair.1.clone()).or_insert(0);
                let component = components.entry(pair.clone()).or_insert(0);
                let (charges, fused_charge) = pair;
                let slot = ReshapeSlot {
                    charges,
                    path,
                    dims: sectors.iter().map(|sector| sector.dim()).collect(),
                    fused_charge,
                    offset: *offset,
                    component: *component,
                };
                *offset += slot.rows();
                *component += 1;
                slots.push(slot);
            }
        }
        Ok((slots, dims))
    }

    /// The slots from one combination of sectors to one fused charge, in the
    /// order of [`ReshapeSlot::component`].
    fn slots_between(
        &self,
        charges: &[Charge],
        fused_charge: &Charge,
    ) -> impl Iterator<Item = &ReshapeSlot> {
        self.slots_of(charges)
            .filter(move |slot| slot.fused_charge == *fused_charge)
    }

    /// The isometry intertwiner, built by chaining 2-to-1 fusions on the
    /// weights.
    ///
    /// One index fuses at a time, with the normalization of
    /// [`crate::identity::isometry`], and only the intertwiners are
    /// contracted. Intermediate fused indices point OUT. A fused index
    /// pointing IN takes the conjugate of the isometry that fuses the
    /// flipped indices OUT, so that an isometry and its conjugate contract
    /// over the fused index to the identity; two isometries built
    /// independently would differ by Frobenius-Schur phases along the fusion
    /// paths.
    fn chain_bridge(&self, charges: &[Charge], fused_charge: &Charge) -> Result<Bridge> {
        if self.fused.direction() == Direction::In {
            return self.mirrored_bridge(charges, fused_charge);
        }
        let paths = self
            .slots_between(charges, fused_charge)
            .map(|slot| self.path_bridge(slot))
            .collect::<Result<Vec<_>>>()?;
        let last = paths
            .last()
            .ok_or_else(|| missing_pair(charges, fused_charge))?;
        let rows: Vec<&Dense> = paths.iter().map(Bridge::weights).collect();
        Bridge::new(last.cgspec().clone(), Dense::f_cat(&rows, 0)?)
    }

    /// The intertwiner of the fusion path of one slot, as a single weight
    /// row.
    fn path_bridge(&self, slot: &ReshapeSlot) -> Result<Bridge> {
        let group = self.group();
        let charges = &slot.charges;
        let flipped: Vec<Direction> = self
            .indices
            .iter()
            .map(|index| index.direction().reverse())
            .collect();
        let last = self.indices.len() - 2;
        // The fused edge of each step points OUT, but the last one points
        // as the fused index does, and carries the fused charge.
        let fused_edge = |step: usize| {
            if step == last {
                (self.fused.direction(), &slot.fused_charge)
            } else {
                (Direction::Out, &slot.path[step])
            }
        };
        let (direction, total) = fused_edge(0);
        let mut bridge = fusion_bridge(
            group,
            &[charges[0].clone(), charges[1].clone(), total.clone()],
            [flipped[0], flipped[1], direction],
        )?;
        for step in 1..=last {
            let (direction, total) = fused_edge(step);
            let next = fusion_bridge(
                group,
                &[
                    slot.path[step - 1].clone(),
                    charges[step + 1].clone(),
                    total.clone(),
                ],
                [Direction::In, flipped[step + 1], direction],
            )?;
            let (x, cgspec) = compute_xsymbol(&bridge, &next, &[step + 1], &[0])?;
            let weights = Dense::f_einsum(
                "ia,jb,abc->ijc",
                &[bridge.weights(), next.weights(), &x],
                None::<i64>,
            )?
            .f_reshape([1, -1])?;
            bridge = Bridge::new(cgspec, weights)?;
        }
        Ok(bridge)
    }

    /// The conjugate of the intertwiner of the map that fuses the flipped
    /// indices OUT.
    ///
    /// The two maps share charges, fused charges, and offsets, and their
    /// paths are duals of each other, by which the weight rows are matched.
    fn mirrored_bridge(&self, charges: &[Charge], fused_charge: &Charge) -> Result<Bridge> {
        let mirror = if let Some(mirror) = self.mirror.get() {
            mirror
        } else {
            let flipped: Vec<Index> = self.indices.iter().map(Index::flip).collect();
            let mirror = Self::build(&flipped, &self.itags, Direction::Out, self.support.clone())?;
            self.mirror.get_or_init(|| Box::new(mirror))
        };
        let group = self.group();
        let mirror_rows = mirror
            .slots_between(charges, fused_charge)
            .map(|slot| {
                let dual = slot
                    .path
                    .iter()
                    .map(|q| group.dual(q))
                    .collect::<Result<Vec<_>>>()?;
                Ok((dual, slot.component))
            })
            .collect::<Result<HashMap<_, _>>>()?;
        let rows = self
            .slots_between(charges, fused_charge)
            .map(|slot| {
                let row = mirror_rows
                    .get(&slot.path)
                    .ok_or_else(|| missing_pair(charges, fused_charge))?;
                axis(*row)
            })
            .collect::<Result<Vec<_>>>()?;
        let conjugate = mirror
            .isometry_bridge(charges, fused_charge, false, Kind::Double, Device::Cpu)?
            .conj()?;
        let weights = conjugate
            .weights()
            .f_index_select(0, &Dense::from_slice(&rows))?;
        Bridge::new(conjugate.cgspec().clone(), weights)
    }
}

/// Merge several axes of a tensor into one, and return the merged tensor
/// with the layout of the merged axis.
///
/// Each block is copied into its row range of the fused index, in one pass
/// over the data. For a generic group, the intertwiners combine with those
/// of the isometry through X-symbols, and the merged tensor is regularized
/// by [`Tensor::regularize`] at [`DEFAULT_CUTOFF`]. The axes are fused in
/// their order in the tensor, whatever their order in `axes`, into an index
/// in `direction`, tagged `merged_tag`, by default [`MERGED_TAG`]. The
/// merged tensor has the merged axis first, followed by the other axes in
/// their order.
///
/// With `compact`, only the slots that the blocks of `tensor` fill are laid
/// out, so the fused index holds no rows that are zero by symmetry alone.
/// The fused index then depends on the blocks of `tensor`.
///
/// # Errors
///
/// [`Error::Value`] for fewer than two axes, an axis given twice, out of
/// range, or not found, and when every axis of the tensor would be merged;
/// the errors of [`ReshapeMap::build`], [`ReshapeMap::isometry_bridge`],
/// and [`Tensor::regularize`]; and [`Error::Runtime`] when libtorch cannot
/// copy a block.
pub fn merge_axes(
    tensor: &Tensor,
    axes: &[Axis],
    merged_tag: Option<&str>,
    direction: Direction,
    compact: bool,
) -> Result<(Tensor, ReshapeMap)> {
    if axes.len() < 2 {
        return Err(Error::Value(format!(
            "Need at least 2 axes to merge, got {}",
            axes.len()
        )));
    }
    let merged = resolve_axes(tensor, axes)?;
    let rest: Vec<usize> = (0..tensor.indices().len())
        .filter(|i| !merged.contains(i))
        .collect();
    if rest.is_empty() {
        return Err(Error::Value(
            "Cannot merge every axis of a tensor: at least one axis must remain unmerged"
                .to_owned(),
        ));
    }

    let axes = MergeAxes { merged, rest };

    let merged_indices: Vec<Index> = axes
        .merged
        .iter()
        .map(|&i| tensor.indices()[i].clone())
        .collect();
    let merged_itags: Vec<String> = axes
        .merged
        .iter()
        .map(|&i| tensor.itags()[i].clone())
        .collect();
    let mut reshape_map = ReshapeMap::build(&merged_indices, &merged_itags, direction, None)?;
    if compact {
        let support = filled_slots(tensor, &axes, &reshape_map)?;
        reshape_map = ReshapeMap::build(&merged_indices, &merged_itags, direction, Some(support))?;
    }
    let indices: Vec<Index> = iter::once(reshape_map.fused().clone())
        .chain(axes.rest.iter().map(|&i| tensor.indices()[i].clone()))
        .collect();
    let (data, intw) = if tensor.intw().is_none() {
        (merge_abelian(tensor, &axes, &reshape_map)?, None)
    } else {
        let (data, intw) = merge_generic(tensor, &axes, &reshape_map, &indices)?;
        (data, Some(intw))
    };

    let itags = iter::once(merged_tag.unwrap_or(MERGED_TAG).to_owned())
        .chain(axes.rest.iter().map(|&i| tensor.itags()[i].clone()))
        .collect();
    let generic = intw.is_some();
    let mut merged = Tensor::assemble(
        indices,
        itags,
        data,
        intw,
        tensor.kind(),
        tensor.label().to_owned(),
    );
    if generic {
        merged.regularize(DEFAULT_CUTOFF)?;
    }
    Ok((merged, reshape_map))
}

/// Split a fused axis back into the axes it merged.
///
/// The restored axes take the place of the split axis, in their original
/// order and with their original tags. The split axis may carry the fused
/// index of `reshape_map` or its flip; in the latter case the restored
/// indices are flipped too, so splitting the conjugate of a merged tensor
/// restores the conjugate. For a generic group, the split tensor is
/// regularized by [`Tensor::regularize`] at [`DEFAULT_CUTOFF`]. Every block
/// owns its storage.
///
/// A slot of the fused index yields a block whenever the tensor has a block
/// in its sector, even if the rows of the slot are zero.
///
/// # Errors
///
/// [`Error::Value`] for an axis out of range or not found, and for an axis
/// whose index is neither the fused index of `reshape_map` nor its flip;
/// the errors of [`ReshapeMap::isometry_bridge`], [`Tensor::permute`], and
/// [`Tensor::regularize`]; and [`Error::Runtime`] when libtorch cannot copy
/// a block.
pub fn split_axis(tensor: &Tensor, axis: &Axis, reshape_map: &ReshapeMap) -> Result<Tensor> {
    let position = resolve_axes(tensor, std::slice::from_ref(axis))?[0];
    let carried = &tensor.indices()[position];
    let restored: Vec<Index> = if carried == reshape_map.fused() {
        reshape_map.indices().to_vec()
    } else if *carried == reshape_map.fused().flip() {
        reshape_map.indices().iter().map(Index::flip).collect()
    } else {
        let shown = match axis {
            Axis::Position(position) => position.to_string(),
            Axis::Tag(tag) => format!("'{tag}'"),
        };
        return Err(Error::Value(format!(
            "Axis {shown} does not carry the fused index of the reshape map or its flip"
        )));
    };

    if tensor.intw().is_none() {
        let data = split_abelian(tensor, position, reshape_map)?;
        let (before, after) = (
            &tensor.indices()[..position],
            &tensor.indices()[position + 1..],
        );
        let indices = before
            .iter()
            .cloned()
            .chain(restored)
            .chain(after.iter().cloned())
            .collect();
        let (before, after) = (&tensor.itags()[..position], &tensor.itags()[position + 1..]);
        let itags = before
            .iter()
            .chain(reshape_map.itags())
            .chain(after)
            .cloned()
            .collect();
        return Ok(Tensor::assemble(
            indices,
            itags,
            data,
            None,
            tensor.kind(),
            tensor.label().to_owned(),
        ));
    }

    // Generic groups split with the restored axes first, the order in which
    // the X-symbol couples them, and then move them into place by a
    // permutation, which applies the R-symbols.
    let n = restored.len();
    let others: Vec<usize> = (0..tensor.indices().len())
        .filter(|&i| i != position)
        .collect();
    let indices: Vec<Index> = restored
        .into_iter()
        .chain(others.iter().map(|&i| tensor.indices()[i].clone()))
        .collect();
    let conj = carried == reshape_map.fused();
    let (data, intw) = split_generic(tensor, position, reshape_map, &indices, conj)?;
    let itags = reshape_map
        .itags()
        .iter()
        .chain(others.iter().map(|&i| &tensor.itags()[i]))
        .cloned()
        .collect();
    let total = indices.len();
    let mut split = Tensor::assemble(
        indices,
        itags,
        data,
        Some(intw),
        tensor.kind(),
        tensor.label().to_owned(),
    );
    let order: Vec<usize> = (n..n + position)
        .chain(0..n)
        .chain(n + position..total)
        .collect();
    if !order.iter().copied().eq(0..total) {
        split = split.permute(&order)?;
    }
    split.regularize(DEFAULT_CUTOFF)?;
    Ok(split)
}

/// Every choice of one sector per index, those of the first index varying
/// slowest.
fn sector_combinations(indices: &[Index]) -> impl Iterator<Item = Vec<&Sector>> {
    let total: usize = indices.iter().map(|index| index.sectors().len()).product();
    (0..total).map(move |mut flat| {
        let mut picks: Vec<&Sector> = indices
            .iter()
            .rev()
            .map(|index| {
                let sectors = index.sectors();
                let pick = &sectors[flat % sectors.len()];
                flat /= sectors.len();
                pick
            })
            .collect();
        picks.reverse();
        picks
    })
}

/// The fusion paths from `current` through the charges of `remaining`, each
/// as the running totals after every step, together with the last of them.
///
/// Paths come in the order the group lists its channels, those of the first
/// step varying slowest.
fn fusion_paths(
    group: &SymmetryGroup,
    current: &Charge,
    remaining: &[Charge],
) -> Result<Vec<(Vec<Charge>, Charge)>> {
    let Some((next, remaining)) = remaining.split_first() else {
        return Ok(vec![(Vec::new(), current.clone())]);
    };
    let pair = [current.clone(), next.clone()];
    let totals = if group.is_abelian() {
        vec![group.fuse_unique(&pair)?]
    } else {
        group.fuse_channels(&pair)?
    };
    let mut paths = Vec::new();
    for total in totals {
        for (tail, last) in fusion_paths(group, &total, remaining)? {
            paths.push((iter::once(total.clone()).chain(tail).collect(), last));
        }
    }
    Ok(paths)
}

// --- Kernels ---

/// The axes of a tensor that a merge fuses, in tensor order, and the others.
struct MergeAxes {
    merged: Vec<usize>,
    rest: Vec<usize>,
}

impl MergeAxes {
    /// The charges of the merged indices in the key of a block.
    fn charges(&self, key: &[Charge]) -> BlockKey {
        self.merged.iter().map(|&i| key[i].clone()).collect()
    }

    /// The key of the merged block that the block of `key` lands in, in the
    /// sector `fused_charge` of the fused index.
    fn target(&self, fused_charge: &Charge, key: &[Charge]) -> BlockKey {
        iter::once(fused_charge)
            .chain(self.rest.iter().map(|&i| &key[i]))
            .cloned()
            .collect()
    }

    /// The order that brings the merged axes to the front.
    fn order(&self) -> Result<Vec<i64>> {
        self.merged
            .iter()
            .chain(&self.rest)
            .map(|&i| axis(i))
            .collect()
    }
}

/// The pairs of a combination of sectors and a fused charge that blocks of
/// `tensor` fill.
///
/// A block fills a slot when the merged block it lands in conserves charge,
/// the criterion by which the merge kernels place it.
fn filled_slots(tensor: &Tensor, axes: &MergeAxes, reshape_map: &ReshapeMap) -> Result<Support> {
    let indices: Vec<&Index> = iter::once(reshape_map.fused())
        .chain(axes.rest.iter().map(|&i| &tensor.indices()[i]))
        .collect();
    let mut filled = Support::new();
    for key in tensor.data().keys() {
        let charges = axes.charges(key);
        for slot in reshape_map.slots_of(&charges) {
            if charges_conserved(&indices, &axes.target(&slot.fused_charge, key))? {
                filled.insert((charges.clone(), slot.fused_charge.clone()));
            }
        }
    }
    Ok(filled)
}

/// Copy each block of an Abelian tensor into its rows of the merged blocks.
fn merge_abelian(tensor: &Tensor, axes: &MergeAxes, reshape_map: &ReshapeMap) -> Result<Blocks> {
    let order = axes.order()?;

    // The source blocks are grouped by target block first, so each target
    // is allocated once and filled by views of its row ranges.
    let mut targets: IndexMap<BlockKey, Vec<(&ReshapeSlot, &Dense)>> = IndexMap::new();
    for (key, block) in tensor.data() {
        let mut slots = reshape_map.slots_of(&axes.charges(key));
        let (Some(slot), None) = (slots.next(), slots.next()) else {
            return Err(Error::Runtime(
                "internal error: an Abelian block with other than one slot".to_owned(),
            ));
        };
        targets
            .entry(axes.target(&slot.fused_charge, key))
            .or_default()
            .push((slot, block));
    }

    let mut data = Blocks::new();
    for (target, sources) in targets {
        let first = sources[0].1;
        let rest_shape: Vec<i64> = axes.rest.iter().map(|&i| first.size()[i]).collect();
        let rows = fused_dim(reshape_map.fused(), &target[0])?;
        // Rows that no source block covers stay zero. A reshape would
        // sometimes avoid the copy, but it can return a view that aliases
        // the input.
        let shape: Vec<i64> = iter::once(axis(rows)?)
            .chain(rest_shape.iter().copied())
            .collect();
        let filled = sources.iter().map(|(slot, _)| slot.rows()).sum::<usize>() == rows;
        let options = (first.kind(), first.device());
        let block = if filled {
            first.f_new_empty(shape.as_slice(), options)?
        } else {
            first.f_new_zeros(shape.as_slice(), options)?
        };
        for (slot, source) in sources {
            // The row range is contiguous, so it views as the merged
            // dimensions followed by the others, and the permuted block
            // copies straight in.
            let mut window_shape = sizes(&slot.dims)?;
            window_shape.extend_from_slice(&rest_shape);
            let mut window = block
                .f_narrow(0, axis(slot.offset)?, axis(slot.rows())?)?
                .f_view(window_shape.as_slice())?;
            window.f_copy_(&source.f_permute(order.as_slice())?)?;
        }
        data.insert(target, block);
    }
    Ok(data)
}

/// Cut each block of an Abelian tensor along the fused axis into its slots.
fn split_abelian(tensor: &Tensor, position: usize, reshape_map: &ReshapeMap) -> Result<Blocks> {
    let dim = axis(position)?;
    let mut data = Blocks::new();
    for (key, block) in tensor.data() {
        for slot in reshape_map.slots_in(&key[position]) {
            let piece = block
                .f_narrow(dim, axis(slot.offset)?, axis(slot.rows())?)?
                .f_unflatten(dim, sizes(&slot.dims)?.as_slice())?;
            let target: BlockKey = key[..position]
                .iter()
                .chain(slot.charges.iter())
                .chain(&key[position + 1..])
                .cloned()
                .collect();
            // A contiguous copy, as `clone(memory_format=torch.contiguous_format)`
            // makes it.
            let mut copy =
                piece.f_new_empty(piece.size().as_slice(), (piece.kind(), piece.device()))?;
            copy.f_copy_(&piece)?;
            data.insert(target, copy);
        }
    }
    Ok(data)
}

/// The coupling of an isometry intertwiner with the intertwiner of a block,
/// through the X-symbol of their contraction.
struct Coupling {
    iso_weights: Dense,
    x: Dense,
    cgspec: CGSpec,
}

impl Coupling {
    /// The coupling of `iso` over `iso_axes` with `bridge` over `axes`.
    fn new(iso: &Bridge, bridge: &Bridge, iso_axes: &[usize], axes: &[usize]) -> Result<Self> {
        let (x, cgspec) = compute_xsymbol(iso, bridge, iso_axes, axes)?;
        Ok(Self {
            iso_weights: iso.weights().shallow_clone(),
            x,
            cgspec,
        })
    }

    /// The weights of `bridge` seen through the fusion path `component`, one
    /// row of the isometry weights.
    fn weights(&self, component: usize, bridge: &Bridge) -> Result<Dense> {
        Ok(Dense::f_einsum(
            "a,jb,abc->jc",
            &[
                &self.iso_weights.f_select(0, axis(component)?)?,
                bridge.weights(),
                &self.x,
            ],
            None::<i64>,
        )?)
    }
}

/// The rows of a target block that a contribution fills, along its first
/// axis.
enum Rows {
    /// A range of its own, as an offset and a length, disjoint from those of
    /// the other contributions.
    Range(i64, i64),
    /// Every row, shared with the other contributions, which add up.
    All,
}

/// The data and weights that one source block adds to a target block.
struct Contribution {
    rows: Rows,
    data: Dense,
    weights: Dense,
    cgspec: CGSpec,
}

/// Merge a tensor of a generic group, coupling intertwiners by X-symbols.
///
/// Contracting the isometry block of a slot with a source block puts the
/// source data at the slot's rows, unchanged; only the intertwiners
/// combine, through the X-symbol of the contraction. Each target block thus
/// collects the data of its sources at disjoint rows, with one weight matrix
/// per source.
fn merge_generic(
    tensor: &Tensor,
    axes: &MergeAxes,
    reshape_map: &ReshapeMap,
    indices: &[Index],
) -> Result<(Blocks, Intertwiners)> {
    let intw = tensor
        .intw()
        .ok_or_else(|| Error::Value(MISSING_INTW.to_owned()))?;
    let n = axes.merged.len();
    let iso_axes: Vec<usize> = (0..n).collect();
    // The trailing component axis stays last.
    let mut order = axes.order()?;
    order.push(axis(tensor.indices().len())?);
    let refs: Vec<&Index> = indices.iter().collect();

    let mut targets: IndexMap<BlockKey, Vec<Contribution>> = IndexMap::new();
    for (key, block) in tensor.data() {
        let charges = axes.charges(key);
        let bridge = intw.get(key).ok_or_else(|| Error::Key(tuple_repr(key)))?;
        let moved = block.f_permute(order.as_slice())?;
        // The source data flattened onto the rows of a slot.
        let flat_shape: Vec<i64> = iter::once(-1)
            .chain(moved.size()[n..].iter().copied())
            .collect();
        let flat = moved.f_reshape(flat_shape.as_slice())?;
        let mut couplings: HashMap<Charge, Coupling> = HashMap::new();
        for slot in reshape_map.slots_of(&charges) {
            let target = axes.target(&slot.fused_charge, key);
            if !charges_conserved(&refs, &target)? {
                continue;
            }
            let coupling = match couplings.entry(slot.fused_charge.clone()) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let iso = reshape_map.isometry_bridge(
                        &charges,
                        &slot.fused_charge,
                        false,
                        tensor.kind(),
                        block.device(),
                    )?;
                    entry.insert(Coupling::new(&iso, bridge, &iso_axes, &axes.merged)?)
                }
            };
            targets.entry(target).or_default().push(Contribution {
                rows: Rows::Range(axis(slot.offset)?, axis(slot.rows())?),
                data: flat.shallow_clone(),
                weights: coupling.weights(slot.component, bridge)?,
                cgspec: coupling.cgspec.clone(),
            });
        }
    }

    let mut data = Blocks::new();
    let mut bridges = Intertwiners::new();
    for (target, contributions) in targets {
        let size = contributions[0].data.size();
        let shape: Vec<i64> = iter::once(axis(fused_dim(reshape_map.fused(), &target[0])?)?)
            .chain(size[1..size.len() - 1].iter().copied())
            .collect();
        let (block, bridge) = assemble(&contributions, &shape)?;
        data.insert(target.clone(), block);
        bridges.insert(target, bridge);
    }
    Ok((data, bridges))
}

/// Split a tensor of a generic group, coupling intertwiners by X-symbols.
///
/// The output has the restored axes first and the other axes after them.
/// Each slot of the split axis cuts its rows out of a source block; several
/// slots, from different fused charges or paths, can land in one output
/// block, where their contributions add up.
fn split_generic(
    tensor: &Tensor,
    position: usize,
    reshape_map: &ReshapeMap,
    indices: &[Index],
    conj: bool,
) -> Result<(Blocks, Intertwiners)> {
    let intw = tensor
        .intw()
        .ok_or_else(|| Error::Value(MISSING_INTW.to_owned()))?;
    let n = reshape_map.indices().len();
    let dim = axis(position)?;
    let others: Vec<usize> = (0..tensor.indices().len())
        .filter(|&i| i != position)
        .collect();
    let source = (position..position + n)
        .map(axis)
        .collect::<Result<Vec<_>>>()?;
    let destination = (0..n).map(axis).collect::<Result<Vec<_>>>()?;
    let refs: Vec<&Index> = indices.iter().collect();

    let mut targets: IndexMap<BlockKey, Vec<Contribution>> = IndexMap::new();
    for (key, block) in tensor.data() {
        let fused_charge = &key[position];
        let bridge = intw.get(key).ok_or_else(|| Error::Key(tuple_repr(key)))?;
        let mut couplings: HashMap<BlockKey, Coupling> = HashMap::new();
        for slot in reshape_map.slots_in(fused_charge) {
            let target: BlockKey = slot
                .charges
                .iter()
                .chain(others.iter().map(|&i| &key[i]))
                .cloned()
                .collect();
            if !charges_conserved(&refs, &target)? {
                continue;
            }
            let coupling = match couplings.entry(slot.charges.clone()) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let iso = reshape_map.isometry_bridge(
                        &slot.charges,
                        fused_charge,
                        conj,
                        tensor.kind(),
                        block.device(),
                    )?;
                    entry.insert(Coupling::new(&iso, bridge, &[n], &[position])?)
                }
            };
            // The rows of the slot, unflattened and moved to the front.
            let piece = block
                .f_narrow(dim, axis(slot.offset)?, axis(slot.rows())?)?
                .f_unflatten(dim, sizes(&slot.dims)?.as_slice())?
                .f_movedim(source.as_slice(), destination.as_slice())?;
            targets.entry(target).or_default().push(Contribution {
                rows: Rows::All,
                data: piece,
                weights: coupling.weights(slot.component, bridge)?,
                cgspec: coupling.cgspec.clone(),
            });
        }
    }

    let mut data = Blocks::new();
    let mut bridges = Intertwiners::new();
    for (target, contributions) in targets {
        let size = contributions[0].data.size();
        let (block, bridge) = assemble(&contributions, &size[..size.len() - 1])?;
        data.insert(target.clone(), block);
        bridges.insert(target, bridge);
    }
    Ok((data, bridges))
}

/// Combine contributions into one block of `shape`, followed by its
/// component axis, and its intertwiner.
///
/// Each contribution stands for `data @ weights` in the outer multiplicity
/// space of the block. When their components together fit in that space,
/// they are stacked, each in its own component columns. Otherwise each is
/// projected onto the canonical basis of the space, so the block keeps one
/// component per basis vector and the identity as weights. Both forms
/// represent the same tensor; [`Tensor::regularize`] compresses either one.
fn assemble(contributions: &[Contribution], shape: &[i64]) -> Result<(Dense, Bridge)> {
    let like = &contributions[0].data;
    let cgspec = &contributions[0].cgspec;
    let om = axis(cgspec.om_dimension())?;
    let total: i64 = contributions
        .iter()
        .map(|contribution| contribution.weights.size()[0])
        .sum();
    let stack = total <= om;
    let block_shape: Vec<i64> = shape
        .iter()
        .copied()
        .chain(iter::once(if stack { total } else { om }))
        .collect();
    let block = like.f_new_zeros(block_shape.as_slice(), (like.kind(), like.device()))?;
    let mut column = 0;
    for contribution in contributions {
        let mut rows = match contribution.rows {
            Rows::Range(offset, length) => block.f_narrow(0, offset, length)?,
            Rows::All => block.shallow_clone(),
        };
        if stack {
            let k = contribution.weights.size()[0];
            rows.f_narrow(-1, column, k)?.f_copy_(&contribution.data)?;
            column += k;
            continue;
        }
        let projected = contribution.data.f_matmul(&contribution.weights)?;
        match contribution.rows {
            Rows::Range(..) => rows.f_copy_(&projected)?,
            Rows::All => {
                let _ = rows.f_add_(&projected)?;
            }
        }
    }
    let weights = if stack {
        let rows: Vec<&Dense> = contributions
            .iter()
            .map(|contribution| &contribution.weights)
            .collect();
        Dense::f_cat(&rows, 0)?
    } else {
        Dense::f_eye(om, (like.kind(), like.device()))?
    };
    Ok((block, Bridge::new(cgspec.clone(), weights)?))
}

/// The intertwiner of one 2-to-1 fusion block, normalized as
/// [`crate::identity::isometry`] normalizes it, in `float64` on the CPU.
fn fusion_bridge(
    group: &SymmetryGroup,
    key: &[Charge; 3],
    directions: [Direction; 3],
) -> Result<Bridge> {
    let bridge = Bridge::from_block(group, key, &directions, None, Kind::Double, Device::Cpu)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "irrep dimensions are far below 2^53, as Python's math.sqrt takes them"
    )]
    let weight = (group.irrep_dim(&key[2])? as f64).sqrt();
    let _ = bridge.weights().f_get(0)?.f_get(0)?.f_fill_(weight)?;
    Ok(bridge)
}

/// The key of `charges` followed by `last`.
fn extended_key(charges: &[Charge], last: &Charge) -> BlockKey {
    charges.iter().chain(iter::once(last)).cloned().collect()
}

/// The dimension of the sector `charge` of the fused index.
fn fused_dim(fused: &Index, charge: &Charge) -> Result<usize> {
    fused
        .sector_dim(charge)
        .ok_or_else(|| Error::Key(charge.to_string()))
}

/// The refusal of an isometry intertwiner for a pair the map has no slot
/// of.
fn missing_pair(charges: &[Charge], fused_charge: &Charge) -> Error {
    Error::Key(format!("{} -> {fused_charge}", tuple_repr(charges)))
}

/// The value behind `mutex`.
fn lock<T>(mutex: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    mutex
        .lock()
        .map_err(|_| Error::Runtime("internal error: a poisoned lock".to_owned()))
}

// --- Axis resolution ---

/// The refusal of the axis position `axis` of a tensor of `n` indices, as
/// [`merge_axes`] and [`split_axis`] word it.
pub(crate) fn axis_position_out_of_range(axis: impl Display, n: usize) -> Error {
    Error::Value(format!("Axis position {axis} out of range [0, {n})"))
}

/// Tags as Python shows a tuple of them, such as `('a', 'b')`.
fn tags_repr(tags: &[String]) -> String {
    let quoted: Vec<String> = tags.iter().map(|tag| format!("'{tag}'")).collect();
    match quoted.as_slice() {
        [one] => format!("({one},)"),
        _ => format!("({})", quoted.join(", ")),
    }
}

/// The positions of `axes`, given by position or tag, sorted.
///
/// A tag stands for the first axis that carries it.
///
/// # Errors
///
/// [`Error::Value`] for a position out of range, a tag the tensor lacks,
/// and an axis given twice, directly or once by position and once by tag.
pub(crate) fn resolve_axes(tensor: &Tensor, axes: &[Axis]) -> Result<Vec<usize>> {
    let n = tensor.indices().len();
    let mut positions = axes
        .iter()
        .map(|axis| match axis {
            Axis::Position(position) if *position < n => Ok(*position),
            Axis::Position(position) => Err(axis_position_out_of_range(position, n)),
            Axis::Tag(tag) => tensor
                .itags()
                .iter()
                .position(|candidate| candidate == tag)
                .ok_or_else(|| {
                    Error::Value(format!(
                        "Axis tag '{tag}' not found in tensor tags {}",
                        tags_repr(tensor.itags())
                    ))
                }),
        })
        .collect::<Result<Vec<_>>>()?;
    positions.sort_unstable();
    let repeated = axes
        .iter()
        .enumerate()
        .any(|(i, axis)| axes[..i].contains(axis));
    if repeated || positions.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(Error::Value(
            "Duplicate axes specified - there are ambiguities in the provided itags".to_owned(),
        ));
    }
    Ok(positions)
}
