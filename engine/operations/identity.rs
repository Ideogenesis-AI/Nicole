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

//! Canonical identity and fusion tensors.
//!
//! Mirrors `nicole.proto.identity`. [`identity`] pairs an index with its
//! flip, [`isometry`] fuses two indices into one, and [`isometry_n`] fuses
//! any number of them by a chain of [`isometry`]. A generic block carries a
//! bridge of one component, weighted by the square root of the irrep
//! dimension of the charge it fuses to. The blocks come in the order of the
//! sectors of the indices, those of the first index varying slowest, as the
//! prototype inserts them.

use std::collections::HashMap;

use tch::{Device, Kind, Tensor as Dense};

use super::contract::{ContractAxes, contract};
use crate::blocks::BlockKey;
use crate::bridge::Bridge;
use crate::index::{Index, combine_indices};
use crate::symmetry::SymmetryGroup;
use crate::tensor::{
    Blocks, DEFAULT_ITAG, DEFAULT_LABEL, Intertwiners, Tensor, check_structure, sizes,
};
use crate::typing::{Charge, Direction, normalize_kind_for_device};
use crate::{Error, Result};

/// The identity of order two between `index` and its flip.
///
/// Each sector of `index` gives the block `(q, q)`, an identity matrix of
/// its dimension, with a trailing component axis and a bridge of weight
/// `sqrt(irrep_dim(q))` for a generic group. The tags default to
/// [`DEFAULT_ITAG`]. On MPS, `float64` and `complex128` become `float32` and
/// `complex64`.
///
/// # Errors
///
/// [`Error::Value`] for a number of tags other than two, the errors of
/// [`Bridge::from_block`], and [`Error::Runtime`] when libtorch cannot
/// create a block.
///
/// # Examples
///
/// ```
/// use nicole::identity::identity;
/// use nicole::index::Index;
/// use nicole::symmetry::U1Group;
/// use nicole::typing::{Charge, Direction, Sector};
/// use tch::{Device, Kind};
///
/// let sectors = vec![Sector::new(Charge::Int(0), 2)?, Sector::new(Charge::Int(1), 1)?];
/// let index = Index::new(Direction::Out, U1Group.into(), sectors)?;
/// let eye = identity(&index, Kind::Double, Device::Cpu, None)?;
/// assert_eq!(eye.indices(), [index.clone(), index.flip()]);
/// assert_eq!(eye.data().len(), 2);
/// # Ok::<(), nicole::Error>(())
/// ```
pub fn identity(
    index: &Index,
    kind: Kind,
    device: Device,
    itags: Option<Vec<String>>,
) -> Result<Tensor> {
    let kind = normalize_kind_for_device(kind, device);
    let indices = vec![index.clone(), index.flip()];
    let itags = itags.unwrap_or_else(|| default_itags(2));
    check_structure(&indices, itags.len())?;
    let group = index.group();
    let directions = [index.direction(), index.direction().reverse()];

    let mut data = Blocks::new();
    let mut intw = (!group.is_abelian()).then(Intertwiners::new);
    for sector in index.sectors() {
        let charge = sector.charge();
        let key: BlockKey = Box::new([charge.clone(), charge.clone()]);
        let eye = Dense::f_eye(sizes(&[sector.dim()])?[0], (kind, device))?;
        let block = match &mut intw {
            Some(intw) => {
                let bridge = weighted_bridge(group, &key, &directions, charge, kind, device)?;
                intw.insert(key.clone(), bridge);
                eye.f_unsqueeze(-1)?
            }
            None => eye,
        };
        data.insert(key, block);
    }
    Ok(Tensor::assemble(
        indices,
        itags,
        data,
        intw,
        kind,
        DEFAULT_LABEL.to_owned(),
    ))
}

/// The tensor of order three fusing `first` and `second` into one index.
///
/// The fused index is the [`combine_indices`] of the two in
/// `fused_direction`, which defaults to the reverse of the direction of
/// `first`. Each pair of sectors fuses to one charge for an Abelian group,
/// and to each of its channels for a generic one. The block of a pair
/// embeds its states into the fused sector after those of the pairs before
/// it: the state `(i, j)` goes to `offset + i * d_second + j`. A generic
/// block has a trailing component axis and a bridge of weight
/// `sqrt(irrep_dim)` of the fused charge. The tags default to
/// [`DEFAULT_ITAG`].
///
/// # Errors
///
/// [`Error::Value`] for indices of different groups and for a number of
/// tags other than three, the errors of [`combine_indices`] and
/// [`Bridge::from_block`], and [`Error::Runtime`] when libtorch cannot
/// create a block.
pub fn isometry(
    first: &Index,
    second: &Index,
    kind: Kind,
    device: Device,
    itags: Option<Vec<String>>,
    fused_direction: Option<Direction>,
) -> Result<Tensor> {
    if first.group() != second.group() {
        return Err(Error::Value(
            "Both indices must share the same symmetry group".to_owned(),
        ));
    }
    let group = first.group();
    let kind = normalize_kind_for_device(kind, device);
    let direction = fused_direction.unwrap_or_else(|| first.direction().reverse());
    let fused = combine_indices(direction, &[first, second])?;
    let indices = vec![first.clone(), second.clone(), fused];
    let itags = itags.unwrap_or_else(|| default_itags(3));
    check_structure(&indices, itags.len())?;
    let generic = !group.is_abelian();
    let directions = [first.direction(), second.direction(), direction];

    let mut data = Blocks::new();
    let mut intw = generic.then(Intertwiners::new);
    let mut offsets: HashMap<Charge, usize> = HashMap::new();
    for sa in first.sectors() {
        for sb in second.sectors() {
            let contributions = [
                fused_contribution(first, sa.charge())?,
                fused_contribution(second, sb.charge())?,
            ];
            let totals = if generic {
                group.fuse_channels(&contributions)?
            } else {
                vec![group.fuse_unique(&contributions)?]
            };
            for total in totals {
                let qf = match direction {
                    Direction::In => group.dual(&total)?,
                    Direction::Out => total,
                };
                let fused_dim = indices[2]
                    .sector_dim(&qf)
                    .ok_or_else(|| Error::Key(qf.to_string()))?;
                let offset = offsets.entry(qf.clone()).or_insert(0);
                let shape = [sa.dim(), sb.dim(), fused_dim];
                let block = fusion_block(shape, *offset, generic, kind, device)?;
                *offset += sa.dim() * sb.dim();
                let key: BlockKey = Box::new([sa.charge().clone(), sb.charge().clone(), qf]);
                if let Some(intw) = &mut intw {
                    let bridge = weighted_bridge(group, &key, &directions, &key[2], kind, device)?;
                    intw.insert(key.clone(), bridge);
                }
                data.insert(key, block);
            }
        }
    }
    Ok(Tensor::assemble(
        indices,
        itags,
        data,
        intw,
        kind,
        DEFAULT_LABEL.to_owned(),
    ))
}

/// The tensor of order `n + 1` fusing `n` indices into one.
///
/// The first `n` indices are the flips of `indices`, so that they contract
/// with the indices themselves, and the last is the fused index, in
/// `direction`. The flipped indices are fused by [`isometry`] in the order
/// of increasing dimension, which keeps the intermediate tensors small, each
/// step contracted with the outcome so far and fusing outgoing, and the last
/// in `direction`. The axes are then permuted back into the order of
/// `indices`. The tags default to [`DEFAULT_ITAG`].
///
/// # Errors
///
/// [`Error::Value`] for fewer than two indices, indices of different groups,
/// and a number of tags other than `n + 1`, and the errors of [`isometry`],
/// [`contract`], and [`Tensor::permute`].
pub fn isometry_n(
    indices: &[Index],
    kind: Kind,
    device: Device,
    itags: Option<Vec<String>>,
    direction: Direction,
) -> Result<Tensor> {
    let n = indices.len();
    if n < 2 {
        return Err(Error::Value(format!(
            "Need at least 2 indices to fuse, got {n}"
        )));
    }
    let group = indices[0].group();
    if let Some((i, index)) = indices
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, index)| index.group() != group)
    {
        return Err(Error::Value(format!(
            "All indices must share the same symmetry group. Index 0 has group {}, but index \
             {i} has group {}",
            group.repr(),
            index.group().repr()
        )));
    }
    if let Some(itags) = &itags
        && itags.len() != n + 1
    {
        return Err(Error::Value(format!(
            "itags must have length {} (n indices + 1 fused), got {}",
            n + 1,
            itags.len()
        )));
    }

    let flipped: Vec<Index> = indices.iter().map(Index::flip).collect();
    // The original position of each index in the order of fusion; the sort
    // is stable, as the prototype's.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| flipped[i].dim());

    let step_direction = |i: usize| {
        if i == n - 1 {
            direction
        } else {
            Direction::Out
        }
    };
    let mut fused = isometry(
        &flipped[order[0]],
        &flipped[order[1]],
        kind,
        device,
        Some(tags(&["_iso_n_0", "_iso_n_1", "_iso_n_fused_0"])),
        Some(step_direction(1)),
    )?;
    for (i, &next) in order.iter().enumerate().skip(2) {
        let last = fused.indices().len() - 1;
        let step = isometry(
            &fused.indices()[last].flip(),
            &flipped[next],
            kind,
            device,
            Some(vec![
                fused.itags()[last].clone(),
                format!("_iso_n_{i}"),
                format!("_iso_n_fused_{i}"),
            ]),
            Some(step_direction(i)),
        )?;
        let axes = ContractAxes::Pairs {
            a: &[last],
            b: &[0],
        };
        fused = contract(&fused, &step, axes, None)?;
    }

    let mut perm = vec![0; n + 1];
    for (position, &original) in order.iter().enumerate() {
        perm[original] = position;
    }
    perm[n] = n;
    let mut fused = fused.permute(&perm)?;
    fused.retag_all(itags.unwrap_or_else(|| default_itags(n + 1)))?;
    Ok(fused)
}

/// What the charge of a key contributes at an index to the fused charge:
/// the charge itself when the index is incoming, its dual when outgoing, as
/// [`combine_indices`] counts it.
fn fused_contribution(index: &Index, charge: &Charge) -> Result<Charge> {
    match index.direction() {
        Direction::In => Ok(charge.clone()),
        Direction::Out => index.group().dual(charge),
    }
}

/// The block of `shape`, `(d_first, d_second, d_fused)`, that embeds the
/// states of a pair of sectors into the fused sector from `offset` on, with
/// a trailing component axis for a generic block.
fn fusion_block(
    shape: [usize; 3],
    offset: usize,
    generic: bool,
    kind: Kind,
    device: Device,
) -> Result<Dense> {
    let [da, db, _] = shape;
    let offset = sizes(&[offset])?[0];
    let width = sizes(&[da * db])?[0];
    let mut block_shape = sizes(&shape)?;
    let mut embedding_shape = vec![block_shape[0], block_shape[1], width];
    if generic {
        block_shape.push(1);
        embedding_shape.push(1);
    }
    let block = Dense::f_zeros(&block_shape, (kind, device))?;
    // The rows of an identity of the width of the pair, reshaped, map
    // `(i, j)` to the column `i * d_second + j` of the window.
    let embedding = Dense::f_eye(width, (kind, device))?.f_reshape(&embedding_shape)?;
    let mut window = block.f_narrow(2, offset, width)?;
    window.f_copy_(&embedding)?;
    Ok(block)
}

/// The bridge of the block `key`, of one component weighted by the square
/// root of the irrep dimension of `charge`.
///
/// The root is taken in `kind`, as the prototype's `torch.sqrt` of a tensor
/// of that dtype takes it, and written into the weights of
/// [`Bridge::from_block`].
pub(crate) fn weighted_bridge(
    group: &SymmetryGroup,
    key: &[Charge],
    directions: &[Direction],
    charge: &Charge,
    kind: Kind,
    device: Device,
) -> Result<Bridge> {
    let bridge = Bridge::from_block(group, key, directions, None, kind, device)?;
    let weight = Dense::from(group.irrep_dim(charge)?)
        .f_to_kind(kind)?
        .f_sqrt()?;
    let mut entry = bridge.weights().f_get(0)?.f_get(0)?;
    entry.f_copy_(&weight)?;
    Ok(bridge)
}

/// `n` default tags.
fn default_itags(n: usize) -> Vec<String> {
    vec![DEFAULT_ITAG.to_owned(); n]
}

/// The tags as owned strings.
fn tags(tags: &[&str]) -> Vec<String> {
    tags.iter().map(|&tag| tag.to_owned()).collect()
}
