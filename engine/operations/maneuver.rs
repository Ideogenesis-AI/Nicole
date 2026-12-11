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

//! Standalone tensor maneuvers.
//!
//! Mirrors `nicole.proto.maneuver`: numerical comparison, the functional
//! forms of conjugation and axis reordering, block selection, direct sums,
//! diagonal matrices and their inverses, merging axes, and inverting a bond
//! between two tensors. Where a method of [`Tensor`] returns blocks that are
//! views of its own, the function of the same name here returns a tensor
//! that owns its blocks, as the prototype's functions do.

use std::collections::BTreeSet;
use std::fmt::Display;

use tch::{Device, Kind, Tensor as Dense};

use super::contract::{ContractAxes, contract};
use super::identity::{isometry_n, weighted_bridge};
use crate::blocks::{BlockKey, DEFAULT_ATOL, DEFAULT_RTOL, block_add, block_compress, tuple_repr};
use crate::bridge::{Bridge, deep_copy, fs_phase, size_repr};
use crate::index::Index;
use crate::tensor::{
    Blocks, DEFAULT_CUTOFF, Intertwiners, MISSING_INTW, Tensor, axis, promote_tensors,
    prune_unused_sectors, sizes, truth,
};
use crate::typing::{Axis, Charge, Direction, Sector, is_complex, is_floating_point};
use crate::{Error, Result};

/// The label of a diagonal matrix, which [`inv`] trusts to be diagonal.
pub const DIAGONAL_LABEL: &str = "Diagonal";

/// The tag of the merged axis when [`merge_axes`] is given none.
pub const MERGED_TAG: &str = "_merged_";

/// The tags of a diagonal matrix when [`diag`] is given none.
pub const BOND_TAGS: [&str; 2] = ["_bond_L", "_bond_R"];

/// Whether two tensors are numerically equal within the given tolerances.
///
/// The tensors must have the same indices; they are then equal when they
/// have the same block keys and every pair of blocks is close by
/// `torch.allclose`. A generic block is compared as its physical tensor, the
/// block flattened to a matrix times the weights of its bridge, which is
/// invariant under a change of gauge of the reduced representation. A
/// tensor with intertwiners and one without are never equal.
///
/// # Errors
///
/// [`Error::Value`] for tensors of different orders or indices, and
/// [`Error::Runtime`] when libtorch cannot compare two blocks, as for
/// different dtypes.
pub fn allclose(a: &Tensor, b: &Tensor, rtol: f64, atol: f64) -> Result<bool> {
    if a.indices().len() != b.indices().len() {
        return Err(Error::Value(format!(
            "Cannot compare tensors of different order: {} vs {}",
            a.indices().len(),
            b.indices().len()
        )));
    }
    if a.indices() != b.indices() {
        return Err(Error::Value(
            "Tensors have incompatible index structure".to_owned(),
        ));
    }
    if a.data().len() != b.data().len() || a.data().keys().any(|key| !b.data().contains_key(key)) {
        return Ok(false);
    }
    match (a.intw(), b.intw()) {
        (Some(intw_a), Some(intw_b)) => {
            for (key, block_a) in a.data() {
                let physical_a = physical(block_a, bridge_at(intw_a, key)?)?;
                let physical_b = physical(&b.data()[key], bridge_at(intw_b, key)?)?;
                if !physical_a.f_allclose(&physical_b, rtol, atol, false)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (None, None) => {
            for (key, block_a) in a.data() {
                if !block_a.f_allclose(&b.data()[key], rtol, atol, false)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// The conjugate tensor, holding copies of the conjugated blocks.
///
/// As [`Tensor::conj`], whose blocks are views, with every block copied
/// into storage of its own.
///
/// # Errors
///
/// The errors of [`Tensor::conj`], and [`Error::Runtime`] when libtorch
/// cannot copy a block.
pub fn conj(tensor: &Tensor) -> Result<Tensor> {
    owning(tensor.conj()?)
}

/// The tensor with its axes in the given order, holding copies of the
/// permuted blocks.
///
/// As [`Tensor::permute`], whose blocks are views, with every block copied
/// into storage of its own. The intertwiners take the R-symbol of the
/// permutation, which gives them new weights in either form.
///
/// # Errors
///
/// The errors of [`Tensor::permute`], and [`Error::Runtime`] when libtorch
/// cannot copy a block.
pub fn permute(tensor: &Tensor, order: &[usize]) -> Result<Tensor> {
    owning(tensor.permute(order)?)
}

/// The tensor with its axes reversed, holding copies of the blocks, by
/// [`permute`].
///
/// # Errors
///
/// As [`permute`].
pub fn transpose(tensor: &Tensor) -> Result<Tensor> {
    let order: Vec<usize> = (0..tensor.indices().len()).rev().collect();
    permute(tensor, &order)
}

/// The tensor of only the blocks at `block_ids`, their positions in display
/// order counted from one, with the sectors no block uses pruned.
///
/// The blocks, and the intertwiners of a generic tensor, are copies, in the
/// order of `block_ids`; a repeated position selects its block once.
///
/// # Errors
///
/// [`Error::Index`] for a position out of range, and [`Error::Runtime`]
/// when libtorch cannot copy a block.
pub fn filter_blocks(tensor: &Tensor, block_ids: &[usize]) -> Result<Tensor> {
    let num_blocks = tensor.data().len();
    if let Some(&i) = block_ids.iter().find(|&&i| i < 1 || i > num_blocks) {
        return Err(block_id_out_of_range(i, num_blocks));
    }
    let mut data = Blocks::new();
    let mut intw = tensor.intw().map(|_| Intertwiners::new());
    for &i in block_ids {
        let key = tensor.key(i)?;
        if data.contains_key(key) {
            continue;
        }
        if let (Some(intw), Some(source)) = (&mut intw, tensor.intw()) {
            intw.insert(key.clone(), bridge_at(source, key)?.deep_clone()?);
        }
        data.insert(key.clone(), deep_copy(tensor.block(i)?)?);
    }
    let indices = prune_unused_sectors(tensor.indices(), &data)?;
    Ok(Tensor::assemble(
        indices,
        tensor.itags().to_vec(),
        data,
        intw,
        tensor.kind(),
        tensor.label().to_owned(),
    ))
}

/// The refusal of the block position `i` of a tensor of `num_blocks`
/// blocks, as [`filter_blocks`] words it.
pub(crate) fn block_id_out_of_range(i: impl Display, num_blocks: usize) -> Error {
    Error::Index(format!("Block index {i} out of range [1, {num_blocks}]"))
}

/// The direct sum of two tensors, merging the sectors of the axes `axes`.
///
/// `axes` defaults to every axis, and otherwise names at least one; a tag
/// stands for the first axis of `a` that carries it. On a merged axis, the dimensions of a charge both
/// tensors have add up, the block of `a` taking the first rows and that of
/// `b` the rest. On any other axis, a charge both tensors have must have
/// one dimension, and the index of the outcome is the union of the two.
/// The sectors of each index of the outcome are sorted by charge. The
/// operands are cast to their common dtype first, by [`promote_tensors`].
///
/// Each key of either tensor gives a block of the outcome, the keys of `a`
/// in order and then those only `b` has, in theirs. An Abelian block that
/// is zero throughout is dropped. Generic blocks are padded, added by
/// [`block_add`], and compressed by [`block_compress`] at
/// [`DEFAULT_CUTOFF`]. The outcome has the tags and the label of `a`.
///
/// The prototype visits the keys in the order of a Python set, so its
/// blocks may come in another order; the tensors are the same.
///
/// # Errors
///
/// [`Error::Value`] for tensors of different orders or without indices, no
/// axis to merge, a tag that `a` lacks, an axis out of range, indices of
/// different groups or directions, and a charge of two dimensions on an
/// axis not merged; the
/// errors of [`promote_tensors`], [`block_add`], and [`block_compress`]; and
/// [`Error::Runtime`] when libtorch cannot build a block.
pub fn oplus(a: &Tensor, b: &Tensor, axes: Option<&[Axis]>) -> Result<Tensor> {
    let n = a.indices().len();
    if n != b.indices().len() {
        return Err(Error::Value(format!(
            "Tensors must have the same number of indices, got {n} and {}",
            b.indices().len()
        )));
    }
    if n == 0 {
        return Err(Error::Value(
            "Cannot apply direct sum to scalar tensors (0 indices)".to_owned(),
        ));
    }
    let merged = merged_axes(a, axes)?;
    for (i, (index_a, index_b)) in a.indices().iter().zip(b.indices()).enumerate() {
        check_summands(i, index_a, index_b, merged[i])?;
    }

    let promoted = promote_tensors(&[a, b])?;
    let (a, b) = (&*promoted[0], &*promoted[1]);
    let indices = a
        .indices()
        .iter()
        .zip(b.indices())
        .zip(&merged)
        .map(|((index_a, index_b), &merged)| summed_index(index_a, index_b, merged))
        .collect::<Result<Vec<_>>>()?;

    let keys = a
        .data()
        .keys()
        .chain(b.data().keys().filter(|key| !a.data().contains_key(*key)));
    let mut data = Blocks::new();
    let mut intw = a.intw().map(|_| Intertwiners::new());
    for key in keys {
        let shape = key
            .iter()
            .zip(&indices)
            .map(|(charge, index)| index.sector_dim(charge).unwrap_or(0))
            .collect::<Vec<_>>();
        let starts_a = vec![0; n];
        // The block of `b` starts after the rows of `a` on a merged axis.
        let starts_b = key
            .iter()
            .zip(a.indices())
            .zip(&merged)
            .map(|((charge, index), &merged)| {
                if merged {
                    index.sector_dim(charge).unwrap_or(0)
                } else {
                    0
                }
            })
            .collect::<Vec<_>>();
        let block_a = a.data().get(key);
        let block_b = b.data().get(key);
        let device = block_a.or(block_b).map_or(Device::Cpu, Dense::device);
        match &mut intw {
            None => {
                let block = Dense::f_zeros(&sizes(&shape)?, (a.kind(), device))?;
                if let Some(block_a) = block_a {
                    place(&block, block_a, &starts_a)?;
                }
                if let Some(block_b) = block_b {
                    place(&block, block_b, &starts_b)?;
                }
                if truth(&block.f_ne(0)?.f_any()?)? {
                    data.insert(key.clone(), block);
                }
            }
            Some(intw) => {
                let summand_a = block_a
                    .map(|block| padded_summand(block, &shape, &starts_a, bridge_of(a, key)?))
                    .transpose()?;
                let summand_b = block_b
                    .map(|block| padded_summand(block, &shape, &starts_b, bridge_of(b, key)?))
                    .transpose()?;
                let (block, bridge) = block_add(
                    summand_a.as_ref().map(|(block, bridge)| (block, *bridge)),
                    summand_b.as_ref().map(|(block, bridge)| (block, *bridge)),
                    DEFAULT_RTOL,
                    DEFAULT_ATOL,
                )?;
                let (block, bridge) =
                    block_compress(&block, &bridge, DEFAULT_CUTOFF)?.unwrap_or((block, bridge));
                intw.insert(key.clone(), bridge);
                data.insert(key.clone(), block);
            }
        }
    }
    Ok(Tensor::assemble(
        indices,
        a.itags().to_vec(),
        data,
        intw,
        a.kind(),
        a.label().to_owned(),
    ))
}

/// The refusal of the axis `axis` of a direct sum of tensors of order `n`.
pub(crate) fn invalid_axis(axis: impl Display, n: usize) -> Error {
    Error::Value(format!("Invalid axis {axis}, must be in range [0, {n})"))
}

/// Whether each axis of `a` is merged by a direct sum over `axes`.
fn merged_axes(a: &Tensor, axes: Option<&[Axis]>) -> Result<Vec<bool>> {
    let n = a.indices().len();
    let Some(axes) = axes else {
        return Ok(vec![true; n]);
    };
    // Without a merged axis, the blocks of `a` and `b` would overlap.
    if axes.is_empty() {
        return Err(Error::Value(
            "Direct sum requires at least one axis to merge, got none".to_owned(),
        ));
    }
    let mut merged = vec![false; n];
    for axis in axes {
        let position = match axis {
            Axis::Position(position) => *position,
            Axis::Tag(tag) => a
                .itags()
                .iter()
                .position(|candidate| candidate == tag)
                .ok_or_else(|| Error::Value(format!("Itag '{tag}' not found in tensor A")))?,
        };
        if position >= n {
            return Err(invalid_axis(position, n));
        }
        merged[position] = true;
    }
    Ok(merged)
}

/// Check that the indices of the axis `i` of two tensors can be summed.
fn check_summands(i: usize, index_a: &Index, index_b: &Index, merged: bool) -> Result<()> {
    if index_a.group() != index_b.group() {
        return Err(Error::Value(format!(
            "Index {i}: Tensors must have the same symmetry group, got {} and {}",
            index_a.group().class_name(),
            index_b.group().class_name()
        )));
    }
    if index_a.direction() != index_b.direction() {
        return Err(Error::Value(format!(
            "Index {i}: Tensors must have the same direction, got {} and {}",
            index_a.direction().value(),
            index_b.direction().value()
        )));
    }
    if merged {
        return Ok(());
    }
    for sector in index_a.sectors() {
        if let Some(dim_b) = index_b.sector_dim(sector.charge())
            && dim_b != sector.dim()
        {
            return Err(Error::Value(format!(
                "Index {i} (non-merged): Shared charge sector {} must have identical \
                 dimensions, got {} and {dim_b}",
                sector.charge(),
                sector.dim()
            )));
        }
    }
    Ok(())
}

/// The index of a direct sum on one axis: the charges of both indices,
/// sorted, each of the sum of its dimensions when `merged`, and of its one
/// dimension otherwise.
fn summed_index(index_a: &Index, index_b: &Index, merged: bool) -> Result<Index> {
    let charges: BTreeSet<&Charge> = index_a.charges().chain(index_b.charges()).collect();
    let sectors = charges
        .into_iter()
        .map(|charge| {
            let dim_a = index_a.sector_dim(charge);
            let dim_b = index_b.sector_dim(charge);
            let dim = if merged {
                dim_a.unwrap_or(0) + dim_b.unwrap_or(0)
            } else {
                dim_a.or(dim_b).unwrap_or(0)
            };
            Sector::from_parts(charge.clone(), dim)
        })
        .collect();
    Index::new(index_a.direction(), index_a.group().clone(), sectors)
}

/// A generic block of a direct sum padded with zeros to `shape`, its rows
/// from `starts` on, with its bridge.
fn padded_summand<'a>(
    block: &Dense,
    shape: &[usize],
    starts: &[usize],
    bridge: &'a Bridge,
) -> Result<(Dense, &'a Bridge)> {
    let mut padded_shape = sizes(shape)?;
    padded_shape.push(block.size().last().copied().unwrap_or(0));
    let padded = Dense::f_zeros(&padded_shape, (block.kind(), block.device()))?;
    let mut starts = starts.to_vec();
    starts.push(0);
    place(&padded, block, &starts)?;
    Ok((padded, bridge))
}

/// Copy `block` into `target` from `starts` on, one start per axis.
fn place(target: &Dense, block: &Dense, starts: &[usize]) -> Result<()> {
    let mut window = target.shallow_clone();
    for (dim, (&start, &extent)) in starts.iter().zip(&block.size()).enumerate() {
        window = window.f_narrow(axis(dim)?, sizes(&[start])?[0], extent)?;
    }
    window.f_copy_(block)?;
    Ok(())
}

/// The diagonal matrix of the one-dimensional blocks `blocks` between the
/// flip of `bond` and `bond`.
///
/// Each block becomes the diagonal of the matrix at its key, as
/// `torch.diag` makes it, cast to `kind` on `device`. A generic matrix has a
/// trailing component axis and a bridge of weight `sqrt(irrep_dim)` of its
/// charge, as [`crate::identity::identity`] builds it. `kind` defaults to
/// that of a block, and to `float64` without blocks; on MPS, `float64` and
/// `complex128` become `float32` and `complex64`. The tags default to
/// [`BOND_TAGS`], and the label is [`DIAGONAL_LABEL`].
///
/// # Errors
///
/// [`Error::Value`] for a block of another dimension, the errors of
/// [`Bridge::from_block`] for a key of another length than two, those of
/// [`Tensor::new`] for a key the indices do not admit, and
/// [`Error::Runtime`] when libtorch cannot build a block.
pub fn diag(
    blocks: &Blocks,
    bond: &Index,
    itags: Option<[String; 2]>,
    kind: Option<Kind>,
    device: Device,
) -> Result<Tensor> {
    for (key, block) in blocks {
        if block.dim() != 1 {
            return Err(Error::Value(format!(
                "diag requires all data blocks to be 1-dimensional, but block {} has shape {}",
                tuple_repr(key),
                size_repr(&block.size())
            )));
        }
    }
    let itags = itags.unwrap_or_else(|| BOND_TAGS.map(str::to_owned));
    let kind = kind.unwrap_or_else(|| blocks.values().next().map_or(Kind::Double, Dense::kind));
    let kind = crate::typing::normalize_kind_for_device(kind, device);
    let (left, right) = (bond.flip(), bond.clone());
    let group = bond.group();
    let directions = [left.direction(), right.direction()];

    let mut data = Blocks::new();
    let mut intw = (!group.is_abelian()).then(Intertwiners::new);
    for (key, block) in blocks {
        let matrix = block.f_to_device_(device, kind, false, false)?.f_diag(0)?;
        let matrix = match &mut intw {
            Some(intw) => {
                let charge = key.first().unwrap_or(&Charge::Int(0));
                let bridge = weighted_bridge(group, key, &directions, charge, kind, device)?;
                intw.insert(key.clone(), bridge);
                matrix.f_unsqueeze(-1)?
            }
            None => matrix,
        };
        data.insert(key.clone(), matrix);
    }
    Tensor::new(
        vec![left, right],
        itags.into(),
        data,
        intw,
        Some(kind),
        DIAGONAL_LABEL,
    )
}

/// The inverse of a diagonal matrix: each diagonal entry inverted, the
/// indices swapped and flipped, and the keys swapped with them.
///
/// A tensor labeled [`DIAGONAL_LABEL`] is trusted to be diagonal; any other
/// is checked to hold square blocks whose entries off the diagonal are below
/// the machine epsilon of `float64`. A generic matrix keeps its trailing
/// component axis, and the weights of its bridges, copied.
///
/// # Errors
///
/// [`Error::Value`] for a tensor of another order than two, and for a
/// block that is not square or not diagonal; [`Error::Type`] for a dtype
/// that is neither floating-point nor complex, whose inverse it could not
/// hold; [`Error::ZeroDivision`] for a diagonal entry below the machine
/// epsilon of `float64` in modulus; the errors of [`Bridge::from_block`];
/// and [`Error::Runtime`] when libtorch cannot invert a block.
pub fn inv(tensor: &Tensor) -> Result<Tensor> {
    let [index_0, index_1] = tensor.indices() else {
        return Err(Error::Value(format!(
            "inv requires a tensor with exactly 2 indices, got {}",
            tensor.indices().len()
        )));
    };
    let kind = tensor.kind();
    if !is_floating_point(kind) && !is_complex(kind) {
        return Err(Error::Type(format!(
            "inv requires a floating-point or complex tensor, got {}",
            crate::typing::kind_name(kind)
        )));
    }
    let indices = vec![index_1.flip(), index_0.flip()];
    let itags = tensor.itags().iter().rev().cloned().collect();
    let generic = tensor.intw().is_some();
    let matrix_of = |block: &Dense| -> Result<Dense> {
        if generic {
            Ok(block.f_select(-1, 0)?)
        } else {
            Ok(block.shallow_clone())
        }
    };

    if tensor.label() != DIAGONAL_LABEL {
        for (key, block) in tensor.data() {
            let matrix = matrix_of(block)?;
            let size = matrix.size();
            if size.len() != 2 || size[0] != size[1] {
                return Err(Error::Value(format!(
                    "inv requires square matrix blocks, but block {} has shape {}",
                    tuple_repr(key),
                    size_repr(&block.size())
                )));
            }
            let off_diagonal = matrix.f_sub(&matrix.f_diag(0)?.f_diag(0)?)?;
            let largest = off_diagonal.f_abs()?.f_max()?.f_double_value(&[])?;
            if largest > f64::EPSILON {
                return Err(Error::Value(format!(
                    "inv requires diagonal matrices, but block {} has non-zero off-diagonal \
                     elements (max: {largest:?})",
                    tuple_repr(key)
                )));
            }
        }
    }

    let directions = [indices[0].direction(), indices[1].direction()];
    let mut data = Blocks::new();
    let mut intw = generic.then(Intertwiners::new);
    for (key, block) in tensor.data() {
        let entries = matrix_of(block)?.f_diag(0)?;
        let small = entries.f_abs()?.f_lt(f64::EPSILON)?;
        if truth(&small.f_any()?)? {
            let positions: Vec<String> =
                Vec::<i64>::try_from(small.f_nonzero()?.f_flatten(0, -1)?)?
                    .iter()
                    .map(ToString::to_string)
                    .collect();
            return Err(Error::ZeroDivision(format!(
                "Cannot invert diagonal matrix: block {} has zero elements at diagonal positions \
                 [{}]",
                tuple_repr(key),
                positions.join(", ")
            )));
        }
        let swapped: BlockKey = key.iter().rev().cloned().collect();
        let inverse = entries.f_reciprocal()?.f_diag(0)?;
        let inverse = match &mut intw {
            Some(intw) => {
                let weights = deep_copy(bridge_of(tensor, key)?.weights())?;
                let group = tensor.group()?;
                let bridge = Bridge::from_block(
                    group,
                    &swapped,
                    &directions,
                    Some(weights),
                    kind,
                    block.device(),
                )?;
                intw.insert(swapped.clone(), bridge);
                inverse.f_unsqueeze(-1)?
            }
            None => inverse,
        };
        data.insert(swapped, inverse);
    }
    Ok(Tensor::assemble(
        indices,
        itags,
        data,
        intw,
        kind,
        tensor.label().to_owned(),
    ))
}

/// Merge axes of a tensor into one by an isometry, and return the merged
/// tensor with the conjugate of the isometry, which splits the merged axis
/// again.
///
/// The axes are taken in their order in the tensor, whatever their order in
/// `axes`, and fused by [`isometry_n`] into an index in `direction`, tagged
/// `merged_tag`, which defaults to [`MERGED_TAG`]. The merged tensor has
/// the merged axis first and then the other axes in their order. A tag
/// stands for the first axis that carries it. The isometry is built on the
/// device of the blocks, on the CPU for a tensor without blocks.
///
/// # Errors
///
/// [`Error::Value`] for fewer than two axes, an axis given twice, directly
/// or once by position and once by tag, a position out of range, and a tag
/// the tensor lacks; the errors of [`isometry_n`] and [`contract`].
pub fn merge_axes(
    tensor: &Tensor,
    axes: &[Axis],
    merged_tag: Option<&str>,
    direction: Direction,
) -> Result<(Tensor, Tensor)> {
    if axes.len() < 2 {
        return Err(Error::Value(format!(
            "Need at least 2 axes to merge, got {}",
            axes.len()
        )));
    }
    let duplicate = || {
        Error::Value(
            "Duplicate axes specified - there are ambiguities in the provided itags".to_owned(),
        )
    };
    if axes
        .iter()
        .enumerate()
        .any(|(i, axis)| axes[..i].contains(axis))
    {
        return Err(duplicate());
    }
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
    if positions.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(duplicate());
    }

    let merged_indices: Vec<Index> = positions
        .iter()
        .map(|&i| tensor.indices()[i].clone())
        .collect();
    let mut itags: Vec<String> = positions
        .iter()
        .map(|&i| tensor.itags()[i].clone())
        .collect();
    itags.push(merged_tag.unwrap_or(MERGED_TAG).to_owned());
    let isometry = isometry_n(
        &merged_indices,
        tensor.kind(),
        tensor.device().unwrap_or(Device::Cpu),
        Some(itags),
        direction,
    )?;
    let iso_axes: Vec<usize> = (0..positions.len()).collect();
    let axes = ContractAxes::Pairs {
        a: &iso_axes,
        b: &positions,
    };
    let merged = contract(&isometry, tensor, axes, None)?;
    Ok((merged, isometry.conj()?))
}

/// The refusal of the axis position `axis` of a tensor of `n` indices, as
/// [`merge_axes`] words it.
pub(crate) fn axis_position_out_of_range(axis: impl Display, n: usize) -> Error {
    Error::Value(format!("Axis position {axis} out of range [0, {n})"))
}

/// Invert both directions of a bond, a contraction pair, between two
/// tensors.
///
/// The bond is the axis `axis_a` of `a` and the axis `axis_b` of `b`, which
/// carry one tag in opposite directions. Both directions are inverted, as
/// if a cap and a cup were inserted on the bond, so that every contraction
/// over it gives what it gave before. For a generic group, the weights of
/// each bridge of `b` are first multiplied by the Frobenius-Schur phase
/// `(-1)^{2j}` of its charge at the bond when both axes are of one kind in
/// their fusion trees, leading or terminal, the terminal axis being the
/// last.
///
/// Both tensors are left as they were when the bond is refused.
///
/// # Errors
///
/// [`Error::Index`] for an axis out of range, [`Error::Value`] for axes of
/// different tags or of one direction, and the errors of [`fs_phase`] and
/// [`Tensor::invert`].
pub fn capcup(a: &mut Tensor, axis_a: usize, b: &mut Tensor, axis_b: usize) -> Result<()> {
    check_bond(a, axis_a, b, axis_b)?;
    let terminal_a = axis_a + 1 == a.indices().len();
    let mut inverted_b = with_bond_phase(b, axis_b, terminal_a)?;
    let mut inverted_a = a.clone();
    inverted_a.invert(&[axis_a])?;
    inverted_b.invert(&[axis_b])?;
    *a = inverted_a;
    *b = inverted_b;
    Ok(())
}

/// Invert both directions of a bond within one tensor, as [`capcup`] does
/// for a bond between two, with the tensor on both sides of it.
///
/// # Errors
///
/// As [`capcup`].
pub fn capcup_within(tensor: &mut Tensor, axis_a: usize, axis_b: usize) -> Result<()> {
    check_bond(tensor, axis_a, tensor, axis_b)?;
    let terminal_a = axis_a + 1 == tensor.indices().len();
    let mut inverted = with_bond_phase(tensor, axis_b, terminal_a)?;
    inverted.invert(&[axis_a])?;
    inverted.invert(&[axis_b])?;
    *tensor = inverted;
    Ok(())
}

/// The refusal of the bond axis `axis` of the tensor `side`, of `n` indices.
pub(crate) fn bond_axis_out_of_range(axis: impl Display, side: char, n: usize) -> Error {
    Error::Index(format!(
        "Bond axis {axis} out of range for tensor {side} of {n} indices"
    ))
}

/// Check that the axis `axis_a` of `a` and the axis `axis_b` of `b` form a
/// bond.
fn check_bond(a: &Tensor, axis_a: usize, b: &Tensor, axis_b: usize) -> Result<()> {
    let (Some(index_a), Some(tag_a)) = (a.indices().get(axis_a), a.itags().get(axis_a)) else {
        return Err(bond_axis_out_of_range(axis_a, 'A', a.indices().len()));
    };
    let (Some(index_b), Some(tag_b)) = (b.indices().get(axis_b), b.itags().get(axis_b)) else {
        return Err(bond_axis_out_of_range(axis_b, 'B', b.indices().len()));
    };
    if tag_a != tag_b {
        return Err(Error::Value(format!(
            "Index tags do not match: '{tag_a}' vs '{tag_b}'"
        )));
    }
    if index_a.direction() == index_b.direction() {
        return Err(Error::Value(format!(
            "Indices must have opposite directions for a contraction pair, but both have \
             direction {}",
            index_a.direction().value()
        )));
    }
    Ok(())
}

/// `b` with the weights of each bridge multiplied by the Frobenius-Schur
/// phase of its charge at `axis_b`, when the bond is at axes of one kind on
/// both sides; `b` as it is otherwise, and for an Abelian group.
fn with_bond_phase(b: &Tensor, axis_b: usize, terminal_a: bool) -> Result<Tensor> {
    let mut phased = b.clone();
    let group = b.indices()[axis_b].group();
    let terminal_b = axis_b + 1 == b.indices().len();
    if group.is_abelian() || terminal_a != terminal_b {
        return Ok(phased);
    }
    let Some(intw) = phased.intw_mut() else {
        return Err(Error::Value(MISSING_INTW.to_owned()));
    };
    for (key, bridge) in intw.iter_mut() {
        let phase = fs_phase(group, &key[axis_b])?;
        if phase < 0.0 {
            *bridge = Bridge::new(
                bridge.cgspec().clone(),
                bridge.weights().f_mul_scalar(phase)?,
            )?;
        }
    }
    Ok(phased)
}

/// `tensor` with every block copied into storage of its own.
fn owning(mut tensor: Tensor) -> Result<Tensor> {
    let data = tensor
        .data()
        .iter()
        .map(|(key, block)| Ok((key.clone(), deep_copy(block)?)))
        .collect::<Result<Blocks>>()?;
    tensor.set_data(data);
    Ok(tensor)
}

/// The physical tensor of a generic block: the block flattened to a matrix,
/// times the weights of its bridge.
fn physical(block: &Dense, bridge: &Bridge) -> Result<Dense> {
    Ok(block.f_flatten(0, -2)?.f_matmul(bridge.weights())?)
}

/// The bridge at `key` among `intw`.
fn bridge_at<'a>(intw: &'a Intertwiners, key: &[Charge]) -> Result<&'a Bridge> {
    intw.get(key).ok_or_else(|| Error::Key(tuple_repr(key)))
}

/// The bridge of the block of `key` of a generic tensor.
fn bridge_of<'a>(tensor: &'a Tensor, key: &[Charge]) -> Result<&'a Bridge> {
    bridge_at(
        tensor
            .intw()
            .ok_or_else(|| Error::Value(MISSING_INTW.to_owned()))?,
        key,
    )
}

/// Tags as Python shows a tuple of them, such as `('a', 'b')`.
fn tags_repr(tags: &[String]) -> String {
    let quoted: Vec<String> = tags.iter().map(|tag| format!("'{tag}'")).collect();
    match quoted.as_slice() {
        [one] => format!("({one},)"),
        _ => format!("({})", quoted.join(", ")),
    }
}
