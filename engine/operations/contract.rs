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

//! Contraction of two tensors, and trace of one, along pairs of indices.
//!
//! Mirrors `nicole.proto.contract`. Two indices pair when they carry the same
//! tag in opposite directions. [`contract`] sums over the pairs of indices of
//! two tensors, and [`trace`] over pairs of indices within one tensor. Both
//! run the dense kernels of the prototype in its order: a contraction visits
//! the blocks of the first tensor in order and, for each, the blocks of the
//! second tensor it pairs with in theirs, so the keys of the outcome come in
//! the order the prototype inserts them.
//!
//! A generic contraction recouples the intertwiners of each pair of blocks
//! through the X-symbol of yuzuha, and the outcome is regularized, as
//! [`Tensor::regularize`] does with the cutoff of the prototype.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt::Display;

use tch::{Device, Kind, Tensor as Dense};

use crate::blocks::{
    BlockKey, DEFAULT_ATOL, DEFAULT_RTOL, block_add, charges_conserved, check_key_length,
    tuple_repr,
};
use crate::bridge::{Bridge, compute_rsymbol, compute_xsymbol};
use crate::index::Index;
use crate::symmetry::SymmetryGroup;
use crate::tensor::{
    Blocks, DEFAULT_CUTOFF, DEFAULT_LABEL, Intertwiners, MISSING_INTW, Tensor, axis,
    check_structure, promote_tensors,
};
use crate::typing::{Axis, Charge, Direction};
use crate::{Error, Result};

/// The pairs of indices [`contract`] sums over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractAxes<'a> {
    /// Every index of the first tensor paired with the index of the second
    /// that has its tag and the opposite direction, leaving out the axes
    /// excluded on either side: the prototype's `excl`, or neither `axes`
    /// nor `excl` when both lists are empty.
    Auto {
        /// The axes of the first tensor to leave uncontracted.
        excl_a: &'a [usize],
        /// The axes of the second tensor to leave uncontracted.
        excl_b: &'a [usize],
    },
    /// The axis `a[k]` of the first tensor paired with the axis `b[k]` of
    /// the second, for each `k`: the prototype's `axes`. No pairs make the
    /// outer product.
    Pairs {
        /// The contracted axes of the first tensor.
        a: &'a [usize],
        /// The contracted axes of the second tensor, in the order of `a`.
        b: &'a [usize],
    },
}

impl ContractAxes<'_> {
    /// Automatic pairing without exclusions.
    pub const AUTO: Self = Self::Auto {
        excl_a: &[],
        excl_b: &[],
    };
}

/// The pairs of indices [`trace`] sums over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceAxes<'a> {
    /// Every pair of indices of one tag and opposite directions, leaving out
    /// the indices at the axes excluded: the prototype's `excl`, or neither
    /// `axes` nor `excl` when the list is empty. A tag excludes every index
    /// that carries it.
    Auto {
        /// The axes to leave untraced.
        excl: &'a [Axis],
    },
    /// The given pairs of axes, traced one after the other: the
    /// prototype's `axes`.
    Pairs(&'a [(usize, usize)]),
}

impl TraceAxes<'_> {
    /// Automatic pairing without exclusions.
    pub const AUTO: Self = Self::Auto { excl: &[] };
}

/// Contract two tensors along pairs of their indices.
///
/// The outcome has the uncontracted indices of `a`, then those of `b`, each
/// in its order, and then the order `perm` gives, if any. The operands are
/// cast to their common dtype first, by [`promote_tensors`].
///
/// Each block of `a` meets the blocks of `b` whose charges on the contracted
/// axes are the duals of its own, which conserves charge across every pair,
/// and the two contract by `tensordot`. Blocks that meet at the same key of
/// the outcome are summed. For a generic group, a block of the outcome that
/// cannot conserve charge is skipped, the intertwiners of the two blocks
/// recouple through the X-symbol, and the outcome is regularized. A generic
/// contraction to a scalar overlaps the weights of the two blocks instead,
/// after aligning the order of the contracted edges of `b` to that of `a`
/// by an R-symbol.
///
/// # Errors
///
/// For given pairs, [`Error::Value`] for axis lists of different lengths, an
/// axis out of range, or a pair of different tags or of one direction. For
/// automatic pairing, [`Error::Index`] for an excluded axis out of range,
/// and [`Error::Value`] for an index that pairs with two, or for no pairs at
/// all. Then [`Error::Value`] for paired indices of
/// different groups, for an outcome that no tensor can have, of one index
/// or of indices of different groups, as [`Tensor::new`] refuses them, or
/// for one tensor with intertwiners and one without, as a scalar and a
/// generic tensor; the errors of [`promote_tensors`],
/// [`compute_xsymbol`], [`compute_rsymbol`], [`block_add`],
/// [`Tensor::regularize`], and [`Tensor::permute`]; and [`Error::Runtime`]
/// when libtorch cannot contract two blocks.
///
/// # Examples
///
/// ```
/// use nicole::contract::{ContractAxes, contract};
/// use nicole::index::Index;
/// use nicole::symmetry::U1Group;
/// use nicole::tensor::Tensor;
/// use nicole::typing::{Charge, Direction, Sector};
/// use tch::{Device, Kind};
///
/// let sectors = vec![Sector::new(Charge::Int(0), 2)?, Sector::new(Charge::Int(1), 1)?];
/// let index = Index::new(Direction::Out, U1Group.into(), sectors)?;
/// let indices = [index.clone(), index.flip()];
/// let tags = |a: &str, b: &str| Some(vec![a.to_owned(), b.to_owned()]);
/// let a = Tensor::zeros(&indices, Kind::Double, tags("i", "j"), Device::Cpu, false)?;
/// let b = Tensor::zeros(&indices, Kind::Double, tags("j", "k"), Device::Cpu, false)?;
///
/// // The tag "j" pairs the second index of `a`, incoming, with the first of
/// // `b`, outgoing.
/// let product = contract(&a, &b, ContractAxes::AUTO, None)?;
/// assert_eq!(product.itags(), ["i", "k"]);
/// # Ok::<(), nicole::Error>(())
/// ```
pub fn contract(
    a: &Tensor,
    b: &Tensor,
    axes: ContractAxes<'_>,
    perm: Option<&[usize]>,
) -> Result<Tensor> {
    let pairs = contraction_pairs(a, b, axes)?;
    let generic = a.intw().is_some();
    let promoted = promote_tensors(&[a, b])?;
    let (a, b) = (&*promoted[0], &*promoted[1]);
    let axes_a: Vec<usize> = pairs.iter().map(|&(ia, _)| ia).collect();
    let axes_b: Vec<usize> = pairs.iter().map(|&(_, ib)| ib).collect();
    let dims_a = dims(&axes_a)?;
    let dims_b = dims(&axes_b)?;
    let kept_a = kept_axes(a.indices().len(), &axes_a);
    let kept_b = kept_axes(b.indices().len(), &axes_b);
    let out_indices: Vec<Index> = kept_a
        .iter()
        .map(|&i| a.indices()[i].clone())
        .chain(kept_b.iter().map(|&i| b.indices()[i].clone()))
        .collect();
    let out_itags: Vec<String> = kept_a
        .iter()
        .map(|&i| tag(a, i).to_owned())
        .chain(kept_b.iter().map(|&i| tag(b, i).to_owned()))
        .collect();
    check_structure(&out_indices, out_itags.len())?;
    // Indices of one group make both tensors Abelian or both generic, unless
    // one of them is a scalar.
    if b.intw().is_some() != generic {
        return Err(Error::Value(
            "Cannot contract a tensor with intertwiners and one without; a scalar carries none, \
             so it contracts only with Abelian tensors"
                .to_owned(),
        ));
    }
    let out_refs: Vec<&Index> = out_indices.iter().collect();

    // A block of `a` pairs with the blocks of `b` whose contributions on the
    // contracted axes are the duals of its own, for Abelian groups by the
    // unique inverse and for generic ones by Schur orthogonality, so the
    // blocks of `b` are found by their contributions without a scan.
    let partners = blocks_by_contribution(b, &axes_b)?;
    let mut data = Blocks::new();
    let mut intw = Intertwiners::new();
    for (key_a, block_a) in a.data() {
        check_key_length(key_a.len(), a.indices().len())?;
        let required = axes_a
            .iter()
            .map(|&ia| {
                let index = &a.indices()[ia];
                index.group().dual(&contribution(index, &key_a[ia])?)
            })
            .collect::<Result<Vec<_>>>()?;
        let Some(matched) = partners.get(&required) else {
            continue;
        };
        let shape_a = block_a.size();
        for &(key_b, block_b) in matched {
            // Paired charges imply paired sector dimensions; a tensor edited
            // out of shape is guarded against all the same.
            let shape_b = block_b.size();
            if pairs
                .iter()
                .any(|&(ia, ib)| shape_a.get(ia) != shape_b.get(ib))
            {
                continue;
            }
            let out_key: BlockKey = kept_a
                .iter()
                .map(|&i| key_a[i].clone())
                .chain(kept_b.iter().map(|&i| key_b[i].clone()))
                .collect();
            if generic && !charges_conserved(&out_refs, &out_key)? {
                continue;
            }
            let product = block_a.f_tensordot(block_b, &dims_a, &dims_b)?;
            if !generic {
                accumulate(&mut data, &mut intw, out_key, product, None)?;
                continue;
            }
            let bridge_a = bridge_of(a, key_a)?;
            let bridge_b = bridge_of(b, key_b)?;
            if kept_a.is_empty() && kept_b.is_empty() {
                let value = overlap(&product, bridge_a, bridge_b, &axes_a, &axes_b)?;
                accumulate(&mut data, &mut intw, out_key, value, None)?;
            } else {
                let (block, bridge) = recouple(
                    &product,
                    bridge_a,
                    bridge_b,
                    &axes_a,
                    &axes_b,
                    (kept_a.len(), kept_b.len()),
                )?;
                accumulate(&mut data, &mut intw, out_key, block, Some(bridge))?;
            }
        }
    }

    // A scalar carries no intertwiner.
    let intw = (generic && !out_indices.is_empty()).then_some(intw);
    let mut outcome = Tensor::assemble(
        out_indices,
        out_itags,
        data,
        intw,
        a.kind(),
        DEFAULT_LABEL.to_owned(),
    );
    // Normalizing the weights keeps them from decaying over successive
    // contractions, and the compression reclaims the components that the
    // sums of blocks above concatenated.
    if outcome.intw().is_some() {
        outcome.regularize(DEFAULT_CUTOFF)?;
    }
    match perm {
        Some(order) => outcome.permute(order),
        None => Ok(outcome),
    }
}

/// Trace a tensor over pairs of its indices.
///
/// The outcome has the untraced indices in their order. Each pair sums over
/// the diagonal of the blocks whose charges agree on its two axes, and pairs
/// are traced one after the other, each on the outcome of the one before,
/// with the later axes shifted to the positions they then have. For a
/// generic group, the trace of a pair is the contraction with an identity of
/// those charges, through its X-symbol, and the outcome is regularized.
///
/// No pairs return the tensor itself, borrowed.
///
/// # Errors
///
/// For automatic pairing, [`Error::Value`] for an excluded tag no index
/// carries, an index that pairs with two, or no pairs at all, and
/// [`Error::Index`] for an excluded position out of range. For each pair,
/// [`Error::Index`] for an axis out of range, and [`Error::Value`] for two
/// indices of one direction or an outcome of one index. Then the errors of
/// [`Bridge::from_block`],
/// [`compute_xsymbol`], [`block_add`], and [`Tensor::regularize`], and
/// [`Error::Runtime`] when libtorch cannot trace a block.
pub fn trace<'a>(tensor: &'a Tensor, axes: TraceAxes<'_>) -> Result<Cow<'a, Tensor>> {
    let mut pairs = match axes {
        TraceAxes::Pairs(pairs) => pairs.to_vec(),
        TraceAxes::Auto { excl } => detect_trace_pairs(tensor, &excluded_axes(tensor, excl)?)?,
    };
    let Some(&(a, b)) = pairs.first() else {
        return Ok(Cow::Borrowed(tensor));
    };
    let mut traced = trace_pair(tensor, a, b)?;
    while pairs.len() > 1 {
        pairs = shifted_pairs(&pairs);
        let (a, b) = pairs[0];
        traced = trace_pair(&traced, a, b)?;
    }
    Ok(Cow::Owned(traced))
}

/// The refusal of an axis out of range of the tensor `side`, `A` or `B`, of
/// a contraction, which the PyO3 layer also raises for a negative axis.
pub(crate) fn axis_out_of_range(axis: impl Display, side: char) -> Error {
    Error::Value(format!(
        "Index position (axis) {axis} out of range for tensor {side}"
    ))
}

/// The refusal of an excluded axis out of range of the tensor `side`, `A` or
/// `B`, of a contraction, or of the tensor of a trace without a side, which
/// the PyO3 layer also raises for a negative axis.
pub(crate) fn exclusion_out_of_range(axis: impl Display, side: Option<char>) -> Error {
    Error::Index(match side {
        Some(side) => format!("Exclusion axis {axis} out of range for tensor {side}"),
        None => format!("Exclusion axis {axis} out of range"),
    })
}

/// The refusal of a pair of trace axes out of range of a tensor of `order`
/// indices, which the PyO3 layer also raises for a negative axis.
pub(crate) fn trace_axes_out_of_range(a: impl Display, b: impl Display, order: usize) -> Error {
    Error::Index(format!(
        "Trace axes ({a}, {b}) out of range for a tensor of {order} indices"
    ))
}

/// The pairs of axes a contraction sums over, checked.
fn contraction_pairs(
    a: &Tensor,
    b: &Tensor,
    axes: ContractAxes<'_>,
) -> Result<Vec<(usize, usize)>> {
    let pairs = match axes {
        ContractAxes::Pairs {
            a: axes_a,
            b: axes_b,
        } => checked_pairs(a, b, axes_a, axes_b)?,
        ContractAxes::Auto { excl_a, excl_b } => detect_contraction_pairs(a, b, excl_a, excl_b)?,
    };
    if pairs
        .iter()
        .any(|&(ia, ib)| a.indices()[ia].group() != b.indices()[ib].group())
    {
        return Err(Error::Value(
            "Contraction requires matching groups on paired indices".to_owned(),
        ));
    }
    Ok(pairs)
}

/// Blocks of a tensor, by what their keys contribute at some axes.
type BlocksByContribution<'a> = HashMap<Vec<Charge>, Vec<(&'a BlockKey, &'a Dense)>>;

/// The blocks of a tensor by what their keys contribute at `axes`, each
/// list in the order of the blocks.
fn blocks_by_contribution<'a>(
    tensor: &'a Tensor,
    axes: &[usize],
) -> Result<BlocksByContribution<'a>> {
    let mut by_contribution: HashMap<_, Vec<_>> = HashMap::new();
    for (key, block) in tensor.data() {
        check_key_length(key.len(), tensor.indices().len())?;
        let contributions = axes
            .iter()
            .map(|&i| contribution(&tensor.indices()[i], &key[i]))
            .collect::<Result<Vec<_>>>()?;
        by_contribution
            .entry(contributions)
            .or_default()
            .push((key, block));
    }
    Ok(by_contribution)
}

/// The pairs of the given axes, checked as the prototype checks them, pair
/// by pair.
fn checked_pairs(
    a: &Tensor,
    b: &Tensor,
    axes_a: &[usize],
    axes_b: &[usize],
) -> Result<Vec<(usize, usize)>> {
    if axes_a.len() != axes_b.len() {
        return Err(Error::Value(format!(
            "axes sequences must have same length: {} != {}",
            axes_a.len(),
            axes_b.len()
        )));
    }
    for (&ia, &ib) in axes_a.iter().zip(axes_b) {
        if ia >= a.indices().len() {
            return Err(axis_out_of_range(ia, 'A'));
        }
        if ib >= b.indices().len() {
            return Err(axis_out_of_range(ib, 'B'));
        }
        let (tag_a, tag_b) = (tag(a, ia), tag(b, ib));
        if tag_a != tag_b {
            return Err(Error::Value(format!(
                "Contraction pair ({ia}, {ib}) has mismatched itags: '{tag_a}' (A) != '{tag_b}' \
                 (B). Contracted indices must have matching itags."
            )));
        }
        let direction = a.indices()[ia].direction();
        if direction == b.indices()[ib].direction() {
            return Err(Error::Value(format!(
                "Contraction pair ({ia}, {ib}) with itag '{tag_a}' has same direction: {}. \
                 Contracted indices must have opposite directions.",
                direction.value()
            )));
        }
    }
    Ok(axes_a.iter().copied().zip(axes_b.iter().copied()).collect())
}

/// The pairs of indices of one tag and opposite directions between two
/// tensors, each index of `a` with the first of `b` it pairs with, outside
/// the excluded axes.
fn detect_contraction_pairs(
    a: &Tensor,
    b: &Tensor,
    excl_a: &[usize],
    excl_b: &[usize],
) -> Result<Vec<(usize, usize)>> {
    for (tensor, excl, side) in [(a, excl_a, 'A'), (b, excl_b, 'B')] {
        if let Some(&axis) = excl.iter().find(|&&axis| axis >= tensor.indices().len()) {
            return Err(exclusion_out_of_range(axis, Some(side)));
        }
    }
    let (side_a, side_b) = (labels(a), labels(b));
    let free_a = || {
        side_a
            .iter()
            .enumerate()
            .filter(|(ia, _)| !excl_a.contains(ia))
    };
    let free_b = || {
        side_b
            .iter()
            .enumerate()
            .filter(|(ib, _)| !excl_b.contains(ib))
    };

    // Each index pairs with at most one of the other tensor.
    for (ia, label_a) in free_a() {
        let matches = free_b()
            .filter(|(_, label_b)| pair(label_a, label_b))
            .count();
        if matches > 1 {
            return Err(Error::Value(format!(
                "Ambiguous automatic contraction: index {ia} (itag '{}') in tensor A matches \
                 {matches} indices in tensor B. Please specify axes explicitly.",
                label_a.0
            )));
        }
    }
    for (ib, label_b) in free_b() {
        let matches = free_a()
            .filter(|(_, label_a)| pair(label_a, label_b))
            .count();
        if matches > 1 {
            return Err(Error::Value(format!(
                "Ambiguous automatic contraction: index {ib} (itag '{}') in tensor B matches \
                 {matches} indices in tensor A. Please specify axes explicitly.",
                label_b.0
            )));
        }
    }

    let mut pairs = Vec::new();
    let mut used_b = HashSet::new();
    for (ia, label_a) in free_a() {
        if let Some((ib, _)) =
            free_b().find(|(ib, label_b)| !used_b.contains(ib) && pair(label_a, label_b))
        {
            pairs.push((ia, ib));
            used_b.insert(ib);
        }
    }
    if pairs.is_empty() {
        let after = if excl_a.is_empty() && excl_b.is_empty() {
            ""
        } else {
            " after applying exclusions"
        };
        return Err(Error::Value(format!(
            "No valid contraction pairs found{after}. Indices must have matching itags and \
             opposite directions."
        )));
    }
    Ok(pairs)
}

/// The positions the exclusions of a trace name.
fn excluded_axes(tensor: &Tensor, excl: &[Axis]) -> Result<HashSet<usize>> {
    let mut excluded = HashSet::new();
    for item in excl {
        match item {
            Axis::Tag(name) => {
                if !tensor.itags().contains(name) {
                    return Err(Error::Value(format!(
                        "Exclusion itag '{name}' not found in tensor"
                    )));
                }
                excluded.extend(
                    tensor
                        .itags()
                        .iter()
                        .enumerate()
                        .filter(|(_, itag)| *itag == name)
                        .map(|(i, _)| i),
                );
            }
            Axis::Position(position) => {
                if *position >= tensor.itags().len() {
                    return Err(exclusion_out_of_range(position, None));
                }
                excluded.insert(*position);
            }
        }
    }
    Ok(excluded)
}

/// The pairs of indices of one tag and opposite directions within a tensor,
/// each index with the first later one it pairs with, outside the excluded
/// axes.
fn detect_trace_pairs(tensor: &Tensor, excluded: &HashSet<usize>) -> Result<Vec<(usize, usize)>> {
    let side = labels(tensor);
    let free = || {
        side.iter()
            .enumerate()
            .filter(|(i, _)| !excluded.contains(i))
    };

    // Each index pairs with at most one other.
    for (i, label_i) in free() {
        let matches = free()
            .filter(|(j, label_j)| *j != i && pair(label_i, label_j))
            .count();
        if matches > 1 {
            return Err(Error::Value(format!(
                "Ambiguous automatic trace: index {i} (itag '{}') matches {matches} other indices \
                 with opposite direction. Please specify axes explicitly.",
                label_i.0
            )));
        }
    }

    let mut pairs = Vec::new();
    let mut used = HashSet::new();
    for (i, label_i) in free() {
        if used.contains(&i) {
            continue;
        }
        if let Some((j, _)) =
            free().find(|(j, label_j)| *j > i && !used.contains(j) && pair(label_i, label_j))
        {
            pairs.push((i, j));
            used.extend([i, j]);
        }
    }
    if pairs.is_empty() {
        let after = if excluded.is_empty() {
            ""
        } else {
            " after applying exclusions"
        };
        return Err(Error::Value(format!(
            "No valid trace pairs found{after}. Indices must have matching itags and opposite \
             directions."
        )));
    }
    Ok(pairs)
}

/// The pairs after the first, with their axes shifted to the positions they
/// take once the two axes of the first pair are traced away.
fn shifted_pairs(pairs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let Some((&(a, b), rest)) = pairs.split_first() else {
        return Vec::new();
    };
    // The axis `b` sits one place lower once `a` is gone, when it came after
    // it. The two differ, since a pair of one axis has one direction and is
    // refused before any shift.
    let b_after_a = if b < a { b } else { b.saturating_sub(1) };
    let shift = |mut i: usize| {
        if i > a {
            i -= 1;
        }
        if i > b_after_a {
            i -= 1;
        }
        i
    };
    rest.iter().map(|&(i, j)| (shift(i), shift(j))).collect()
}

/// The trace of a tensor over the axes `a` and `b`.
fn trace_pair(tensor: &Tensor, a: usize, b: usize) -> Result<Tensor> {
    let n = tensor.indices().len();
    let (Some(index_a), Some(index_b)) = (tensor.indices().get(a), tensor.indices().get(b)) else {
        return Err(trace_axes_out_of_range(a, b, n));
    };
    if index_a.direction() == index_b.direction() {
        return Err(Error::Value(format!(
            "Trace axes {a} and {b} have the same direction ({}). Traced pairs must have \
             opposite directions.",
            index_a.direction().value()
        )));
    }
    let group = index_a.group();
    let kept: Vec<usize> = (0..n).filter(|&i| i != a && i != b).collect();
    let out_indices: Vec<Index> = kept.iter().map(|&i| tensor.indices()[i].clone()).collect();
    let out_itags: Vec<String> = kept.iter().map(|&i| tag(tensor, i).to_owned()).collect();
    check_structure(&out_indices, out_itags.len())?;
    let out_refs: Vec<&Index> = out_indices.iter().collect();
    let generic = tensor.intw().is_some();
    // The identity a generic pair contracts with reverses the directions of
    // the pair.
    let directions = [index_a.direction().reverse(), index_b.direction().reverse()];
    let (dim_a, dim_b) = (axis(a)?, axis(b)?);

    let mut data = Blocks::new();
    let mut intw = Intertwiners::new();
    for (key, block) in tensor.data() {
        check_key_length(key.len(), n)?;
        let charge = &key[a];
        if !group.equal(charge, &key[b])? {
            continue;
        }
        let shape = block.size();
        if shape.get(a) != shape.get(b) {
            continue;
        }
        // The diagonal moves to the last axis, after the component axis of a
        // generic block, and the sum collapses it.
        let diagonal =
            block
                .f_diagonal(0, dim_a, dim_b)?
                .f_sum_dim_intlist(-1_i64, false, None::<Kind>)?;
        let out_key: BlockKey = kept.iter().map(|&i| key[i].clone()).collect();
        if !generic {
            if !data.contains_key(&out_key) {
                // The prototype starts each sum from the integer zero, which
                // turns a negative zero positive.
                let first = diagonal.f_add_scalar(0_i64)?;
                data.insert(out_key, first);
                continue;
            }
            accumulate(&mut data, &mut intw, out_key, diagonal, None)?;
            continue;
        }

        let bridge = bridge_of(tensor, key)?;
        let identity = identity_bridge(group, charge, directions, tensor.kind(), block.device())?;
        if kept.is_empty() {
            let overlap = identity.weights().f_matmul(&bridge.weights().f_tr()?)?;
            let value = diagonal
                .f_unsqueeze(0)?
                .f_mul(&overlap)?
                .f_sum(None::<Kind>)?
                .f_mul_scalar(identity.conj_phase()?)?
                .f_reshape([0_i64; 0])?;
            accumulate(&mut data, &mut intw, out_key, value, None)?;
            continue;
        }
        // The remaining charges of a block that cannot form a neutral tensor
        // trace to zero by the selection rules.
        if !charges_conserved(&out_refs, &out_key)? {
            continue;
        }
        let (x, cgspec) = compute_xsymbol(bridge, &identity, &[a, b], &[0, 1])?;
        let num_components = axis(bridge.num_components())?;
        let weights = recoupled_weights(bridge, &identity, &x, num_components)?;
        let traced_bridge = Bridge::new(cgspec, weights)?;
        accumulate(&mut data, &mut intw, out_key, diagonal, Some(traced_bridge))?;
    }

    // A scalar carries no intertwiner.
    let intw = (generic && !out_indices.is_empty()).then_some(intw);
    let mut outcome = Tensor::assemble(
        out_indices,
        out_itags,
        data,
        intw,
        tensor.kind(),
        DEFAULT_LABEL.to_owned(),
    );
    // A trace lowers the order by two, so the outer multiplicity drops, and
    // the regularization normalizes the weights and compresses the
    // components in one step.
    if outcome.intw().is_some() {
        outcome.regularize(DEFAULT_CUTOFF)?;
    }
    Ok(outcome)
}

/// The scalar a generic contraction of every index gives: the contracted
/// blocks weighted by the overlap of the weights of the two bridges, and
/// multiplied by the conjugation phase of `bridge_a`.
///
/// The overlap of the two bases is diagonal only when the contracted edges
/// come in the same order on both sides, so the weights of `bridge_b` take
/// the R-symbol of the permutation that aligns its edges to those of
/// `bridge_a` first.
fn overlap(
    product: &Dense,
    bridge_a: &Bridge,
    bridge_b: &Bridge,
    axes_a: &[usize],
    axes_b: &[usize],
) -> Result<Dense> {
    // Every axis is contracted, so `axes_a` is a permutation of the edges of
    // `bridge_a`, and the edge `axes_a[k]` meets the edge `axes_b[k]`.
    let mut align = vec![0; axes_a.len()];
    for (&ia, &ib) in axes_a.iter().zip(axes_b) {
        align[ia] = ib;
    }
    let weights_b = if align.iter().copied().eq(0..align.len()) {
        bridge_b.weights().shallow_clone()
    } else {
        let (r, _) = compute_rsymbol(bridge_b, &align)?;
        bridge_b.weights().f_matmul(&r)?
    };
    let overlap = bridge_a.weights().f_matmul(&weights_b.f_tr()?)?;
    Ok(product
        .f_mul(&overlap)?
        .f_sum(None::<Kind>)?
        .f_reshape([0_i64; 0])?
        .f_mul_scalar(bridge_a.conj_phase()?)?)
}

/// The block and the bridge a generic contraction of two blocks gives.
///
/// The contraction leaves the component axes of the two blocks after their
/// kept axes, at the positions `kept.0` and `kept.0 + 1 + kept.1`. They move
/// to the end and merge into the components of the outcome, which the
/// X-symbol couples to the outer multiplicity of the recoupled bridge.
fn recouple(
    product: &Dense,
    bridge_a: &Bridge,
    bridge_b: &Bridge,
    axes_a: &[usize],
    axes_b: &[usize],
    kept: (usize, usize),
) -> Result<(Dense, Bridge)> {
    let (x, cgspec) = compute_xsymbol(bridge_a, bridge_b, axes_a, axes_b)?;
    let num_components = axis(bridge_a.num_components() * bridge_b.num_components())?;
    let moved = product.f_moveaxis([axis(kept.0)?, axis(kept.0 + 1 + kept.1)?], [-2_i64, -1])?;
    let mut shape = moved.size();
    shape.truncate(shape.len().saturating_sub(2));
    shape.push(num_components);
    let block = moved.f_reshape(&shape)?;
    let weights = recoupled_weights(bridge_a, bridge_b, &x, num_components)?;
    Ok((block, Bridge::new(cgspec, weights)?))
}

/// The weights of the components of two bridges coupled through the
/// X-symbol `x`, of shape `(num_components, om_c)`.
fn recoupled_weights(
    bridge_a: &Bridge,
    bridge_b: &Bridge,
    x: &Dense,
    num_components: i64,
) -> Result<Dense> {
    let om_c = x.size().get(2).copied().ok_or_else(|| {
        Error::Runtime("internal error: an X-symbol of fewer than three axes".to_owned())
    })?;
    Ok(Dense::f_einsum(
        "ia,jb,abc->ijc",
        &[bridge_a.weights(), bridge_b.weights(), x],
        None::<i64>,
    )?
    .f_reshape([num_components, om_c])?)
}

/// The bridge of an identity of order two at `charge`, with the given
/// directions and the weight `sqrt(irrep_dim)`, as the prototype's
/// `identity` builds it.
fn identity_bridge(
    group: &SymmetryGroup,
    charge: &Charge,
    directions: [Direction; 2],
    kind: Kind,
    device: Device,
) -> Result<Bridge> {
    #[allow(
        clippy::cast_precision_loss,
        reason = "irrep dimensions are far below 2^53, as Python's float() takes them"
    )]
    let irrep_dim = group.irrep_dim(charge)? as f64;
    // The prototype takes the power `** 0.5`, which rounds as `pow` does.
    let weight = Dense::f_full([1_i64, 1], irrep_dim.powf(0.5), (kind, device))?;
    let key = [charge.clone(), charge.clone()];
    Bridge::from_block(group, &key, &directions, Some(weight), kind, device)
}

/// Add a block to the blocks of the outcome at `key`, or store it there when
/// the key is new, with its bridge, if any. A block with a bridge adds to
/// the block there by [`block_add`].
fn accumulate(
    data: &mut Blocks,
    intw: &mut Intertwiners,
    key: BlockKey,
    block: Dense,
    bridge: Option<Bridge>,
) -> Result<()> {
    let Some(existing) = data.get_mut(&key) else {
        if let Some(bridge) = bridge {
            intw.insert(key.clone(), bridge);
        }
        data.insert(key, block);
        return Ok(());
    };
    match bridge {
        None => *existing = existing.f_add(&block)?,
        Some(bridge) => {
            let current = intw
                .get_mut(&key)
                .ok_or_else(|| Error::Key(tuple_repr(&key)))?;
            let (sum, merged) = block_add(
                Some((&*existing, &*current)),
                Some((&block, &bridge)),
                DEFAULT_RTOL,
                DEFAULT_ATOL,
            )?;
            *existing = sum;
            *current = merged;
        }
    }
    Ok(())
}

/// What the charge of a key contributes at an index to a fusion: the charge
/// itself when the index is outgoing, its dual when it is incoming.
fn contribution(index: &Index, charge: &Charge) -> Result<Charge> {
    match index.direction() {
        Direction::Out => Ok(charge.clone()),
        Direction::In => index.group().dual(charge),
    }
}

/// The intertwiner of the block of `key`.
fn bridge_of<'a>(tensor: &'a Tensor, key: &[Charge]) -> Result<&'a Bridge> {
    tensor
        .intw()
        .ok_or_else(|| Error::Value(MISSING_INTW.to_owned()))?
        .get(key)
        .ok_or_else(|| Error::Key(tuple_repr(key)))
}

/// The tag and the direction of each index, as automatic pairing reads them.
fn labels(tensor: &Tensor) -> Vec<(&str, Direction)> {
    tensor
        .itags()
        .iter()
        .zip(tensor.indices())
        .map(|(itag, index)| (itag.as_str(), index.direction()))
        .collect()
}

/// Whether two indices pair: one tag, opposite directions.
fn pair(a: &(&str, Direction), b: &(&str, Direction)) -> bool {
    a.0 == b.0 && a.1 != b.1
}

/// The tag of the index at `position`, or none for a tensor whose tags were
/// edited out of step with its indices.
fn tag(tensor: &Tensor, position: usize) -> &str {
    tensor.itags().get(position).map_or("", String::as_str)
}

/// The axes of `0..n` outside `contracted`, in order.
fn kept_axes(n: usize, contracted: &[usize]) -> Vec<usize> {
    (0..n).filter(|i| !contracted.contains(i)).collect()
}

/// Axes as libtorch takes them.
fn dims(axes: &[usize]) -> Result<Vec<i64>> {
    axes.iter().map(|&i| axis(i)).collect()
}

#[cfg(test)]
mod tests {
    use yuzuha::TestCacheGuard;

    use super::*;
    use crate::symmetry::{SU2Group, U1Group, Z2Group};
    use crate::typing::{Scalar, Sector};

    use Direction::{In, Out};

    fn index(direction: Direction, group: SymmetryGroup) -> Index {
        let sectors = vec![
            Sector::new(Charge::Int(0), 2).unwrap(),
            Sector::new(Charge::Int(1), 1).unwrap(),
        ];
        Index::new(direction, group, sectors).unwrap()
    }

    /// A tensor of zeros with U(1) indices of the given directions and tags.
    fn u1(labels: &[(Direction, &str)]) -> Tensor {
        zeros(labels, &U1Group.into())
    }

    fn zeros(labels: &[(Direction, &str)], group: &SymmetryGroup) -> Tensor {
        let indices: Vec<Index> = labels
            .iter()
            .map(|&(direction, _)| index(direction, group.clone()))
            .collect();
        let itags = labels.iter().map(|&(_, itag)| itag.to_owned()).collect();
        Tensor::zeros(&indices, Kind::Double, Some(itags), Device::Cpu, false).unwrap()
    }

    fn value(message: &str) -> Error {
        Error::Value(message.to_owned())
    }

    fn pairs<'a>(a: &'a [usize], b: &'a [usize]) -> ContractAxes<'a> {
        ContractAxes::Pairs { a, b }
    }

    #[test]
    fn given_pairs_are_checked_pair_by_pair() {
        let a = u1(&[(Out, "i"), (In, "j")]);
        let b = u1(&[(Out, "j"), (In, "k")]);
        let error = |axes| contract(&a, &b, axes, None).unwrap_err();
        assert_eq!(
            error(pairs(&[1], &[])),
            value("axes sequences must have same length: 1 != 0")
        );
        assert_eq!(
            error(pairs(&[2], &[0])),
            value("Index position (axis) 2 out of range for tensor A")
        );
        assert_eq!(
            error(pairs(&[1], &[2])),
            value("Index position (axis) 2 out of range for tensor B")
        );
        assert_eq!(
            error(pairs(&[0], &[0])),
            value(
                "Contraction pair (0, 0) has mismatched itags: 'i' (A) != 'j' (B). Contracted \
                 indices must have matching itags."
            )
        );
        let same = u1(&[(In, "j"), (Out, "k")]);
        assert_eq!(
            contract(&a, &same, pairs(&[1], &[0]), None).unwrap_err(),
            value(
                "Contraction pair (1, 0) with itag 'j' has same direction: 1. Contracted indices \
                 must have opposite directions."
            )
        );
    }

    #[test]
    fn automatic_pairs_need_one_partner_per_index() {
        let error = |a: &Tensor, b: &Tensor, axes| contract(a, b, axes, None).unwrap_err();
        let (one, two) = (u1(&[(Out, "j"), (Out, "k")]), u1(&[(In, "j"), (In, "j")]));
        assert_eq!(
            error(&one, &two, ContractAxes::AUTO),
            value(
                "Ambiguous automatic contraction: index 0 (itag 'j') in tensor A matches 2 \
                 indices in tensor B. Please specify axes explicitly."
            )
        );
        let (two, one) = (u1(&[(Out, "j"), (Out, "j")]), u1(&[(In, "j"), (In, "k")]));
        assert_eq!(
            error(&two, &one, ContractAxes::AUTO),
            value(
                "Ambiguous automatic contraction: index 0 (itag 'j') in tensor B matches 2 \
                 indices in tensor A. Please specify axes explicitly."
            )
        );

        let a = u1(&[(Out, "i"), (In, "j")]);
        assert_eq!(
            error(&a, &u1(&[(Out, "k"), (In, "l")]), ContractAxes::AUTO),
            value(
                "No valid contraction pairs found. Indices must have matching itags and opposite \
                 directions."
            )
        );
        let excluded = ContractAxes::Auto {
            excl_a: &[1],
            excl_b: &[],
        };
        assert_eq!(
            error(&a, &u1(&[(Out, "j"), (In, "k")]), excluded),
            value(
                "No valid contraction pairs found after applying exclusions. Indices must have \
                 matching itags and opposite directions."
            )
        );
        let beyond = ContractAxes::Auto {
            excl_a: &[],
            excl_b: &[2],
        };
        assert_eq!(
            error(&a, &u1(&[(Out, "j"), (In, "k")]), beyond),
            Error::Index("Exclusion axis 2 out of range for tensor B".to_owned())
        );
    }

    #[test]
    fn automatic_pairs_skip_excluded_and_taken_axes() {
        let a = u1(&[(Out, "i"), (In, "j"), (Out, "k")]);
        let b = u1(&[(In, "k"), (Out, "j"), (In, "i")]);
        assert_eq!(
            detect_contraction_pairs(&a, &b, &[], &[]).unwrap(),
            [(0, 2), (1, 1), (2, 0)]
        );
        assert_eq!(
            detect_contraction_pairs(&a, &b, &[0], &[1]).unwrap(),
            [(2, 0)]
        );
    }

    #[test]
    fn paired_indices_share_a_group_and_a_kind_of_block() {
        let _cache = TestCacheGuard::new();
        let a = u1(&[(Out, "i"), (In, "j")]);
        let z2 = zeros(&[(Out, "j"), (In, "k")], &Z2Group.into());
        assert_eq!(
            contract(&a, &z2, ContractAxes::AUTO, None).unwrap_err(),
            value("Contraction requires matching groups on paired indices")
        );

        let su2 = zeros(&[(Out, "i"), (In, "i")], &SU2Group.into());
        let scalar =
            Tensor::from_scalar(Scalar::Float(2.0), Kind::Double, "s", Device::Cpu, false).unwrap();
        assert!(matches!(
            contract(&su2, &scalar, pairs(&[], &[]), None),
            Err(Error::Value(message)) if message.starts_with("Cannot contract a tensor with")
        ));
    }

    #[test]
    fn outcomes_no_tensor_can_have_are_refused() {
        let a = u1(&[(Out, "i"), (In, "j"), (Out, "k")]);
        let b = u1(&[(Out, "j"), (In, "k")]);
        assert!(matches!(
            contract(&a, &b, ContractAxes::AUTO, None),
            Err(Error::Value(message)) if message.starts_with("Tensors with exactly 1 index")
        ));
        let z2 = zeros(&[(Out, "x"), (In, "y")], &Z2Group.into());
        assert!(matches!(
            contract(&b, &z2, pairs(&[], &[]), None),
            Err(Error::Value(message)) if message.starts_with("All indices must share")
        ));
    }

    #[test]
    fn trace_axes_are_checked() {
        let tensor = u1(&[(Out, "i"), (In, "i"), (Out, "j"), (In, "j")]);
        let error = |axes: TraceAxes<'_>| trace(&tensor, axes).unwrap_err();
        assert_eq!(
            error(TraceAxes::Auto {
                excl: &[Axis::Tag("x".to_owned())]
            }),
            value("Exclusion itag 'x' not found in tensor")
        );
        assert_eq!(
            error(TraceAxes::Auto {
                excl: &[Axis::Position(4)]
            }),
            Error::Index("Exclusion axis 4 out of range".to_owned())
        );
        assert_eq!(
            error(TraceAxes::Auto {
                excl: &[Axis::Tag("i".to_owned()), Axis::Position(2)]
            }),
            value(
                "No valid trace pairs found after applying exclusions. Indices must have \
                 matching itags and opposite directions."
            )
        );
        assert_eq!(
            error(TraceAxes::Pairs(&[(0, 4)])),
            Error::Index("Trace axes (0, 4) out of range for a tensor of 4 indices".to_owned())
        );
        assert_eq!(
            error(TraceAxes::Pairs(&[(0, 2)])),
            value(
                "Trace axes 0 and 2 have the same direction (-1). Traced pairs must have \
                 opposite directions."
            )
        );

        let ambiguous = u1(&[(Out, "i"), (In, "i"), (In, "i")]);
        assert_eq!(
            trace(&ambiguous, TraceAxes::AUTO).unwrap_err(),
            value(
                "Ambiguous automatic trace: index 0 (itag 'i') matches 2 other indices with \
                 opposite direction. Please specify axes explicitly."
            )
        );
    }

    #[test]
    fn automatic_trace_pairs_each_index_with_the_first_later_partner() {
        let tensor = u1(&[(Out, "i"), (Out, "j"), (In, "i"), (In, "j")]);
        assert_eq!(
            detect_trace_pairs(&tensor, &HashSet::new()).unwrap(),
            [(0, 2), (1, 3)]
        );
        assert_eq!(
            excluded_axes(&tensor, &[Axis::Tag("j".to_owned()), Axis::Position(0)]).unwrap(),
            HashSet::from([0, 1, 3])
        );
    }

    #[test]
    fn no_trace_pairs_borrow_the_tensor() {
        let tensor = u1(&[(Out, "i"), (In, "i")]);
        let traced = trace(&tensor, TraceAxes::Pairs(&[])).unwrap();
        assert!(
            matches!(traced, Cow::Borrowed(borrowed) if std::ptr::eq(borrowed, &raw const tensor))
        );
    }

    #[test]
    fn later_pairs_shift_past_the_traced_axes() {
        assert_eq!(shifted_pairs(&[(0, 2), (1, 3)]), [(0, 1)]);
        assert_eq!(shifted_pairs(&[(2, 0), (1, 3)]), [(0, 1)]);
        assert_eq!(shifted_pairs(&[(1, 3), (0, 2), (4, 5)]), [(0, 1), (2, 3)]);
        assert_eq!(shifted_pairs(&[(0, 1)]), Vec::new());
        assert_eq!(shifted_pairs(&[]), Vec::new());
    }
}
