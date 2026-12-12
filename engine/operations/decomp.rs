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

//! The decomposition of a tensor in the forms an algorithm consumes.
//!
//! Mirrors `decomp` of `nicole.proto.decomp`, built on the bare
//! factorizations of [`crate::factorize`]: the singular values as a
//! diagonal tensor or absorbed into one factor, the directions of the bonds
//! chosen by the caller, and several axes separated at once.

use std::collections::HashMap;

use tch::{Device, Kind};

use super::contract::{ContractAxes, contract};
use super::factorize::{RsvdParams, Svd, SvdEngine, Truncation, qr, svd, tagged_axis};
use super::maneuver::{BOND_TAGS, capcup, diag, merge_axes};
use crate::tensor::{Blocks, DEFAULT_LABEL, Tensor};
use crate::typing::{Axis, Direction, promote_kinds};
use crate::{Error, Result};

/// The tag of the merged axis of a decomposition of several axes.
pub const DECOMP_MERGED_TAG: &str = "_decomp_merged_";

/// The axes a decomposition separates from the others.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecompAxes {
    /// One axis, a Python `int` or `str`.
    One(Axis),
    /// Several axes, merged into one first: a Python `list` or `tuple`.
    Many(Vec<Axis>),
}

/// The form of a decomposition.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DecompMode {
    /// `U`, the singular values as a diagonal tensor `S`, and `Vh`.
    #[default]
    Svd,
    /// As [`DecompMode::Svd`], computed by the randomized engine, which
    /// needs [`Truncation::nkeep`].
    Rsvd(RsvdParams),
    /// `U`, and `R = S Vh`.
    Ur,
    /// `L = U S`, and `Vh`.
    Lv,
    /// The QR decomposition `Q`, `R`, without truncation.
    Qr,
}

/// The directions of the bonds of a decomposition, as arrows between the
/// factors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Flow {
    /// `">>"`: every bond points from the left factor towards the right.
    Right,
    /// `"<<"`: every bond points from the right factor towards the left.
    Left,
    /// `"><"`: both bonds of an SVD point into `S`. A decomposition of two
    /// factors takes it for [`Flow::Right`], but for `L V`, which takes it
    /// for [`Flow::Left`].
    #[default]
    Inward,
}

impl Flow {
    /// The flow of the symbol `">>"`, `"<<"`, or `"><"`.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for any other symbol.
    pub fn from_symbol(symbol: &str) -> Result<Self> {
        match symbol {
            ">>" => Ok(Self::Right),
            "<<" => Ok(Self::Left),
            "><" => Ok(Self::Inward),
            _ => Err(Error::Value(format!(
                "Invalid flow '{symbol}'. Must be '>>', '<<', or '><'"
            ))),
        }
    }

    /// The symbol of the flow.
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Right => ">>",
            Self::Left => "<<",
            Self::Inward => "><",
        }
    }
}

/// The factors of a decomposition.
#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "a decomposition is returned once and taken apart, never stored in bulk"
)]
pub enum Decomposition {
    /// The factors of [`DecompMode::Svd`] and [`DecompMode::Rsvd`].
    Svd {
        /// The left factor.
        u: Tensor,
        /// The diagonal tensor of the singular values.
        s: Tensor,
        /// The right factor.
        vh: Tensor,
    },
    /// The factors of [`DecompMode::Ur`], [`DecompMode::Lv`], and
    /// [`DecompMode::Qr`].
    Pair {
        /// The left factor.
        left: Tensor,
        /// The right factor.
        right: Tensor,
    },
}

impl Decomposition {
    /// The factors from left to right.
    #[must_use]
    pub fn into_factors(self) -> Vec<Tensor> {
        match self {
            Self::Svd { u, s, vh } => vec![u, s, vh],
            Self::Pair { left, right } => vec![left, right],
        }
    }
}

/// Perform a tensor decomposition in one of five forms.
///
/// The axes in `axes` go to the left factor and the others to the right.
/// Several axes are first merged into one by [`merge_axes`], tagged
/// [`DECOMP_MERGED_TAG`], and the left factor is split back by the
/// conjugate of the merging isometry, without its negligible blocks.
///
/// The SVD of [`svd`] points its bond away from the left index for an
/// incoming one, `">>"`, and towards it for an outgoing one, `"<<"`; the
/// bonds are then inverted by [`capcup`] into `flow`, which leaves the
/// product of the factors unchanged. The diagonal tensor of the singular
/// values is labeled `"Diagonal"`, of `float32` or `complex64` for a tensor
/// of those dtypes, and promoted with `float64` otherwise; the factors that
/// absorb the singular values keep the dtype of the tensor.
///
/// `itags` tags the left and the right bond, by default `_bond_L` and
/// `_bond_R`; the bond of a QR decomposition takes the left tag. Every axis
/// that carries the tag a factorization gave its bond is renamed with it.
///
/// [`DecompMode::Qr`] runs no SVD, and ignores `trunc`.
///
/// # Errors
///
/// [`Error::Value`] for fewer than two axes in [`DecompAxes::Many`] and a
/// tag that names no axis or several; [`Error::Index`] for a position out
/// of range, as Python's indexing of a tuple words it; and the errors of
/// [`merge_axes`], [`svd`], [`qr`], [`diag`], [`capcup`], and
/// [`contract`].
pub fn decomp(
    tensor: &Tensor,
    axes: &DecompAxes,
    mode: DecompMode,
    flow: Flow,
    itags: Option<[String; 2]>,
    trunc: &Truncation,
    log: &mut dyn FnMut(&str),
) -> Result<Decomposition> {
    let axes = match axes {
        DecompAxes::One(one) => return decompose(tensor, one, mode, flow, itags, trunc, log),
        DecompAxes::Many(axes) => axes,
    };
    if axes.len() < 2 {
        return Err(Error::Value(
            "When providing a sequence of axes, must specify at least 2 axes".to_owned(),
        ));
    }
    let (merged, splitter) = merge_axes(tensor, axes, Some(DECOMP_MERGED_TAG), Direction::Out)?;
    let decomposed = decompose(&merged, &Axis::Position(0), mode, flow, itags, trunc, log)?;
    // The merged axis is the first of the left factor, and the last of the
    // conjugate isometry.
    let last = splitter.indices().len().saturating_sub(1);
    let split = |factor: &Tensor| -> Result<Tensor> {
        let axes = ContractAxes::Pairs {
            a: &[last],
            b: &[0],
        };
        let mut unmerged = contract(&splitter, factor, axes, None)?;
        unmerged.trim_zero_blocks(None)?;
        Ok(unmerged)
    };
    Ok(match decomposed {
        Decomposition::Svd { u, s, vh } => Decomposition::Svd {
            u: split(&u)?,
            s,
            vh,
        },
        Decomposition::Pair { left, right } => Decomposition::Pair {
            left: split(&left)?,
            right,
        },
    })
}

/// The decomposition of one axis from the others.
fn decompose(
    tensor: &Tensor,
    axis: &Axis,
    mode: DecompMode,
    flow: Flow,
    itags: Option<[String; 2]>,
    trunc: &Truncation,
    log: &mut dyn FnMut(&str),
) -> Result<Decomposition> {
    let [left_tag, right_tag] = itags.unwrap_or_else(|| BOND_TAGS.map(str::to_owned));
    let position = match axis {
        Axis::Tag(tag) => tagged_axis(tensor, tag)?,
        Axis::Position(position) => *position,
    };
    let Some(left_index) = tensor.indices().get(position) else {
        return Err(Error::Index("tuple index out of range".to_owned()));
    };
    let natural = if left_index.direction() == Direction::Out {
        Flow::Left
    } else {
        Flow::Right
    };
    let axis = Axis::Position(position);

    let engine = match mode {
        DecompMode::Qr => {
            let (mut q, mut r) = qr(tensor, &axis)?;
            retag_axis(&mut q, 1, &left_tag);
            retag_axis(&mut r, 0, &left_tag);
            if two_factor_flow(flow, Flow::Right) != natural {
                capcup(&mut q, 1, &mut r, 0)?;
            }
            return Ok(Decomposition::Pair { left: q, right: r });
        }
        DecompMode::Rsvd(params) => SvdEngine::Random(params),
        DecompMode::Svd | DecompMode::Ur | DecompMode::Lv => SvdEngine::Exact,
    };
    let Svd {
        mut u, s, mut vh, ..
    } = svd(tensor, &axis, trunc, engine, false, log)?;
    retag_axis(&mut u, 1, &left_tag);
    retag_axis(&mut vh, 0, &right_tag);

    match mode {
        DecompMode::Ur => {
            let mut r = absorbed(&vh, &s, 0, tensor.kind())?;
            r.retag_axes(&[0], &[left_tag])?;
            if two_factor_flow(flow, Flow::Right) != natural {
                capcup(&mut u, 1, &mut r, 0)?;
            }
            Ok(Decomposition::Pair { left: u, right: r })
        }
        DecompMode::Lv => {
            let mut l = absorbed(&u, &s, 1, tensor.kind())?;
            l.retag_axes(&[1], &[right_tag])?;
            if two_factor_flow(flow, Flow::Left) != natural {
                capcup(&mut l, 1, &mut vh, 0)?;
            }
            Ok(Decomposition::Pair { left: l, right: vh })
        }
        _ => {
            let bond = u.indices()[1].clone();
            let device = tensor.device().unwrap_or(Device::Cpu);
            let kind = diagonal_kind(tensor.kind())?;
            let mut s = diag(&s, &bond, Some([left_tag, right_tag]), Some(kind), device)?;
            // The natural S points from its first index to its second.
            let (invert_left, invert_right) = match (natural, flow) {
                (Flow::Right, Flow::Inward) => (false, true),
                (Flow::Left, Flow::Inward) => (true, false),
                (Flow::Right, Flow::Left) | (Flow::Left, Flow::Right) => (true, true),
                _ => (false, false),
            };
            if invert_left {
                capcup(&mut s, 0, &mut u, 1)?;
            }
            if invert_right {
                capcup(&mut s, 1, &mut vh, 0)?;
            }
            Ok(Decomposition::Svd { u, s, vh })
        }
    }
}

/// The flow of a decomposition of two factors, `"><"` read as `inward`.
fn two_factor_flow(flow: Flow, inward: Flow) -> Flow {
    if flow == Flow::Inward { inward } else { flow }
}

/// The dtype of the diagonal tensor of the singular values of a tensor of
/// `kind`.
fn diagonal_kind(kind: Kind) -> Result<Kind> {
    match kind {
        Kind::Float | Kind::ComplexFloat => promote_kinds(kind, Kind::Float),
        _ => promote_kinds(kind, Kind::Double),
    }
}

/// `factor` with the singular values multiplied into its bond at `axis`,
/// cast to `kind`.
///
/// Each block is scaled along its bond by the values of the charge of the
/// bond, broadcast along its other axes. A block without values is kept as
/// it is.
fn absorbed(factor: &Tensor, values: &Blocks, axis: usize, kind: Kind) -> Result<Tensor> {
    let mut data = Blocks::new();
    for (key, block) in factor.data() {
        let charge = key[axis].clone();
        let Some(s) = values.get(&[charge.clone(), charge][..]) else {
            data.insert(key.clone(), block.shallow_clone());
            continue;
        };
        let mut shape = vec![1_i64; block.dim()];
        shape[axis] = s.size()[0];
        let s = s.f_reshape(&shape)?;
        // The prototype multiplies the values from the side of their axis.
        let scaled = if axis == 0 {
            s.f_mul(block)?
        } else {
            block.f_mul(&s)?
        };
        data.insert(key.clone(), scaled.f_to_kind(kind)?);
    }
    Ok(Tensor::assemble(
        factor.indices().to_vec(),
        factor.itags().to_vec(),
        data,
        factor.intw().cloned(),
        kind,
        DEFAULT_LABEL.to_owned(),
    ))
}

/// Rename the tag of the axis `axis`, wherever it appears in the tensor, to
/// `tag`, as the prototype's `retag` with a mapping renames it.
fn retag_axis(tensor: &mut Tensor, axis: usize, tag: &str) {
    let old = tensor.itags()[axis].clone();
    tensor.retag_map(&HashMap::from([(old, tag.to_owned())]));
}
