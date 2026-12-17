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
//! diagonal tensor or absorbed into one factor, and the directions of the
//! bonds chosen by the caller. A tensor is decomposed as a matrix: each side
//! of more than one axis is merged compactly by [`merge_axes`], and the
//! factors are split back by [`split_axis`].

use std::collections::HashMap;

use tch::{Device, Kind};

use super::factorize::{
    RsvdParams, Svd, SvdEngine, Truncation, axis_index_out_of_range, build_matrix, qr, svd,
    tagged_axis,
};
use super::maneuver::{BOND_TAGS, DIAGONAL_LABEL, capcup};
use super::reshape::{ReshapeMap, merge_axes, resolve_axes, split_axis};
use crate::tensor::{Blocks, DEFAULT_LABEL, Tensor};
use crate::typing::{Axis, Direction, promote_kinds};
use crate::{Error, Result};

/// The tag of the merged rows of a decomposition of several axes.
pub const DECOMP_ROWS_TAG: &str = "_decomp_rows_";

/// The tag of the merged columns of a decomposition.
pub const DECOMP_COLS_TAG: &str = "_decomp_cols_";

/// The axes a decomposition separates from the others.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecompAxes {
    /// One axis, a Python `int` or `str`.
    One(Axis),
    /// Several axes, a Python `list` or `tuple`.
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
/// The axes in `axes` form the rows and all others the columns. The tensor
/// is viewed as a matrix: each side of more than one axis is merged
/// compactly by [`merge_axes`], so the matrix has no rows or columns that
/// are zero by symmetry alone. Merged rows point OUT, tagged
/// [`DECOMP_ROWS_TAG`], and merged columns against the row index, tagged
/// [`DECOMP_COLS_TAG`]. The first factor is split back on its first axis,
/// and the last factor on its second, by [`split_axis`]: the first factor
/// carries the row axes, in their order in the tensor, followed by the
/// bond, and the last carries the bond followed by the column axes, in
/// their order in the tensor.
///
/// The SVD of [`svd`] points its bond away from the row index for an
/// incoming one, `">>"`, and towards it for an outgoing one, `"<<"`; the
/// bonds are then inverted by [`capcup`] into `flow`, which leaves the
/// product of the factors unchanged. The diagonal tensor of the singular
/// values is labeled [`DIAGONAL_LABEL`], of `float32` or `complex64` for a
/// tensor of those dtypes, and promoted with `float64` otherwise; the
/// factors that absorb the singular values keep the dtype of the tensor.
///
/// `itags` tags the left and the right bond, by default `_bond_L` and
/// `_bond_R`; the bond of a QR decomposition takes the left tag. Every axis
/// that carries the tag a factorization gave its bond is renamed with it.
///
/// [`DecompMode::Qr`] runs no SVD, and ignores `trunc`.
///
/// # Errors
///
/// [`Error::Value`] for fewer than two axes in [`DecompAxes::Many`], a
/// position out of range, a tag that names no axis or several, an axis
/// given twice, and axes that cover every axis of the tensor; and the
/// errors of [`merge_axes`], [`svd`], [`qr`], [`capcup`], and
/// [`split_axis`].
pub fn decomp(
    tensor: &Tensor,
    axes: &DecompAxes,
    mode: DecompMode,
    flow: Flow,
    itags: Option<[String; 2]>,
    trunc: &Truncation,
    log: &mut dyn FnMut(&str),
) -> Result<Decomposition> {
    let view = MatrixView::new(tensor, row_positions(tensor, axes)?)?;
    let decomposition = decompose_matrix(&view.matrix, mode, flow, itags, trunc, log)?;
    view.restore(decomposition)
}

/// The sorted positions of the axes that a decomposition puts on the rows.
fn row_positions(tensor: &Tensor, axes: &DecompAxes) -> Result<Vec<usize>> {
    let n = tensor.indices().len();
    let rows = match axes {
        DecompAxes::Many(axes) if axes.len() < 2 => {
            return Err(Error::Value(
                "When providing a sequence of axes, must specify at least 2 axes".to_owned(),
            ));
        }
        DecompAxes::Many(axes) => resolve_axes(tensor, axes)?,
        DecompAxes::One(Axis::Tag(tag)) => vec![tagged_axis(tensor, tag)?],
        DecompAxes::One(Axis::Position(position)) if *position < n => vec![*position],
        DecompAxes::One(Axis::Position(position)) => {
            return Err(axis_index_out_of_range(position, n));
        }
    };
    if rows.len() == n {
        return Err(Error::Value(
            "Cannot decompose over every axis of a tensor: at least one axis must form the \
             columns"
                .to_owned(),
        ));
    }
    Ok(rows)
}

/// A tensor viewed as a matrix, with the layouts of its merged rows and
/// columns, `None` for a side of one axis.
struct MatrixView {
    matrix: Tensor,
    row_map: Option<ReshapeMap>,
    col_map: Option<ReshapeMap>,
}

impl MatrixView {
    /// The view of `tensor` with the axes `rows` on the rows and the others
    /// on the columns.
    ///
    /// The row index is the one at `rows` or, when merged, points OUT; the
    /// column index points against the row index when merged. The columns
    /// are merged first, so they come first, followed by the rows.
    fn new(tensor: &Tensor, rows: Vec<usize>) -> Result<Self> {
        let n = tensor.indices().len();
        let cols: Vec<Axis> = (0..n)
            .filter(|i| !rows.contains(i))
            .map(Axis::Position)
            .collect();
        let row_direction = match rows.as_slice() {
            [row] => tensor.indices()[*row].direction(),
            _ => Direction::Out,
        };

        let (matrix, col_map, rows) = if cols.len() > 1 {
            let (merged, col_map) = merge_axes(
                tensor,
                &cols,
                Some(DECOMP_COLS_TAG),
                row_direction.reverse(),
                true,
            )?;
            (merged, Some(col_map), (1..=rows.len()).collect())
        } else {
            (tensor.clone(), None, rows)
        };

        let (matrix, row_map) = match rows.as_slice() {
            [0] => (matrix, None),
            [_] => (matrix.permute(&[1, 0])?, None),
            _ => {
                let axes: Vec<Axis> = rows.into_iter().map(Axis::Position).collect();
                let (merged, row_map) =
                    merge_axes(&matrix, &axes, Some(DECOMP_ROWS_TAG), row_direction, true)?;
                (merged, Some(row_map))
            }
        };
        Ok(Self {
            matrix,
            row_map,
            col_map,
        })
    }

    /// The factors of a decomposition of the matrix, the first split back
    /// on its rows and the last on its columns.
    fn restore(&self, decomposition: Decomposition) -> Result<Decomposition> {
        let split =
            |factor: Tensor, position: usize, reshape_map: Option<&ReshapeMap>| match reshape_map {
                Some(reshape_map) => split_axis(&factor, &Axis::Position(position), reshape_map),
                None => Ok(factor),
            };
        let rows = self.row_map.as_ref();
        let cols = self.col_map.as_ref();
        Ok(match decomposition {
            Decomposition::Svd { u, s, vh } => Decomposition::Svd {
                u: split(u, 0, rows)?,
                s,
                vh: split(vh, 1, cols)?,
            },
            Decomposition::Pair { left, right } => Decomposition::Pair {
                left: split(left, 0, rows)?,
                right: split(right, 1, cols)?,
            },
        })
    }
}

/// The decomposition of a matrix.
fn decompose_matrix(
    matrix: &Tensor,
    mode: DecompMode,
    flow: Flow,
    itags: Option<[String; 2]>,
    trunc: &Truncation,
    log: &mut dyn FnMut(&str),
) -> Result<Decomposition> {
    let [left_tag, right_tag] = itags.unwrap_or_else(|| BOND_TAGS.map(str::to_owned));
    let natural = if matrix.indices()[0].direction() == Direction::Out {
        Flow::Left
    } else {
        Flow::Right
    };

    let engine = match mode {
        DecompMode::Qr => {
            let (mut q, mut r) = qr(matrix)?;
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
    } = svd(matrix, trunc, engine, false, log)?;
    retag_axis(&mut u, 1, &left_tag);
    retag_axis(&mut vh, 0, &right_tag);

    match mode {
        DecompMode::Ur => {
            let mut r = absorbed(&vh, &s, 0, matrix.kind())?;
            r.retag_axes(&[0], &[left_tag])?;
            if two_factor_flow(flow, Flow::Right) != natural {
                capcup(&mut u, 1, &mut r, 0)?;
            }
            Ok(Decomposition::Pair { left: u, right: r })
        }
        DecompMode::Lv => {
            let mut l = absorbed(&u, &s, 1, matrix.kind())?;
            l.retag_axes(&[1], &[right_tag])?;
            if two_factor_flow(flow, Flow::Left) != natural {
                capcup(&mut l, 1, &mut vh, 0)?;
            }
            Ok(Decomposition::Pair { left: l, right: vh })
        }
        _ => {
            let bond = u.indices()[1].clone();
            let device = matrix.device().unwrap_or(Device::Cpu);
            let kind = diagonal_kind(matrix.kind())?;
            let blocks = s
                .iter()
                .map(|(key, values)| Ok((key.clone(), values.f_diag(0)?.f_to_kind(kind)?)))
                .collect::<Result<Vec<_>>>()?;
            let mut s = build_matrix(
                &[bond.flip(), bond],
                &[left_tag, right_tag],
                blocks,
                kind,
                device,
                None,
            )?;
            s.set_label(DIAGONAL_LABEL);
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
