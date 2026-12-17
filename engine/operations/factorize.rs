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

//! Bare factorizations of tensors: the singular value, QR, and eigenvalue
//! decompositions.
//!
//! Mirrors `svd`, `qr`, and `eig` of `nicole.proto.decomp`, with their
//! helpers: the randomized SVD, a port of `torch.svd_lowrank` operation for
//! operation, and the fallback ladder that answers an SVD that does not
//! converge. The decomposition of several axes at once, with the singular
//! values as a tensor or absorbed into a factor, is [`crate::decomp`]'s.
//!
//! An SVD or a QR decomposition takes a matrix, a tensor of two indices,
//! whose first axis forms the rows and whose second the columns;
//! [`crate::decomp`] views a tensor of higher order as one. A row charge of
//! a matrix, a *sector*, holds a single block, which is factorized on its
//! own. The bond between the two factors carries one sector per charge that
//! keeps a value, in the order of the text of the charges, as the prototype
//! sorts them.
//!
//! The randomized SVD draws its samples from the global generator of
//! libtorch. Seed it with [`tch::manual_seed`] for a reproducible
//! decomposition; nothing here restores the state it leaves.

use std::cmp::Ordering;
use std::fmt::Display;
use std::iter;

use indexmap::IndexMap;
use tch::{Device, Kind, Tensor as Dense};

use super::identity::weighted_bridge;
use super::maneuver::BOND_TAGS;
use crate::blocks::{BlockKey, tuple_repr};
use crate::bridge::Bridge;
use crate::index::Index;
use crate::symmetry::SymmetryGroup;
use crate::tensor::{Blocks, DEFAULT_CUTOFF, DEFAULT_LABEL, Intertwiners, Tensor, axis as dim};
use crate::typing::{Charge, Sector, kind_name, promote_kinds, real_kind_for};
use crate::{Error, Result};

/// The extra dimensions of the subspace of a randomized SVD beyond its
/// target rank, by default.
pub const RSVD_OVERSAMPLE: usize = 10;

/// The subspace iterations of a randomized SVD, by default.
pub const RSVD_NITER: usize = 2;

/// The tag of the bond of a QR decomposition.
pub const QR_BOND_TAG: &str = "_bond";

/// The tag of the bond of an eigendecomposition when [`eig`] is given none.
pub const EIG_BOND_TAG: &str = "_bond_eig";

/// The refusal of a randomized SVD without a target rank.
const RANDOM_WITHOUT_NKEEP: &str = "engine='random' requires trunc={'nkeep': ...} to set the \
                                    target rank. A 'thresh' criterion alone does not bound the \
                                    rank.";

/// What a decomposition keeps of its spectrum.
///
/// Without either criterion, everything is kept. With both, `thresh` sifts
/// each sector first, and `nkeep` then chooses among what is left.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Truncation {
    /// The number of values to keep across all sectors: the largest
    /// singular values of an SVD, and the first eigenvalues in the order of
    /// an eigendecomposition.
    pub nkeep: Option<usize>,
    /// The bound a value must meet within its sector: at least `thresh` for
    /// a singular value, and for the real part of an eigenvalue in
    /// descending order; at most `thresh` for one in ascending order.
    pub thresh: Option<f64>,
}

/// The tuning of a randomized SVD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RsvdParams {
    /// The extra dimensions of the subspace of a sector beyond its target
    /// rank. Their triplets are less accurate than the leading ones, but
    /// they join the candidates of `nkeep`.
    pub oversample: usize,
    /// The subspace (power) iterations.
    pub niter: usize,
}

impl Default for RsvdParams {
    /// [`RSVD_OVERSAMPLE`] and [`RSVD_NITER`].
    fn default() -> Self {
        Self {
            oversample: RSVD_OVERSAMPLE,
            niter: RSVD_NITER,
        }
    }
}

/// The solver of the matrix of each sector of an SVD.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SvdEngine {
    /// `torch.linalg.svd`, the complete spectrum.
    #[default]
    Exact,
    /// A randomized SVD resolving only the leading singular values, which
    /// needs [`Truncation::nkeep`] to set its target rank.
    Random(RsvdParams),
}

impl SvdEngine {
    /// The name of the engine, as the prototype's argument `engine` gives
    /// it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Random(_) => "random",
        }
    }
}

/// A step of the fallback ladder past `torch.linalg.svd`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fallback {
    /// A retry with the `gesvd` driver of cuSOLVER, on CUDA only.
    Gesvd,
    /// A randomized SVD of full rank.
    FullRankRsvd,
}

impl Fallback {
    /// The name of the step, as the prototype reports it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gesvd => "gesvd",
            Self::FullRankRsvd => "full_rank_rsvd",
        }
    }
}

/// What an SVD reports about itself on request.
#[derive(Clone, Debug, PartialEq)]
pub struct SvdInfo {
    /// The squared norm truncated away, relative to the squared norm of the
    /// tensor; zero for a tensor of zero norm.
    pub discarded_weight: f64,
    /// The steps of the fallback ladder each sector that needed it took.
    pub fallbacks: IndexMap<Charge, Vec<Fallback>>,
}

/// The outcome of [`svd`].
#[derive(Debug)]
pub struct Svd {
    /// The left factor, of the left index and the bond.
    pub u: Tensor,
    /// The singular values of each sector in descending order, keyed by the
    /// charge of the sector twice.
    pub s: Blocks,
    /// The right factor, of the flipped bond and the other indices.
    pub vh: Tensor,
    /// The report of the decomposition, when requested.
    pub info: Option<SvdInfo>,
}

/// Order of the eigenvalues of [`eig`], by their real parts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EigOrder {
    /// From the smallest to the largest.
    #[default]
    Ascend,
    /// From the largest to the smallest.
    Descend,
}

/// The outcome of [`eig`].
#[derive(Debug)]
pub struct Eig {
    /// The eigenvectors as the columns of each block, of the row index and
    /// the bond.
    pub u: Tensor,
    /// The eigenvalues of each sector, keyed by the charge of the sector
    /// twice.
    pub d: Blocks,
}

/// Perform a symmetry-preserving SVD of a matrix, a tensor of two indices.
///
/// The first axis forms the rows and the second the columns. A row sector
/// of a matrix holds a single block, which is decomposed on its own as its
/// normalized form: for a generic group, the block in units of the weight
/// `sqrt(irrep_dim(q))` of [`crate::identity::identity`], its components
/// collapsed onto its one outer multiplicity through the weights.
///
/// `thresh` keeps the singular values of each sector at least `thresh`, and
/// `nkeep` the largest across all sectors, a tie going to the value found
/// first. The randomized engine needs `nkeep`, which it splits into a
/// target rank per sector, each reduced from its full rank by the same
/// ratio, ceiling taken, and never below one. An exact SVD that does not
/// converge falls back to the `gesvd` driver on CUDA and then to a
/// randomized SVD of full rank, each step reported to `log` as the
/// prototype's debug records word it.
///
/// The singular values have the real dtype of the precision of the matrix,
/// widened to `float64` from any dtype but `float32` and `complex64`. The
/// factors have the dtype of the matrix. `u` has the tags of the row axis
/// and `_bond_L`, and is block diagonal in the charges; `vh` has the tags
/// `_bond_R` and that of the column axis, and keeps the blocks and the
/// specifications of the intertwiners of the matrix.
///
/// # Errors
///
/// [`Error::Value`] for the randomized engine without `nkeep` and for a
/// tensor of another order than two; [`Error::LinAlg`] when every step of
/// the fallback ladder fails; the errors of [`Bridge::from_block`] and
/// [`Bridge::new`]; and [`Error::Runtime`] when libtorch cannot decompose a
/// sector, as for an integer dtype.
pub fn svd(
    matrix: &Tensor,
    trunc: &Truncation,
    engine: SvdEngine,
    requires_info: bool,
    log: &mut dyn FnMut(&str),
) -> Result<Svd> {
    if matches!(engine, SvdEngine::Random(_)) && trunc.nkeep.is_none() {
        return Err(Error::Value(RANDOM_WITHOUT_NKEEP.to_owned()));
    }
    let (row, col) = matrix_indices(matrix, "svd")?;
    let group = row.group();
    let normalized = normalized_blocks(matrix)?;

    let mut ledger = requires_info.then(Ledger::default);
    let mut fallbacks = IndexMap::new();
    let mut factors = factor_blocks(
        &normalized,
        group,
        trunc,
        engine,
        ledger.as_mut(),
        &mut fallbacks,
        log,
    )?;
    if let Some(nkeep) = trunc.nkeep {
        let exact_ledger = ledger
            .as_mut()
            .filter(|_| matches!(engine, SvdEngine::Exact));
        factors = keep_largest(factors, nkeep, group, exact_ledger)?;
    }
    if let (Some(ledger), SvdEngine::Random(_)) = (&mut ledger, engine) {
        // The total is the exact squared norm of the sectors, so what was
        // lost is what did not survive, without the discarded values.
        let mut kept = 0.0;
        for (key, factor) in &factors {
            kept += multiplicity(group, &key[0])? * squared_sum(&factor.s)?;
        }
        ledger.discarded = (ledger.total - kept).max(0.0);
    }
    let info = ledger.map(|ledger| SvdInfo {
        discarded_weight: if ledger.total > 0.0 {
            ledger.discarded / ledger.total
        } else {
            0.0
        },
        fallbacks,
    });

    let ranks = factors
        .iter()
        .map(|(key, factor)| Ok((&key[0], rank_of(&factor.s, 0)?)))
        .collect::<Result<Vec<_>>>()?;
    let bond = bond_index(row, ranks)?;
    let s_kind = singular_kind(matrix.kind())?;
    let mut u_blocks = Vec::with_capacity(factors.len());
    let mut s = Blocks::new();
    let mut vh_blocks = Vec::with_capacity(factors.len());
    for (key, factor) in factors {
        let diagonal = pair_key(&key[0]);
        s.insert(diagonal.clone(), factor.s.f_to_kind(s_kind)?);
        u_blocks.push((diagonal, factor.u));
        vh_blocks.push((key, factor.vh));
    }
    let device = matrix.device().unwrap_or(Device::Cpu);
    let u = build_matrix(
        &[row.clone(), bond.clone()],
        &[matrix.itags()[0].clone(), BOND_TAGS[0].to_owned()],
        u_blocks,
        matrix.kind(),
        device,
        None,
    )?;
    let vh = build_matrix(
        &[bond.flip(), col.clone()],
        &[BOND_TAGS[1].to_owned(), matrix.itags()[1].clone()],
        vh_blocks,
        matrix.kind(),
        device,
        matrix.intw(),
    )?;
    Ok(Svd { u, s, vh, info })
}

/// Perform a symmetry-preserving QR decomposition of a matrix, a tensor of
/// two indices.
///
/// As [`svd`], each normalized block is decomposed on its own, by
/// `torch.linalg.qr` in reduced mode, without truncation. Both factors have
/// the dtype of the matrix, and the bond is tagged [`QR_BOND_TAG`]. `q` is
/// block diagonal in the charges, and `r` keeps the blocks and the
/// specifications of the intertwiners of the matrix.
///
/// # Errors
///
/// [`Error::Value`] for a tensor of another order than two; the errors of
/// [`Bridge::from_block`] and [`Bridge::new`]; and [`Error::Runtime`] when
/// libtorch cannot decompose a sector.
pub fn qr(matrix: &Tensor) -> Result<(Tensor, Tensor)> {
    let (row, col) = matrix_indices(matrix, "qr")?;
    let mut q_blocks = Vec::with_capacity(matrix.data().len());
    let mut r_blocks = Vec::with_capacity(matrix.data().len());
    for (key, block) in normalized_blocks(matrix)? {
        let (q, r) = Dense::f_linalg_qr(&block, "reduced")?;
        q_blocks.push((pair_key(&key[0]), q));
        r_blocks.push((key, r));
    }

    let ranks = q_blocks
        .iter()
        .map(|(key, q)| Ok((&key[0], rank_of(q, 1)?)))
        .collect::<Result<Vec<_>>>()?;
    let bond = bond_index(row, ranks)?;
    let device = matrix.device().unwrap_or(Device::Cpu);
    let q = build_matrix(
        &[row.clone(), bond.clone()],
        &[matrix.itags()[0].clone(), QR_BOND_TAG.to_owned()],
        q_blocks,
        matrix.kind(),
        device,
        None,
    )?;
    let r = build_matrix(
        &[bond.flip(), col.clone()],
        &[QR_BOND_TAG.to_owned(), matrix.itags()[1].clone()],
        r_blocks,
        matrix.kind(),
        device,
        matrix.intw(),
    )?;
    Ok((q, r))
}

/// Perform an eigendecomposition of a square matrix tensor.
///
/// The tensor is first regularized in place, by [`Tensor::regularize`] at
/// [`DEFAULT_CUTOFF`], as the prototype regularizes its argument, so that
/// its weights do not enter the eigenvalues. Each block is decomposed by
/// `torch.linalg.eigh` when `is_hermitian` holds, and by `torch.linalg.eig`
/// otherwise, and its eigenvalues are sorted in `order` by their real
/// parts, as `torch.argsort` sorts them. `thresh` sifts each sector, and
/// `nkeep` keeps the first values across all sectors in `order`, a tie
/// going to the value found first.
///
/// The eigenvectors of `eigh` keep the dtype of the tensor, with
/// eigenvalues of its real dtype; those of `eig` are both promoted with
/// `complex128`. The bond is tagged `itag`, by default [`EIG_BOND_TAG`].
///
/// # Errors
///
/// [`Error::Value`] for a tensor of another order than two, and for indices
/// of one direction, after the regularization; the errors of
/// [`Tensor::regularize`] and [`Bridge::from_block`]; [`Error::LinAlg`]
/// when `eigh` does not converge; and [`Error::Runtime`] when libtorch
/// cannot decompose a block, as `eig` refuses a matrix with infinities or
/// NaN.
pub fn eig(
    tensor: &mut Tensor,
    itag: Option<&str>,
    order: EigOrder,
    trunc: &Truncation,
    is_hermitian: bool,
) -> Result<Eig> {
    let n = tensor.indices().len();
    if n != 2 {
        return Err(Error::Value(format!(
            "eig requires a square matrix, got {n} indices"
        )));
    }
    tensor.regularize(DEFAULT_CUTOFF)?;
    let tensor: &Tensor = tensor;
    let (row, col) = (&tensor.indices()[0], &tensor.indices()[1]);
    if row.direction() == col.direction() {
        return Err(Error::Value(format!(
            "Indices must have opposite directions for square matrix. Got both {}",
            row.direction().value()
        )));
    }

    let descending = order == EigOrder::Descend;
    let generic = tensor.intw().is_some();
    let mut spectra: IndexMap<Charge, (Dense, Dense)> = IndexMap::new();
    for (key, block) in tensor.data() {
        let matrix = if generic {
            block.f_squeeze_dim(-1)?
        } else {
            block.shallow_clone()
        };
        let (values, vectors) = if is_hermitian {
            matrix.f_linalg_eigh("L")?
        } else {
            matrix.f_linalg_eig()?
        };
        let mut sorting = values.f_real()?.f_argsort(-1, false)?;
        if descending {
            sorting = sorting.f_flip([0])?;
        }
        let mut values = values.f_index(&[Some(&sorting)])?;
        let mut vectors = vectors.f_index(&[None, Some(&sorting)])?;
        if let Some(thresh) = trunc.thresh {
            let real = values.f_real()?;
            let keep = if descending {
                real.f_ge(thresh)?
            } else {
                real.f_le(thresh)?
            };
            values = values.f_index(&[Some(&keep)])?;
            vectors = vectors.f_index(&[None, Some(&keep)])?;
        }
        if rank_of(&values, 0)? == 0 {
            continue;
        }
        spectra.insert(key[0].clone(), (vectors, values));
    }

    if let Some(nkeep) = trunc.nkeep {
        let mut ranked = Vec::with_capacity(spectra.len());
        for (_, values) in spectra.values() {
            ranked.push(entries(&values.f_real()?)?);
        }
        let (kept, _) = select(&ranked, nkeep, descending);
        let mut selected = IndexMap::new();
        for ((charge, (vectors, values)), kept) in spectra.into_iter().zip(kept) {
            if kept.is_empty() {
                continue;
            }
            let kept = positions(&kept, values.device())?;
            selected.insert(
                charge,
                (
                    vectors.f_index(&[None, Some(&kept)])?,
                    values.f_index(&[Some(&kept)])?,
                ),
            );
        }
        spectra = selected;
    }

    let (u_kind, d_kind) = if is_hermitian {
        (tensor.kind(), real_kind_for(tensor.kind()))
    } else {
        let kind = promote_kinds(tensor.kind(), Kind::ComplexDouble)?;
        (kind, kind)
    };
    let mut ranks = Vec::with_capacity(spectra.len());
    for (charge, (_, values)) in &spectra {
        ranks.push((charge, rank_of(values, 0)?));
    }
    let bond = bond_index(row, ranks)?;
    let mut u_blocks = Vec::with_capacity(spectra.len());
    let mut d = Blocks::new();
    for (charge, (vectors, values)) in spectra {
        d.insert(pair_key(&charge), values.f_to_kind(d_kind)?);
        u_blocks.push((charge, vectors.f_to_kind(u_kind)?));
    }
    let u = left_factor(
        tensor,
        0,
        &bond,
        u_blocks,
        u_kind,
        itag.unwrap_or(EIG_BOND_TAG),
    )?;
    Ok(Eig { u, d })
}

/// The refusal of the axis position `axis` of a tensor of `n` indices, as
/// [`svd`] and [`qr`] word it.
pub(crate) fn axis_index_out_of_range(axis: impl Display, n: usize) -> Error {
    Error::Value(format!("Axis index {axis} out of range [0, {n})"))
}

/// The position of the axis a tag names, which must be the only one that
/// carries it.
pub(crate) fn tagged_axis(tensor: &Tensor, tag: &str) -> Result<usize> {
    let matching: Vec<usize> = tensor
        .itags()
        .iter()
        .enumerate()
        .filter(|(_, candidate)| *candidate == tag)
        .map(|(i, _)| i)
        .collect();
    match matching.as_slice() {
        [] => Err(Error::Value(format!("itag '{tag}' not found in tensor"))),
        [position] => Ok(*position),
        _ => {
            let listed: Vec<String> = matching.iter().map(ToString::to_string).collect();
            Err(Error::Value(format!(
                "Ambiguous axis specification: itag '{tag}' appears at multiple positions [{}]. \
                 Please use integer axis instead.",
                listed.join(", ")
            )))
        }
    }
}

/// The row and the column index of a matrix, refused by `name` otherwise.
fn matrix_indices<'a>(matrix: &'a Tensor, name: &str) -> Result<(&'a Index, &'a Index)> {
    match matrix.indices() {
        [row, col] => Ok((row, col)),
        indices => Err(Error::Value(format!(
            "{name} decomposes a matrix, a tensor of 2 indices, got {}; use decomp to choose \
             the axes that form the rows",
            indices.len()
        ))),
    }
}

/// The normalized blocks of a matrix, as plain matrices, by their keys.
///
/// For a generic group, a block of a matrix has a single outer multiplicity,
/// so its components collapse onto it through the weights, and the block is
/// taken in units of `sqrt(irrep_dim(q))`, the weight of
/// [`crate::identity::identity`], which every factor of a decomposition
/// carries.
fn normalized_blocks(matrix: &Tensor) -> Result<Vec<(BlockKey, Dense)>> {
    let Some(intw) = matrix.intw() else {
        return Ok(matrix
            .data()
            .iter()
            .map(|(key, block)| (key.clone(), block.shallow_clone()))
            .collect());
    };
    let group = matrix.group()?;
    matrix
        .data()
        .iter()
        .map(|(key, block)| {
            let bridge = intw.get(key).ok_or_else(|| Error::Key(tuple_repr(key)))?;
            let weights = bridge.weights().f_select(1, 0)?.f_to_kind(block.kind())?;
            #[allow(
                clippy::cast_precision_loss,
                reason = "irrep dimensions are far below 2^53, as Python's math.sqrt takes them"
            )]
            let scale = (group.irrep_dim(&key[0])? as f64).sqrt();
            Ok((key.clone(), block.f_matmul(&weights)?.f_div_scalar(scale)?))
        })
        .collect()
}

/// A matrix assembled from its normalized blocks, the inverse of
/// [`normalized_blocks`].
///
/// For a generic group, each block gets a trailing component axis of size
/// one and an intertwiner of the weight `sqrt(irrep_dim(q))`, of `kind`, on
/// `device`. The intertwiner has the specification of the bridge of the same
/// key in `cgspecs` when given, and the canonical one of the key otherwise.
pub(crate) fn build_matrix(
    indices: &[Index; 2],
    itags: &[String; 2],
    blocks: impl IntoIterator<Item = (BlockKey, Dense)>,
    kind: Kind,
    device: Device,
    cgspecs: Option<&Intertwiners>,
) -> Result<Tensor> {
    let group = indices[0].group();
    if group.is_abelian() {
        return Ok(Tensor::assemble(
            indices.to_vec(),
            itags.to_vec(),
            blocks.into_iter().collect(),
            None,
            kind,
            DEFAULT_LABEL.to_owned(),
        ));
    }
    let directions = [indices[0].direction(), indices[1].direction()];
    let mut data = Blocks::new();
    let mut intw = Intertwiners::new();
    for (key, block) in blocks {
        #[allow(
            clippy::cast_precision_loss,
            reason = "irrep dimensions are far below 2^53, as Python's math.sqrt takes them"
        )]
        let weight = (group.irrep_dim(&key[0])? as f64).sqrt();
        let weights = Dense::f_full([1_i64, 1], weight, (kind, device))?;
        let bridge = match cgspecs {
            Some(cgspecs) => {
                let source = cgspecs
                    .get(&key)
                    .ok_or_else(|| Error::Key(tuple_repr(&key)))?;
                Bridge::new(source.cgspec().clone(), weights)?
            }
            None => Bridge::from_block(group, &key, &directions, Some(weights), kind, device)?,
        };
        data.insert(key.clone(), block.f_unsqueeze(-1)?);
        intw.insert(key, bridge);
    }
    Ok(Tensor::assemble(
        indices.to_vec(),
        itags.to_vec(),
        data,
        Some(intw),
        kind,
        DEFAULT_LABEL.to_owned(),
    ))
}

/// The SVD of one block that keeps a value.
struct Triplet {
    u: Dense,
    s: Dense,
    vh: Dense,
}

/// The sums behind the discarded weight of an SVD, each over the sectors,
/// weighted by their multiplicities.
#[derive(Default)]
struct Ledger {
    discarded: f64,
    total: f64,
}

/// The SVD of each normalized block, sifted by `thresh`, without the blocks
/// that keep nothing.
fn factor_blocks(
    normalized: &[(BlockKey, Dense)],
    group: &SymmetryGroup,
    trunc: &Truncation,
    engine: SvdEngine,
    mut ledger: Option<&mut Ledger>,
    fallbacks: &mut IndexMap<Charge, Vec<Fallback>>,
    log: &mut dyn FnMut(&str),
) -> Result<IndexMap<BlockKey, Triplet>> {
    // The target ranks are split up front, off the shapes alone.
    let budget = match (engine, trunc.nkeep) {
        (SvdEngine::Random(_), Some(nkeep)) => {
            let ranks: IndexMap<&Charge, i64> = normalized
                .iter()
                .map(|(key, matrix)| {
                    let size = matrix.size();
                    (&key[0], size[0].min(size[1]))
                })
                .collect();
            rsvd_budget(&ranks, nkeep)
        }
        _ => IndexMap::new(),
    };

    let mut factors = IndexMap::new();
    for (key, matrix) in normalized {
        let charge = &key[0];
        let mult = multiplicity(group, charge)?;
        let (u, s, vh) = match engine {
            SvdEngine::Random(params) => {
                let target = budget.get(charge).copied().unwrap_or(1);
                let triplet = rsvd_matrix(matrix, target, params.oversample, params.niter)?;
                if let Some(ledger) = ledger.as_deref_mut() {
                    // Without the tail, the total comes from the identity
                    // that the squared singular values sum to the squared
                    // Frobenius norm.
                    let norm = matrix.f_norm()?.f_pow_tensor_scalar(2_i64)?;
                    ledger.total += mult * norm.f_double_value(&[])?;
                }
                triplet
            }
            SvdEngine::Exact => {
                let (u, s, vh, steps) = svd_robust(matrix, charge, log)?;
                if !steps.is_empty() {
                    fallbacks.insert(charge.clone(), steps);
                }
                if let Some(ledger) = ledger.as_deref_mut() {
                    ledger.total += mult * squared_sum(&s)?;
                }
                (u, s, vh)
            }
        };
        let (u, s, vh) = match trunc.thresh {
            Some(thresh) => {
                let keep = s.f_ge(thresh)?;
                if let (Some(ledger), SvdEngine::Exact) = (ledger.as_deref_mut(), engine) {
                    let dropped = s.f_index(&[Some(&keep.f_logical_not()?)])?;
                    ledger.discarded += mult * squared_sum(&dropped)?;
                }
                (
                    u.f_index(&[None, Some(&keep)])?,
                    s.f_index(&[Some(&keep)])?,
                    vh.f_index(&[Some(&keep)])?,
                )
            }
            None => (u, s, vh),
        };
        if rank_of(&s, 0)? > 0 {
            factors.insert(key.clone(), Triplet { u, s, vh });
        }
    }
    Ok(factors)
}

/// The blocks cut down to the `nkeep` largest singular values across all of
/// them, adding the squared values dropped to the ledger, if any.
fn keep_largest(
    factors: IndexMap<BlockKey, Triplet>,
    nkeep: usize,
    group: &SymmetryGroup,
    ledger: Option<&mut Ledger>,
) -> Result<IndexMap<BlockKey, Triplet>> {
    let ranked = factors
        .values()
        .map(|factor| entries(&factor.s))
        .collect::<Result<Vec<_>>>()?;
    let (kept, dropped) = select(&ranked, nkeep, true);
    if let Some(ledger) = ledger {
        let keys: Vec<&BlockKey> = factors.keys().collect();
        for (sector, value) in dropped {
            ledger.discarded += multiplicity(group, &keys[sector][0])? * value.powi(2);
        }
    }
    let mut selected = IndexMap::new();
    for ((key, factor), kept) in factors.into_iter().zip(kept) {
        if kept.is_empty() {
            continue;
        }
        let kept = positions(&kept, factor.s.device())?;
        selected.insert(
            key,
            Triplet {
                u: factor.u.f_index(&[None, Some(&kept)])?,
                s: factor.s.f_index(&[Some(&kept)])?,
                vh: factor.vh.f_index(&[Some(&kept)])?,
            },
        );
    }
    Ok(selected)
}

/// The positions to keep in each sector of the `nkeep` first values across
/// all of them, ascending in each sector, and the values dropped, each with
/// its sector, in their ranked order.
///
/// The values rank in ascending or descending order; equal values keep the
/// order of their sectors and positions, as Python's stable sort keeps it.
fn select(
    ranked: &[Vec<f64>],
    nkeep: usize,
    descending: bool,
) -> (Vec<Vec<usize>>, Vec<(usize, f64)>) {
    let mut all: Vec<(f64, usize, usize)> = ranked
        .iter()
        .enumerate()
        .flat_map(|(sector, values)| {
            values
                .iter()
                .enumerate()
                .map(move |(i, &value)| (value, sector, i))
        })
        .collect();
    all.sort_by(|a, b| {
        let ordering = a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal);
        if descending {
            ordering.reverse()
        } else {
            ordering
        }
    });
    let cut = nkeep.min(all.len());
    let mut kept = vec![Vec::new(); ranked.len()];
    for &(_, sector, i) in &all[..cut] {
        kept[sector].push(i);
    }
    for positions in &mut kept {
        positions.sort_unstable();
    }
    let dropped = all[cut..]
        .iter()
        .map(|&(value, sector, _)| (sector, value))
        .collect();
    (kept, dropped)
}

/// The target rank of each sector of a randomized SVD, by its full rank,
/// under the budget `nkeep` across all of them.
///
/// Every sector is reduced from its full rank by the same ratio, the
/// ceiling taken, so that the ranks add up to at least `nkeep`, and never
/// below one, so that no sector vanishes for the budget alone.
fn rsvd_budget(ranks: &IndexMap<&Charge, i64>, nkeep: usize) -> IndexMap<Charge, i64> {
    let total: i64 = ranks.values().sum();
    #[allow(
        clippy::cast_precision_loss,
        reason = "ranks and budgets are far below 2^53, as Python's division takes them"
    )]
    let ratio = if total > 0 {
        nkeep as f64 / total as f64
    } else {
        1.0
    };
    ranks
        .iter()
        .map(|(&charge, &rank)| {
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                reason = "the ceiling of a rank scaled by a ratio is a rank, as math.ceil gives it"
            )]
            let target = (ratio * rank as f64).ceil() as i64;
            (charge.clone(), rank.min(target.max(1)))
        })
        .collect()
}

/// The randomized SVD of a matrix in the layout of `torch.linalg.svd`, with
/// the singular values in descending order.
///
/// The target rank `k` is clamped to the interval from one to the full
/// rank, and the subspace has `oversample` extra dimensions, within the
/// full rank; all of its triplets come back.
#[allow(
    clippy::many_single_char_names,
    reason = "the names are those of torch.svd_lowrank"
)]
fn rsvd_matrix(
    matrix: &Dense,
    k: i64,
    oversample: usize,
    niter: usize,
) -> Result<(Dense, Dense, Dense)> {
    let size = matrix.size();
    let full_rank = size[0].min(size[1]);
    let k = k.min(full_rank).max(1);
    let q = full_rank.min(k.saturating_add(i64::try_from(oversample).unwrap_or(i64::MAX)));
    let (u, s, v) = svd_lowrank(matrix, q, niter)?;
    Ok((u, s, v.f_mh()?))
}

/// `torch.svd_lowrank` of a matrix without a mean, operation for operation:
/// Algorithm 5.1 of Halko, Martinsson, and Tropp (2009), giving `(U, S, V)`.
#[allow(
    clippy::many_single_char_names,
    reason = "the names are those of torch.svd_lowrank and of the algorithm"
)]
fn svd_lowrank(matrix: &Dense, q: i64, niter: usize) -> Result<(Dense, Dense, Dense)> {
    let size = matrix.size();
    let wide = size[0] < size[1];
    let a = if wide {
        matrix.f_mh()?
    } else {
        matrix.shallow_clone()
    };
    let basis = approximate_basis(&a, q, niter)?;
    let b = basis.f_mh()?.f_matmul(&a)?;
    let (u, s, v) = b.f_svd(true, true)?;
    let u = basis.f_matmul(&u)?;
    Ok(if wide { (v, s, u) } else { (u, s, v) })
}

/// `torch._lowrank.get_approximate_basis` of a matrix without a mean: an
/// orthonormal basis of `q` columns approximating the range of `a`.
fn approximate_basis(a: &Dense, q: i64, niter: usize) -> Result<Dense> {
    let kind = match a.kind() {
        kind if crate::typing::is_complex(kind) || crate::typing::is_floating_point(kind) => kind,
        _ => Kind::Float,
    };
    let cols = a.size()[1];
    let r = Dense::f_randn([cols, q], (kind, a.device()))?;
    let mut basis = orthonormal(&a.f_matmul(&r)?)?;
    let a_h = a.f_mh()?;
    for _ in 0..niter {
        basis = orthonormal(&a_h.f_matmul(&basis)?)?;
        basis = orthonormal(&a.f_matmul(&basis)?)?;
    }
    Ok(basis)
}

/// The factor `Q` of the QR decomposition of a matrix in reduced mode.
fn orthonormal(matrix: &Dense) -> Result<Dense> {
    Ok(Dense::f_linalg_qr(matrix, "reduced")?.0)
}

/// The SVD `(U, S, Vh)` of a matrix by `torch.linalg.svd`, falling back
/// through a ladder of other routes when it does not converge, with the
/// steps taken past it.
///
/// The ladder retries with the `gesvd` driver on CUDA, whose `driver`
/// argument the CPU refuses, and then with a randomized SVD of full rank,
/// whose random rotation breaks up what stalled the iteration and whose
/// spectrum is complete. Each step is reported to `log`. `sector` names the
/// charge of the matrix in the reports.
///
/// # Errors
///
/// [`Error::LinAlg`] when every step fails, and the other errors of
/// libtorch as they come.
fn svd_robust(
    matrix: &Dense,
    sector: &Charge,
    log: &mut dyn FnMut(&str),
) -> Result<(Dense, Dense, Dense, Vec<Fallback>)> {
    let primary = match matrix.f_svd(true, true).map_err(Error::from) {
        Ok((u, s, v)) => return Ok((u, s, v.f_mh()?, Vec::new())),
        Err(Error::LinAlg(message)) => message,
        Err(error) => return Err(error),
    };
    let described = describe_matrix(matrix, sector);
    log(&format!(
        "torch.linalg.svd did not converge ({described}): {primary}. Entering the fallback ladder."
    ));

    let mut fallbacks = Vec::new();
    if matrix.device().is_cuda() {
        fallbacks.push(Fallback::Gesvd);
        match Dense::f_linalg_svd(matrix, false, "gesvd").map_err(Error::from) {
            Ok((u, s, vh)) => {
                log(&format!("Recovered with the gesvd driver ({described})."));
                return Ok((u, s, vh, fallbacks));
            }
            Err(Error::LinAlg(message)) => {
                log(&format!(
                    "The gesvd driver also failed ({described}): {message}."
                ));
            }
            Err(error) => return Err(error),
        }
    }

    fallbacks.push(Fallback::FullRankRsvd);
    let size = matrix.size();
    // Oversampling is pointless when the subspace spans the full rank.
    match rsvd_matrix(matrix, size[0].min(size[1]), 0, RSVD_NITER) {
        Ok((u, s, vh)) => {
            log(&format!(
                "Recovered with a full-rank randomized SVD ({described})."
            ));
            return Ok((u, s, vh, fallbacks));
        }
        Err(Error::LinAlg(message)) => {
            log(&format!(
                "The full-rank randomized SVD also failed ({described}): {message}."
            ));
        }
        Err(error) => return Err(error),
    }

    let tried: Vec<&str> = iter::once("linalg.svd")
        .chain(fallbacks.iter().map(|step| step.name()))
        .collect();
    Err(Error::LinAlg(format!(
        "SVD failed to converge and no fallback succeeded ({described}). Tried: {}.",
        tried.join(", ")
    )))
}

/// A matrix as the reports of the fallback ladder name it.
fn describe_matrix(matrix: &Dense, sector: &Charge) -> String {
    format!(
        "sector {sector}, shape {}, dtype torch.{}, device {}",
        tuple_repr(&matrix.size()),
        kind_name(matrix.kind()),
        device_repr(matrix.device())
    )
}

/// A device as `str` of a `torch.device` of a tensor shows it.
fn device_repr(device: Device) -> String {
    match device {
        Device::Cpu => "cpu".to_owned(),
        Device::Cuda(index) => format!("cuda:{index}"),
        Device::Mps => "mps:0".to_owned(),
        Device::Vulkan => "vulkan".to_owned(),
    }
}

/// The bond of a decomposition, against the direction of `left`, of the
/// given rank for each charge, sorted by the text of the charges.
fn bond_index<'c>(
    left: &Index,
    ranks: impl IntoIterator<Item = (&'c Charge, usize)>,
) -> Result<Index> {
    let mut sectors: Vec<(String, Sector)> = ranks
        .into_iter()
        .map(|(charge, rank)| (charge.to_string(), Sector::from_parts(charge.clone(), rank)))
        .collect();
    sectors.sort_by(|a, b| a.0.cmp(&b.0));
    Index::new(
        left.direction().reverse(),
        left.group().clone(),
        sectors.into_iter().map(|(_, sector)| sector).collect(),
    )
}

/// The left factor of a decomposition, of the left index of `tensor` and
/// the bond, from the block of each charge.
///
/// A generic block gains a trailing component axis, with a bridge of weight
/// `sqrt(irrep_dim)` of its charge, of `kind`, on the device of `tensor`.
fn left_factor(
    tensor: &Tensor,
    left_axis: usize,
    bond: &Index,
    blocks: Vec<(Charge, Dense)>,
    kind: Kind,
    tag: &str,
) -> Result<Tensor> {
    let left = &tensor.indices()[left_axis];
    let group = left.group();
    let directions = [left.direction(), bond.direction()];
    let device = tensor.device().unwrap_or(Device::Cpu);
    let mut data = Blocks::new();
    let mut intw = (!group.is_abelian()).then(Intertwiners::new);
    for (charge, block) in blocks {
        let key = pair_key(&charge);
        let block = match &mut intw {
            Some(intw) => {
                let bridge = weighted_bridge(group, &key, &directions, &charge, kind, device)?;
                intw.insert(key.clone(), bridge);
                block.f_unsqueeze(-1)?
            }
            None => block,
        };
        data.insert(key, block);
    }
    Ok(Tensor::assemble(
        vec![left.clone(), bond.clone()],
        vec![tensor.itags()[left_axis].clone(), tag.to_owned()],
        data,
        intw,
        kind,
        DEFAULT_LABEL.to_owned(),
    ))
}

/// The dtype of the singular values of a tensor of `kind`: its real dtype,
/// widened to `float64` from any but `float32`.
pub(crate) fn singular_kind(kind: Kind) -> Result<Kind> {
    match real_kind_for(kind) {
        Kind::Float => Ok(Kind::Float),
        real => promote_kinds(real, Kind::Double),
    }
}

/// The multiplicity of a sector in the full space, the irrep dimension of
/// its charge, as the float the prototype weights it by.
fn multiplicity(group: &SymmetryGroup, charge: &Charge) -> Result<f64> {
    #[allow(
        clippy::cast_precision_loss,
        reason = "irrep dimensions are far below 2^53, as Python's float() takes them"
    )]
    Ok(group.irrep_dim(charge)? as f64)
}

/// The sum of the squares of a vector, in its dtype, as a float.
fn squared_sum(values: &Dense) -> Result<f64> {
    Ok(values
        .f_pow_tensor_scalar(2_i64)?
        .f_sum(None::<Kind>)?
        .f_double_value(&[])?)
}

/// The entries of a real vector as floats.
///
/// The vector is widened on the CPU, since MPS holds no `float64`.
fn entries(values: &Dense) -> Result<Vec<f64>> {
    Ok(Vec::<f64>::try_from(
        values
            .f_to_device(Device::Cpu)?
            .f_to_kind(Kind::Double)?
            .f_contiguous()?,
    )?)
}

/// The positions of a vector as an index tensor on `device`.
fn positions(kept: &[usize], device: Device) -> Result<Dense> {
    let kept: Vec<i64> = kept.iter().map(|&i| dim(i)).collect::<Result<_>>()?;
    Ok(Dense::from_slice(&kept).f_to_device(device)?)
}

/// The extent of `tensor` along `axis`.
fn rank_of(tensor: &Dense, axis: usize) -> Result<usize> {
    let extent = tensor.size()[axis];
    usize::try_from(extent)
        .map_err(|_| Error::Runtime(format!("internal error: a negative extent {extent}")))
}

/// The key of a block between a charge and itself.
fn pair_key(charge: &Charge) -> BlockKey {
    Box::new([charge.clone(), charge.clone()])
}
