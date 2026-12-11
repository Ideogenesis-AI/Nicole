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

//! The block structure that the indices of a tensor induce.
//!
//! Mirrors `nicole.proto.blocks`. The prototype gathers these routines as the
//! static methods of `BlockSchema`; here they are the functions of the module,
//! and the PyO3 layer gathers them back into that class. They fall in three
//! groups:
//!
//! - **Keys and shapes**: [`iter_admissible_keys`], [`shape_for_key`], and
//!   [`validate_blocks`] relate block keys, one charge per index, to the dense
//!   shapes of the blocks.
//! - **Charge conservation**: [`charge_totals`], [`charge_avail`], and
//!   [`charges_conserved`] fuse the charges of a key, each index contributing
//!   its charge when it is outgoing and the dual when it is incoming.
//! - **Generic blocks**: [`bridge_collinear`], [`block_add`], and
//!   [`block_compress`] combine and reduce blocks of reduced data with their
//!   intertwiners, the trailing axis of the data running over the components
//!   of the [`Bridge`].

use std::collections::{HashMap, HashSet};
use std::fmt::Display;

use tch::{Kind, Tensor};

use crate::bridge::{Bridge, deep_copy, size_repr};
use crate::index::Index;
use crate::symmetry::SymmetryGroup;
use crate::typing::{Charge, Direction, is_complex};
use crate::{Error, Result};

/// The key of a block, one charge per index of its tensor.
pub type BlockKey = Box<[Charge]>;

/// The relative tolerance by which [`bridge_collinear`] compares weights,
/// the default of the prototype's `bridge_collinear` and `block_add`.
pub const DEFAULT_RTOL: f64 = 1e-12;

/// The absolute tolerance by which [`bridge_collinear`] compares weights,
/// the default of the prototype's `bridge_collinear` and `block_add`.
pub const DEFAULT_ATOL: f64 = 1e-15;

/// Every key the indices admit, the Cartesian product of their charges.
///
/// Keys come in the order of `itertools.product`: the charges of the last
/// index vary fastest. No indices admit the empty key alone, and an index
/// without sectors admits no key.
#[must_use]
pub fn iter_admissible_keys(indices: &[&Index]) -> AdmissibleKeys {
    let charges: Vec<Vec<Charge>> = indices
        .iter()
        .map(|index| {
            index
                .sectors()
                .iter()
                .map(|sector| sector.charge().clone())
                .collect()
        })
        .collect();
    let next = charges
        .iter()
        .all(|charges| !charges.is_empty())
        .then(|| vec![0; charges.len()]);
    AdmissibleKeys { charges, next }
}

/// Iterator over the keys a set of indices admits, made by
/// [`iter_admissible_keys`].
///
/// It holds the charges of the indices, as `itertools.product` does, and
/// borrows nothing.
#[derive(Debug, Clone)]
pub struct AdmissibleKeys {
    charges: Vec<Vec<Charge>>,
    /// The position of the next key in each index, or `None` once every key
    /// has been produced.
    next: Option<Vec<usize>>,
}

impl Iterator for AdmissibleKeys {
    type Item = BlockKey;

    fn next(&mut self) -> Option<BlockKey> {
        let positions = self.next.as_mut()?;
        let key = positions
            .iter()
            .zip(&self.charges)
            .map(|(&position, charges)| charges[position].clone())
            .collect();

        // Advance like an odometer, the last index first.
        let mut exhausted = true;
        for (position, charges) in positions.iter_mut().zip(&self.charges).rev() {
            *position += 1;
            if *position < charges.len() {
                exhausted = false;
                break;
            }
            *position = 0;
        }
        if exhausted {
            self.next = None;
        }
        Some(key)
    }
}

/// The dense shape of the block with `key`, one sector dimension per index,
/// followed by `num_components` when given.
///
/// # Errors
///
/// [`Error::Value`] when the key and the indices differ in length or
/// `num_components` is below one, and [`Error::Key`] for a charge the index
/// at its position does not carry.
pub fn shape_for_key(
    indices: &[&Index],
    key: &[Charge],
    num_components: Option<i64>,
) -> Result<Vec<usize>> {
    check_key_length(key.len(), indices.len())?;
    let mut shape = indices
        .iter()
        .zip(key)
        .enumerate()
        .map(|(i, (index, charge))| {
            index.sector_dim(charge).ok_or_else(|| {
                Error::Key(format!(
                    "Charge {charge} not present in index at position {i}"
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if let Some(num_components) = num_components {
        let Some(num_components) = usize::try_from(num_components).ok().filter(|&n| n >= 1) else {
            return Err(Error::Value(format!(
                "num_components must be at least 1, got {num_components}"
            )));
        };
        shape.push(num_components);
    }
    Ok(shape)
}

/// Check that a key has one charge per index, as [`shape_for_key`] does first.
///
/// # Errors
///
/// [`Error::Value`] when the lengths differ.
pub(crate) fn check_key_length(key_len: usize, num_indices: usize) -> Result<()> {
    if key_len == num_indices {
        return Ok(());
    }
    Err(Error::Value(
        "Key length does not match number of indices".to_owned(),
    ))
}

/// Check that each block has the shape its key gives.
///
/// With intertwiners, there is one per block, and a block carries the
/// components of its bridge along a trailing axis.
///
/// # Errors
///
/// [`Error::Value`] when the keys of the intertwiners are not those of the
/// blocks or a block has the wrong shape, and the errors of [`shape_for_key`]
/// for a key the indices do not admit.
pub fn validate_blocks(
    indices: &[&Index],
    blocks: &[(&[Charge], &Tensor)],
    intw: Option<&[(&[Charge], &Bridge)]>,
) -> Result<()> {
    let bridges: Option<HashMap<&[Charge], &Bridge>> =
        intw.map(|intw| intw.iter().copied().collect());
    if let Some(bridges) = &bridges {
        let block_keys: HashSet<&[Charge]> = blocks.iter().map(|&(key, _)| key).collect();
        if bridges.keys().copied().collect::<HashSet<_>>() != block_keys {
            return Err(Error::Value(
                "Intertwiner (intw) keys must match block keys for non-Abelian groups".to_owned(),
            ));
        }
    }

    for &(key, block) in blocks {
        let shape = block.size();
        let base_shape = shape_for_key(indices, key, None)?;
        match bridges.as_ref().and_then(|bridges| bridges.get(key)) {
            Some(bridge) => {
                let mut expected = base_shape.clone();
                expected.push(bridge.num_components());
                if !same_shape(&shape, &expected) {
                    return Err(Error::Value(format!(
                        "Block {} has shape {}, expected {} (base shape {} + trailing reduced \
                         multiplicity {})",
                        tuple_repr(key),
                        size_repr(&shape),
                        tuple_repr(&expected),
                        tuple_repr(&base_shape),
                        bridge.num_components()
                    )));
                }
            }
            None => {
                if !same_shape(&shape, &base_shape) {
                    return Err(Error::Value(format!(
                        "Block {} has shape {}, expected {}",
                        tuple_repr(key),
                        size_repr(&shape),
                        tuple_repr(&base_shape)
                    )));
                }
            }
        }
    }
    Ok(())
}

/// The total charge of the block with `key`, the unique outcome of fusing
/// what each index contributes.
///
/// The indices share the group of the first, and the key has one charge per
/// index.
///
/// # Errors
///
/// [`Error::Value`] for no indices or a key of another length, and the
/// errors of the group's `fuse_unique`, among them [`Error::Type`] for a
/// group that is not Abelian.
pub fn charge_totals(indices: &[&Index], key: &[Charge]) -> Result<Charge> {
    let (group, contributions) = contributions(indices, key)?;
    group.fuse_unique(&contributions)
}

/// Every total charge the block with `key` can reach, the outcomes of fusing
/// what each index contributes along any fusion tree.
///
/// An Abelian group has exactly one, the outcome of [`charge_totals`].
///
/// # Errors
///
/// [`Error::Value`] for no indices or a key of another length, and the
/// errors of the group's `fuse_channels`.
pub fn charge_avail(indices: &[&Index], key: &[Charge]) -> Result<Vec<Charge>> {
    let (group, contributions) = contributions(indices, key)?;
    group.fuse_channels(&contributions)
}

/// Whether the block with `key` conserves charge: its unique total is
/// neutral for an Abelian group, or one of its totals is for any other.
///
/// No indices conserve charge.
///
/// # Errors
///
/// The errors of [`charge_totals`] or [`charge_avail`].
pub fn charges_conserved(indices: &[&Index], key: &[Charge]) -> Result<bool> {
    let Some(first) = indices.first() else {
        return Ok(true);
    };
    let group = first.group();
    let neutral = group.neutral();
    if group.is_abelian() {
        return group.equal(&charge_totals(indices, key)?, &neutral);
    }
    for charge in charge_avail(indices, key)? {
        if group.equal(&charge, &neutral)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The group of the first index, and the charge each index contributes to a
/// fusion: its charge when it is outgoing, the dual when it is incoming.
fn contributions<'a>(
    indices: &[&'a Index],
    key: &[Charge],
) -> Result<(&'a SymmetryGroup, Vec<Charge>)> {
    let Some(first) = indices.first() else {
        return Err(Error::Value(
            "Cannot compute charge totals for empty indices".to_owned(),
        ));
    };
    check_key_length(key.len(), indices.len())?;
    let group = first.group();
    let contributions = indices
        .iter()
        .zip(key)
        .map(|(index, charge)| match index.direction() {
            Direction::Out => Ok(charge.clone()),
            Direction::In => group.dual(charge),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((group, contributions))
}

/// The factor between two collinear weight matrices, real or complex as the
/// weights are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scale {
    /// A real factor, a Python `float`.
    Real(f64),
    /// A complex factor, a Python `complex`.
    Complex {
        /// The real part.
        re: f64,
        /// The imaginary part.
        im: f64,
    },
}

/// Whether two bridges can be added without concatenating their components,
/// and the factor `α` with `weights_b ≈ α · weights_a` when they can.
///
/// Two cases qualify: weights of one shape that agree within the tolerances,
/// as `torch.allclose` tests them, with `α = 1`; and single-component weights
/// whose squared cosine similarity is one within the tolerances. Complex
/// weights use the conjugating inner product, so weights that differ by a
/// pure phase are collinear. Two weight vectors of norm below `atol` are
/// collinear with `α = 1`, and one is collinear with nothing. The factor is
/// `1` when the bridges do not qualify.
///
/// # Errors
///
/// [`Error::Runtime`] when libtorch cannot compare the weights, as for
/// weights of different dtypes.
pub fn bridge_collinear(
    bridge_a: &Bridge,
    bridge_b: &Bridge,
    rtol: f64,
    atol: f64,
) -> Result<(bool, Scale)> {
    let unit = Scale::Real(1.0);
    let (weights_a, weights_b) = (bridge_a.weights(), bridge_b.weights());
    if weights_a.size() == weights_b.size() && weights_a.f_allclose(weights_b, rtol, atol, false)? {
        return Ok((true, unit));
    }
    if bridge_a.num_components() != 1 || bridge_b.num_components() != 1 {
        return Ok((false, unit));
    }

    let flat_a = weights_a.f_flatten(0, -1)?;
    let flat_b = weights_b.f_flatten(0, -1)?;
    // The norm of a vector is the norm of its moduli. Taking the moduli first
    // keeps complex weights working on MPS, which has no complex norm kernel.
    let complex = is_complex(weights_a.kind());
    let norm = |flat: &Tensor| -> Result<Tensor> {
        let moduli = if complex {
            flat.f_abs()?
        } else {
            flat.shallow_clone()
        };
        Ok(moduli.f_linalg_norm(2.0, None::<i64>, false, None)?)
    };
    let (norm_a, norm_b) = (norm(&flat_a)?, norm(&flat_b)?);

    let small_a = truth(&norm_a.f_lt(atol)?)?;
    let small_b = truth(&norm_b.f_lt(atol)?)?;
    if small_a || small_b {
        return Ok((small_a && small_b, unit));
    }

    let (dot, self_dot) = if complex {
        (flat_a.f_vdot(&flat_b)?, flat_a.f_vdot(&flat_a)?)
    } else {
        (flat_a.f_dot(&flat_b)?, flat_a.f_dot(&flat_a)?)
    };
    let overlap = if complex {
        dot.f_abs()?
    } else {
        dot.shallow_clone()
    };
    let cos_theta_sq = overlap
        .f_div(&norm_a.f_mul(&norm_b)?)?
        .f_pow_tensor_scalar(2)?;
    let one = Tensor::f_ones([], (cos_theta_sq.kind(), cos_theta_sq.device()))?;
    if !cos_theta_sq.f_allclose(&one, rtol, atol, false)? {
        return Ok((false, unit));
    }
    Ok((true, item(&dot.f_div(&self_dot)?)?))
}

/// The sum of two blocks of reduced data with their bridges; either may be
/// absent, but not both.
///
/// A lone block is copied, with its bridge. Two blocks with collinear
/// weights, as [`bridge_collinear`] decides, add as `data_a + α · data_b`
/// under a copy of `bridge_a`. Any other two are concatenated along the
/// trailing component axis, under a bridge of the concatenated weights. Pass
/// the negated `data_b` to subtract.
///
/// # Errors
///
/// [`Error::Value`] when both blocks are absent, the errors of
/// [`bridge_collinear`], and [`Error::Runtime`] when libtorch cannot combine
/// the blocks.
pub fn block_add(
    a: Option<(&Tensor, &Bridge)>,
    b: Option<(&Tensor, &Bridge)>,
    rtol: f64,
    atol: f64,
) -> Result<(Tensor, Bridge)> {
    let ((data_a, bridge_a), (data_b, bridge_b)) = match (a, b) {
        (None, None) => {
            return Err(Error::Value(
                "At least one data block must be provided".to_owned(),
            ));
        }
        (None, Some((data, bridge))) | (Some((data, bridge)), None) => {
            return Ok((deep_copy(data)?, bridge.deep_clone()?));
        }
        (Some(a), Some(b)) => (a, b),
    };

    let (compatible, scale) = bridge_collinear(bridge_a, bridge_b, rtol, atol)?;
    if compatible {
        let scaled = match scale {
            Scale::Real(factor) => data_b.f_mul_scalar(factor)?,
            Scale::Complex { re, im } => {
                // libtorch has no complex scalar, so the factor is a 0-dim
                // tensor of the dtype a Python `complex` promotes `data_b` to.
                let factor = Tensor::f_from_slice(&[re, im])?
                    .f_view_as_complex()?
                    .f_to_kind(promoted_by_complex(data_b.kind()))?;
                data_b.f_mul(&factor)?
            }
        };
        return Ok((data_a.f_add(&scaled)?, bridge_a.deep_clone()?));
    }
    let data = Tensor::f_cat(&[data_a, data_b], -1)?;
    let weights = Tensor::f_cat(&[bridge_a.weights(), bridge_b.weights()], 0)?;
    Ok((data, Bridge::new(bridge_a.cgspec().clone(), weights)?))
}

/// A block with the linearly dependent components of its bridge removed, or
/// `None` when there are none to remove.
///
/// A thin SVD `W = U·diag(S)·Vh` of the weights keeps the `k` singular
/// vectors whose singular values reach `cutoff`, at least one, and moves
/// `U[:, :k]·diag(S[:k])` into the data, which preserves the block:
/// `R·W ≈ (R·U[:, :k]·diag(S[:k]))·Vh[:k, :]`. A bridge of one component
/// skips the SVD, and one whose singular values all reach `cutoff` keeps its
/// components; the prototype returns its arguments unchanged in both cases,
/// which `None` stands for.
///
/// # Errors
///
/// [`Error::Runtime`] when libtorch cannot decompose the weights or
/// transform the data, and the errors of [`Bridge::new`].
pub fn block_compress(
    data: &Tensor,
    bridge: &Bridge,
    cutoff: f64,
) -> Result<Option<(Tensor, Bridge)>> {
    let num_components = bridge.num_components();
    if num_components < 2 {
        return Ok(None);
    }
    // tch passes `linalg_svd` a driver, which libtorch refuses off CUDA. `svd`
    // runs the same kernel as `linalg_svd` and returns `V = Vh.mH`, so `V.mH`
    // is the very `Vh` the prototype gets.
    let (u, s, v) = bridge.weights().f_svd(true, true)?;
    let vh = v.f_mh()?;

    let kept = s.f_ge(cutoff)?.f_sum(None::<Kind>)?.f_int64_value(&[])?;
    let k = usize::try_from(kept).unwrap_or(0).max(1);
    if k >= num_components {
        return Ok(None);
    }

    let k = i64::try_from(k).map_err(|_| {
        Error::Overflow("number of components exceeds the range of a tensor size".to_owned())
    })?;
    let flat = data.f_flatten(0, -2)?;
    let absorbed = u.f_narrow(1, 0, k)?.f_mul(&s.f_narrow(0, 0, k)?)?;
    let mut shape = data.size();
    shape.pop();
    shape.push(k);
    let new_data = flat.f_matmul(&absorbed)?.f_reshape(shape)?;
    let new_bridge = Bridge::new(bridge.cgspec().clone(), vh.f_narrow(0, 0, k)?)?;
    Ok(Some((new_data, new_bridge)))
}

/// The dtype of a tensor of `kind` multiplied by a Python `complex`: its own
/// when complex, the complex dtype of its precision when floating, and
/// `complex64` otherwise.
const fn promoted_by_complex(kind: Kind) -> Kind {
    match kind {
        Kind::ComplexHalf | Kind::Half => Kind::ComplexHalf,
        Kind::ComplexDouble | Kind::Double => Kind::ComplexDouble,
        _ => Kind::ComplexFloat,
    }
}

/// The truth of a one-element boolean tensor.
fn truth(tensor: &Tensor) -> Result<bool> {
    Ok(tensor.f_int64_value(&[])? != 0)
}

/// The value of a one-element tensor, as `Tensor.item` gives it.
fn item(tensor: &Tensor) -> Result<Scale> {
    if is_complex(tensor.kind()) {
        // The parts are read apart, which a lazily conjugated tensor allows
        // and `view_as_real` does not.
        return Ok(Scale::Complex {
            re: tensor.f_real()?.f_double_value(&[])?,
            im: tensor.f_imag()?.f_double_value(&[])?,
        });
    }
    Ok(Scale::Real(tensor.f_double_value(&[])?))
}

/// Whether a tensor shape equals a shape of sizes.
fn same_shape(shape: &[i64], sizes: &[usize]) -> bool {
    shape.len() == sizes.len()
        && shape
            .iter()
            .zip(sizes)
            .all(|(&dim, &size)| usize::try_from(dim).ok() == Some(size))
}

/// A tuple as Python shows it, such as `(1, 2)`, `(1,)`, or `()`.
pub(crate) fn tuple_repr<T: Display>(items: &[T]) -> String {
    let entries: Vec<String> = items.iter().map(ToString::to_string).collect();
    match entries.as_slice() {
        [single] => format!("({single},)"),
        _ => format!("({})", entries.join(", ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symmetry::{SU2Group, U1Group};
    use crate::typing::Sector;
    use Direction::{In, Out};
    use tch::Device;

    fn index(direction: Direction, group: SymmetryGroup, sectors: &[(i64, i64)]) -> Index {
        let sectors = sectors
            .iter()
            .map(|&(charge, dim)| Sector::new(Charge::Int(charge), dim).unwrap())
            .collect();
        Index::new(direction, group, sectors).unwrap()
    }

    fn u1(direction: Direction, sectors: &[(i64, i64)]) -> Index {
        index(direction, U1Group.into(), sectors)
    }

    fn su2(direction: Direction, sectors: &[(i64, i64)]) -> Index {
        index(direction, SU2Group.into(), sectors)
    }

    fn key(charges: &[i64]) -> BlockKey {
        charges.iter().map(|&charge| Charge::Int(charge)).collect()
    }

    fn matrix(rows: &[&[f64]]) -> Tensor {
        let width = i64::try_from(rows[0].len()).unwrap();
        let values: Vec<f64> = rows.iter().flat_map(|row| row.iter().copied()).collect();
        Tensor::from_slice(&values).view([-1, width])
    }

    /// A bridge over four spin-1/2 edges, an OM space of dimension 2.
    fn bridge(weights: &[&[f64]]) -> Bridge {
        let directions = [In, In, In, Out];
        let spec = Bridge::from_block(
            &SU2Group.into(),
            &key(&[1, 1, 1, 1]),
            &directions,
            None,
            Kind::Double,
            Device::Cpu,
        )
        .unwrap()
        .cgspec()
        .clone();
        Bridge::new(spec, matrix(weights)).unwrap()
    }

    fn zeros(shape: &[i64]) -> Tensor {
        Tensor::zeros(shape, (Kind::Double, Device::Cpu))
    }

    // Keys and shapes

    #[test]
    fn admissible_keys_vary_the_last_index_fastest() {
        let a = u1(Out, &[(0, 1), (1, 2)]);
        let b = u1(In, &[(-1, 1), (0, 1), (2, 3)]);
        let keys: Vec<BlockKey> = iter_admissible_keys(&[&a, &b]).collect();
        let expected: Vec<BlockKey> = [[0, -1], [0, 0], [0, 2], [1, -1], [1, 0], [1, 2]]
            .iter()
            .map(|charges| key(charges))
            .collect();
        assert_eq!(keys, expected);
    }

    #[test]
    fn no_indices_admit_the_empty_key_alone() {
        assert_eq!(
            iter_admissible_keys(&[]).collect::<Vec<_>>(),
            vec![key(&[])]
        );
    }

    #[test]
    fn an_index_without_sectors_admits_no_key() {
        let a = u1(Out, &[(0, 1)]);
        let empty = u1(In, &[]);
        assert_eq!(iter_admissible_keys(&[&a, &empty]).count(), 0);
    }

    #[test]
    fn shape_for_key_reads_the_sector_dimensions() {
        let a = u1(Out, &[(0, 2), (1, 3)]);
        let b = u1(In, &[(1, 4)]);
        assert_eq!(
            shape_for_key(&[&a, &b], &key(&[1, 1]), None),
            Ok(vec![3, 4])
        );
        assert_eq!(
            shape_for_key(&[&a, &b], &key(&[0, 1]), Some(5)),
            Ok(vec![2, 4, 5])
        );
        assert_eq!(shape_for_key(&[], &key(&[]), None), Ok(vec![]));
    }

    #[test]
    fn shape_for_key_refuses_a_key_of_the_wrong_length() {
        let a = u1(Out, &[(0, 2)]);
        assert_eq!(
            shape_for_key(&[&a], &key(&[0, 0]), None),
            Err(Error::Value(
                "Key length does not match number of indices".to_owned()
            ))
        );
    }

    #[test]
    fn shape_for_key_refuses_a_charge_the_index_lacks() {
        let a = u1(Out, &[(0, 2)]);
        let b = u1(In, &[(1, 4)]);
        assert_eq!(
            shape_for_key(&[&a, &b], &key(&[0, 2]), None),
            Err(Error::Key(
                "Charge 2 not present in index at position 1".to_owned()
            ))
        );
    }

    #[test]
    fn shape_for_key_refuses_fewer_than_one_component() {
        let a = u1(Out, &[(0, 2)]);
        for n in [0, -3] {
            assert_eq!(
                shape_for_key(&[&a], &key(&[0]), Some(n)),
                Err(Error::Value(format!(
                    "num_components must be at least 1, got {n}"
                )))
            );
        }
    }

    #[test]
    fn validate_blocks_accepts_blocks_of_the_shapes_of_their_keys() {
        let a = u1(Out, &[(0, 2), (1, 3)]);
        let (k0, k1) = (key(&[0]), key(&[1]));
        let (b0, b1) = (zeros(&[2]), zeros(&[3]));
        assert_eq!(
            validate_blocks(&[&a], &[(&k0, &b0), (&k1, &b1)], None),
            Ok(())
        );
        assert_eq!(validate_blocks(&[&a], &[], None), Ok(()));
    }

    #[test]
    fn validate_blocks_reports_the_first_block_of_the_wrong_shape() {
        let a = u1(Out, &[(0, 2)]);
        let b = u1(In, &[(0, 1)]);
        let k = key(&[0, 0]);
        let block = zeros(&[2, 3]);
        assert_eq!(
            validate_blocks(&[&a, &b], &[(&k, &block)], None),
            Err(Error::Value(
                "Block (0, 0) has shape torch.Size([2, 3]), expected (2, 1)".to_owned()
            ))
        );
        let single = key(&[0]);
        assert_eq!(
            validate_blocks(&[&a], &[(&single, &zeros(&[]))], None),
            Err(Error::Value(
                "Block (0,) has shape torch.Size([]), expected (2,)".to_owned()
            ))
        );
    }

    #[test]
    fn validate_blocks_requires_one_bridge_per_block() {
        let a = su2(Out, &[(1, 1)]);
        let (k1, k3) = (key(&[1]), key(&[3]));
        let block = zeros(&[1, 1]);
        let bridge = bridge(&[&[1.0, 0.0]]);
        assert_eq!(
            validate_blocks(&[&a], &[(&k1, &block)], Some(&[(&k3, &bridge)])),
            Err(Error::Value(
                "Intertwiner (intw) keys must match block keys for non-Abelian groups".to_owned()
            ))
        );
    }

    #[test]
    fn validate_blocks_expects_a_trailing_axis_of_components() {
        let a = su2(Out, &[(1, 2)]);
        let k = key(&[1]);
        let bridge = bridge(&[&[1.0, 0.0], &[0.0, 1.0]]);
        let good = zeros(&[2, 2]);
        assert_eq!(
            validate_blocks(&[&a], &[(&k, &good)], Some(&[(&k, &bridge)])),
            Ok(())
        );
        let bad = zeros(&[2]);
        assert_eq!(
            validate_blocks(&[&a], &[(&k, &bad)], Some(&[(&k, &bridge)])),
            Err(Error::Value(
                "Block (1,) has shape torch.Size([2]), expected (2, 2) (base shape (2,) + \
                 trailing reduced multiplicity 2)"
                    .to_owned()
            ))
        );
    }

    // Charge conservation

    #[test]
    fn outgoing_indices_contribute_their_charge_and_incoming_ones_the_dual() {
        let a = u1(Out, &[(2, 1)]);
        let b = u1(In, &[(5, 1)]);
        assert_eq!(charge_totals(&[&a, &b], &key(&[2, 5])), Ok(Charge::Int(-3)));
    }

    #[test]
    fn charge_totals_needs_one_charge_per_index() {
        let a = u1(Out, &[(2, 1)]);
        let expected = Error::Value("Key length does not match number of indices".to_owned());
        assert_eq!(charge_totals(&[&a], &key(&[2, 7])), Err(expected.clone()));
        assert_eq!(charge_avail(&[&a, &a], &key(&[2])), Err(expected.clone()));
        assert_eq!(charges_conserved(&[&a, &a], &key(&[2])), Err(expected));
    }

    #[test]
    fn charge_totals_and_avail_need_indices() {
        let expected = Error::Value("Cannot compute charge totals for empty indices".to_owned());
        assert_eq!(charge_totals(&[], &key(&[])), Err(expected.clone()));
        assert_eq!(charge_avail(&[], &key(&[])), Err(expected));
    }

    #[test]
    fn charge_totals_needs_an_abelian_group() {
        let a = su2(Out, &[(1, 1)]);
        assert!(matches!(
            charge_totals(&[&a], &key(&[1])),
            Err(Error::Type(_))
        ));
    }

    #[test]
    fn charge_avail_of_an_abelian_group_is_its_total() {
        let a = u1(Out, &[(2, 1)]);
        let b = u1(In, &[(5, 1)]);
        assert_eq!(
            charge_avail(&[&a, &b], &key(&[2, 5])),
            Ok(vec![Charge::Int(-3)])
        );
    }

    #[test]
    fn charge_avail_lists_every_channel() {
        let a = su2(Out, &[(1, 1)]);
        let b = su2(In, &[(1, 1)]);
        assert_eq!(
            charge_avail(&[&a, &b], &key(&[1, 1])),
            Ok(vec![Charge::Int(0), Charge::Int(2)])
        );
    }

    #[test]
    fn charges_conserved_asks_for_a_neutral_total() {
        let a = u1(Out, &[(2, 1), (1, 1)]);
        let b = u1(In, &[(2, 1)]);
        assert_eq!(charges_conserved(&[&a, &b], &key(&[2, 2])), Ok(true));
        assert_eq!(charges_conserved(&[&a, &b], &key(&[1, 2])), Ok(false));

        let s = su2(Out, &[(1, 1), (2, 1)]);
        let t = su2(In, &[(1, 1)]);
        assert_eq!(charges_conserved(&[&s, &t], &key(&[1, 1])), Ok(true));
        assert_eq!(charges_conserved(&[&s, &t], &key(&[2, 1])), Ok(false));
        assert_eq!(charges_conserved(&[], &key(&[])), Ok(true));
    }

    // Collinearity

    #[test]
    fn weights_that_agree_are_collinear_with_factor_one() {
        let a = bridge(&[&[1.0, 2.0], &[3.0, 4.0]]);
        let b = bridge(&[&[1.0, 2.0], &[3.0, 4.0 + 1e-15]]);
        assert_eq!(
            bridge_collinear(&a, &b, 1e-12, 1e-15),
            Ok((true, Scale::Real(1.0)))
        );
    }

    #[test]
    fn parallel_single_components_are_collinear_with_their_ratio() {
        let a = bridge(&[&[1.0, 2.0]]);
        let b = bridge(&[&[-3.0, -6.0]]);
        assert_eq!(
            bridge_collinear(&a, &b, 1e-12, 1e-15),
            Ok((true, Scale::Real(-3.0)))
        );
    }

    #[test]
    fn weights_in_other_directions_are_not_collinear() {
        let unit = Scale::Real(1.0);
        let a = bridge(&[&[1.0, 0.0]]);
        let b = bridge(&[&[1.0, 1.0]]);
        assert_eq!(bridge_collinear(&a, &b, 1e-12, 1e-15), Ok((false, unit)));
        let two = bridge(&[&[1.0, 0.0], &[0.0, 2.0]]);
        let other = bridge(&[&[1.0, 0.0], &[0.0, 3.0]]);
        assert_eq!(
            bridge_collinear(&two, &other, 1e-12, 1e-15),
            Ok((false, unit))
        );
        assert_eq!(bridge_collinear(&a, &two, 1e-12, 1e-15), Ok((false, unit)));
    }

    #[test]
    fn zero_weights_are_collinear_with_zero_weights_only() {
        let unit = Scale::Real(1.0);
        // Too far apart for `allclose`, but both of norm below `atol`.
        let tiny = bridge(&[&[6e-16, 0.0]]);
        let opposite = bridge(&[&[-6e-16, 0.0]]);
        assert_eq!(
            bridge_collinear(&tiny, &opposite, 0.0, 1e-15),
            Ok((true, unit))
        );
        let zero = bridge(&[&[0.0, 0.0]]);
        let one = bridge(&[&[1.0, 0.0]]);
        assert_eq!(
            bridge_collinear(&zero, &one, 1e-12, 1e-15),
            Ok((false, unit))
        );
        assert_eq!(
            bridge_collinear(&one, &zero, 1e-12, 1e-15),
            Ok((false, unit))
        );
    }

    #[test]
    fn complex_weights_that_differ_by_a_phase_are_collinear() {
        let a = bridge(&[&[1.0, 2.0]])
            .to(Device::Cpu, Kind::ComplexDouble)
            .unwrap();
        let i = Tensor::from_slice(&[0.0, 1.0]).view_as_complex();
        let rotated = Bridge::new(a.cgspec().clone(), a.weights() * &i).unwrap();
        let (collinear, scale) = bridge_collinear(&a, &rotated, 1e-12, 1e-15).unwrap();
        assert!(collinear);
        let Scale::Complex { re, im } = scale else {
            panic!("expected a complex factor, got {scale:?}");
        };
        assert!(re.abs() < 1e-15 && (im - 1.0).abs() < 1e-15, "{re} {im}");
    }

    // Addition

    #[test]
    fn block_add_needs_a_block() {
        assert_eq!(
            block_add(None, None, 1e-12, 1e-15).unwrap_err(),
            Error::Value("At least one data block must be provided".to_owned())
        );
    }

    #[test]
    fn a_lone_block_is_copied() {
        let data = matrix(&[&[1.0], &[2.0]]);
        let bridge = bridge(&[&[1.0, 0.0]]);
        for (a, b) in [
            (Some((&data, &bridge)), None),
            (None, Some((&data, &bridge))),
        ] {
            let (sum, summed) = block_add(a, b, 1e-12, 1e-15).unwrap();
            assert!(sum.equal(&data));
            assert_ne!(sum.data_ptr(), data.data_ptr());
            assert!(summed.equal(&bridge).unwrap());
            assert_ne!(summed.weights().data_ptr(), bridge.weights().data_ptr());
        }
    }

    #[test]
    fn collinear_blocks_add_under_the_first_bridge() {
        let (data_a, data_b) = (matrix(&[&[1.0], &[2.0]]), matrix(&[&[10.0], &[20.0]]));
        let (bridge_a, bridge_b) = (bridge(&[&[1.0, 1.0]]), bridge(&[&[2.0, 2.0]]));
        let (sum, summed) = block_add(
            Some((&data_a, &bridge_a)),
            Some((&data_b, &bridge_b)),
            1e-12,
            1e-15,
        )
        .unwrap();
        assert!(sum.equal(&matrix(&[&[21.0], &[42.0]])));
        assert!(summed.equal(&bridge_a).unwrap());
    }

    #[test]
    fn complex_factors_scale_in_the_dtype_a_python_complex_gives() {
        let to_complex = |bridge: Bridge| bridge.to(Device::Cpu, Kind::ComplexFloat).unwrap();
        let bridge_a = to_complex(bridge(&[&[1.0, 1.0]]));
        let i = Tensor::from_slice(&[0.0_f32, 1.0]).view_as_complex();
        let bridge_b = Bridge::new(bridge_a.cgspec().clone(), bridge_a.weights() * &i).unwrap();
        let data = Tensor::from_slice(&[1.0_f32, 2.0]).view([2, 1]);
        let (sum, _) = block_add(
            Some((&data, &bridge_a)),
            Some((&data, &bridge_b)),
            1e-6,
            1e-7,
        )
        .unwrap();
        assert_eq!(sum.kind(), Kind::ComplexFloat);
        let expected = Tensor::from_slice(&[1.0_f32, 1.0, 2.0, 2.0])
            .view([2, 1, 2])
            .view_as_complex();
        assert!(sum.allclose(&expected, 1e-6, 1e-7, false));
    }

    #[test]
    fn other_blocks_concatenate_their_components() {
        let (data_a, data_b) = (matrix(&[&[1.0], &[2.0]]), matrix(&[&[3.0], &[4.0]]));
        let (bridge_a, bridge_b) = (bridge(&[&[1.0, 0.0]]), bridge(&[&[0.0, 1.0]]));
        let (sum, summed) = block_add(
            Some((&data_a, &bridge_a)),
            Some((&data_b, &bridge_b)),
            1e-12,
            1e-15,
        )
        .unwrap();
        assert!(sum.equal(&matrix(&[&[1.0, 3.0], &[2.0, 4.0]])));
        assert!(summed.weights().equal(&matrix(&[&[1.0, 0.0], &[0.0, 1.0]])));
        assert_eq!(summed.cgspec(), bridge_a.cgspec());
    }

    // Compression

    #[test]
    fn a_single_component_is_left_alone() {
        let data = matrix(&[&[1.0], &[2.0]]);
        assert!(
            block_compress(&data, &bridge(&[&[1.0, 2.0]]), 1e-14)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn independent_components_are_left_alone() {
        let data = matrix(&[&[1.0, 2.0], &[3.0, 4.0]]);
        let bridge = bridge(&[&[1.0, 0.0], &[0.0, 1.0]]);
        assert!(block_compress(&data, &bridge, 1e-14).unwrap().is_none());
    }

    #[test]
    fn dependent_components_are_merged_and_the_block_preserved() {
        // The second component is twice the first, so one survives.
        let data = Tensor::from_slice(&[1.0, -1.0, 0.5, 2.0, 3.0, -0.25]).view([3, 1, 2]);
        let bridge = bridge(&[&[0.6, 0.8], &[1.2, 1.6]]);
        let (new_data, new_bridge) = block_compress(&data, &bridge, 1e-14).unwrap().unwrap();
        assert_eq!(new_data.size(), vec![3, 1, 1]);
        assert_eq!(new_bridge.num_components(), 1);
        let block = |data: &Tensor, bridge: &Bridge| data.flatten(0, -2).matmul(bridge.weights());
        assert!(block(&new_data, &new_bridge).allclose(
            &block(&data, &bridge),
            1e-12,
            1e-12,
            false
        ));
    }

    #[test]
    fn at_least_one_component_survives() {
        let data = matrix(&[&[1.0, 1.0]]);
        let bridge = bridge(&[&[1e-20, 0.0], &[0.0, 1e-20]]);
        let (new_data, new_bridge) = block_compress(&data, &bridge, 1e-14).unwrap().unwrap();
        assert_eq!(new_data.size(), vec![1, 1]);
        assert_eq!(new_bridge.num_components(), 1);
    }

    #[test]
    fn compression_needs_an_axis_besides_the_components() {
        let data = Tensor::from_slice(&[1.0, 2.0]);
        let bridge = bridge(&[&[1.0, 2.0], &[2.0, 4.0]]);
        assert!(matches!(
            block_compress(&data, &bridge, 1e-14),
            Err(Error::Runtime(_))
        ));
    }

    // Helpers

    #[test]
    fn tuples_read_as_in_python() {
        assert_eq!(tuple_repr::<i64>(&[]), "()");
        assert_eq!(tuple_repr(&[3]), "(3,)");
        assert_eq!(
            tuple_repr(&[Charge::from([1, 2]), Charge::Int(0)]),
            "((1, 2), 0)"
        );
    }
}
