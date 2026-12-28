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

//! Intertwiners of SU(2) blocks, expanded in the canonical bases of yuzuha.
//!
//! Mirrors `nicole.proto.symmetry.delegate`. A block of a tensor with an SU(2)
//! symmetry stores reduced data and a [`Bridge`]: a Clebsch-Gordan
//! specification from yuzuha, which fixes the canonical bases of the outer
//! multiplicity (OM) space, and a weight matrix of coefficients in those bases,
//! one row per component.
//!
//! The functions of the module relay the recoupling of yuzuha:
//! [`fs_phase`] gives the Frobenius-Schur phase, [`compute_xsymbol`] the
//! X-symbol of a contraction, and [`compute_rsymbol`] the R-symbol of a
//! permutation of edges. Symbols are read through the persistent caches of
//! yuzuha, the engine's only memo of them. [`serialize`] and [`deserialize`]
//! take a bridge apart into plain values and back.
//!
//! Yuzuha computes in `f64` on the CPU. A symbol becomes a tensor of the
//! device and dtype of the bridge it applies to, converted the way
//! `torch.from_numpy(array).to(device=..., dtype=...)` converts it.
//!
//! Directions agree between the two libraries: `Direction::In` is an incoming
//! edge and `Direction::Out` an outgoing one, and both store spins doubled.

use tch::{Device, Kind, Tensor};
use yuzuha::builders::dualize::{compute_conjugate, fs_phase_for_spin};
use yuzuha::{CGSpec, Contraction, Edge, Spin, fetch_rsymbol, fetch_xsymbol};

use crate::symmetry::{ElementaryGroup, SymmetryGroup};
use crate::typing::{Charge, Direction, normalize_kind_for_device};
use crate::{Error, Result};

/// Storage of an SU(2) intertwiner: a CG specification and its weights.
///
/// The weights form a matrix of shape `(num_components, om_dimension)`, with
/// at least one row, which [`Bridge::new`] enforces. Each row expands one
/// component of the block in the canonical bases the specification fixes.
///
/// A bridge never writes to its weights, so operations that keep them, and
/// [`Clone`], share one tensor between bridges, as the prototype's frozen
/// dataclass does. [`Bridge::deep_clone`] copies them.
#[derive(Debug)]
pub struct Bridge {
    cgspec: CGSpec,
    weights: Tensor,
    num_components: usize,
}

impl Clone for Bridge {
    fn clone(&self) -> Self {
        Self {
            cgspec: self.cgspec.clone(),
            weights: self.weights.shallow_clone(),
            num_components: self.num_components,
        }
    }
}

impl Bridge {
    /// A bridge of `cgspec` with the given weights.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] when the weights are not a matrix, have no rows, or
    /// have a number of columns other than the OM dimension of `cgspec`.
    pub fn new(cgspec: CGSpec, weights: Tensor) -> Result<Self> {
        let shape = weights.size();
        let &[rows, columns] = shape.as_slice() else {
            return Err(Error::Value(format!(
                "weights must be a 2D tensor, got shape {}",
                size_repr(&shape)
            )));
        };
        let num_components = usize::try_from(rows)
            .ok()
            .filter(|&rows| rows >= 1)
            .ok_or_else(|| {
                Error::Value(format!(
                    "weights must have at least 1 component (row), got shape {}",
                    size_repr(&shape)
                ))
            })?;
        let om_dimension = cgspec.om_dimension();
        if usize::try_from(columns).ok() != Some(om_dimension) {
            return Err(Error::Value(format!(
                "weights shape[1] must match OM dimension {om_dimension}, got shape {}",
                size_repr(&shape)
            )));
        }
        Ok(Self {
            cgspec,
            weights,
            num_components,
        })
    }

    /// The CG specification, which fixes the canonical bases of the OM space.
    #[must_use]
    pub const fn cgspec(&self) -> &CGSpec {
        &self.cgspec
    }

    /// The weight matrix, of shape `(num_components, om_dimension)`.
    #[must_use]
    pub const fn weights(&self) -> &Tensor {
        &self.weights
    }

    /// The dimension of the OM space, the number of columns of the weights.
    #[must_use]
    pub fn om_dimension(&self) -> usize {
        self.cgspec.om_dimension()
    }

    /// The number of components, the number of rows of the weights.
    #[must_use]
    pub const fn num_components(&self) -> usize {
        self.num_components
    }

    /// The number of external edges of the CG specification.
    #[must_use]
    pub fn num_external(&self) -> usize {
        self.cgspec.num_external()
    }

    /// The device of the weights.
    #[must_use]
    pub fn device(&self) -> Device {
        self.weights.device()
    }

    /// The dtype of the weights.
    #[must_use]
    pub fn kind(&self) -> Kind {
        self.weights.kind()
    }

    /// Whether two bridges have equal specifications and equal weights, as
    /// `torch.equal` compares them.
    ///
    /// # Errors
    ///
    /// [`Error::Runtime`] when libtorch cannot compare the weights, as for
    /// tensors on different devices.
    pub fn equal(&self, other: &Self) -> Result<bool> {
        Ok(self.cgspec == other.cgspec && self.weights.f_equal(&other.weights)?)
    }

    /// The bridge with its weights on `device` and of dtype `kind`.
    ///
    /// Weights already there are shared, not copied.
    ///
    /// # Errors
    ///
    /// [`Error::Runtime`] when libtorch cannot convert the weights.
    pub fn to(&self, device: Device, kind: Kind) -> Result<Self> {
        if device == self.device() && kind == self.kind() {
            return Ok(self.clone());
        }
        let weights = self.weights.f_to_device_(device, kind, false, false)?;
        Self::new(self.cgspec.clone(), weights)
    }

    /// The bridge with a copy of its weights, the prototype's `clone`.
    ///
    /// # Errors
    ///
    /// [`Error::Runtime`] when libtorch cannot copy the weights.
    pub fn deep_clone(&self) -> Result<Self> {
        Self::new(self.cgspec.clone(), deep_copy(&self.weights)?)
    }

    /// The conjugate bridge: every edge direction flipped, and the weights
    /// scaled by the cumulated Frobenius-Schur phase.
    ///
    /// The weights are not complex-conjugated. They descend from real
    /// Clebsch-Gordan coefficients, symbols, and phases through real-linear
    /// operations, so their values are real whatever their dtype.
    ///
    /// # Errors
    ///
    /// The errors of yuzuha, and [`Error::Runtime`] when libtorch cannot scale
    /// the weights.
    pub fn conj(&self) -> Result<Self> {
        let (phase, cgspec) = compute_conjugate(&self.cgspec)?;
        Self::new(cgspec, self.weights.f_mul_scalar(phase)?)
    }

    /// The cumulated Frobenius-Schur phase of conjugation, `+1.0` or `-1.0`.
    ///
    /// # Errors
    ///
    /// The errors of yuzuha.
    pub fn conj_phase(&self) -> Result<f64> {
        Ok(compute_conjugate(&self.cgspec)?.0)
    }

    /// The bridge with the directions of the edges at `positions` inverted
    /// and the weights shared.
    ///
    /// # Errors
    ///
    /// The errors of yuzuha, among them a position out of range.
    pub fn invert_edges(&self, positions: &[usize]) -> Result<Self> {
        Self::new(
            self.cgspec.with_inverted_axes(positions)?,
            self.weights.shallow_clone(),
        )
    }

    /// The bridge with a neutral (spin-0) edge of `direction` inserted at
    /// `position`.
    ///
    /// The edge is inserted first, where it is a leading edge whatever the
    /// others are, and the R-symbol of the permutation that slides it to
    /// `position` then transforms the weights. Inserting it directly would
    /// demote the terminal edge when `position` is the last slot, which
    /// changes the coupling tree by a phase that the R-symbol accounts for.
    /// The OM dimension is unchanged.
    ///
    /// # Errors
    ///
    /// [`Error::Index`] for a `position` past the last slot, the errors of
    /// yuzuha, and [`Error::Runtime`] when libtorch cannot apply the
    /// R-symbol.
    pub fn insert_edge(&self, position: usize, direction: Direction) -> Result<Self> {
        if position > self.num_external() {
            return Err(Error::Index(format!(
                "cannot insert an edge at position {position} of a bridge with {} edges",
                self.num_external()
            )));
        }
        let mut edges = Vec::with_capacity(self.num_external() + 1);
        edges.push(edge(Spin::new(0)?, direction));
        edges.extend(self.cgspec.edges.iter().cloned());
        let cgspec_at_0 = CGSpec::from_edges(edges)?;
        if position == 0 {
            return Self::new(cgspec_at_0, self.weights.shallow_clone());
        }

        let n = cgspec_at_0.num_external();
        let permutation: Vec<usize> = (1..=position).chain([0]).chain(position + 1..n).collect();
        let rsymbol = fetch_rsymbol(&cgspec_at_0, &permutation)?;
        let r = self.symbol_tensor(rsymbol.data.shape(), rsymbol.data.iter())?;
        Self::new(rsymbol.spec_permuted, self.weights.f_matmul(&r)?)
    }

    /// The bridge with the neutral edge at `position` removed, the inverse of
    /// [`Bridge::insert_edge`].
    ///
    /// # Errors
    ///
    /// [`Error::Index`] for a position out of range, [`Error::Value`] when
    /// the edge there is not spin-0, the errors of yuzuha, and
    /// [`Error::Runtime`] when libtorch cannot apply the R-symbol.
    pub fn remove_edge(&self, position: usize) -> Result<Self> {
        let edges = &self.cgspec.edges;
        let Some(removed) = edges.get(position) else {
            return Err(Error::Index(format!(
                "cannot remove the edge at position {position} of a bridge with {} edges",
                edges.len()
            )));
        };
        if removed.j != Spin::new(0)? {
            return Err(Error::Value(format!(
                "Edge at position {position} is not spin-0 (neutral charge); cannot remove a \
                 non-trivial edge with squeeze."
            )));
        }
        if position == 0 {
            let trimmed = CGSpec::from_edges(edges[1..].to_vec())?;
            return Self::new(trimmed, self.weights.shallow_clone());
        }

        let permutation: Vec<usize> = [position]
            .into_iter()
            .chain(0..position)
            .chain(position + 1..edges.len())
            .collect();
        let rsymbol = fetch_rsymbol(&self.cgspec, &permutation)?;
        let r = self.symbol_tensor(rsymbol.data.shape(), rsymbol.data.iter())?;
        let weights = self.weights.f_matmul(&r)?;
        let trimmed = CGSpec::from_edges(rsymbol.spec_permuted.edges[1..].to_vec())?;
        Self::new(trimmed, weights)
    }

    /// The bridge of a block, from the key of the block and the directions
    /// of its indices.
    ///
    /// The group is SU(2) or a product whose last component is SU(2), and
    /// each charge of the key gives the spin of one edge: the charge itself,
    /// or its last entry for a product. Without `weights`, the bridge has one
    /// component, whose first weight is one and the others zero, of dtype
    /// `kind` on `device`; MPS takes the single precision of `kind` instead.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] when the key and the directions differ in length,
    /// [`Error::Type`] for another group or a charge of the wrong form,
    /// [`Error::Index`] for an empty product charge, [`Error::Overflow`] for
    /// a spin beyond the range of yuzuha, the errors of yuzuha, among them
    /// spins that couple to no singlet, and those of [`Bridge::new`] for the
    /// given weights.
    ///
    /// # Examples
    ///
    /// ```
    /// use nicole::bridge::Bridge;
    /// use nicole::symmetry::{SU2Group, SymmetryGroup};
    /// use nicole::typing::{Charge, Direction};
    /// use tch::{Device, Kind};
    /// # let _cache = yuzuha::TestCacheGuard::new();
    ///
    /// // Two spin-1/2 edges in, one spin-1 edge out.
    /// let key = [Charge::Int(1), Charge::Int(1), Charge::Int(2)];
    /// let directions = [Direction::In, Direction::In, Direction::Out];
    /// let group = SymmetryGroup::from(SU2Group);
    /// let bridge = Bridge::from_block(&group, &key, &directions, None, Kind::Double, Device::Cpu)?;
    /// assert_eq!((bridge.num_external(), bridge.om_dimension()), (3, 1));
    ///
    /// // A neutral edge inserted and removed again leaves the bridge as it was,
    /// // up to rounding.
    /// let widened = bridge.insert_edge(3, Direction::Out)?;
    /// assert_eq!(widened.num_external(), 4);
    /// let restored = widened.remove_edge(3)?;
    /// assert_eq!(restored.cgspec(), bridge.cgspec());
    /// assert!(restored.weights().allclose(bridge.weights(), 1e-12, 1e-12, false));
    /// # Ok::<(), nicole::Error>(())
    /// ```
    pub fn from_block(
        group: &SymmetryGroup,
        key: &[Charge],
        directions: &[Direction],
        weights: Option<Tensor>,
        kind: Kind,
        device: Device,
    ) -> Result<Self> {
        if key.len() != directions.len() {
            return Err(Error::Value(format!(
                "Number of charges in key ({}) must match number of directions ({})",
                key.len(),
                directions.len()
            )));
        }
        if !carries_spin(group) {
            return Err(unsupported_group(group));
        }
        let edges = key
            .iter()
            .zip(directions)
            .map(|(charge, &direction)| Ok(edge(spin(two_j_of(group, charge)?)?, direction)))
            .collect::<Result<Vec<_>>>()?;
        let cgspec = CGSpec::from_edges(edges)?;
        let weights = match weights {
            Some(weights) => weights,
            None => first_basis_weights(&cgspec, normalize_kind_for_device(kind, device), device)?,
        };
        Self::new(cgspec, weights)
    }

    /// A tensor of a symbol of yuzuha, given by its shape and its values in
    /// row-major order, on the device and of the dtype of the weights.
    fn symbol_tensor<'a>(
        &self,
        shape: &[usize],
        values: impl Iterator<Item = &'a f64>,
    ) -> Result<Tensor> {
        let shape = shape
            .iter()
            .map(|&extent| i64::try_from(extent))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| Error::Overflow("symbol exceeds the range of a tensor size".to_owned()))?;
        let values: Vec<f64> = values.copied().collect();
        Ok(Tensor::f_from_slice(&values)?
            .f_reshape(shape)?
            .f_to_device_(self.device(), self.kind(), false, false)?)
    }
}

/// A bridge whose every weight equals `value`, of shape
/// `(num_components, om_dimension)`.
///
/// The prototype memoizes this function, so that every block with the same
/// key shares one bridge; the PyO3 layer does the same, in the same way. The
/// weights of such a bridge must never be written to.
///
/// # Errors
///
/// [`Error::Runtime`] for a negative `num_components`, or when libtorch
/// cannot create the weights, and the errors of [`Bridge::new`], as for zero
/// components.
pub fn canonical_bridge(
    cgspec: &CGSpec,
    value: f64,
    num_components: i64,
    kind: Kind,
    device: Device,
) -> Result<Bridge> {
    let om_dimension = om_dimension(cgspec)?;
    // tch panics on a failing operation with a scalar argument, so the one
    // failure of `full` is reported here, in libtorch's words.
    if num_components < 0 {
        return Err(Error::Runtime(format!(
            "Trying to create tensor with negative dimension {num_components}: \
             [{num_components}, {om_dimension}]"
        )));
    }
    let weights = Tensor::f_full([num_components, om_dimension], value, (kind, device))?;
    Bridge::new(cgspec.clone(), weights)
}

/// The weights of one component that selects the first canonical basis
/// vector: a one followed by zeros.
fn first_basis_weights(cgspec: &CGSpec, kind: Kind, device: Device) -> Result<Tensor> {
    let weights = Tensor::f_zeros([1, om_dimension(cgspec)?], (kind, device))?;
    let _ = weights.f_get(0)?.f_get(0)?.f_fill_(1.0)?;
    Ok(weights)
}

/// The OM dimension of `cgspec`, as a tensor size.
fn om_dimension(cgspec: &CGSpec) -> Result<i64> {
    i64::try_from(cgspec.om_dimension())
        .map_err(|_| Error::Overflow("OM dimension exceeds the range of a tensor size".to_owned()))
}

/// A bridge taken apart into plain values, as [`serialize`] gives it.
#[derive(Debug)]
pub struct SerializedBridge {
    /// The edges of the specification, each as its doubled spin and its
    /// direction.
    pub edges: Vec<(i64, Direction)>,
    /// The weights, shared with the bridge.
    pub weights: Tensor,
}

/// Take a bridge apart into its edges and its weights.
#[must_use]
pub fn serialize(bridge: &Bridge) -> SerializedBridge {
    SerializedBridge {
        edges: bridge
            .cgspec
            .edges
            .iter()
            .map(|edge| {
                let direction = if edge.dir.sign() > 0 {
                    Direction::In
                } else {
                    Direction::Out
                };
                (i64::from(edge.j.twice()), direction)
            })
            .collect(),
        weights: bridge.weights.shallow_clone(),
    }
}

/// Rebuild a bridge from what [`serialize`] gives, each edge as its doubled
/// spin and its direction, with the weights moved to `device` and, when
/// `kind` is given, converted to it.
///
/// # Errors
///
/// [`Error::Overflow`] for a spin beyond the range of yuzuha, the errors of
/// yuzuha, [`Error::Runtime`] when libtorch cannot move the weights, and the
/// errors of [`Bridge::new`].
pub fn deserialize(
    edges: &[(i64, Direction)],
    weights: &Tensor,
    device: Device,
    kind: Option<Kind>,
) -> Result<Bridge> {
    let edges = edges
        .iter()
        .map(|&(two_j, direction)| Ok(edge(spin(two_j)?, direction)))
        .collect::<Result<Vec<_>>>()?;
    let cgspec = CGSpec::from_edges(edges)?;
    let weights =
        weights.f_to_device_(device, kind.unwrap_or_else(|| weights.kind()), false, false)?;
    Bridge::new(cgspec, weights)
}

/// The Frobenius-Schur phase `(-1)^{2j}` of the SU(2) part of a charge.
///
/// An Abelian group has no SU(2) part, and its phase is `1.0`.
///
/// # Errors
///
/// As [`Bridge::from_block`] for the spin of the charge.
pub fn fs_phase(group: &SymmetryGroup, charge: &Charge) -> Result<f64> {
    if group.is_abelian() {
        return Ok(1.0);
    }
    Ok(fs_phase_for_spin(spin(two_j_of(group, charge)?)?))
}

/// The X-symbol of contracting the edges `axes_a` of `bridge_a` with the
/// edges `axes_b` of `bridge_b`, and the specification of the outcome.
///
/// The X-symbol has shape `(om_a, om_b, om_c)`, on the device and of the
/// dtype of `bridge_a`.
///
/// # Errors
///
/// [`Error::Value`] for axis lists of different lengths, the errors of
/// yuzuha for an invalid contraction, and [`Error::Runtime`] when libtorch
/// cannot convert the symbol.
pub fn compute_xsymbol(
    bridge_a: &Bridge,
    bridge_b: &Bridge,
    axes_a: &[usize],
    axes_b: &[usize],
) -> Result<(Tensor, CGSpec)> {
    if axes_a.len() != axes_b.len() {
        return Err(Error::Value(format!(
            "axes_a and axes_b must have the same length, got {} and {}",
            axes_a.len(),
            axes_b.len()
        )));
    }
    let contraction = Contraction::new(axes_a, axes_b);
    let xsymbol = fetch_xsymbol(&bridge_a.cgspec, &bridge_b.cgspec, &contraction)?;
    let x = bridge_a.symbol_tensor(xsymbol.data.shape(), xsymbol.data.iter())?;
    Ok((x, xsymbol.spec_c))
}

/// The R-symbol of permuting the edges of `bridge`, and the permuted
/// specification.
///
/// The R-symbol has shape `(om_original, om_permuted)` and is unitary, on the
/// device and of the dtype of `bridge`.
///
/// # Errors
///
/// The errors of yuzuha for an invalid permutation, and [`Error::Runtime`]
/// when libtorch cannot convert the symbol.
pub fn compute_rsymbol(bridge: &Bridge, permutation: &[usize]) -> Result<(Tensor, CGSpec)> {
    let rsymbol = fetch_rsymbol(&bridge.cgspec, permutation)?;
    let r = bridge.symbol_tensor(rsymbol.data.shape(), rsymbol.data.iter())?;
    Ok((r, rsymbol.spec_permuted))
}

/// The edge of `spin` and `direction`.
fn edge(spin: Spin, direction: Direction) -> Edge {
    match direction {
        Direction::In => Edge::incoming(spin),
        Direction::Out => Edge::outgoing(spin),
    }
}

/// The spin of a doubled value.
fn spin(two_j: i64) -> Result<Spin> {
    let doubled = i32::try_from(two_j).map_err(|_| {
        Error::Overflow(format!("doubled spin {two_j} exceeds the range of yuzuha"))
    })?;
    Ok(Spin::new(doubled)?)
}

/// The refusal of [`Bridge::from_block`] for a group that carries no spin.
fn unsupported_group(group: &SymmetryGroup) -> Error {
    Error::Type(format!(
        "Bridge.from_block requires SU2Group or ProductGroup with SU2Group, got {}",
        group.class_name()
    ))
}

/// Whether `group` is SU(2) or a product whose last component is SU(2).
fn carries_spin(group: &SymmetryGroup) -> bool {
    match group {
        SymmetryGroup::Elementary(ElementaryGroup::SU2(_)) => true,
        SymmetryGroup::Product(product) => !product.is_abelian(),
        SymmetryGroup::Elementary(_) => false,
    }
}

/// The doubled spin a charge of `group` carries: the charge itself for
/// SU(2), and the last entry of a tuple of one entry per component for a
/// product.
fn two_j_of(group: &SymmetryGroup, charge: &Charge) -> Result<i64> {
    if !carries_spin(group) {
        return Err(unsupported_group(group));
    }
    match (group, charge) {
        (SymmetryGroup::Elementary(_), Charge::Int(two_j)) => Ok(*two_j),
        (SymmetryGroup::Product(product), Charge::Tuple(entries))
            if entries.len() == product.num_components() =>
        {
            entries
                .last()
                .copied()
                .ok_or_else(|| Error::Type(format!("{charge} is not a charge of {}", group.name())))
        }
        _ => Err(Error::Type(format!(
            "{charge} is not a charge of {}",
            group.name()
        ))),
    }
}

/// `torch.Size` as Python shows it, such as `torch.Size([2, 3])`.
pub(crate) fn size_repr(size: &[i64]) -> String {
    let dims: Vec<String> = size.iter().map(ToString::to_string).collect();
    format!("torch.Size([{}])", dims.join(", "))
}

/// A copy of `tensor` in new storage, as `Tensor.clone` makes it.
pub(crate) fn deep_copy(tensor: &Tensor) -> Result<Tensor> {
    let mut copy = tensor.f_empty_like()?;
    copy.f_copy_(tensor)?;
    Ok(copy)
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "the phases compared are exactly one or minus one"
)]
mod tests {
    use super::*;
    use crate::symmetry::{ProductGroup, SU2Group, U1Group, Z2Group};
    use Direction::{In, Out};
    use yuzuha::TestCacheGuard;

    fn su2() -> SymmetryGroup {
        SU2Group.into()
    }

    fn ints(values: &[i64]) -> Vec<Charge> {
        values.iter().map(|&value| Charge::Int(value)).collect()
    }

    /// The SU(2) bridge of a key of doubled spins, with the default weights.
    fn bridge(two_js: &[i64], directions: &[Direction]) -> Bridge {
        Bridge::from_block(
            &su2(),
            &ints(two_js),
            directions,
            None,
            Kind::Double,
            Device::Cpu,
        )
        .unwrap()
    }

    /// Four spin-1/2 edges coupled to a singlet, an OM space of dimension 2.
    fn four_halves() -> Bridge {
        bridge(&[1, 1, 1, 1], &[In, In, In, Out])
    }

    fn matrix(rows: &[&[f64]]) -> Tensor {
        let width = i64::try_from(rows[0].len()).unwrap();
        let values: Vec<f64> = rows.iter().flat_map(|row| row.iter().copied()).collect();
        Tensor::from_slice(&values).view([-1, width])
    }

    fn signs(bridge: &Bridge) -> Vec<i32> {
        bridge
            .cgspec()
            .edges
            .iter()
            .map(|edge| edge.dir.sign())
            .collect()
    }

    fn spins(bridge: &Bridge) -> Vec<i32> {
        bridge
            .cgspec()
            .edges
            .iter()
            .map(|edge| edge.j.twice())
            .collect()
    }

    // Construction

    #[test]
    fn new_accepts_a_matrix_with_one_column_per_basis_vector() {
        let spec = four_halves().cgspec().clone();
        let bridge = Bridge::new(spec, matrix(&[&[1.0, 2.0], &[3.0, 4.0], &[5.0, 6.0]])).unwrap();
        assert_eq!(bridge.num_components(), 3);
        assert_eq!(bridge.om_dimension(), 2);
        assert_eq!(bridge.num_external(), 4);
        assert_eq!(bridge.device(), Device::Cpu);
        assert_eq!(bridge.kind(), Kind::Double);
    }

    #[test]
    fn new_rejects_weights_that_are_not_a_matrix() {
        let spec = four_halves().cgspec().clone();
        for (weights, shape) in [
            (Tensor::from_slice(&[1.0, 2.0]), "torch.Size([2])"),
            (Tensor::from(1.0), "torch.Size([])"),
            (
                Tensor::zeros([1, 2, 1], (Kind::Double, Device::Cpu)),
                "torch.Size([1, 2, 1])",
            ),
        ] {
            assert_eq!(
                Bridge::new(spec.clone(), weights).unwrap_err(),
                Error::Value(format!("weights must be a 2D tensor, got shape {shape}"))
            );
        }
    }

    #[test]
    fn new_rejects_weights_without_rows() {
        let spec = four_halves().cgspec().clone();
        let weights = Tensor::zeros([0, 2], (Kind::Double, Device::Cpu));
        assert_eq!(
            Bridge::new(spec, weights).unwrap_err(),
            Error::Value(
                "weights must have at least 1 component (row), got shape torch.Size([0, 2])"
                    .to_owned()
            )
        );
    }

    #[test]
    fn new_rejects_a_column_count_other_than_the_om_dimension() {
        let spec = four_halves().cgspec().clone();
        assert_eq!(
            Bridge::new(spec, matrix(&[&[1.0, 2.0, 3.0]])).unwrap_err(),
            Error::Value(
                "weights shape[1] must match OM dimension 2, got shape torch.Size([1, 3])"
                    .to_owned()
            )
        );
    }

    // Copies, equality, and conversion

    #[test]
    fn clone_shares_the_weights_and_deep_clone_copies_them() {
        let bridge = four_halves();
        assert_eq!(
            bridge.clone().weights().data_ptr(),
            bridge.weights().data_ptr()
        );
        let copy = bridge.deep_clone().unwrap();
        assert_ne!(copy.weights().data_ptr(), bridge.weights().data_ptr());
        assert!(copy.equal(&bridge).unwrap());
    }

    #[test]
    fn equality_compares_specifications_and_weights() {
        let bridge = four_halves();
        let spec = bridge.cgspec().clone();
        assert!(
            bridge
                .equal(&Bridge::new(spec.clone(), matrix(&[&[1.0, 0.0]])).unwrap())
                .unwrap()
        );
        assert!(
            !bridge
                .equal(&Bridge::new(spec, matrix(&[&[0.0, 1.0]])).unwrap())
                .unwrap()
        );
        assert!(!bridge.equal(&bridge.invert_edges(&[0]).unwrap()).unwrap());
    }

    #[test]
    fn to_shares_weights_already_in_place_and_converts_others() {
        let bridge = four_halves();
        let same = bridge.to(Device::Cpu, Kind::Double).unwrap();
        assert_eq!(same.weights().data_ptr(), bridge.weights().data_ptr());

        let single = bridge.to(Device::Cpu, Kind::Float).unwrap();
        assert_eq!(single.kind(), Kind::Float);
        assert_eq!(single.cgspec(), bridge.cgspec());
        assert!(
            single
                .weights()
                .equal(&bridge.weights().to_kind(Kind::Float))
        );
    }

    // Conjugation and inversion

    #[test]
    fn conj_flips_every_direction_and_scales_by_the_phase() {
        let bridge = bridge(&[1, 1, 2], &[In, In, Out]);
        let conj = bridge.conj().unwrap();
        assert_eq!(signs(&conj), vec![-1, -1, 1]);
        assert_eq!(spins(&conj), spins(&bridge));
        let phase = bridge.conj_phase().unwrap();
        assert!(phase == 1.0 || phase == -1.0);
        assert!(conj.weights().equal(&(bridge.weights() * phase)));
    }

    #[test]
    fn conj_twice_restores_the_bridge() {
        for bridge in [bridge(&[1, 1, 2], &[In, Out, In]), four_halves()] {
            assert!(
                bridge
                    .conj()
                    .unwrap()
                    .conj()
                    .unwrap()
                    .equal(&bridge)
                    .unwrap()
            );
        }
    }

    #[test]
    fn a_half_integer_edge_off_the_conjugate_pattern_flips_the_phase() {
        // The conjugate of In, Out has the canonical conjugate pattern
        // Out, In; the conjugate of In, In has its first edge off it.
        assert_eq!(bridge(&[1, 1], &[In, Out]).conj_phase().unwrap(), 1.0);
        assert_eq!(bridge(&[1, 1], &[In, In]).conj_phase().unwrap(), -1.0);
        assert_eq!(bridge(&[2, 2], &[In, In]).conj_phase().unwrap(), 1.0);
    }

    #[test]
    fn invert_edges_flips_the_selected_directions_and_shares_the_weights() {
        let bridge = four_halves();
        let inverted = bridge.invert_edges(&[0, 3]).unwrap();
        assert_eq!(signs(&inverted), vec![-1, 1, 1, 1]);
        assert_eq!(inverted.weights().data_ptr(), bridge.weights().data_ptr());
        assert!(
            inverted
                .invert_edges(&[0, 3])
                .unwrap()
                .equal(&bridge)
                .unwrap()
        );
        assert!(bridge.invert_edges(&[]).unwrap().equal(&bridge).unwrap());
    }

    #[test]
    fn invert_edges_rejects_a_position_out_of_range() {
        assert_eq!(
            four_halves().invert_edges(&[4]).unwrap_err(),
            Error::Runtime(
                "Yuzuha error: Edge index 4 out of bounds (number of edges: 4)".to_owned()
            )
        );
    }

    // Neutral edges

    #[test]
    fn insert_edge_at_the_front_shares_the_weights() {
        let bridge = four_halves();
        let widened = bridge.insert_edge(0, Out).unwrap();
        assert_eq!(spins(&widened), vec![0, 1, 1, 1, 1]);
        assert_eq!(signs(&widened), vec![-1, 1, 1, 1, -1]);
        assert_eq!(widened.weights().data_ptr(), bridge.weights().data_ptr());
    }

    #[test]
    fn insert_edge_places_a_neutral_edge_and_keeps_the_om_dimension() {
        let _cache = TestCacheGuard::new();
        let bridge = four_halves();
        for position in 1..=4 {
            let widened = bridge.insert_edge(position, In).unwrap();
            let mut expected = vec![1, 1, 1, 1];
            expected.insert(position, 0);
            assert_eq!(spins(&widened), expected, "position {position}");
            assert_eq!(widened.om_dimension(), bridge.om_dimension());
            assert_eq!(widened.cgspec().edges[position].dir.sign(), 1);
        }
    }

    #[test]
    fn insert_edge_and_remove_edge_are_inverse() {
        let _cache = TestCacheGuard::new();
        let weights = matrix(&[&[0.6, -0.8], &[0.25, 1.5]]);
        let bridge = Bridge::new(four_halves().cgspec().clone(), weights).unwrap();
        for position in 0..=4 {
            for direction in [In, Out] {
                let widened = bridge.insert_edge(position, direction).unwrap();
                let restored = widened.remove_edge(position).unwrap();
                assert_eq!(restored.cgspec(), bridge.cgspec());
                assert!(
                    restored
                        .weights()
                        .allclose(bridge.weights(), 1e-12, 1e-14, false),
                    "position {position}"
                );
            }
        }
    }

    #[test]
    fn insert_edge_refuses_a_position_past_the_last_slot() {
        let bridge = four_halves();
        assert_eq!(bridge.insert_edge(4, In).unwrap().num_external(), 5);
        assert_eq!(
            bridge.insert_edge(5, In).unwrap_err(),
            Error::Index("cannot insert an edge at position 5 of a bridge with 4 edges".to_owned())
        );
    }

    #[test]
    fn remove_edge_refuses_an_edge_that_is_not_neutral() {
        assert_eq!(
            four_halves().remove_edge(2).unwrap_err(),
            Error::Value(
                "Edge at position 2 is not spin-0 (neutral charge); cannot remove a non-trivial \
                 edge with squeeze."
                    .to_owned()
            )
        );
    }

    #[test]
    fn remove_edge_refuses_a_position_out_of_range() {
        assert_eq!(
            four_halves().remove_edge(4).unwrap_err(),
            Error::Index(
                "cannot remove the edge at position 4 of a bridge with 4 edges".to_owned()
            )
        );
    }

    // Blocks

    #[test]
    fn from_block_selects_the_first_basis_vector_by_default() {
        let bridge = four_halves();
        assert!(bridge.weights().equal(&matrix(&[&[1.0, 0.0]])));
        assert_eq!(spins(&bridge), vec![1, 1, 1, 1]);
        assert_eq!(signs(&bridge), vec![1, 1, 1, -1]);
    }

    #[test]
    fn from_block_takes_the_given_weights_and_ignores_kind_and_device() {
        let weights = matrix(&[&[0.5, 0.5], &[1.0, -1.0]]).to_kind(Kind::Float);
        let bridge = Bridge::from_block(
            &su2(),
            &ints(&[1, 1, 1, 1]),
            &[In, In, In, Out],
            Some(weights.shallow_clone()),
            Kind::Double,
            Device::Cpu,
        )
        .unwrap();
        assert_eq!(bridge.weights().data_ptr(), weights.data_ptr());
        assert_eq!(bridge.kind(), Kind::Float);
    }

    #[test]
    fn from_block_reads_the_spin_from_the_last_entry_of_a_product_charge() {
        let group =
            SymmetryGroup::from(ProductGroup::new(vec![U1Group.into(), SU2Group.into()]).unwrap());
        let key = [Charge::from([3, 1]), Charge::from([-3, 1])];
        let bridge =
            Bridge::from_block(&group, &key, &[In, Out], None, Kind::Float, Device::Cpu).unwrap();
        assert_eq!(spins(&bridge), vec![1, 1]);
        assert_eq!(bridge.kind(), Kind::Float);
    }

    #[test]
    fn from_block_refuses_groups_without_su2() {
        let abelian_product =
            SymmetryGroup::from(ProductGroup::new(vec![U1Group.into(), Z2Group.into()]).unwrap());
        for (group, name) in [
            (SymmetryGroup::from(U1Group), "U1Group"),
            (SymmetryGroup::from(Z2Group), "Z2Group"),
            (abelian_product, "ProductGroup"),
        ] {
            let refusal = Error::Type(format!(
                "Bridge.from_block requires SU2Group or ProductGroup with SU2Group, got {name}"
            ));
            assert_eq!(
                Bridge::from_block(&group, &ints(&[0]), &[In], None, Kind::Double, Device::Cpu)
                    .unwrap_err(),
                refusal
            );
            // The group is checked before any charge is read.
            assert_eq!(
                Bridge::from_block(&group, &[], &[], None, Kind::Double, Device::Cpu).unwrap_err(),
                refusal
            );
        }
    }

    #[test]
    fn from_block_refuses_a_key_and_directions_of_different_lengths() {
        assert_eq!(
            Bridge::from_block(
                &su2(),
                &ints(&[1, 1]),
                &[In],
                None,
                Kind::Double,
                Device::Cpu
            )
            .unwrap_err(),
            Error::Value(
                "Number of charges in key (2) must match number of directions (1)".to_owned()
            )
        );
    }

    #[test]
    fn from_block_refuses_charges_that_carry_no_valid_spin() {
        let product =
            SymmetryGroup::from(ProductGroup::new(vec![U1Group.into(), SU2Group.into()]).unwrap());
        let cases = [
            (
                su2(),
                Charge::from([1]),
                Error::Type("(1,) is not a charge of SU2".to_owned()),
            ),
            (
                product.clone(),
                Charge::Int(1),
                Error::Type("1 is not a charge of U1×SU2".to_owned()),
            ),
            (
                product,
                Charge::from([0, 1, 1]),
                Error::Type("(0, 1, 1) is not a charge of U1×SU2".to_owned()),
            ),
            (
                su2(),
                Charge::Int(1 << 40),
                Error::Overflow(format!(
                    "doubled spin {} exceeds the range of yuzuha",
                    1_i64 << 40
                )),
            ),
            (
                su2(),
                Charge::Int(-1),
                Error::Value("Invalid spin value: -1".to_owned()),
            ),
        ];
        for (group, charge, expected) in cases {
            assert_eq!(
                Bridge::from_block(&group, &[charge], &[In], None, Kind::Double, Device::Cpu)
                    .unwrap_err(),
                expected
            );
        }
    }

    #[test]
    fn from_block_refuses_spins_without_a_singlet() {
        let key = ints(&[1, 1, 1]);
        let error = Bridge::from_block(
            &su2(),
            &key,
            &[In, In, Out],
            None,
            Kind::Double,
            Device::Cpu,
        )
        .unwrap_err();
        assert!(
            matches!(&error, Error::Value(message) if message.starts_with("Invalid CGSpec: ")),
            "{error:?}"
        );
    }

    // Module functions

    #[test]
    fn canonical_bridge_fills_every_weight_with_the_value() {
        let spec = four_halves().cgspec().clone();
        let bridge = canonical_bridge(&spec, 2.5, 3, Kind::Float, Device::Cpu).unwrap();
        assert!(
            bridge
                .weights()
                .equal(&Tensor::full([3, 2], 2.5, (Kind::Float, Device::Cpu)))
        );
        assert_eq!(
            canonical_bridge(&spec, 1.0, 0, Kind::Float, Device::Cpu).unwrap_err(),
            Error::Value(
                "weights must have at least 1 component (row), got shape torch.Size([0, 2])"
                    .to_owned()
            )
        );
        assert_eq!(
            canonical_bridge(&spec, 1.0, -1, Kind::Float, Device::Cpu).unwrap_err(),
            Error::Runtime(
                "Trying to create tensor with negative dimension -1: [-1, 2]".to_owned()
            )
        );
    }

    #[test]
    fn serialize_and_deserialize_round_trip() {
        let bridge = bridge(&[1, 1, 2], &[In, Out, In]);
        let parts = serialize(&bridge);
        assert_eq!(parts.edges, vec![(1, In), (1, Out), (2, In)]);
        assert_eq!(parts.weights.data_ptr(), bridge.weights().data_ptr());

        let restored = deserialize(&parts.edges, &parts.weights, Device::Cpu, None).unwrap();
        assert!(restored.equal(&bridge).unwrap());
        let single =
            deserialize(&parts.edges, &parts.weights, Device::Cpu, Some(Kind::Float)).unwrap();
        assert_eq!(single.kind(), Kind::Float);
    }

    #[test]
    fn fs_phase_is_the_parity_of_twice_the_spin() {
        assert_eq!(fs_phase(&su2(), &Charge::Int(1)).unwrap(), -1.0);
        assert_eq!(fs_phase(&su2(), &Charge::Int(2)).unwrap(), 1.0);
        let product =
            SymmetryGroup::from(ProductGroup::new(vec![Z2Group.into(), SU2Group.into()]).unwrap());
        assert_eq!(fs_phase(&product, &Charge::from([1, 3])).unwrap(), -1.0);
        assert_eq!(fs_phase(&product, &Charge::from([1, 4])).unwrap(), 1.0);
    }

    #[test]
    fn fs_phase_of_an_abelian_group_is_one_whatever_the_charge() {
        assert_eq!(fs_phase(&U1Group.into(), &Charge::Int(3)).unwrap(), 1.0);
        assert_eq!(fs_phase(&U1Group.into(), &Charge::from([1])).unwrap(), 1.0);
    }

    #[test]
    fn compute_xsymbol_follows_the_device_and_dtype_of_the_first_bridge() {
        let _cache = TestCacheGuard::new();
        let a = bridge(&[1, 1, 2], &[In, In, Out])
            .to(Device::Cpu, Kind::Float)
            .unwrap();
        let b = bridge(&[2, 1, 1], &[In, Out, Out]);
        let (x, spec_c) = compute_xsymbol(&a, &b, &[2], &[0]).unwrap();
        assert_eq!(x.size(), vec![1, 1, 2]);
        assert_eq!(x.kind(), Kind::Float);
        assert_eq!(spec_c.num_external(), 4);
        assert_eq!(spec_c.om_dimension(), 2);
    }

    #[test]
    fn compute_xsymbol_refuses_axis_lists_of_different_lengths() {
        let a = four_halves();
        assert_eq!(
            compute_xsymbol(&a, &a, &[0, 1], &[0]).unwrap_err(),
            Error::Value("axes_a and axes_b must have the same length, got 2 and 1".to_owned())
        );
    }

    #[test]
    fn compute_rsymbol_of_the_identity_is_the_identity() {
        let _cache = TestCacheGuard::new();
        let bridge = four_halves();
        let (r, spec) = compute_rsymbol(&bridge, &[0, 1, 2, 3]).unwrap();
        assert!(r.allclose(
            &Tensor::eye(2, (Kind::Double, Device::Cpu)),
            1e-12,
            1e-14,
            false
        ));
        assert_eq!(&spec, bridge.cgspec());
    }

    #[test]
    fn compute_rsymbol_refuses_an_invalid_permutation() {
        let _cache = TestCacheGuard::new();
        assert_eq!(
            compute_rsymbol(&four_halves(), &[0, 0, 1, 2]).unwrap_err(),
            Error::Value("Invalid CGSpec: Permutation index 0 appears more than once".to_owned())
        );
    }

    // Helpers

    #[test]
    fn size_repr_is_the_repr_of_torch_size() {
        assert_eq!(size_repr(&[]), "torch.Size([])");
        assert_eq!(size_repr(&[3]), "torch.Size([3])");
        assert_eq!(size_repr(&[2, 0, 5]), "torch.Size([2, 0, 5])");
    }
}
