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

//! Block-sparse tensors, whose blocks the symmetry of their indices selects.
//!
//! Mirrors `nicole.proto.tensor`. A [`Tensor`] pairs its indices with dense
//! libtorch blocks, keyed by one charge per index. A tensor of a generic
//! group also holds an intertwiner per block, a [`Bridge`], and each block
//! carries the components of its bridge along a trailing axis.
//!
//! The prototype's `Tensor` is a dataclass whose fields any code may assign.
//! [`Tensor::new`] checks a tensor as the dataclass does on construction, and
//! the setters and mutable accessors edit a field unchecked, as an assignment
//! does. Operations trust the structure of their operands, which construction
//! established, and report what they cannot work with as an error; none of
//! them panics on a tensor edited out of shape.
//!
//! Random blocks come from a sampler the caller provides, a function that
//! draws standard normal samples of a shape, dtype, and device, as
//! `torch.randn` does. `tch` cannot pass a generator of torch to libtorch, so
//! the caller decides where the samples come from: the PyO3 layer draws them
//! from a seeded `torch.Generator`, as the prototype does.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt::Display;
use std::sync::OnceLock;

use indexmap::IndexMap;
use tch::{Device, Kind, Tensor as Dense};

use super::display::{self, Rows};
use crate::blocks::{
    BlockKey, DEFAULT_ATOL, DEFAULT_RTOL, block_add, block_compress, charges_conserved,
    check_key_length, iter_admissible_keys, shape_for_key, tuple_repr, validate_blocks,
};
use crate::bridge::{Bridge, canonical_bridge, compute_rsymbol, deep_copy, size_repr};
use crate::index::{Index, union_indices};
use crate::symmetry::SymmetryGroup;
use crate::typing::{
    Charge, Direction, Scalar, Sector, is_complex, is_floating_point, kind_name,
    normalize_kind_for_device, promote_kinds, real_kind_for, scalar_result_kind,
};
use crate::{Error, Result};

/// The dense blocks of a tensor by their keys, in the order they were added,
/// as a Python dict keeps them.
pub type Blocks = IndexMap<BlockKey, Dense>;

/// The intertwiners of a generic tensor by the keys of their blocks.
pub type Intertwiners = IndexMap<BlockKey, Bridge>;

/// The singular-value cutoff of [`Tensor::regularize`] in the prototype, and
/// the one the sum of two generic tensors compresses with.
pub const DEFAULT_CUTOFF: f64 = 1e-14;

/// The label of a tensor that was given none.
pub const DEFAULT_LABEL: &str = "Tensor";

/// The label a tensor without indices takes in place of [`DEFAULT_LABEL`].
pub const SCALAR_LABEL: &str = "Scalar";

/// The tag of an index that was given none.
pub const DEFAULT_ITAG: &str = "_init_";

/// The key of the one block of a tensor without indices.
const SCALAR_KEY: &[Charge] = &[];

pub(crate) const MISSING_INTW: &str =
    "Generic (non-Abelian) tensors must have intertwiner (intw) populated";

/// A block-sparse tensor of symmetry-aware indices.
///
/// The blocks are libtorch tensors, keyed by one charge per index, and only
/// those whose charges are conserved exist. A tensor has no indices, a
/// scalar with the single key `()`, or at least two.
///
/// [`Clone`] shares the blocks and the weights of the intertwiners, as the
/// operations of the prototype that return views do. [`Tensor::deep_clone`]
/// copies them.
#[derive(Debug)]
pub struct Tensor {
    indices: Vec<Index>,
    itags: Vec<String>,
    data: Blocks,
    intw: Option<Intertwiners>,
    kind: Kind,
    label: String,
    /// The keys in display order, computed on first use and dropped whenever
    /// the keys may change.
    sorted_keys: OnceLock<Vec<BlockKey>>,
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        Self {
            indices: self.indices.clone(),
            itags: self.itags.clone(),
            data: shallow(&self.data),
            intw: self.intw.clone(),
            kind: self.kind,
            label: self.label.clone(),
            sorted_keys: self.sorted_keys.clone(),
        }
    }
}

impl Tensor {
    // ------------------------------------------------------------------
    //   Construction
    // ------------------------------------------------------------------

    /// A tensor of the given fields, checked as the prototype checks it.
    ///
    /// The dtype is `kind`, trusted as given; without it, the dtype of one
    /// block, or `float64` when there are none. A tensor without indices
    /// labeled [`DEFAULT_LABEL`] is labeled [`SCALAR_LABEL`] instead.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for exactly one index, as many tags as there are
    /// indices, indices of different groups, a tensor without indices that
    /// has a block other than `()`, a generic tensor without intertwiners or
    /// with one of the wrong number of edges, the errors of
    /// [`validate_blocks`], and a block that does not conserve charge.
    pub fn new(
        indices: Vec<Index>,
        itags: Vec<String>,
        data: Blocks,
        intw: Option<Intertwiners>,
        kind: Option<Kind>,
        label: impl Into<String>,
    ) -> Result<Self> {
        let kind = kind.unwrap_or_else(|| data.values().next().map_or(Kind::Double, Dense::kind));
        check_structure(&indices, itags.len())?;
        if let Some(first) = indices.first() {
            if !first.group().is_abelian() {
                let intw = intw
                    .as_ref()
                    .ok_or_else(|| Error::Value(MISSING_INTW.to_owned()))?;
                for (key, bridge) in intw {
                    if bridge.num_external() != indices.len() {
                        return Err(Error::Value(format!(
                            "Bridge for key {} has {} edges, expected {}",
                            tuple_repr(key),
                            bridge.num_external(),
                            indices.len()
                        )));
                    }
                }
            }
        } else {
            if data.len() > 1 {
                return Err(Error::Value(
                    "Scalar tensors can only have one block (neutral charge)".to_owned(),
                ));
            }
            if !data.is_empty() && !data.contains_key(SCALAR_KEY) {
                return Err(Error::Value(
                    "Scalar tensor must have empty tuple () as key".to_owned(),
                ));
            }
        }

        let refs = index_refs(&indices);
        let blocks: Vec<(&[Charge], &Dense)> =
            data.iter().map(|(key, block)| (&**key, block)).collect();
        let bridges: Option<Vec<(&[Charge], &Bridge)>> = intw
            .as_ref()
            .map(|intw| intw.iter().map(|(key, bridge)| (&**key, bridge)).collect());
        validate_blocks(&refs, &blocks, bridges.as_deref())?;
        for key in data.keys() {
            if !charges_conserved(&refs, key)? {
                return Err(Error::Value(format!(
                    "Block {} violates charge conservation for assigned index directions",
                    tuple_repr(key)
                )));
            }
        }
        Ok(Self::assemble(
            indices,
            itags,
            data,
            intw,
            kind,
            label.into(),
        ))
    }

    /// A tensor of zeros, with a block for every key of `indices` that
    /// conserves charge.
    ///
    /// The tags default to [`DEFAULT_ITAG`]. On MPS, `float64` and
    /// `complex128` become `float32` and `complex64`. A generic tensor has a
    /// bridge of one component per block, by [`Bridge::from_block`]. The
    /// sectors that no block uses are pruned from the indices.
    ///
    /// # Errors
    ///
    /// The structural errors of [`Tensor::new`], the errors of
    /// [`Bridge::from_block`], and [`Error::Runtime`] when libtorch cannot
    /// create a block, as for gradients of an integer dtype.
    pub fn zeros(
        indices: &[Index],
        kind: Kind,
        itags: Option<Vec<String>>,
        device: Device,
        requires_grad: bool,
    ) -> Result<Self> {
        let kind = normalize_kind_for_device(kind, device);
        Self::build(indices, kind, itags, device, |shape| {
            tracked(Dense::f_zeros(shape, (kind, device))?, requires_grad)
        })
    }

    /// A tensor of standard normal samples, with a block for every key of
    /// `indices` that conserves charge.
    ///
    /// As [`Tensor::zeros`], with each block drawn from `sampler`. A complex
    /// block takes its real part and then its imaginary part from two draws
    /// of `float64` for `complex128`, and of `float32` otherwise.
    ///
    /// # Errors
    ///
    /// As [`Tensor::zeros`], and the errors of `sampler`.
    pub fn random<E: From<Error>>(
        indices: &[Index],
        kind: Kind,
        itags: Option<Vec<String>>,
        device: Device,
        requires_grad: bool,
        mut sampler: impl FnMut(&[i64], Kind, Device) -> std::result::Result<Dense, E>,
    ) -> std::result::Result<Self, E> {
        let kind = normalize_kind_for_device(kind, device);
        Self::build(indices, kind, itags, device, |shape| {
            let block = random_block(shape, kind, device, &mut sampler)?;
            Ok(tracked(block, requires_grad)?)
        })
    }

    /// A tensor without indices holding `value`, the prototype's
    /// `from_scalar`.
    ///
    /// The value converts to `kind` as `torch.tensor` converts it: a `float`
    /// to an integer dtype by truncation, and a number to `bool` by whether
    /// it is zero. On MPS, `float64` and `complex128` become `float32` and
    /// `complex64`.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for a complex value of a real `kind`, and
    /// [`Error::Runtime`] when libtorch cannot create the block.
    pub fn from_scalar(
        value: Scalar,
        kind: Kind,
        label: impl Into<String>,
        device: Device,
        requires_grad: bool,
    ) -> Result<Self> {
        let kind = normalize_kind_for_device(kind, device);
        let block = tracked(scalar_block(value, kind, device)?, requires_grad)?;
        let data = Blocks::from([(BlockKey::default(), block)]);
        Ok(Self::assemble(
            Vec::new(),
            Vec::new(),
            data,
            None,
            kind,
            label.into(),
        ))
    }

    /// A tensor of zeros or samples, as [`Tensor::zeros`] and
    /// [`Tensor::random`] make it, with `fill` making each block of a shape.
    fn build<E: From<Error>>(
        indices: &[Index],
        kind: Kind,
        itags: Option<Vec<String>>,
        device: Device,
        mut fill: impl FnMut(&[i64]) -> std::result::Result<Dense, E>,
    ) -> std::result::Result<Self, E> {
        let itags = itags.unwrap_or_else(|| vec![DEFAULT_ITAG.to_owned(); indices.len()]);
        check_structure(indices, itags.len())?;
        let refs = index_refs(indices);
        let generic = indices.first().filter(|first| !first.group().is_abelian());
        let directions: Vec<Direction> = indices.iter().map(Index::direction).collect();

        let mut data = Blocks::new();
        let mut intw = generic.map(|_| Intertwiners::new());
        for key in iter_admissible_keys(&refs) {
            if !charges_conserved(&refs, &key)? {
                continue;
            }
            let num_components = match (&mut intw, generic) {
                (Some(intw), Some(first)) => {
                    let bridge =
                        Bridge::from_block(first.group(), &key, &directions, None, kind, device)?;
                    let num_components = sizes(&[bridge.num_components()])?[0];
                    intw.insert(key.clone(), bridge);
                    Some(num_components)
                }
                _ => None,
            };
            let shape = sizes(&shape_for_key(&refs, &key, num_components)?)?;
            data.insert(key, fill(&shape)?);
        }

        let indices = prune_unused_sectors(indices, &data)?;
        Ok(Self::assemble(
            indices,
            itags,
            data,
            intw,
            kind,
            DEFAULT_LABEL.to_owned(),
        ))
    }

    /// A tensor of the given fields, unchecked: the constructor of every
    /// operation, whose output is valid by construction.
    pub(crate) fn assemble(
        indices: Vec<Index>,
        itags: Vec<String>,
        data: Blocks,
        intw: Option<Intertwiners>,
        kind: Kind,
        label: String,
    ) -> Self {
        let label = if indices.is_empty() && label == DEFAULT_LABEL {
            SCALAR_LABEL.to_owned()
        } else {
            label
        };
        Self {
            indices,
            itags,
            data,
            intw,
            kind,
            label,
            sorted_keys: OnceLock::new(),
        }
    }

    // ------------------------------------------------------------------
    //   Fields
    // ------------------------------------------------------------------

    /// The indices, in order.
    #[must_use]
    pub fn indices(&self) -> &[Index] {
        &self.indices
    }

    /// The tags of the indices, in order.
    #[must_use]
    pub fn itags(&self) -> &[String] {
        &self.itags
    }

    /// The dense blocks by their keys.
    #[must_use]
    pub const fn data(&self) -> &Blocks {
        &self.data
    }

    /// The intertwiners by the keys of their blocks, for a generic tensor.
    #[must_use]
    pub const fn intw(&self) -> Option<&Intertwiners> {
        self.intw.as_ref()
    }

    /// The dtype shared by the blocks and the weights of the intertwiners.
    #[must_use]
    pub const fn kind(&self) -> Kind {
        self.kind
    }

    /// The label, such as `Tensor`.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The blocks, for editing in place, unchecked.
    pub fn data_mut(&mut self) -> &mut Blocks {
        self.sorted_keys = OnceLock::new();
        &mut self.data
    }

    /// The intertwiners, for editing in place, unchecked.
    pub const fn intw_mut(&mut self) -> Option<&mut Intertwiners> {
        self.intw.as_mut()
    }

    /// Replace the indices, unchecked.
    pub fn set_indices(&mut self, indices: Vec<Index>) {
        self.indices = indices;
    }

    /// Replace the tags of the indices, unchecked.
    pub fn set_itags(&mut self, itags: Vec<String>) {
        self.itags = itags;
    }

    /// Replace the blocks, unchecked.
    pub fn set_data(&mut self, data: Blocks) {
        self.sorted_keys = OnceLock::new();
        self.data = data;
    }

    /// Replace the intertwiners, unchecked.
    pub fn set_intw(&mut self, intw: Option<Intertwiners>) {
        self.intw = intw;
    }

    /// Replace the label.
    pub fn set_label(&mut self, label: impl Into<String>) {
        self.label = label.into();
    }

    // ------------------------------------------------------------------
    //   Scalars
    // ------------------------------------------------------------------

    /// Whether the tensor has no indices.
    #[must_use]
    pub fn is_scalar(&self) -> bool {
        self.indices.is_empty()
    }

    /// The value of a tensor without indices.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for a tensor with indices, without exactly the block
    /// `()`, or whose block is not 0-dimensional.
    pub fn item(&self) -> Result<Scalar> {
        if !self.is_scalar() {
            return Err(Error::Value(format!(
                "item() can only be called on scalars (0D tensors), got {} indices",
                self.indices.len()
            )));
        }
        let (1, Some(block)) = (self.data.len(), self.data.get(SCALAR_KEY)) else {
            return Err(Error::Value(
                "Scalar tensor must have exactly one block with empty key ()".to_owned(),
            ));
        };
        let shape = block.size();
        if !shape.is_empty() {
            return Err(Error::Value(format!(
                "Scalar tensor block must be 0D, got shape {}",
                size_repr(&shape)
            )));
        }
        first_value(block)
    }

    // ------------------------------------------------------------------
    //   Text forms
    // ------------------------------------------------------------------

    /// The multiline summary that is the text form of the tensor in Python,
    /// listing the first nine blocks in display order.
    ///
    /// # Errors
    ///
    /// The errors of [`Tensor::norm`], and [`Error::Runtime`] when libtorch
    /// cannot read a block.
    pub fn summary(&self) -> Result<String> {
        display::tensor_summary(self, Rows::Leading)
    }

    /// The summary listing the blocks of the given 1-based positions in
    /// display order, all of them, the prototype's `show`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::summary`], and the errors of [`Tensor::key`].
    pub fn summary_of(&self, block_ids: &[usize]) -> Result<String> {
        display::tensor_summary(self, Rows::Selected(block_ids))
    }

    // ------------------------------------------------------------------
    //   Dtype and device
    // ------------------------------------------------------------------

    /// The real part, of the real dtype of the same precision.
    ///
    /// A real tensor is returned as it is, sharing its blocks.
    ///
    /// # Errors
    ///
    /// As [`Tensor::imag`].
    pub fn real(&self) -> Result<Self> {
        if !is_complex(self.kind) {
            return Ok(self.clone());
        }
        self.split_complex(Part::Real)
    }

    /// The imaginary part, of the real dtype of the same precision; zeros for
    /// a real tensor, as in `NumPy`.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for complex weights with a non-zero imaginary part,
    /// which a single component cannot split, and [`Error::Runtime`] when
    /// libtorch cannot split a block.
    pub fn imag(&self) -> Result<Self> {
        self.split_complex(Part::Imag)
    }

    /// The real or imaginary part.
    fn split_complex(&self, part: Part) -> Result<Self> {
        let complex = is_complex(self.kind);
        // A block is stored as sum_c data[..., c] * weights[c, :], whose real
        // part is Re(R)Re(W) - Im(R)Im(W): two component terms, where the
        // split below writes the first one alone.
        if complex && let Some(intw) = &self.intw {
            for (key, bridge) in intw {
                let weights = bridge.weights();
                if is_complex(weights.kind()) && truth(&weights.f_imag()?.f_ne(0)?.f_any()?)? {
                    return Err(Error::Value(format!(
                        "Intertwiner weights for block {} have a non-zero imaginary part, which \
                         the single-component split used here cannot represent",
                        tuple_repr(key)
                    )));
                }
            }
        }

        let data = map_blocks(&self.data, |block| match part {
            Part::Real => Ok(block.f_real()?.f_contiguous()?),
            Part::Imag if complex => Ok(block.f_imag()?.f_contiguous()?),
            Part::Imag => Ok(block.f_zeros_like()?),
        })?;
        let intw = match &self.intw {
            Some(intw) if complex => Some(map_bridges(intw, |bridge| {
                let weights = bridge.weights();
                if !is_complex(weights.kind()) {
                    return Ok(bridge.clone());
                }
                Bridge::new(bridge.cgspec().clone(), weights.f_real()?.f_contiguous()?)
            })?),
            intw => intw.clone(),
        };
        Ok(Self::assemble(
            self.indices.clone(),
            self.itags.clone(),
            data,
            intw,
            real_kind_for(self.kind),
            self.label.clone(),
        ))
    }

    /// The device of the blocks, which they share; `None` without blocks.
    #[must_use]
    pub fn device(&self) -> Option<Device> {
        self.data.values().next().map(Dense::device)
    }

    /// Check that the dtype can be cast to `kind`.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for a cast from a complex dtype to a real one, which
    /// would discard the imaginary part; [`Tensor::real`] and
    /// [`Tensor::imag`] select one explicitly.
    pub fn check_cast(&self, kind: Kind) -> Result<()> {
        if is_complex(self.kind) && !is_complex(kind) {
            return Err(Error::Value(format!(
                "Casting torch.{} to torch.{} would discard the imaginary part; use .real or \
                 .imag to select one explicitly",
                kind_name(self.kind),
                kind_name(kind)
            )));
        }
        Ok(())
    }

    /// The tensor on `device` with the dtype `kind`, or the single precision
    /// of `kind` on MPS.
    ///
    /// A tensor already there shares its blocks.
    ///
    /// # Errors
    ///
    /// The error of [`Tensor::check_cast`], and [`Error::Runtime`] when
    /// libtorch cannot move a block.
    pub fn to(&self, device: Device, kind: Kind) -> Result<Self> {
        self.check_cast(kind)?;
        let kind = normalize_kind_for_device(kind, device);
        if self.device().is_none_or(|current| current == device) && kind == self.kind {
            return Ok(self.clone());
        }
        let data = map_blocks(&self.data, |block| {
            Ok(block.f_to_device_(device, kind, false, false)?)
        })?;
        let intw = self
            .intw
            .as_ref()
            .map(|intw| map_bridges(intw, |bridge| bridge.to(device, kind)))
            .transpose()?;
        Ok(Self::assemble(
            self.indices.clone(),
            self.itags.clone(),
            data,
            intw,
            kind,
            self.label.clone(),
        ))
    }

    /// The tensor with its blocks and weights cast to `kind` where they are.
    fn cast(&self, kind: Kind) -> Result<Cow<'_, Self>> {
        if kind == self.kind {
            return Ok(Cow::Borrowed(self));
        }
        Ok(Cow::Owned(
            self.to(self.device().unwrap_or(Device::Cpu), kind)?,
        ))
    }

    // ------------------------------------------------------------------
    //   Autograd
    // ------------------------------------------------------------------

    /// Whether every block tracks gradients; `false` without blocks.
    #[must_use]
    pub fn requires_grad(&self) -> bool {
        !self.data.is_empty() && self.data.values().all(Dense::requires_grad)
    }

    /// Make every block track gradients, or stop doing so.
    ///
    /// # Errors
    ///
    /// [`Error::Runtime`] when libtorch refuses, as for a block of an integer
    /// dtype or one computed from others.
    pub fn set_requires_grad(&mut self, value: bool) -> Result<()> {
        for block in self.data.values_mut() {
            let _ = block.f_requires_grad_(value)?;
        }
        Ok(())
    }

    /// Backpropagate from a tensor without indices of one element.
    ///
    /// The gradient of the element is implicitly one, which only a real
    /// floating-point element admits.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for a tensor with indices or a block of more than one
    /// element, [`Error::Key`] without a block, and [`Error::Runtime`] for an
    /// element of another dtype, worded as `torch.Tensor.backward` refuses
    /// it, and when libtorch cannot backpropagate.
    pub fn backward(&self) -> Result<()> {
        if !self.is_scalar() {
            return Err(Error::Value(format!(
                "backward() can only be called on scalars (0D tensors), got {} indices",
                self.indices.len()
            )));
        }
        let block = self.block_of(SCALAR_KEY)?;
        if block.numel() != 1 {
            return Err(Error::Value(format!(
                "backward() requires a scalar tensor with 1 element, got {} elements",
                block.numel()
            )));
        }
        if !is_floating_point(block.kind()) {
            return Err(Error::Runtime(format!(
                "grad can be implicitly created only for real scalar outputs but got torch.{}",
                kind_name(block.kind())
            )));
        }
        Ok(block.f_backward()?)
    }

    // ------------------------------------------------------------------
    //   Norm, copies, and access by position
    // ------------------------------------------------------------------

    /// The Frobenius norm of the tensor.
    ///
    /// An Abelian tensor sums the squared moduli of its blocks. A generic
    /// tensor sums `Tr(W† R† R W)` over its blocks `R` and weights `W`, which
    /// is the squared norm of the block the two expand to.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for a generic tensor without intertwiners,
    /// [`Error::Key`] for a block without its intertwiner, and
    /// [`Error::Runtime`] when libtorch cannot compute on a block.
    pub fn norm(&self) -> Result<f64> {
        let mut total: Option<Dense> = None;
        let abelian = self
            .indices
            .first()
            .is_none_or(|first| first.group().is_abelian());
        for (key, block) in &self.data {
            let term = if abelian {
                block
                    .f_abs()?
                    .f_pow_tensor_scalar(2_i64)?
                    .f_sum(None::<Kind>)?
            } else {
                let weights = self.bridge_of(key)?.weights();
                let flat = block.f_flatten(0, -2)?;
                let gram = flat.f_tr()?.f_conj()?.f_matmul(&flat)?;
                weights
                    .f_conj()?
                    .f_mul(&gram.f_matmul(weights)?)?
                    .f_sum(None::<Kind>)?
                    .f_real()?
            };
            total = Some(match total {
                Some(total) => total.f_add(&term)?,
                // The prototype starts the generic sum from the float `0.0`,
                // which turns a negative zero positive.
                None if abelian => term,
                None => term.f_add_scalar(0.0)?,
            });
        }
        match total {
            Some(total) => Ok(total.f_sqrt()?.f_double_value(&[])?),
            None => Ok(0.0),
        }
    }

    /// The tensor with copies of its blocks and weights, the prototype's
    /// `clone`.
    ///
    /// # Errors
    ///
    /// [`Error::Runtime`] when libtorch cannot copy a block.
    pub fn deep_clone(&self) -> Result<Self> {
        let data = map_blocks(&self.data, deep_copy)?;
        let intw = self
            .intw
            .as_ref()
            .map(|intw| map_bridges(intw, Bridge::deep_clone))
            .transpose()?;
        Ok(Self::assemble(
            self.indices.clone(),
            self.itags.clone(),
            data,
            intw,
            self.kind,
            self.label.clone(),
        ))
    }

    /// The keys in display order: sorted by their text, `str` of the tuple
    /// in Python.
    #[must_use]
    pub fn sorted_keys(&self) -> &[BlockKey] {
        self.sorted_keys.get_or_init(|| {
            let mut keys: Vec<BlockKey> = self.data.keys().cloned().collect();
            keys.sort_by_cached_key(|key| tuple_repr(key));
            keys
        })
    }

    /// The key of the block at the 1-based position `i` in display order.
    ///
    /// # Errors
    ///
    /// [`Error::Index`] for a position out of range.
    pub fn key(&self, i: usize) -> Result<&BlockKey> {
        let keys = self.sorted_keys();
        i.checked_sub(1)
            .and_then(|position| keys.get(position))
            .ok_or_else(|| {
                Error::Index(format!("Block index {i} out of range [1, {}]", keys.len()))
            })
    }

    /// The block at the 1-based position `i` in display order.
    ///
    /// # Errors
    ///
    /// As [`Tensor::key`].
    pub fn block(&self, i: usize) -> Result<&Dense> {
        self.block_of(self.key(i)?)
    }

    /// The group of the indices.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for a tensor without indices.
    pub fn group(&self) -> Result<&SymmetryGroup> {
        self.indices
            .first()
            .map(Index::group)
            .ok_or_else(|| Error::Value("Scalar tensor has no symmetry group".to_owned()))
    }

    // ------------------------------------------------------------------
    //   In-place edits
    // ------------------------------------------------------------------

    /// Replace every block with standard normal samples from `sampler`,
    /// drawn as [`Tensor::random`] draws them for the dtype of the tensor.
    ///
    /// # Errors
    ///
    /// The errors of `sampler`, and [`Error::Runtime`] when libtorch cannot
    /// assemble a complex block.
    pub fn rand_fill<E: From<Error>>(
        &mut self,
        mut sampler: impl FnMut(&[i64], Kind, Device) -> std::result::Result<Dense, E>,
    ) -> std::result::Result<(), E> {
        let Some(device) = self.device() else {
            return Ok(());
        };
        let kind = self.kind;
        for block in self.data.values_mut() {
            *block = random_block(&block.size(), kind, device, &mut sampler)?;
        }
        Ok(())
    }

    /// Insert a trivial index, of the neutral charge and dimension one, at
    /// `position`, tagged `itag` or [`DEFAULT_ITAG`].
    ///
    /// Each block gains an axis of size one, and each intertwiner an edge, by
    /// [`Bridge::insert_edge`].
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for a position past the last index or a tensor
    /// without indices, and the errors of [`Bridge::insert_edge`].
    pub fn insert_index(
        &mut self,
        position: usize,
        direction: Direction,
        itag: Option<String>,
    ) -> Result<()> {
        let n = self.indices.len();
        if position > n {
            return Err(insert_position_out_of_range(position, n));
        }
        let group = self
            .group()
            .map_err(|_| Error::Value("Cannot insert index into scalar tensor".to_owned()))?;
        let neutral = group.neutral();
        let index = Index::new(
            direction,
            group.clone(),
            vec![Sector::from_parts(neutral.clone(), 1)],
        )?;
        let axis = axis(position)?;
        let rekey = |key: &BlockKey| -> Result<BlockKey> {
            check_key_length(key.len(), n)?;
            let mut key = key.to_vec();
            key.insert(position, neutral.clone());
            Ok(key.into())
        };
        let data = rekey_blocks(&self.data, &rekey, |block| Ok(block.f_unsqueeze(axis)?))?;
        let intw = self
            .intw
            .as_ref()
            .map(|intw| {
                rekey_bridges(intw, &rekey, |bridge| {
                    bridge.insert_edge(position, direction)
                })
            })
            .transpose()?;

        self.indices.insert(position, index);
        self.itags
            .insert(position, itag.unwrap_or_else(|| DEFAULT_ITAG.to_owned()));
        self.set_data(data);
        self.intw = intw;
        Ok(())
    }

    /// Remove the trivial index at `position`, the inverse of
    /// [`Tensor::insert_index`].
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for a position out of range, a tensor that would be
    /// left with one index, or an index that is not a single sector of the
    /// neutral charge and dimension one, and the errors of
    /// [`Bridge::remove_edge`].
    pub fn squeeze(&mut self, position: usize) -> Result<()> {
        let n = self.indices.len();
        if position >= n {
            return Err(squeeze_position_out_of_range(position, n));
        }
        if n == 2 {
            return Err(Error::Value(format!(
                "Squeezing index at position {position} would leave 1 index, which is not a \
                 valid tensor state (must have 0 or ≥2 indices)."
            )));
        }
        let neutral = self.indices[0].group().neutral();
        let trivial = matches!(
            self.indices[position].sectors(),
            [sector] if sector.charge() == &neutral && sector.dim() == 1
        );
        if !trivial {
            return Err(Error::Value(format!(
                "Index at position {position} is not trivial: expected a single sector with \
                 neutral charge {neutral} and dimension 1."
            )));
        }
        let axis = axis(position)?;
        let rekey = |key: &BlockKey| -> Result<BlockKey> {
            check_key_length(key.len(), n)?;
            let mut key = key.to_vec();
            key.remove(position);
            Ok(key.into())
        };
        let data = rekey_blocks(&self.data, &rekey, |block| Ok(block.f_squeeze_dim(axis)?))?;
        let intw = self
            .intw
            .as_ref()
            .map(|intw| rekey_bridges(intw, &rekey, |bridge| bridge.remove_edge(position)))
            .transpose()?;

        self.indices.remove(position);
        self.itags.remove(position);
        self.set_data(data);
        self.intw = intw;
        Ok(())
    }

    /// Remove from each index the sectors that no block uses.
    ///
    /// # Errors
    ///
    /// The errors of [`Index::new`], which a valid index does not raise.
    pub fn normalize_sectors(&mut self) -> Result<()> {
        self.indices = prune_unused_sectors(&self.indices, &self.data)?;
        Ok(())
    }

    /// Remove the blocks that are negligible against the norm of the tensor,
    /// then the sectors that no remaining block uses.
    ///
    /// A block goes when the largest modulus of its entries, or for a
    /// generic tensor of its weights, is at most `eps` times the norm;
    /// `eps` defaults to the machine epsilon of `float64`. Sectors are pruned
    /// only when blocks remain, and an index that would be left without
    /// sectors keeps them all.
    ///
    /// # Errors
    ///
    /// The errors of [`Tensor::norm`], and [`Error::Runtime`] when libtorch
    /// cannot reduce a block, as for an empty one.
    pub fn trim_zero_blocks(&mut self, eps: Option<f64>) -> Result<()> {
        let threshold = eps.unwrap_or(f64::EPSILON) * self.norm()?;
        let mut negligible = Vec::new();
        for (key, block) in &self.data {
            let weights_zero = match self.intw.as_ref().and_then(|intw| intw.get(key)) {
                Some(bridge) => max_modulus(bridge.weights())? <= threshold,
                None => false,
            };
            if max_modulus(block)? <= threshold || weights_zero {
                negligible.push(key.clone());
            }
        }
        for key in &negligible {
            self.data_mut().shift_remove(key);
            if let Some(intw) = &mut self.intw {
                intw.shift_remove(key);
            }
        }
        if self.indices.is_empty() || self.data.is_empty() {
            return Ok(());
        }

        let present = charges_per_axis(&self.indices, &self.data);
        let mut indices = Vec::with_capacity(self.indices.len());
        for (index, present) in self.indices.iter().zip(&present) {
            let sectors: Vec<Sector> = index
                .sectors()
                .iter()
                .filter(|sector| present.contains(sector.charge()))
                .cloned()
                .collect();
            indices.push(if sectors.is_empty() {
                index.clone()
            } else {
                Index::new(index.direction(), index.group().clone(), sectors)?
            });
        }
        self.indices = indices;
        Ok(())
    }

    /// Canonicalize the intertwiners of a generic tensor, absorbing the
    /// difference into the blocks, then drop linearly dependent components.
    ///
    /// A tensor of two indices folds the components of each block into one
    /// whose weight is `sqrt(irrep_dim(q))` for the charge `q` of its first
    /// index, sharing one bridge of that weight per key by
    /// [`canonical_bridge`]. A tensor of more indices normalizes each row of
    /// the weights to unit norm, and each block is then compressed by
    /// [`block_compress`] with `cutoff`. Either way a second call changes
    /// nothing up to rounding. A tensor without intertwiners is left alone.
    ///
    /// # Errors
    ///
    /// [`Error::Key`] for an intertwiner without its block, the errors of the
    /// group's `irrep_dim`, [`canonical_bridge`], [`Bridge::new`], and
    /// [`block_compress`], and [`Error::Runtime`] when libtorch cannot
    /// rescale a block.
    pub fn regularize(&mut self, cutoff: f64) -> Result<()> {
        let (Some(intw), Some(first), Some(device)) =
            (&self.intw, self.indices.first(), self.device())
        else {
            return Ok(());
        };
        let group = first.group();
        let kind = self.kind;
        let mut data = shallow(&self.data);
        let mut intw = intw.clone();
        // An intertwiner without its block marks a malformed tensor; reject it
        // before any block is rescaled.
        if let Some(key) = intw.keys().find(|key| !data.contains_key(*key)) {
            return Err(Error::Key(tuple_repr(key)));
        }

        for (key, block) in &mut data {
            let Some(bridge) = intw.get_mut(key) else {
                continue;
            };
            let weights = bridge.weights();
            if self.indices.len() == 2 {
                let charge = key.first().ok_or_else(|| {
                    Error::Value("Key length does not match number of indices".to_owned())
                })?;
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "irrep dimensions are far below 2^53, as Python's float() takes them"
                )]
                let target = (group.irrep_dim(charge)? as f64).sqrt();
                let factors = weights.f_select(1, 0)?.f_div_scalar(target)?;
                // A shared canonical bridge, never written to, in place of
                // writing into this one.
                *bridge = canonical_bridge(bridge.cgspec(), target, 1, kind, device)?;
                *block = block
                    .f_mul(&factors)?
                    .f_sum_dim_intlist(-1_i64, true, None::<Kind>)?;
            } else {
                // The moduli leave the norms unchanged, and MPS has no
                // complex kernel for the norm.
                let rows = if is_complex(kind) {
                    weights.f_abs()?
                } else {
                    weights.shallow_clone()
                };
                let norms = rows.f_linalg_norm(2.0, 1_i64, false, None::<Kind>)?;
                let safe_norms = norms.f_clamp_min(1e-12)?;
                let normalized = weights.f_div(&safe_norms.f_unsqueeze(1)?)?;
                *bridge = Bridge::new(bridge.cgspec().clone(), normalized)?;
                *block = block.f_mul(&norms)?;
                if let Some((compressed, reduced)) = block_compress(block, bridge, cutoff)? {
                    *block = compressed;
                    *bridge = reduced;
                }
            }
        }
        self.data = data;
        self.intw = Some(intw);
        Ok(())
    }

    /// Invert the indices at `positions`: reverse each direction and take
    /// the dual of each charge, in the indices and in the keys. The blocks
    /// are unchanged, and the intertwiners invert their edges there by
    /// [`Bridge::invert_edges`], without a phase.
    ///
    /// A position listed twice is inverted twice.
    ///
    /// # Errors
    ///
    /// [`Error::Index`] for a position out of range, the errors of the
    /// group's `dual`, and those of [`Bridge::invert_edges`].
    pub fn invert(&mut self, positions: &[usize]) -> Result<()> {
        let n = self.indices.len();
        if let Some(&position) = positions.iter().find(|&&position| position >= n) {
            return Err(invert_position_out_of_range(position, n));
        }
        let Some(first) = self.indices.first() else {
            return Ok(());
        };
        let group = first.group().clone();
        let mut indices = self.indices.clone();
        for &position in positions {
            indices[position] = indices[position].dual()?;
        }
        let rekey = |key: &BlockKey| -> Result<BlockKey> {
            check_key_length(key.len(), n)?;
            let mut key = key.to_vec();
            for &position in positions {
                key[position] = group.dual(&key[position])?;
            }
            Ok(key.into())
        };
        let data = rekey_blocks(&self.data, &rekey, |block| Ok(block.shallow_clone()))?;
        let intw = self
            .intw
            .as_ref()
            .map(|intw| rekey_bridges(intw, &rekey, |bridge| bridge.invert_edges(positions)))
            .transpose()?;

        self.indices = indices;
        self.set_data(data);
        self.intw = intw;
        Ok(())
    }

    /// Rename the tags found in `mapping`, leaving the others.
    pub fn retag_map(&mut self, mapping: &HashMap<String, String>) {
        for itag in &mut self.itags {
            if let Some(renamed) = mapping.get(itag) {
                itag.clone_from(renamed);
            }
        }
    }

    /// Set the tag at each of `axes` to the tag at the same place in `tags`.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] when `axes` and `tags` differ in length, and
    /// [`Error::Index`] for an axis out of range.
    pub fn retag_axes(&mut self, axes: &[usize], tags: &[String]) -> Result<()> {
        if axes.len() != tags.len() {
            return Err(Error::Value(
                "Number of axes must match number of new tags".to_owned(),
            ));
        }
        if axes.iter().any(|&axis| axis >= self.itags.len()) {
            return Err(Error::Index(
                "Index position (axis) out of range".to_owned(),
            ));
        }
        for (&axis, tag) in axes.iter().zip(tags) {
            self.itags[axis].clone_from(tag);
        }
        Ok(())
    }

    /// Replace every tag.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for a number of tags other than that of the indices.
    pub fn retag_all(&mut self, tags: Vec<String>) -> Result<()> {
        if tags.len() != self.itags.len() {
            return Err(Error::Value(format!(
                "Number of new tags ({}) must match number of indices ({})",
                tags.len(),
                self.itags.len()
            )));
        }
        self.itags = tags;
        Ok(())
    }

    // ------------------------------------------------------------------
    //   Comparison and arithmetic
    // ------------------------------------------------------------------

    /// Whether two tensors have equal indices, keys, dtypes, and blocks, and
    /// equal intertwiners or none, compared exactly.
    ///
    /// # Errors
    ///
    /// [`Error::Runtime`] when libtorch cannot compare two blocks, as on
    /// different devices.
    pub fn equal(&self, other: &Self) -> Result<bool> {
        if self.indices != other.indices
            || self.data.len() != other.data.len()
            || !self.data.keys().all(|key| other.data.contains_key(key))
            || self.intw.is_some() != other.intw.is_some()
            || self.kind != other.kind
        {
            return Ok(false);
        }
        for (key, block) in &self.data {
            if !block.f_equal(&other.data[key])? {
                return Ok(false);
            }
        }
        if let (Some(intw), Some(others)) = (&self.intw, &other.intw) {
            for (key, bridge) in intw {
                match others.get(key) {
                    Some(other) if bridge.equal(other)? => {}
                    _ => return Ok(false),
                }
            }
        }
        Ok(true)
    }

    /// The sum of two tensors, of their promoted dtype, over the union of
    /// their sectors and keys.
    ///
    /// A block of one tensor alone is shared. Two generic blocks add by
    /// [`block_add`], and the sum is compressed by [`block_compress`].
    ///
    /// # Errors
    ///
    /// The errors of [`promote_kinds`], [`Error::Value`] for tensors of
    /// different numbers of indices, or of different groups or directions,
    /// the errors of [`union_indices`], [`block_add`], and
    /// [`block_compress`], and [`Error::Runtime`] when libtorch cannot add
    /// two blocks.
    pub fn add(&self, other: &Self) -> Result<Self> {
        self.combine(other, Sign::Plus)
    }

    /// The difference of two tensors, as [`Tensor::add`] makes the sum.
    ///
    /// # Errors
    ///
    /// As [`Tensor::add`].
    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.combine(other, Sign::Minus)
    }

    /// The sum or difference of two tensors.
    fn combine(&self, other: &Self, sign: Sign) -> Result<Self> {
        let kind = promote_kinds(self.kind, other.kind)?;
        let (a, b) = (self.cast(kind)?, other.cast(kind)?);
        let apply = |x: &Dense, y: &Dense| -> Result<Dense> {
            Ok(match sign {
                Sign::Plus => x.f_add(y)?,
                Sign::Minus => x.f_sub(y)?,
            })
        };

        if a.is_scalar() && b.is_scalar() {
            let block = apply(a.block_of(SCALAR_KEY)?, b.block_of(SCALAR_KEY)?)?;
            let data = Blocks::from([(BlockKey::default(), block)]);
            return Ok(Self::assemble(
                Vec::new(),
                Vec::new(),
                data,
                None,
                kind,
                a.label.clone(),
            ));
        }
        if a.indices.len() != b.indices.len() {
            return Err(Error::Value(
                "Cannot add/sub tensors with different order".to_owned(),
            ));
        }
        if a.indices
            .iter()
            .zip(&b.indices)
            .any(|(x, y)| x.group() != y.group() || x.direction() != y.direction())
        {
            return Err(Error::Value(
                "Indices groups and directions must match".to_owned(),
            ));
        }
        let indices = a
            .indices
            .iter()
            .zip(&b.indices)
            .map(|(x, y)| union_indices(x, y))
            .collect::<Result<Vec<_>>>()?;
        let keys = a
            .data
            .keys()
            .chain(b.data.keys().filter(|key| !a.data.contains_key(*key)));

        let mut data = Blocks::new();
        let generic = a
            .indices
            .first()
            .is_some_and(|first| !first.group().is_abelian());
        if !generic {
            for key in keys {
                let block = match (a.data.get(key), b.data.get(key)) {
                    (Some(x), Some(y)) => apply(x, y)?,
                    (Some(x), None) => x.shallow_clone(),
                    (None, Some(y)) => match sign {
                        Sign::Plus => y.shallow_clone(),
                        Sign::Minus => y.f_neg()?,
                    },
                    (None, None) => continue,
                };
                data.insert(key.clone(), block);
            }
            return Ok(Self::assemble(
                indices,
                a.itags.clone(),
                data,
                None,
                kind,
                a.label.clone(),
            ));
        }

        let mut intw = Intertwiners::new();
        for key in keys {
            let block_a = a.data.get(key);
            let negated = match (b.data.get(key), sign) {
                (Some(y), Sign::Minus) => Some(y.f_neg()?),
                _ => None,
            };
            let block_b = negated.as_ref().or_else(|| b.data.get(key));
            let bridge_a = block_a.map(|_| a.bridge_of(key)).transpose()?;
            let bridge_b = block_b.map(|_| b.bridge_of(key)).transpose()?;
            let (block, bridge) = block_add(
                block_a.zip(bridge_a),
                block_b.zip(bridge_b),
                DEFAULT_RTOL,
                DEFAULT_ATOL,
            )?;
            let (block, bridge) =
                block_compress(&block, &bridge, DEFAULT_CUTOFF)?.unwrap_or((block, bridge));
            data.insert(key.clone(), block);
            intw.insert(key.clone(), bridge);
        }
        Ok(Self::assemble(
            indices,
            a.itags.clone(),
            data,
            Some(intw),
            kind,
            a.label.clone(),
        ))
    }

    /// The tensor scaled by `scalar`, of the dtype [`scalar_result_kind`]
    /// gives.
    ///
    /// The blocks multiply as torch multiplies a tensor by a Python number,
    /// after a cast to that dtype for a complex `scalar`. The weights of the
    /// intertwiners are cast with the blocks.
    ///
    /// # Errors
    ///
    /// The errors of [`scalar_result_kind`], and [`Error::Runtime`] when
    /// libtorch cannot scale a block or cast the weights.
    pub fn mul(&self, scalar: Scalar) -> Result<Self> {
        let kind = scalar_result_kind(self.kind, scalar)?;
        let data = match scalar {
            Scalar::Int(value) => map_blocks(&self.data, |block| Ok(block.f_mul_scalar(value)?))?,
            Scalar::Float(value) => map_blocks(&self.data, |block| Ok(block.f_mul_scalar(value)?))?,
            // libtorch has neither a boolean nor a complex scalar. A 0-dim
            // boolean tensor promotes as a Python `bool` does; a complex
            // factor multiplies blocks cast to the dtype of the outcome.
            Scalar::Bool(value) => {
                let factor = scalar_block(Scalar::Bool(value), Kind::Bool, Device::Cpu)?;
                map_blocks(&self.data, |block| Ok(block.f_mul(&factor)?))?
            }
            Scalar::Complex { .. } => {
                let factor = scalar_block(scalar, kind, Device::Cpu)?;
                map_blocks(&self.data, |block| {
                    Ok(block.f_to_kind(kind)?.f_mul(&factor)?)
                })?
            }
        };
        let intw = self
            .intw
            .as_ref()
            .map(|intw| map_bridges(intw, |bridge| bridge.to(bridge.device(), kind)))
            .transpose()?;
        Ok(Self::assemble(
            self.indices.clone(),
            self.itags.clone(),
            data,
            intw,
            kind,
            self.label.clone(),
        ))
    }

    /// The negated tensor, scaled by `-1`.
    ///
    /// # Errors
    ///
    /// As [`Tensor::mul`].
    pub fn neg(&self) -> Result<Self> {
        self.mul(Scalar::Int(-1))
    }

    // ------------------------------------------------------------------
    //   Structural operations
    // ------------------------------------------------------------------

    /// The conjugate tensor: complex blocks conjugated, as views, every
    /// direction reversed, and every intertwiner conjugated by
    /// [`Bridge::conj`].
    ///
    /// # Errors
    ///
    /// The errors of [`Bridge::conj`], and [`Error::Runtime`] when libtorch
    /// cannot conjugate a block.
    pub fn conj(&self) -> Result<Self> {
        let data = if is_complex(self.kind) {
            map_blocks(&self.data, |block| Ok(block.f_conj()?))?
        } else {
            shallow(&self.data)
        };
        let indices = self.indices.iter().map(Index::flip).collect();
        let intw = self
            .intw
            .as_ref()
            .map(|intw| map_bridges(intw, Bridge::conj))
            .transpose()?;
        Ok(Self::assemble(
            indices,
            self.itags.clone(),
            data,
            intw,
            self.kind,
            self.label.clone(),
        ))
    }

    /// The tensor with its axes in the given order, whose blocks are views.
    ///
    /// A generic block keeps its trailing component axis last, and each
    /// intertwiner takes the R-symbol of the permutation into its weights.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] when `order` is not a permutation of the axes, the
    /// errors of [`compute_rsymbol`], and [`Error::Runtime`] when libtorch
    /// cannot permute a block.
    pub fn permute(&self, order: &[usize]) -> Result<Self> {
        let n = self.indices.len();
        let mut sorted = order.to_vec();
        sorted.sort_unstable();
        if !sorted.iter().copied().eq(0..n) {
            return Err(Error::Value("Invalid permutation order".to_owned()));
        }
        let indices = order.iter().map(|&i| self.indices[i].clone()).collect();
        let itags = order
            .iter()
            .map(|&i| self.itags.get(i).cloned().unwrap_or_default())
            .collect();
        let mut dims = order.iter().map(|&i| axis(i)).collect::<Result<Vec<_>>>()?;
        if self.intw.is_some() {
            dims.push(axis(n)?);
        }
        let rekey = |key: &BlockKey| -> Result<BlockKey> {
            check_key_length(key.len(), n)?;
            Ok(order.iter().map(|&i| key[i].clone()).collect())
        };
        let data = rekey_blocks(&self.data, &rekey, |block| Ok(block.f_permute(&dims)?))?;
        let intw = self
            .intw
            .as_ref()
            .map(|intw| {
                rekey_bridges(intw, &rekey, |bridge| {
                    let (r, cgspec) = compute_rsymbol(bridge, order)?;
                    Bridge::new(cgspec, bridge.weights().f_matmul(&r)?)
                })
            })
            .transpose()?;
        Ok(Self::assemble(
            indices,
            itags,
            data,
            intw,
            self.kind,
            self.label.clone(),
        ))
    }

    /// The tensor with its axes reversed, by [`Tensor::permute`].
    ///
    /// # Errors
    ///
    /// As [`Tensor::permute`].
    pub fn transpose(&self) -> Result<Self> {
        let order: Vec<usize> = (0..self.indices.len()).rev().collect();
        self.permute(&order)
    }

    // ------------------------------------------------------------------
    //   Helpers
    // ------------------------------------------------------------------

    /// The block of `key`.
    fn block_of(&self, key: &[Charge]) -> Result<&Dense> {
        self.data
            .get(key)
            .ok_or_else(|| Error::Key(tuple_repr(key)))
    }

    /// The intertwiner of the block of `key`.
    fn bridge_of(&self, key: &[Charge]) -> Result<&Bridge> {
        self.intw
            .as_ref()
            .ok_or_else(|| Error::Value(MISSING_INTW.to_owned()))?
            .get(key)
            .ok_or_else(|| Error::Key(tuple_repr(key)))
    }
}

/// The part of a complex tensor [`Tensor::split_complex`] takes.
#[derive(Clone, Copy)]
enum Part {
    Real,
    Imag,
}

/// The operation [`Tensor::combine`] applies.
#[derive(Clone, Copy)]
enum Sign {
    Plus,
    Minus,
}

/// The tensors cast to their common dtype, the one torch promotes all of
/// theirs to, as the prototype's `promote_tensors` casts them.
///
/// A tensor of that dtype is borrowed as it is, so operands that already
/// agree are neither cast nor copied.
///
/// # Errors
///
/// The errors of [`promote_kinds`], and those of [`Tensor::to`] for a cast.
pub fn promote_tensors<'a>(tensors: &[&'a Tensor]) -> Result<Vec<Cow<'a, Tensor>>> {
    let Some((first, others)) = tensors.split_first() else {
        return Ok(Vec::new());
    };
    let kind = others
        .iter()
        .try_fold(first.kind, |kind, tensor| promote_kinds(kind, tensor.kind))?;
    tensors.iter().map(|&tensor| tensor.cast(kind)).collect()
}

/// The indices with the sectors whose charges no key uses removed; every
/// sector when there are no keys.
///
/// # Errors
///
/// The errors of [`Index::new`], which the sectors of a valid index do not
/// raise.
pub(crate) fn prune_unused_sectors(indices: &[Index], data: &Blocks) -> Result<Vec<Index>> {
    let present = charges_per_axis(indices, data);
    indices
        .iter()
        .zip(&present)
        .map(|(index, present)| {
            let sectors = index
                .sectors()
                .iter()
                .filter(|sector| present.contains(sector.charge()))
                .cloned()
                .collect();
            Index::new(index.direction(), index.group().clone(), sectors)
        })
        .collect()
}

/// The charges the keys use at each axis of `indices`.
fn charges_per_axis<'a>(indices: &[Index], data: &'a Blocks) -> Vec<HashSet<&'a Charge>> {
    let mut present = vec![HashSet::new(); indices.len()];
    for key in data.keys() {
        for (charges, charge) in present.iter_mut().zip(key.iter()) {
            charges.insert(charge);
        }
    }
    present
}

/// Check the structure common to every tensor: no single index, one tag per
/// index, and one group for all indices.
pub(crate) fn check_structure(indices: &[Index], num_itags: usize) -> Result<()> {
    if indices.len() == 1 {
        return Err(Error::Value(
            "Tensors with exactly 1 index cannot properly enforce symmetry constraints. Use 0 \
             indices for scalars or >= 2 indices for tensors."
                .to_owned(),
        ));
    }
    if num_itags != indices.len() {
        return Err(Error::Value(format!(
            "Number of itags ({num_itags}) must match number of indices ({})",
            indices.len()
        )));
    }
    if let Some(first) = indices.first() {
        let group = first.group();
        if let Some((i, index)) = indices
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, index)| index.group() != group)
        {
            return Err(Error::Value(format!(
                "All indices must share the same symmetry group. Index 0 has {}, but index {i} \
                 has {}",
                group.class_name(),
                index.group().class_name()
            )));
        }
    }
    Ok(())
}

/// References to each of `indices`, as the functions of [`crate::blocks`]
/// take them.
fn index_refs(indices: &[Index]) -> Vec<&Index> {
    indices.iter().collect()
}

/// The blocks, sharing their storage.
fn shallow(data: &Blocks) -> Blocks {
    data.iter()
        .map(|(key, block)| (key.clone(), block.shallow_clone()))
        .collect()
}

/// The blocks, each transformed by `f`, under their keys.
fn map_blocks(data: &Blocks, f: impl Fn(&Dense) -> Result<Dense>) -> Result<Blocks> {
    data.iter()
        .map(|(key, block)| Ok((key.clone(), f(block)?)))
        .collect()
}

/// The intertwiners, each transformed by `f`, under their keys.
fn map_bridges(intw: &Intertwiners, f: impl Fn(&Bridge) -> Result<Bridge>) -> Result<Intertwiners> {
    intw.iter()
        .map(|(key, bridge)| Ok((key.clone(), f(bridge)?)))
        .collect()
}

/// The blocks, each transformed by `f`, under the keys `rekey` gives.
fn rekey_blocks(
    data: &Blocks,
    rekey: &dyn Fn(&BlockKey) -> Result<BlockKey>,
    f: impl Fn(&Dense) -> Result<Dense>,
) -> Result<Blocks> {
    data.iter()
        .map(|(key, block)| Ok((rekey(key)?, f(block)?)))
        .collect()
}

/// The intertwiners, each transformed by `f`, under the keys `rekey` gives.
fn rekey_bridges(
    intw: &Intertwiners,
    rekey: &dyn Fn(&BlockKey) -> Result<BlockKey>,
    f: impl Fn(&Bridge) -> Result<Bridge>,
) -> Result<Intertwiners> {
    intw.iter()
        .map(|(key, bridge)| Ok((rekey(key)?, f(bridge)?)))
        .collect()
}

/// A block of standard normal samples from `sampler`, as the prototype draws
/// one for `kind`.
fn random_block<E: From<Error>>(
    shape: &[i64],
    kind: Kind,
    device: Device,
    sampler: &mut impl FnMut(&[i64], Kind, Device) -> std::result::Result<Dense, E>,
) -> std::result::Result<Dense, E> {
    if !is_complex(kind) {
        return sampler(shape, kind, device);
    }
    let part = if kind == Kind::ComplexDouble {
        Kind::Double
    } else {
        Kind::Float
    };
    let real = sampler(shape, part, device)?;
    let imag = sampler(shape, part, device)?;
    Ok(Dense::f_complex(&real, &imag).map_err(Error::from)?)
}

/// `block`, tracking gradients when `requires_grad` is set.
fn tracked(block: Dense, requires_grad: bool) -> Result<Dense> {
    if requires_grad {
        Ok(block.f_set_requires_grad(true)?)
    } else {
        Ok(block)
    }
}

/// A 0-dimensional block of `kind` on `device` holding `value`, converted as
/// `torch.tensor` converts it.
fn scalar_block(value: Scalar, kind: Kind, device: Device) -> Result<Dense> {
    let block = match value {
        Scalar::Bool(value) => Dense::f_from_slice(&[value])?,
        Scalar::Int(value) => Dense::f_from_slice(&[value])?,
        Scalar::Float(value) => Dense::f_from_slice(&[value])?,
        Scalar::Complex { re, im } => {
            if !is_complex(kind) {
                return Err(Error::Type("must be real number, not complex".to_owned()));
            }
            Dense::f_from_slice(&[re, im])?.f_view_as_complex()?
        }
    };
    Ok(block
        .f_reshape([0_i64; 0])?
        .f_to_device_(device, kind, false, false)?)
}

/// The first entry of a block in row-major order, as `Tensor.item` reads the
/// entry of a one-element block.
pub(crate) fn first_value(block: &Dense) -> Result<Scalar> {
    let flat = block.f_reshape([-1_i64])?;
    let kind = flat.kind();
    if is_complex(kind) {
        // The parts are read apart, which a lazily conjugated block allows
        // and `view_as_real` does not.
        let entry = flat.f_select(0, 0)?;
        return Ok(Scalar::Complex {
            re: entry.f_real()?.f_double_value(&[])?,
            im: entry.f_imag()?.f_double_value(&[])?,
        });
    }
    Ok(match kind {
        Kind::Bool => Scalar::Bool(flat.f_int64_value(&[0])? != 0),
        Kind::Uint8 | Kind::Int8 | Kind::Int16 | Kind::Int | Kind::Int64 => {
            Scalar::Int(flat.f_int64_value(&[0])?)
        }
        _ => Scalar::Float(flat.f_double_value(&[0])?),
    })
}

/// The largest modulus of the entries of a block.
fn max_modulus(block: &Dense) -> Result<f64> {
    Ok(block.f_abs()?.f_max()?.f_double_value(&[])?)
}

/// The refusal of the position `position` of [`Tensor::insert_index`] on a
/// tensor of `n` indices.
pub(crate) fn insert_position_out_of_range(position: impl Display, n: usize) -> Error {
    Error::Value(format!("Position {position} out of range [0, {n}]"))
}

/// The refusal of the position `position` of [`Tensor::squeeze`] on a
/// tensor of `n` indices.
pub(crate) fn squeeze_position_out_of_range(position: impl Display, n: usize) -> Error {
    let last = n
        .checked_sub(1)
        .map_or_else(|| "-1".to_owned(), |last| last.to_string());
    Error::Value(format!("Position {position} out of range [0, {last}]"))
}

/// The refusal of the position `position` of [`Tensor::invert`] on a tensor
/// of `n` indices.
pub(crate) fn invert_position_out_of_range(position: impl Display, n: usize) -> Error {
    Error::Index(format!("Index position {position} out of range [0, {n})"))
}

/// The truth of a one-element boolean tensor.
pub(crate) fn truth(tensor: &Dense) -> Result<bool> {
    Ok(tensor.f_int64_value(&[])? != 0)
}

/// The axis `position` as libtorch takes it.
pub(crate) fn axis(position: usize) -> Result<i64> {
    i64::try_from(position)
        .map_err(|_| Error::Overflow(format!("axis {position} exceeds the range of libtorch")))
}

/// Sizes as libtorch takes them.
pub(crate) fn sizes(shape: &[usize]) -> Result<Vec<i64>> {
    shape
        .iter()
        .map(|&size| {
            i64::try_from(size).map_err(|_| {
                Error::Overflow(format!("size {size} exceeds the range of a tensor size"))
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use yuzuha::TestCacheGuard;

    use super::*;
    use crate::symmetry::{SU2Group, U1Group, Z2Group};

    use Direction::{In, Out};

    /// An index of `group` carrying the sectors `(charge, dim)` of integer
    /// charges.
    fn index(direction: Direction, group: SymmetryGroup, sectors: &[(i64, i64)]) -> Index {
        let sectors = sectors
            .iter()
            .map(|&(charge, dim)| Sector::new(Charge::Int(charge), dim).unwrap())
            .collect();
        Index::new(direction, group, sectors).unwrap()
    }

    /// Two U(1) indices of the charges `0` and `1`, which admit two blocks.
    fn u1_pair() -> Vec<Index> {
        vec![
            index(In, U1Group.into(), &[(0, 1), (1, 2)]),
            index(Out, U1Group.into(), &[(0, 2), (1, 1)]),
        ]
    }

    /// Two SU(2) indices of the spins `0` and `1/2`.
    fn su2_pair() -> Vec<Index> {
        vec![
            index(In, SU2Group.into(), &[(0, 1), (1, 2)]),
            index(Out, SU2Group.into(), &[(0, 1), (1, 1)]),
        ]
    }

    /// A tensor of zeros of `indices`.
    fn zeros(indices: &[Index]) -> Tensor {
        Tensor::zeros(indices, Kind::Double, None, Device::Cpu, false).unwrap()
    }

    /// Default tags for `n` indices.
    fn tags(n: usize) -> Vec<String> {
        vec![DEFAULT_ITAG.to_owned(); n]
    }

    /// A key of integer charges.
    fn key(charges: &[i64]) -> BlockKey {
        charges.iter().map(|&charge| Charge::Int(charge)).collect()
    }

    /// A 0-dimensional block of `kind`.
    fn entry(value: f64, kind: Kind) -> Dense {
        Dense::from(value).to_kind(kind)
    }

    /// A value error of `message`.
    fn value_error<T>(message: &str) -> Result<T> {
        Err(Error::Value(message.to_owned()))
    }

    // Construction

    #[test]
    fn construction_refuses_a_single_index() {
        let indices = vec![u1_pair()[0].clone()];
        assert!(matches!(
            Tensor::new(indices, tags(1), Blocks::new(), None, None, DEFAULT_LABEL),
            Err(Error::Value(message)) if message.starts_with("Tensors with exactly 1 index")
        ));
    }

    #[test]
    fn construction_refuses_a_tag_count_and_mixed_groups() {
        assert_eq!(
            Tensor::new(u1_pair(), tags(3), Blocks::new(), None, None, DEFAULT_LABEL).map(|_| ()),
            value_error("Number of itags (3) must match number of indices (2)")
        );
        let mixed = vec![u1_pair()[0].clone(), index(Out, Z2Group.into(), &[(0, 1)])];
        assert_eq!(
            Tensor::new(mixed, tags(2), Blocks::new(), None, None, DEFAULT_LABEL).map(|_| ()),
            value_error(
                "All indices must share the same symmetry group. Index 0 has U1Group, but index \
                 1 has Z2Group"
            )
        );
    }

    #[test]
    fn construction_refuses_scalars_of_other_keys() {
        let two = Blocks::from([
            (key(&[]), entry(1.0, Kind::Double)),
            (key(&[0]), entry(1.0, Kind::Double)),
        ]);
        assert_eq!(
            Tensor::new(Vec::new(), Vec::new(), two, None, None, DEFAULT_LABEL).map(|_| ()),
            value_error("Scalar tensors can only have one block (neutral charge)")
        );
        let keyed = Blocks::from([(key(&[0]), entry(1.0, Kind::Double))]);
        assert_eq!(
            Tensor::new(Vec::new(), Vec::new(), keyed, None, None, DEFAULT_LABEL).map(|_| ()),
            value_error("Scalar tensor must have empty tuple () as key")
        );
    }

    #[test]
    fn construction_refuses_blocks_that_break_conservation() {
        let data = Blocks::from([(
            key(&[0, 1]),
            Dense::zeros([1, 1], (Kind::Double, Device::Cpu)),
        )]);
        assert_eq!(
            Tensor::new(u1_pair(), tags(2), data, None, None, DEFAULT_LABEL).map(|_| ()),
            value_error("Block (0, 1) violates charge conservation for assigned index directions")
        );
    }

    #[test]
    fn construction_requires_intertwiners_of_generic_tensors() {
        let _cache = TestCacheGuard::new();
        assert_eq!(
            Tensor::new(
                su2_pair(),
                tags(2),
                Blocks::new(),
                None,
                None,
                DEFAULT_LABEL
            )
            .map(|_| ()),
            value_error(MISSING_INTW)
        );
        let three = Bridge::from_block(
            &SU2Group.into(),
            &key(&[0, 0, 0]),
            &[In, In, Out],
            None,
            Kind::Double,
            Device::Cpu,
        )
        .unwrap();
        let intw = Intertwiners::from([(key(&[0, 0]), three)]);
        assert_eq!(
            Tensor::new(
                su2_pair(),
                tags(2),
                Blocks::new(),
                Some(intw),
                None,
                DEFAULT_LABEL
            )
            .map(|_| ()),
            value_error("Bridge for key (0, 0) has 3 edges, expected 2")
        );
    }

    #[test]
    fn construction_takes_the_kind_of_a_block() {
        let data = Blocks::from([(key(&[]), entry(1.0, Kind::Float))]);
        let scalar = Tensor::new(Vec::new(), Vec::new(), data, None, None, DEFAULT_LABEL).unwrap();
        assert_eq!(scalar.kind(), Kind::Float);
        assert_eq!(scalar.label(), SCALAR_LABEL);
        let empty = Tensor::new(u1_pair(), tags(2), Blocks::new(), None, None, "T").unwrap();
        assert_eq!(empty.kind(), Kind::Double);
        assert_eq!(empty.device(), None);
        assert!(!empty.requires_grad());
    }

    #[test]
    fn integer_blocks_refuse_gradients() {
        assert!(matches!(
            Tensor::zeros(&u1_pair(), Kind::Int64, None, Device::Cpu, true),
            Err(Error::Runtime(_))
        ));
    }

    #[test]
    fn complex_values_refuse_real_kinds() {
        assert_eq!(
            Tensor::from_scalar(
                Scalar::Complex { re: 0.0, im: 1.0 },
                Kind::Double,
                DEFAULT_LABEL,
                Device::Cpu,
                false
            )
            .map(|_| ()),
            Err(Error::Type("must be real number, not complex".to_owned()))
        );
    }

    #[test]
    fn samplers_draw_complex_blocks_in_two_real_parts() {
        let mut drawn = Vec::new();
        let mut sampler = |shape: &[i64], kind: Kind, device: Device| -> Result<Dense> {
            drawn.push(kind);
            Ok(Dense::f_ones(shape, (kind, device))?)
        };
        let block = random_block(&[2], Kind::ComplexDouble, Device::Cpu, &mut sampler).unwrap();
        let _ = random_block(&[2], Kind::ComplexHalf, Device::Cpu, &mut sampler).unwrap();
        assert_eq!(
            drawn,
            [Kind::Double, Kind::Double, Kind::Float, Kind::Float]
        );
        assert_eq!(block.kind(), Kind::ComplexDouble);
    }

    #[test]
    fn sampler_errors_pass_through() {
        let failing = |_: &[i64], _: Kind, _: Device| -> Result<Dense> {
            Err(Error::Runtime("no samples".to_owned()))
        };
        assert_eq!(
            Tensor::random(&u1_pair(), Kind::Double, None, Device::Cpu, false, failing).map(|_| ()),
            Err(Error::Runtime("no samples".to_owned()))
        );
        let mut tensor = zeros(&u1_pair());
        assert_eq!(
            tensor.rand_fill(failing),
            Err(Error::Runtime("no samples".to_owned()))
        );
        let mut empty = Tensor::new(u1_pair(), tags(2), Blocks::new(), None, None, "T").unwrap();
        assert_eq!(empty.rand_fill(failing), Ok(()));
    }

    // Scalars and autograd

    #[test]
    fn item_requires_a_single_scalar_entry() {
        assert_eq!(
            zeros(&u1_pair()).item(),
            value_error("item() can only be called on scalars (0D tensors), got 2 indices")
        );
        let mut scalar =
            Tensor::from_scalar(Scalar::Int(1), Kind::Int64, "s", Device::Cpu, false).unwrap();
        scalar.set_data(Blocks::new());
        assert_eq!(
            scalar.item(),
            value_error("Scalar tensor must have exactly one block with empty key ()")
        );
        scalar.set_data(Blocks::from([(
            key(&[]),
            Dense::zeros([2], (Kind::Double, Device::Cpu)),
        )]));
        assert_eq!(
            scalar.item(),
            value_error("Scalar tensor block must be 0D, got shape torch.Size([2])")
        );
    }

    #[test]
    fn backward_requires_a_single_scalar_entry() {
        assert_eq!(
            zeros(&u1_pair()).backward(),
            value_error("backward() can only be called on scalars (0D tensors), got 2 indices")
        );
        let mut scalar =
            Tensor::from_scalar(Scalar::Float(1.0), Kind::Double, "s", Device::Cpu, false).unwrap();
        scalar.set_data(Blocks::from([(
            key(&[]),
            Dense::zeros([2], (Kind::Double, Device::Cpu)),
        )]));
        assert_eq!(
            scalar.backward(),
            value_error("backward() requires a scalar tensor with 1 element, got 2 elements")
        );
        scalar.set_data(Blocks::new());
        assert_eq!(scalar.backward(), Err(Error::Key("()".to_owned())));
    }

    #[test]
    fn backward_requires_a_real_floating_point_entry() {
        let value = Scalar::Complex { re: 3.0, im: 4.0 };
        let scalar =
            Tensor::from_scalar(value, Kind::ComplexDouble, "s", Device::Cpu, true).unwrap();
        assert_eq!(
            scalar.backward(),
            Err(Error::Runtime(
                "grad can be implicitly created only for real scalar outputs but got \
                 torch.complex128"
                    .to_owned()
            ))
        );
        let scalar =
            Tensor::from_scalar(Scalar::Int(1), Kind::Int64, "s", Device::Cpu, false).unwrap();
        assert!(
            matches!(scalar.backward(), Err(Error::Runtime(message)) if message.ends_with("torch.int64"))
        );
    }

    #[test]
    fn first_values_read_lazy_conjugates() {
        let block = Dense::from_slice(&[1.0, 2.0]).view_as_complex().conj();
        assert_eq!(
            first_value(&block),
            Ok(Scalar::Complex { re: 1.0, im: -2.0 })
        );
        let flags = Dense::from_slice(&[false, true]);
        assert_eq!(first_value(&flags), Ok(Scalar::Bool(false)));
    }

    // Dtype

    #[test]
    fn imag_refuses_complex_weights() {
        let _cache = TestCacheGuard::new();
        let mut tensor =
            Tensor::zeros(&su2_pair(), Kind::ComplexDouble, None, Device::Cpu, false).unwrap();
        let shifted = key(&[0, 0]);
        let bridge = &tensor.intw().unwrap()[&shifted];
        let rotated = Bridge::new(
            bridge.cgspec().clone(),
            bridge.weights().f_mul_scalar(1.0).unwrap()
                * Dense::from_slice(&[0.0, 1.0]).view_as_complex(),
        )
        .unwrap();
        tensor.intw_mut().unwrap().insert(shifted, rotated);
        assert!(matches!(
            tensor.imag(),
            Err(Error::Value(message)) if message.starts_with("Intertwiner weights for block (0, 0)")
        ));
    }

    #[test]
    fn casts_refuse_to_drop_imaginary_parts() {
        let tensor =
            Tensor::zeros(&u1_pair(), Kind::ComplexFloat, None, Device::Cpu, false).unwrap();
        assert_eq!(
            tensor.to(Device::Cpu, Kind::Float).map(|_| ()),
            value_error(
                "Casting torch.complex64 to torch.float32 would discard the imaginary part; use \
                 .real or .imag to select one explicitly"
            )
        );
        assert!(tensor.check_cast(Kind::ComplexDouble).is_ok());
    }

    // Norm and access by position

    #[test]
    fn generic_norms_need_every_intertwiner() {
        let _cache = TestCacheGuard::new();
        let mut tensor = zeros(&su2_pair());
        tensor.intw_mut().unwrap().shift_remove(&key(&[1, 1]));
        assert_eq!(tensor.norm(), Err(Error::Key("(1, 1)".to_owned())));
        tensor.set_intw(None);
        assert_eq!(tensor.norm(), value_error(MISSING_INTW));
    }

    #[test]
    fn positions_are_one_based() {
        let tensor = zeros(&u1_pair());
        assert_eq!(tensor.key(1), Ok(&key(&[0, 0])));
        assert_eq!(
            tensor.key(0),
            Err(Error::Index("Block index 0 out of range [1, 2]".to_owned()))
        );
        assert!(tensor.block(3).is_err());
        let scalar =
            Tensor::from_scalar(Scalar::Int(1), Kind::Int64, "s", Device::Cpu, false).unwrap();
        assert_eq!(
            scalar.group().map(|_| ()),
            value_error("Scalar tensor has no symmetry group")
        );
    }

    #[test]
    fn editing_the_blocks_resorts_the_keys() {
        let mut tensor = zeros(&u1_pair());
        assert_eq!(tensor.sorted_keys().len(), 2);
        tensor.data_mut().shift_remove(&key(&[0, 0]));
        assert_eq!(tensor.sorted_keys(), [key(&[1, 1])]);
        tensor.set_indices(Vec::new());
        tensor.set_itags(Vec::new());
        tensor.set_label("edited");
        assert!(tensor.is_scalar());
        assert_eq!(tensor.label(), "edited");
    }

    // In-place edits

    #[test]
    fn insertion_needs_a_position_and_indices() {
        let mut tensor = zeros(&u1_pair());
        assert_eq!(
            tensor.insert_index(3, In, None),
            value_error("Position 3 out of range [0, 2]")
        );
        let mut scalar =
            Tensor::from_scalar(Scalar::Int(1), Kind::Int64, "s", Device::Cpu, false).unwrap();
        assert_eq!(
            scalar.insert_index(0, In, None),
            value_error("Cannot insert index into scalar tensor")
        );
        tensor.insert_index(1, In, None).unwrap();
        assert_eq!(tensor.itags()[1], DEFAULT_ITAG);
    }

    #[test]
    fn squeezing_needs_a_trivial_index_among_three() {
        let mut tensor = zeros(&u1_pair());
        assert_eq!(
            tensor.squeeze(2),
            value_error("Position 2 out of range [0, 1]")
        );
        assert!(matches!(
            tensor.squeeze(0),
            Err(Error::Value(message)) if message.starts_with("Squeezing index at position 0")
        ));
        tensor.insert_index(0, In, None).unwrap();
        assert_eq!(
            tensor.squeeze(1),
            value_error(
                "Index at position 1 is not trivial: expected a single sector with neutral charge \
                 0 and dimension 1."
            )
        );
        let mut scalar =
            Tensor::from_scalar(Scalar::Int(1), Kind::Int64, "s", Device::Cpu, false).unwrap();
        assert_eq!(
            scalar.squeeze(0),
            value_error("Position 0 out of range [0, -1]")
        );
    }

    #[test]
    fn edits_refuse_keys_of_the_wrong_length() {
        let mut tensor = zeros(&u1_pair());
        tensor
            .data_mut()
            .insert(key(&[0]), entry(0.0, Kind::Double));
        assert!(tensor.insert_index(0, In, None).is_err());
        assert!(tensor.invert(&[0]).is_err());
        assert!(tensor.permute(&[1, 0]).is_err());
    }

    #[test]
    fn inversion_needs_positions_in_range() {
        let mut tensor = zeros(&u1_pair());
        assert_eq!(
            tensor.invert(&[0, 2]),
            Err(Error::Index(
                "Index position 2 out of range [0, 2)".to_owned()
            ))
        );
        let mut scalar =
            Tensor::from_scalar(Scalar::Int(1), Kind::Int64, "s", Device::Cpu, false).unwrap();
        assert_eq!(scalar.invert(&[]), Ok(()));
    }

    #[test]
    fn regularization_needs_every_block() {
        let _cache = TestCacheGuard::new();
        let mut tensor = zeros(&su2_pair());
        tensor.data_mut().shift_remove(&key(&[1, 1]));
        assert_eq!(
            tensor.regularize(DEFAULT_CUTOFF),
            Err(Error::Key("(1, 1)".to_owned()))
        );
    }

    #[test]
    fn retagging_checks_counts_and_axes() {
        let mut tensor = zeros(&u1_pair());
        assert_eq!(
            tensor.retag_axes(&[0], &[]),
            value_error("Number of axes must match number of new tags")
        );
        assert_eq!(
            tensor.retag_axes(&[2], &["x".to_owned()]),
            Err(Error::Index(
                "Index position (axis) out of range".to_owned()
            ))
        );
        assert_eq!(
            tensor.retag_all(tags(3)),
            value_error("Number of new tags (3) must match number of indices (2)")
        );
    }

    // Comparison and arithmetic

    #[test]
    fn equality_compares_every_field() {
        let _cache = TestCacheGuard::new();
        let tensor = zeros(&u1_pair());
        assert!(tensor.equal(&tensor.clone()).unwrap());
        assert!(
            !tensor
                .equal(&tensor.to(Device::Cpu, Kind::Float).unwrap())
                .unwrap()
        );
        let mut fewer = tensor.clone();
        fewer.data_mut().shift_remove(&key(&[0, 0]));
        assert!(!tensor.equal(&fewer).unwrap());
        let mut changed = tensor.deep_clone().unwrap();
        let _ = changed.data_mut()[0].fill_(1.0);
        assert!(!tensor.equal(&changed).unwrap());

        let generic = zeros(&su2_pair());
        let mut rescaled = generic.clone();
        let (_, bridge) = rescaled.intw_mut().unwrap().first_mut().unwrap();
        *bridge = Bridge::new(bridge.cgspec().clone(), bridge.weights() * 2.0).unwrap();
        assert!(!generic.equal(&rescaled).unwrap());
        rescaled.intw_mut().unwrap().shift_remove_index(0);
        assert!(!generic.equal(&rescaled).unwrap());
    }

    #[test]
    fn sums_need_matching_structures() {
        let tensor = zeros(&u1_pair());
        let mut grown = tensor.clone();
        grown.insert_index(0, In, None).unwrap();
        assert_eq!(
            tensor.add(&grown).map(|_| ()),
            value_error("Cannot add/sub tensors with different order")
        );
        assert_eq!(
            tensor.sub(&tensor.conj().unwrap()).map(|_| ()),
            value_error("Indices groups and directions must match")
        );
        let quantized = Tensor::new(
            u1_pair(),
            tags(2),
            Blocks::new(),
            None,
            Some(Kind::QInt8),
            "q",
        )
        .unwrap();
        assert!(matches!(tensor.add(&quantized), Err(Error::Runtime(_))));
    }

    #[test]
    fn generic_differences_negate_the_blocks_of_one_side() {
        let _cache = TestCacheGuard::new();
        let tensor = Tensor::random(
            &su2_pair(),
            Kind::Double,
            None,
            Device::Cpu,
            false,
            |shape: &[i64], kind, device| Ok::<_, Error>(Dense::f_ones(shape, (kind, device))?),
        )
        .unwrap();
        let mut half = tensor.clone();
        half.data_mut().shift_remove(&key(&[0, 0]));
        half.intw_mut().unwrap().shift_remove(&key(&[0, 0]));
        let difference = half.sub(&tensor).unwrap();
        assert_eq!(difference.data().len(), 2);
        assert!(difference.norm().unwrap() > 0.0);
    }

    #[test]
    fn permutations_must_be_permutations() {
        let tensor = zeros(&u1_pair());
        for order in [&[0, 0][..], &[0], &[0, 2], &[1, 0, 2]] {
            assert_eq!(
                tensor.permute(order).map(|_| ()),
                value_error("Invalid permutation order")
            );
        }
    }

    // Helpers

    #[test]
    fn sizes_and_axes_fit_libtorch() {
        assert_eq!(axis(3), Ok(3));
        assert_eq!(sizes(&[2, 0]), Ok(vec![2, 0]));
        assert_eq!(
            axis(usize::MAX),
            Err(Error::Overflow(format!(
                "axis {} exceeds the range of libtorch",
                usize::MAX
            )))
        );
        assert!(matches!(sizes(&[usize::MAX]), Err(Error::Overflow(_))));
    }

    #[test]
    fn unused_sectors_are_pruned() {
        let data = Blocks::from([(
            key(&[1, 1]),
            Dense::zeros([2, 1], (Kind::Double, Device::Cpu)),
        )]);
        let pruned = prune_unused_sectors(&u1_pair(), &data).unwrap();
        for index in &pruned {
            assert_eq!(index.sectors().len(), 1);
            assert_eq!(index.sectors()[0].charge(), &Charge::Int(1));
        }
    }
}
