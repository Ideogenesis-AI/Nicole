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

//! The module `nicole._engine.tensor`: `Tensor`.
//!
//! A `Tensor` owns its core [`Tensor`], blocks and intertwiners included. Its
//! `data` and `intw` are live views: mutable mappings that read and write the
//! blocks and the bridges of the core, so that `t.data[key] = block` edits the
//! tensor as it edits the dict of the prototype. Assigning `data` or `intw`
//! replaces the field as a whole.
//!
//! The indices come back as the `Index` objects the tensor was given, and as
//! new ones over the group of the first of them once an operation changed
//! them. A tensor computed from another inherits that group object, and one
//! computed from several, that of the first of them that has one.
//!
//! The state of a tensor is shared with its views behind a lock. The lock is
//! held only while Rust code runs, never across a call into Python, so no
//! Python code, a finalizer or a hook of autograd included, can run into it.
//! An operation that calls into Python, as a sampler of `torch.randn` does,
//! computes on a copy of the state, which shares the blocks, and stores the
//! outcome.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyComplex, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple, PyType};
use tch::{Device, Kind, Tensor as Dense};

use super::blocks::{bridge_from_py, indices_from_py, mapping_items};
use super::bridge::PyBridge;
use super::index::PyIndex;
use super::submodule;
use super::torch::{
    default_device, device_from_py, device_to_py, kind_from_py, kind_to_py, tensor_from_py,
    tensor_to_py,
};
use super::typing::{charges_from_py, charges_to_py, direction_from_py, type_name};
use crate::blocks::BlockKey;
use crate::bridge::Bridge;
use crate::index::Index;
use crate::maneuver::block_id_out_of_range;
use crate::symmetry::{ElementaryGroup, SymmetryGroup, U1Group};
use crate::tensor::{
    Blocks, DEFAULT_CUTOFF, DEFAULT_LABEL, Intertwiners, SCALAR_LABEL, Tensor,
    insert_position_out_of_range, invert_position_out_of_range, squeeze_position_out_of_range,
};
use crate::typing::{Scalar, is_complex, normalize_kind_for_device};

/// The class `collections.abc.Mapping`.
static MAPPING: PyOnceLock<Py<PyType>> = PyOnceLock::new();
/// The class `collections.abc.Sequence`.
static SEQUENCE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
/// The class `collections.abc.KeysView`.
static KEYS_VIEW: PyOnceLock<Py<PyType>> = PyOnceLock::new();
/// The class `collections.abc.ValuesView`.
static VALUES_VIEW: PyOnceLock<Py<PyType>> = PyOnceLock::new();
/// The class `collections.abc.ItemsView`.
static ITEMS_VIEW: PyOnceLock<Py<PyType>> = PyOnceLock::new();

/// Create `nicole._engine.tensor` as a submodule of the engine.
pub(super) fn module<'py>(
    engine: &Bound<'py, PyModule>,
    typing: &Bound<'py, PyModule>,
    index: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyModule>> {
    let py = engine.py();
    let module = submodule(engine, "tensor")?;
    module.add_class::<PyTensor>()?;

    // The views are mutable mappings to `isinstance`, as the dicts they stand
    // for are.
    py.import("collections.abc")?
        .getattr("MutableMapping")?
        .call_method1("register", (py.get_type::<PyTensorField>(),))?;

    // The prototype turns autograd off when its tensor module is imported;
    // gradients are tracked where `requires_grad` asks for them.
    py.import("torch")?
        .call_method1("set_grad_enabled", (false,))?;

    // The prototype's module imports these, so they are its attributes, but
    // it defines none of them.
    for name in ["Index", "union_indices"] {
        module.setattr(name, index.getattr(name)?)?;
    }
    for name in ["Direction", "Sector"] {
        module.setattr(name, typing.getattr(name)?)?;
    }
    let blocks = engine.getattr("blocks")?;
    for name in ["BlockKey", "BlockSchema"] {
        module.setattr(name, blocks.getattr(name)?)?;
    }
    let symmetry = engine.getattr("symmetry")?;
    module.setattr("SymmetryGroup", symmetry.getattr("SymmetryGroup")?)?;
    module.setattr("dg", symmetry.getattr("delegate")?)?;
    Ok(module)
}

/// The state of a tensor, which the tensor and its views share.
struct Fields {
    tensor: Tensor,
    /// The group object of the indices, absent for a tensor without indices.
    group: Option<Py<PyAny>>,
    /// The `Index` objects of the indices, absent once an operation changed
    /// them and until they are next read.
    indices: Option<Py<PyTuple>>,
}

/// The shared state of a tensor.
type State = Arc<Mutex<Fields>>;

/// The fields behind `state`, locked.
///
/// # Errors
///
/// `RuntimeError` if a thread panicked while holding the lock, which nothing
/// in the engine does.
fn lock(state: &State) -> PyResult<MutexGuard<'_, Fields>> {
    state
        .lock()
        .map_err(|_| PyRuntimeError::new_err("internal error: a poisoned lock"))
}

impl Fields {
    /// The group the charges of keys are read in: that of the indices, or
    /// U(1) for a tensor without indices, whose only key holds no charge.
    fn key_group(&self) -> SymmetryGroup {
        key_group_of(self.tensor.indices())
    }
}

/// Block-sparse tensor backed by symmetry-aware indices and dense blocks.
///
/// The Python class of [`Tensor`]. The fields are those of the prototype's
/// dataclass, in its order: `indices`, `itags`, `data`, `intw`, `dtype`, and
/// `label`.
#[pyclass(name = "Tensor", module = "nicole._engine.tensor", frozen)]
pub(crate) struct PyTensor {
    state: State,
    /// The view `data`, built on first access.
    data: PyOnceLock<Py<PyTensorField>>,
    /// The view `intw`, built on first access.
    intw: PyOnceLock<Py<PyTensorField>>,
}

#[pymethods]
impl PyTensor {
    /// The fields, in order, for positional patterns in `match` statements.
    #[classattr]
    fn __match_args__() -> (
        &'static str,
        &'static str,
        &'static str,
        &'static str,
        &'static str,
        &'static str,
    ) {
        ("indices", "itags", "data", "intw", "dtype", "label")
    }

    #[new]
    #[pyo3(
        signature = (indices, itags, data, intw = None, dtype = None, label = DEFAULT_LABEL.to_owned()),
        text_signature = "(indices, itags, data, intw=None, dtype=None, label='Tensor')"
    )]
    fn new(
        indices: &Bound<'_, PyAny>,
        itags: &Bound<'_, PyAny>,
        data: &Bound<'_, PyAny>,
        intw: Option<&Bound<'_, PyAny>>,
        dtype: Option<&Bound<'_, PyAny>>,
        label: String,
    ) -> PyResult<Self> {
        let py = indices.py();
        let indices = indices_from_py(indices)?;
        let (core_indices, group) = index_parts(py, &indices);
        let key_group = key_group_of(&core_indices);
        let tensor = Tensor::new(
            core_indices,
            strings_from_py(itags, "itags")?,
            blocks_from_py(&key_group, data)?,
            intw.map(|intw| intertwiners_from_py(&key_group, intw))
                .transpose()?,
            dtype.map(kind_from_py).transpose()?,
            label,
        )?;
        let indices = PyTuple::new(py, &indices)?.unbind();
        Ok(Self::from_parts(tensor, group, Some(indices)))
    }

    /// Create a symmetry-aware tensor with admissible zero-filled blocks.
    #[staticmethod]
    #[pyo3(
        signature = (indices, dtype = None, itags = None, device = None, requires_grad = false),
        text_signature = "(indices, dtype=torch.float64, itags=None, device=None, requires_grad=False)"
    )]
    fn zeros(
        indices: &Bound<'_, PyAny>,
        dtype: Option<&Bound<'_, PyAny>>,
        itags: Option<&Bound<'_, PyAny>>,
        device: Option<&Bound<'_, PyAny>>,
        requires_grad: bool,
    ) -> PyResult<Self> {
        let py = indices.py();
        let (core_indices, group) = index_parts(py, &indices_from_py(indices)?);
        let tensor = Tensor::zeros(
            &core_indices,
            dtype.map_or(Ok(Kind::Double), kind_from_py)?,
            itags
                .map(|itags| strings_from_py(itags, "itags"))
                .transpose()?,
            target_device(py, device)?,
            requires_grad,
        )?;
        Ok(Self::from_parts(tensor, group, None))
    }

    /// Create a tensor filled with random values for each admissible block.
    ///
    /// The samples are those of `torch.randn`, from a generator seeded with
    /// `seed`, or from the global one without a seed.
    #[staticmethod]
    #[pyo3(
        signature = (indices, dtype = None, seed = None, itags = None, device = None, requires_grad = false),
        text_signature = "(indices, dtype=torch.float64, seed=None, itags=None, device=None, requires_grad=False)"
    )]
    fn random(
        indices: &Bound<'_, PyAny>,
        dtype: Option<&Bound<'_, PyAny>>,
        seed: Option<&Bound<'_, PyAny>>,
        itags: Option<&Bound<'_, PyAny>>,
        device: Option<&Bound<'_, PyAny>>,
        requires_grad: bool,
    ) -> PyResult<Self> {
        let py = indices.py();
        let (core_indices, group) = index_parts(py, &indices_from_py(indices)?);
        let device = target_device(py, device)?;
        let tensor = Tensor::random(
            &core_indices,
            dtype.map_or(Ok(Kind::Double), kind_from_py)?,
            itags
                .map(|itags| strings_from_py(itags, "itags"))
                .transpose()?,
            device,
            requires_grad,
            sampler(py, seed, device)?,
        )?;
        Ok(Self::from_parts(tensor, group, None))
    }

    /// Create a scalar (0D tensor) with a single value.
    #[staticmethod]
    #[pyo3(
        signature = (value, dtype = None, label = SCALAR_LABEL.to_owned(), device = None, requires_grad = false),
        text_signature = "(value, dtype=torch.float64, label='Scalar', device=None, requires_grad=False)"
    )]
    fn from_scalar(
        value: &Bound<'_, PyAny>,
        dtype: Option<&Bound<'_, PyAny>>,
        label: String,
        device: Option<&Bound<'_, PyAny>>,
        requires_grad: bool,
    ) -> PyResult<Self> {
        let py = value.py();
        let Some(scalar) = scalar_from_py(value)? else {
            return Err(PyTypeError::new_err(format!(
                "value must be a number, got {}",
                type_name(value)?
            )));
        };
        let tensor = Tensor::from_scalar(
            scalar,
            dtype.map_or(Ok(Kind::Double), kind_from_py)?,
            label,
            target_device(py, device)?,
            requires_grad,
        )?;
        Ok(Self::from_parts(tensor, None, None))
    }

    // ------------------------------------------------------------------
    //   Fields
    // ------------------------------------------------------------------

    /// Ordered tuple of `Index` instances defining the symmetry structure.
    #[getter]
    fn indices(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let (core_indices, group) = {
            let fields = lock(&self.state)?;
            if let Some(indices) = &fields.indices {
                return Ok(indices.clone_ref(py));
            }
            let group = fields.group.as_ref().map(|group| group.clone_ref(py));
            (fields.tensor.indices().to_vec(), group)
        };
        let indices = match group {
            Some(group) => core_indices
                .into_iter()
                .map(|index| Py::new(py, PyIndex::from_core(py, index, &group)?))
                .collect::<PyResult<Vec<_>>>()?,
            None if core_indices.is_empty() => Vec::new(),
            None => {
                return Err(PyRuntimeError::new_err(
                    "internal error: a tensor with indices but no group",
                ));
            }
        };
        let indices = PyTuple::new(py, indices)?.unbind();
        lock(&self.state)?.indices = Some(indices.clone_ref(py));
        Ok(indices)
    }

    #[setter]
    fn set_indices(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = value.py();
        let indices = indices_from_py(value)?;
        let (core_indices, group) = index_parts(py, &indices);
        let tuple = PyTuple::new(py, &indices)?.unbind();
        let mut fields = lock(&self.state)?;
        fields.tensor.set_indices(core_indices);
        fields.group = group;
        fields.indices = Some(tuple);
        Ok(())
    }

    /// Ordered tuple of human-readable labels for each index.
    #[getter]
    fn itags<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let itags = lock(&self.state)?.tensor.itags().to_vec();
        PyTuple::new(py, itags)
    }

    #[setter]
    fn set_itags(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let itags = strings_from_py(value, "itags")?;
        lock(&self.state)?.tensor.set_itags(itags);
        Ok(())
    }

    /// Mapping from block keys to dense blocks, a live view of the tensor.
    #[getter]
    fn data(&self, py: Python<'_>) -> PyResult<Py<PyTensorField>> {
        self.view(py, &self.data, Field::Blocks)
    }

    #[setter]
    fn set_data(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let key_group = lock(&self.state)?.key_group();
        let data = blocks_from_py(&key_group, value)?;
        lock(&self.state)?.tensor.set_data(data);
        Ok(())
    }

    /// Mapping from block keys to intertwiners, a live view of the tensor,
    /// or `None` for an Abelian tensor.
    #[getter]
    fn intw(&self, py: Python<'_>) -> PyResult<Option<Py<PyTensorField>>> {
        if lock(&self.state)?.tensor.intw().is_none() {
            return Ok(None);
        }
        self.view(py, &self.intw, Field::Intertwiners).map(Some)
    }

    #[setter]
    fn set_intw(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let intw = if value.is_none() {
            None
        } else {
            let key_group = lock(&self.state)?.key_group();
            Some(intertwiners_from_py(&key_group, value)?)
        };
        lock(&self.state)?.tensor.set_intw(intw);
        Ok(())
    }

    /// Data type shared by the dense blocks and the intertwiner weights.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let kind = lock(&self.state)?.tensor.kind();
        kind_to_py(py, kind)
    }

    /// Human-readable label for the tensor.
    #[getter]
    fn label(&self) -> PyResult<String> {
        Ok(lock(&self.state)?.tensor.label().to_owned())
    }

    #[setter]
    fn set_label(&self, value: String) -> PyResult<()> {
        lock(&self.state)?.tensor.set_label(value);
        Ok(())
    }

    // ------------------------------------------------------------------
    //   Scalars and display
    // ------------------------------------------------------------------

    /// Check if this tensor is a scalar (0D).
    fn is_scalar(&self) -> PyResult<bool> {
        Ok(lock(&self.state)?.tensor.is_scalar())
    }

    /// Extract the scalar value from a 0D tensor.
    fn item<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let value = lock(&self.state)?.tensor.item()?;
        Ok(scalar_to_py(py, value))
    }

    fn __str__(&self) -> PyResult<String> {
        Ok(self.core()?.summary()?)
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(self.core()?.summary()?)
    }

    /// Display the selected blocks, all of them, at their positions in display
    /// order.
    fn show(&self, py: Python<'_>, block_ids: &Bound<'_, PyAny>) -> PyResult<()> {
        let block_ids: Vec<usize> = if block_ids.is_instance_of::<PyInt>() {
            vec![block_ids.extract()?]
        } else {
            block_ids.extract()?
        };
        let summary = self.core()?.summary_of(&block_ids)?;
        py.import("builtins")?.call_method1("print", (summary,))?;
        Ok(())
    }

    // ------------------------------------------------------------------
    //   Data type and device
    // ------------------------------------------------------------------

    /// Real part of this tensor, as a real-dtype tensor.
    ///
    /// A real tensor is returned unchanged, matching `torch.Tensor.real`.
    #[getter]
    fn real<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        let this = slf.get();
        let core = this.core()?;
        if !is_complex(core.kind()) {
            return Ok(slf.clone());
        }
        Bound::new(slf.py(), this.derived(slf.py(), core.real()?, true)?)
    }

    /// Imaginary part of this tensor, as a real-dtype tensor.
    ///
    /// Unlike `torch.Tensor.imag`, which rejects a real input, a real tensor
    /// yields zeros, following `NumPy`.
    #[getter]
    fn imag(&self, py: Python<'_>) -> PyResult<Self> {
        self.derived(py, self.core()?.imag()?, true)
    }

    /// Return the device of the tensor blocks.
    #[getter]
    fn device<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let device = lock(&self.state)?.tensor.device();
        match device {
            Some(device) => device_to_py(py, device),
            None => py.import("torch")?.call_method0("get_default_device"),
        }
    }

    /// Move tensor to a specified device and optionally cast its dtype.
    ///
    /// Returns the tensor itself when neither the device nor the dtype
    /// changes.
    #[pyo3(signature = (device = None, dtype = None))]
    fn to<'py>(
        slf: &Bound<'py, Self>,
        device: Option<&Bound<'py, PyAny>>,
        dtype: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Self>> {
        let py = slf.py();
        let this = slf.get();
        let core = this.core()?;
        let kind = dtype.map(kind_from_py).transpose()?;
        if let Some(kind) = kind {
            core.check_cast(kind)?;
        }
        if device.is_none() && kind.is_none_or(|kind| kind == core.kind()) {
            return Ok(slf.clone());
        }
        let current = match core.device() {
            Some(current) => current,
            None => default_device(py)?,
        };
        let device = device.map_or(Ok(current), device_from_py)?;
        let kind = kind.unwrap_or_else(|| core.kind());
        if device == current && normalize_kind_for_device(kind, device) == core.kind() {
            return Ok(slf.clone());
        }
        Bound::new(py, this.derived(py, core.to(device, kind)?, true)?)
    }

    /// Move tensor to CPU.
    fn cpu<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        Self::to(slf, Some(&PyString::new(slf.py(), "cpu").into_any()), None)
    }

    /// Move tensor to CUDA device.
    fn cuda<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        Self::to(slf, Some(&PyString::new(slf.py(), "cuda").into_any()), None)
    }

    // ------------------------------------------------------------------
    //   Autograd
    // ------------------------------------------------------------------

    /// Whether every block tracks gradients; `False` without blocks.
    #[getter]
    fn requires_grad(&self) -> PyResult<bool> {
        Ok(lock(&self.state)?.tensor.requires_grad())
    }

    #[setter]
    fn set_requires_grad(&self, value: bool) -> PyResult<()> {
        // The flag is set on the blocks themselves, which the copy shares.
        Ok(self.core()?.set_requires_grad(value)?)
    }

    /// Compute gradients by backpropagating through the computational graph.
    fn backward(&self, py: Python<'_>) -> PyResult<()> {
        let core = self.core()?;
        // The autograd engine of torch refuses to run under the GIL, which
        // its worker threads may need for hooks written in Python.
        Ok(py.detach(move || core.backward())?)
    }

    // ------------------------------------------------------------------
    //   Utilities
    // ------------------------------------------------------------------

    /// Compute the Frobenius norm aggregated across all dense blocks.
    fn norm(&self) -> PyResult<f64> {
        Ok(self.core()?.norm()?)
    }

    /// Create a deep clone of this tensor.
    ///
    /// The clone shares the `Index` objects, which are immutable.
    fn clone(&self, py: Python<'_>) -> PyResult<Self> {
        self.indices(py)?;
        self.derived(py, self.core()?.deep_clone()?, true)
    }

    /// A shallow copy, sharing the blocks and the intertwiners.
    ///
    /// Unlike a copy of the prototype's dataclass, which shares its dicts,
    /// the copy has mappings of its own: storing or removing a block in one
    /// tensor leaves the other as it was.
    fn __copy__(&self, py: Python<'_>) -> PyResult<Self> {
        self.indices(py)?;
        self.derived(py, self.core()?, true)
    }

    /// A deep copy, sharing the `Index` objects, which are immutable.
    ///
    /// Each block and each weight matrix is copied by `copy.deepcopy`, so
    /// autograd is honored as torch honors it: a block that tracks gradients
    /// is copied into a new leaf that tracks them, its gradient included, and
    /// one computed from others raises `RuntimeError`.
    fn __deepcopy__(&self, py: Python<'_>, memo: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.indices(py)?;
        let deepcopy = py.import("copy")?.getattr("deepcopy")?;
        let copy = |dense: &Dense| {
            let copied = deepcopy.call1((tensor_to_py(py, dense.shallow_clone())?, memo))?;
            tensor_from_py(&copied, |type_repr| {
                format!("internal error: copy.deepcopy returned {type_repr}")
            })
        };
        let mut core = self.core()?;
        for block in core.data_mut().values_mut() {
            *block = copy(block)?;
        }
        if let Some(intw) = core.intw_mut() {
            for bridge in intw.values_mut() {
                *bridge = Bridge::new(bridge.cgspec().clone(), copy(bridge.weights())?)?;
            }
        }
        self.derived(py, core, true)
    }

    /// Pickle the tensor as its fields, which the constructor takes back.
    #[allow(clippy::type_complexity, reason = "the tuple pickle expects")]
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(
        Bound<'py, PyType>,
        (
            Py<PyTuple>,
            Bound<'py, PyTuple>,
            Bound<'py, PyDict>,
            Option<Bound<'py, PyDict>>,
            Bound<'py, PyAny>,
            String,
        ),
    )> {
        let py = slf.py();
        let this = slf.get();
        let has_intw = lock(&this.state)?.tensor.intw().is_some();
        let intw = if has_intw {
            Some(Field::Intertwiners.to_dict(py, &this.state)?)
        } else {
            None
        };
        let fields = (
            this.indices(py)?,
            this.itags(py)?,
            Field::Blocks.to_dict(py, &this.state)?,
            intw,
            this.dtype(py)?,
            this.label()?,
        );
        Ok((slf.get_type(), fields))
    }

    /// Return block keys sorted in display order.
    #[getter]
    fn sorted_keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let keys = lock(&self.state)?.tensor.sorted_keys().to_vec();
        let keys = keys
            .iter()
            .map(|key| charges_to_py(py, key))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, keys)
    }

    /// Get the `BlockKey` for the i-th block (1-indexed, matching display).
    fn key<'py>(&self, py: Python<'py>, i: i64) -> PyResult<Bound<'py, PyTuple>> {
        let fields = lock(&self.state)?;
        let key = fields
            .tensor
            .key(block_position(&fields.tensor, i)?)?
            .clone();
        drop(fields);
        charges_to_py(py, &key)
    }

    /// Access the i-th block by integer index (1-indexed, matching display).
    fn block<'py>(&self, py: Python<'py>, i: i64) -> PyResult<Bound<'py, PyAny>> {
        let fields = lock(&self.state)?;
        let block = fields
            .tensor
            .block(block_position(&fields.tensor, i)?)?
            .shallow_clone();
        drop(fields);
        tensor_to_py(py, block)
    }

    /// Fetch the symmetry group of this tensor.
    #[getter]
    fn group(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let fields = lock(&self.state)?;
        fields.tensor.group()?;
        fields
            .group
            .as_ref()
            .map(|group| group.clone_ref(py))
            .ok_or_else(|| PyRuntimeError::new_err("internal error: a tensor without its group"))
    }

    // ------------------------------------------------------------------
    //   In-place edits
    // ------------------------------------------------------------------

    /// Fill all data blocks with random values in-place.
    #[pyo3(signature = (seed = None))]
    fn rand_fill(&self, py: Python<'_>, seed: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let mut core = self.core()?;
        let Some(device) = core.device() else {
            return Ok(());
        };
        core.rand_fill(sampler(py, seed, device)?)?;
        self.update(core, true)
    }

    /// Insert a trivial index (neutral charge, dimension 1) at a specified
    /// position.
    #[pyo3(signature = (position, direction, itag = None))]
    fn insert_index(
        &self,
        position: i64,
        direction: &Bound<'_, PyAny>,
        itag: Option<String>,
    ) -> PyResult<()> {
        let direction = direction_from_py(direction)?;
        let mut core = self.core()?;
        let n = core.indices().len();
        let position =
            usize::try_from(position).map_err(|_| insert_position_out_of_range(position, n))?;
        core.insert_index(position, direction, itag)?;
        self.update(core, false)
    }

    /// Remove a trivial index (neutral charge, dimension 1) at a specified
    /// position.
    fn squeeze(&self, position: i64) -> PyResult<()> {
        let mut core = self.core()?;
        let n = core.indices().len();
        let position =
            usize::try_from(position).map_err(|_| squeeze_position_out_of_range(position, n))?;
        core.squeeze(position)?;
        self.update(core, false)
    }

    /// Remove sectors from each index that do not appear in any block.
    ///
    /// The `Index` objects of the indices left as they were are kept.
    fn normalize_sectors(&self, py: Python<'_>) -> PyResult<()> {
        let mut core = self.core()?;
        core.normalize_sectors()?;
        self.update_indices(py, core)
    }

    /// Remove blocks whose magnitude is negligible relative to the norm.
    ///
    /// The threshold is `eps` times the norm, `eps` defaulting to the machine
    /// epsilon of `float64`. The `Index` objects of the indices left as they
    /// were are kept.
    #[pyo3(signature = (eps = None))]
    fn trim_zero_blocks(&self, py: Python<'_>, eps: Option<f64>) -> PyResult<()> {
        let mut core = self.core()?;
        core.trim_zero_blocks(eps)?;
        self.update_indices(py, core)
    }

    /// Canonicalize (2nd order) or regularize (higher order) Bridge weights.
    #[pyo3(signature = (cutoff = DEFAULT_CUTOFF))]
    fn regularize(&self, cutoff: f64) -> PyResult<()> {
        let mut core = self.core()?;
        core.regularize(cutoff)?;
        self.update(core, true)
    }

    /// Invert the direction of specified index/indices while maintaining
    /// charge conservation.
    fn invert(&self, positions: &Bound<'_, PyAny>) -> PyResult<()> {
        let positions: Vec<i64> = if positions.is_instance_of::<PyInt>() {
            vec![positions.extract()?]
        } else {
            positions.extract()?
        };
        let mut core = self.core()?;
        let n = core.indices().len();
        let positions = positions
            .into_iter()
            .map(|position| {
                usize::try_from(position).map_err(|_| invert_position_out_of_range(position, n))
            })
            .collect::<Result<Vec<_>, _>>()?;
        core.invert(&positions)?;
        self.update(core, false)
    }

    /// Retag indices using one of three modes: a mapping of old tags to new
    /// ones, the positions of the indices with their new tags, or all tags.
    #[pyo3(signature = (mapping_or_axes, new_tags = None))]
    fn retag(
        &self,
        mapping_or_axes: &Bound<'_, PyAny>,
        new_tags: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let py = mapping_or_axes.py();
        if mapping_or_axes.is_instance(MAPPING.import(py, "collections.abc", "Mapping")?)? {
            let mapping = mapping_items(mapping_or_axes)?
                .iter()
                .map(|(old, new)| Ok((old.extract()?, new.extract()?)))
                .collect::<PyResult<HashMap<String, String>>>()?;
            lock(&self.state)?.tensor.retag_map(&mapping);
            return Ok(());
        }
        let is_sequence =
            mapping_or_axes.is_instance(SEQUENCE.import(py, "collections.abc", "Sequence")?)?;
        if let Some(new_tags) = new_tags {
            let axes = if mapping_or_axes.is_instance_of::<PyInt>() {
                vec![mapping_or_axes.clone()]
            } else if is_sequence {
                mapping_or_axes.try_iter()?.collect::<PyResult<Vec<_>>>()?
            } else {
                return Err(PyTypeError::new_err(
                    "When new_tags is provided, first argument must be an integer or sequence \
                     of integers",
                ));
            };
            let tags = if new_tags.is_instance_of::<PyString>() {
                vec![new_tags.extract()?]
            } else {
                strings_from_py(new_tags, "new_tags")?
            };
            let axes = axes
                .iter()
                .map(|axis| {
                    if !axis.is_instance_of::<PyInt>() {
                        return Err(PyTypeError::new_err(
                            "Index positions (axes) must be integers",
                        ));
                    }
                    // A negative axis is out of range, as the core reports.
                    Ok(axis.extract::<usize>().unwrap_or(usize::MAX))
                })
                .collect::<PyResult<Vec<_>>>()?;
            lock(&self.state)?.tensor.retag_axes(&axes, &tags)?;
            return Ok(());
        }
        if !is_sequence {
            return Err(PyTypeError::new_err(
                "Expected a sequence of strings for full replacement",
            ));
        }
        let tags = strings_from_py(mapping_or_axes, "tags")?;
        lock(&self.state)?.tensor.retag_all(tags)?;
        Ok(())
    }

    // ------------------------------------------------------------------
    //   Comparison and arithmetic
    // ------------------------------------------------------------------

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.cast::<Self>() else {
            return Ok(py.NotImplemented());
        };
        // Each state is copied out under its own lock, so a tensor compared
        // with itself is locked once at a time.
        let other = other.get().core()?;
        let equal = self.core()?.equal(&other)?;
        Ok(PyBool::new(py, equal).to_owned().into_any().unbind())
    }

    fn __add__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(py, other, Tensor::add)
    }

    fn __sub__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(py, other, Tensor::sub)
    }

    fn __mul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let Some(scalar) = scalar_from_py(other)? else {
            return Ok(py.NotImplemented());
        };
        let product = self.derived(py, self.core()?.mul(scalar)?, true)?;
        Ok(Py::new(py, product)?.into_any())
    }

    fn __rmul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.__mul__(py, other)
    }

    fn __truediv__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if scalar_from_py(other)?.is_none() {
            return Ok(py.NotImplemented());
        }
        // The reciprocal is Python's, as in the prototype, which raises
        // `ZeroDivisionError` for zero.
        let reciprocal = PyInt::new(py, 1).div(other)?;
        self.__mul__(py, &reciprocal)
    }

    fn __neg__(&self, py: Python<'_>) -> PyResult<Self> {
        self.derived(py, self.core()?.neg()?, true)
    }

    // ------------------------------------------------------------------
    //   Structure
    // ------------------------------------------------------------------

    /// Complex conjugate every dense block if dtype is complex, and revert
    /// all index directions.
    #[pyo3(signature = (in_place = false))]
    fn conj<'py>(slf: &Bound<'py, Self>, in_place: bool) -> PyResult<Bound<'py, Self>> {
        let conjugate = slf.get().core()?.conj()?;
        Self::place(slf, conjugate, in_place)
    }

    /// Permute tensor axes according to the provided reordering.
    #[pyo3(signature = (order, in_place = false))]
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 extracts a list by value"
    )]
    fn permute<'py>(
        slf: &Bound<'py, Self>,
        order: Vec<usize>,
        in_place: bool,
    ) -> PyResult<Bound<'py, Self>> {
        let permuted = slf.get().core()?.permute(&order)?;
        Self::place(slf, permuted, in_place)
    }

    /// Transpose tensor axes by reversing the index order.
    #[pyo3(signature = (in_place = false))]
    fn transpose<'py>(slf: &Bound<'py, Self>, in_place: bool) -> PyResult<Bound<'py, Self>> {
        let transposed = slf.get().core()?.transpose()?;
        Self::place(slf, transposed, in_place)
    }
}

impl PyTensor {
    /// A tensor of the given state, whose views are built on first access.
    pub(crate) fn from_parts(
        tensor: Tensor,
        group: Option<Py<PyAny>>,
        indices: Option<Py<PyTuple>>,
    ) -> Self {
        Self {
            state: Arc::new(Mutex::new(Fields {
                tensor,
                group,
                indices,
            })),
            data: PyOnceLock::new(),
            intw: PyOnceLock::new(),
        }
    }

    /// A copy of the core tensor, sharing its blocks.
    pub(crate) fn core(&self) -> PyResult<Tensor> {
        Ok(lock(&self.state)?.tensor.clone())
    }

    /// A tensor computed from this one, of the same group object, and of
    /// the same `Index` objects when `same_indices` holds.
    fn derived(&self, py: Python<'_>, tensor: Tensor, same_indices: bool) -> PyResult<Self> {
        let fields = lock(&self.state)?;
        let group = fields.group.as_ref().map(|group| group.clone_ref(py));
        let indices = fields
            .indices
            .as_ref()
            .filter(|_| same_indices)
            .map(|indices| indices.clone_ref(py));
        drop(fields);
        Ok(Self::from_parts(tensor, group, indices))
    }

    /// A tensor computed from `operands`, of the group object of the first
    /// of them that has one.
    pub(crate) fn from_operands(
        py: Python<'_>,
        tensor: Tensor,
        operands: &[&Self],
    ) -> PyResult<Self> {
        let mut group = None;
        for operand in operands {
            if let Some(found) = &lock(&operand.state)?.group {
                group = Some(found.clone_ref(py));
                break;
            }
        }
        Ok(Self::from_parts(tensor, group, None))
    }

    /// Store `tensor` as the state of this one, keeping the `Index` objects
    /// when `same_indices` holds.
    pub(crate) fn update(&self, tensor: Tensor, same_indices: bool) -> PyResult<()> {
        let mut fields = lock(&self.state)?;
        fields.tensor = tensor;
        if !same_indices {
            fields.indices = None;
        }
        Ok(())
    }

    /// Store `tensor`, of as many indices as this one, as its state, keeping
    /// the `Index` object of each index left as it was.
    fn update_indices(&self, py: Python<'_>, tensor: Tensor) -> PyResult<()> {
        let mut fields = lock(&self.state)?;
        let kept = match (&fields.indices, &fields.group) {
            (Some(stored), Some(group)) => {
                let stored = stored.bind(py);
                let indices = fields
                    .tensor
                    .indices()
                    .iter()
                    .zip(tensor.indices())
                    .enumerate()
                    .map(|(i, (old, new))| {
                        if old == new {
                            stored.get_item(i)
                        } else {
                            Ok(Bound::new(py, PyIndex::from_core(py, new.clone(), group)?)?
                                .into_any())
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                Some(PyTuple::new(py, indices)?.unbind())
            }
            _ => None,
        };
        fields.tensor = tensor;
        fields.indices = kept;
        Ok(())
    }

    /// The outcome of an operation: stored in `slf`, which is returned, when
    /// `in_place` holds, and a new tensor otherwise.
    fn place<'py>(
        slf: &Bound<'py, Self>,
        tensor: Tensor,
        in_place: bool,
    ) -> PyResult<Bound<'py, Self>> {
        if in_place {
            slf.get().update(tensor, false)?;
            return Ok(slf.clone());
        }
        Bound::new(slf.py(), slf.get().derived(slf.py(), tensor, false)?)
    }

    /// The outcome of `operation` on this tensor and `other`, or
    /// `NotImplemented` when `other` is not a tensor.
    fn binary(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        operation: impl FnOnce(&Tensor, &Tensor) -> crate::Result<Tensor>,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.cast::<Self>() else {
            return Ok(py.NotImplemented());
        };
        let other = other.get().core()?;
        let outcome = operation(&self.core()?, &other)?;
        Ok(Py::new(py, self.derived(py, outcome, false)?)?.into_any())
    }

    /// The view of `field`, built in `cell` on first access.
    fn view(
        &self,
        py: Python<'_>,
        cell: &PyOnceLock<Py<PyTensorField>>,
        field: Field,
    ) -> PyResult<Py<PyTensorField>> {
        let view = cell.get_or_try_init(py, || {
            Py::new(
                py,
                PyTensorField {
                    state: Arc::clone(&self.state),
                    field,
                },
            )
        })?;
        Ok(view.clone_ref(py))
    }
}

// ----------------------------------------------------------------------
//   Views of the blocks and the intertwiners
// ----------------------------------------------------------------------

/// The field of a tensor a view maps.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Field {
    /// The dense blocks, `data`.
    Blocks,
    /// The intertwiners, `intw`.
    Intertwiners,
}

/// A value of a field, out of the lock.
enum Entry {
    Block(Dense),
    Bridge(Bridge),
}

impl Field {
    /// The name of the field as an attribute of a tensor.
    const fn name(self) -> &'static str {
        match self {
            Self::Blocks => "data",
            Self::Intertwiners => "intw",
        }
    }

    /// The keys of the field, in order.
    fn keys(self, fields: &Fields) -> PyResult<Vec<BlockKey>> {
        Ok(match self {
            Self::Blocks => fields.tensor.data().keys().cloned().collect(),
            Self::Intertwiners => bridges(fields)?.keys().cloned().collect(),
        })
    }

    /// The entries of the field, in order.
    fn entries(self, fields: &Fields) -> PyResult<Vec<(BlockKey, Entry)>> {
        Ok(match self {
            Self::Blocks => fields
                .tensor
                .data()
                .iter()
                .map(|(key, block)| (key.clone(), Entry::Block(block.shallow_clone())))
                .collect(),
            Self::Intertwiners => bridges(fields)?
                .iter()
                .map(|(key, bridge)| (key.clone(), Entry::Bridge(bridge.clone())))
                .collect(),
        })
    }

    /// A dict of the entries of the field, in order, sharing their values.
    fn to_dict<'py>(self, py: Python<'py>, state: &State) -> PyResult<Bound<'py, PyDict>> {
        let entries = self.entries(&*lock(state)?)?;
        let dict = PyDict::new(py);
        for (key, entry) in entries {
            dict.set_item(charges_to_py(py, &key)?, entry_to_py(py, entry)?)?;
        }
        Ok(dict)
    }

    /// The number of entries of the field.
    fn len(self, fields: &Fields) -> PyResult<usize> {
        Ok(match self {
            Self::Blocks => fields.tensor.data().len(),
            Self::Intertwiners => bridges(fields)?.len(),
        })
    }

    /// The entry of `key`, if any.
    fn get(self, fields: &Fields, key: &BlockKey) -> PyResult<Option<Entry>> {
        Ok(match self {
            Self::Blocks => fields
                .tensor
                .data()
                .get(key)
                .map(|block| Entry::Block(block.shallow_clone())),
            Self::Intertwiners => bridges(fields)?.get(key).cloned().map(Entry::Bridge),
        })
    }

    /// Store `entry` under `key`, keeping its place when the key exists.
    fn insert(self, fields: &mut Fields, key: BlockKey, entry: Entry) -> PyResult<()> {
        match (self, entry) {
            (Self::Blocks, Entry::Block(block)) => {
                fields.tensor.data_mut().insert(key, block);
            }
            (Self::Intertwiners, Entry::Bridge(bridge)) => {
                bridges_mut(fields)?.insert(key, bridge);
            }
            _ => {
                return Err(PyRuntimeError::new_err(
                    "internal error: an entry of the other field",
                ));
            }
        }
        Ok(())
    }

    /// Remove the entry of `key`, keeping the order of the others.
    fn remove(self, fields: &mut Fields, key: &BlockKey) -> PyResult<Option<Entry>> {
        Ok(match self {
            Self::Blocks => fields.tensor.data_mut().shift_remove(key).map(Entry::Block),
            Self::Intertwiners => bridges_mut(fields)?.shift_remove(key).map(Entry::Bridge),
        })
    }

    /// Remove the last entry.
    fn pop_last(self, fields: &mut Fields) -> PyResult<Option<(BlockKey, Entry)>> {
        Ok(match self {
            Self::Blocks => fields
                .tensor
                .data_mut()
                .pop()
                .map(|(key, block)| (key, Entry::Block(block))),
            Self::Intertwiners => bridges_mut(fields)?
                .pop()
                .map(|(key, bridge)| (key, Entry::Bridge(bridge))),
        })
    }

    /// Remove every entry.
    fn clear(self, fields: &mut Fields) -> PyResult<()> {
        match self {
            Self::Blocks => fields.tensor.data_mut().clear(),
            Self::Intertwiners => bridges_mut(fields)?.clear(),
        }
        Ok(())
    }

    /// Read a Python value into an entry of the field.
    fn entry_from_py(self, value: &Bound<'_, PyAny>) -> PyResult<Entry> {
        match self {
            Self::Blocks => Ok(Entry::Block(tensor_from_py(value, |_| {
                "Blocks must be torch tensors".to_owned()
            })?)),
            Self::Intertwiners => Ok(Entry::Bridge(
                bridge_from_py(value, "intw values")?.get().core()?,
            )),
        }
    }
}

/// The intertwiners of a tensor, for a view of them.
fn bridges(fields: &Fields) -> PyResult<&Intertwiners> {
    fields.tensor.intw().ok_or_else(no_intertwiners)
}

/// The intertwiners of a tensor, for a view of them to edit.
fn bridges_mut(fields: &mut Fields) -> PyResult<&mut Intertwiners> {
    fields.tensor.intw_mut().ok_or_else(no_intertwiners)
}

/// The error of a view of intertwiners whose tensor no longer has any.
fn no_intertwiners() -> PyErr {
    PyValueError::new_err("the tensor no longer has intertwiners: its intw was set to None")
}

/// The Python value of an entry: a `torch.Tensor` or a `Bridge`.
fn entry_to_py(py: Python<'_>, entry: Entry) -> PyResult<Bound<'_, PyAny>> {
    match entry {
        Entry::Block(block) => tensor_to_py(py, block),
        Entry::Bridge(bridge) => Ok(Bound::new(py, PyBridge::from_core(bridge))?.into_any()),
    }
}

/// A live view of the blocks or the intertwiners of a tensor.
///
/// A mutable mapping from block keys to the entries of the tensor, in the
/// order they were inserted, as the dict of the prototype keeps them. A key
/// is a tuple of charges, read in the group of the tensor.
#[pyclass(
    name = "TensorField",
    module = "nicole._engine.tensor",
    frozen,
    mapping
)]
pub(crate) struct PyTensorField {
    state: State,
    field: Field,
}

#[pymethods]
impl PyTensorField {
    fn __len__(&self) -> PyResult<usize> {
        self.field.len(&*lock(&self.state)?)
    }

    fn __getitem__<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = key.py();
        let entry = match self.parse(key) {
            Ok(parsed) => self.field.get(&*lock(&self.state)?, &parsed)?,
            Err(_) => None,
        };
        let Some(entry) = entry else {
            return Err(PyKeyError::new_err(key.clone().unbind()));
        };
        entry_to_py(py, entry)
    }

    fn __setitem__(&self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let key = self.parse(key)?;
        let entry = self.field.entry_from_py(value)?;
        self.field.insert(&mut *lock(&self.state)?, key, entry)
    }

    fn __delitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<()> {
        let removed = match self.parse(key) {
            Ok(parsed) => self.field.remove(&mut *lock(&self.state)?, &parsed)?,
            Err(_) => None,
        };
        if removed.is_none() {
            return Err(PyKeyError::new_err(key.clone().unbind()));
        }
        Ok(())
    }

    fn __contains__(&self, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(key) = self.parse(key) else {
            return Ok(false);
        };
        Ok(self.field.get(&*lock(&self.state)?, &key)?.is_some())
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        // A snapshot of the keys: editing the tensor while iterating neither
        // raises nor shows in the iteration.
        Ok(self.key_list(py)?.try_iter()?.into_any())
    }

    /// A set-like view of the keys.
    fn keys<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        KEYS_VIEW
            .import(slf.py(), "collections.abc", "KeysView")?
            .call1((slf,))
    }

    /// A view of the values.
    fn values<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        VALUES_VIEW
            .import(slf.py(), "collections.abc", "ValuesView")?
            .call1((slf,))
    }

    /// A set-like view of the `(key, value)` pairs.
    fn items<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        ITEMS_VIEW
            .import(slf.py(), "collections.abc", "ItemsView")?
            .call1((slf,))
    }

    /// The value of `key`, or `default` when the key is absent.
    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = key.py();
        let entry = match self.parse(key) {
            Ok(parsed) => self.field.get(&*lock(&self.state)?, &parsed)?,
            Err(_) => None,
        };
        match entry {
            Some(entry) => entry_to_py(py, entry),
            None => Ok(default.unwrap_or_else(|| py.None().into_bound(py))),
        }
    }

    /// Remove `key` and return its value, or `default` when given and the
    /// key is absent.
    #[pyo3(signature = (key, *default))]
    fn pop<'py>(
        &self,
        key: &Bound<'py, PyAny>,
        default: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = key.py();
        let removed = match self.parse(key) {
            Ok(parsed) => self.field.remove(&mut *lock(&self.state)?, &parsed)?,
            Err(_) => None,
        };
        match (removed, default.len()) {
            (Some(entry), _) => entry_to_py(py, entry),
            (None, 0) => Err(PyKeyError::new_err(key.clone().unbind())),
            (None, 1) => default.get_item(0),
            (None, given) => Err(PyTypeError::new_err(format!(
                "pop expected at most 2 arguments, got {}",
                given + 1
            ))),
        }
    }

    /// Remove and return the last `(key, value)` pair inserted.
    fn popitem<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyAny>)> {
        let Some((key, entry)) = self.field.pop_last(&mut *lock(&self.state)?)? else {
            return Err(PyKeyError::new_err(format!(
                "popitem(): {} is empty",
                self.field.name()
            )));
        };
        Ok((charges_to_py(py, &key)?, entry_to_py(py, entry)?))
    }

    /// The value of `key`, stored as `default` first when the key is absent.
    fn setdefault<'py>(
        &self,
        key: &Bound<'py, PyAny>,
        default: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = key.py();
        let parsed = self.parse(key)?;
        if let Some(entry) = self.field.get(&*lock(&self.state)?, &parsed)? {
            return entry_to_py(py, entry);
        }
        let entry = self.field.entry_from_py(default)?;
        self.field.insert(&mut *lock(&self.state)?, parsed, entry)?;
        Ok(default.clone())
    }

    /// Store the pairs of a mapping or an iterable of pairs, and of the
    /// keyword arguments.
    #[pyo3(signature = (other = None, **kwargs))]
    fn update(
        &self,
        other: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let mut pairs = Vec::new();
        if let Some(other) = other {
            let py = other.py();
            if other.is_instance(MAPPING.import(py, "collections.abc", "Mapping")?)? {
                pairs.extend(mapping_items(other)?);
            } else {
                for pair in other.try_iter()? {
                    pairs.push(pair?.extract()?);
                }
            }
        }
        if let Some(kwargs) = kwargs {
            pairs.extend(kwargs.iter());
        }
        // Every pair is read before any is stored, so a fault leaves the
        // tensor as it was.
        let entries = pairs
            .iter()
            .map(|(key, value)| Ok((self.parse(key)?, self.field.entry_from_py(value)?)))
            .collect::<PyResult<Vec<_>>>()?;
        let mut fields = lock(&self.state)?;
        for (key, entry) in entries {
            self.field.insert(&mut fields, key, entry)?;
        }
        Ok(())
    }

    /// Remove every entry.
    fn clear(&self) -> PyResult<()> {
        self.field.clear(&mut *lock(&self.state)?)
    }

    /// A dict of the entries, a shallow copy as `dict.copy` makes.
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.field.to_dict(py, &self.state)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.copy(other.py())?.eq(other)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.copy(py)?.repr()?.to_string())
    }
}

impl PyTensorField {
    /// A key of the tensor, its charges read in the group of the tensor.
    fn parse(&self, key: &Bound<'_, PyAny>) -> PyResult<BlockKey> {
        let group = lock(&self.state)?.key_group();
        key_from_py(&group, key)
    }

    /// The keys, in order, as a list of tuples.
    fn key_list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let keys = self.field.keys(&*lock(&self.state)?)?;
        let keys = keys
            .iter()
            .map(|key| charges_to_py(py, key))
            .collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, keys)
    }
}

// ----------------------------------------------------------------------
//   Conversions
// ----------------------------------------------------------------------

/// The core indices of `indices`, and the group object of the first one.
fn index_parts(py: Python<'_>, indices: &[Bound<'_, PyIndex>]) -> (Vec<Index>, Option<Py<PyAny>>) {
    let core = indices
        .iter()
        .map(|index| index.get().core().clone())
        .collect();
    let group = indices.first().map(|first| first.get().group(py));
    (core, group)
}

/// The group the charges of the keys of a tensor of `indices` are read in.
pub(crate) fn key_group_of(indices: &[Index]) -> SymmetryGroup {
    indices.first().map_or(
        SymmetryGroup::Elementary(ElementaryGroup::U1(U1Group)),
        |first| first.group().clone(),
    )
}

/// The 1-based position `i` of a block in display order, as the core takes
/// it. A negative position is refused here, worded as the core refuses one
/// out of range.
fn block_position(tensor: &Tensor, i: i64) -> PyResult<usize> {
    usize::try_from(i).map_err(|_| block_id_out_of_range(i, tensor.data().len()).into())
}

/// A block key: a tuple of charges of `group`.
///
/// # Errors
///
/// `TypeError` for a value that is not a tuple, and the errors of reading a
/// charge.
pub(crate) fn key_from_py(group: &SymmetryGroup, key: &Bound<'_, PyAny>) -> PyResult<BlockKey> {
    let Ok(tuple) = key.cast::<PyTuple>() else {
        return Err(PyTypeError::new_err(format!(
            "block keys must be tuples of charges, got {}",
            type_name(key)?
        )));
    };
    Ok(charges_from_py(group, tuple)?.into_boxed_slice())
}

/// The blocks of a mapping from keys to `torch.Tensor` objects.
pub(crate) fn blocks_from_py(
    group: &SymmetryGroup,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<Blocks> {
    mapping_items(mapping)?
        .iter()
        .map(|(key, block)| {
            let block = tensor_from_py(block, |_| "Blocks must be torch tensors".to_owned())?;
            Ok((key_from_py(group, key)?, block))
        })
        .collect()
}

/// The intertwiners of a mapping from keys to `Bridge` objects.
fn intertwiners_from_py(
    group: &SymmetryGroup,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<Intertwiners> {
    mapping_items(mapping)?
        .iter()
        .map(|(key, bridge)| {
            let bridge = bridge_from_py(bridge, "intw values")?.get().core()?;
            Ok((key_from_py(group, key)?, bridge))
        })
        .collect()
}

/// The strings of an iterable, `what` naming it in the error.
pub(crate) fn strings_from_py(values: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<String>> {
    values
        .try_iter()?
        .map(|value| {
            let value = value?;
            value
                .extract::<String>()
                .map_err(|_| match type_name(&value) {
                    Ok(name) => PyTypeError::new_err(format!("{what} must be strings, got {name}")),
                    Err(error) => error,
                })
        })
        .collect()
}

/// A Python number as a core scalar, or `None` for any other value.
///
/// # Errors
///
/// `OverflowError` for an integer outside the range of `i64`.
fn scalar_from_py(value: &Bound<'_, PyAny>) -> PyResult<Option<Scalar>> {
    if let Ok(flag) = value.cast::<PyBool>() {
        return Ok(Some(Scalar::Bool(flag.is_true())));
    }
    if let Ok(int) = value.cast::<PyInt>() {
        return Ok(Some(Scalar::Int(int.extract()?)));
    }
    if let Ok(float) = value.cast::<PyFloat>() {
        return Ok(Some(Scalar::Float(float.value())));
    }
    if let Ok(complex) = value.cast::<PyComplex>() {
        return Ok(Some(Scalar::Complex {
            re: complex.real(),
            im: complex.imag(),
        }));
    }
    Ok(None)
}

/// The Python number of a core scalar.
fn scalar_to_py(py: Python<'_>, value: Scalar) -> Bound<'_, PyAny> {
    match value {
        Scalar::Bool(value) => PyBool::new(py, value).to_owned().into_any(),
        Scalar::Int(value) => PyInt::new(py, value).into_any(),
        Scalar::Float(value) => PyFloat::new(py, value).into_any(),
        Scalar::Complex { re, im } => PyComplex::from_doubles(py, re, im).into_any(),
    }
}

/// The device a constructor places a tensor on: `device`, or the default
/// device of torch.
pub(crate) fn target_device(py: Python<'_>, device: Option<&Bound<'_, PyAny>>) -> PyResult<Device> {
    match device {
        Some(device) => device_from_py(device),
        None => default_device(py),
    }
}

/// A sampler of standard normal blocks by `torch.randn`.
///
/// With a seed, the samples come from a generator on `device` seeded with
/// it, as the prototype draws them; without one, from the global generator.
fn sampler<'py>(
    py: Python<'py>,
    seed: Option<&Bound<'py, PyAny>>,
    device: Device,
) -> PyResult<impl FnMut(&[i64], Kind, Device) -> PyResult<Dense> + 'py> {
    let torch = py.import("torch")?;
    let generator = match seed {
        Some(seed) => {
            let options = PyDict::new(py);
            options.set_item("device", device_to_py(py, device)?)?;
            let generator = torch.getattr("Generator")?.call((), Some(&options))?;
            generator.call_method1("manual_seed", (seed,))?;
            Some(generator)
        }
        None => None,
    };
    let randn = torch.getattr("randn")?;
    Ok(move |shape: &[i64], kind: Kind, device: Device| {
        let options = PyDict::new(py);
        options.set_item("generator", generator.as_ref())?;
        options.set_item("device", device_to_py(py, device)?)?;
        options.set_item("dtype", kind_to_py(py, kind)?)?;
        let sample = randn.call((PyTuple::new(py, shape)?,), Some(&options))?;
        tensor_from_py(&sample, |type_repr| {
            format!("internal error: torch.randn returned {type_repr}")
        })
    })
}
