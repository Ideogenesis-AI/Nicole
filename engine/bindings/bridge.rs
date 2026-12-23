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

//! The module `nicole._engine.symmetry.delegate`: `Bridge` and the relays to
//! yuzuha.
//!
//! The core computes on the specifications of the yuzuha crate. Python sees
//! those of the installed `yuzuha` package, as it does with the prototype: a
//! `yuzuha.CGSpec` given to the engine is read into the crate's, and one the
//! engine returns is built from the crate's through `yuzuha.CGSpec.from_edges`.
//! A `Bridge` builds its Python specification on first access and keeps it,
//! or keeps the one it was given. A bridge derived from another, by `to`,
//! `clone`, or a sum or compression of blocks, shares that specification.

use std::sync::Arc;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyTuple, PyType};
use tch::Kind;
use yuzuha::{CGSpec, Edge, Spin};

use super::submodule;
use super::symmetry::PySymmetryGroup;
use super::torch::{
    Shared, default_device, device_from_py, kind_from_py, tensor_from_py, tensor_to_py,
};
use super::typing::{charge_from_py, direction_from_py, type_name};
use crate::Error;
use crate::bridge::{self, Bridge, SerializedBridge};
use crate::symmetry::SymmetryGroup;
use crate::typing::Direction;

/// The class `yuzuha.CGSpec`.
static CGSPEC: PyOnceLock<Py<PyType>> = PyOnceLock::new();
/// The class `yuzuha.Edge`.
static EDGE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
/// The class `yuzuha.Spin`.
static SPIN: PyOnceLock<Py<PyType>> = PyOnceLock::new();
/// The function `deserialize` of this module, as pickle finds it by name.
static DESERIALIZE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// Create `nicole._engine.symmetry.delegate` as a submodule of the symmetry
/// package.
pub(super) fn module<'py>(
    symmetry: &Bound<'py, PyModule>,
    typing: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyModule>> {
    let py = symmetry.py();
    let module = submodule(symmetry, "delegate")?;
    module.add_class::<PyBridge>()?;

    // The prototype memoizes `canonical_bridge` with `functools.lru_cache`,
    // and so does the engine, so that the cache behaves alike, down to
    // `cache_info` and `cache_clear`.
    let uncached = wrap_pyfunction!(canonical_bridge, &module)?;
    let cached = py
        .import("functools")?
        .call_method1("lru_cache", (1024,))?
        .call1((uncached,))?;
    module.add("canonical_bridge", cached)?;
    module.add_function(wrap_pyfunction!(serialize, &module)?)?;
    module.add_function(wrap_pyfunction!(deserialize, &module)?)?;
    module.add_function(wrap_pyfunction!(fs_phase, &module)?)?;
    module.add_function(wrap_pyfunction!(compute_xsymbol, &module)?)?;
    module.add_function(wrap_pyfunction!(compute_rsymbol, &module)?)?;

    // The prototype's module imports these, so they are its attributes, but
    // it defines none of them.
    for name in ["Charge", "Direction"] {
        module.setattr(name, typing.getattr(name)?)?;
    }
    for name in ["SymmetryGroup", "ProductGroup", "SU2Group"] {
        module.setattr(name, symmetry.getattr(name)?)?;
    }
    Ok(module)
}

/// Storage container for SU(2) CG tensor data using yuzuha canonical bases.
///
/// The Python class of [`Bridge`]: a `yuzuha.CGSpec` and a weight matrix of
/// shape `(num_components, om_dimension)`.
#[pyclass(name = "Bridge", module = "nicole._engine.symmetry.delegate", frozen)]
pub(crate) struct PyBridge {
    bridge: Shared<Bridge>,
    /// The Python specification, given or built on first access, and shared
    /// with the bridges derived from this one.
    cgspec: Arc<PyOnceLock<Py<PyAny>>>,
}

#[pymethods]
impl PyBridge {
    /// The fields, in order, for positional patterns in `match` statements.
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("cgspec", "weights")
    }

    #[new]
    #[pyo3(signature = (cgspec, weights))]
    fn new(cgspec: &Bound<'_, PyAny>, weights: &Bound<'_, PyAny>) -> PyResult<Self> {
        let weights = tensor_from_py(weights, |type_repr| {
            format!("weights must be a torch.Tensor, got {type_repr}")
        })?;
        let bridge = Bridge::new(cgspec_from_py(cgspec)?, weights)?;
        Ok(Self::with_cgspec(cgspec, bridge))
    }

    /// The `yuzuha.CGSpec` identifying the canonical bases of the OM space.
    #[getter]
    fn cgspec<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cgspec = self.cgspec.get_or_try_init(py, || {
            Ok::<_, PyErr>(cgspec_to_py(py, self.core()?.cgspec())?.unbind())
        })?;
        Ok(cgspec.bind(py).clone())
    }

    /// The weight matrix, of shape `(num_components, om_dimension)`.
    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        tensor_to_py(py, self.core()?.weights().shallow_clone())
    }

    /// Return the dimension of the outer multiplicity space.
    #[getter]
    fn om_dimension(&self) -> PyResult<usize> {
        Ok(self.core()?.om_dimension())
    }

    /// Return the number of component rows in the weight matrix.
    #[getter]
    fn num_components(&self) -> PyResult<usize> {
        Ok(self.core()?.num_components())
    }

    /// Return the number of external edges in the `CGSpec`.
    #[getter]
    fn num_external(&self) -> PyResult<usize> {
        Ok(self.core()?.num_external())
    }

    /// Return the device where the weight matrix is stored.
    #[getter]
    fn device<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.weights(py)?.getattr("device")
    }

    /// Move Bridge to a new device and optionally convert dtype.
    ///
    /// Returns the bridge itself when its weights are already on the target
    /// device with the target dtype.
    #[pyo3(signature = (device = None, dtype = None))]
    fn to<'py>(
        slf: &Bound<'py, Self>,
        device: Option<&Bound<'py, PyAny>>,
        dtype: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Self>> {
        let py = slf.py();
        let this = slf.get();
        let core = this.core()?;
        let device = device.map_or(Ok(core.device()), device_from_py)?;
        let kind = dtype.map_or(Ok(core.kind()), kind_from_py)?;
        if device == core.device() && kind == core.kind() {
            return Ok(slf.clone());
        }
        Bound::new(py, this.derived(core.to(device, kind)?))
    }

    /// Create a deep copy of this Bridge with cloned weights.
    fn clone(&self) -> PyResult<Self> {
        Ok(self.derived(self.core()?.deep_clone()?))
    }

    /// Return a new Bridge with flipped edge directions (conjugation).
    ///
    /// The weights are scaled by the cumulated Frobenius-Schur phase (±1),
    /// and not conjugated: their values are real whatever their dtype.
    fn conj(&self) -> PyResult<Self> {
        Ok(Self::from_core(self.core()?.conj()?))
    }

    /// Return the conjugation phase for this Bridge, `+1.0` or `-1.0`.
    fn conj_phase(&self) -> PyResult<f64> {
        Ok(self.core()?.conj_phase()?)
    }

    /// Return a new Bridge with edge directions inverted at the specified
    /// positions, and the weights unchanged.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "PyO3 extracts a list by value"
    )]
    fn invert_edges(&self, positions: Vec<usize>) -> PyResult<Self> {
        Ok(Self::from_core(self.core()?.invert_edges(&positions)?))
    }

    /// Return a new Bridge with a trivial neutral edge inserted at the given
    /// position.
    fn insert_edge(&self, position: usize, direction: &Bound<'_, PyAny>) -> PyResult<Self> {
        let direction = direction_from_py(direction)?;
        Ok(Self::from_core(
            self.core()?.insert_edge(position, direction)?,
        ))
    }

    /// Return a new Bridge with the trivial neutral edge at `position`
    /// removed.
    fn remove_edge(&self, position: usize) -> PyResult<Self> {
        Ok(Self::from_core(self.core()?.remove_edge(position)?))
    }

    /// Construct a Bridge from a `BlockKey` and corresponding directions.
    ///
    /// The group is `SU2Group` or a `ProductGroup` with `SU2Group` as its last
    /// component. Without `weights`, the bridge has one component, whose
    /// first weight is one and the others zero, of `dtype` on `device`, or on
    /// the default device of torch.
    #[staticmethod]
    #[pyo3(
        signature = (group, key, directions, weights = None, dtype = None, device = None),
        text_signature = "(group, key, directions, weights=None, dtype=torch.float64, device=None)"
    )]
    fn from_block(
        group: &Bound<'_, PyAny>,
        key: &Bound<'_, PyAny>,
        directions: &Bound<'_, PyAny>,
        weights: Option<&Bound<'_, PyAny>>,
        dtype: Option<&Bound<'_, PyAny>>,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let py = group.py();
        let group = core_group(group)?;
        let key = key
            .try_iter()?
            .map(|charge| charge_from_py(group, &charge?))
            .collect::<PyResult<Vec<_>>>()?;
        let directions = directions
            .try_iter()?
            .map(|direction| direction_from_py(&direction?))
            .collect::<PyResult<Vec<Direction>>>()?;
        let weights = weights
            .map(|weights| {
                tensor_from_py(weights, |type_repr| {
                    format!("weights must be a torch.Tensor, got {type_repr}")
                })
            })
            .transpose()?;
        let kind = dtype.map_or(Ok(Kind::Double), kind_from_py)?;
        let device = match device {
            Some(device) => device_from_py(device)?,
            None => default_device(py)?,
        };
        let bridge = Bridge::from_block(group, &key, &directions, weights, kind, device)?;
        Ok(Self::from_core(bridge))
    }

    fn __eq__(&self, other: &Bound<'_, Self>) -> PyResult<bool> {
        Ok(self.core()?.equal(&other.get().core()?)?)
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        // The prototype is a frozen dataclass, which hashes the tuple of its
        // fields: the specification by value, the weights by identity.
        self.fields(py)?.hash()
    }

    /// Pickle the bridge as the dict of `serialize`, rebuilt by `deserialize`
    /// on the device of the weights.
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let py = slf.py();
        // A `yuzuha.CGSpec` does not pickle, and its edges do.
        let deserialize =
            DESERIALIZE.import(py, "nicole._engine.symmetry.delegate", "deserialize")?;
        let args = PyTuple::new(py, [serialize(slf)?.into_any(), slf.get().device(py)?])?;
        Ok((deserialize.clone(), args))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Bridge(cgspec={}, weights={})",
            self.cgspec(py)?.repr()?,
            self.weights(py)?.repr()?
        ))
    }
}

impl PyBridge {
    /// The Python bridge of a core bridge, whose Python specification is
    /// built on first access.
    pub(crate) fn from_core(bridge: Bridge) -> Self {
        Self {
            bridge: Shared::new(bridge),
            cgspec: Arc::new(PyOnceLock::new()),
        }
    }

    /// The Python bridge of a core bridge, keeping `cgspec`, the Python form
    /// of its specification.
    fn with_cgspec(cgspec: &Bound<'_, PyAny>, bridge: Bridge) -> Self {
        let this = Self::from_core(bridge);
        // A fresh cell takes any value.
        let _ = this.cgspec.set(cgspec.py(), cgspec.clone().unbind());
        this
    }

    /// The Python bridge of `bridge`, derived from this one with the same
    /// specification, whose Python form the two share whichever builds it.
    pub(crate) fn derived(&self, bridge: Bridge) -> Self {
        Self {
            bridge: Shared::new(bridge),
            cgspec: Arc::clone(&self.cgspec),
        }
    }

    /// The core bridge behind the object, sharing its weights.
    pub(crate) fn core(&self) -> PyResult<Bridge> {
        self.bridge.get()
    }

    /// The fields as a tuple, `(cgspec, weights)`.
    fn fields<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, [self.cgspec(py)?, self.weights(py)?])
    }
}

/// Return a shared Bridge whose every weight equals `value`.
///
/// Repeated calls return the identical object, so the weights must never be
/// written to in place. Use `Bridge.clone` where private storage is needed.
#[pyfunction]
fn canonical_bridge(
    cgspec: &Bound<'_, PyAny>,
    value: f64,
    num_components: i64,
    dtype: &Bound<'_, PyAny>,
    device: &Bound<'_, PyAny>,
) -> PyResult<PyBridge> {
    let bridge = bridge::canonical_bridge(
        &cgspec_from_py(cgspec)?,
        value,
        num_components,
        kind_from_py(dtype)?,
        device_from_py(device)?,
    )?;
    Ok(PyBridge::with_cgspec(cgspec, bridge))
}

/// Serialize a Bridge to a plain dict of primitives and a `torch.Tensor`.
///
/// The dict is `{"edges": tuple of (two_j, dir_sign), "weights": tensor}`,
/// with `dir_sign` `+1` for an incoming edge and `-1` for an outgoing one.
#[pyfunction]
fn serialize<'py>(bridge: &Bound<'py, PyBridge>) -> PyResult<Bound<'py, PyDict>> {
    serialized_bridge_to_py(bridge.py(), bridge::serialize(&bridge.get().core()?))
}

/// Reconstruct a Bridge from a dict produced by `serialize`.
///
/// The weights are moved to `device` and, when `dtype` is given, converted
/// to it.
#[pyfunction]
#[pyo3(signature = (d, device = None, dtype = None), text_signature = "(d, device='cpu', dtype=None)")]
fn deserialize(
    d: &Bound<'_, PyAny>,
    device: Option<&Bound<'_, PyAny>>,
    dtype: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyBridge> {
    let SerializedBridge { edges, weights } = serialized_bridge_from_py(d)?;
    let device = match device {
        Some(device) => device_from_py(device)?,
        None => tch::Device::Cpu,
    };
    let kind = dtype.map(kind_from_py).transpose()?;
    Ok(PyBridge::from_core(bridge::deserialize(
        &edges, &weights, device, kind,
    )?))
}

/// The dict of a serialized bridge, `{"edges": ..., "weights": ...}`, as
/// `serialize` returns it.
pub(crate) fn serialized_bridge_to_py(
    py: Python<'_>,
    serialized: SerializedBridge,
) -> PyResult<Bound<'_, PyDict>> {
    let dict = PyDict::new(py);
    let edges = serialized
        .edges
        .iter()
        .map(|&(two_j, direction)| (two_j, direction.value()));
    dict.set_item("edges", PyTuple::new(py, edges)?)?;
    dict.set_item("weights", tensor_to_py(py, serialized.weights)?)?;
    Ok(dict)
}

/// Read the entries `"edges"` and `"weights"` of a serialized bridge from
/// `d`, which may hold others.
pub(crate) fn serialized_bridge_from_py(d: &Bound<'_, PyAny>) -> PyResult<SerializedBridge> {
    let edges = d
        .get_item("edges")?
        .try_iter()?
        .map(|item| {
            let (two_j, direction): (i64, Bound<'_, PyAny>) = item?.extract()?;
            Ok((two_j, direction_from_py(&direction)?))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let weights = tensor_from_py(&d.get_item("weights")?, |type_repr| {
        format!("weights must be a torch.Tensor, got {type_repr}")
    })?;
    Ok(SerializedBridge { edges, weights })
}

/// Return the Frobenius-Schur phase `(-1)^{2j}` for the SU(2) part of a
/// charge, or `1.0` for an Abelian group.
#[pyfunction]
fn fs_phase(group: &Bound<'_, PyAny>, charge: &Bound<'_, PyAny>) -> PyResult<f64> {
    let group = core_group(group)?;
    Ok(bridge::fs_phase(group, &charge_from_py(group, charge)?)?)
}

/// Compute the X-symbol for contracting two CG tensors.
///
/// Returns the X-symbol of shape `(om_a, om_b, om_c)`, on the device and of
/// the dtype of `bridge_a`, and the `yuzuha.CGSpec` of the outcome.
#[pyfunction]
#[allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 extracts a list by value"
)]
fn compute_xsymbol<'py>(
    bridge_a: &Bound<'py, PyBridge>,
    bridge_b: &Bound<'py, PyBridge>,
    axes_a: Vec<usize>,
    axes_b: Vec<usize>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let py = bridge_a.py();
    let (x, spec_c) = bridge::compute_xsymbol(
        &bridge_a.get().core()?,
        &bridge_b.get().core()?,
        &axes_a,
        &axes_b,
    )?;
    Ok((tensor_to_py(py, x)?, cgspec_to_py(py, &spec_c)?))
}

/// Compute the R-symbol for permuting the external edges of a CG tensor.
///
/// Returns the R-symbol of shape `(om_original, om_permuted)`, on the device
/// and of the dtype of `bridge`, and the permuted `yuzuha.CGSpec`.
#[pyfunction]
#[allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 extracts a list by value"
)]
fn compute_rsymbol<'py>(
    bridge: &Bound<'py, PyBridge>,
    permutation: Vec<usize>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let py = bridge.py();
    let (r, spec_permuted) = bridge::compute_rsymbol(&bridge.get().core()?, &permutation)?;
    Ok((tensor_to_py(py, r)?, cgspec_to_py(py, &spec_permuted)?))
}

/// The core group of a Python symmetry group of the engine.
///
/// # Errors
///
/// `TypeError` for any other value.
pub(crate) fn core_group<'a>(group: &'a Bound<'_, PyAny>) -> PyResult<&'a SymmetryGroup> {
    match group.cast::<PySymmetryGroup>() {
        Ok(group) => Ok(group.get().core()),
        Err(_) => Err(PyTypeError::new_err(format!(
            "group must be a symmetry group of the engine, got {}",
            type_name(group)?
        ))),
    }
}

/// Read a `yuzuha.CGSpec` into a specification of the yuzuha crate.
///
/// # Errors
///
/// `TypeError` for a value that is not a `yuzuha.CGSpec`.
pub(crate) fn cgspec_from_py(value: &Bound<'_, PyAny>) -> PyResult<CGSpec> {
    let py = value.py();
    if !value.is_instance(CGSPEC.import(py, "yuzuha", "CGSpec")?)? {
        return Err(PyTypeError::new_err(format!(
            "cgspec must be a yuzuha.CGSpec, got {}",
            type_name(value)?
        )));
    }
    let spins: Vec<i32> = value.call_method0("get_spins")?.extract()?;
    let signs: Vec<i8> = value.call_method0("get_directions")?.extract()?;
    let edges = spins
        .into_iter()
        .zip(signs)
        .map(|(two_j, sign)| {
            let spin = Spin::new(two_j)?;
            Ok(if sign > 0 {
                Edge::incoming(spin)
            } else {
                Edge::outgoing(spin)
            })
        })
        .collect::<Result<Vec<_>, yuzuha::YuzuhaError>>()
        .map_err(Error::from)?;
    Ok(CGSpec::from_edges(edges).map_err(Error::from)?)
}

/// Build the `yuzuha.CGSpec` of a specification of the yuzuha crate.
pub(crate) fn cgspec_to_py<'py>(py: Python<'py>, cgspec: &CGSpec) -> PyResult<Bound<'py, PyAny>> {
    let spin = SPIN.import(py, "yuzuha", "Spin")?;
    let edge = EDGE.import(py, "yuzuha", "Edge")?;
    let edges = cgspec
        .edges
        .iter()
        .map(|item| {
            let constructor = if item.dir.sign() > 0 {
                "incoming"
            } else {
                "outgoing"
            };
            edge.call_method1(constructor, (spin.call1((item.j.twice(),))?,))
        })
        .collect::<PyResult<Vec<_>>>()?;
    CGSPEC
        .import(py, "yuzuha", "CGSpec")?
        .call_method1("from_edges", (edges,))
}
