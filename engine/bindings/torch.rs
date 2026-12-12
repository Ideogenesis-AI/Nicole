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

//! Conversion of tensors, dtypes, and devices between torch and the core.
//!
//! A tensor crosses without a copy: both sides hold the same libtorch tensor,
//! and a tensor that came from Python returns as the very object it was.
//!
//! Classes that hold tensors keep them in a [`Shared`]. PyO3 requires a class
//! to be `Sync`, and a [`Tensor`] is only `Send`.

use std::sync::Mutex;

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3_tch::PyTensor;
use tch::{Device, Kind, Tensor};

use super::typing::type_name;

/// The dtypes of torch by their attribute names, one for each core kind.
const DTYPE_NAMES: [(Kind, &str); 20] = [
    (Kind::Uint8, "uint8"),
    (Kind::Int8, "int8"),
    (Kind::Int16, "int16"),
    (Kind::Int, "int32"),
    (Kind::Int64, "int64"),
    (Kind::Half, "float16"),
    (Kind::Float, "float32"),
    (Kind::Double, "float64"),
    (Kind::ComplexHalf, "complex32"),
    (Kind::ComplexFloat, "complex64"),
    (Kind::ComplexDouble, "complex128"),
    (Kind::Bool, "bool"),
    (Kind::QInt8, "qint8"),
    (Kind::QUInt8, "quint8"),
    (Kind::QInt32, "qint32"),
    (Kind::BFloat16, "bfloat16"),
    (Kind::Float8e5m2, "float8_e5m2"),
    (Kind::Float8e4m3fn, "float8_e4m3fn"),
    (Kind::Float8e5m2fnuz, "float8_e5m2fnuz"),
    (Kind::Float8e4m3fnuz, "float8_e4m3fnuz"),
];

/// The dtype objects of torch, paired with their core kinds.
static DTYPES: PyOnceLock<Vec<(Kind, Py<PyAny>)>> = PyOnceLock::new();

/// A value holding tensors, shareable between Python threads.
///
/// A [`Mutex`] is `Sync` for any `Send` content. The lock is held only to
/// clone the value out, which for tensors is a shallow copy.
pub(crate) struct Shared<T>(Mutex<T>);

impl<T: Clone> Shared<T> {
    /// Wrap `value`.
    pub(crate) const fn new(value: T) -> Self {
        Self(Mutex::new(value))
    }

    /// A clone of the value.
    ///
    /// # Errors
    ///
    /// `RuntimeError` if a thread panicked while holding the lock, which
    /// nothing in the engine does.
    pub(crate) fn get(&self) -> PyResult<T> {
        self.0
            .lock()
            .map(|value| value.clone())
            .map_err(|_| PyRuntimeError::new_err("internal error: a poisoned lock"))
    }
}

/// Convert a Python tensor into a core tensor sharing its storage.
///
/// # Errors
///
/// `TypeError` for a value that is not a `torch.Tensor`, with the message
/// `refusal` makes of the representation of its type, such as
/// `<class 'list'>`.
pub(crate) fn tensor_from_py(
    value: &Bound<'_, PyAny>,
    refusal: impl FnOnce(&str) -> String,
) -> PyResult<Tensor> {
    match value.extract::<PyTensor>() {
        Ok(tensor) => Ok(tensor.0),
        Err(error) if error.is_instance_of::<PyTypeError>(value.py()) => Err(PyTypeError::new_err(
            refusal(&value.get_type().repr()?.to_string()),
        )),
        Err(error) => Err(error),
    }
}

/// Convert a core tensor into a Python tensor sharing its storage.
///
/// # Errors
///
/// `RuntimeError` if torch fails to wrap the tensor.
pub(crate) fn tensor_to_py(py: Python<'_>, tensor: Tensor) -> PyResult<Bound<'_, PyAny>> {
    // PyO3-tch reports a failure to wrap as `None`.
    let wrapped = PyTensor(tensor).into_pyobject(py)?;
    if wrapped.is_none() {
        return Err(PyRuntimeError::new_err(
            "internal error: torch failed to wrap a tensor of the engine",
        ));
    }
    Ok(wrapped)
}

/// The dtype objects of torch, imported on first use.
fn dtypes(py: Python<'_>) -> PyResult<&Vec<(Kind, Py<PyAny>)>> {
    DTYPES.get_or_try_init(py, || {
        let torch = py.import("torch")?;
        DTYPE_NAMES
            .iter()
            .map(|&(kind, name)| Ok((kind, torch.getattr(name)?.unbind())))
            .collect()
    })
}

/// Convert a `torch.dtype` into a core kind.
///
/// # Errors
///
/// `TypeError` for a value that is not a dtype of torch.
pub(crate) fn kind_from_py(value: &Bound<'_, PyAny>) -> PyResult<Kind> {
    for (kind, dtype) in dtypes(value.py())? {
        if value.is(dtype) {
            return Ok(*kind);
        }
    }
    Err(PyTypeError::new_err(format!(
        "dtype must be a torch.dtype, got {}",
        type_name(value)?
    )))
}

/// Convert a core kind into its `torch.dtype`.
///
/// # Errors
///
/// `RuntimeError` for a kind torch has no dtype for, which no core tensor
/// carries.
pub(crate) fn kind_to_py(py: Python<'_>, kind: Kind) -> PyResult<Bound<'_, PyAny>> {
    dtypes(py)?
        .iter()
        .find(|(candidate, _)| *candidate == kind)
        .map(|(_, dtype)| dtype.bind(py).clone())
        .ok_or_else(|| PyRuntimeError::new_err(format!("internal error: no dtype for {kind:?}")))
}

/// Convert a core device into a `torch.device`.
pub(crate) fn device_to_py(py: Python<'_>, device: Device) -> PyResult<Bound<'_, PyAny>> {
    let name = match device {
        Device::Cpu => "cpu".to_owned(),
        Device::Cuda(ordinal) => format!("cuda:{ordinal}"),
        Device::Mps => "mps".to_owned(),
        Device::Vulkan => "vulkan".to_owned(),
    };
    py.import("torch")?.getattr("device")?.call1((name,))
}

/// Convert a device as torch accepts one, a `torch.device` or its string such
/// as `'cpu'` or `'cuda:1'`, into a core device.
///
/// A CUDA device without an ordinal is the first one.
///
/// # Errors
///
/// Whatever `torch.device` raises for the value, and `ValueError` for a
/// device type the engine cannot place a tensor on.
pub(crate) fn device_from_py(value: &Bound<'_, PyAny>) -> PyResult<Device> {
    let device = value
        .py()
        .import("torch")?
        .getattr("device")?
        .call1((value,))?;
    let kind: String = device.getattr("type")?.extract()?;
    match kind.as_str() {
        "cpu" => Ok(Device::Cpu),
        "cuda" => {
            let ordinal: Option<usize> = device.getattr("index")?.extract()?;
            Ok(Device::Cuda(ordinal.unwrap_or(0)))
        }
        "mps" => Ok(Device::Mps),
        "vulkan" => Ok(Device::Vulkan),
        _ => Err(PyValueError::new_err(format!(
            "the Rust engine does not support the device {}",
            device.repr()?
        ))),
    }
}

/// The default device of torch, from `torch.get_default_device()`.
pub(crate) fn default_device(py: Python<'_>) -> PyResult<Device> {
    device_from_py(&py.import("torch")?.call_method0("get_default_device")?)
}
