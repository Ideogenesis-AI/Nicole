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

//! The module `nicole._engine.space`: `load_space`.
//!
//! The space, its operators, and its vacuum share one new group object, as
//! each preset of the prototype builds its group once.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt};

use super::blocks::mapping_items;
use super::index::PyIndex;
use super::submodule;
use super::symmetry::group_to_py;
use super::tensor::{PyTensor, target_device};
use crate::space::{self, SpaceOption};

/// Create `nicole._engine.space` as a submodule of the engine.
pub(super) fn module<'py>(engine: &Bound<'py, PyModule>) -> PyResult<Bound<'py, PyModule>> {
    let module = submodule(engine, "space")?;
    module.add_function(wrap_pyfunction!(load_space, &module)?)?;

    // The prototype's module imports these, so they are its attributes, but
    // it defines none of them.
    module.setattr("Index", engine.getattr("index")?.getattr("Index")?)?;
    let typing = engine.getattr("typing")?;
    for name in ["Direction", "Sector"] {
        module.setattr(name, typing.getattr(name)?)?;
    }
    module.setattr("Tensor", engine.getattr("tensor")?.getattr("Tensor")?)?;
    let symmetry = engine.getattr("symmetry")?;
    for name in ["U1Group", "Z2Group", "SU2Group", "ProductGroup"] {
        module.setattr(name, symmetry.getattr(name)?)?;
    }
    module.setattr("dg", symmetry.getattr("delegate")?)?;
    Ok(module)
}

/// Load physical space and operators for quantum many-body systems.
///
/// Return the space index and a dictionary of the operators by name, with
/// the vacuum index last under `'vac'`.
#[pyfunction]
#[pyo3(signature = (preset, preserv, option = None))]
fn load_space<'py>(
    py: Python<'py>,
    preset: &str,
    preserv: &str,
    option: Option<&Bound<'py, PyAny>>,
) -> PyResult<(PyIndex, Bound<'py, PyDict>)> {
    let mut j = None;
    let mut device = None;
    if let Some(option) = option {
        for (name, value) in mapping_items(option)? {
            match name.extract::<String>().as_deref() {
                Ok("J") => j = Some(spin_from_py(&value)?),
                Ok("device") if !value.is_none() => device = Some(value),
                _ => {}
            }
        }
    }
    let option = SpaceOption {
        j,
        device: target_device(py, device.as_ref())?,
    };
    let loaded = space::load_space(preset, preserv, &option)?;

    let group = group_to_py(py, loaded.space.group())?;
    let operators = PyDict::new(py);
    for (name, operator) in loaded.operators {
        let operator = PyTensor::from_parts(operator, Some(group.clone_ref(py)), None);
        operators.set_item(name, Bound::new(py, operator)?)?;
    }
    operators.set_item("vac", PyIndex::from_core(py, loaded.vac, &group)?)?;
    Ok((PyIndex::from_core(py, loaded.space, &group)?, operators))
}

/// The total spin of the option `J`, a Python number.
///
/// The value is checked here as well as in the core, so a message names it as
/// Python shows it, such as `-1` for an `int`.
fn spin_from_py(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    // `bool` is an `int` in Python, so the prototype takes it as 0 or 1.
    if !(value.is_instance_of::<PyBool>()
        || value.is_instance_of::<PyInt>()
        || value.is_instance_of::<PyFloat>())
    {
        return Err(PyTypeError::new_err(format!(
            "J must be a number, got {}",
            value.get_type().repr()?
        )));
    }
    let j: f64 = value.extract()?;
    if j < 0.0 {
        return Err(PyValueError::new_err(format!(
            "J must be non-negative, got {}",
            value.str()?
        )));
    }
    if (2.0 * j).fract() != 0.0 || !j.is_finite() {
        return Err(PyValueError::new_err(format!(
            "J must be a half-integer (0, 0.5, 1, 1.5, ...), got {}",
            value.str()?
        )));
    }
    Ok(j)
}
