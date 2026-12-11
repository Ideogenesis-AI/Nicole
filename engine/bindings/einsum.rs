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

//! The module `nicole._engine.einsum`: `einsum`.
//!
//! An equation that leaves its single operand as it is returns that tensor
//! itself, as the prototype does.

use std::borrow::Cow;

use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use super::submodule;
use super::tensor::PyTensor;
use super::typing::type_name;

/// Create `nicole._engine.einsum` as a submodule of the engine.
pub(super) fn module<'py>(engine: &Bound<'py, PyModule>) -> PyResult<Bound<'py, PyModule>> {
    let module = submodule(engine, "einsum")?;
    module.add_function(wrap_pyfunction!(einsum, &module)?)?;

    // The prototype's module imports these, so they are its attributes, but
    // it defines none of them.
    let contract = engine.getattr("contract")?;
    for name in ["contract", "trace"] {
        module.setattr(name, contract.getattr(name)?)?;
    }
    module.setattr("Tensor", engine.getattr("tensor")?.getattr("Tensor")?)?;
    Ok(module)
}

/// Evaluate an Einstein summation equation on symmetry-aware tensors.
#[pyfunction]
#[pyo3(signature = (equation, *tensors))]
fn einsum<'py>(equation: &str, tensors: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyTensor>> {
    let py = tensors.py();
    let operands = tensors
        .iter()
        .map(|tensor| match tensor.cast_into::<PyTensor>() {
            Ok(tensor) => Ok(tensor),
            Err(error) => Err(PyTypeError::new_err(format!(
                "einsum operands must be tensors, got {}",
                type_name(&error.into_inner())?
            ))),
        })
        .collect::<PyResult<Vec<_>>>()?;
    let cores = operands
        .iter()
        .map(|operand| operand.get().core())
        .collect::<PyResult<Vec<_>>>()?;
    let refs: Vec<_> = cores.iter().collect();
    match crate::einsum::einsum(equation, &refs)? {
        Cow::Borrowed(borrowed) => cores
            .iter()
            .position(|core| std::ptr::eq(core, borrowed))
            .map(|position| operands[position].clone())
            .ok_or_else(|| PyRuntimeError::new_err("internal error: a borrow of no operand")),
        Cow::Owned(outcome) => {
            let operands: Vec<_> = operands.iter().map(Bound::get).collect();
            Bound::new(py, PyTensor::from_operands(py, outcome, &operands)?)
        }
    }
}
