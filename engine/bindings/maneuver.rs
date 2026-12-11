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

//! The module `nicole._engine.maneuver`: the functional forms of the
//! structural operations, `permute` so far.

use pyo3::prelude::*;

use super::submodule;
use super::tensor::PyTensor;
use crate::maneuver;

/// Create `nicole._engine.maneuver` as a submodule of the engine.
pub(super) fn module<'py>(engine: &Bound<'py, PyModule>) -> PyResult<Bound<'py, PyModule>> {
    let module = submodule(engine, "maneuver")?;
    module.add_function(wrap_pyfunction!(permute, &module)?)?;

    // The prototype's module imports these, so they are its attributes, but
    // it defines none of them.
    let blocks = engine.getattr("blocks")?;
    for name in ["BlockKey", "BlockSchema"] {
        module.setattr(name, blocks.getattr(name)?)?;
    }
    module.setattr("Index", engine.getattr("index")?.getattr("Index")?)?;
    module.setattr("Tensor", engine.getattr("tensor")?.getattr("Tensor")?)?;
    let typing = engine.getattr("typing")?;
    for name in ["Charge", "Direction", "Sector"] {
        module.setattr(name, typing.getattr(name)?)?;
    }
    module.setattr("dg", engine.getattr("symmetry")?.getattr("delegate")?)?;
    Ok(module)
}

/// Return a new tensor with permuted axes according to the provided order.
///
/// Unlike the method `Tensor.permute`, whose blocks are views, every block
/// is a copy.
#[pyfunction]
#[allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 extracts a list by value"
)]
fn permute<'py>(
    tensor: &Bound<'py, PyTensor>,
    order: Vec<usize>,
) -> PyResult<Bound<'py, PyTensor>> {
    let py = tensor.py();
    let permuted = maneuver::permute(&tensor.get().core()?, &order)?;
    Bound::new(py, PyTensor::from_operands(py, permuted, &[tensor.get()])?)
}
