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

//! The module `nicole._engine.identity`: `identity`, `isometry`, and
//! `isometry_n`.
//!
//! Each tensor takes the group object of its first index.

use pyo3::prelude::*;
use tch::Kind;

use super::blocks::indices_from_py;
use super::index::PyIndex;
use super::submodule;
use super::tensor::{PyTensor, strings_from_py, target_device};
use super::torch::kind_from_py;
use super::typing::direction_from_py;
use crate::index::Index;
use crate::typing::Direction;

/// Create `nicole._engine.identity` as a submodule of the engine.
pub(super) fn module<'py>(engine: &Bound<'py, PyModule>) -> PyResult<Bound<'py, PyModule>> {
    let module = submodule(engine, "identity")?;
    module.add_function(wrap_pyfunction!(identity, &module)?)?;
    module.add_function(wrap_pyfunction!(isometry, &module)?)?;
    module.add_function(wrap_pyfunction!(isometry_n, &module)?)?;

    // The prototype's module imports these, so they are its attributes, but
    // it defines none of them.
    let index = engine.getattr("index")?;
    for name in ["Index", "combine_indices"] {
        module.setattr(name, index.getattr(name)?)?;
    }
    module.setattr("Tensor", engine.getattr("tensor")?.getattr("Tensor")?)?;
    let typing = engine.getattr("typing")?;
    for name in ["Charge", "Direction"] {
        module.setattr(name, typing.getattr(name)?)?;
    }
    module.setattr("dg", engine.getattr("symmetry")?.getattr("delegate")?)?;
    Ok(module)
}

/// Return the identity tensor between an index and its flip.
#[pyfunction]
#[pyo3(
    signature = (index, *, dtype = None, device = None, itags = None),
    text_signature = "(index, *, dtype=torch.float64, device=None, itags=None)"
)]
fn identity<'py>(
    index: &Bound<'py, PyIndex>,
    dtype: Option<&Bound<'py, PyAny>>,
    device: Option<&Bound<'py, PyAny>>,
    itags: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTensor>> {
    let py = index.py();
    let tensor = crate::identity::identity(
        index.get().core(),
        kind_of(dtype)?,
        target_device(py, device)?,
        tags_of(itags)?,
    )?;
    Bound::new(
        py,
        PyTensor::from_parts(tensor, Some(index.get().group(py)), None),
    )
}

/// Return the isometry fusing two indices into one.
#[pyfunction]
#[pyo3(
    signature = (first, second, *, dtype = None, device = None, itags = None, fused_direction = None),
    text_signature = "(first, second, *, dtype=torch.float64, device=None, itags=None, fused_direction=None)"
)]
fn isometry<'py>(
    first: &Bound<'py, PyIndex>,
    second: &Bound<'py, PyIndex>,
    dtype: Option<&Bound<'py, PyAny>>,
    device: Option<&Bound<'py, PyAny>>,
    itags: Option<&Bound<'py, PyAny>>,
    fused_direction: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTensor>> {
    let py = first.py();
    let tensor = crate::identity::isometry(
        first.get().core(),
        second.get().core(),
        kind_of(dtype)?,
        target_device(py, device)?,
        tags_of(itags)?,
        fused_direction.map(direction_from_py).transpose()?,
    )?;
    Bound::new(
        py,
        PyTensor::from_parts(tensor, Some(first.get().group(py)), None),
    )
}

/// Return the isometry fusing any number of indices into one.
#[pyfunction]
#[pyo3(
    signature = (indices, *, dtype = None, device = None, itags = None, direction = None),
    text_signature = "(indices, *, dtype=torch.float64, device=None, itags=None, direction=Direction.OUT)"
)]
fn isometry_n<'py>(
    indices: &Bound<'py, PyAny>,
    dtype: Option<&Bound<'py, PyAny>>,
    device: Option<&Bound<'py, PyAny>>,
    itags: Option<&Bound<'py, PyAny>>,
    direction: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTensor>> {
    let py = indices.py();
    let indices = indices_from_py(indices)?;
    let cores: Vec<Index> = indices
        .iter()
        .map(|index| index.get().core().clone())
        .collect();
    let tensor = crate::identity::isometry_n(
        &cores,
        kind_of(dtype)?,
        target_device(py, device)?,
        tags_of(itags)?,
        direction.map_or(Ok(Direction::Out), direction_from_py)?,
    )?;
    let group = indices.first().map(|first| first.get().group(py));
    Bound::new(py, PyTensor::from_parts(tensor, group, None))
}

/// The dtype of a constructor, `float64` by default.
fn kind_of(dtype: Option<&Bound<'_, PyAny>>) -> PyResult<Kind> {
    dtype.map_or(Ok(Kind::Double), kind_from_py)
}

/// The tags of a constructor, if given.
fn tags_of(itags: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<String>>> {
    itags
        .map(|itags| strings_from_py(itags, "itags"))
        .transpose()
}
