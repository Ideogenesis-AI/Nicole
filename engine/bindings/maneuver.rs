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

//! The module `nicole._engine.maneuver`: the standalone tensor maneuvers.
//!
//! The arguments take the forms of the prototype: an axis is a position or a
//! tag, and a negative position is out of range, refused as the core words
//! it.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyList, PyString, PyTuple};

use super::index::PyIndex;
use super::submodule;
use super::tensor::{PyTensor, blocks_from_py, target_device};
use super::torch::kind_from_py;
use super::typing::direction_from_py;
use crate::maneuver::{
    self, axis_position_out_of_range, block_id_out_of_range, bond_axis_out_of_range, invalid_axis,
};
use crate::typing::{Axis, Direction};

/// Create `nicole._engine.maneuver` as a submodule of the engine.
pub(super) fn module<'py>(engine: &Bound<'py, PyModule>) -> PyResult<Bound<'py, PyModule>> {
    let module = submodule(engine, "maneuver")?;
    module.add_function(wrap_pyfunction!(allclose, &module)?)?;
    module.add_function(wrap_pyfunction!(conj, &module)?)?;
    module.add_function(wrap_pyfunction!(permute, &module)?)?;
    module.add_function(wrap_pyfunction!(transpose, &module)?)?;
    module.add_function(wrap_pyfunction!(filter_blocks, &module)?)?;
    module.add_function(wrap_pyfunction!(oplus, &module)?)?;
    module.add_function(wrap_pyfunction!(diag, &module)?)?;
    module.add_function(wrap_pyfunction!(inv, &module)?)?;
    module.add_function(wrap_pyfunction!(merge_axes, &module)?)?;
    module.add_function(wrap_pyfunction!(capcup, &module)?)?;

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

/// Return True if two tensors are numerically equal within the given
/// tolerances.
#[pyfunction]
#[pyo3(signature = (A, B, rtol = 1e-5, atol = 1e-8))]
#[allow(
    non_snake_case,
    reason = "the parameters are named as in the prototype"
)]
fn allclose(A: &Bound<'_, PyAny>, B: &Bound<'_, PyAny>, rtol: f64, atol: f64) -> PyResult<bool> {
    let (Ok(a), Ok(b)) = (A.cast::<PyTensor>(), B.cast::<PyTensor>()) else {
        return Err(PyTypeError::new_err(format!(
            "allclose requires two Tensor arguments, got {} and {}",
            A.get_type().repr()?,
            B.get_type().repr()?
        )));
    };
    let (a, b) = (a.get().core()?, b.get().core()?);
    Ok(maneuver::allclose(&a, &b, rtol, atol)?)
}

/// Return a new tensor with conjugated data and flipped index directions.
///
/// Unlike the method `Tensor.conj`, whose blocks are views, every block is a
/// copy.
#[pyfunction]
fn conj<'py>(tensor: &Bound<'py, PyTensor>) -> PyResult<Bound<'py, PyTensor>> {
    let conjugate = maneuver::conj(&tensor.get().core()?)?;
    derived(tensor, conjugate)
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
    let permuted = maneuver::permute(&tensor.get().core()?, &order)?;
    derived(tensor, permuted)
}

/// Return a new tensor with all axes reversed.
#[pyfunction]
fn transpose<'py>(tensor: &Bound<'py, PyTensor>) -> PyResult<Bound<'py, PyTensor>> {
    let transposed = maneuver::transpose(&tensor.get().core()?)?;
    derived(tensor, transposed)
}

/// Return a new tensor containing only the specified blocks with pruned
/// sectors.
#[pyfunction]
fn filter_blocks<'py>(
    tensor: &Bound<'py, PyTensor>,
    block_indices: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTensor>> {
    let core = tensor.get().core()?;
    let ids: Vec<i64> = if block_indices.is_instance_of::<PyInt>() {
        vec![block_indices.extract()?]
    } else {
        block_indices.extract()?
    };
    let ids = ids
        .into_iter()
        .map(|i| usize::try_from(i).map_err(|_| block_id_out_of_range(i, core.data().len())))
        .collect::<Result<Vec<_>, _>>()?;
    let filtered = maneuver::filter_blocks(&core, &ids)?;
    derived(tensor, filtered)
}

/// Direct sum of two tensors with selective axis merging.
#[pyfunction]
#[pyo3(signature = (A, B, axes = None))]
#[allow(
    non_snake_case,
    reason = "the parameters are named as in the prototype"
)]
fn oplus<'py>(
    A: &Bound<'py, PyTensor>,
    B: &Bound<'py, PyTensor>,
    axes: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTensor>> {
    let py = A.py();
    let (a, b) = (A.get(), B.get());
    let (core_a, core_b) = (a.core()?, b.core()?);
    let n = core_a.indices().len();
    let axes = axes
        .map(|axes| {
            items(axes)?
                .iter()
                .map(|item| match axis_from_py(item)? {
                    Some(resolved) => Ok(resolved),
                    None => Err(invalid_axis(item.str()?, n).into()),
                })
                .collect::<PyResult<Vec<_>>>()
        })
        .transpose()?;
    let sum = maneuver::oplus(&core_a, &core_b, axes.as_deref())?;
    Bound::new(py, PyTensor::from_operands(py, sum, &[a, b])?)
}

/// Convert diagonal blocks (from SVD or eig) into a diagonal matrix tensor.
#[pyfunction]
#[pyo3(signature = (S_blocks, bond_index, itags = None, dtype = None, device = None))]
#[allow(
    non_snake_case,
    reason = "the parameters are named as in the prototype"
)]
fn diag<'py>(
    S_blocks: &Bound<'py, PyAny>,
    bond_index: &Bound<'py, PyIndex>,
    itags: Option<&Bound<'py, PyAny>>,
    dtype: Option<&Bound<'py, PyAny>>,
    device: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTensor>> {
    let py = bond_index.py();
    let bond = bond_index.get().core();
    let itags = itags.map(bond_tags).transpose()?;
    let tensor = maneuver::diag(
        &blocks_from_py(bond.group(), S_blocks)?,
        bond,
        itags,
        dtype.map(kind_from_py).transpose()?,
        target_device(py, device)?,
    )?;
    Bound::new(
        py,
        PyTensor::from_parts(tensor, Some(bond_index.get().group(py)), None),
    )
}

/// Invert a diagonal matrix tensor.
#[pyfunction]
fn inv<'py>(tensor: &Bound<'py, PyTensor>) -> PyResult<Bound<'py, PyTensor>> {
    let inverse = maneuver::inv(&tensor.get().core()?)?;
    derived(tensor, inverse)
}

/// Merge multiple tensor axes into a single axis using isometry fusion.
///
/// Return the merged tensor and the conjugate of the isometry, which splits
/// the merged axis again.
#[pyfunction]
#[pyo3(signature = (tensor, axes, *, merged_tag = None, direction = None))]
fn merge_axes<'py>(
    tensor: &Bound<'py, PyTensor>,
    axes: &Bound<'py, PyAny>,
    merged_tag: Option<&str>,
    direction: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyTensor>, Bound<'py, PyTensor>)> {
    let core = tensor.get().core()?;
    let n = core.indices().len();
    let axes = axes
        .try_iter()?
        .map(|item| merged_axis_from_py(&item?, n))
        .collect::<PyResult<Vec<_>>>()?;
    let direction = direction.map_or(Ok(Direction::Out), direction_from_py)?;
    let (merged, isometry) = maneuver::merge_axes(&core, &axes, merged_tag, direction)?;
    Ok((derived(tensor, merged)?, derived(tensor, isometry)?))
}

/// Invert both directions of a contraction pair (bond) between two tensors.
///
/// Both tensors are changed in place, and left as they were when the bond is
/// refused. The same tensor may stand on both sides.
#[pyfunction]
#[allow(
    non_snake_case,
    reason = "the parameters are named as in the prototype"
)]
fn capcup(
    A: &Bound<'_, PyTensor>,
    axis_a: i64,
    B: &Bound<'_, PyTensor>,
    axis_b: i64,
) -> PyResult<()> {
    let (a, b) = (A.get(), B.get());
    let mut core_a = a.core()?;
    let axis_a = usize::try_from(axis_a)
        .map_err(|_| bond_axis_out_of_range(axis_a, 'A', core_a.indices().len()))?;
    if A.is(B) {
        let axis_b = usize::try_from(axis_b)
            .map_err(|_| bond_axis_out_of_range(axis_b, 'B', core_a.indices().len()))?;
        maneuver::capcup_within(&mut core_a, axis_a, axis_b)?;
        return a.update(core_a, false);
    }
    let mut core_b = b.core()?;
    let axis_b = usize::try_from(axis_b)
        .map_err(|_| bond_axis_out_of_range(axis_b, 'B', core_b.indices().len()))?;
    maneuver::capcup(&mut core_a, axis_a, &mut core_b, axis_b)?;
    a.update(core_a, false)?;
    b.update(core_b, false)
}

/// A new tensor computed from `tensor`, of its group object.
fn derived<'py>(
    tensor: &Bound<'py, PyTensor>,
    outcome: crate::tensor::Tensor,
) -> PyResult<Bound<'py, PyTensor>> {
    let py = tensor.py();
    Bound::new(py, PyTensor::from_operands(py, outcome, &[tensor.get()])?)
}

/// The items of `axes`: an axis or a tag alone, or a sequence of them.
fn items<'py>(axes: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if axes.is_instance_of::<PyInt>() || axes.is_instance_of::<PyString>() {
        return Ok(vec![axes.clone()]);
    }
    axes.try_iter()?.collect()
}

/// An axis to merge, of a tensor of `n` indices, as [`merge_axes`] takes
/// it: a position or a tag.
///
/// # Errors
///
/// `ValueError` for a negative position, and `TypeError` for anything but
/// an `int` or a `str`.
pub(super) fn merged_axis_from_py(item: &Bound<'_, PyAny>, n: usize) -> PyResult<Axis> {
    if let Ok(position) = item.cast::<PyInt>() {
        let position: i64 = position.extract()?;
        return usize::try_from(position)
            .map(Axis::Position)
            .map_err(|_| axis_position_out_of_range(position, n).into());
    }
    axis_from_py(item)?.ok_or_else(|| match item.get_type().repr() {
        Ok(name) => PyTypeError::new_err(format!("Axis must be int or str, got {name}")),
        Err(error) => error,
    })
}

/// A position or a tag as a core axis; `None` for a negative position and
/// for anything else.
fn axis_from_py(item: &Bound<'_, PyAny>) -> PyResult<Option<Axis>> {
    if let Ok(tag) = item.cast::<PyString>() {
        return Ok(Some(Axis::Tag(tag.to_str()?.to_owned())));
    }
    if let Ok(position) = item.cast::<PyInt>() {
        return Ok(position.extract::<usize>().ok().map(Axis::Position));
    }
    Ok(None)
}

/// The two tags of a diagonal matrix, given as a tuple.
fn bond_tags(itags: &Bound<'_, PyAny>) -> PyResult<[String; 2]> {
    if let Ok(tuple) = itags.cast::<PyTuple>()
        && tuple.len() == 2
    {
        return Ok([tuple.get_item(0)?.extract()?, tuple.get_item(1)?.extract()?]);
    }
    let length = if itags.is_instance_of::<PyTuple>() || itags.is_instance_of::<PyList>() {
        itags.len()?.to_string()
    } else {
        "N/A".to_owned()
    };
    Err(PyValueError::new_err(format!(
        "itags must be a tuple of two strings, got {} with length {length}",
        itags.get_type().repr()?
    )))
}
