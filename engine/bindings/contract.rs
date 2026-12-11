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

//! The module `nicole._engine.contract`: `contract` and `trace`.
//!
//! The arguments take the forms of the prototype: `axes` a single pair or a
//! pair of sequences, `excl` a pair of sequences for a contraction and an
//! axis, a tag, or a sequence of them for a trace. A negative axis is out of
//! range, as the prototype reports for a contraction, and a trace without
//! pairs returns its tensor itself.

use std::borrow::Cow;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyString, PyTuple};

use super::submodule;
use super::tensor::PyTensor;
use super::typing::type_name;
use crate::contract::{
    ContractAxes, TraceAxes, axis_out_of_range, exclusion_out_of_range, trace_axes_out_of_range,
};
use crate::typing::Axis;

/// Create `nicole._engine.contract` as a submodule of the engine.
pub(super) fn module<'py>(engine: &Bound<'py, PyModule>) -> PyResult<Bound<'py, PyModule>> {
    let module = submodule(engine, "contract")?;
    module.add_function(wrap_pyfunction!(contract, &module)?)?;
    module.add_function(wrap_pyfunction!(trace, &module)?)?;

    // The prototype's module imports these, so they are its attributes, but
    // it defines none of them.
    let blocks = engine.getattr("blocks")?;
    for name in ["BlockKey", "BlockSchema"] {
        module.setattr(name, blocks.getattr(name)?)?;
    }
    module.setattr("Index", engine.getattr("index")?.getattr("Index")?)?;
    let delegate = engine.getattr("symmetry")?.getattr("delegate")?;
    for name in ["compute_xsymbol", "compute_rsymbol", "Bridge"] {
        module.setattr(name, delegate.getattr(name)?)?;
    }
    module.setattr("Tensor", engine.getattr("tensor")?.getattr("Tensor")?)?;
    let typing = engine.getattr("typing")?;
    for name in ["Charge", "Direction"] {
        module.setattr(name, typing.getattr(name)?)?;
    }
    Ok(module)
}

/// Contract two tensors along provided index pairs while respecting symmetry.
#[pyfunction]
#[pyo3(signature = (A, B, axes = None, excl = None, perm = None))]
#[allow(
    non_snake_case,
    reason = "the parameters are named as in the prototype"
)]
#[allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 extracts a list by value"
)]
fn contract<'py>(
    A: &Bound<'py, PyTensor>,
    B: &Bound<'py, PyTensor>,
    axes: Option<&Bound<'py, PyAny>>,
    excl: Option<&Bound<'py, PyAny>>,
    perm: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyTensor>> {
    let py = A.py();
    let (a, b) = (A.get(), B.get());
    let (core_a, core_b) = (a.core()?, b.core()?);
    let (pairs_a, pairs_b, excl_a, excl_b);
    let axes = match (axes, excl) {
        (Some(_), Some(_)) => {
            return Err(PyValueError::new_err(
                "Cannot specify both 'axes' and 'excl' parameters",
            ));
        }
        (Some(axes), None) => {
            (pairs_a, pairs_b) = contraction_pairs(axes)?;
            ContractAxes::Pairs {
                a: &pairs_a,
                b: &pairs_b,
            }
        }
        (None, Some(excl)) => {
            (excl_a, excl_b) = contraction_exclusions(excl)?;
            ContractAxes::Auto {
                excl_a: &excl_a,
                excl_b: &excl_b,
            }
        }
        (None, None) => ContractAxes::AUTO,
    };
    let outcome = crate::contract::contract(&core_a, &core_b, axes, perm.as_deref())?;
    Bound::new(py, PyTensor::from_operands(py, outcome, &[a, b])?)
}

/// Trace over pairs of indices on a single tensor while preserving symmetry.
#[pyfunction]
#[pyo3(signature = (T, axes = None, excl = None))]
#[allow(non_snake_case, reason = "the parameter is named as in the prototype")]
fn trace<'py>(
    T: &Bound<'py, PyTensor>,
    axes: Option<&Bound<'py, PyAny>>,
    excl: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTensor>> {
    let py = T.py();
    let core = T.get().core()?;
    let (pairs, exclusions);
    let axes = match (axes, excl) {
        (Some(_), Some(_)) => {
            return Err(PyValueError::new_err(
                "Cannot specify both 'axes' and 'excl' parameters",
            ));
        }
        (Some(axes), None) => {
            pairs = trace_pairs(axes, core.indices().len())?;
            TraceAxes::Pairs(&pairs)
        }
        (None, Some(excl)) => {
            exclusions = trace_exclusions(excl)?;
            TraceAxes::Auto { excl: &exclusions }
        }
        (None, None) => TraceAxes::AUTO,
    };
    match crate::contract::trace(&core, axes)? {
        Cow::Borrowed(_) => Ok(T.clone()),
        Cow::Owned(traced) => Bound::new(py, PyTensor::from_operands(py, traced, &[T.get()])?),
    }
}

/// The axes of `axes`, a pair of axes or a pair of sequences of them, on
/// each side.
fn contraction_pairs(axes: &Bound<'_, PyAny>) -> PyResult<(Vec<usize>, Vec<usize>)> {
    let length = axes.len()?;
    if length != 2 {
        return Err(PyValueError::new_err(format!(
            "axes must be a tuple of length 2, got length {length}"
        )));
    }
    let (first, second) = (axes.get_item(0)?, axes.get_item(1)?);
    let (side_a, side_b): (Vec<i64>, Vec<i64>) =
        if first.is_instance_of::<PyInt>() && second.is_instance_of::<PyInt>() {
            (vec![first.extract()?], vec![second.extract()?])
        } else {
            (first.extract()?, second.extract()?)
        };
    Ok((sided_axes(side_a, 'A')?, sided_axes(side_b, 'B')?))
}

/// The axes of `axes` on the tensor `side` of a contraction.
fn sided_axes(axes: Vec<i64>, side: char) -> PyResult<Vec<usize>> {
    axes.into_iter()
        .map(|axis| usize::try_from(axis).map_err(|_| axis_out_of_range(axis, side).into()))
        .collect()
}

/// The excluded axes of `excl`, a pair of sequences of them, on each side.
fn contraction_exclusions(excl: &Bound<'_, PyAny>) -> PyResult<(Vec<usize>, Vec<usize>)> {
    let length = excl.len()?;
    if length != 2 {
        return Err(PyValueError::new_err(format!(
            "excl must be a tuple of two sequences, got length {length}"
        )));
    }
    let side = |item: Bound<'_, PyAny>, side| {
        item.try_iter()?
            .map(|axis| {
                let axis: i64 = axis?.extract()?;
                usize::try_from(axis).map_err(|_| exclusion_out_of_range(axis, Some(side)).into())
            })
            .collect::<PyResult<Vec<_>>>()
    };
    Ok((side(excl.get_item(0)?, 'A')?, side(excl.get_item(1)?, 'B')?))
}

/// The pairs of `axes`, a single pair or a sequence of pairs, of a tensor of
/// `order` indices.
fn trace_pairs(axes: &Bound<'_, PyAny>, order: usize) -> PyResult<Vec<(usize, usize)>> {
    let single = axes.cast::<PyTuple>().is_ok_and(|tuple| {
        tuple.len() == 2
            && tuple
                .get_item(0)
                .is_ok_and(|first| first.is_instance_of::<PyInt>())
    });
    let pairs = if single {
        vec![axes.clone()]
    } else {
        axes.try_iter()?.collect::<PyResult<Vec<_>>>()?
    };
    pairs
        .iter()
        .map(|pair| {
            let length = pair.len()?;
            if length != 2 {
                return Err(PyValueError::new_err(format!(
                    "Trace pairs must hold two axes, got {length}"
                )));
            }
            let (a, b): (i64, i64) = (pair.get_item(0)?.extract()?, pair.get_item(1)?.extract()?);
            match (usize::try_from(a), usize::try_from(b)) {
                (Ok(a), Ok(b)) => Ok((a, b)),
                _ => Err(trace_axes_out_of_range(a, b, order).into()),
            }
        })
        .collect()
}

/// The exclusions of `excl`: an axis, a tag, or a sequence of them.
fn trace_exclusions(excl: &Bound<'_, PyAny>) -> PyResult<Vec<Axis>> {
    let items = if excl.is_instance_of::<PyInt>() || excl.is_instance_of::<PyString>() {
        vec![excl.clone()]
    } else {
        excl.try_iter()?.collect::<PyResult<Vec<_>>>()?
    };
    items
        .iter()
        .map(|item| {
            if let Ok(tag) = item.cast::<PyString>() {
                return Ok(Axis::Tag(tag.to_str()?.to_owned()));
            }
            if item.is_instance_of::<PyInt>() {
                let axis: i64 = item.extract()?;
                return usize::try_from(axis)
                    .map(Axis::Position)
                    .map_err(|_| exclusion_out_of_range(axis, None).into());
            }
            Err(PyTypeError::new_err(format!(
                "Exclusions must be axes or tags, got {}",
                type_name(item)?
            )))
        })
        .collect()
}
