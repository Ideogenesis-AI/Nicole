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

//! The module `nicole._engine.index`: `Index`, and the functions that fuse,
//! split, and merge indices.
//!
//! An `Index` keeps the Python objects it was built from, its group and its
//! sectors, next to the core [`Index`], so its attributes return the very
//! objects the prototype returns. An index the core computes, by fusion,
//! union, or duality, carries new `Sector` objects and the group of its first
//! operand.

use std::collections::HashSet;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple, PyType};

use super::submodule;
use super::symmetry::{PySymmetryGroup, validated_charge};
use super::typing::{PySector, charge_to_py, direction_from_py, direction_to_py, type_name};
use crate::index::{self, Index, duplicate_charge};
use crate::typing::Sector;

/// Create `nicole._engine.index` as a submodule of the engine.
pub(super) fn module<'py>(
    engine: &Bound<'py, PyModule>,
    typing: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyModule>> {
    let module = submodule(engine, "index")?;
    module.add_class::<PyIndex>()?;
    module.add_function(wrap_pyfunction!(combine_indices, &module)?)?;
    module.add_function(wrap_pyfunction!(split_index, &module)?)?;
    module.add_function(wrap_pyfunction!(union_indices, &module)?)?;

    // The prototype's module imports these, so they are its attributes, but
    // it defines none of them.
    for name in ["Charge", "Direction", "Sector"] {
        module.setattr(name, typing.getattr(name)?)?;
    }
    Ok(module)
}

/// Symmetry-aware tensor index capturing direction, group, and charge sectors.
///
/// The Python class of [`Index`]. The direction is a member of `Direction` or
/// its value, the group one of the engine's, and the sectors an iterable of
/// `Sector` objects, which the index keeps as a tuple.
#[pyclass(name = "Index", module = "nicole._engine.index", frozen)]
pub(crate) struct PyIndex {
    index: Index,
    group: Py<PyAny>,
    sectors: Py<PyTuple>,
}

#[pymethods]
impl PyIndex {
    /// The fields, in order, for positional patterns in `match` statements.
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str, &'static str) {
        ("direction", "group", "sectors")
    }

    #[new]
    #[pyo3(signature = (direction, group, sectors = None), text_signature = "(direction, group, sectors=())")]
    fn new(
        direction: &Bound<'_, PyAny>,
        group: &Bound<'_, PyAny>,
        sectors: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let py = group.py();
        let direction = direction_from_py(direction)?;
        let Ok(core_group) = group.cast::<PySymmetryGroup>() else {
            return Err(PyTypeError::new_err(format!(
                "group must be a symmetry group of the engine, got {}",
                type_name(group)?
            )));
        };
        let core_group = core_group.get().core();

        let items = match sectors {
            Some(sectors) => sectors.try_iter()?.collect::<PyResult<Vec<_>>>()?,
            None => Vec::new(),
        };
        let mut core_sectors = Vec::with_capacity(items.len());
        let mut seen = HashSet::with_capacity(items.len());
        for item in &items {
            let Ok(sector) = item.cast::<PySector>() else {
                return Err(PyTypeError::new_err(format!(
                    "sectors must be Sector objects, got {}",
                    type_name(item)?
                )));
            };
            let sector = sector.get();
            // Each sector is checked in full before the next is read, so the
            // first fault is the one the prototype reports.
            let charge = validated_charge(core_group, sector.charge(py).bind(py))?;
            if !seen.insert(charge.clone()) {
                return Err(duplicate_charge(&charge).into());
            }
            core_sectors.push(Sector::from_parts(charge, sector.dim()));
        }

        Ok(Self {
            index: Index::new(direction, core_group.clone(), core_sectors)?,
            group: group.clone().unbind(),
            sectors: PyTuple::new(py, items)?.unbind(),
        })
    }

    /// Orientation of the index.
    #[getter]
    fn direction<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        direction_to_py(py, self.index.direction())
    }

    /// Symmetry group object responsible for validating and fusing charges.
    #[getter]
    pub(crate) fn group(&self, py: Python<'_>) -> Py<PyAny> {
        self.group.clone_ref(py)
    }

    /// Tuple of `Sector` objects describing the block structure of the index.
    #[getter]
    fn sectors(&self, py: Python<'_>) -> Py<PyTuple> {
        self.sectors.clone_ref(py)
    }

    /// Total dimension of the index after summing over all sectors.
    #[getter]
    const fn dim(&self) -> usize {
        self.index.dim()
    }

    /// Total number of physical states accounting for irrep dimensions.
    #[getter]
    const fn num_states(&self) -> usize {
        self.index.num_states()
    }

    /// Return a copy with direction flipped but raw charge sectors untouched.
    fn flip(&self, py: Python<'_>) -> Self {
        Self {
            index: self.index.flip(),
            group: self.group.clone_ref(py),
            sectors: self.sectors.clone_ref(py),
        }
    }

    /// Return the dual index with direction reversed and conjugated charges.
    fn dual(&self, py: Python<'_>) -> PyResult<Self> {
        Self::from_core(py, self.index.dual()?, &self.group)
    }

    /// Map each sector's charge to its dimension for quick lookups.
    fn sector_dim_map<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let map = PyDict::new(py);
        for sector in self.sectors.bind(py) {
            let sector = sector.cast_into::<PySector>()?;
            let sector = sector.get();
            map.set_item(sector.charge(py), sector.dim())?;
        }
        Ok(map)
    }

    /// Return the immutable sequence of charges carried by this index.
    fn charges<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let charges = self
            .sectors
            .bind(py)
            .iter()
            .map(|sector| Ok(sector.cast_into::<PySector>()?.get().charge(py)))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, charges)
    }

    fn __str__(&self) -> String {
        self.index.summary()
    }

    fn __repr__(&self) -> String {
        self.index.summary()
    }

    fn __eq__(&self, other: &Bound<'_, Self>) -> bool {
        // The prototype is a dataclass, which compares the tuples of fields.
        // The core compares the same fields, charge by charge.
        self.index == other.get().index
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        // Hashing the tuple of fields, as the dataclass does, gives the very
        // values the prototype gives for the same fields.
        self.fields(py)?.hash()
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyType>, Bound<'py, PyTuple>)> {
        Ok((slf.get_type(), slf.get().fields(slf.py())?))
    }
}

impl PyIndex {
    /// The core index behind the object.
    pub(crate) const fn core(&self) -> &Index {
        &self.index
    }

    /// An index the core computed, with new `Sector` objects and `group`.
    pub(crate) fn from_core(py: Python<'_>, index: Index, group: &Py<PyAny>) -> PyResult<Self> {
        let sectors = index
            .sectors()
            .iter()
            .map(|sector| {
                let charge = charge_to_py(py, sector.charge())?.unbind();
                Py::new(py, PySector::from_parts(charge, sector.dim()))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self {
            index,
            group: group.clone_ref(py),
            sectors: PyTuple::new(py, sectors)?.unbind(),
        })
    }

    /// The fields as a tuple, `(direction, group, sectors)`.
    fn fields<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            [
                direction_to_py(py, self.index.direction())?,
                self.group.bind(py).clone(),
                self.sectors.bind(py).clone().into_any(),
            ],
        )
    }
}

/// Fuse multiple indices into one, accumulating sector dimensions.
///
/// For Abelian groups, fuses any number of indices using unique fusion. For
/// non-Abelian groups, only supports pairwise fusion (exactly 2 indices).
#[pyfunction]
#[pyo3(signature = (direction, *inds))]
fn combine_indices(direction: &Bound<'_, PyAny>, inds: &Bound<'_, PyTuple>) -> PyResult<PyIndex> {
    let direction = direction_from_py(direction)?;
    let inds = indices_from_py(inds)?;
    let operands = inds.iter().map(|ind| &ind.get().index).collect::<Vec<_>>();
    let fused = index::combine_indices(direction, &operands)?;
    // A fusion of no indices has failed above, so the first one exists.
    let group = &inds[0].get().group;
    PyIndex::from_core(inds[0].py(), fused, group)
}

/// Validate that `parts` can be combined back into `parent`.
///
/// Returns the parts as a tuple, once validated.
#[pyfunction]
fn split_index<'py>(
    parent: &Bound<'py, PyIndex>,
    parts: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let parts = PyTuple::new(
        parent.py(),
        parts.try_iter()?.collect::<PyResult<Vec<_>>>()?,
    )?;
    let inds = indices_from_py(&parts)?;
    let operands = inds.iter().map(|ind| &ind.get().index).collect::<Vec<_>>();
    index::split_index(&parent.get().index, &operands)?;
    Ok(parts)
}

/// Create an index containing the union of sectors from two indices.
///
/// The two indices must have the same symmetry group and direction. If a
/// charge appears in both indices, it must have the same dimension.
#[pyfunction]
fn union_indices(idx_a: &Bound<'_, PyIndex>, idx_b: &Bound<'_, PyIndex>) -> PyResult<PyIndex> {
    let (a, b) = (idx_a.get(), idx_b.get());
    let merged = index::union_indices(&a.index, &b.index)?;
    PyIndex::from_core(idx_a.py(), merged, &a.group)
}

/// The `Index` objects among `values`, or a `TypeError` for any other value.
fn indices_from_py<'py>(values: &Bound<'py, PyTuple>) -> PyResult<Vec<Bound<'py, PyIndex>>> {
    let mut indices = Vec::with_capacity(values.len());
    for value in values {
        let Ok(index) = value.cast::<PyIndex>() else {
            return Err(PyTypeError::new_err(format!(
                "indices must be Index objects, got {}",
                type_name(&value)?
            )));
        };
        indices.push(index.clone());
    }
    Ok(indices)
}
