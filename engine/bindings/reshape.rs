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

//! The module `nicole._engine.reshape`: merging axes of a tensor into one,
//! and splitting them back.
//!
//! The arguments take the forms of the prototype: an axis is a position or a
//! tag, and a negative position is out of range, refused as the core words
//! it. A `ReshapeMap` keeps the group object of the tensor or the indices it
//! was built from, which the indices it hands out carry.

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyFrozenSet, PyInt, PyString, PyTuple, PyType};
use tch::{Device, Kind};

use super::blocks::indices_from_py;
use super::bridge::PyBridge;
use super::index::PyIndex;
use super::submodule;
use super::tensor::{PyTensor, strings_from_py};
use super::torch::{device_from_py, kind_from_py};
use super::typing::{charge_from_py, charge_to_py, charges_to_py, direction_from_py};
use crate::blocks::BlockKey;
use crate::index::Index;
use crate::reshape::{
    self, MERGED_TAG, ReshapeMap, ReshapeSlot, Support, axis_position_out_of_range,
};
use crate::symmetry::SymmetryGroup;
use crate::typing::{Axis, Direction};

/// Create `nicole._engine.reshape` as a submodule of the engine.
pub(super) fn module<'py>(engine: &Bound<'py, PyModule>) -> PyResult<Bound<'py, PyModule>> {
    let module = submodule(engine, "reshape")?;
    module.add_class::<PyReshapeSlot>()?;
    module.add_class::<PyReshapeMap>()?;
    module.add("MERGED_TAG", MERGED_TAG)?;
    module.add_function(wrap_pyfunction!(merge_axes, &module)?)?;
    module.add_function(wrap_pyfunction!(split_axis, &module)?)?;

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

/// Row range that one combination of sectors and one fusion path occupy.
#[pyclass(name = "ReshapeSlot", module = "nicole._engine.reshape", frozen)]
pub(crate) struct PyReshapeSlot {
    slot: ReshapeSlot,
}

#[pymethods]
impl PyReshapeSlot {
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
        (
            "charges",
            "path",
            "dims",
            "fused_charge",
            "offset",
            "component",
        )
    }

    /// Charges of the merged indices, one per index.
    #[getter]
    fn charges<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        charges_to_py(py, &self.slot.charges)
    }

    /// Running totals of the direction-adjusted charges after each pairwise
    /// fusion step.
    #[getter]
    fn path<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        charges_to_py(py, &self.slot.path)
    }

    /// Sector dimensions of the merged indices, one per index.
    #[getter]
    fn dims<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.slot.dims)
    }

    /// Charge of the fused index that holds the rows.
    #[getter]
    fn fused_charge<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        charge_to_py(py, &self.slot.fused_charge)
    }

    /// First row inside the sector `fused_charge` of the fused index.
    #[getter]
    const fn offset(&self) -> usize {
        self.slot.offset
    }

    /// Row of the slot's path among the paths from `charges` to
    /// `fused_charge`.
    #[getter]
    const fn component(&self) -> usize {
        self.slot.component
    }

    /// Number of rows the slot occupies.
    #[getter]
    fn rows(&self) -> usize {
        self.slot.rows()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "ReshapeSlot(charges={}, path={}, dims={}, fused_charge={}, offset={}, component={})",
            self.charges(py)?.repr()?,
            self.path(py)?.repr()?,
            self.dims(py)?.repr()?,
            self.fused_charge(py)?.repr()?,
            self.slot.offset,
            self.slot.component
        ))
    }

    fn __eq__(&self, other: &Bound<'_, Self>) -> bool {
        self.slot == other.get().slot
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        // The prototype is a named tuple, which hashes the tuple of fields.
        self.fields(py)?.hash()
    }
}

impl PyReshapeSlot {
    /// The fields as a tuple, in the order of `__match_args__`.
    fn fields<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            [
                self.charges(py)?.into_any(),
                self.path(py)?.into_any(),
                self.dims(py)?.into_any(),
                self.fused_charge(py)?,
                self.slot.offset.into_pyobject(py)?.into_any(),
                self.slot.component.into_pyobject(py)?.into_any(),
            ],
        )
    }
}

/// Layout of a fused index in terms of the indices it merges.
#[pyclass(name = "ReshapeMap", module = "nicole._engine.reshape", frozen)]
pub(crate) struct PyReshapeMap {
    map: ReshapeMap,
    /// The group object of the indices the map hands out.
    group: Py<PyAny>,
}

#[pymethods]
impl PyReshapeMap {
    /// Lay out the fusion of `indices` into one index in `direction`.
    #[classmethod]
    #[pyo3(
        signature = (indices, itags, direction = None, support = None),
        text_signature = "(indices, itags, direction=Direction.OUT, support=None)"
    )]
    fn build(
        _cls: &Bound<'_, PyType>,
        indices: &Bound<'_, PyAny>,
        itags: &Bound<'_, PyAny>,
        direction: Option<&Bound<'_, PyAny>>,
        support: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let py = indices.py();
        let indices = indices_from_py(indices)?;
        let cores: Vec<Index> = indices
            .iter()
            .map(|index| index.get().core().clone())
            .collect();
        let itags = strings_from_py(itags, "itags")?;
        let direction = direction.map_or(Ok(Direction::Out), direction_from_py)?;
        let support = support
            .map(|support| support_from_py(&cores, support))
            .transpose()?;
        let group = match indices.first() {
            Some(first) => first.get().group(py),
            None => py.None(),
        };
        let map = ReshapeMap::build(&cores, &itags, direction, support)?;
        Ok(Self { map, group })
    }

    /// Merged indices, as they appeared in the merged tensor, in tensor order.
    #[getter]
    fn indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let indices = self
            .map
            .indices()
            .iter()
            .map(|index| self.index_to_py(py, index.clone()))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, indices)
    }

    /// Tags of the merged indices, restored by `split_axis`.
    #[getter]
    fn itags<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.map.itags())
    }

    /// The fused index.
    #[getter]
    fn fused<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIndex>> {
        self.index_to_py(py, self.map.fused().clone())
    }

    /// All slots, ordered by fused charge and then by offset.
    #[getter]
    fn slots<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        slots_to_py(py, self.map.slots().iter())
    }

    /// Pairs of a combination of sectors and a fused charge that the layout
    /// is restricted to, or `None` when it holds every pair the indices
    /// allow.
    #[getter]
    fn support<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyFrozenSet>>> {
        let Some(support) = self.map.support() else {
            return Ok(None);
        };
        let pairs = support
            .iter()
            .map(|(charges, fused_charge)| {
                PyTuple::new(
                    py,
                    [
                        charges_to_py(py, charges)?.into_any(),
                        charge_to_py(py, fused_charge)?,
                    ],
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Some(PyFrozenSet::new(py, pairs)?))
    }

    /// Symmetry group shared by every index of the map.
    #[getter]
    fn group(&self, py: Python<'_>) -> Py<PyAny> {
        self.group.clone_ref(py)
    }

    /// Return the slots of one combination of sectors, one per fusion path.
    fn slots_of<'py>(&self, charges: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
        let key = key_from_py(self.map.group(), charges)?;
        slots_to_py(charges.py(), self.map.slots_of(&key))
    }

    /// Return the slots inside one sector of the fused index, by offset.
    fn slots_in<'py>(&self, fused_charge: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
        let py = fused_charge.py();
        let fused_charge = charge_from_py(self.map.group(), fused_charge)?;
        slots_to_py(py, self.map.slots_in(&fused_charge))
    }

    /// Return the intertwiner of the isometry block from `charges` to
    /// `fused_charge`.
    #[pyo3(
        signature = (charges, fused_charge, *, conj = false, dtype = None, device = None),
        text_signature = "(charges, fused_charge, *, conj=False, dtype=torch.float64, device=None)"
    )]
    fn isometry_bridge(
        &self,
        charges: &Bound<'_, PyAny>,
        fused_charge: &Bound<'_, PyAny>,
        conj: bool,
        dtype: Option<&Bound<'_, PyAny>>,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyBridge> {
        let key = key_from_py(self.map.group(), charges)?;
        let fused_charge = charge_from_py(self.map.group(), fused_charge)?;
        let bridge = self.map.isometry_bridge(
            &key,
            &fused_charge,
            conj,
            dtype.map_or(Ok(Kind::Double), kind_from_py)?,
            device.map_or(Ok(Device::Cpu), device_from_py)?,
        )?;
        Ok(PyBridge::from_core(bridge))
    }

    /// Return the dense isometry that this map stands for.
    #[pyo3(
        signature = (*, dtype = None, device = None, fused_tag = MERGED_TAG),
        text_signature = "(*, dtype=torch.float64, device=None, fused_tag='_merged_')"
    )]
    fn isometry<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        device: Option<&Bound<'py, PyAny>>,
        fused_tag: &str,
    ) -> PyResult<Bound<'py, PyTensor>> {
        let tensor = self.map.isometry(
            dtype.map_or(Ok(Kind::Double), kind_from_py)?,
            device.map_or(Ok(Device::Cpu), device_from_py)?,
            fused_tag,
        )?;
        Bound::new(
            py,
            PyTensor::from_parts(tensor, Some(self.group.clone_ref(py)), None),
        )
    }

    fn __eq__(&self, other: &Bound<'_, Self>) -> bool {
        self.map == other.get().map
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "ReshapeMap(indices={}, itags={}, fused={}, slots={}, support={})",
            self.indices(py)?.repr()?,
            self.itags(py)?.repr()?,
            self.fused(py)?.repr()?,
            self.slots(py)?.repr()?,
            match self.support(py)? {
                Some(support) => support.repr()?.to_string(),
                None => "None".to_owned(),
            }
        ))
    }
}

impl PyReshapeMap {
    /// The Python index of a core index of the map.
    fn index_to_py<'py>(&self, py: Python<'py>, index: Index) -> PyResult<Bound<'py, PyIndex>> {
        Bound::new(py, PyIndex::from_core(py, index, &self.group)?)
    }
}

/// Merge several axes of a tensor into one.
///
/// Return the merged tensor and the layout of the merged axis.
#[pyfunction]
#[pyo3(
    signature = (tensor, axes, *, merged_tag = None, direction = None, compact = false),
    text_signature = "(tensor, axes, *, merged_tag=None, direction=Direction.OUT, compact=False)"
)]
fn merge_axes<'py>(
    tensor: &Bound<'py, PyTensor>,
    axes: &Bound<'py, PyAny>,
    merged_tag: Option<&str>,
    direction: Option<&Bound<'py, PyAny>>,
    compact: bool,
) -> PyResult<(Bound<'py, PyTensor>, Bound<'py, PyReshapeMap>)> {
    let py = tensor.py();
    let core = tensor.get().core()?;
    let n = core.indices().len();
    let axes = axes
        .try_iter()?
        .map(|item| merged_axis_from_py(&item?, n))
        .collect::<PyResult<Vec<_>>>()?;
    let direction = direction.map_or(Ok(Direction::Out), direction_from_py)?;
    let (merged, reshape_map) = reshape::merge_axes(&core, &axes, merged_tag, direction, compact)?;
    let group = tensor.as_any().getattr("group")?.unbind();
    Ok((
        Bound::new(py, PyTensor::from_operands(py, merged, &[tensor.get()])?)?,
        Bound::new(
            py,
            PyReshapeMap {
                map: reshape_map,
                group,
            },
        )?,
    ))
}

/// Split a fused axis back into the axes it merged.
#[pyfunction]
fn split_axis<'py>(
    tensor: &Bound<'py, PyTensor>,
    axis: &Bound<'py, PyAny>,
    reshape_map: &Bound<'py, PyReshapeMap>,
) -> PyResult<Bound<'py, PyTensor>> {
    let py = tensor.py();
    let core = tensor.get().core()?;
    let axis = merged_axis_from_py(axis, core.indices().len())?;
    let split = reshape::split_axis(&core, &axis, &reshape_map.get().map)?;
    Bound::new(py, PyTensor::from_operands(py, split, &[tensor.get()])?)
}

/// An axis of a tensor of `n` indices, as [`merge_axes`] and [`split_axis`]
/// take it: a position or a tag.
///
/// # Errors
///
/// `ValueError` for a negative position, and `TypeError` for anything but
/// an `int` or a `str`.
pub(super) fn merged_axis_from_py(item: &Bound<'_, PyAny>, n: usize) -> PyResult<Axis> {
    if let Ok(tag) = item.cast::<PyString>() {
        return Ok(Axis::Tag(tag.to_str()?.to_owned()));
    }
    if let Ok(position) = item.cast::<PyInt>() {
        let position: i64 = position.extract()?;
        return usize::try_from(position)
            .map(Axis::Position)
            .map_err(|_| axis_position_out_of_range(position, n).into());
    }
    Err(PyTypeError::new_err(format!(
        "Axis must be int or str, got {}",
        item.get_type().repr()?
    )))
}

/// The slots as a tuple of `ReshapeSlot` objects.
fn slots_to_py<'a, 'py>(
    py: Python<'py>,
    slots: impl Iterator<Item = &'a ReshapeSlot>,
) -> PyResult<Bound<'py, PyTuple>> {
    let slots = slots
        .map(|slot| Bound::new(py, PyReshapeSlot { slot: slot.clone() }))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, slots)
}

/// A support read from an iterable of pairs of a combination of sectors and
/// a fused charge, each charge read in the group of its index.
fn support_from_py(indices: &[Index], support: &Bound<'_, PyAny>) -> PyResult<Support> {
    let Some(first) = indices.first() else {
        return Ok(Support::new());
    };
    let group = first.group();
    support
        .try_iter()?
        .map(|pair| {
            let (charges, fused_charge): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair?.extract()?;
            Ok((
                key_from_py(group, &charges)?,
                charge_from_py(group, &fused_charge)?,
            ))
        })
        .collect()
}

/// The charges of an iterable, each read in `group`.
fn key_from_py(group: &SymmetryGroup, charges: &Bound<'_, PyAny>) -> PyResult<BlockKey> {
    charges
        .try_iter()?
        .map(|charge| charge_from_py(group, &charge?))
        .collect()
}
