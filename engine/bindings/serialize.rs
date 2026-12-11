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

//! The module `nicole._engine.serialize`: `serialize` and `deserialize`.
//!
//! The dict is the prototype's, schema version 1, its entries in the same
//! order, so a payload saved by either implementation loads in the other.
//! As in the prototype, the dtype is read back by its name as an attribute
//! of `torch`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use tch::Device;

use super::bridge::{serialized_bridge_from_py, serialized_bridge_to_py};
use super::submodule;
use super::symmetry::group_to_py;
use super::tensor::{PyTensor, key_from_py, strings_from_py};
use super::torch::{device_from_py, kind_from_py, tensor_from_py, tensor_to_py};
use super::typing::{charge_from_py, charge_to_py, charges_to_py, direction_from_py};
use crate::serialize::{PRODUCT_TYPE, SerializedGroup, SerializedIndex, SerializedTensor, VERSION};
use crate::symmetry::{SymmetryGroup, U1Group};
use crate::typing::{Sector, kind_name};

/// Create `nicole._engine.serialize` as a submodule of the engine.
pub(super) fn module<'py>(engine: &Bound<'py, PyModule>) -> PyResult<Bound<'py, PyModule>> {
    let module = submodule(engine, "serialize")?;
    module.add_function(wrap_pyfunction!(serialize, &module)?)?;
    module.add_function(wrap_pyfunction!(deserialize, &module)?)?;

    // The prototype's module imports these, so they are its attributes, but
    // it defines none of them.
    module.setattr("BlockKey", engine.getattr("blocks")?.getattr("BlockKey")?)?;
    module.setattr("Index", engine.getattr("index")?.getattr("Index")?)?;
    module.setattr("Tensor", engine.getattr("tensor")?.getattr("Tensor")?)?;
    let typing = engine.getattr("typing")?;
    for name in ["Direction", "Sector"] {
        module.setattr(name, typing.getattr(name)?)?;
    }
    let symmetry = engine.getattr("symmetry")?;
    for name in [
        "SymmetryGroup",
        "U1Group",
        "Z2Group",
        "SU2Group",
        "ProductGroup",
    ] {
        module.setattr(name, symmetry.getattr(name)?)?;
    }
    Ok(module)
}

/// Convert a Tensor to a plain dict of Python primitives and torch.Tensor.
///
/// The returned dict is directly compatible with `torch.save` and
/// `torch.load(..., weights_only=True)`. Its top-level keys are `"version"`,
/// `"label"`, `"dtype"`, `"itags"`, `"indices"`, `"data"`, and `"intw"`.
/// The blocks and the weights are those of the tensor, not copies.
#[pyfunction]
fn serialize<'py>(tensor: &Bound<'py, PyTensor>) -> PyResult<Bound<'py, PyDict>> {
    let py = tensor.py();
    let serialized = crate::serialize::serialize(&tensor.get().core()?);

    let indices = PyList::empty(py);
    for index in &serialized.indices {
        let sectors = PyList::empty(py);
        for sector in &index.sectors {
            let entry = PyDict::new(py);
            entry.set_item("charge", charge_to_py(py, sector.charge())?)?;
            entry.set_item("dim", sector.dim())?;
            sectors.append(entry)?;
        }
        let entry = PyDict::new(py);
        entry.set_item("direction", index.direction.value())?;
        entry.set_item("group", serialized_group_to_py(py, &index.group)?)?;
        entry.set_item("sectors", sectors)?;
        indices.append(entry)?;
    }

    let data = PyList::empty(py);
    for (key, block) in serialized.data {
        let entry = PyDict::new(py);
        entry.set_item("key", charges_to_py(py, &key)?)?;
        entry.set_item("value", tensor_to_py(py, block)?)?;
        data.append(entry)?;
    }

    let intw = match serialized.intw {
        None => None,
        Some(entries) => {
            let intw = PyList::empty(py);
            for (key, bridge) in entries {
                let entry = serialized_bridge_to_py(py, bridge)?;
                entry.set_item("key", charges_to_py(py, &key)?)?;
                intw.append(entry)?;
            }
            Some(intw)
        }
    };

    let dict = PyDict::new(py);
    dict.set_item("version", VERSION)?;
    dict.set_item("label", serialized.label)?;
    dict.set_item("dtype", kind_name(serialized.kind))?;
    dict.set_item("itags", PyTuple::new(py, serialized.itags)?)?;
    dict.set_item("indices", indices)?;
    dict.set_item("data", data)?;
    dict.set_item("intw", intw)?;
    Ok(dict)
}

/// Reconstruct a Tensor from a dict previously produced by `serialize`.
///
/// All blocks and intertwiner weights are placed on `device` and converted
/// to the serialized dtype. A dict without `"version"` is read as version 1.
#[pyfunction]
#[pyo3(signature = (data, device = None), text_signature = "(data, device='cpu')")]
fn deserialize(data: &Bound<'_, PyAny>, device: Option<&Bound<'_, PyAny>>) -> PyResult<PyTensor> {
    let py = data.py();
    let version = data.call_method1("get", ("version", VERSION))?;
    if version.ne(VERSION)? {
        return Err(PyValueError::new_err(format!(
            "Unsupported serialization version: {}",
            version.repr()?
        )));
    }
    let device = device.map_or(Ok(Device::Cpu), device_from_py)?;
    let torch = py.import("torch")?;
    let dtype = py
        .import("builtins")?
        .getattr("getattr")?
        .call1((torch, data.get_item("dtype")?))?;
    let kind = kind_from_py(&dtype)?;

    let mut indices = Vec::new();
    let mut first_group = None;
    for entry in data.get_item("indices")?.try_iter()? {
        let (index, group) = index_from_py(&entry?)?;
        first_group.get_or_insert(group);
        indices.push(index);
    }
    let key_group = first_group.clone().unwrap_or_else(|| U1Group.into());
    let itags = strings_from_py(&data.get_item("itags")?, "itags")?;
    let label = data.get_item("label")?.extract()?;

    let mut blocks = Vec::new();
    for entry in data.get_item("data")?.try_iter()? {
        let entry = entry?;
        let key = key_from_py(&key_group, &entry.get_item("key")?)?;
        let block = tensor_from_py(&entry.get_item("value")?, |_| {
            "Blocks must be torch tensors".to_owned()
        })?;
        blocks.push((key, block));
    }

    let intw = data.get_item("intw")?;
    let intw = if intw.is_none() {
        None
    } else {
        let mut bridges = Vec::new();
        for entry in intw.try_iter()? {
            let entry = entry?;
            let key = key_from_py(&key_group, &entry.get_item("key")?)?;
            bridges.push((key, serialized_bridge_from_py(&entry)?));
        }
        Some(bridges)
    };

    let serialized = SerializedTensor {
        label,
        kind,
        itags,
        indices,
        data: blocks,
        intw,
    };
    let tensor = crate::serialize::deserialize(&serialized, device)?;
    let group = first_group
        .map(|group| group_to_py(py, &group))
        .transpose()?;
    Ok(PyTensor::from_parts(tensor, group, None))
}

/// The dict of a group, `{"type": ...}`, with `"components"` for a product.
fn serialized_group_to_py<'py>(
    py: Python<'py>,
    group: &SerializedGroup,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    match group {
        SerializedGroup::Elementary(name) => dict.set_item("type", name)?,
        SerializedGroup::Product(components) => {
            dict.set_item("type", PRODUCT_TYPE)?;
            let components = components
                .iter()
                .map(|component| serialized_group_to_py(py, component))
                .collect::<PyResult<Vec<_>>>()?;
            dict.set_item("components", components)?;
        }
    }
    Ok(dict)
}

/// Read the dict of a group. A type that is not a string is refused here,
/// an unknown string by the core.
fn group_from_py(d: &Bound<'_, PyAny>) -> PyResult<SerializedGroup> {
    let kind = d.get_item("type")?;
    let Ok(name) = kind.extract::<String>() else {
        return Err(PyValueError::new_err(format!(
            "Unknown group type in serialized data: {}",
            kind.repr()?
        )));
    };
    if name != PRODUCT_TYPE {
        return Ok(SerializedGroup::Elementary(name));
    }
    d.get_item("components")?
        .try_iter()?
        .map(|component| group_from_py(&component?))
        .collect::<PyResult<Vec<_>>>()
        .map(SerializedGroup::Product)
}

/// Read the dict of an index, with the group its charges are read in.
fn index_from_py(d: &Bound<'_, PyAny>) -> PyResult<(SerializedIndex, SymmetryGroup)> {
    let direction = direction_from_py(&d.get_item("direction")?)?;
    let serialized_group = group_from_py(&d.get_item("group")?)?;
    let group = crate::serialize::deserialize_group(&serialized_group)?;
    let sectors = d
        .get_item("sectors")?
        .try_iter()?
        .map(|sector| {
            let sector = sector?;
            let charge = charge_from_py(&group, &sector.get_item("charge")?)?;
            Ok(Sector::new(charge, sector.get_item("dim")?.extract()?)?)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let index = SerializedIndex {
        direction,
        group: serialized_group,
        sectors,
    };
    Ok((index, group))
}
