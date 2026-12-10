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

//! The module `nicole._engine.blocks`: `BlockSchema` and `BlockKey`.
//!
//! The core functions of [`crate::blocks`] are gathered back into the
//! prototype's class of static methods. A key is a tuple with one charge per
//! index, each read in the group of its index.

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyTuple};
use tch::Tensor;

use super::bridge::PyBridge;
use super::index::PyIndex;
use super::submodule;
use super::torch::{tensor_from_py, tensor_to_py};
use super::typing::{charge_from_py, charge_to_py, charges_to_py, type_name};
use crate::blocks::{self, AdmissibleKeys, Scale, check_key_length};
use crate::bridge::Bridge;
use crate::index::Index;
use crate::typing::Charge;

/// Create `nicole._engine.blocks` as a submodule of the engine.
pub(super) fn module<'py>(
    engine: &Bound<'py, PyModule>,
    typing: &Bound<'py, PyModule>,
    delegate: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyModule>> {
    let py = engine.py();
    let module = submodule(engine, "blocks")?;
    // `Tuple[Charge, ...]`, the very alias the prototype defines.
    let block_key = py
        .import("typing")?
        .getattr("Tuple")?
        .get_item((typing.getattr("Charge")?, py.Ellipsis()))?;
    module.add("BlockKey", block_key)?;
    module.add_class::<PyBlockSchema>()?;

    // The prototype's module imports these, so they are its attributes, but
    // it defines none of them.
    module.setattr("Index", engine.getattr("index")?.getattr("Index")?)?;
    module.setattr("Bridge", delegate.getattr("Bridge")?)?;
    for name in ["Charge", "Direction"] {
        module.setattr(name, typing.getattr(name)?)?;
    }
    Ok(module)
}

/// Utility namespace for reasoning about tensor block dictionaries.
#[pyclass(name = "BlockSchema", module = "nicole._engine.blocks", frozen)]
pub(crate) struct PyBlockSchema;

#[pymethods]
impl PyBlockSchema {
    #[new]
    const fn new() -> Self {
        Self
    }

    /// Yield all charge combinations compatible with the provided indices.
    #[staticmethod]
    fn iter_admissible_keys(indices: &Bound<'_, PyAny>) -> PyResult<PyAdmissibleKeys> {
        let indices = indices_from_py(indices)?;
        Ok(PyAdmissibleKeys {
            keys: blocks::iter_admissible_keys(&cores(&indices)),
        })
    }

    /// Return the dense tensor shape associated with a block key, followed by
    /// `num_components` when given.
    #[staticmethod]
    #[pyo3(signature = (indices, key, num_components = None))]
    fn shape_for_key<'py>(
        indices: &Bound<'py, PyAny>,
        key: &Bound<'py, PyAny>,
        num_components: Option<i64>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let py = key.py();
        let indices = indices_from_py(indices)?;
        let indices = cores(&indices);
        let key = key_from_py(&indices, key)?;
        PyTuple::new(py, blocks::shape_for_key(&indices, &key, num_components)?)
    }

    /// Verify that blocks are torch tensors with shapes consistent with the
    /// indices, and with the components of their intertwiners when given.
    #[staticmethod]
    #[pyo3(signature = (indices, blocks, intw = None))]
    fn validate_blocks(
        indices: &Bound<'_, PyAny>,
        blocks: &Bound<'_, PyAny>,
        intw: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let indices = indices_from_py(indices)?;
        let indices = cores(&indices);

        let items = mapping_items(blocks)?;
        // Every block is checked to be a tensor before any key is read.
        let tensors = items
            .iter()
            .map(|(_, block)| tensor_from_py(block, |_| "Blocks must be torch tensors".to_owned()))
            .collect::<PyResult<Vec<_>>>()?;
        let keys = items
            .iter()
            .map(|(key, _)| key_from_py(&indices, key))
            .collect::<PyResult<Vec<_>>>()?;
        let blocks: Vec<(&[Charge], &Tensor)> =
            keys.iter().map(Vec::as_slice).zip(&tensors).collect();

        let Some(intw) = intw else {
            return Ok(blocks::validate_blocks(&indices, &blocks, None)?);
        };
        let mut bridge_keys = Vec::new();
        let mut bridges = Vec::new();
        for (key, bridge) in mapping_items(intw)? {
            bridge_keys.push(key_from_py(&indices, &key)?);
            bridges.push(bridge_from_py(&bridge, "intw values")?.get().core()?);
        }
        let intw: Vec<(&[Charge], &Bridge)> = bridge_keys
            .iter()
            .map(Vec::as_slice)
            .zip(&bridges)
            .collect();
        Ok(blocks::validate_blocks(&indices, &blocks, Some(&intw))?)
    }

    /// Compute the net charge for a given block key (Abelian groups only).
    #[staticmethod]
    fn charge_totals<'py>(
        indices: &Bound<'py, PyAny>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let indices = indices_from_py(indices)?;
        let indices = cores(&indices);
        let total = blocks::charge_totals(&indices, &key_from_py(&indices, key)?)?;
        charge_to_py(key.py(), &total)
    }

    /// Compute all achievable total charges for a given block key.
    #[staticmethod]
    fn charge_avail<'py>(
        indices: &Bound<'py, PyAny>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let indices = indices_from_py(indices)?;
        let indices = cores(&indices);
        let channels = blocks::charge_avail(&indices, &key_from_py(&indices, key)?)?;
        charges_to_py(key.py(), &channels)
    }

    /// Return True if the block key satisfies charge conservation.
    #[staticmethod]
    fn charges_conserved(indices: &Bound<'_, PyAny>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        let indices = indices_from_py(indices)?;
        let indices = cores(&indices);
        Ok(blocks::charges_conserved(
            &indices,
            &key_from_py(&indices, key)?,
        )?)
    }

    /// Check if two Bridge weight matrices are compatible for direct
    /// addition, returning the factor `α` with `weights_b ≈ α · weights_a`.
    #[staticmethod]
    #[pyo3(signature = (bridge_a, bridge_b, rtol = 1e-12, atol = 1e-15))]
    fn bridge_collinear<'py>(
        bridge_a: &Bound<'py, PyBridge>,
        bridge_b: &Bound<'py, PyBridge>,
        rtol: f64,
        atol: f64,
    ) -> PyResult<(bool, Bound<'py, PyAny>)> {
        let py = bridge_a.py();
        let (compatible, scale) =
            blocks::bridge_collinear(&bridge_a.get().core()?, &bridge_b.get().core()?, rtol, atol)?;
        let scale = match scale {
            Scale::Real(value) => value.into_pyobject(py)?.into_any(),
            Scale::Complex { re, im } => PyComplex::from_doubles(py, re, im).into_any(),
        };
        Ok((compatible, scale))
    }

    /// Add two SU(2) tensor blocks with their intertwiner data.
    ///
    /// Either block may be absent, but not both. Pass `-data_b` to subtract.
    #[staticmethod]
    #[pyo3(signature = (data_a, bridge_a, data_b, bridge_b, rtol = 1e-12, atol = 1e-15))]
    fn block_add<'py>(
        data_a: Option<&Bound<'py, PyAny>>,
        bridge_a: Option<&Bound<'py, PyAny>>,
        data_b: Option<&Bound<'py, PyAny>>,
        bridge_b: Option<&Bound<'py, PyAny>>,
        rtol: f64,
        atol: f64,
    ) -> PyResult<(Bound<'py, PyAny>, PyBridge)> {
        let a = block_from_py(data_a, bridge_a, "a")?;
        let b = block_from_py(data_b, bridge_b, "b")?;
        let (data, bridge) =
            blocks::block_add(core_block(a.as_ref()), core_block(b.as_ref()), rtol, atol)?;
        // The outcome shares the specification of `bridge_a`, or of `bridge_b`
        // when `a` is absent. The core refused two absent blocks.
        let Some((_, _, source)) = a.as_ref().or(b.as_ref()) else {
            return Err(PyTypeError::new_err("internal error: a sum without blocks"));
        };
        let py = source.py();
        Ok((tensor_to_py(py, data)?, source.get().derived(bridge)))
    }

    /// Remove linearly dependent components from a single generic tensor
    /// block via SVD truncation.
    ///
    /// Returns the original objects unchanged when the bridge has fewer than
    /// two components or no singular value falls below `cutoff`.
    #[staticmethod]
    #[pyo3(signature = (data, bridge, cutoff = 1e-14))]
    fn block_compress<'py>(
        data: &Bound<'py, PyAny>,
        bridge: &Bound<'py, PyBridge>,
        cutoff: f64,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let py = data.py();
        let tensor = tensor_from_py(data, |type_repr| {
            format!("data must be a torch.Tensor, got {type_repr}")
        })?;
        match blocks::block_compress(&tensor, &bridge.get().core()?, cutoff)? {
            None => Ok((data.clone(), bridge.clone().into_any())),
            Some((new_data, new_bridge)) => Ok((
                tensor_to_py(py, new_data)?,
                Bound::new(py, bridge.get().derived(new_bridge))?.into_any(),
            )),
        }
    }
}

/// Iterator over the keys a set of indices admits, the charges of the last
/// index varying fastest.
#[pyclass(name = "AdmissibleKeys", module = "nicole._engine.blocks")]
pub(crate) struct PyAdmissibleKeys {
    keys: AdmissibleKeys,
}

#[pymethods]
impl PyAdmissibleKeys {
    const fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        self.keys
            .next()
            .map(|key| charges_to_py(py, &key))
            .transpose()
    }
}

/// The indices of an iterable, each an `Index` of the engine.
pub(crate) fn indices_from_py<'py>(
    indices: &Bound<'py, PyAny>,
) -> PyResult<Vec<Bound<'py, PyIndex>>> {
    indices
        .try_iter()?
        .map(|item| {
            let item = item?;
            item.cast_into::<PyIndex>().map_err(|error| {
                let item = error.into_inner();
                match type_name(&item) {
                    Ok(name) => PyTypeError::new_err(format!(
                        "indices must be Index objects of the engine, got {name}"
                    )),
                    Err(error) => error,
                }
            })
        })
        .collect()
}

/// The core indices behind Python indices.
fn cores<'a>(indices: &'a [Bound<'_, PyIndex>]) -> Vec<&'a Index> {
    indices.iter().map(|index| index.get().core()).collect()
}

/// A block key with one charge per index, each read in the group of its
/// index.
///
/// # Errors
///
/// `ValueError` when the key and the indices differ in length, and the
/// errors of reading a charge in its group.
fn key_from_py(indices: &[&Index], key: &Bound<'_, PyAny>) -> PyResult<Vec<Charge>> {
    let entries = key.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    check_key_length(entries.len(), indices.len())?;
    indices
        .iter()
        .zip(&entries)
        .map(|(index, charge)| charge_from_py(index.group(), charge))
        .collect()
}

/// The `(key, value)` pairs of a mapping.
pub(crate) fn mapping_items<'py>(
    mapping: &Bound<'py, PyAny>,
) -> PyResult<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    mapping
        .call_method0("items")?
        .try_iter()?
        .map(|item| item?.extract())
        .collect()
}

/// A `Bridge` of the engine, or a `TypeError` naming `what` the value was.
pub(crate) fn bridge_from_py<'py>(
    value: &Bound<'py, PyAny>,
    what: &str,
) -> PyResult<Bound<'py, PyBridge>> {
    match value.cast::<PyBridge>() {
        Ok(bridge) => Ok(bridge.clone()),
        Err(_) => Err(PyTypeError::new_err(format!(
            "{what} must be Bridge objects of the engine, got {}",
            type_name(value)?
        ))),
    }
}

/// A block of `block_add`: its data, its core bridge, and its Python bridge.
type Block<'py> = (Tensor, Bridge, Bound<'py, PyBridge>);

/// A block of `block_add`, or `None` when its data is absent; `label` is `a`
/// or `b`.
fn block_from_py<'py>(
    data: Option<&Bound<'py, PyAny>>,
    bridge: Option<&Bound<'py, PyAny>>,
    label: &str,
) -> PyResult<Option<Block<'py>>> {
    let Some(data) = data else {
        return Ok(None);
    };
    let tensor = tensor_from_py(data, |type_repr| {
        format!("data_{label} must be a torch.Tensor, got {type_repr}")
    })?;
    let Some(bridge) = bridge.and_then(|bridge| bridge.cast::<PyBridge>().ok()) else {
        return Err(PyTypeError::new_err(format!(
            "bridge_{label} must be a Bridge of the engine where data_{label} is given"
        )));
    };
    Ok(Some((tensor, bridge.get().core()?, bridge.clone())))
}

/// The data and the core bridge of a block, as the core takes them.
fn core_block<'a>(block: Option<&'a Block<'_>>) -> Option<(&'a Tensor, &'a Bridge)> {
    block.map(|(data, bridge, _)| (data, bridge))
}
