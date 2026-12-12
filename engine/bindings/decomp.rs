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

//! The module `nicole._engine.decomp`: the decompositions of tensors.
//!
//! Serves the prototype's module `decomp` from the core's `factorize` and
//! `decomp`. The arguments take the forms of the prototype, and a dict
//! `trunc` carries the truncation and the tuning of the randomized engine
//! alike. A negative `nkeep` is refused, and so is an `order` of `eig`
//! other than `"ascend"` and `"descend"`.
//!
//! Two things belong to Python here. A seed of the randomized engine goes
//! to `torch.manual_seed` within `torch.random.fork_rng`, as the prototype
//! seeds it, so the generator of the caller is left as it was. The reports
//! of the fallback ladder are records of the logger `"nicole.decomp"` at
//! the debug level.

use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyList, PySet, PyString, PyTuple};
use tch::Device;

use super::maneuver::merged_axis_from_py;
use super::submodule;
use super::tensor::PyTensor;
use super::torch::tensor_to_py;
use super::typing::{charge_to_py, charges_to_py, type_name};
use crate::decomp::{DecompAxes, DecompMode, Flow};
use crate::factorize::{
    self, EigOrder, RSVD_NITER, RSVD_OVERSAMPLE, RsvdParams, Svd, SvdEngine, Truncation,
    axis_index_out_of_range,
};
use crate::tensor::{Blocks, Tensor};
use crate::typing::Axis;

/// The name of the logger of the decompositions, shared by every engine.
const LOGGER: &str = "nicole.decomp";

/// The keys of `trunc` an SVD accepts, sorted.
const SVD_TRUNC_KEYS: [&str; 5] = ["niter", "nkeep", "oversample", "seed", "thresh"];

/// The keys of `trunc` an eigendecomposition accepts.
const EIG_TRUNC_KEYS: [&str; 2] = ["nkeep", "thresh"];

/// Create `nicole._engine.decomp` as a submodule of the engine.
pub(super) fn module<'py>(engine: &Bound<'py, PyModule>) -> PyResult<Bound<'py, PyModule>> {
    let py = engine.py();
    let module = submodule(engine, "decomp")?;
    module.add_function(wrap_pyfunction!(svd, &module)?)?;
    module.add_function(wrap_pyfunction!(qr, &module)?)?;
    module.add_function(wrap_pyfunction!(eig, &module)?)?;
    module.add_function(wrap_pyfunction!(decomp, &module)?)?;
    module.setattr("RSVD_OVERSAMPLE", RSVD_OVERSAMPLE)?;
    module.setattr("RSVD_NITER", RSVD_NITER)?;
    module.setattr(
        "logger",
        py.import("logging")?.call_method1("getLogger", (LOGGER,))?,
    )?;

    // The prototype's module imports these, so they are its attributes, but
    // it defines none of them.
    module.setattr("BlockKey", engine.getattr("blocks")?.getattr("BlockKey")?)?;
    module.setattr("Index", engine.getattr("index")?.getattr("Index")?)?;
    module.setattr("Tensor", engine.getattr("tensor")?.getattr("Tensor")?)?;
    let typing = engine.getattr("typing")?;
    for name in ["Direction", "Sector"] {
        module.setattr(name, typing.getattr(name)?)?;
    }
    module.setattr("dg", engine.getattr("symmetry")?.getattr("delegate")?)?;
    Ok(module)
}

/// Perform a symmetry-preserving SVD separating one axis from all others.
///
/// Return `(U, S_blocks, Vh)`, and `info` after them when `requires_info`
/// holds.
#[pyfunction]
#[pyo3(signature = (T, axis, trunc = None, *, requires_info = false, engine = None))]
#[allow(
    non_snake_case,
    reason = "the parameters are named as in the prototype"
)]
fn svd<'py>(
    T: &Bound<'py, PyTensor>,
    axis: &Bound<'py, PyAny>,
    trunc: Option<&Bound<'py, PyAny>>,
    requires_info: bool,
    engine: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = T.py();
    let core = T.get().core()?;
    let options = SvdOptions::from_py(trunc)?;
    let engine = match engine {
        None => SvdEngine::Exact,
        Some(engine) => match engine.extract::<&str>() {
            Ok("exact") => SvdEngine::Exact,
            Ok("random") => SvdEngine::Random(options.params),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Invalid engine '{}'. Must be 'exact' or 'random'",
                    engine.str()?
                )));
            }
        },
    };
    let axis = factor_axis_from_py(axis, core.indices().len())?;
    let seed = options
        .seed
        .as_ref()
        .filter(|_| matches!(engine, SvdEngine::Random(_)));

    let mut log = DebugLog::new(py);
    let outcome = seeded(py, core.device(), seed, || {
        Ok(factorize::svd(
            &core,
            &axis,
            &options.trunc,
            engine,
            requires_info,
            &mut |message| log.record(message),
        ))
    })?;
    let Svd { u, s, vh, info } = log.finish(outcome)?;

    let mut items = vec![
        derived(T, u)?.into_any(),
        blocks_to_py(py, s)?.into_any(),
        derived(T, vh)?.into_any(),
    ];
    if let Some(info) = info {
        let report = PyDict::new(py);
        report.set_item("discarded_weight", info.discarded_weight)?;
        report.set_item("engine", engine.name())?;
        let fallbacks = PyDict::new(py);
        for (charge, steps) in &info.fallbacks {
            let names: Vec<&str> = steps.iter().map(|step| step.name()).collect();
            fallbacks.set_item(charge_to_py(py, charge)?, PyList::new(py, names)?)?;
        }
        report.set_item("fallbacks", fallbacks)?;
        items.push(report.into_any());
    }
    PyTuple::new(py, items)
}

/// Perform a symmetry-preserving QR decomposition separating one axis from
/// all others.
///
/// Return `(Q, R)`.
#[pyfunction]
#[allow(
    non_snake_case,
    reason = "the parameters are named as in the prototype"
)]
fn qr<'py>(
    T: &Bound<'py, PyTensor>,
    axis: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyTensor>, Bound<'py, PyTensor>)> {
    let core = T.get().core()?;
    let axis = factor_axis_from_py(axis, core.indices().len())?;
    let (q, r) = factorize::qr(&core, &axis)?;
    Ok((derived(T, q)?, derived(T, r)?))
}

/// Perform an eigenvalue decomposition of a square matrix tensor.
///
/// Return `(U, D_blocks)`. The tensor is regularized in place, as the
/// prototype regularizes it.
#[pyfunction]
#[pyo3(signature = (T, itag = None, order = "ascend", trunc = None, is_hermitian = false))]
#[allow(
    non_snake_case,
    reason = "the parameters are named as in the prototype"
)]
fn eig<'py>(
    T: &Bound<'py, PyTensor>,
    itag: Option<&str>,
    order: &str,
    trunc: Option<&Bound<'py, PyAny>>,
    is_hermitian: bool,
) -> PyResult<(Bound<'py, PyTensor>, Bound<'py, PyDict>)> {
    let py = T.py();
    let order = match order {
        "ascend" => EigOrder::Ascend,
        "descend" => EigOrder::Descend,
        _ => {
            return Err(PyValueError::new_err(format!(
                "Invalid order '{order}'. Must be 'ascend' or 'descend'"
            )));
        }
    };
    let trunc = match trunc {
        Some(trunc) => truncation_from_py(
            &trunc_dict(trunc)?,
            &EIG_TRUNC_KEYS,
            "Must be 'nkeep' or 'thresh'",
        )?,
        None => Truncation::default(),
    };
    let mut core = T.get().core()?;
    let outcome = factorize::eig(&mut core, itag, order, &trunc, is_hermitian);
    // The regularization stands even when the decomposition is refused.
    T.get().update(core, true)?;
    let factorize::Eig { u, d } = outcome?;
    Ok((derived(T, u)?, blocks_to_py(py, d)?))
}

/// Perform a tensor decomposition with flexible output modes.
///
/// Return `(U, S, Vh)` for the modes `"SVD"` and `"RSVD"`, and a pair of
/// factors for `"UR"`, `"LV"`, and `"QR"`.
#[pyfunction]
#[pyo3(signature = (T, axes, mode = "SVD", flow = "><", itag = None, trunc = None))]
#[allow(
    non_snake_case,
    reason = "the parameters are named as in the prototype"
)]
fn decomp<'py>(
    T: &Bound<'py, PyTensor>,
    axes: &Bound<'py, PyAny>,
    mode: &str,
    flow: &str,
    itag: Option<&Bound<'py, PyAny>>,
    trunc: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let py = T.py();
    let core = T.get().core()?;
    let n = core.indices().len();
    let options = SvdOptions::from_py(trunc)?;
    let mode = match mode.to_uppercase().as_str() {
        "SVD" => DecompMode::Svd,
        "RSVD" => DecompMode::Rsvd(options.params),
        "UR" => DecompMode::Ur,
        "LV" => DecompMode::Lv,
        "QR" => DecompMode::Qr,
        _ => {
            return Err(PyValueError::new_err(format!(
                "Invalid mode '{mode}'. Must be 'SVD', 'RSVD', 'UR', 'LV', or 'QR'"
            )));
        }
    };
    let axes = if axes.is_instance_of::<PyList>() || axes.is_instance_of::<PyTuple>() {
        DecompAxes::Many(
            axes.try_iter()?
                .map(|item| merged_axis_from_py(&item?, n))
                .collect::<PyResult<_>>()?,
        )
    } else {
        DecompAxes::One(decomp_axis_from_py(axes, n)?)
    };
    let flow = Flow::from_symbol(flow)?;
    let itags = itag.map(bond_tags_from_py).transpose()?;
    let seed = options
        .seed
        .as_ref()
        .filter(|_| matches!(mode, DecompMode::Rsvd(_)));

    let mut log = DebugLog::new(py);
    let outcome = seeded(py, core.device(), seed, || {
        Ok(crate::decomp::decomp(
            &core,
            &axes,
            mode,
            flow,
            itags,
            &options.trunc,
            &mut |message| log.record(message),
        ))
    })?;
    let items = log
        .finish(outcome)?
        .into_factors()
        .into_iter()
        .map(|factor| derived(T, factor))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, items)
}

/// What a dict `trunc` of an SVD carries.
struct SvdOptions<'py> {
    trunc: Truncation,
    params: RsvdParams,
    /// The seed of the randomized engine, if any.
    seed: Option<Bound<'py, PyAny>>,
}

impl<'py> SvdOptions<'py> {
    /// The options of `trunc`, if any.
    ///
    /// A negative `oversample` or `niter` counts as zero, as the prototype
    /// counts it.
    fn from_py(trunc: Option<&Bound<'py, PyAny>>) -> PyResult<Self> {
        let Some(trunc) = trunc else {
            return Ok(Self {
                trunc: Truncation::default(),
                params: RsvdParams::default(),
                seed: None,
            });
        };
        let dict = trunc_dict(trunc)?;
        let quoted: Vec<String> = SVD_TRUNC_KEYS
            .iter()
            .map(|key| format!("'{key}'"))
            .collect();
        let trunc = truncation_from_py(
            &dict,
            &SVD_TRUNC_KEYS,
            &format!("Must be one of [{}]", quoted.join(", ")),
        )?;
        let count = |key: &str, default: usize| -> PyResult<usize> {
            Ok(dict
                .get_item(key)?
                .map(|value| value.extract::<i64>())
                .transpose()?
                .map_or(default, |value| {
                    usize::try_from(value.max(0)).unwrap_or(usize::MAX)
                }))
        };
        let params = RsvdParams {
            oversample: count("oversample", RSVD_OVERSAMPLE)?,
            niter: count("niter", RSVD_NITER)?,
        };
        let seed = dict.get_item("seed")?.filter(|seed| !seed.is_none());
        Ok(Self {
            trunc,
            params,
            seed,
        })
    }
}

/// `trunc` as the dict it must be.
fn trunc_dict<'py>(trunc: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    trunc.cast::<PyDict>().cloned().map_err(|_| {
        PyValueError::new_err("trunc must be a dict with keys 'nkeep' and/or 'thresh'")
    })
}

/// The truncation of a dict `trunc` of the keys `allowed`, refusing any
/// other with `hint`.
fn truncation_from_py(
    dict: &Bound<'_, PyDict>,
    allowed: &[&str],
    hint: &str,
) -> PyResult<Truncation> {
    let py = dict.py();
    let unsupported = PySet::empty(py)?;
    for key in dict.keys() {
        if !key
            .extract::<&str>()
            .is_ok_and(|key| allowed.contains(&key))
        {
            unsupported.add(key)?;
        }
    }
    if !unsupported.is_empty() {
        return Err(PyValueError::new_err(format!(
            "Invalid truncation mode(s): {}. {hint}",
            unsupported.repr()?
        )));
    }
    let nkeep = dict
        .get_item("nkeep")?
        .map(|nkeep| {
            let nkeep: i64 = nkeep.extract()?;
            usize::try_from(nkeep).map_err(|_| {
                PyValueError::new_err(format!("nkeep must be a non-negative integer, got {nkeep}"))
            })
        })
        .transpose()?;
    let thresh = dict
        .get_item("thresh")?
        .map(|thresh| thresh.extract::<f64>())
        .transpose()?;
    Ok(Truncation { nkeep, thresh })
}

/// The axis of an SVD or a QR decomposition of a tensor of `n` indices: a
/// position or a tag.
fn factor_axis_from_py(axis: &Bound<'_, PyAny>, n: usize) -> PyResult<Axis> {
    if let Ok(tag) = axis.cast::<PyString>() {
        return Ok(Axis::Tag(tag.to_str()?.to_owned()));
    }
    let Ok(position) = axis.cast::<PyInt>() else {
        return Err(PyTypeError::new_err(format!(
            "Axis must be int or str, got {}",
            axis.get_type().repr()?
        )));
    };
    let position: i64 = position.extract()?;
    usize::try_from(position)
        .map(Axis::Position)
        .map_err(|_| axis_index_out_of_range(position, n).into())
}

/// The one axis of a decomposition of a tensor of `n` indices.
///
/// A negative position within the tensor is refused as [`svd`] refuses
/// it, and one past its start as Python's indexing of a tuple does, as the
/// prototype looks the index up before it decomposes.
fn decomp_axis_from_py(axes: &Bound<'_, PyAny>, n: usize) -> PyResult<Axis> {
    if let Ok(tag) = axes.cast::<PyString>() {
        return Ok(Axis::Tag(tag.to_str()?.to_owned()));
    }
    let Ok(position) = axes.cast::<PyInt>() else {
        return Err(PyTypeError::new_err(format!(
            "tuple indices must be integers or slices, not {}",
            type_name(axes)?
        )));
    };
    let position: i64 = position.extract()?;
    if let Ok(position) = usize::try_from(position) {
        return Ok(Axis::Position(position));
    }
    if usize::try_from(position.unsigned_abs()).is_ok_and(|distance| distance <= n) {
        return Err(axis_index_out_of_range(position, n).into());
    }
    Err(PyIndexError::new_err("tuple index out of range"))
}

/// The tags of the two bonds of a decomposition: one tag for both, or a
/// tuple of two.
fn bond_tags_from_py(itag: &Bound<'_, PyAny>) -> PyResult<[String; 2]> {
    if let Ok(tag) = itag.cast::<PyString>() {
        let tag = tag.to_str()?.to_owned();
        return Ok([tag.clone(), tag]);
    }
    if let Ok(pair) = itag.cast::<PyTuple>()
        && pair.len() == 2
    {
        return Ok([pair.get_item(0)?.extract()?, pair.get_item(1)?.extract()?]);
    }
    Err(PyValueError::new_err(
        "itag must be None, a string, or a tuple of two strings",
    ))
}

/// Run `f` with the global generators of torch seeded with `seed`, and
/// restored afterwards, as the prototype's `_rsvd_rng` runs a randomized
/// decomposition; run it as it is without a seed.
///
/// The generator of the CPU is forked, and that of a CUDA device as well.
fn seeded<T>(
    py: Python<'_>,
    device: Option<Device>,
    seed: Option<&Bound<'_, PyAny>>,
    f: impl FnOnce() -> PyResult<T>,
) -> PyResult<T> {
    let Some(seed) = seed else {
        return f();
    };
    let torch = py.import("torch")?;
    let devices: Vec<usize> = match device {
        Some(Device::Cuda(index)) => vec![index],
        _ => Vec::new(),
    };
    let options = PyDict::new(py);
    options.set_item("devices", PyList::new(py, devices)?)?;
    let fork = torch
        .getattr("random")?
        .getattr("fork_rng")?
        .call((), Some(&options))?;
    fork.call_method0("__enter__")?;
    let outcome = torch.call_method1("manual_seed", (seed,)).and_then(|_| f());
    match &outcome {
        Ok(_) => fork.call_method1("__exit__", (py.None(), py.None(), py.None()))?,
        Err(error) => fork.call_method1(
            "__exit__",
            (error.get_type(py), error.value(py), error.traceback(py)),
        )?,
    };
    outcome
}

/// The sink of the reports of a decomposition, each a debug record of the
/// logger `"nicole.decomp"`, which it looks up at the first report.
struct DebugLog<'py> {
    py: Python<'py>,
    logger: Option<Bound<'py, PyAny>>,
    /// The first failure of the logging, raised once the decomposition
    /// returns.
    failure: Option<PyErr>,
}

impl<'py> DebugLog<'py> {
    const fn new(py: Python<'py>) -> Self {
        Self {
            py,
            logger: None,
            failure: None,
        }
    }

    /// Emit `message` as a debug record.
    fn record(&mut self, message: &str) {
        if self.failure.is_some() {
            return;
        }
        if let Err(error) = self.emit(message) {
            self.failure = Some(error);
        }
    }

    fn emit(&mut self, message: &str) -> PyResult<()> {
        if self.logger.is_none() {
            let logging = self.py.import("logging")?;
            self.logger = Some(logging.call_method1("getLogger", (LOGGER,))?);
        }
        if let Some(logger) = &self.logger {
            logger.call_method1("debug", (message,))?;
        }
        Ok(())
    }

    /// The outcome of the decomposition, unless the logging failed.
    fn finish<T>(self, outcome: crate::Result<T>) -> PyResult<T> {
        match self.failure {
            Some(failure) => Err(failure),
            None => Ok(outcome?),
        }
    }
}

/// A new tensor computed from `tensor`, of its group object.
fn derived<'py>(tensor: &Bound<'py, PyTensor>, outcome: Tensor) -> PyResult<Bound<'py, PyTensor>> {
    let py = tensor.py();
    Bound::new(py, PyTensor::from_operands(py, outcome, &[tensor.get()])?)
}

/// The blocks of singular values or eigenvalues as a dict of torch tensors
/// by their keys.
fn blocks_to_py(py: Python<'_>, blocks: Blocks) -> PyResult<Bound<'_, PyDict>> {
    let dict = PyDict::new(py);
    for (key, block) in blocks {
        dict.set_item(charges_to_py(py, &key)?, tensor_to_py(py, block)?)?;
    }
    Ok(dict)
}
