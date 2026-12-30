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

//! The module `nicole._engine.typing`: `Charge`, `Direction`, and `Sector`,
//! and the conversion of charges between Python and the core.

use std::ffi::CStr;

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyInt, PyTuple, PyType};

use super::submodule;
use crate::Error;
use crate::symmetry::SymmetryGroup;
use crate::typing::{Charge, Direction, Sector};

/// Python source of `Direction`, the prototype's class without its type
/// annotations.
///
/// The prototype's `Direction` is an `IntEnum`, so its members are integers:
/// they hash, compare, and compute as `+1` and `-1`. A PyO3 class cannot
/// derive from `int`, and only the `enum` module builds a class with those
/// semantics, so the engine has it build this one.
const DIRECTION_SOURCE: &CStr = c"
from enum import IntEnum


class Direction(IntEnum):
    \"\"\"Orientation flag used by tensor indices.\"\"\"

    IN = +1
    OUT = -1

    def reverse(self):
        \"\"\"Return the opposite orientation (IN ↔ OUT).\"\"\"
        return Direction(-int(self))
";

/// The class `Direction`, once the module has built it.
static DIRECTION: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// Create `nicole._engine.typing` as a submodule of the engine.
pub(super) fn module<'py>(engine: &Bound<'py, PyModule>) -> PyResult<Bound<'py, PyModule>> {
    let py = engine.py();
    let module = submodule(engine, "typing")?;

    // Any hashable value is a charge to the prototype, which spells that out
    // with this very object.
    module.add("Charge", py.import("collections.abc")?.getattr("Hashable")?)?;
    let direction = direction_class(&module)?;
    // A second initialization of the engine, as in a subinterpreter, keeps
    // the first class.
    let _ = DIRECTION.set(py, direction.clone().unbind());
    module.add("Direction", direction)?;
    module.add_class::<PySector>()?;
    Ok(module)
}

/// Build `Direction` in a namespace of its own, so that the class reports
/// `module` as its home and nothing else enters that module.
fn direction_class<'py>(module: &Bound<'py, PyModule>) -> PyResult<Bound<'py, PyAny>> {
    let py = module.py();
    let namespace = PyDict::new(py);
    namespace.set_item("__name__", module.name()?)?;
    namespace.set_item("__builtins__", py.import("builtins")?)?;
    py.run(DIRECTION_SOURCE, Some(&namespace), None)?;
    namespace.as_any().get_item("Direction")
}

/// Convert a Python direction, a member of `Direction` or its value, into a
/// core direction.
///
/// # Errors
///
/// `TypeError` for a value that is not an integer, and `ValueError` for one
/// other than `+1` and `-1`.
pub(crate) fn direction_from_py(value: &Bound<'_, PyAny>) -> PyResult<Direction> {
    let Ok(int) = value.cast::<PyInt>() else {
        return Err(PyTypeError::new_err(format!(
            "direction must be a Direction, got {}",
            type_name(value)?
        )));
    };
    match int.extract::<i64>() {
        Ok(value) => Ok(Direction::from_value(value)?),
        Err(_) => Err(PyValueError::new_err(format!(
            "{} is not a valid Direction",
            int.repr()?
        ))),
    }
}

/// Convert a core direction into its member of `Direction`.
pub(crate) fn direction_to_py(py: Python<'_>, direction: Direction) -> PyResult<Bound<'_, PyAny>> {
    let Some(class) = DIRECTION.get(py) else {
        return Err(PyRuntimeError::new_err(
            "internal error: Direction is used before the engine built it",
        ));
    };
    class.bind(py).call1((direction.value(),))
}

/// A charge sector, pairing a conserved charge with its dimension.
///
/// The Python class of [`Sector`]. As in the prototype, the charge may be any
/// hashable value: it is checked against a symmetry group only where an index
/// is built from the sector.
#[pyclass(name = "Sector", module = "nicole._engine.typing", frozen)]
pub(crate) struct PySector {
    charge: Py<PyAny>,
    dim: usize,
}

#[pymethods]
impl PySector {
    /// The fields, in order, for positional patterns in `match` statements.
    #[classattr]
    fn __match_args__() -> (&'static str, &'static str) {
        ("charge", "dim")
    }

    #[new]
    #[pyo3(signature = (charge, dim))]
    fn new(charge: Py<PyAny>, dim: i64) -> PyResult<Self> {
        let dim = Sector::validate_dim(dim)?;
        Ok(Self { charge, dim })
    }

    /// The conserved quantity carried by the sector.
    #[getter]
    pub(crate) fn charge(&self, py: Python<'_>) -> Py<PyAny> {
        self.charge.clone_ref(py)
    }

    /// The number of states or multiplets the sector spans.
    #[getter]
    pub(crate) const fn dim(&self) -> usize {
        self.dim
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Sector(charge={}, dim={})",
            self.charge.bind(py).repr()?,
            self.dim
        ))
    }

    fn __eq__(&self, other: &Bound<'_, Self>) -> PyResult<bool> {
        // The prototype is a dataclass, which compares the tuples of fields.
        let py = other.py();
        self.fields(py)?.eq(other.get().fields(py)?)
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        // Hashing the tuple of fields, as the dataclass does, gives the very
        // values the prototype gives.
        self.fields(py)?.hash()
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyType>, Bound<'py, PyTuple>)> {
        Ok((slf.get_type(), slf.get().fields(slf.py())?))
    }
}

impl PySector {
    /// A sector of `charge`, a valid Python charge, and a positive `dim`.
    pub(crate) const fn from_parts(charge: Py<PyAny>, dim: usize) -> Self {
        Self { charge, dim }
    }

    /// The fields as a tuple, `(charge, dim)`.
    fn fields<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        (self.charge.clone_ref(py), self.dim).into_pyobject(py)
    }
}

/// The name of the Python type of `value`, as error messages quote it.
pub(crate) fn type_name(value: &Bound<'_, PyAny>) -> PyResult<String> {
    Ok(value.get_type().name()?.to_string())
}

/// Convert a Python charge of `group` into a core charge.
///
/// An `int` becomes [`Charge::Int`] and a tuple of them [`Charge::Tuple`], with
/// `bool` counting as an `int`, as it does to the prototype's checks. Whether
/// the form suits the group is left to the core. Anything else is a
/// `TypeError` worded as the group's charge validation words it; for an entry
/// of a product charge, as its component's validation does.
///
/// # Errors
///
/// `TypeError` for a value that is neither form, and `OverflowError` for an
/// integer outside the range of `i64`.
pub(crate) fn charge_from_py(group: &SymmetryGroup, value: &Bound<'_, PyAny>) -> PyResult<Charge> {
    if let Ok(int) = value.cast::<PyInt>() {
        return Ok(Charge::Int(int.extract()?));
    }
    let Ok(tuple) = value.cast::<PyTuple>() else {
        return Err(group.charge_type_error(&type_name(value)?).into());
    };

    let mut entries = Vec::with_capacity(tuple.len());
    for (i, entry) in tuple.iter().enumerate() {
        if let Ok(int) = entry.cast::<PyInt>() {
            entries.push(int.extract()?);
            continue;
        }
        let error = match group {
            SymmetryGroup::Product(product) => {
                let entry_type = type_name(&entry)?;
                // An entry past the components has no group to word the
                // error, and the prototype would ignore it unread.
                product.components().get(i).map_or_else(
                    || {
                        Error::Type(format!(
                            "ProductGroup charge entries must be int, got {entry_type}"
                        ))
                    },
                    |component| component.charge_type_error(&entry_type),
                )
            }
            SymmetryGroup::Elementary(_) => group.charge_type_error("tuple"),
        };
        return Err(error.into());
    }
    Ok(Charge::from(entries))
}

/// Convert each of `values` into a core charge of `group`.
pub(crate) fn charges_from_py(
    group: &SymmetryGroup,
    values: &Bound<'_, PyTuple>,
) -> PyResult<Vec<Charge>> {
    values
        .iter()
        .map(|value| charge_from_py(group, &value))
        .collect()
}

/// Convert a core charge into its Python form, an `int` or a tuple of them.
pub(crate) fn charge_to_py<'py>(py: Python<'py>, charge: &Charge) -> PyResult<Bound<'py, PyAny>> {
    match charge {
        Charge::Int(value) => Ok(value.into_pyobject(py)?.into_any()),
        Charge::Tuple(values) => Ok(PyTuple::new(py, values.iter())?.into_any()),
    }
}

/// Convert core charges into a Python tuple of charges.
pub(crate) fn charges_to_py<'py>(
    py: Python<'py>,
    charges: &[Charge],
) -> PyResult<Bound<'py, PyTuple>> {
    let values = charges
        .iter()
        .map(|charge| charge_to_py(py, charge))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, values)
}
