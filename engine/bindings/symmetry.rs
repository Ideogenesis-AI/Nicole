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

//! The package `nicole._engine.symmetry` and its modules `base`, `abelian`,
//! `unitary`, and `product`, laid out as in the prototype.
//!
//! The classes keep the prototype's hierarchy, so `isinstance` checks against
//! `SymmetryGroup`, `AbelianGroup`, and `UnitaryGroup` answer as they do there.
//! The base class holds the core [`SymmetryGroup`] and implements the methods
//! every group has; the branches add `fuse_unique` and `fuse_channels`, each
//! where the prototype defines it.
//!
//! The set of groups is closed. The concrete classes cannot be subclassed, and
//! the abstract ones can be subclassed but never instantiated, since the core
//! could not run a group defined in Python.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyTuple, PyType};

use super::submodule;
use super::typing::{charge_from_py, charge_to_py, charges_from_py, charges_to_py, type_name};
use crate::symmetry::{ElementaryGroup, ProductGroup, SU2Group, SymmetryGroup, U1Group, Z2Group};
use crate::typing::Charge;

/// Why the abstract classes refuse to be instantiated, directly or through a
/// subclass defined in Python.
const CLOSED_SET: &str = "the Rust engine supports only the symmetry groups U1Group, Z2Group, \
                          SU2Group, and ProductGroup; set NICOLE_ENGINE='python' to use a group \
                          of your own";

/// Create `nicole._engine.symmetry` and its modules as submodules of the
/// engine.
pub(super) fn module<'py>(engine: &Bound<'py, PyModule>) -> PyResult<Bound<'py, PyModule>> {
    let package = submodule(engine, "symmetry")?;

    let base = submodule(&package, "base")?;
    base.add_class::<PySymmetryGroup>()?;
    base.add_class::<PyAbelianGroup>()?;
    base.add_class::<PyUnitaryGroup>()?;

    let abelian = submodule(&package, "abelian")?;
    abelian.add_class::<PyU1Group>()?;
    abelian.add_class::<PyZ2Group>()?;

    let unitary = submodule(&package, "unitary")?;
    unitary.add_class::<PySU2Group>()?;

    let product = submodule(&package, "product")?;
    product.add_class::<PyProductGroup>()?;

    // The package exports what the prototype's package does, in its order.
    package.add_class::<PySymmetryGroup>()?;
    package.add_class::<PyAbelianGroup>()?;
    package.add_class::<PyUnitaryGroup>()?;
    package.add_class::<PyU1Group>()?;
    package.add_class::<PyZ2Group>()?;
    package.add_class::<PySU2Group>()?;
    package.add_class::<PyProductGroup>()?;
    Ok(package)
}

/// Abstract protocol that symmetry group implementations must satisfy.
#[pyclass(
    name = "SymmetryGroup",
    module = "nicole._engine.symmetry.base",
    subclass,
    frozen
)]
pub(crate) struct PySymmetryGroup {
    group: SymmetryGroup,
}

#[pymethods]
impl PySymmetryGroup {
    #[new]
    fn new() -> PyResult<Self> {
        Err(PyTypeError::new_err(CLOSED_SET))
    }

    /// The name of the group, such as `'U1'` or `'U1×SU2'`.
    #[getter]
    fn name(&self) -> &str {
        self.group.name()
    }

    /// The neutral charge of the group.
    #[getter]
    fn neutral<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        charge_to_py(py, &self.group.neutral())
    }

    /// Whether fusion in the group has a unique outcome.
    #[getter]
    const fn is_abelian(&self) -> bool {
        self.group.is_abelian()
    }

    /// Return the dual (contragredient) representation of a charge.
    fn dual<'py>(&self, q: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        // SU(2) returns its argument itself, whatever it is.
        if let SymmetryGroup::Elementary(ElementaryGroup::SU2(_)) = self.group {
            return Ok(q.clone());
        }
        let dual = self.group.dual(&charge_from_py(&self.group, q)?)?;
        charge_to_py(q.py(), &dual)
    }

    /// Return whether two charges are equal in the group.
    fn equal(&self, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<bool> {
        // Only Z(2) computes on its charges to compare them. Every other group
        // compares with `==`, so any two objects are comparable, as in the
        // prototype.
        if let SymmetryGroup::Elementary(ElementaryGroup::Z2(_)) = self.group {
            let a = charge_from_py(&self.group, a)?;
            let b = charge_from_py(&self.group, b)?;
            return Ok(self.group.equal(&a, &b)?);
        }
        a.eq(b)
    }

    /// Check that a charge belongs to the group, raising if it does not.
    fn validate_charge(&self, q: &Bound<'_, PyAny>) -> PyResult<()> {
        validated_charge(&self.group, q).map(drop)
    }

    /// Return the dimension of the irreducible representation labeled by a
    /// charge.
    fn irrep_dim(&self, q: &Bound<'_, PyAny>) -> PyResult<i64> {
        // An Abelian elementary group answers 1 for any label, unread.
        if let SymmetryGroup::Elementary(group) = self.group
            && group.is_abelian()
        {
            return Ok(1);
        }
        Ok(self.group.irrep_dim(&charge_from_py(&self.group, q)?)?)
    }

    fn __eq__(&self, other: &Bound<'_, Self>) -> bool {
        self.group == other.get().group
    }

    fn __hash__(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.group.hash(&mut hasher);
        hasher.finish()
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        // The prototype's elementary groups are dataclasses without fields.
        Ok(format!("{}()", slf.get_type().name()?))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> (Bound<'py, PyType>, Bound<'py, PyTuple>) {
        (slf.get_type(), PyTuple::empty(slf.py()))
    }
}

impl PySymmetryGroup {
    /// The core group behind the object.
    pub(crate) const fn core(&self) -> &SymmetryGroup {
        &self.group
    }
}

/// Base class for Abelian symmetry groups with deterministic fusion.
#[pyclass(
    name = "AbelianGroup",
    module = "nicole._engine.symmetry.base",
    extends = PySymmetryGroup,
    subclass,
    frozen
)]
pub(crate) struct PyAbelianGroup;

#[pymethods]
impl PyAbelianGroup {
    #[new]
    fn new() -> PyResult<PyClassInitializer<Self>> {
        Err(PyTypeError::new_err(CLOSED_SET))
    }

    /// Fuse charges deterministically, into their single unique outcome.
    #[pyo3(signature = (*qs))]
    fn fuse_unique<'py>(
        slf: &Bound<'py, Self>,
        qs: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        fuse_unique(&slf.as_super().get().group, qs)
    }
}

/// Base class for unitary groups with multi-channel fusion.
#[pyclass(
    name = "UnitaryGroup",
    module = "nicole._engine.symmetry.base",
    extends = PySymmetryGroup,
    subclass,
    frozen
)]
pub(crate) struct PyUnitaryGroup;

#[pymethods]
impl PyUnitaryGroup {
    #[new]
    fn new() -> PyResult<PyClassInitializer<Self>> {
        Err(PyTypeError::new_err(CLOSED_SET))
    }

    /// Fuse charges, returning every achievable total charge channel.
    #[pyo3(signature = (*qs))]
    fn fuse_channels<'py>(
        slf: &Bound<'py, Self>,
        qs: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        fuse_channels(&slf.as_super().get().group, qs)
    }
}

/// U(1) with integer-valued charges (e.g., particle number).
#[pyclass(
    name = "U1Group",
    module = "nicole._engine.symmetry.abelian",
    extends = PyAbelianGroup,
    frozen
)]
pub(crate) struct PyU1Group;

#[pymethods]
impl PyU1Group {
    #[new]
    fn new() -> PyClassInitializer<Self> {
        abelian(U1Group.into()).add_subclass(Self)
    }
}

/// Z2 with charges 0/1 (parity).
#[pyclass(
    name = "Z2Group",
    module = "nicole._engine.symmetry.abelian",
    extends = PyAbelianGroup,
    frozen
)]
pub(crate) struct PyZ2Group;

#[pymethods]
impl PyZ2Group {
    #[new]
    fn new() -> PyClassInitializer<Self> {
        abelian(Z2Group.into()).add_subclass(Self)
    }
}

/// SU(2) symmetry group with integer-valued quantum numbers, twice the spin.
#[pyclass(
    name = "SU2Group",
    module = "nicole._engine.symmetry.unitary",
    extends = PyUnitaryGroup,
    frozen
)]
pub(crate) struct PySU2Group;

#[pymethods]
impl PySU2Group {
    #[new]
    fn new() -> PyClassInitializer<Self> {
        PyClassInitializer::from(PySymmetryGroup {
            group: SU2Group.into(),
        })
        .add_subclass(PyUnitaryGroup)
        .add_subclass(Self)
    }
}

/// Product of multiple independent symmetry groups.
///
/// The components are kept as given, so `components` returns the very group
/// objects the product was built from.
#[pyclass(
    name = "ProductGroup",
    module = "nicole._engine.symmetry.product",
    extends = PySymmetryGroup,
    frozen
)]
pub(crate) struct PyProductGroup {
    components: Py<PyTuple>,
}

#[pymethods]
impl PyProductGroup {
    #[new]
    fn new(components: &Bound<'_, PyAny>) -> PyResult<PyClassInitializer<Self>> {
        let items = components.try_iter()?.collect::<PyResult<Vec<_>>>()?;
        let mut groups = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            let Ok(group) = item.cast::<PySymmetryGroup>() else {
                return Err(PyTypeError::new_err(format!(
                    "Component {i} is not a SymmetryGroup instance: {}",
                    item.get_type().repr()?
                )));
            };
            groups.push(group.get().group.clone());
        }

        let group = ProductGroup::new(groups)?;
        let components = PyTuple::new(components.py(), items)?.unbind();
        Ok(PyClassInitializer::from(PySymmetryGroup {
            group: group.into(),
        })
        .add_subclass(Self { components }))
    }

    /// The component groups, in order.
    #[getter]
    fn components(&self, py: Python<'_>) -> Py<PyTuple> {
        self.components.clone_ref(py)
    }

    /// Return the number of component groups.
    #[getter]
    fn num_components(&self, py: Python<'_>) -> usize {
        self.components.bind(py).len()
    }

    /// Access a specific component group by index.
    fn get_component<'py>(slf: &Bound<'py, Self>, i: i64) -> PyResult<Bound<'py, PyAny>> {
        // The core checks the position, with the prototype's message.
        product_of(slf)?.get_component(i)?;
        slf.get()
            .components
            .bind(slf.py())
            .get_item(usize::try_from(i)?)
    }

    /// Fuse multiple charge tuples component-wise (Abelian-only).
    #[pyo3(signature = (*qs))]
    fn fuse_unique<'py>(
        slf: &Bound<'py, Self>,
        qs: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        fuse_unique(&slf.as_super().get().group, qs)
    }

    /// Fuse multiple charge tuples, returning all achievable fusion channels.
    #[pyo3(signature = (*qs))]
    fn fuse_channels<'py>(
        slf: &Bound<'py, Self>,
        qs: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        fuse_channels(&slf.as_super().get().group, qs)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        // The prototype is a dataclass with three fields, two of them private.
        let py = slf.py();
        let product = product_of(slf)?;
        let has_unitary = if product.is_abelian() {
            "False"
        } else {
            "True"
        };
        Ok(format!(
            "ProductGroup(components={}, _has_unitary={has_unitary}, _neutral={})",
            slf.get().components.bind(py).repr()?,
            charge_to_py(py, &product.neutral())?.repr()?
        ))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> (Bound<'py, PyType>, (Py<PyTuple>,)) {
        (slf.get_type(), (slf.get().components.clone_ref(slf.py()),))
    }
}

/// A new group object of the class of the core group `group`.
pub(crate) fn group_to_py(py: Python<'_>, group: &SymmetryGroup) -> PyResult<Py<PyAny>> {
    match group {
        SymmetryGroup::Elementary(elementary) => elementary_to_py(py, *elementary),
        SymmetryGroup::Product(product) => {
            let components = product
                .components()
                .iter()
                .map(|&component| elementary_to_py(py, component))
                .collect::<PyResult<Vec<_>>>()?;
            let initializer = PyClassInitializer::from(PySymmetryGroup {
                group: group.clone(),
            })
            .add_subclass(PyProductGroup {
                components: PyTuple::new(py, components)?.unbind(),
            });
            Ok(Py::new(py, initializer)?.into_any())
        }
    }
}

/// A new group object of the class of the elementary group `group`.
fn elementary_to_py(py: Python<'_>, group: ElementaryGroup) -> PyResult<Py<PyAny>> {
    Ok(match group {
        ElementaryGroup::U1(_) => Py::new(py, PyU1Group::new())?.into_any(),
        ElementaryGroup::Z2(_) => Py::new(py, PyZ2Group::new())?.into_any(),
        ElementaryGroup::SU2(_) => Py::new(py, PySU2Group::new())?.into_any(),
    })
}

/// The initializer of an Abelian group class, up to its concrete class.
fn abelian(group: SymmetryGroup) -> PyClassInitializer<PyAbelianGroup> {
    PyClassInitializer::from(PySymmetryGroup { group }).add_subclass(PyAbelianGroup)
}

/// The core product group behind a `ProductGroup` object.
fn product_of<'a>(slf: &'a Bound<'_, PyProductGroup>) -> PyResult<&'a ProductGroup> {
    match &slf.as_super().get().group {
        SymmetryGroup::Product(product) => Ok(product),
        // The only initializer of the class stores a product, so this would be
        // a defect of the engine.
        SymmetryGroup::Elementary(_) => Err(PyRuntimeError::new_err(
            "internal error: a ProductGroup without a product group",
        )),
    }
}

/// `fuse_unique(*qs)` of the prototype, for any group that has it.
fn fuse_unique<'py>(
    group: &SymmetryGroup,
    qs: &Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyAny>> {
    let fused = group.fuse_unique(&charges_from_py(group, qs)?)?;
    charge_to_py(qs.py(), &fused)
}

/// `fuse_channels(*qs)` of the prototype, for any group that has it.
fn fuse_channels<'py>(
    group: &SymmetryGroup,
    qs: &Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyTuple>> {
    let channels = group.fuse_channels(&charges_from_py(group, qs)?)?;
    charges_to_py(qs.py(), &channels)
}

/// Validate a Python charge of `group` as the prototype's `validate_charge`
/// does, and return it as a core charge.
///
/// # Errors
///
/// The exception the prototype raises for a charge outside the group, worded
/// as it words it.
pub(crate) fn validated_charge(group: &SymmetryGroup, q: &Bound<'_, PyAny>) -> PyResult<Charge> {
    if let SymmetryGroup::Product(product) = group {
        validate_product_charge(product, q)?;
    }
    let charge = charge_from_py(group, q)?;
    group.validate_charge(&charge)?;
    Ok(charge)
}

/// `validate_charge` of the prototype's `ProductGroup`.
///
/// The prototype validates a tuple entry by entry, so an entry that is not an
/// integer is reported for its component, after the length has been checked.
/// The general conversion would report it before.
fn validate_product_charge(product: &ProductGroup, q: &Bound<'_, PyAny>) -> PyResult<()> {
    let Ok(tuple) = q.cast::<PyTuple>() else {
        return Err(product.charge_type_error(&type_name(q)?).into());
    };
    if tuple.len() != product.num_components() {
        return Err(product.length_error(tuple.len()).into());
    }
    for (i, (component, entry)) in product.components().iter().zip(tuple.iter()).enumerate() {
        let checked = match entry.cast::<PyInt>() {
            Ok(int) => component.validate_charge(int.extract()?),
            Err(_) => Err(component.charge_type_error(&type_name(&entry)?)),
        };
        checked.map_err(|error| product.invalid_component(i, &error))?;
    }
    Ok(())
}
