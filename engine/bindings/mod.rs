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

//! PyO3 layer of the Nicole engine: the `nicole._engine` extension module.
//!
//! This is the only part of the crate that knows about Python. It converts
//! arguments, calls into the core, and maps [`crate::Error`] to the exception
//! types of the prototype. No tensor logic lives here.
//!
//! The module currently exports only what the dispatcher needs to decide
//! whether the engine may be activated:
//!
//! - `__version__`: the version of the engine, from [`crate::VERSION`].
//! - `TORCH_VERSION`: the libtorch version the engine was built against, from
//!   [`crate::TORCH_VERSION`].
//!
//! Public names of the Nicole API are added here as their modules are ported.

use pyo3::prelude::*;

/// Rust engine of Nicole.
///
/// Import `nicole` instead of this module: the dispatcher there selects the
/// engine and republishes its public names.
#[pymodule(name = "_engine")]
fn engine_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", crate::VERSION)?;
    module.add("TORCH_VERSION", crate::TORCH_VERSION)?;
    Ok(())
}
