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
//! The extension reproduces the layout of the prototype package: its top level
//! exports the public names the engine provides so far, and the submodules
//! `typing`, `symmetry`, with the modules of the latter, `index`, `blocks`,
//! `tensor`, `contract`, `maneuver`, `reshape`, `decomp`, `einsum`,
//! `identity`, `space`, and `serialize` sit at the paths of their prototype
//! counterparts. The dispatcher aliases them under `nicole`. As in the
//! prototype, the top-level `contract`, `decomp`, `einsum`, `identity`, and
//! `serialize` are the functions, not the modules of the same names.
//! Two more names serve the dispatcher, to decide whether the engine may be
//! activated:
//!
//! - `__version__`: the version of the engine, from [`crate::VERSION`].
//! - `TORCH_VERSION`: the libtorch version the engine was built against, from
//!   [`crate::TORCH_VERSION`].

mod blocks;
mod bridge;
mod contract;
mod decomp;
mod einsum;
mod error;
mod identity;
mod index;
mod maneuver;
mod reshape;
mod serialize;
mod space;
mod symmetry;
mod tensor;
mod torch;
mod typing;

use pyo3::prelude::*;

/// Rust engine of Nicole.
///
/// Import `nicole` instead of this module: the dispatcher there selects the
/// engine and republishes its public names.
#[pymodule(name = "_engine")]
fn engine_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", crate::VERSION)?;
    module.add("TORCH_VERSION", crate::TORCH_VERSION)?;

    let typing = typing::module(module)?;
    let symmetry = symmetry::module(module)?;
    let index = index::module(module, &typing)?;
    let delegate = bridge::module(&symmetry, &typing)?;
    blocks::module(module, &typing, &delegate)?;
    let tensor = tensor::module(module, &typing, &index)?;
    let contract = contract::module(module)?;
    let maneuver = maneuver::module(module)?;
    let reshape = reshape::module(module)?;
    let decomp = decomp::module(module)?;
    let einsum = einsum::module(module)?;
    let identity = identity::module(module)?;
    let space = space::module(module)?;
    let serialize = serialize::module(module)?;

    // The public names of the prototype's top level, in its order, as far as
    // they are ported.
    for name in ["Charge", "Direction", "Sector"] {
        module.add(name, typing.getattr(name)?)?;
    }
    module.add("Index", index.getattr("Index")?)?;
    module.add("Tensor", tensor.getattr("Tensor")?)?;
    module.add("ReshapeMap", reshape.getattr("ReshapeMap")?)?;
    for name in ["U1Group", "Z2Group", "SU2Group", "ProductGroup"] {
        module.add(name, symmetry.getattr(name)?)?;
    }
    module.add("allclose", maneuver.getattr("allclose")?)?;
    module.add("contract", contract.getattr("contract")?)?;
    module.add("einsum", einsum.getattr("einsum")?)?;
    module.add("trace", contract.getattr("trace")?)?;
    for name in [
        "permute",
        "transpose",
        "conj",
        "diag",
        "inv",
        "oplus",
        "capcup",
    ] {
        module.add(name, maneuver.getattr(name)?)?;
    }
    module.add("decomp", decomp.getattr("decomp")?)?;
    for name in ["identity", "isometry", "isometry_n"] {
        module.add(name, identity.getattr(name)?)?;
    }
    module.add("filter_blocks", maneuver.getattr("filter_blocks")?)?;
    for name in ["merge_axes", "split_axis"] {
        module.add(name, reshape.getattr(name)?)?;
    }
    module.add("load_space", space.getattr("load_space")?)?;
    for name in ["serialize", "deserialize"] {
        module.add(name, serialize.getattr(name)?)?;
    }
    Ok(())
}

/// Create the module `name` inside `parent`, importable by its full path.
///
/// A compiled extension is a single module, so its submodules exist only as
/// objects. Registering one in `sys.modules` is what lets `import` and
/// `pickle` find it, and what the dispatcher reads to alias it.
fn submodule<'py>(parent: &Bound<'py, PyModule>, name: &str) -> PyResult<Bound<'py, PyModule>> {
    let py = parent.py();
    let path = format!("{}.{name}", parent.name()?);
    let module = PyModule::new(py, &path)?;
    // An attribute of the parent, kept out of its `__all__`, as a submodule is
    // in Python.
    parent.setattr(name, &module)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item(&path, &module)?;
    Ok(module)
}
