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

//! # Nicole
//!
//! A symmetry-aware tensor library.
//!
//! This crate serves two kinds of users:
//!
//! - **Rust code** depends on it as an ordinary library and calls the API
//!   documented here. Nothing in the core involves Python.
//! - **Python code** reaches it through the `nicole` package, where it is the
//!   *engine*: compiled with the `python` feature into the extension module
//!   `nicole._engine`, it serves the Python API of Nicole.
//!
//! Nicole carries two implementations of that API. The *prototype* is pure
//! Python, in the `nicole.proto` package: new features land there first, and
//! its behavior is the specification. This crate reproduces the prototype
//! exactly, block for block and bit for bit, so an algorithm written against
//! either gives the same numbers.
//!
//! ## Layout
//!
//! Each module mirrors the prototype module of the same name, and carries the
//! prototype's names for types and functions, so the two read side by side.
//!
//! - [`error`]: the error type shared by every fallible operation.
//! - [`symmetry`]: the symmetry groups and their fusion rules.
//! - [`foundation`]: the data structures of the engine and their basic
//!   operations, in modules re-exported at the crate root:
//!   - [`typing`]: charges, directions, sectors, axes, scalars, and dtypes.
//!   - [`index`]: tensor indices, and their fusion, splitting, and union.
//!   - [`bridge`]: intertwiners of SU(2) blocks, and the recoupling symbols
//!     of the `yuzuha` crate.
//!   - [`blocks`]: block keys and shapes, charge conservation, and the
//!     addition and compression of generic blocks.
//!   - [`tensor`]: block-sparse tensors and their operations.
//! - [`operations`]: the operations on tensors built on the foundation, in
//!   modules re-exported at the crate root:
//!   - [`contract`]: contraction of two tensors, and trace of one.
//!   - [`einsum`]: Einstein summation over tensors.
//!   - [`identity`]: identity and fusion tensors.
//!   - [`maneuver`]: comparison, the functional forms of the structural
//!     operations, direct sums, diagonal matrices, merging axes, and
//!     inverting a bond.
//!   - [`reshape`]: merging axes of a tensor into one, and splitting them
//!     back.
//!   - [`serialize`]: tensors taken apart into plain values, and put back
//!     together.
//!   - [`space`]: local spaces and operators of quantum many-body systems.
//!   - [`factorize`]: the singular value, QR, and eigenvalue decompositions.
//!   - [`decomp`]: the decomposition in the forms an algorithm consumes.
//!     With [`factorize`], it makes up the prototype's module `decomp`.
//!
//! The PyO3 layer lives in `engine/bindings/` and compiles only under the
//! `python` feature. The core of the crate never depends on Python, so
//! `cargo test` runs without an interpreter.
//!
//! ## Dense numerics
//!
//! Dense blocks are libtorch tensors, handled through the `tch` crate. As a
//! Python extension, the crate links the libtorch of the installed `torch`
//! package, so a tensor crosses between Python and Rust without a copy, and
//! both sides run the same kernels. A build is therefore tied to one version
//! of libtorch, recorded in [`TORCH_VERSION`].
//!
//! ## Using the crate from Rust
//!
//! Add `nicole` as a dependency and leave the `python` feature off. Two things
//! are the business of the dependent crate, because Cargo applies neither the
//! configuration nor the linker arguments of a dependency to its dependents:
//!
//! - **Finding libtorch at build time.** The `tch` crate needs libtorch of
//!   exactly the version it was written for. Point it at one with the
//!   `LIBTORCH` environment variable, or set `LIBTORCH_USE_PYTORCH=1` to use
//!   the `torch` package of the `python3` on `PATH`.
//! - **Finding libtorch at run time.** Binaries of the dependent crate need
//!   the libtorch library directory on the loader path, or an rpath emitted
//!   from their own build script.
//!
//! A Rust algorithm that is itself packaged as a Python extension links its
//! own copy of this crate. Its Nicole values are then distinct from those of
//! `nicole._engine`, and only dense libtorch tensors can pass between the two
//! extensions, through Python.

pub mod error;
pub mod foundation;
pub mod operations;
pub mod symmetry;

pub use foundation::{blocks, bridge, index, tensor, typing};
pub use operations::{
    contract, decomp, einsum, factorize, identity, maneuver, reshape, serialize, space,
};

#[cfg(feature = "python")]
mod bindings;

pub use error::{Error, Result};

/// Version of the engine, equal to the version of the `nicole` Python package.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Version of libtorch this build links against, without a local segment.
///
/// A build against `2.15.0+cu129` reports `2.15.0`. The dispatcher activates
/// the engine only when the installed `torch` reports the same version. The
/// documentation build reports the release this crate is written against.
pub const TORCH_VERSION: &str = env!("NICOLE_TORCH_VERSION");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn torch_version_has_no_local_segment() {
        assert!(!TORCH_VERSION.contains('+'), "{TORCH_VERSION}");
        assert_eq!(TORCH_VERSION, TORCH_VERSION.trim());
    }
}
