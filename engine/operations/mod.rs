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

//! The operations of the engine on tensors, built on the foundation.
//!
//! Each module mirrors the prototype module of the same name. The crate root
//! re-exports them, so `nicole::contract` and `nicole::operations::contract`
//! are the same module.
//!
//! - [`contract`]: contraction of two tensors, and trace of one, along pairs
//!   of their indices.
//! - [`einsum`]: Einstein summation, carried out by trace, contraction, and
//!   permutation.
//! - [`identity`]: identity and fusion tensors.
//! - [`maneuver`]: standalone tensor maneuvers: comparison, the functional
//!   forms of the structural operations, direct sums, diagonal matrices,
//!   merging axes, and inverting a bond.
//! - [`reshape`]: merging axes of a tensor into one, and splitting them
//!   back.
//! - [`serialize`]: tensors taken apart into plain values, and put back
//!   together.
//! - [`space`]: local spaces and operators of quantum many-body systems.
//!
//! The prototype's module `decomp` is split in two:
//!
//! - [`factorize`]: the bare factorizations, the singular value, QR, and
//!   eigenvalue decompositions.
//! - [`decomp`]: the decomposition in the forms an algorithm consumes,
//!   built on them.

pub mod contract;
pub mod decomp;
pub mod einsum;
pub mod factorize;
pub mod identity;
pub mod maneuver;
pub mod reshape;
pub mod serialize;
pub mod space;
