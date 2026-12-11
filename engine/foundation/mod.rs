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

//! The data structures of the engine and their basic operations.
//!
//! Each module mirrors a prototype module, the one of the same name unless
//! noted. The crate root re-exports them, so `nicole::typing` and
//! `nicole::foundation::typing` are the same module.
//!
//! - [`typing`]: charges, directions, and sectors.
//! - [`index`]: tensor indices, and their fusion, splitting, and union.
//! - [`bridge`]: intertwiners of SU(2) blocks, and the recoupling symbols of
//!   yuzuha; mirrors `nicole.proto.symmetry.delegate`.
//! - [`blocks`]: block keys and shapes, charge conservation, and the
//!   addition and compression of generic blocks.
//! - [`tensor`]: block-sparse tensors, their construction, arithmetic, and
//!   structural operations, with their text form from the private module
//!   `display`.

pub mod blocks;
pub mod bridge;
mod display;
pub mod index;
pub mod tensor;
pub mod typing;
