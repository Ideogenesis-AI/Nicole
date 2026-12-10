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
//! Each module mirrors the prototype module of the same name. The crate root
//! re-exports them, so `nicole::typing` and `nicole::foundation::typing`
//! are the same module.
//!
//! - [`typing`]: charges, directions, and sectors.
//! - [`index`]: tensor indices, and their fusion, splitting, and union.

pub mod index;
pub mod typing;
