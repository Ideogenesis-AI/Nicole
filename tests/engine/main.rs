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

//! Integration tests of the Nicole engine.
//!
//! These tests see the crate as a dependent does, through its public API only,
//! and check mathematical properties of what it computes. Unit tests of a
//! single function, error branches, and anything that needs a private item
//! live inline, in the `#[cfg(test)]` module of the source file they cover.
//!
//! Cargo builds this file as the single `engine` test target. The tree mirrors
//! the source: the tests of `engine/foo/bar.rs` live in `foo/test_bar.rs`,
//! registered in `foo/mod.rs`, and those of a top-level source file sit next to
//! this one. Run the suite with `cargo test --features test-utils`.

// The bans in Cargo.toml protect library paths. Clippy lifts them inside
// `#[test]` functions on its own, but not in the helpers those functions
// share, and every line of this target is test code.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod foundation;
mod operations;
mod symmetry;
mod test_build;
