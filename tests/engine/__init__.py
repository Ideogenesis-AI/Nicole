# Copyright (C) 2026 Changkai Zhang.
#
# This file is part of Nicole library.
#
# Nicole is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published
# by the Free Software Foundation, either version 3 of the License,
# or (at your option) any later version.
#
# Nicole is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Nicole. If not, see <https://www.gnu.org/licenses/>.


"""Test suite for the Rust engine, in its own terms.

Test Organization
-----------------
main.rs, test_*.rs
    The integration tests of the crate, built by Cargo as the `engine` test
    target. They use the public Rust API only and check mathematical properties
    of what the engine computes. pytest does not collect them.

bindings/
    pytest modules for the PyO3 layer in `engine/bindings/` alone: what the
    extension module exports, how arguments convert, and which exceptions the
    engine's errors become.

Unit tests of a single Rust function, its error branches, and anything that
needs a private item live inline, in the `#[cfg(test)]` module of the source
file under `engine/`. Whether the engine agrees with the prototype is the
subject of `tests/align/`, not of this suite.

Running Tests
-------------
Rust unit and integration tests:
    $ cargo test --features test-utils

Bindings tests, which need the compiled extension (`maturin develop`):
    $ pytest tests/engine/
"""
