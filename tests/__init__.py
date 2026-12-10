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


"""Test suites for the Nicole library, one directory per subject under test.

Test Organization
-----------------
proto/
    Behavioral tests of the public API, written against the Python prototype.
    They specify what the library does. Tests that reach into prototype
    internals carry the `proto_only` marker; the remainder can be replayed on
    the Rust engine.

engine/
    Tests of the Rust engine in its own terms. The Rust integration tests
    (`main.rs`, `test_*.rs`) are a Cargo target and check mathematical
    properties through the public Rust API; `bindings/` holds pytest modules
    for the PyO3 layer alone.

align/
    Differential tests: the same computation on the prototype and on the Rust
    engine, required to agree bit for bit.

dispatch/
    Tests of the dispatcher in `nicole/__init__.py` and `nicole/config.py`:
    engine selection, the torch guard, fallback, and the republished namespace.

Root level:
    - conftest.py: the `--engine` option, the engine replay rules, and the
      guard for suites that need the compiled extension

Running Tests
-------------
Execute all tests on the default engine:
    $ pytest

Run one suite:
    $ pytest tests/proto/
    $ pytest tests/dispatch/
    $ pytest tests/align/
    $ pytest tests/engine/

Run the Rust unit and integration tests:
    $ cargo test --features test-utils

Select the engine for the run:
    $ pytest --engine python
    $ pytest --engine rust

The engine is fixed for the lifetime of a process, so one run exercises one
engine. Under `--engine rust`, tests marked `proto_only` are skipped, and every
directory of `proto/` that the engine does not cover yet is left uncollected.
`align/` and `engine/bindings/` need the compiled extension, built with
`maturin develop`, and are skipped without it.
"""
