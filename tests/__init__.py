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

dispatch/
    Tests of the dispatcher in `nicole/__init__.py` and `nicole/config.py`:
    engine selection, fallback, and the republished namespace.

Root level:
    - conftest.py: the `--engine` option and the engine replay rules

Running Tests
-------------
Execute all tests on the default engine:
    $ pytest

Run one suite:
    $ pytest tests/proto/
    $ pytest tests/dispatch/

Select the engine for the run:
    $ pytest --engine python
    $ pytest --engine rust

The engine is fixed for the lifetime of a process, so one run exercises one
engine. Under `--engine rust`, tests marked `proto_only` are skipped, together
with every directory of `proto/` that the engine does not cover yet.
"""
