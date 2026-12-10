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


"""Tests for the dispatcher that selects and republishes an engine.

The dispatcher lives in `nicole/__init__.py` and `nicole/config.py`. These
tests are independent of which engine is active, except where a test names the
prototype explicitly.

Test Modules
------------
test_config.py
    Tests for the selection rules in `nicole.config`:
    - Reading and validating `NICOLE_ENGINE`
    - Probing the Rust engine, including the torch version guard
    - Explicit requests, defaults, and the fallback to the prototype

test_namespace.py
    Tests for the namespace republished under `nicole`:
    - Completeness of the public API against the prototype
    - Names the active engine does not provide yet
    - Submodule aliases and their identity with the engine's modules
    - Precedence of public functions over same-named submodules

test_process.py
    Tests that need a fresh interpreter, because the engine is fixed at first
    import:
    - Selection through the environment, end to end
    - Errors for unknown, missing, and stale engines
    - Activation of the Rust engine when the extension is built
    - Immutability of the selection after import

test_replay.py
    Tests for the session rules in `tests/conftest.py`:
    - Activation of the engine named by `--engine`
    - Which prototype directories are collected on the Rust engine
    - Which prototype tests are skipped there
    - The guard for suites that need the compiled extension

Key Concepts Tested
-------------------
- One engine per process, chosen at first import
- Explicit requests fail loudly; defaults fall back with a warning
- One module object behind every pair of public and engine paths
"""
