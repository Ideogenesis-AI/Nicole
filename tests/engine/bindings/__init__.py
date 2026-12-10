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


"""Tests for the PyO3 layer of the Rust engine.

These modules import `nicole._engine` directly, whichever engine serves the
public API in the session, and cover the conversion layer alone: exported
names, argument conversion, and exception mapping. They are skipped when the
extension is not built or does not match the installed torch.

Test Modules
------------
test_module.py
    Tests for the extension module itself:
    - Its identity as a compiled module inside the package
    - The version constants the dispatcher relies on
    - Agreement between its exports and the type stubs

test_typing.py
    Tests for `nicole._engine.typing`:
    - `Charge` as the alias of the prototype
    - `Direction` as an `IntEnum`, its members, and their text forms
    - `Sector` as a frozen value: fields, equality, hash, pickling, and patterns

test_symmetry.py
    Tests for `nicole._engine.symmetry` and its modules:
    - The module layout and the class hierarchy of the prototype
    - The closed set of groups: abstract and final classes
    - Equality, hash, text form, pickling, and copies of groups
    - Conversion of charges, and the exceptions of malformed or oversized ones
"""
