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


"""Alignment suite: the Rust engine against the Python prototype, bit for bit.

Each test builds the same inputs in both implementations, runs the same
operation, and requires identical output: the same block keys in the same
order, and dense data equal bit for bit, with no tolerance. This suite is the
acceptance criterion for the engine reproducing the prototype exactly.

The tests address `nicole.proto` and `nicole._engine` directly, so they run the
same way whichever engine serves the public API in the session. They are
skipped when the extension is not built or does not match the installed torch.

Test Modules
------------
harness.py
    Shared machinery, not a test module:
    - `PROTOTYPE` and `ENGINE`, the two implementations
    - `on_both`, to run one recipe against each
    - `assert_bitwise_equal`, to compare dense tensors
    - `assert_same_outcome`, to compare plain values or exceptions, with
      `outcome_of` and `Raised` behind it
    - `assert_refused_alike`, to compare refusals of values of the wrong form

strategies.py
    Hypothesis strategies shared by the test modules, not a test module:
    - Specs of groups and their charges, valid, lattice, and foreign
    - Specs of indices, with `build` and `build_index` to make either
      implementation's objects from a spec

test_harness.py
    Tests for the harness itself, since every alignment verdict rests on it:
    - Order and isolation of the two runs
    - Differences `torch.equal` overlooks: signed zeros and NaN payloads
    - The report of the first differing element
    - Outcomes: values against exceptions, and messages optionally ignored
    - Refusals: the classes the engine may raise, and rejected examples

test_typing.py
    `Charge`, `Direction`, and `Sector`: construction, text forms, hash, and
    equality.

test_symmetry.py
    The symmetry groups, with charges drawn by Hypothesis:
    - Construction of products, accepted or refused for the same reason
    - Every method on valid charges, and on integer charges a group rejects
    - Refusal of values that are not integers, where the prototype fails

test_index.py
    `Index`, with sectors drawn by Hypothesis:
    - Construction, accepted or refused for the same reason
    - `flip`, `dual`, the text forms, and equality
    - `combine_indices`, `split_index`, and `union_indices`, on indices of one
      group or two

Running Tests
-------------
    $ pytest tests/align/
"""
