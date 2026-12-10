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

"""Type stubs for `nicole._engine`, the compiled Rust engine.

The module is built from `engine/bindings/`. Every name it exports is declared
here, and `tests/engine/bindings/` checks that the two stay in agreement.
"""

# Version of the engine, equal to the version of the `nicole` package.
__version__: str

# Version of torch the engine was compiled against, without a local segment.
TORCH_VERSION: str
