# Copyright (C) 2025-2026 Changkai Zhang.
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


"""Nicole public API surface for symmetry-aware tensor utilities.

This module is a dispatcher. It holds no tensor logic of its own: on import it
selects one engine (see `nicole.config`), then republishes that engine's
implementation of every public name under `nicole`.

- `from nicole import Tensor, contract` resolves to the active engine.
- Submodules of the active engine are reachable under their usual paths, so
  `from nicole.decomp import svd` keeps working whichever engine is active.
- `nicole.proto` always addresses the Python prototype directly, regardless of
  the selection.
- `nicole.get_engine()` reports which engine is active.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys
from importlib.metadata import version
from types import ModuleType
from typing import TYPE_CHECKING, NoReturn

from . import config

# Static analyzers cannot follow the runtime binding below, so the public names
# are spelled out for them here, against the prototype that specifies them.
if TYPE_CHECKING:
    # isort: off
    from .proto import U1Group, Z2Group, SU2Group, ProductGroup
    # isort: on

    from .proto import (
        Charge,
        Direction,
        Index,
        ReshapeMap,
        Sector,
        Tensor,
        allclose,
        capcup,
        conj,
        contract,
        decomp,
        deserialize,
        diag,
        einsum,
        filter_blocks,
        identity,
        inv,
        isometry,
        isometry_n,
        load_space,
        merge_axes,
        oplus,
        permute,
        serialize,
        split_axis,
        trace,
        transpose,
    )

__version__ = version("nicole")

# The public API. The prototype provides each of these names except
# `get_engine`, which belongs to the dispatcher itself. A name that lands in the
# prototype first is missing from the Rust engine until it is ported there.
__all__ = [
    "Charge",
    "Direction",
    "Sector",
    "Index",
    "Tensor",
    "ReshapeMap",
    "U1Group",
    "Z2Group",
    "SU2Group",
    "ProductGroup",
    "allclose",
    "contract",
    "einsum",
    "trace",
    "permute",
    "transpose",
    "conj",
    "diag",
    "inv",
    "oplus",
    "capcup",
    "decomp",
    "identity",
    "isometry",
    "isometry_n",
    "filter_blocks",
    "merge_axes",
    "split_axis",
    "load_space",
    "serialize",
    "deserialize",
    "get_engine",
]

# Names in `__all__` that the dispatcher defines instead of the engine.
_DISPATCHER_NAMES = frozenset({"get_engine"})

# Fixed for the lifetime of the process; see `nicole.config` for the rules.
_ACTIVE_ENGINE = config.resolve_engine()


def get_engine() -> str:
    """Report the engine serving the public API in this process.

    Returns
    -------
    str
        `"python"` for the prototype in `nicole.proto`, or `"rust"` for the
        compiled engine.
    """
    return _ACTIVE_ENGINE


def _load_engine(name: str) -> ModuleType:
    """Import the module implementing engine `name`, with all of its submodules."""
    engine = importlib.import_module(config.ENGINE_MODULES[name])

    # Import every submodule up front. Aliasing below works from `sys.modules`,
    # and a submodule that nothing has imported yet would otherwise be missing
    # under its public path. A compiled engine is a single module without a
    # `__path__`, and has nothing to walk.
    for info in pkgutil.walk_packages(getattr(engine, "__path__", ()), engine.__name__ + "."):
        importlib.import_module(info.name)
    return engine


def _alias_submodules(engine: ModuleType) -> None:
    """Register the submodules of `engine` under the `nicole` namespace.

    `nicole.proto.decomp` becomes importable as `nicole.decomp`, and both paths
    yield the same module object, so classes and module state are never
    duplicated.
    """
    prefix = engine.__name__ + "."
    for name, module in list(sys.modules.items()):
        if not name.startswith(prefix):
            continue
        relative = name[len(prefix) :]
        sys.modules[f"{__name__}.{relative}"] = module

        # Mirror what the import system does for a real submodule: expose direct
        # children as attributes of the package.
        if "." not in relative:
            globals()[relative] = module


def _bind_public_names(engine: ModuleType) -> None:
    """Publish the engine's implementation of every public name it provides."""
    for name in __all__:
        if name not in _DISPATCHER_NAMES and hasattr(engine, name):
            globals()[name] = getattr(engine, name)


def __getattr__(name: str) -> NoReturn:
    """Explain a failed lookup of a public name the active engine lacks.

    Python calls this only after normal attribute lookup has failed. A feature
    lands in the prototype before the Rust engine ports it, and a public name the
    engine does not provide yet ends up here.
    """
    if name in __all__:
        raise AttributeError(
            f"`{__name__}.{name}` is not available on the {_ACTIVE_ENGINE!r} engine yet; "
            f"set {config.ENGINE_ENV_VAR}={config.PYTHON_ENGINE!r} to use the Python prototype"
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# The order matters. Several public functions share a name with the submodule
# that defines them (`contract`, `decomp`, `einsum`, `identity`, `serialize`),
# and `nicole.contract` must be the function, as it has always been. Binding
# the public names last lets them take precedence over the submodule attributes,
# while `sys.modules` keeps the submodules importable by path.
_active_module = _load_engine(_ACTIVE_ENGINE)
_alias_submodules(_active_module)
_bind_public_names(_active_module)
