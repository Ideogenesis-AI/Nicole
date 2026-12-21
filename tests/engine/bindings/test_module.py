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


"""Tests for the `nicole._engine` extension module itself."""

import ast
import importlib.machinery
from importlib.metadata import version
from pathlib import Path

import torch

import nicole
from nicole import config

from ...conftest import require_rust_engine

engine = require_rust_engine()

# The type stubs shipped next to the extension.
STUB_FILE = Path(nicole.__file__).with_name("_engine.pyi")


def stub_names() -> set:
    """Collect the public names the type stubs declare at module level.

    A name with a leading underscore exists only in the stubs, as typeshed allows, and is
    left out.
    """
    names = set()
    for node in ast.parse(STUB_FILE.read_text()).body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
    return {name for name in names if not name.startswith("_") or name.startswith("__")}


# =======================================================
#                         identity
# =======================================================

def test_module_is_registered_under_the_engine_path():
    """The extension is the module `nicole.config` names for the Rust engine."""
    assert engine.__name__ == config.ENGINE_MODULES[config.RUST_ENGINE]


def test_module_is_a_compiled_extension():
    """The module is loaded from a binary, not from Python source."""
    suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
    assert engine.__file__.endswith(suffixes)


def test_module_is_installed_inside_the_package():
    """The binary sits next to the dispatcher, where its relative rpath expects it."""
    assert Path(engine.__file__).parent == Path(nicole.__file__).parent


def test_module_docstring_points_at_the_dispatcher():
    """The docstring tells a reader to import `nicole` instead."""
    assert engine.__doc__ is not None
    assert "Rust engine of Nicole" in engine.__doc__
    assert "Import `nicole`" in engine.__doc__


# =======================================================
#                    version constants
# =======================================================

def test_version_is_the_package_version():
    """The engine and the Python package are released as one."""
    assert engine.__version__ == version("nicole")
    assert engine.__version__ == nicole.__version__


def test_torch_version_is_a_plain_string_without_a_local_segment():
    """The recorded torch version is a public version, such as `2.15.0`."""
    assert type(engine.TORCH_VERSION) is str
    assert engine.TORCH_VERSION == config.public_version(engine.TORCH_VERSION)
    assert all(part.isdigit() for part in engine.TORCH_VERSION.split("."))


def test_torch_version_matches_the_installed_torch():
    """A usable engine was built against the torch it now runs on."""
    assert engine.TORCH_VERSION == config.public_version(torch.__version__)
    assert config.torch_mismatch(engine.TORCH_VERSION, torch.__version__) is None


# =======================================================
#              agreement with the type stubs
# =======================================================

def test_stub_file_ships_with_the_package():
    """The stubs and the typing marker are installed next to the dispatcher."""
    assert STUB_FILE.is_file()
    assert STUB_FILE.with_name("py.typed").is_file()


def test_exports_match_the_type_stubs():
    """Every exported name is declared in the stubs, and nothing else is."""
    assert set(engine.__all__) == stub_names()


def test_every_export_is_an_attribute():
    """`__all__` lists only names the module really has."""
    for name in engine.__all__:
        assert hasattr(engine, name), name


def test_stub_classes_declare_only_real_members():
    """Every member a stub class declares, inherited ones included, exists at runtime."""
    classes = {
        node.name: node
        for node in ast.parse(STUB_FILE.read_text()).body
        if isinstance(node, ast.ClassDef)
    }

    def declared(node: ast.ClassDef) -> set:
        members = {
            item.name
            for item in node.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for item in node.body:
            if isinstance(item, (ast.Assign, ast.AnnAssign)):
                targets = item.targets if isinstance(item, ast.Assign) else [item.target]
                members |= {t.id for t in targets if isinstance(t, ast.Name)}
        for parent in node.bases:
            if isinstance(parent, ast.Name) and parent.id in classes:
                members |= declared(classes[parent.id])
        return members

    for name, node in classes.items():
        if name.startswith("_"):
            continue
        for member in declared(node):
            assert hasattr(getattr(engine, name), member), f"{name}.{member}"
