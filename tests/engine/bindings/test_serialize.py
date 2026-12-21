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


"""Tests for `nicole._engine.serialize`.

The payloads are compared against the prototype's, and loaded across the two, in
`tests/align/`. These tests cover what only the bindings decide: the module layout, the
form of the payload, the storage it shares, the group object of the restored tensor, and
the forms of the arguments accepted.
"""

import io
import sys

import pytest
import torch

from ...conftest import require_rust_engine

engine = require_rust_engine()
serialize_module = sys.modules["nicole._engine.serialize"]
serialize = engine.serialize
deserialize = engine.deserialize


def u1_tensor(dtype: torch.dtype = torch.float64):
    """A random U(1) tensor of three blocks."""
    group = engine.U1Group()
    sectors = (engine.Sector(0, 2), engine.Sector(1, 1), engine.Sector(-1, 1))
    index = engine.Index(engine.Direction.OUT, group, sectors)
    return engine.Tensor.random([index, index.flip()], dtype=dtype, seed=1, itags=["a", "b"])


def su2_tensor():
    """A random SU(2) tensor with intertwiners."""
    group = engine.SU2Group()
    index = engine.Index(engine.Direction.OUT, group, (engine.Sector(0, 1), engine.Sector(1, 2)))
    return engine.Tensor.random([index, index.flip(), index.flip()], seed=2, itags=["a", "b", "c"])


def assert_same(a, b) -> None:
    """Require two engine tensors to agree in every field, bit for bit."""
    assert a.label == b.label
    assert a.dtype == b.dtype
    assert a.itags == b.itags
    assert a.indices == b.indices
    assert list(a.data) == list(b.data)
    for key in a.data:
        assert torch.equal(a.data[key], b.data[key])
    assert (a.intw is None) == (b.intw is None)
    if a.intw is not None:
        assert list(a.intw) == list(b.intw)
        for key in a.intw:
            assert a.intw[key] == b.intw[key]


# =======================================================
#                          layout
# =======================================================

def test_module_is_importable_by_its_path():
    """The submodule is registered under its full name, with both functions exported."""
    assert serialize_module.__name__ == "nicole._engine.serialize"
    assert serialize_module.__all__ == ["serialize", "deserialize"]
    assert serialize is serialize_module.serialize
    assert deserialize is serialize_module.deserialize


def test_module_has_the_names_the_prototype_imports():
    """The names the prototype's module imports are its attributes, unexported."""
    assert serialize_module.BlockKey is engine.blocks.BlockKey
    for name in ["Index", "Tensor", "Direction", "Sector"]:
        assert getattr(serialize_module, name) is getattr(engine, name)
    for name in ["SymmetryGroup", "U1Group", "Z2Group", "SU2Group", "ProductGroup"]:
        assert getattr(serialize_module, name) is getattr(engine.symmetry, name)


# =======================================================
#                       the payload
# =======================================================

def test_payload_has_the_prototype_form():
    """The entries come in the prototype's order, of Python primitives and tensors."""
    tensor = u1_tensor()
    payload = serialize(tensor)
    assert type(payload) is dict
    assert list(payload) == ["version", "label", "dtype", "itags", "indices", "data", "intw"]
    assert payload["version"] == 1
    assert payload["label"] == "Tensor"
    assert payload["dtype"] == "float64"
    assert payload["itags"] == ("a", "b")
    assert payload["intw"] is None
    first = payload["indices"][0]
    assert list(first) == ["direction", "group", "sectors"]
    assert type(first["direction"]) is int and first["direction"] == -1
    assert first["group"] == {"type": "U1"}
    assert first["sectors"] == [
        {"charge": 0, "dim": 2},
        {"charge": 1, "dim": 1},
        {"charge": -1, "dim": 1},
    ]
    assert [list(entry) for entry in payload["data"]] == [["key", "value"]] * 3
    assert [entry["key"] for entry in payload["data"]] == list(tensor.data)


def test_payload_of_a_product_group_lists_its_components():
    """A product group is serialized as its components, in order."""
    group = engine.ProductGroup([engine.Z2Group(), engine.SU2Group()])
    index = engine.Index(engine.Direction.IN, group, (engine.Sector((0, 1), 1),))
    payload = serialize(engine.Tensor.random([index, index.flip()], seed=0, itags=["a", "b"]))
    assert payload["indices"][0]["group"] == {
        "type": "Product",
        "components": [{"type": "Z2"}, {"type": "SU2"}],
    }
    assert payload["indices"][0]["sectors"] == [{"charge": (0, 1), "dim": 1}]


def test_payload_of_a_generic_tensor_holds_its_bridges():
    """Each bridge is its edges and weights, followed by the key of its block."""
    tensor = su2_tensor()
    payload = serialize(tensor)
    assert [entry["key"] for entry in payload["intw"]] == list(tensor.intw)
    for entry in payload["intw"]:
        assert list(entry) == ["edges", "weights", "key"]
        bridge = tensor.intw[entry["key"]]
        assert entry["edges"] == engine.symmetry.delegate.serialize(bridge)["edges"]
        assert entry["weights"] is not None and torch.equal(entry["weights"], bridge.weights)


def test_payload_shares_the_storage_of_the_tensor():
    """The blocks and the weights are not copied."""
    tensor = su2_tensor()
    payload = serialize(tensor)
    for entry in payload["data"]:
        assert entry["value"].data_ptr() == tensor.data[entry["key"]].data_ptr()
    for entry in payload["intw"]:
        assert entry["weights"].data_ptr() == tensor.intw[entry["key"]].weights.data_ptr()


def test_serialize_refuses_anything_but_a_tensor():
    """Only a tensor of the engine is serialized."""
    with pytest.raises(TypeError):
        serialize({"version": 1})


# =======================================================
#                        restoring
# =======================================================

@pytest.mark.parametrize("make", [u1_tensor, su2_tensor])
def test_restored_tensor_is_the_original(make):
    """A tensor survives a round trip exactly, its label and blocks in order."""
    tensor = make()
    tensor.label = "Site"
    assert_same(deserialize(serialize(tensor)), tensor)


def test_restored_tensor_survives_torch_save_and_load():
    """The payload loads with `weights_only=True`."""
    tensor = su2_tensor()
    buffer = io.BytesIO()
    torch.save(serialize(tensor), buffer)
    buffer.seek(0)
    assert_same(deserialize(torch.load(buffer, weights_only=True)), tensor)


def test_restored_scalar_has_no_group():
    """A tensor without indices round-trips."""
    scalar = engine.Tensor.from_scalar(2.5)
    restored = deserialize(serialize(scalar))
    assert restored.indices == ()
    assert restored.item() == 2.5
    assert restored.label == "Scalar"


def test_restored_indices_share_one_group_object():
    """The tensor and its indices share the group object, as every tensor of the engine."""
    restored = deserialize(serialize(su2_tensor()))
    assert isinstance(restored.group, engine.SU2Group)
    assert all(index.group is restored.group for index in restored.indices)


def test_restored_blocks_take_the_serialized_dtype():
    """The blocks and weights are converted to the dtype the payload names."""
    payload = serialize(su2_tensor())
    payload["dtype"] = "complex64"
    restored = deserialize(payload)
    assert restored.dtype == torch.complex64
    assert all(block.dtype == torch.complex64 for block in restored.data.values())
    assert all(bridge.weights.dtype == torch.complex64 for bridge in restored.intw.values())


@pytest.mark.parametrize("device", [None, "cpu", torch.device("cpu")])
def test_device_is_a_string_or_a_torch_device(device):
    """The device defaults to the CPU."""
    payload = serialize(u1_tensor())
    restored = deserialize(payload) if device is None else deserialize(payload, device)
    assert restored.device == torch.device("cpu")


def test_payload_without_a_version_is_read_as_version_one():
    """A missing version is the first."""
    tensor = u1_tensor()
    payload = serialize(tensor)
    del payload["version"]
    assert_same(deserialize(payload), tensor)


@pytest.mark.parametrize("version, shown", [(2, "2"), ("1", "'1'"), (None, "None")])
def test_another_version_is_refused(version, shown):
    """The version is compared with the first by equality, and shown by its repr."""
    payload = serialize(u1_tensor())
    payload["version"] = version
    with pytest.raises(ValueError, match=f"^Unsupported serialization version: {shown}$"):
        deserialize(payload)


def test_unknown_dtype_is_looked_up_on_torch():
    """The dtype is an attribute of `torch`, as in the prototype."""
    payload = serialize(u1_tensor())
    payload["dtype"] = "float65"
    with pytest.raises(AttributeError, match="float65"):
        deserialize(payload)


@pytest.mark.parametrize("kind, shown", [("SO3", "'SO3'"), (3, "3")])
def test_unknown_group_type_is_refused(kind, shown):
    """A type that is neither a known group nor a product is shown by its repr."""
    payload = serialize(u1_tensor())
    payload["indices"][1]["group"] = {"type": kind}
    with pytest.raises(ValueError, match=f"^Unknown group type in serialized data: {shown}$"):
        deserialize(payload)


def test_block_that_is_not_a_tensor_is_refused():
    """A block must be a torch tensor."""
    payload = serialize(u1_tensor())
    payload["data"][0]["value"] = [[1.0]]
    with pytest.raises(TypeError, match="^Blocks must be torch tensors$"):
        deserialize(payload)


def test_key_inconsistent_with_the_indices_is_refused():
    """The restored tensor is validated as any other."""
    payload = serialize(u1_tensor())
    payload["data"][0]["key"] = (5, 5)
    with pytest.raises(KeyError, match="Charge 5 not present in index at position 0"):
        deserialize(payload)
