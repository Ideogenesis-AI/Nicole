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


"""Tests for `nicole._engine.symmetry.delegate`: `Bridge` and the relays to yuzuha.

What the bridges compute is compared against the prototype in `tests/align/`. These tests
cover what only the bindings decide: the module layout, the objects a bridge keeps, the
object protocols, and the conversion of arguments.
"""

import sys

import pytest
import torch
import yuzuha

from ...conftest import require_rust_engine

engine = require_rust_engine()
delegate = engine.symmetry.delegate
Bridge = delegate.Bridge
Direction = engine.Direction
SU2Group = engine.SU2Group


def doublet_pair():
    """A bridge of an incoming and an outgoing spin-1/2 edge."""
    return Bridge.from_block(SU2Group(), (1, 1), [Direction.IN, Direction.OUT])


# =======================================================
#                          module
# =======================================================

def test_module_is_importable_by_its_path():
    """The submodule is registered in `sys.modules` under its full name."""
    assert sys.modules["nicole._engine.symmetry.delegate"] is delegate
    assert delegate.__name__ == "nicole._engine.symmetry.delegate"


def test_module_exports_the_class_and_the_functions():
    """`delegate` exports what the prototype's module defines."""
    assert delegate.__all__ == [
        "Bridge",
        "canonical_bridge",
        "serialize",
        "deserialize",
        "fs_phase",
        "compute_xsymbol",
        "compute_rsymbol",
    ]


def test_module_has_the_names_the_prototype_imports():
    """The types the prototype's module imports are its attributes, unexported."""
    assert delegate.Charge is engine.Charge
    assert delegate.Direction is engine.Direction
    assert delegate.SymmetryGroup is engine.symmetry.SymmetryGroup
    assert delegate.ProductGroup is engine.ProductGroup
    assert delegate.SU2Group is engine.SU2Group


def test_bridge_is_not_a_top_level_name():
    """The top level of the engine exports no bridge, as that of the prototype."""
    assert "Bridge" not in engine.__all__


def test_bridge_is_a_class_of_the_module():
    """The class reports the module that defines it, and its signature."""
    assert Bridge.__module__ == "nicole._engine.symmetry.delegate"
    assert Bridge.__text_signature__ == "(cgspec, weights)"
    assert delegate.deserialize.__text_signature__ == "(d, device='cpu', dtype=None)"


# =======================================================
#                       construction
# =======================================================

def test_bridge_keeps_the_objects_it_is_built_from():
    """The specification and the weights are the objects given, not copies."""
    cgspec = doublet_pair().cgspec
    weights = torch.ones(2, 1, dtype=torch.float64)
    bridge = Bridge(cgspec, weights)
    assert bridge.cgspec is cgspec
    assert bridge.weights is weights


def test_bridge_specification_is_a_yuzuha_object():
    """A bridge built by the engine exposes a `yuzuha.CGSpec`, the same object each time."""
    bridge = doublet_pair()
    assert isinstance(bridge.cgspec, yuzuha.CGSpec)
    assert bridge.cgspec is bridge.cgspec
    assert bridge.cgspec.get_spins() == [1, 1]
    assert bridge.cgspec.get_directions() == [1, -1]


def test_bridge_rejects_a_specification_not_of_yuzuha():
    """The specification is a `yuzuha.CGSpec`."""
    with pytest.raises(TypeError, match="cgspec must be a yuzuha.CGSpec, got int"):
        Bridge(1, torch.ones(1, 1))


def test_bridge_rejects_weights_that_are_not_a_tensor():
    """The weights are a torch tensor."""
    with pytest.raises(TypeError, match="weights must be a torch.Tensor, got <class 'list'>"):
        Bridge(doublet_pair().cgspec, [[1.0]])


def test_bridge_rejects_weights_of_the_wrong_shape():
    """The weights are a matrix of one column per outer-multiplicity state."""
    with pytest.raises(ValueError, match="weights must be a 2D tensor"):
        Bridge(doublet_pair().cgspec, torch.ones(1))


def test_from_block_takes_directions_by_value_and_a_device_string():
    """Directions may be given by their values, and the device by its name."""
    bridge = Bridge.from_block(SU2Group(), (1, 1), [-1, 1], dtype=torch.float32, device="cpu")
    assert bridge.weights.dtype == torch.float32
    assert bridge.device == torch.device("cpu")


def test_from_block_rejects_weights_that_are_not_a_tensor():
    """Given weights are a torch tensor."""
    with pytest.raises(TypeError, match="weights must be a torch.Tensor"):
        Bridge.from_block(SU2Group(), (1, 1), [-1, 1], weights=[[1.0]])


def test_from_block_rejects_an_abelian_group():
    """Only SU(2) and products with SU(2) carry spins."""
    with pytest.raises(TypeError, match="requires SU2Group or ProductGroup with SU2Group"):
        Bridge.from_block(engine.U1Group(), (0,), [Direction.IN])


def test_bridge_is_frozen():
    """Fields cannot be reassigned."""
    bridge = doublet_pair()
    with pytest.raises(AttributeError):
        bridge.weights = torch.ones(1, 1)


# =======================================================
#                         methods
# =======================================================

def test_to_returns_the_bridge_itself_where_nothing_changes():
    """A conversion to the current device and dtype is the bridge itself."""
    bridge = doublet_pair()
    assert bridge.to() is bridge
    assert bridge.to("cpu", torch.float64) is bridge
    assert bridge.to(dtype=torch.float32) is not bridge


def test_to_rejects_a_device_the_engine_cannot_place_a_tensor_on():
    """A device torch knows but the engine does not is a `ValueError`."""
    with pytest.raises(ValueError, match="does not support the device"):
        doublet_pair().to("meta")


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without CUDA")
def test_to_reports_a_missing_cuda_device_as_a_runtime_error():
    """A CUDA device without an ordinal is the first one, which libtorch reports absent."""
    with pytest.raises(RuntimeError, match="CUDA"):
        doublet_pair().to("cuda")


def test_to_rejects_a_dtype_that_is_not_a_torch_dtype():
    """The dtype is a `torch.dtype`, not its name."""
    with pytest.raises(TypeError, match="dtype must be a torch.dtype, got str"):
        doublet_pair().to(dtype="float64")


def test_derived_bridges_share_the_specification():
    """A clone or a conversion shares the specification object of its source, whichever
    of the two builds it first."""
    bridge = doublet_pair()
    clone = bridge.clone()
    assert clone.cgspec is bridge.cgspec
    assert bridge.cgspec is bridge.to(dtype=torch.float32).cgspec
    assert clone.weights is not bridge.weights


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        (lambda b: b.insert_edge(3, Direction.IN), "cannot insert an edge at position 3"),
        (lambda b: b.remove_edge(2), "cannot remove the edge at position 2"),
    ],
)
def test_edges_out_of_range_are_an_index_error(operation, message):
    """Positions past the edges of the bridge are refused."""
    with pytest.raises(IndexError, match=message):
        operation(doublet_pair())


# =======================================================
#                     object protocols
# =======================================================

def test_bridge_equality_follows_the_fields():
    """Bridges of equal specifications and weights are equal."""
    assert doublet_pair() == doublet_pair()
    assert doublet_pair() == doublet_pair().clone()
    assert doublet_pair() != Bridge(doublet_pair().cgspec, torch.full((1, 1), 2.0))
    assert doublet_pair().__eq__("bridge") is NotImplemented


def test_bridge_hash_is_that_of_its_fields():
    """The hash is that of `(cgspec, weights)`, as the prototype's dataclass computes it."""
    bridge = doublet_pair()
    assert hash(bridge) == hash((bridge.cgspec, bridge.weights))


def test_bridge_supports_pattern_matching():
    """`match` destructures a bridge into its fields."""
    match doublet_pair():
        case Bridge(cgspec, weights):
            assert isinstance(cgspec, yuzuha.CGSpec)
            assert weights.shape == (1, 1)
        case _:
            pytest.fail("the pattern did not match")


# =======================================================
#                        functions
# =======================================================

def test_canonical_bridge_is_memoized_by_lru_cache():
    """The cache is that of `functools.lru_cache`, and serves the identical object."""
    canonical = delegate.canonical_bridge
    canonical.cache_clear()
    args = (doublet_pair().cgspec, 1.0, 1, torch.float64, torch.device("cpu"))
    assert canonical(*args) is canonical(*args)
    assert canonical.cache_info().hits == 1
    assert canonical.cache_info().maxsize == 1024


def test_serialize_gives_plain_edges_and_the_weights():
    """The edges are pairs of a doubled spin and a direction value."""
    bridge = doublet_pair()
    serialized = delegate.serialize(bridge)
    assert serialized["edges"] == ((1, 1), (1, -1))
    assert serialized["weights"] is bridge.weights


def test_deserialize_places_the_weights_on_the_device_in_the_dtype():
    """The device and the dtype are applied to the restored weights."""
    serialized = delegate.serialize(doublet_pair())
    restored = delegate.deserialize(serialized, device=torch.device("cpu"), dtype=torch.float32)
    assert restored.weights.dtype == torch.float32
    assert restored.device == torch.device("cpu")


def test_deserialize_rejects_weights_that_are_not_a_tensor():
    """The serialized weights are a torch tensor."""
    serialized = {"edges": ((1, 1), (1, -1)), "weights": [[1.0]]}
    with pytest.raises(TypeError, match="weights must be a torch.Tensor"):
        delegate.deserialize(serialized)


def test_deserialize_rejects_an_invalid_direction():
    """A direction of a serialized edge is `+1` or `-1`."""
    serialized = {"edges": ((1, 2), (1, -1)), "weights": torch.ones(1, 1)}
    with pytest.raises(ValueError, match="2 is not a valid Direction"):
        delegate.deserialize(serialized)


def test_fs_phase_reads_the_charge_in_its_group():
    """A charge of the wrong form is a `TypeError`."""
    assert delegate.fs_phase(SU2Group(), 1) == -1.0
    assert delegate.fs_phase(engine.U1Group(), 7) == 1.0
    with pytest.raises(TypeError):
        delegate.fs_phase(SU2Group(), "x")
    with pytest.raises(TypeError, match="group must be a symmetry group of the engine"):
        delegate.fs_phase("SU2", 1)
