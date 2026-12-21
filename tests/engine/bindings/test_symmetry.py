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


"""Tests for `nicole._engine.symmetry`: the symmetry groups as Python objects.

What the groups compute is compared against the prototype in `tests/align/`. These
tests cover what only the bindings decide: the module layout, the class hierarchy, the
object protocols, and the conversion of arguments.
"""

import copy
import pickle
import sys

import pytest

from ...conftest import require_rust_engine

engine = require_rust_engine()
symmetry = engine.symmetry
base = symmetry.base
U1Group = engine.U1Group
Z2Group = engine.Z2Group
SU2Group = engine.SU2Group
ProductGroup = engine.ProductGroup

# Every concrete group class, with the module that defines it.
CONCRETE = [
    (U1Group, "abelian"),
    (Z2Group, "abelian"),
    (SU2Group, "unitary"),
    (ProductGroup, "product"),
]


def sample_groups() -> list:
    """One instance of each kind of group, products included."""
    return [
        U1Group(),
        Z2Group(),
        SU2Group(),
        ProductGroup([U1Group(), Z2Group()]),
        ProductGroup([U1Group(), SU2Group()]),
    ]


# =======================================================
#                         modules
# =======================================================

@pytest.mark.parametrize(
    "name",
    ["symmetry", "symmetry.base", "symmetry.abelian", "symmetry.unitary", "symmetry.product"],
)
def test_modules_are_importable_by_their_paths(name):
    """Each module is registered in `sys.modules` and reachable as an attribute."""
    module = engine
    for part in name.split("."):
        module = getattr(module, part)
    assert sys.modules[f"nicole._engine.{name}"] is module
    assert module.__name__ == f"nicole._engine.{name}"


def test_package_exports_follow_the_prototype():
    """`symmetry` exports the names of the prototype's package, in the same order."""
    assert symmetry.__all__ == [
        "SymmetryGroup",
        "AbelianGroup",
        "UnitaryGroup",
        "U1Group",
        "Z2Group",
        "SU2Group",
        "ProductGroup",
    ]


@pytest.mark.parametrize("cls, module", CONCRETE)
def test_classes_live_in_the_modules_of_the_prototype(cls, module):
    """A class reports the module of its prototype counterpart, under the engine."""
    assert cls.__module__ == f"nicole._engine.symmetry.{module}"
    assert getattr(getattr(symmetry, module), cls.__name__) is cls
    assert getattr(symmetry, cls.__name__) is cls


def test_abstract_classes_live_in_base():
    """The abstract classes are defined in `symmetry.base`."""
    for cls in (base.SymmetryGroup, base.AbelianGroup, base.UnitaryGroup):
        assert cls.__module__ == "nicole._engine.symmetry.base"
        assert getattr(symmetry, cls.__name__) is cls


# =======================================================
#                        hierarchy
# =======================================================

def test_hierarchy_follows_the_prototype():
    """Abelian groups, unitary groups, and products are symmetry groups of their kind."""
    assert issubclass(base.AbelianGroup, base.SymmetryGroup)
    assert issubclass(base.UnitaryGroup, base.SymmetryGroup)
    assert issubclass(U1Group, base.AbelianGroup)
    assert issubclass(Z2Group, base.AbelianGroup)
    assert issubclass(SU2Group, base.UnitaryGroup)
    assert issubclass(ProductGroup, base.SymmetryGroup)
    assert not issubclass(ProductGroup, (base.AbelianGroup, base.UnitaryGroup))


def test_fusion_methods_sit_where_the_prototype_defines_them():
    """`fuse_unique` belongs to Abelian groups and `fuse_channels` to unitary ones."""
    assert hasattr(base.AbelianGroup, "fuse_unique")
    assert not hasattr(base.AbelianGroup, "fuse_channels")
    assert hasattr(base.UnitaryGroup, "fuse_channels")
    assert not hasattr(base.UnitaryGroup, "fuse_unique")
    assert hasattr(ProductGroup, "fuse_unique")
    assert hasattr(ProductGroup, "fuse_channels")


@pytest.mark.parametrize("cls", ["SymmetryGroup", "AbelianGroup", "UnitaryGroup"])
def test_abstract_classes_cannot_be_instantiated(cls):
    """The engine runs only its own groups, and says how to use another."""
    with pytest.raises(TypeError, match="NICOLE_ENGINE='python'"):
        getattr(base, cls)()


def test_a_group_defined_in_python_is_refused():
    """Subclassing an abstract class is allowed, but the subclass cannot be instantiated."""

    z3_group = type("Z3Group", (base.AbelianGroup,), {})
    with pytest.raises(TypeError, match="supports only the symmetry groups"):
        z3_group()


@pytest.mark.parametrize("cls", [cls for cls, _ in CONCRETE])
def test_concrete_classes_are_final(cls):
    """A concrete group cannot be subclassed."""
    with pytest.raises(TypeError):
        type("Derived", (cls,), {})


# =======================================================
#                     object protocols
# =======================================================

@pytest.mark.parametrize("group", sample_groups(), ids=lambda g: g.name)
def test_groups_are_frozen(group):
    """Attributes cannot be set on a group."""
    with pytest.raises(AttributeError):
        group.name = "other"


def test_equality_compares_the_groups():
    """Groups are equal when they are the same group, whatever the instances."""
    assert U1Group() == U1Group()
    assert U1Group() != Z2Group()
    assert ProductGroup([U1Group(), Z2Group()]) == ProductGroup((U1Group(), Z2Group()))
    assert ProductGroup([U1Group(), Z2Group()]) != ProductGroup([Z2Group(), U1Group()])
    assert ProductGroup([U1Group()]) != U1Group()


def test_equality_with_other_types_is_left_to_them():
    """A comparison with an object that is not a group is not decided by the group."""
    assert U1Group() != "U1"
    assert U1Group().__eq__("U1") is NotImplemented


def test_equal_groups_hash_alike():
    """Groups can be dictionary keys, and equal groups collide."""
    groups = sample_groups() + sample_groups()
    assert len(set(groups)) == len(sample_groups())
    assert hash(ProductGroup([U1Group(), SU2Group()])) == hash(
        ProductGroup([U1Group(), SU2Group()])
    )


def test_repr_follows_the_prototype():
    """`repr` reads as that of the prototype's dataclasses."""
    assert repr(U1Group()) == "U1Group()"
    assert repr(SU2Group()) == "SU2Group()"
    assert repr(ProductGroup([U1Group(), SU2Group()])) == (
        "ProductGroup(components=(U1Group(), SU2Group()), _has_unitary=True, _neutral=(0, 0))"
    )


@pytest.mark.parametrize("group", sample_groups(), ids=lambda g: g.name)
def test_groups_survive_pickle_and_copies(group):
    """Pickling and copying produce an equal group of the same class."""
    for twin in (pickle.loads(pickle.dumps(group)), copy.copy(group), copy.deepcopy(group)):
        assert type(twin) is type(group)
        assert twin == group


# =======================================================
#                       ProductGroup
# =======================================================

def test_product_keeps_its_component_objects():
    """`components` returns the objects the product was built from."""
    u1, su2 = U1Group(), SU2Group()
    group = ProductGroup(iter([u1, su2]))
    assert type(group.components) is tuple
    assert group.components[0] is u1
    assert group.get_component(1) is su2
    assert group.num_components == 2


def test_product_rejects_an_object_that_is_not_a_group():
    """A component must be a symmetry group, and the error names its type."""
    with pytest.raises(
        TypeError, match=r"Component 1 is not a SymmetryGroup instance: <class 'str'>"
    ):
        ProductGroup([U1Group(), "Z2"])


def test_product_rejects_components_that_are_not_iterable():
    """The components are read from an iterable."""
    with pytest.raises(TypeError):
        ProductGroup(U1Group())


def test_product_rejects_a_nested_product():
    """A product of products is refused, as in the prototype."""
    with pytest.raises(TypeError, match="Nested ProductGroups are not allowed"):
        ProductGroup([U1Group(), ProductGroup([Z2Group()])])


@pytest.mark.parametrize("i", [2, -1])
def test_product_get_component_out_of_range(i):
    """A position outside the components raises `IndexError`, negative ones included."""
    with pytest.raises(IndexError, match=r"out of range \[0, 2\)"):
        ProductGroup([U1Group(), Z2Group()]).get_component(i)


# =======================================================
#                 conversion of arguments
# =======================================================

def test_booleans_are_integer_charges():
    """`bool` is a subclass of `int`, so `True` is the charge 1, as in the prototype."""
    assert U1Group().fuse_unique(True, True) == 2
    assert Z2Group().dual(True) == 1


def test_charges_come_back_as_plain_python_values():
    """Results are `int` and `tuple` objects."""
    assert type(U1Group().fuse_unique(1, 2)) is int
    group = ProductGroup([U1Group(), SU2Group()])
    assert type(group.neutral) is tuple
    assert type(group.fuse_channels((1, 1), (0, 1))) is tuple


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: U1Group().dual("1"), "U1 charge must be an int"),
        (lambda: Z2Group().fuse_unique(1, 0.0), r"Z2 charge must be an int \(0 or 1\)"),
        (lambda: SU2Group().irrep_dim(1.0), r"SU2 quantum number \(2j\) must be int, got float"),
        (lambda: U1Group().fuse_unique((1,)), "U1 charge must be an int"),
        (
            lambda: ProductGroup([U1Group()]).dual(1),
            "ProductGroup charge must be a tuple, got int",
        ),
        (
            lambda: ProductGroup([U1Group(), Z2Group()]).fuse_unique((0, "1")),
            r"Z2 charge must be an int \(0 or 1\)",
        ),
        (
            lambda: ProductGroup([U1Group()]).fuse_unique((0, 1.5)),
            "ProductGroup charge entries must be int, got float",
        ),
    ],
)
def test_a_charge_of_the_wrong_form_is_a_type_error(call, message):
    """A charge that is not an integer, or a tuple of them for a product, raises `TypeError`."""
    with pytest.raises(TypeError, match=message):
        call()


@pytest.mark.parametrize(
    "call",
    [
        lambda: U1Group().fuse_unique(2**63 - 1, 1),
        lambda: U1Group().dual(-(2**63)),
        lambda: U1Group().fuse_unique(2**63),
        lambda: SU2Group().irrep_dim(2**63 - 1),
        lambda: ProductGroup([U1Group()]).get_component(2**70),
    ],
)
def test_integers_beyond_64_bits_overflow(call):
    """The engine computes with 64-bit integers, and says so where Python would not stop."""
    with pytest.raises(OverflowError):
        call()


def test_su2_dual_returns_its_argument():
    """SU(2) is self-dual, and returns the very object it was given."""
    charge = object()
    assert SU2Group().dual(charge) is charge


def test_abelian_irrep_dim_reads_no_charge():
    """An Abelian group answers 1 for any label, as the prototype does."""
    assert U1Group().irrep_dim("anything") == 1
    assert Z2Group().irrep_dim(None) == 1


def test_equal_compares_any_objects_except_on_z2():
    """Only Z(2) computes on its charges to compare them."""
    assert U1Group().equal("a", "a")
    assert not SU2Group().equal(1, "1")
    assert Z2Group().equal(0, 2)
    with pytest.raises(TypeError):
        Z2Group().equal(0, "0")


def test_product_validation_wraps_component_errors():
    """A bad entry is reported for its component, after the length is checked."""
    group = ProductGroup([U1Group(), SU2Group()])
    with pytest.raises(ValueError, match=r"Invalid charge for component 1 \(SU2\): .*got float"):
        group.validate_charge((0, 1.0))
    with pytest.raises(ValueError, match="Charge tuple length 3 does not match"):
        group.validate_charge((0, 1.0, "x"))
    with pytest.raises(TypeError, match="ProductGroup charge must be a tuple, got list"):
        group.validate_charge([0, 1])
