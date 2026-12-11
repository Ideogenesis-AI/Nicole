// Copyright (C) 2026 Changkai Zhang.
//
// This file is part of Nicole library.
//
// Nicole is free software: you can redistribute it and/or modify it
// under the terms of the GNU General Public License as published
// by the Free Software Foundation, either version 3 of the License,
// or (at your option) any later version.
//
// Nicole is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Nicole. If not, see <https://www.gnu.org/licenses/>.

//! Groups, indices, and tensors survive a round trip through their plain
//! values exactly, the plain values share the tensor's storage, and
//! malformed values are refused.

use nicole::Error;
use nicole::bridge;
use nicole::index::Index;
use nicole::serialize::{
    PRODUCT_TYPE, SerializedGroup, SerializedIndex, deserialize, deserialize_group,
    deserialize_index, serialize, serialize_group, serialize_index,
};
use nicole::symmetry::{ProductGroup, SU2Group, SymmetryGroup, U1Group, Z2Group};
use nicole::tensor::Tensor;
use nicole::typing::{Charge, Direction, Sector};
use tch::{Device, Kind};
use yuzuha::TestCacheGuard;

use super::{index, random, su2, u1};

fn elementary(name: &str) -> SerializedGroup {
    SerializedGroup::Elementary(name.to_owned())
}

fn product(components: Vec<SymmetryGroup>) -> SymmetryGroup {
    ProductGroup::new(components).unwrap().into()
}

/// Assert that two tensors agree in every field, block for block and bridge
/// for bridge, in the same order, bit for bit.
fn assert_identical(a: &Tensor, b: &Tensor) {
    assert_eq!(a.label(), b.label());
    assert_eq!(a.kind(), b.kind());
    assert_eq!(a.itags(), b.itags());
    assert_eq!(a.indices(), b.indices());
    let keys = |tensor: &Tensor| tensor.data().keys().cloned().collect::<Vec<_>>();
    assert_eq!(keys(a), keys(b));
    for (key, block) in a.data() {
        assert!(block.equal(&b.data()[key]), "block {key:?} differs");
    }
    assert_eq!(a.intw().is_some(), b.intw().is_some());
    if let (Some(a), Some(b)) = (a.intw(), b.intw()) {
        assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
        for (key, bridge) in a {
            let (a, b) = (bridge::serialize(bridge), bridge::serialize(&b[key]));
            assert_eq!(a.edges, b.edges, "bridge {key:?} differs");
            assert!(a.weights.equal(&b.weights), "bridge {key:?} differs");
        }
    }
}

// ----------------------------------------------------------------------
//   Groups and indices
// ----------------------------------------------------------------------

#[test]
fn groups_round_trip_through_their_names() {
    for group in [
        SymmetryGroup::from(U1Group),
        SymmetryGroup::from(Z2Group),
        SymmetryGroup::from(SU2Group),
        product(vec![U1Group.into(), SU2Group.into()]),
    ] {
        assert_eq!(deserialize_group(&serialize_group(&group)).unwrap(), group);
    }
}

#[test]
fn a_product_is_named_by_its_components_in_order() {
    let group = product(vec![Z2Group.into(), U1Group.into()]);
    assert_eq!(
        serialize_group(&group),
        SerializedGroup::Product(vec![elementary("Z2"), elementary("U1")])
    );
    assert_eq!(PRODUCT_TYPE, "Product");
}

#[test]
fn unknown_and_malformed_groups_are_refused() {
    assert_eq!(
        deserialize_group(&elementary("SO3")),
        Err(Error::Value(
            "Unknown group type in serialized data: 'SO3'".to_owned()
        ))
    );
    assert_eq!(
        deserialize_group(&SerializedGroup::Product(vec![
            elementary("U1"),
            elementary("SO3")
        ])),
        Err(Error::Value(
            "Unknown group type in serialized data: 'SO3'".to_owned()
        ))
    );
    assert_eq!(
        deserialize_group(&SerializedGroup::Product(Vec::new())),
        Err(Error::Value(
            "ProductGroup requires at least one component".to_owned()
        ))
    );
    let nested = SerializedGroup::Product(vec![SerializedGroup::Product(vec![elementary("U1")])]);
    assert!(matches!(deserialize_group(&nested), Err(Error::Type(_))));
}

#[test]
fn indices_round_trip_through_their_plain_values() {
    let index = u1(Direction::In);
    let serialized = serialize_index(&index);
    assert_eq!(
        serialized,
        SerializedIndex {
            direction: Direction::In,
            group: elementary("U1"),
            sectors: index.sectors().to_vec(),
        }
    );
    assert_eq!(deserialize_index(&serialized).unwrap(), index);
}

#[test]
fn a_malformed_index_is_refused() {
    let sector = |charge| Sector::new(Charge::Int(charge), 1).unwrap();
    let twice = SerializedIndex {
        direction: Direction::Out,
        group: elementary("Z2"),
        sectors: vec![sector(0), sector(0)],
    };
    assert!(matches!(deserialize_index(&twice), Err(Error::Value(_))));
    let outside = SerializedIndex {
        sectors: vec![sector(2)],
        ..twice
    };
    assert!(matches!(deserialize_index(&outside), Err(Error::Value(_))));
}

// ----------------------------------------------------------------------
//   Tensors
// ----------------------------------------------------------------------

#[test]
fn an_abelian_tensor_round_trips_exactly() {
    let indices = [u1(Direction::Out), u1(Direction::In), u1(Direction::In)];
    for kind in [Kind::Float, Kind::Double, Kind::ComplexDouble] {
        let mut tensor = random(&indices, &["a", "b", "c"], kind, 7);
        tensor.set_label("Site");
        let serialized = serialize(&tensor);
        assert!(serialized.intw.is_none());
        assert_identical(&deserialize(&serialized, Device::Cpu).unwrap(), &tensor);
    }
}

#[test]
fn a_product_tensor_round_trips_exactly() {
    let group = product(vec![U1Group.into(), Z2Group.into()]);
    let charge = |n, p| Charge::Tuple(Box::new([n, p]));
    let sectors = vec![
        Sector::new(charge(0, 0), 2).unwrap(),
        Sector::new(charge(1, 1), 1).unwrap(),
    ];
    let a = Index::new(Direction::Out, group.clone(), sectors.clone()).unwrap();
    let b = Index::new(Direction::In, group, sectors).unwrap();
    let tensor = random(&[a, b], &["a", "b"], Kind::Double, 3);
    assert_identical(
        &deserialize(&serialize(&tensor), Device::Cpu).unwrap(),
        &tensor,
    );
}

#[test]
fn a_generic_tensor_round_trips_with_its_bridges() {
    let _cache = TestCacheGuard::new();
    let indices = [su2(Direction::Out), su2(Direction::In), su2(Direction::In)];
    let tensor = random(&indices, &["a", "b", "c"], Kind::Double, 11);
    let serialized = serialize(&tensor);
    let entries = serialized.intw.as_ref().unwrap();
    let keys = entries
        .iter()
        .map(|(key, _)| key.clone())
        .collect::<Vec<_>>();
    assert_eq!(
        keys,
        tensor.intw().unwrap().keys().cloned().collect::<Vec<_>>()
    );
    assert_identical(&deserialize(&serialized, Device::Cpu).unwrap(), &tensor);
}

#[test]
fn an_empty_tensor_round_trips() {
    let indices = [
        index(Direction::Out, U1Group.into(), &[(0, 2)]),
        index(Direction::In, U1Group.into(), &[(1, 2)]),
    ];
    let tensor = random(&indices, &["a", "b"], Kind::Double, 0);
    assert!(tensor.data().is_empty());
    assert_identical(
        &deserialize(&serialize(&tensor), Device::Cpu).unwrap(),
        &tensor,
    );
}

#[test]
fn the_plain_values_share_the_storage_of_the_tensor() {
    let _cache = TestCacheGuard::new();
    let indices = [su2(Direction::Out), su2(Direction::In)];
    let tensor = random(&indices, &["a", "b"], Kind::Double, 5);
    let serialized = serialize(&tensor);
    for (key, block) in &serialized.data {
        assert_eq!(block.data_ptr(), tensor.data()[key].data_ptr());
    }
    let restored = deserialize(&serialized, Device::Cpu).unwrap();
    for (key, block) in restored.data() {
        assert_eq!(block.data_ptr(), tensor.data()[key].data_ptr());
    }
}

#[test]
fn deserialize_converts_the_blocks_and_bridges_to_the_dtype() {
    let _cache = TestCacheGuard::new();
    let indices = [su2(Direction::Out), su2(Direction::In), su2(Direction::In)];
    let tensor = random(&indices, &["a", "b", "c"], Kind::Double, 13);
    let mut serialized = serialize(&tensor);
    serialized.kind = Kind::ComplexFloat;
    let restored = deserialize(&serialized, Device::Cpu).unwrap();
    assert_eq!(restored.kind(), Kind::ComplexFloat);
    assert!(
        restored
            .data()
            .values()
            .all(|block| block.kind() == Kind::ComplexFloat)
    );
    assert_identical(
        &restored,
        &tensor.to(Device::Cpu, Kind::ComplexFloat).unwrap(),
    );
}

#[test]
fn a_tensor_inconsistent_with_its_indices_is_refused() {
    let indices = [u1(Direction::Out), u1(Direction::In)];
    let tensor = random(&indices, &["a", "b"], Kind::Double, 1);
    let mut serialized = serialize(&tensor);
    serialized.itags.pop();
    assert!(deserialize(&serialized, Device::Cpu).is_err());

    let mut serialized = serialize(&tensor);
    serialized.indices[0].group = elementary("SO3");
    assert_eq!(
        deserialize(&serialized, Device::Cpu).unwrap_err(),
        Error::Value("Unknown group type in serialized data: 'SO3'".to_owned())
    );

    let mut serialized = serialize(&tensor);
    serialized.data[0].1 = serialized.data[0].1.transpose(0, 1).repeat([2, 3]);
    assert!(deserialize(&serialized, Device::Cpu).is_err());
}
