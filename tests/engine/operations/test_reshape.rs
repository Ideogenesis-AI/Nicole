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

//! A split undoes a merge, of either direction, of a full or a compact
//! layout; a merge agrees with contracting the isometry of its map; and
//! malformed merges and splits are refused.

use nicole::Error;
use nicole::contract::{ContractAxes, contract};
use nicole::maneuver::{allclose, conj, filter_blocks};
use nicole::reshape::{MERGED_TAG, merge_axes, split_axis};
use nicole::tensor::Tensor;
use nicole::typing::{Axis, Direction};
use tch::{Device, Kind};
use yuzuha::TestCacheGuard;

use super::{ATOL, RTOL, random, su2, u1};

use Direction::{In, Out};

fn tag(tag: &str) -> Axis {
    Axis::Tag(tag.to_owned())
}

fn close(a: &Tensor, b: &Tensor) -> bool {
    allclose(a, b, RTOL, ATOL).unwrap()
}

fn value_message(error: Error) -> String {
    match error {
        Error::Value(message) => message,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_split_undoes_a_merge() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let indices = [make(Out), make(In), make(Out)];
        let tensor = random(&indices, &["a", "b", "c"], Kind::Double, 13);
        for direction in [In, Out] {
            for compact in [false, true] {
                let axes = [tag("c"), Axis::Position(0)];
                let (merged, map) =
                    merge_axes(&tensor, &axes, Some("ac"), direction, compact).unwrap();
                assert_eq!(merged.itags(), ["ac", "b"]);
                assert_eq!(merged.indices()[0].direction(), direction);
                assert_eq!(map.itags(), ["a", "c"]);
                let split = split_axis(&merged, &tag("ac"), &map).unwrap();
                assert_eq!(split.itags(), ["a", "c", "b"]);
                let restored = split.permute(&[0, 2, 1]).unwrap();
                assert!(close(&restored, &tensor));
            }
        }
    }
}

#[test]
fn a_split_of_the_conjugate_restores_the_conjugate() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let tensor = random(
            &[make(Out), make(In), make(Out)],
            &["a", "b", "c"],
            Kind::Double,
            17,
        );
        let (merged, map) = merge_axes(&tensor, &[tag("a"), tag("b")], None, Out, false).unwrap();
        assert_eq!(merged.itags()[0], MERGED_TAG);
        let split = split_axis(&conj(&merged).unwrap(), &Axis::Position(0), &map).unwrap();
        assert!(close(&split, &conj(&tensor).unwrap()));
    }
}

#[test]
fn a_merge_agrees_with_the_isometry_of_its_map() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let tensor = random(
            &[make(Out), make(In), make(Out)],
            &["a", "b", "c"],
            Kind::Double,
            19,
        );
        for direction in [In, Out] {
            let (merged, map) =
                merge_axes(&tensor, &[tag("a"), tag("c")], Some("ac"), direction, false).unwrap();
            let isometry = map.isometry(Kind::Double, Device::Cpu, "ac").unwrap();
            let contracted = contract(&isometry, &tensor, ContractAxes::AUTO, None).unwrap();
            assert!(close(&contracted, &merged));
        }
    }
}

#[test]
fn a_compact_layout_holds_only_the_slots_filled() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let tensor = random(
            &[make(Out), make(In), make(Out)],
            &["a", "b", "c"],
            Kind::Double,
            23,
        );
        let sparse = filter_blocks(&tensor, &[1, tensor.data().len()]).unwrap();
        let axes = [tag("a"), tag("b")];
        let (full, _) = merge_axes(&sparse, &axes, None, Out, false).unwrap();
        let (compact, map) = merge_axes(&sparse, &axes, None, Out, true).unwrap();
        assert!(map.support().is_some());
        assert!(compact.indices()[0].dim() < full.indices()[0].dim());
        let split = split_axis(&compact, &Axis::Position(0), &map).unwrap();
        assert!(close(&split, &sparse));
    }
}

#[test]
fn malformed_merges_are_refused() {
    let tensor = random(
        &[u1(Out), u1(In), u1(In)],
        &["a", "b", "b"],
        Kind::Double,
        14,
    );
    let refusal =
        |axes: &[Axis]| value_message(merge_axes(&tensor, axes, None, Out, false).unwrap_err());
    assert_eq!(refusal(&[tag("a")]), "Need at least 2 axes to merge, got 1");
    let duplicates = "Duplicate axes specified - there are ambiguities in the provided itags";
    assert_eq!(refusal(&[tag("a"), tag("a")]), duplicates);
    assert_eq!(refusal(&[tag("a"), Axis::Position(0)]), duplicates);
    assert_eq!(
        refusal(&[tag("a"), Axis::Position(3)]),
        "Axis position 3 out of range [0, 3)"
    );
    assert_eq!(
        refusal(&[tag("a"), tag("x")]),
        "Axis tag 'x' not found in tensor tags ('a', 'b', 'b')"
    );
    assert_eq!(
        refusal(&[Axis::Position(0), Axis::Position(1), Axis::Position(2)]),
        "Cannot merge every axis of a tensor: at least one axis must remain unmerged"
    );
}

#[test]
fn a_split_of_another_index_is_refused() {
    let tensor = random(
        &[u1(Out), u1(In), u1(Out)],
        &["a", "b", "c"],
        Kind::Double,
        29,
    );
    let (merged, map) = merge_axes(&tensor, &[tag("a"), tag("b")], None, Out, false).unwrap();
    assert_eq!(
        value_message(split_axis(&merged, &tag("c"), &map).unwrap_err()),
        "Axis 'c' does not carry the fused index of the reshape map or its flip"
    );
    assert_eq!(
        value_message(split_axis(&merged, &Axis::Position(1), &map).unwrap_err()),
        "Axis 1 does not carry the fused index of the reshape map or its flip"
    );
}
