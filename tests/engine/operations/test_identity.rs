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

//! The identity acts as one in a contraction, and an isometry contracted
//! with its conjugate over the indices it fuses is the identity of the fused
//! index.

use nicole::Error;
use nicole::contract::{ContractAxes, contract};
use nicole::identity::{identity, isometry, isometry_n};
use nicole::index::{Index, combine_indices};
use nicole::maneuver::allclose;
use nicole::tensor::Tensor;
use nicole::typing::Direction;
use tch::{Device, Kind};
use yuzuha::TestCacheGuard;

use super::{ATOL, RTOL, random, su2, u1};

use Direction::{In, Out};

fn tags(itags: &[&str]) -> Vec<String> {
    itags.iter().map(|&itag| itag.to_owned()).collect()
}

/// The identity of the fused index of `iso`, its last, against the
/// contraction of `iso` with its conjugate over the other indices.
fn assert_isometric(iso: &Tensor) {
    let n = iso.indices().len() - 1;
    let mut conjugate = iso.conj().unwrap();
    conjugate.retag_axes(&[n], &["g".to_owned()]).unwrap();
    let axes: Vec<usize> = (0..n).collect();
    let product = contract(
        &conjugate,
        iso,
        ContractAxes::Pairs { a: &axes, b: &axes },
        None,
    )
    .unwrap();
    let fused = &conjugate.indices()[n];
    let expected = identity(
        fused,
        Kind::Double,
        Device::Cpu,
        Some(tags(&["g", &iso.itags()[n]])),
    )
    .unwrap();
    assert!(allclose(&product, &expected, RTOL, ATOL).unwrap());
}

#[test]
fn the_identity_leaves_a_tensor_as_it_is() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let tensor = random(&[make(Out), make(In)], &["i", "j"], Kind::Double, 0);
        let eye = identity(
            &make(Out),
            Kind::Double,
            Device::Cpu,
            Some(tags(&["j", "k"])),
        )
        .unwrap();
        assert_eq!(eye.indices(), [make(Out), make(In)]);
        let product = contract(&tensor, &eye, ContractAxes::AUTO, None).unwrap();
        let mut expected = tensor.clone();
        expected.retag_axes(&[1], &["k".to_owned()]).unwrap();
        assert!(allclose(&product, &expected, RTOL, ATOL).unwrap());
    }
}

#[test]
fn the_identity_takes_the_tags_and_the_dtype_given() {
    let eye = identity(&u1(In), Kind::Float, Device::Cpu, None).unwrap();
    assert_eq!(eye.itags(), ["_init_", "_init_"]);
    assert_eq!(eye.kind(), Kind::Float);
    let error = identity(&u1(In), Kind::Double, Device::Cpu, Some(tags(&["a"]))).unwrap_err();
    assert!(matches!(error, Error::Value(_)), "{error:?}");
}

#[test]
fn isometries_fuse_two_indices_isometrically() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let (first, second) = (make(Out), make(In));
        let iso = isometry(
            &first,
            &second,
            Kind::Double,
            Device::Cpu,
            Some(tags(&["a", "b", "f"])),
            None,
        )
        .unwrap();
        let fused = combine_indices(In, &[&first, &second]).unwrap();
        assert_eq!(iso.indices(), [first.clone(), second.clone(), fused]);
        assert_isometric(&iso);

        let iso = isometry(&first, &second, Kind::Double, Device::Cpu, None, Some(Out)).unwrap();
        assert_eq!(iso.indices()[2].direction(), Out);
        assert_isometric(&iso);
    }
}

#[test]
fn isometries_refuse_indices_of_two_groups() {
    let error = isometry(&u1(Out), &su2(In), Kind::Double, Device::Cpu, None, None).unwrap_err();
    assert_eq!(
        error,
        Error::Value("Both indices must share the same symmetry group".to_owned())
    );
}

#[test]
fn n_isometries_fuse_flipped_indices_in_their_order() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let indices = [make(Out), make(In), make(Out)];
        let iso = isometry_n(
            &indices,
            Kind::Double,
            Device::Cpu,
            Some(tags(&["a", "b", "c", "f"])),
            In,
        )
        .unwrap();
        let flipped: Vec<Index> = indices.iter().map(Index::flip).collect();
        assert_eq!(iso.indices()[..3], flipped[..]);
        assert_eq!(iso.indices()[3].direction(), In);
        assert_eq!(iso.itags(), ["a", "b", "c", "f"]);
        assert_isometric(&iso);
    }
    let iso = isometry_n(&[u1(Out), u1(In)], Kind::Double, Device::Cpu, None, Out).unwrap();
    assert_eq!(iso.itags(), ["_init_"; 3]);
}

#[test]
fn n_isometries_refuse_malformed_requests() {
    let fuse = |indices: &[Index], itags| {
        isometry_n(indices, Kind::Double, Device::Cpu, itags, Out).unwrap_err()
    };
    assert_eq!(
        fuse(&[u1(Out)], None),
        Error::Value("Need at least 2 indices to fuse, got 1".to_owned())
    );
    assert_eq!(
        fuse(&[u1(Out), su2(In)], None),
        Error::Value(
            "All indices must share the same symmetry group. Index 0 has group U1Group(), but \
             index 1 has group SU2Group()"
                .to_owned()
        )
    );
    assert_eq!(
        fuse(&[u1(Out), u1(In)], Some(tags(&["a", "b"]))),
        Error::Value("itags must have length 3 (n indices + 1 fused), got 2".to_owned())
    );
}
