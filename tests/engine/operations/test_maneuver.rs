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

//! The functional maneuvers give what the methods of the same name give, in
//! storage of their own, and the others keep what they must: a direct sum
//! without merged axes is a sum, a matrix times its inverse is the identity,
//! a merge undone is no merge, and a bond inverted contracts as before.

use nicole::Error;
use nicole::bridge::Bridge;
use nicole::contract::{ContractAxes, TraceAxes, contract, trace};
use nicole::index::Index;
use nicole::maneuver::{
    DIAGONAL_LABEL, allclose, capcup, capcup_within, conj, diag, filter_blocks, inv, merge_axes,
    oplus, permute, transpose,
};
use nicole::tensor::{Blocks, Tensor};
use nicole::typing::{Axis, Charge, Direction, Scalar, Sector};
use tch::{Device, Kind, Tensor as Dense};
use yuzuha::TestCacheGuard;

use super::{ATOL, RTOL, index, random, su2, u1};

use Direction::{In, Out};

fn key(charges: &[i64]) -> Box<[Charge]> {
    charges.iter().copied().map(Charge::Int).collect()
}

fn tag(tag: &str) -> Axis {
    Axis::Tag(tag.to_owned())
}

fn close(a: &Tensor, b: &Tensor) -> bool {
    allclose(a, b, RTOL, ATOL).unwrap()
}

/// The values of a one-dimensional block.
fn values(block: &Dense) -> Vec<f64> {
    Vec::<f64>::try_from(block.flatten(0, -1)).unwrap()
}

// Copies of the methods

#[test]
fn permutations_agree_with_the_method_and_own_their_blocks() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let indices = [make(Out), make(In), make(In)];
        let tensor = random(&indices, &["i", "j", "k"], Kind::Double, 0);
        for order in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
            let copied = permute(&tensor, &order).unwrap();
            let viewed = tensor.permute(&order).unwrap();
            assert!(copied.equal(&viewed).unwrap());
            for (key, block) in copied.data() {
                assert_ne!(block.data_ptr(), viewed.data()[key].data_ptr());
            }
        }
        let transposed = transpose(&tensor).unwrap();
        assert!(
            transposed
                .equal(&tensor.permute(&[2, 1, 0]).unwrap())
                .unwrap()
        );
    }
}

#[test]
fn conjugates_agree_with_the_method_and_resolve_their_blocks() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let tensor = random(&[make(Out), make(In)], &["i", "j"], Kind::ComplexDouble, 1);
        let copied = conj(&tensor).unwrap();
        let viewed = tensor.conj().unwrap();
        assert!(copied.equal(&viewed).unwrap());
        for (key, block) in copied.data() {
            assert!(!block.is_conj());
            assert_ne!(block.data_ptr(), tensor.data()[key].data_ptr());
        }
    }
}

// allclose

#[test]
fn tensors_are_close_within_the_tolerances() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let tensor = random(&[make(Out), make(In)], &["i", "j"], Kind::Double, 2);
        assert!(close(
            &tensor,
            &tensor.mul(Scalar::Float(1.0 + 1e-13)).unwrap()
        ));
        assert!(!close(
            &tensor,
            &tensor.mul(Scalar::Float(1.0 + 1e-6)).unwrap()
        ));
        let mut fewer = tensor.clone();
        fewer.data_mut().pop();
        assert!(!close(&tensor, &fewer));
    }
}

#[test]
fn generic_tensors_are_compared_whatever_their_gauge() {
    let _cache = TestCacheGuard::new();
    let tensor = random(&[su2(Out), su2(In)], &["i", "j"], Kind::Double, 3);
    let mut regauged = tensor.deep_clone().unwrap();
    for block in regauged.data_mut().values_mut() {
        *block = block.f_mul_scalar(2.0).unwrap();
    }
    for bridge in regauged.intw_mut().unwrap().values_mut() {
        let weights = bridge.weights().f_mul_scalar(0.5).unwrap();
        *bridge = Bridge::new(bridge.cgspec().clone(), weights).unwrap();
    }
    assert!(!tensor.equal(&regauged).unwrap());
    assert!(close(&tensor, &regauged));
}

#[test]
fn tensors_of_other_indices_cannot_be_compared() {
    let a = random(&[u1(Out), u1(In)], &["i", "j"], Kind::Double, 4);
    let b = random(
        &[u1(Out), u1(In), u1(In)],
        &["i", "j", "k"],
        Kind::Double,
        4,
    );
    assert_eq!(
        allclose(&a, &b, RTOL, ATOL).unwrap_err(),
        Error::Value("Cannot compare tensors of different order: 2 vs 3".to_owned())
    );
    let c = random(&[u1(Out), u1(Out)], &["i", "j"], Kind::Double, 4);
    assert_eq!(
        allclose(&a, &c, RTOL, ATOL).unwrap_err(),
        Error::Value("Tensors have incompatible index structure".to_owned())
    );
}

// filter_blocks

#[test]
fn filtering_keeps_the_blocks_chosen_and_the_sectors_they_use() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let tensor = random(&[make(Out), make(In)], &["i", "j"], Kind::Double, 5);
        let filtered = filter_blocks(&tensor, &[3, 1, 3]).unwrap();
        let keys: Vec<_> = filtered.data().keys().cloned().collect();
        assert_eq!(
            keys,
            [
                tensor.key(3).unwrap().clone(),
                tensor.key(1).unwrap().clone()
            ]
        );
        for (i, key) in [(3, &keys[0]), (1, &keys[1])] {
            assert!(filtered.data()[key].equal(tensor.block(i).unwrap()));
            assert_ne!(
                filtered.data()[key].data_ptr(),
                tensor.block(i).unwrap().data_ptr()
            );
        }
        assert_eq!(filtered.indices()[0].sectors().len(), 2);
        assert_eq!(filtered.intw().is_some(), tensor.intw().is_some());
    }
    let tensor = random(&[u1(Out), u1(In)], &["i", "j"], Kind::Double, 5);
    assert_eq!(
        filter_blocks(&tensor, &[0]).unwrap_err(),
        Error::Index("Block index 0 out of range [1, 3]".to_owned())
    );
}

// oplus

#[test]
fn a_direct_sum_without_merged_axes_is_refused() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let a = random(&[make(Out), make(In)], &["i", "j"], Kind::Double, 6);
        let b = random(&[make(Out), make(In)], &["i", "j"], Kind::Double, 7);
        let error = oplus(&a, &b, Some(&[])).unwrap_err();
        assert_eq!(
            error,
            Error::Value("Direct sum requires at least one axis to merge, got none".to_owned())
        );
    }
}

#[test]
fn a_direct_sum_stacks_the_blocks_on_merged_axes() {
    let a = random(&[u1(Out), u1(In)], &["i", "j"], Kind::Double, 8);
    let left = index(Out, nicole::symmetry::U1Group.into(), &[(0, 1), (3, 2)]);
    let right = index(In, nicole::symmetry::U1Group.into(), &[(0, 2), (3, 1)]);
    let b = random(&[left, right], &["i", "j"], Kind::Float, 9);
    let sum = oplus(&a, &b, Some(&[tag("i")])).unwrap();
    assert_eq!(sum.kind(), Kind::Double);
    let charges: Vec<_> = sum.indices()[0]
        .sectors()
        .iter()
        .map(|sector| (sector.charge().clone(), sector.dim()))
        .collect();
    assert_eq!(
        charges,
        [
            (Charge::Int(0), 3),
            (Charge::Int(1), 1),
            (Charge::Int(2), 1),
            (Charge::Int(3), 2)
        ]
    );
    let right_dims: Vec<_> = sum.indices()[1].sectors().iter().map(Sector::dim).collect();
    assert_eq!(right_dims, [2, 1, 1, 1]);
    let stacked = &sum.data()[&key(&[0, 0])];
    let block_b = b.data()[&key(&[0, 0])].to_kind(Kind::Double);
    assert!(stacked.narrow(0, 0, 2).equal(&a.data()[&key(&[0, 0])]));
    assert!(stacked.narrow(0, 2, 1).equal(&block_b));
    assert_eq!(sum.data().len(), a.data().len() + 1);
}

#[test]
fn summands_on_separate_rows_add_their_squared_norms() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let indices = [make(Out), make(In), make(In)];
        let a = random(&indices, &["i", "j", "k"], Kind::Double, 11);
        let b = random(&indices, &["i", "j", "k"], Kind::Double, 12);
        let expected = a.norm().unwrap().powi(2) + b.norm().unwrap().powi(2);
        for axes in [
            None,
            Some(vec![tag("j")]),
            Some(vec![Axis::Position(0), tag("k")]),
        ] {
            let sum = oplus(&a, &b, axes.as_deref()).unwrap();
            assert!((sum.norm().unwrap().powi(2) - expected).abs() <= 1e-10 * expected);
            assert_eq!(sum.intw().is_some(), a.intw().is_some());
        }
    }
}

#[test]
fn malformed_direct_sums_are_refused() {
    let a = random(&[u1(Out), u1(In)], &["i", "j"], Kind::Double, 10);
    let refusal = |b: &Tensor, axes: Option<&[Axis]>| match oplus(&a, b, axes).unwrap_err() {
        Error::Value(message) => message,
        other => panic!("{other:?}"),
    };
    let three = random(
        &[u1(Out), u1(In), u1(In)],
        &["i", "j", "k"],
        Kind::Double,
        10,
    );
    assert_eq!(
        refusal(&three, None),
        "Tensors must have the same number of indices, got 2 and 3"
    );
    assert_eq!(
        refusal(&a, Some(&[tag("x")])),
        "Itag 'x' not found in tensor A"
    );
    assert_eq!(
        refusal(&a, Some(&[Axis::Position(2)])),
        "Invalid axis 2, must be in range [0, 2)"
    );
    let generic = random(&[su2(Out), su2(In)], &["i", "j"], Kind::Double, 10);
    assert_eq!(
        refusal(&generic, None),
        "Index 0: Tensors must have the same symmetry group, got U1Group and SU2Group"
    );
    let flipped = random(&[u1(In), u1(Out)], &["i", "j"], Kind::Double, 10);
    assert_eq!(
        refusal(&flipped, None),
        "Index 0: Tensors must have the same direction, got -1 and 1"
    );
    let wider = index(In, nicole::symmetry::U1Group.into(), &[(0, 3)]);
    let other = random(&[u1(Out), wider], &["i", "j"], Kind::Double, 10);
    assert_eq!(
        refusal(&other, Some(&[Axis::Position(0)])),
        "Index 1 (non-merged): Shared charge sector 0 must have identical dimensions, got 2 and 3"
    );
    let scalar = Tensor::from_scalar(
        Scalar::Float(1.0),
        Kind::Double,
        "Scalar",
        Device::Cpu,
        false,
    )
    .unwrap();
    assert_eq!(
        oplus(&scalar, &scalar, None).unwrap_err(),
        Error::Value("Cannot apply direct sum to scalar tensors (0 indices)".to_owned())
    );
}

// diag and inv

/// Diagonals on the first two sectors of `bond`, of the entries `entries`
/// cycled.
fn diagonals(bond: &Index, entries: &[f64]) -> Blocks {
    bond.sectors()[..2]
        .iter()
        .map(|sector| {
            let q = sector.charge().clone();
            let values: Vec<f64> = entries.iter().copied().cycle().take(sector.dim()).collect();
            (Box::from([q.clone(), q]), Dense::from_slice(&values))
        })
        .collect()
}

/// The diagonals `(2, 4)` and `(-0.5)` of the U(1) bond.
fn spectrum() -> Blocks {
    Blocks::from([
        (key(&[0, 0]), Dense::from_slice(&[2.0, 4.0])),
        (key(&[1, 1]), Dense::from_slice(&[-0.5])),
    ])
}

#[test]
fn a_diagonal_matrix_times_its_inverse_is_the_identity() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let matrix = diag(
            &diagonals(&make(In), &[2.0, -0.5]),
            &make(In),
            None,
            None,
            Device::Cpu,
        )
        .unwrap();
        assert_eq!(matrix.label(), DIAGONAL_LABEL);
        assert_eq!(matrix.itags(), ["_bond_L", "_bond_R"]);
        assert_eq!(matrix.indices(), [make(Out), make(In)]);
        let inverse = inv(&matrix).unwrap();
        assert_eq!(inverse.itags(), ["_bond_R", "_bond_L"]);
        let product = contract(
            &matrix,
            &inverse,
            ContractAxes::Pairs { a: &[1], b: &[0] },
            None,
        )
        .unwrap();
        let ones = diagonals(&make(In), &[1.0]);
        let expected = diag(&ones, &make(In), None, None, Device::Cpu).unwrap();
        assert!(close(&product, &expected));
    }
}

#[test]
fn a_diagonal_matrix_takes_the_dtype_and_tags_given() {
    let tags = ["l".to_owned(), "r".to_owned()];
    let matrix = diag(
        &spectrum(),
        &u1(Out),
        Some(tags),
        Some(Kind::Float),
        Device::Cpu,
    )
    .unwrap();
    assert_eq!(matrix.kind(), Kind::Float);
    assert_eq!(matrix.itags(), ["l", "r"]);
    assert_eq!(values(&matrix.data()[&key(&[0, 0])]), [2.0, 0.0, 0.0, 4.0]);
    let empty = diag(&Blocks::new(), &u1(Out), None, None, Device::Cpu).unwrap();
    assert_eq!(empty.kind(), Kind::Double);
}

#[test]
fn inverses_check_a_matrix_not_labeled_diagonal() {
    let labeled = diag(&spectrum(), &u1(In), None, None, Device::Cpu).unwrap();
    let mut matrix = labeled.clone();
    matrix.set_label("Tensor");
    assert!(close(&inv(&matrix).unwrap(), &inv(&labeled).unwrap()));
    let block = matrix.data_mut().get_mut(&key(&[0, 0])[..]).unwrap();
    *block = Dense::from_slice(&[2.0, 1e-3, 0.0, 4.0]).reshape([2, 2]);
    assert_eq!(
        inv(&matrix).unwrap_err(),
        Error::Value(
            "inv requires diagonal matrices, but block (0, 0) has non-zero off-diagonal elements \
             (max: 0.001)"
                .to_owned()
        )
    );
    let rectangle = random(
        &[
            u1(Out),
            index(In, nicole::symmetry::U1Group.into(), &[(0, 3)]),
        ],
        &["i", "j"],
        Kind::Double,
        11,
    );
    assert_eq!(
        inv(&rectangle).unwrap_err(),
        Error::Value(
            "inv requires square matrix blocks, but block (0, 0) has shape torch.Size([2, 3])"
                .to_owned()
        )
    );
}

#[test]
fn malformed_inverses_are_refused() {
    let three = random(
        &[u1(Out), u1(In), u1(In)],
        &["i", "j", "k"],
        Kind::Double,
        12,
    );
    assert_eq!(
        inv(&three).unwrap_err(),
        Error::Value("inv requires a tensor with exactly 2 indices, got 3".to_owned())
    );
    let singular = Blocks::from([(key(&[0, 0]), Dense::from_slice(&[0.0, 1.0]))]);
    let matrix = diag(&singular, &u1(In), None, None, Device::Cpu).unwrap();
    assert_eq!(
        inv(&matrix).unwrap_err(),
        Error::ZeroDivision(
            "Cannot invert diagonal matrix: block (0, 0) has zero elements at diagonal positions \
             [0]"
            .to_owned()
        )
    );
    let integers = diag(&spectrum(), &u1(In), None, Some(Kind::Int64), Device::Cpu).unwrap();
    assert!(matches!(inv(&integers).unwrap_err(), Error::Type(_)));
    let flat = Blocks::from([(
        key(&[0, 0]),
        Dense::ones([2, 2], (Kind::Double, Device::Cpu)),
    )]);
    assert_eq!(
        diag(&flat, &u1(In), None, None, Device::Cpu).unwrap_err(),
        Error::Value(
            "diag requires all data blocks to be 1-dimensional, but block (0, 0) has shape \
             torch.Size([2, 2])"
                .to_owned()
        )
    );
}

// merge_axes

#[test]
fn a_merge_is_undone_by_the_conjugate_isometry() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let indices = [make(Out), make(In), make(Out)];
        let tensor = random(&indices, &["a", "b", "c"], Kind::Double, 13);
        let axes = [tag("c"), Axis::Position(0)];
        let (merged, splitter) = merge_axes(&tensor, &axes, Some("ac"), In).unwrap();
        assert_eq!(merged.itags(), ["ac", "b"]);
        assert_eq!(merged.indices()[0].direction(), In);
        let restored = contract(&splitter, &merged, ContractAxes::AUTO, None).unwrap();
        let restored = permute(&restored, &[0, 2, 1]).unwrap();
        assert!(close(&restored, &tensor));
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
    let refusal = |axes: &[Axis]| match merge_axes(&tensor, axes, None, Out).unwrap_err() {
        Error::Value(message) => message,
        other => panic!("{other:?}"),
    };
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
}

// capcup

#[test]
fn an_inverted_bond_contracts_as_before() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        // The bond `x` is terminal in neither, in one, and in both tensors.
        for (tags_a, tags_b) in [
            (["x", "i", "j"], ["x", "k", "l"]),
            (["i", "j", "x"], ["x", "k", "l"]),
            (["i", "j", "x"], ["k", "l", "x"]),
        ] {
            let axis_a = tags_a.iter().position(|&t| t == "x").unwrap();
            let axis_b = tags_b.iter().position(|&t| t == "x").unwrap();
            let mut directions_b = [Out, In, In];
            directions_b[axis_b] = In;
            let mut directions_a = [In, Out, In];
            directions_a[axis_a] = Out;
            let mut a = random(&directions_a.map(make), &tags_a, Kind::Double, 15);
            let mut b = random(&directions_b.map(make), &tags_b, Kind::Double, 16);
            let before = contract(&a, &b, ContractAxes::AUTO, None).unwrap();
            capcup(&mut a, axis_a, &mut b, axis_b).unwrap();
            assert_eq!(a.indices()[axis_a].direction(), In);
            assert_eq!(b.indices()[axis_b].direction(), Out);
            let after = contract(&a, &b, ContractAxes::AUTO, None).unwrap();
            assert!(close(&after, &before));
        }
    }
}

#[test]
fn an_inverted_bond_within_a_tensor_traces_as_before() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        // The bond is leading on both sides, and then leading and terminal.
        for (itags, bond) in [
            (["x", "x", "i", "j"], (0, 1)),
            (["x", "i", "j", "x"], (0, 3)),
        ] {
            let mut directions = [In, Out, In, Out];
            (directions[bond.0], directions[bond.1]) = (Out, In);
            let mut tensor = random(&directions.map(make), &itags, Kind::Double, 17);
            let before = trace(&tensor, TraceAxes::AUTO).unwrap().into_owned();
            capcup_within(&mut tensor, bond.0, bond.1).unwrap();
            let after = trace(&tensor, TraceAxes::AUTO).unwrap().into_owned();
            assert!(close(&after, &before));
        }
    }
}

#[test]
fn malformed_bonds_are_refused_and_change_nothing() {
    let mut a = random(&[u1(Out), u1(In)], &["x", "i"], Kind::Double, 18);
    let mut b = random(&[u1(Out), u1(In)], &["x", "j"], Kind::Double, 19);
    let (original_a, original_b) = (a.clone(), b.clone());
    assert_eq!(
        capcup(&mut a, 0, &mut b, 0).unwrap_err(),
        Error::Value(
            "Indices must have opposite directions for a contraction pair, but both have \
             direction -1"
                .to_owned()
        )
    );
    assert_eq!(
        capcup(&mut a, 0, &mut b, 1).unwrap_err(),
        Error::Value("Index tags do not match: 'x' vs 'j'".to_owned())
    );
    assert_eq!(
        capcup(&mut a, 2, &mut b, 0).unwrap_err(),
        Error::Index("Bond axis 2 out of range for tensor A of 2 indices".to_owned())
    );
    assert_eq!(
        capcup(&mut a, 0, &mut b, 5).unwrap_err(),
        Error::Index("Bond axis 5 out of range for tensor B of 2 indices".to_owned())
    );
    assert!(a.equal(&original_a).unwrap() && b.equal(&original_b).unwrap());
    assert_eq!(a.indices(), original_a.indices());
}
