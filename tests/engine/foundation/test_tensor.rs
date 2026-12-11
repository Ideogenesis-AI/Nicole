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

//! Block-sparse tensors hold exactly the blocks their symmetry allows, and
//! their arithmetic and structural operations preserve the tensor the blocks
//! stand for.
//!
//! A generic block stands for its reduced data contracted with the weights
//! of its bridge, `data · W`; the properties of generic tensors are stated on
//! that content. The text forms are pinned to those of the prototype.

use std::collections::HashMap;

use nicole::blocks::{charges_conserved, iter_admissible_keys};
use nicole::bridge::Bridge;
use nicole::index::Index;
use nicole::symmetry::{ProductGroup, SU2Group, SymmetryGroup, U1Group, Z2Group};
use nicole::tensor::{Blocks, DEFAULT_CUTOFF, Tensor};
use nicole::typing::{Charge, Direction, Scalar, Sector};
use tch::{Device, Kind, Tensor as Dense};
use yuzuha::TestCacheGuard;

use Direction::{In, Out};

/// Tolerances for values that agree up to rounding.
const RTOL: f64 = 1e-10;
const ATOL: f64 = 1e-12;

// ----------------------------------------------------------------------
//   Fixtures
// ----------------------------------------------------------------------

/// An index of `group` carrying the sectors `(charge, dim)` in order.
fn index(direction: Direction, group: &SymmetryGroup, sectors: &[(Charge, i64)]) -> Index {
    let sectors = sectors
        .iter()
        .map(|(charge, dim)| Sector::new(charge.clone(), *dim).unwrap())
        .collect();
    Index::new(direction, group.clone(), sectors).unwrap()
}

/// Sectors of integer charges.
fn ints(sectors: &[(i64, i64)]) -> Vec<(Charge, i64)> {
    sectors
        .iter()
        .map(|&(charge, dim)| (Charge::Int(charge), dim))
        .collect()
}

/// Three U(1) indices whose sectors admit four blocks.
fn u1_indices() -> Vec<Index> {
    let group = SymmetryGroup::from(U1Group);
    vec![
        index(In, &group, &ints(&[(0, 2), (1, 1)])),
        index(Out, &group, &ints(&[(0, 1), (1, 2), (2, 1)])),
        index(In, &group, &ints(&[(0, 1), (1, 2)])),
    ]
}

/// Three SU(2) indices, of spins `0`, `1/2`, and `1`, whose sectors admit
/// blocks of one and of two outer-multiplicity components.
fn su2_indices() -> Vec<Index> {
    let group = SymmetryGroup::from(SU2Group);
    vec![
        index(In, &group, &ints(&[(0, 1), (1, 2)])),
        index(In, &group, &ints(&[(1, 1), (2, 1)])),
        index(Out, &group, &ints(&[(1, 2), (0, 1), (2, 1)])),
    ]
}

/// Standard normal samples, as `torch.randn` draws them.
fn normal(shape: &[i64], kind: Kind, device: Device) -> nicole::Result<Dense> {
    Ok(Dense::f_randn(shape, (kind, device))?)
}

/// A random tensor of `indices` and `kind`, from `seed`.
fn random(indices: &[Index], kind: Kind, seed: i64) -> Tensor {
    tch::manual_seed(seed);
    Tensor::random(indices, kind, None, Device::Cpu, false, normal).unwrap()
}

/// The tensor each block stands for: the block itself, or for a generic
/// tensor the block contracted with the weights of its bridge.
fn content(tensor: &Tensor) -> HashMap<Vec<Charge>, Dense> {
    tensor
        .data()
        .iter()
        .map(|(key, block)| {
            let block = match tensor.intw() {
                Some(intw) => block.matmul(intw[key].weights()),
                None => block.shallow_clone(),
            };
            (key.to_vec(), block)
        })
        .collect()
}

/// Assert that two tensors stand for the same blocks, up to rounding.
fn assert_same_content(a: &Tensor, b: &Tensor) {
    let (a, b) = (content(a), content(b));
    assert_eq!(a.len(), b.len());
    for (key, block) in &a {
        assert!(block.allclose(&b[key], RTOL, ATOL, false), "{key:?}");
    }
}

/// Assert that two numbers agree up to rounding.
fn assert_close(a: f64, b: f64) {
    assert!((a - b).abs() <= ATOL + RTOL * b.abs(), "{a} != {b}");
}

/// The Frobenius norm of the blocks `tensor` stands for.
fn content_norm(tensor: &Tensor) -> f64 {
    content(tensor)
        .values()
        .map(|block| block.abs().square().sum(Kind::Double).double_value(&[]))
        .sum::<f64>()
        .sqrt()
}

/// The positions of `0..n` in every order.
fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    let mut orders = Vec::new();
    for order in permutations(n - 1) {
        for position in 0..n {
            let mut order = order.clone();
            order.insert(position, n - 1);
            orders.push(order);
        }
    }
    orders
}

/// The inverse of the permutation `order`.
fn inverse(order: &[usize]) -> Vec<usize> {
    let mut inverse = vec![0; order.len()];
    for (position, &axis) in order.iter().enumerate() {
        inverse[axis] = position;
    }
    inverse
}

// ----------------------------------------------------------------------
//   Construction
// ----------------------------------------------------------------------

#[test]
fn random_tensors_hold_every_block_the_symmetry_allows() {
    let _cache = TestCacheGuard::new();
    for indices in [u1_indices(), su2_indices()] {
        let tensor = random(&indices, Kind::Double, 0);
        let refs: Vec<&Index> = indices.iter().collect();
        let allowed: Vec<_> = iter_admissible_keys(&refs)
            .filter(|key| charges_conserved(&refs, key).unwrap())
            .collect();
        assert_eq!(tensor.data().len(), allowed.len());
        for key in &allowed {
            assert!(tensor.data().contains_key(key));
        }
        if let Some(intw) = tensor.intw() {
            assert!(intw.keys().eq(tensor.data().keys()));
        }
        // Every sector left on an index is used by a block.
        for (position, index) in tensor.indices().iter().enumerate() {
            for sector in index.sectors() {
                assert!(
                    tensor
                        .data()
                        .keys()
                        .any(|key| &key[position] == sector.charge())
                );
            }
        }
    }
}

#[test]
fn zeros_have_no_norm_and_track_gradients_when_asked() {
    let _cache = TestCacheGuard::new();
    for indices in [u1_indices(), su2_indices()] {
        let tensor = Tensor::zeros(&indices, Kind::Float, None, Device::Cpu, true).unwrap();
        assert_close(tensor.norm().unwrap(), 0.0);
        assert_eq!(tensor.kind(), Kind::Float);
        assert!(tensor.requires_grad());
        assert_eq!(tensor.itags(), vec!["_init_"; 3]);
        assert_eq!(tensor.label(), "Tensor");
        assert_eq!(tensor.device(), Some(Device::Cpu));
    }
}

#[test]
fn complex_tensors_draw_both_parts() {
    let tensor = random(&u1_indices(), Kind::ComplexFloat, 1);
    for block in tensor.data().values() {
        assert_eq!(block.kind(), Kind::ComplexFloat);
        assert!(block.imag().abs().sum(Kind::Double).double_value(&[]) > 0.0);
    }
}

#[test]
fn scalars_round_trip_through_item() {
    let cases = [
        (Scalar::Bool(true), Kind::Bool, Scalar::Bool(true)),
        (Scalar::Int(-4), Kind::Int, Scalar::Int(-4)),
        (Scalar::Float(2.7), Kind::Int64, Scalar::Int(2)),
        (Scalar::Float(0.5), Kind::Bool, Scalar::Bool(true)),
        (Scalar::Int(3), Kind::Double, Scalar::Float(3.0)),
        (
            Scalar::Complex { re: 1.0, im: -2.0 },
            Kind::ComplexDouble,
            Scalar::Complex { re: 1.0, im: -2.0 },
        ),
    ];
    for (value, kind, expected) in cases {
        let scalar = Tensor::from_scalar(value, kind, "Tensor", Device::Cpu, false).unwrap();
        assert!(scalar.is_scalar());
        assert_eq!(scalar.label(), "Scalar");
        assert_eq!(scalar.kind(), kind);
        assert_eq!(scalar.item(), Ok(expected));
    }
}

#[test]
fn construction_checks_the_fields() {
    let indices = u1_indices();
    let source = random(&indices, Kind::Double, 2);
    let data: Blocks = source
        .data()
        .iter()
        .map(|(key, block)| (key.clone(), block.shallow_clone()))
        .collect();
    let rebuilt = Tensor::new(
        source.indices().to_vec(),
        source.itags().to_vec(),
        data,
        None,
        None,
        "T",
    )
    .unwrap();
    assert!(rebuilt.equal(&source).unwrap());
    assert_eq!(rebuilt.label(), "T");
    assert_eq!(rebuilt.kind(), Kind::Double);
}

// ----------------------------------------------------------------------
//   Arithmetic
// ----------------------------------------------------------------------

#[test]
fn abelian_sums_commute_and_differences_cancel() {
    let indices = u1_indices();
    let (a, b) = (
        random(&indices, Kind::Double, 3),
        random(&indices, Kind::Double, 4),
    );
    assert!(a.add(&b).unwrap().equal(&b.add(&a).unwrap()).unwrap());
    assert_close(a.sub(&a).unwrap().norm().unwrap(), 0.0);
    assert_same_content(&a.add(&a).unwrap(), &a.mul(Scalar::Int(2)).unwrap());
}

#[test]
fn generic_sums_add_the_contents() {
    let _cache = TestCacheGuard::new();
    let indices = su2_indices();
    let (a, b) = (
        random(&indices, Kind::Double, 5),
        random(&indices, Kind::Double, 6),
    );
    let (sum, difference) = (a.add(&b).unwrap(), a.sub(&b).unwrap());
    let (ca, cb) = (content(&a), content(&b));
    for (key, block) in content(&sum) {
        assert!(block.allclose(&(&ca[&key] + &cb[&key]), RTOL, ATOL, false));
    }
    for (key, block) in content(&difference) {
        assert!(block.allclose(&(&ca[&key] - &cb[&key]), RTOL, ATOL, false));
    }
    assert_close(a.sub(&a).unwrap().norm().unwrap(), 0.0);
}

#[test]
fn sums_promote_the_dtype() {
    let indices = u1_indices();
    let cases = [
        (Kind::Float, Kind::Double, Kind::Double),
        (Kind::Int64, Kind::Float, Kind::Float),
        (Kind::Double, Kind::ComplexFloat, Kind::ComplexDouble),
    ];
    for (left, right, expected) in cases {
        let a = Tensor::zeros(&indices, left, None, Device::Cpu, false).unwrap();
        let b = Tensor::zeros(&indices, right, None, Device::Cpu, false).unwrap();
        let sum = a.add(&b).unwrap();
        assert_eq!(sum.kind(), expected);
        assert!(sum.data().values().all(|block| block.kind() == expected));
    }
}

#[test]
fn sums_take_the_union_of_sectors_and_blocks() {
    let group = SymmetryGroup::from(U1Group);
    let on = |charges: &[i64]| {
        let sectors: Vec<(i64, i64)> = charges.iter().map(|&q| (q, 1)).collect();
        vec![
            index(In, &group, &ints(&sectors)),
            index(Out, &group, &ints(&sectors)),
        ]
    };
    let a = random(&on(&[0, 1]), Kind::Double, 7);
    let b = random(&on(&[1, 2]), Kind::Double, 8);
    let difference = a.sub(&b).unwrap();
    assert_eq!(difference.data().len(), 3);
    assert_eq!(difference.indices()[0].sectors().len(), 3);
    let only_b: &[Charge] = &[Charge::Int(2), Charge::Int(2)];
    assert!(difference.data()[only_b].equal(&-&b.data()[only_b]));
    let only_a: &[Charge] = &[Charge::Int(0), Charge::Int(0)];
    assert!(difference.data()[only_a].equal(&a.data()[only_a]));
}

#[test]
fn scalars_add_to_scalars() {
    let a = Tensor::from_scalar(Scalar::Float(1.5), Kind::Double, "a", Device::Cpu, false).unwrap();
    let b = Tensor::from_scalar(Scalar::Int(2), Kind::Int64, "b", Device::Cpu, false).unwrap();
    let sum = a.add(&b).unwrap();
    assert_eq!(sum.item(), Ok(Scalar::Float(3.5)));
    assert_eq!(sum.label(), "a");
    assert_eq!(a.sub(&b).unwrap().item(), Ok(Scalar::Float(-0.5)));
}

#[test]
fn scaling_scales_the_norm() {
    let _cache = TestCacheGuard::new();
    for indices in [u1_indices(), su2_indices()] {
        let tensor = random(&indices, Kind::Double, 9);
        let norm = tensor.norm().unwrap();
        let cases = [
            (Scalar::Int(-3), 3.0, Kind::Double),
            (Scalar::Float(0.5), 0.5, Kind::Double),
            (Scalar::Bool(false), 0.0, Kind::Double),
            (
                Scalar::Complex { re: 3.0, im: 4.0 },
                5.0,
                Kind::ComplexDouble,
            ),
        ];
        for (scalar, factor, kind) in cases {
            let scaled = tensor.mul(scalar).unwrap();
            assert_eq!(scaled.kind(), kind);
            assert_close(scaled.norm().unwrap(), factor * norm);
        }
        assert_same_content(
            &tensor.neg().unwrap(),
            &tensor.mul(Scalar::Int(-1)).unwrap(),
        );
    }
}

#[test]
fn integer_tensors_widen_under_a_float() {
    let tensor = Tensor::zeros(&u1_indices(), Kind::Int64, None, Device::Cpu, false).unwrap();
    assert_eq!(tensor.mul(Scalar::Int(2)).unwrap().kind(), Kind::Int64);
    assert_eq!(tensor.mul(Scalar::Float(0.5)).unwrap().kind(), Kind::Float);
    assert_eq!(tensor.mul(Scalar::Bool(true)).unwrap().kind(), Kind::Int64);
}

#[test]
fn generic_norms_are_those_of_the_contents() {
    let _cache = TestCacheGuard::new();
    let tensor = random(&su2_indices(), Kind::ComplexDouble, 10);
    assert_close(tensor.norm().unwrap(), content_norm(&tensor));
}

// ----------------------------------------------------------------------
//   Structural operations
// ----------------------------------------------------------------------

#[test]
fn conjugation_is_an_involution() {
    let _cache = TestCacheGuard::new();
    for indices in [u1_indices(), su2_indices()] {
        let tensor = random(&indices, Kind::ComplexDouble, 11);
        let conjugate = tensor.conj().unwrap();
        for (index, flipped) in tensor.indices().iter().zip(conjugate.indices()) {
            assert_eq!(flipped.direction(), index.direction().reverse());
        }
        assert_close(conjugate.norm().unwrap(), tensor.norm().unwrap());
        assert!(conjugate.conj().unwrap().equal(&tensor).unwrap());
    }
}

#[test]
fn permutations_round_trip() {
    let _cache = TestCacheGuard::new();
    for indices in [u1_indices(), su2_indices()] {
        let tensor = random(&indices, Kind::Double, 12);
        for order in permutations(3) {
            let permuted = tensor.permute(&order).unwrap();
            for (position, &axis) in order.iter().enumerate() {
                assert_eq!(permuted.indices()[position], tensor.indices()[axis]);
            }
            assert_close(permuted.norm().unwrap(), tensor.norm().unwrap());
            let restored = permuted.permute(&inverse(&order)).unwrap();
            assert_same_content(&restored, &tensor);
        }
        assert_same_content(&tensor.transpose().unwrap().transpose().unwrap(), &tensor);
    }
}

#[test]
fn inverting_twice_restores_the_indices() {
    let _cache = TestCacheGuard::new();
    for indices in [u1_indices(), su2_indices()] {
        let tensor = random(&indices, Kind::Double, 13);
        let mut inverted = tensor.clone();
        inverted.invert(&[0, 2]).unwrap();
        assert_eq!(inverted.indices()[0], tensor.indices()[0].dual().unwrap());
        assert_eq!(inverted.indices()[1], tensor.indices()[1]);
        inverted.invert(&[2, 0]).unwrap();
        assert_eq!(inverted.indices(), tensor.indices());
        assert_close(inverted.norm().unwrap(), tensor.norm().unwrap());
    }
}

#[test]
fn trivial_indices_insert_and_squeeze_away() {
    let _cache = TestCacheGuard::new();
    for indices in [u1_indices(), su2_indices()] {
        let tensor = random(&indices, Kind::Double, 14);
        for position in 0..=3 {
            let mut grown = tensor.clone();
            grown
                .insert_index(position, Out, Some("t".to_owned()))
                .unwrap();
            assert_eq!(grown.indices().len(), 4);
            assert_eq!(grown.itags()[position], "t");
            grown.squeeze(position).unwrap();
            // The weights of a generic tensor go through the coefficients
            // of an edge added and removed, exact only up to rounding.
            assert_eq!(grown.indices(), tensor.indices());
            assert_eq!(grown.itags(), tensor.itags());
            assert_same_content(&grown, &tensor);
        }
    }
}

#[test]
fn regularization_preserves_the_contents() {
    let _cache = TestCacheGuard::new();
    let two = su2_indices()[..2].to_vec();
    let group = SymmetryGroup::from(SU2Group);
    let two = vec![two[0].clone(), index(Out, &group, &ints(&[(0, 2), (1, 3)]))];
    for indices in [two, su2_indices()] {
        let tensor = random(&indices, Kind::Double, 15)
            .mul(Scalar::Float(3.0))
            .unwrap();
        let mut regular = tensor.clone();
        regular.regularize(DEFAULT_CUTOFF).unwrap();
        assert_same_content(&regular, &tensor);
        for (key, bridge) in regular.intw().unwrap() {
            let weights = bridge.weights();
            if indices.len() == 2 {
                let Charge::Int(two_j) = key[0] else { panic!() };
                let target = f64::from(i32::try_from(two_j + 1).unwrap()).sqrt();
                assert!(weights.allclose(&weights.full_like(target), RTOL, ATOL, false));
            } else {
                let norms = weights.linalg_norm(2.0, 1_i64, false, None::<Kind>);
                assert!(norms.allclose(&norms.ones_like(), RTOL, ATOL, false));
            }
        }
    }
}

#[test]
fn regularization_leaves_abelian_tensors_alone() {
    let tensor = random(&u1_indices(), Kind::Double, 16);
    let mut regular = tensor.clone();
    regular.regularize(DEFAULT_CUTOFF).unwrap();
    assert!(regular.equal(&tensor).unwrap());
}

#[test]
fn trimming_drops_negligible_blocks_and_their_sectors() {
    let _cache = TestCacheGuard::new();
    for indices in [u1_indices(), su2_indices()] {
        let mut tensor = random(&indices, Kind::Double, 17);
        let dropped = tensor.sorted_keys()[0].clone();
        let _ = tensor.data_mut()[&dropped].zero_();
        let kept = tensor.data().len() - 1;
        tensor.trim_zero_blocks(None).unwrap();
        assert_eq!(tensor.data().len(), kept);
        assert!(!tensor.data().contains_key(&dropped));
        if let Some(intw) = tensor.intw() {
            assert_eq!(intw.len(), kept);
        }
        let mut pruned = tensor.clone();
        pruned.normalize_sectors().unwrap();
        assert_eq!(pruned.indices(), tensor.indices());
    }
}

#[test]
fn trimming_everything_keeps_the_indices() {
    let mut tensor = Tensor::zeros(&u1_indices(), Kind::Double, None, Device::Cpu, false).unwrap();
    let indices = tensor.indices().to_vec();
    tensor.trim_zero_blocks(Some(1.0)).unwrap();
    assert!(tensor.data().is_empty());
    assert_eq!(tensor.indices(), indices);
}

// ----------------------------------------------------------------------
//   Dtype, device, and autograd
// ----------------------------------------------------------------------

#[test]
fn real_and_imaginary_parts_rebuild_the_tensor() {
    let _cache = TestCacheGuard::new();
    for indices in [u1_indices(), su2_indices()] {
        let tensor = random(&indices, Kind::ComplexDouble, 18);
        let (real, imag) = (tensor.real().unwrap(), tensor.imag().unwrap());
        assert_eq!(real.kind(), Kind::Double);
        assert_eq!(imag.kind(), Kind::Double);
        let rebuilt = real
            .add(&imag.mul(Scalar::Complex { re: 0.0, im: 1.0 }).unwrap())
            .unwrap();
        assert_same_content(&rebuilt, &tensor);
        assert!(real.real().unwrap().equal(&real).unwrap());
        assert_close(real.imag().unwrap().norm().unwrap(), 0.0);
    }
}

#[test]
fn casts_share_blocks_only_when_nothing_changes() {
    let _cache = TestCacheGuard::new();
    let tensor = random(&su2_indices(), Kind::Double, 19);
    let same = tensor.to(Device::Cpu, Kind::Double).unwrap();
    let cast = tensor.to(Device::Cpu, Kind::ComplexFloat).unwrap();
    for (key, block) in tensor.data() {
        assert_eq!(same.data()[key].data_ptr(), block.data_ptr());
        assert_eq!(cast.data()[key].kind(), Kind::ComplexFloat);
    }
    assert!(
        cast.intw()
            .unwrap()
            .values()
            .all(|bridge| bridge.weights().kind() == Kind::ComplexFloat)
    );
    assert!(cast.check_cast(Kind::Double).is_err());
}

#[test]
fn deep_clones_copy_the_storage() {
    let _cache = TestCacheGuard::new();
    let tensor = random(&su2_indices(), Kind::Double, 20);
    let copy = tensor.deep_clone().unwrap();
    assert!(copy.equal(&tensor).unwrap());
    for (key, block) in tensor.data() {
        assert_ne!(copy.data()[key].data_ptr(), block.data_ptr());
    }
}

#[test]
fn random_fill_redraws_every_block_in_shape() {
    let mut tensor = random(&u1_indices(), Kind::ComplexDouble, 21);
    let before = tensor.deep_clone().unwrap();
    tch::manual_seed(22);
    tensor.rand_fill(normal).unwrap();
    for (key, block) in tensor.data() {
        assert_eq!(block.size(), before.data()[key].size());
        assert_eq!(block.kind(), Kind::ComplexDouble);
        assert!(!block.equal(&before.data()[key]));
    }
}

#[test]
fn gradients_flow_to_the_blocks() {
    let mut tensor =
        Tensor::from_scalar(Scalar::Float(2.0), Kind::Double, "x", Device::Cpu, false).unwrap();
    assert!(!tensor.requires_grad());
    tensor.set_requires_grad(true).unwrap();
    assert!(tensor.requires_grad());
    let leaf = tensor.data().values().next().unwrap().shallow_clone();
    let tripled = tensor.mul(Scalar::Int(3)).unwrap();
    tripled.add(&tensor).unwrap().backward().unwrap();
    assert_close(leaf.grad().double_value(&[]), 4.0);
}

// ----------------------------------------------------------------------
//   Keys and tags
// ----------------------------------------------------------------------

#[test]
fn keys_sort_by_their_text() {
    let tensor = random(&u1_indices(), Kind::Double, 23);
    let texts: Vec<String> = tensor
        .sorted_keys()
        .iter()
        .map(|key| format!("{key:?}"))
        .collect();
    assert_eq!(texts.len(), 4);
    for (i, key) in tensor.sorted_keys().iter().enumerate() {
        assert_eq!(tensor.key(i + 1).unwrap(), key);
        assert!(tensor.block(i + 1).unwrap().equal(&tensor.data()[key]));
    }
    assert_eq!(tensor.group().unwrap(), &SymmetryGroup::from(U1Group));
}

#[test]
fn tags_rename_by_map_axes_or_all() {
    let mut tensor = random(&u1_indices(), Kind::Double, 24);
    tensor
        .retag_all(vec!["a".into(), "b".into(), "a".into()])
        .unwrap();
    tensor.retag_map(&HashMap::from([("a".to_owned(), "x".to_owned())]));
    assert_eq!(tensor.itags(), ["x", "b", "x"]);
    tensor
        .retag_axes(&[1, 0], &["y".into(), "z".into()])
        .unwrap();
    assert_eq!(tensor.itags(), ["z", "y", "x"]);
}

// ----------------------------------------------------------------------
//   Text forms
// ----------------------------------------------------------------------

/// The text of a block line of a summary, as the prototype writes it.
fn line(id: usize, rest: &str) -> String {
    format!("  {id:>4}.  {rest}")
}

/// A tensor of zeros of `indices` and `kind`.
fn zeros(indices: &[Index], kind: Kind) -> Tensor {
    Tensor::zeros(indices, kind, None, Device::Cpu, false).unwrap()
}

/// An incoming index of the sectors `sectors` and an outgoing one of `out`.
fn two(group: &SymmetryGroup, sectors: &[(Charge, i64)], out: &[(Charge, i64)]) -> Vec<Index> {
    vec![index(In, group, sectors), index(Out, group, out)]
}

/// Assert that each tensor has the summary paired with it.
fn assert_summaries(cases: Vec<(Tensor, &str)>) {
    for (tensor, expected) in cases {
        assert_eq!(tensor.summary().unwrap(), expected);
    }
}

#[test]
fn abelian_summaries_are_those_of_the_prototype() {
    let u1 = SymmetryGroup::from(U1Group);
    let z2 = SymmetryGroup::from(Z2Group);
    let product = SymmetryGroup::from(ProductGroup::new(vec![u1.clone(), z2.clone()]).unwrap());
    let pair = |a: i64, b: i64| Charge::from(vec![a, b]);

    let mut tagged = zeros(&u1_indices(), Kind::Double);
    tagged
        .retag_all(vec!["a".into(), "b".into(), "c".into()])
        .unwrap();
    let singles = ints(&[(0, 1), (1, 1)]);
    let mut entries = zeros(&two(&u1, &singles, &singles), Kind::Double);
    for (charge, value) in [(1, 2.0), (0, -0.5)] {
        let key: &[Charge] = &[Charge::Int(charge), Charge::Int(charge)];
        let _ = entries.data_mut()[key].fill_(value);
    }
    assert_summaries(vec![
        (
            tagged,
            "\n  info:  3x { 4 x 1 }  having 'A',   Tensor,  { a, b*, c }\n  data:  3-D float64 \
             (112 B)    3 x 4 x 3 => 3 x 4 x 3  @ norm = 0\n\n     1.  2x1x1   |  1x1x1   [ 0 ; 0 \
             ; 0 ]    16 B      \n     2.  2x2x2   |  1x1x1   [ 0 ; 1 ; 1 ]    64 B      \n     \
             3.  1x2x1   |  1x1x1   [ 1 ; 1 ; 0 ]    16 B      \n     4.  1x1x2   |  1x1x1   [ 1 \
             ; 2 ; 1 ]    16 B      ",
        ),
        (
            entries,
            "\n  info:  2x { 2 x 1 }  having 'A',   Tensor,  { _init_, _init_* }\n  data:  2-D \
             float64 (16 B)    2 x 2 => 2 x 2  @ norm = 2.06155\n\n     1.  1x1     |  1x1     [ \
             0 ; 0 ]     -0.5     \n     2.  1x1     |  1x1     [ 1 ; 1 ]       2.     ",
        ),
        (
            zeros(&two(&z2, &singles, &singles), Kind::ComplexDouble),
            "\n  info:  2x { 2 x 1 }  having 'Z2',   Tensor,  { _init_, _init_* }\n  data:  2-D \
             complex128 (32 B)    2 x 2 => 2 x 2  @ norm = 0\n\n     1.  1x1     |  1x1     [ 0 ; \
             0 ]     0+0i     \n     2.  1x1     |  1x1     [ 1 ; 1 ]     0+0i     ",
        ),
        (
            zeros(
                &two(
                    &product,
                    &[(pair(0, 0), 1), (pair(-1, 1), 2)],
                    &[(pair(0, 0), 1), (pair(-1, 1), 1)],
                ),
                Kind::Double,
            ),
            "\n  info:  2x { 2 x 2 }  having 'U1×Z2',   Tensor,  { _init_, _init_* }\n  data:  2-D \
             float64 (24 B)    3 x 2 => 3 x 2  @ norm = 0\n\n     1.  2x1     |  1x1     [ -1  1 \
             ; -1  1 ]    16 B      \n     2.  1x1     |  1x1     [  0  0 ;  0  0 ]       0.     ",
        ),
        (
            Tensor::new(
                two(&u1, &ints(&[(0, 1)]), &ints(&[(1, 1)])),
                vec!["_init_".into(); 2],
                Blocks::new(),
                None,
                None,
                "Tensor",
            )
            .unwrap(),
            "\n  info:  2x { 0 x 1 }  having 'A',   Tensor,  { _init_, _init_* }\n  data:  2-D \
             float64 (0 B)    0 x 0 => 0 x 0  @ norm = 0\n\n  (no sectors)",
        ),
    ]);
}

#[test]
fn generic_and_scalar_summaries_are_those_of_the_prototype() {
    let _cache = TestCacheGuard::new();
    let su2 = SymmetryGroup::from(SU2Group);
    assert_summaries(vec![
        (
            zeros(
                &two(&su2, &ints(&[(0, 1), (1, 2)]), &ints(&[(0, 1), (1, 1)])),
                Kind::Double,
            ),
            "\n  info:  2x { 2 x 1 }  having 'SU2',   Tensor,  { _init_, _init_* }\n  data:  2-D \
             float64 (24 B)    3 x 2 => 5 x 3  @ norm = 0\n\n     1.  1x1     |  1x1     [ 0 ; 0 \
             ]       0.  {+}\n     2.  2x1     |  2x2     [ 1 ; 1 ]    16 B   {+}",
        ),
        (
            Tensor::from_scalar(
                Scalar::Float(1.5),
                Kind::Double,
                "Tensor",
                Device::Cpu,
                false,
            )
            .unwrap(),
            "\n  info:  0x { 1 x 0 },   Scalar\n  data:  0-D float64 (8 B)    [ 1.5 ]",
        ),
        (
            Tensor::from_scalar(
                Scalar::Complex { re: 1.0, im: -2.0 },
                Kind::ComplexFloat,
                "Tensor",
                Device::Cpu,
                false,
            )
            .unwrap(),
            "\n  info:  0x { 1 x 0 },   Scalar\n  data:  0-D complex64 (8 B)    [ 1-2i ]",
        ),
    ]);
}

#[test]
fn summaries_list_nine_blocks_unless_told_which() {
    let group = SymmetryGroup::from(U1Group);
    let sectors: Vec<(i64, i64)> = (-5..=5).map(|q| (q, 1)).collect();
    let indices = vec![
        index(In, &group, &ints(&sectors)),
        index(Out, &group, &ints(&sectors)),
    ];
    let tensor = Tensor::zeros(&indices, Kind::Float, None, Device::Cpu, false).unwrap();

    let summary = tensor.summary().unwrap();
    let lines: Vec<&str> = summary.lines().collect();
    assert_eq!(lines.len(), 4 + 9 + 1);
    assert_eq!(
        lines[4],
        line(1, "1x1     |  1x1     [ -1 ; -1 ]       0.     ")
    );
    assert_eq!(
        lines[12],
        line(9, "1x1     |  1x1     [  3 ;  3 ]       0.     ")
    );
    assert_eq!(lines[13], "    ... (2 more)");

    let shown = tensor.summary_of(&[11, 2]).unwrap();
    let lines: Vec<&str> = shown.lines().collect();
    assert_eq!(lines.len(), 4 + 2);
    assert_eq!(
        lines[4],
        line(11, "1x1     |  1x1     [  5 ;  5 ]       0.     ")
    );
    assert_eq!(
        lines[5],
        line(2, "1x1     |  1x1     [ -2 ; -2 ]       0.     ")
    );
    assert!(tensor.summary_of(&[12]).is_err());
}

#[test]
fn single_weights_show_how_their_block_enters() {
    let _cache = TestCacheGuard::new();
    let group = SymmetryGroup::from(SU2Group);
    let indices = vec![
        index(In, &group, &ints(&[(0, 1)])),
        index(Out, &group, &ints(&[(0, 1)])),
    ];
    let last_line = |tensor: &Tensor| tensor.summary().unwrap().lines().last().unwrap().to_owned();

    let mut negative = Tensor::zeros(&indices, Kind::Double, None, Device::Cpu, false).unwrap();
    for bridge in negative.intw_mut().unwrap().values_mut() {
        *bridge = Bridge::new(bridge.cgspec().clone(), -bridge.weights()).unwrap();
    }
    assert_eq!(
        last_line(&negative),
        line(1, "1x1     |  1x1     [ 0 ; 0 ]       0.  {-}")
    );

    // A complex weight shows no sign, whatever its value.
    let complex = Tensor::zeros(&indices, Kind::ComplexDouble, None, Device::Cpu, false).unwrap();
    assert_eq!(
        last_line(&complex),
        line(1, "1x1     |  1x1     [ 0 ; 0 ]     0+0i  {✕}")
    );
}
