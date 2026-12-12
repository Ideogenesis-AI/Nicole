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

//! The block structure of a set of indices, and the arithmetic of generic
//! blocks.
//!
//! The keys of the indices are their charge combinations, each once, and
//! charge conservation agrees with the fusion of the charges. Adding and
//! compressing generic blocks preserves the tensor they stand for: the
//! contraction `data · W` of the reduced data with the weights of the bridge.

use std::collections::HashSet;

use nicole::blocks::{
    BlockKey, block_add, block_compress, charge_totals, charges_conserved, iter_admissible_keys,
    shape_for_key,
};
use nicole::bridge::Bridge;
use nicole::index::Index;
use nicole::symmetry::{SU2Group, SymmetryGroup, U1Group};
use nicole::typing::{Charge, Direction, Sector};
use tch::{Device, Kind, Tensor};
use yuzuha::TestCacheGuard;

use Direction::{In, Out};

/// Tolerances for values that agree up to rounding.
const RTOL: f64 = 1e-10;
const ATOL: f64 = 1e-12;

/// An index of `group` carrying the sectors `(charge, dim)` in order.
fn index(direction: Direction, group: &SymmetryGroup, sectors: &[(i64, i64)]) -> Index {
    let sectors = sectors
        .iter()
        .map(|&(charge, dim)| Sector::new(Charge::Int(charge), dim).unwrap())
        .collect();
    Index::new(direction, group.clone(), sectors).unwrap()
}

/// Three U(1) indices of one, two, and three sectors.
fn u1_indices() -> Vec<Index> {
    let group = SymmetryGroup::from(U1Group);
    vec![
        index(In, &group, &[(0, 2)]),
        index(Out, &group, &[(-1, 1), (1, 3)]),
        index(In, &group, &[(1, 2), (0, 1), (-1, 2)]),
    ]
}

/// The tensor a generic block stands for, the reduced data contracted with
/// the weights.
fn content(data: &Tensor, bridge: &Bridge) -> Tensor {
    data.matmul(bridge.weights())
}

/// A bridge of a spin-1/2 block with four edges, two OM dimensions, and the
/// given weights.
fn bridge(weights: &Tensor) -> Bridge {
    let key = vec![Charge::Int(1); 4];
    let unit = Bridge::from_block(
        &SU2Group.into(),
        &key,
        &[In, In, In, Out],
        None,
        Kind::Double,
        Device::Cpu,
    )
    .unwrap();
    Bridge::new(unit.cgspec().clone(), weights.shallow_clone()).unwrap()
}

/// Random values of `shape`, from `seed`.
fn random(seed: i64, shape: &[i64]) -> Tensor {
    tch::manual_seed(seed);
    Tensor::randn(shape, (Kind::Double, Device::Cpu))
}

#[test]
fn every_charge_combination_is_a_key_once() {
    let indices = u1_indices();
    for count in 0..=indices.len() {
        let subset: Vec<&Index> = indices[..count].iter().collect();
        let keys: Vec<BlockKey> = iter_admissible_keys(&subset).collect();
        let expected: usize = subset.iter().map(|index| index.sectors().len()).product();
        assert_eq!(keys.len(), expected);
        assert_eq!(keys.iter().collect::<HashSet<_>>().len(), expected);
        for key in &keys {
            for (index, charge) in subset.iter().zip(key.iter()) {
                assert!(index.sector_dim(charge).is_some());
            }
        }
    }
}

#[test]
fn the_charges_of_the_last_index_vary_fastest() {
    let indices = u1_indices();
    let all: Vec<&Index> = indices.iter().collect();
    let keys: Vec<BlockKey> = iter_admissible_keys(&all).collect();
    let last = indices[2].sectors();
    for (position, key) in keys.iter().enumerate() {
        assert_eq!(&key[2], last[position % last.len()].charge());
    }
}

#[test]
fn the_shape_of_a_key_holds_the_dimensions_of_its_sectors() {
    let indices = u1_indices();
    let all: Vec<&Index> = indices.iter().collect();
    for key in iter_admissible_keys(&all) {
        let shape = shape_for_key(&all, &key, Some(4)).unwrap();
        assert_eq!(shape.len(), all.len() + 1);
        assert_eq!(shape[all.len()], 4);
        for ((index, charge), dim) in all.iter().zip(key.iter()).zip(&shape) {
            assert_eq!(index.sector_dim(charge), Some(*dim));
        }
    }
}

#[test]
fn abelian_keys_conserve_charge_exactly_when_their_total_is_neutral() {
    let indices = u1_indices();
    let all: Vec<&Index> = indices.iter().collect();
    let mut conserving = 0;
    for key in iter_admissible_keys(&all) {
        let neutral = charge_totals(&all, &key).unwrap() == Charge::Int(0);
        assert_eq!(charges_conserved(&all, &key).unwrap(), neutral);
        conserving += usize::from(neutral);
    }
    // In 0 and In q3 against Out q2 conserve charge where q2 = q3.
    assert_eq!(conserving, 2);
}

#[test]
fn su2_keys_conserve_charge_where_their_spins_couple_to_a_singlet() {
    let group = SymmetryGroup::from(SU2Group);
    let spins = [(0, 1), (1, 1), (2, 1)];
    let indices = [
        index(In, &group, &spins),
        index(In, &group, &spins),
        index(Out, &group, &spins),
    ];
    let all: Vec<&Index> = indices.iter().collect();
    for key in iter_admissible_keys(&all) {
        let [Charge::Int(a), Charge::Int(b), Charge::Int(c)] = &key[..] else {
            panic!("SU(2) charges are integers");
        };
        let couples = (a - b).abs() <= *c && *c <= a + b && (a + b + c) % 2 == 0;
        assert_eq!(charges_conserved(&all, &key).unwrap(), couples, "{key:?}");
    }
}

#[test]
fn adding_blocks_adds_the_tensors_they_stand_for() {
    let _cache = TestCacheGuard::new();
    let data_a = random(1, &[3, 2, 1]);
    let data_b = random(2, &[3, 2, 1]);
    let weights = random(3, &[1, 2]);
    let cases = [
        // Collinear weights, merged into one component.
        (bridge(&weights), bridge(&(&weights * -2.5)), 1),
        // Independent weights, concatenated.
        (bridge(&weights), bridge(&random(4, &[1, 2])), 2),
    ];
    for (bridge_a, bridge_b, num_components) in cases {
        let (data, sum) = block_add(
            Some((&data_a, &bridge_a)),
            Some((&data_b, &bridge_b)),
            1e-12,
            1e-15,
        )
        .unwrap();
        assert_eq!(sum.num_components(), num_components);
        let expected = content(&data_a, &bridge_a) + content(&data_b, &bridge_b);
        assert!(content(&data, &sum).allclose(&expected, RTOL, ATOL, false));
    }
}

#[test]
fn compressing_a_block_preserves_the_tensor_it_stands_for() {
    let _cache = TestCacheGuard::new();
    let independent = random(5, &[2, 2]);
    // Four components spanning two dimensions.
    let mixing = random(6, &[4, 2]);
    let weights = mixing.matmul(&independent);
    let block = bridge(&weights);
    let data = random(7, &[3, 2, 4]);

    let (compressed, reduced) = block_compress(&data, &block, 1e-10).unwrap().unwrap();
    assert_eq!(reduced.num_components(), 2);
    assert_eq!(compressed.size(), [3, 2, 2]);
    assert!(content(&compressed, &reduced).allclose(&content(&data, &block), RTOL, ATOL, false));
    // The weights of the outcome are orthonormal rows.
    let gram = reduced.weights().matmul(&reduced.weights().tr());
    assert!(gram.allclose(
        &Tensor::eye(2, (Kind::Double, Device::Cpu)),
        RTOL,
        ATOL,
        false
    ));
    // Compressing again finds nothing to remove.
    assert!(
        block_compress(&compressed, &reduced, 1e-10)
            .unwrap()
            .is_none()
    );
}
