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

//! The bridges of SU(2) blocks transform as the recoupling theory says: the
//! R-symbols are unitary and compose, and every operation with an inverse
//! undoes it.
//!
//! Each property is checked on a few blocks of up to five edges, with weights
//! of several components. Every test reads its symbols through a cache of its
//! own, so the suite never touches the working cache of yuzuha.

use nicole::bridge::{Bridge, compute_rsymbol, compute_xsymbol, deserialize, serialize};
use nicole::symmetry::{SU2Group, SymmetryGroup};
use nicole::typing::{Charge, Direction};
use tch::{Device, Kind, Tensor};
use yuzuha::TestCacheGuard;

use Direction::{In, Out};

/// Tolerances for values that agree up to rounding.
const RTOL: f64 = 1e-12;
const ATOL: f64 = 1e-12;

/// Keys of SU(2) blocks that couple to a singlet, each with its directions.
fn blocks() -> Vec<(Vec<i64>, Vec<Direction>)> {
    vec![
        (vec![2, 2, 2], vec![In, In, Out]),
        (vec![1, 1, 1, 1], vec![In, In, In, Out]),
        (vec![2, 2, 2, 2], vec![In, Out, In, Out]),
        (vec![1, 1, 2, 2], vec![In, In, Out, In]),
        (vec![1, 1, 1, 1, 2], vec![In, In, In, In, Out]),
    ]
}

/// The bridge of every block in [`blocks`], with two components of distinct
/// weights.
fn bridges() -> Vec<Bridge> {
    let group = SymmetryGroup::from(SU2Group);
    blocks()
        .into_iter()
        .enumerate()
        .map(|(seed, (key, directions))| {
            let key: Vec<Charge> = key.into_iter().map(Charge::Int).collect();
            let unit =
                Bridge::from_block(&group, &key, &directions, None, Kind::Double, Device::Cpu)
                    .unwrap();
            tch::manual_seed(i64::try_from(seed).unwrap());
            let om = i64::try_from(unit.om_dimension()).unwrap();
            let weights = Tensor::randn([2, om], (Kind::Double, Device::Cpu));
            Bridge::new(unit.cgspec().clone(), weights).unwrap()
        })
        .collect()
}

/// Every permutation of `0..n`.
fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    let mut all = Vec::new();
    for shorter in permutations(n - 1) {
        for slot in 0..n {
            let mut permutation = shorter.clone();
            permutation.insert(slot, n - 1);
            all.push(permutation);
        }
    }
    all
}

/// The inverse of a permutation.
fn inverse(permutation: &[usize]) -> Vec<usize> {
    let mut inverse = vec![0; permutation.len()];
    for (position, &source) in permutation.iter().enumerate() {
        inverse[source] = position;
    }
    inverse
}

/// The identity matrix of size `n`.
fn eye(n: usize) -> Tensor {
    Tensor::eye(i64::try_from(n).unwrap(), (Kind::Double, Device::Cpu))
}

/// Whether two bridges have equal specifications and weights equal up to
/// rounding.
fn close(a: &Bridge, b: &Bridge) -> bool {
    a.cgspec() == b.cgspec() && a.weights().allclose(b.weights(), RTOL, ATOL, false)
}

#[test]
fn rsymbols_are_orthogonal() {
    let _cache = TestCacheGuard::new();
    for bridge in bridges().iter().filter(|bridge| bridge.num_external() <= 4) {
        for permutation in permutations(bridge.num_external()) {
            let (r, _) = compute_rsymbol(bridge, &permutation).unwrap();
            let identity = eye(bridge.om_dimension());
            assert!(r.matmul(&r.tr()).allclose(&identity, RTOL, ATOL, false));
            assert!(r.tr().matmul(&r).allclose(&identity, RTOL, ATOL, false));
        }
    }
}

#[test]
fn the_rsymbol_of_the_identity_permutation_is_the_identity() {
    let _cache = TestCacheGuard::new();
    for bridge in bridges() {
        let identity: Vec<usize> = (0..bridge.num_external()).collect();
        let (r, permuted) = compute_rsymbol(&bridge, &identity).unwrap();
        assert!(r.allclose(&eye(bridge.om_dimension()), RTOL, ATOL, false));
        assert_eq!(&permuted, bridge.cgspec());
    }
}

#[test]
fn a_permutation_followed_by_its_inverse_recouples_nothing() {
    let _cache = TestCacheGuard::new();
    for bridge in bridges().iter().filter(|bridge| bridge.num_external() <= 4) {
        for permutation in permutations(bridge.num_external()) {
            let (r, permuted) = compute_rsymbol(bridge, &permutation).unwrap();
            let moved = Bridge::new(permuted, bridge.weights().matmul(&r)).unwrap();
            let (back, restored) = compute_rsymbol(&moved, &inverse(&permutation)).unwrap();
            assert_eq!(&restored, bridge.cgspec());
            assert!(
                r.matmul(&back)
                    .allclose(&eye(bridge.om_dimension()), RTOL, ATOL, false)
            );
        }
    }
}

#[test]
fn removing_an_inserted_neutral_edge_restores_the_bridge() {
    let _cache = TestCacheGuard::new();
    for bridge in bridges() {
        for position in 0..bridge.num_external() {
            for direction in [In, Out] {
                let widened = bridge.insert_edge(position, direction).unwrap();
                assert_eq!(widened.num_external(), bridge.num_external() + 1);
                assert_eq!(widened.om_dimension(), bridge.om_dimension());
                let edge = &widened.cgspec().edges[position];
                assert_eq!(edge.j.twice(), 0);
                assert!(close(&widened.remove_edge(position).unwrap(), &bridge));
            }
        }
    }
}

#[test]
fn inserting_a_neutral_edge_preserves_the_norm_of_the_weights() {
    let _cache = TestCacheGuard::new();
    for bridge in bridges() {
        let norm = bridge.weights().norm().double_value(&[]);
        for position in 0..bridge.num_external() {
            let widened = bridge.insert_edge(position, In).unwrap();
            let widened_norm = widened.weights().norm().double_value(&[]);
            assert!((widened_norm - norm).abs() <= RTOL * norm);
        }
    }
}

#[test]
fn conjugating_twice_restores_the_bridge() {
    let _cache = TestCacheGuard::new();
    for bridge in bridges() {
        let conjugate = bridge.conj().unwrap();
        for (edge, flipped) in bridge.cgspec().edges.iter().zip(&conjugate.cgspec().edges) {
            assert_eq!(edge.j, flipped.j);
            assert_eq!(edge.dir.sign(), -flipped.dir.sign());
        }
        let phase = bridge.conj_phase().unwrap();
        assert!(conjugate.weights().equal(&(bridge.weights() * phase)));
        assert!(conjugate.conj().unwrap().equal(&bridge).unwrap());
    }
}

#[test]
fn inverting_edges_twice_restores_the_bridge() {
    let _cache = TestCacheGuard::new();
    for bridge in bridges() {
        let n = bridge.num_external();
        for positions in [vec![0], vec![n - 1], (0..n).collect()] {
            let inverted = bridge.invert_edges(&positions).unwrap();
            assert!(inverted.weights().equal(bridge.weights()));
            assert!(
                inverted
                    .invert_edges(&positions)
                    .unwrap()
                    .equal(&bridge)
                    .unwrap()
            );
        }
    }
}

#[test]
fn deserializing_the_serialized_bridge_restores_it() {
    let _cache = TestCacheGuard::new();
    for bridge in bridges() {
        let serialized = serialize(&bridge);
        let restored =
            deserialize(&serialized.edges, &serialized.weights, Device::Cpu, None).unwrap();
        assert!(restored.equal(&bridge).unwrap());
    }
}

#[test]
fn xsymbols_map_the_om_spaces_of_the_operands_to_that_of_the_outcome() {
    let _cache = TestCacheGuard::new();
    let group = SymmetryGroup::from(SU2Group);
    let spin_one = |directions: &[Direction]| {
        let key = vec![Charge::Int(2); directions.len()];
        Bridge::from_block(&group, &key, directions, None, Kind::Double, Device::Cpu).unwrap()
    };
    let a = spin_one(&[In, In, Out]);
    let b = spin_one(&[In, In, In, Out]);
    let (x, spec_c) = compute_xsymbol(&a, &b, &[2], &[0]).unwrap();
    assert_eq!(spec_c.num_external(), 5);
    let size: Vec<i64> = [a.om_dimension(), b.om_dimension(), spec_c.om_dimension()]
        .iter()
        .map(|&om| i64::try_from(om).unwrap())
        .collect();
    assert_eq!(x.size(), size);
    assert_eq!((x.kind(), x.device()), (a.kind(), a.device()));
}
