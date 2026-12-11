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

//! Contraction and trace compute the sums they stand for: the scalars of a
//! closed network do not depend on the order of the contractions, are
//! linear in each tensor, and agree with the traces of partly contracted
//! networks, for Abelian and generic groups alike.

use nicole::contract::{ContractAxes, TraceAxes, contract, trace};
use nicole::index::Index;
use nicole::tensor::Tensor;
use nicole::typing::{Direction, Scalar};
use tch::Kind;
use yuzuha::TestCacheGuard;

use super::{assert_close, number, random, su2, u1};

use Direction::{In, Out};

/// The index makers of the groups under test.
const GROUPS: [fn(Direction) -> Index; 2] = [u1, su2];

/// The closed ring `a(i, j) b(j, k) c(k, i)` of random tensors.
fn ring(make: fn(Direction) -> Index, kind: Kind, seed: i64) -> [Tensor; 3] {
    let (out, inc) = (make(Out), make(In));
    let pair = [out, inc];
    [
        random(&pair, &["i", "j"], kind, seed),
        random(&pair, &["j", "k"], kind, seed + 1),
        random(&pair, &["k", "i"], kind, seed + 2),
    ]
}

/// The scalar of the ring, contracted from the left.
fn close(a: &Tensor, b: &Tensor, c: &Tensor) -> (f64, f64) {
    let ab = contract(a, b, ContractAxes::AUTO, None).unwrap();
    number(&contract(&ab, c, ContractAxes::AUTO, None).unwrap())
}

#[test]
fn full_contraction_with_the_conjugate_is_the_squared_norm() {
    let _cache = TestCacheGuard::new();
    for make in GROUPS {
        let indices = [make(Out), make(In), make(In)];
        let tensor = random(&indices, &["i", "j", "k"], Kind::ComplexDouble, 0);
        let overlap = contract(&tensor, &tensor.conj().unwrap(), ContractAxes::AUTO, None).unwrap();
        assert!(overlap.is_scalar());
        assert_close(number(&overlap), (tensor.norm().unwrap().powi(2), 0.0));
    }
}

#[test]
fn closed_rings_contract_in_any_order() {
    let _cache = TestCacheGuard::new();
    for make in GROUPS {
        let [a, b, c] = ring(make, Kind::Double, 1);
        let bc = contract(&b, &c, ContractAxes::AUTO, None).unwrap();
        let right = number(&contract(&a, &bc, ContractAxes::AUTO, None).unwrap());
        assert_close(right, close(&a, &b, &c));
    }
}

#[test]
fn tracing_a_partial_contraction_closes_it() {
    let _cache = TestCacheGuard::new();
    for make in GROUPS {
        let [a, b, c] = ring(make, Kind::Double, 4);
        let ab = contract(&a, &b, ContractAxes::AUTO, None).unwrap();
        let open = contract(&ab, &c, ContractAxes::Pairs { a: &[1], b: &[0] }, None).unwrap();
        assert_eq!(open.itags(), ["i", "i"]);
        let traced = trace(&open, TraceAxes::AUTO).unwrap();
        assert_close(number(&traced), close(&a, &b, &c));
    }
}

#[test]
fn contraction_is_linear_in_each_tensor() {
    let _cache = TestCacheGuard::new();
    for make in GROUPS {
        let [a, b, c] = ring(make, Kind::Double, 7);
        let [other, _, _] = ring(make, Kind::Double, 10);
        let (one, two) = (close(&a, &b, &c), close(&other, &b, &c));
        let sum = close(&a.add(&other).unwrap(), &b, &c);
        assert_close(sum, (one.0 + two.0, one.1 + two.1));
        let scaled = close(&a, &b.mul(Scalar::Float(2.5)).unwrap(), &c);
        assert_close(scaled, (2.5 * one.0, 2.5 * one.1));
    }
}

#[test]
fn outer_products_multiply_the_norms() {
    let _cache = TestCacheGuard::new();
    for make in GROUPS {
        let [a, mut b, _] = ring(make, Kind::Double, 13);
        b.retag_all(vec!["l".to_owned(), "m".to_owned()]).unwrap();
        let outer = contract(&a, &b, ContractAxes::Pairs { a: &[], b: &[] }, None).unwrap();
        assert_eq!(outer.itags(), ["i", "j", "l", "m"]);
        let expected = a.norm().unwrap() * b.norm().unwrap();
        assert_close((outer.norm().unwrap(), 0.0), (expected, 0.0));
    }
}

#[test]
fn the_order_given_permutes_the_outcome() {
    let _cache = TestCacheGuard::new();
    for make in GROUPS {
        let [a, b, _] = ring(make, Kind::Double, 16);
        let permuted = contract(&a, &b, ContractAxes::AUTO, Some(&[1, 0])).unwrap();
        let product = contract(&a, &b, ContractAxes::AUTO, None).unwrap();
        assert!(permuted.equal(&product.permute(&[1, 0]).unwrap()).unwrap());
    }
}

#[test]
fn operands_promote_to_a_common_dtype() {
    let pair = [u1(Out), u1(In)];
    let a = random(&pair, &["i", "j"], Kind::Float, 19);
    let b = random(&pair, &["j", "k"], Kind::ComplexDouble, 20);
    let product = contract(&a, &b, ContractAxes::AUTO, None).unwrap();
    assert_eq!(product.kind(), Kind::ComplexDouble);
}

#[test]
fn several_pairs_trace_one_after_the_other() {
    let _cache = TestCacheGuard::new();
    for make in GROUPS {
        let indices = [make(Out), make(Out), make(In), make(In)];
        let tensor = random(&indices, &["i", "j", "i", "j"], Kind::Double, 21);
        let both = trace(&tensor, TraceAxes::Pairs(&[(0, 2), (1, 3)])).unwrap();
        let first = trace(&tensor, TraceAxes::Pairs(&[(0, 2)])).unwrap();
        let in_turn = trace(&first, TraceAxes::Pairs(&[(0, 1)])).unwrap();
        assert!(both.equal(&in_turn).unwrap());
        assert!(
            both.equal(&trace(&tensor, TraceAxes::AUTO).unwrap())
                .unwrap()
        );
    }
}
