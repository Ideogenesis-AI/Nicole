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

//! Einstein summation is the composition of the operations it stands for:
//! each equation gives exactly what the traces, contractions, and
//! permutations it spells out give.

use nicole::contract::{ContractAxes, TraceAxes, contract, trace};
use nicole::einsum::einsum;
use nicole::index::Index;
use nicole::typing::Direction;
use tch::Kind;
use yuzuha::TestCacheGuard;

use super::{random, su2, u1};

use Direction::{In, Out};

/// The index makers of the groups under test.
const GROUPS: [fn(Direction) -> Index; 2] = [u1, su2];

#[test]
fn products_and_rings_are_contractions_from_the_left() {
    let _cache = TestCacheGuard::new();
    for make in GROUPS {
        let pair = [make(Out), make(In)];
        let a = random(&pair, &["i", "j"], Kind::Double, 0);
        let b = random(&pair, &["j", "k"], Kind::Double, 1);
        let c = random(&pair, &["k", "i"], Kind::Double, 2);
        let ab = contract(&a, &b, ContractAxes::AUTO, None).unwrap();
        assert!(einsum("ij,jk->ik", &[&a, &b]).unwrap().equal(&ab).unwrap());
        let abc = contract(&ab, &c, ContractAxes::AUTO, None).unwrap();
        assert!(
            einsum("ij,jk,ki->", &[&a, &b, &c])
                .unwrap()
                .equal(&abc)
                .unwrap()
        );
    }
}

#[test]
fn repeated_letters_trace_and_the_output_permutes() {
    let _cache = TestCacheGuard::new();
    for make in GROUPS {
        let indices = [make(Out), make(Out), make(In), make(In)];
        let tensor = random(&indices, &["i", "j", "i", "k"], Kind::Double, 3);
        let traced = trace(&tensor, TraceAxes::Pairs(&[(0, 2)])).unwrap();
        assert!(
            einsum("ijik->jk", &[&tensor])
                .unwrap()
                .equal(&traced)
                .unwrap()
        );
        let reordered = traced.permute(&[1, 0]).unwrap();
        assert!(
            einsum("ijik->kj", &[&tensor])
                .unwrap()
                .equal(&reordered)
                .unwrap()
        );
    }
}

#[test]
fn operands_promote_to_a_common_dtype() {
    let pair = [u1(Out), u1(In)];
    let a = random(&pair, &["i", "j"], Kind::Float, 4);
    let b = random(&pair, &["j", "k"], Kind::Double, 5);
    assert_eq!(einsum("ij,jk->ik", &[&a, &b]).unwrap().kind(), Kind::Double);
    assert_eq!(einsum("ij->ij", &[&a]).unwrap().kind(), Kind::Float);
}
