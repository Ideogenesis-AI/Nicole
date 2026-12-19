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

//! Integration tests of the operations: contraction, trace, Einstein
//! summation, maneuvers, reshaping, factorizations, and decompositions.

mod test_contract;
mod test_decomp;
mod test_einsum;
mod test_factorize;
mod test_identity;
mod test_maneuver;
mod test_reshape;
mod test_serialize;
mod test_space;

use nicole::index::Index;
use nicole::symmetry::{SU2Group, SymmetryGroup, U1Group};
use nicole::tensor::Tensor;
use nicole::typing::{Charge, Direction, Scalar, Sector};
use tch::{Device, Kind, Tensor as Dense};

/// Tolerances for values that agree up to rounding.
const RTOL: f64 = 1e-10;
const ATOL: f64 = 1e-12;

/// A U(1) index whose sectors admit blocks of several shapes.
fn u1(direction: Direction) -> Index {
    index(direction, U1Group.into(), &[(0, 2), (1, 1), (2, 1)])
}

/// An SU(2) index of spins `0`, `1/2`, and `1`.
fn su2(direction: Direction) -> Index {
    index(direction, SU2Group.into(), &[(0, 1), (1, 2), (2, 1)])
}

/// An index of `group` carrying the sectors `(charge, dim)` in order.
fn index(direction: Direction, group: SymmetryGroup, sectors: &[(i64, i64)]) -> Index {
    let sectors = sectors
        .iter()
        .map(|&(charge, dim)| Sector::new(Charge::Int(charge), dim).unwrap())
        .collect();
    Index::new(direction, group, sectors).unwrap()
}

/// A random tensor of `indices` tagged `itags`, from `seed`.
fn random(indices: &[Index], itags: &[&str], kind: Kind, seed: i64) -> Tensor {
    tch::manual_seed(seed);
    let itags = itags.iter().map(|&itag| itag.to_owned()).collect();
    let normal = |shape: &[i64], kind, device| {
        Ok::<_, nicole::Error>(Dense::f_randn(shape, (kind, device))?)
    };
    Tensor::random(indices, kind, Some(itags), Device::Cpu, false, normal).unwrap()
}

/// The value of a tensor without indices, as a complex number.
fn number(tensor: &Tensor) -> (f64, f64) {
    match tensor.item().unwrap() {
        Scalar::Float(value) => (value, 0.0),
        Scalar::Complex { re, im } => (re, im),
        other => panic!("not a floating-point scalar: {other:?}"),
    }
}

/// Assert that two complex numbers agree up to rounding.
fn assert_close(a: (f64, f64), b: (f64, f64)) {
    let distance = (a.0 - b.0).hypot(a.1 - b.1);
    assert!(distance <= ATOL + RTOL * b.0.hypot(b.1), "{a:?} != {b:?}");
}
