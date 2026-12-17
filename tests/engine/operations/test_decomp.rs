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

//! Every form of decomposition multiplies back to its tensor, for every flow
//! and for several axes at once; the flow sets the direction of every bond,
//! the tags name them, and the diagonal tensor of the singular values takes
//! the precision of the tensor.

use nicole::Error;
use nicole::contract::{ContractAxes, contract};
use nicole::decomp::{
    DECOMP_COLS_TAG, DECOMP_ROWS_TAG, DecompAxes, DecompMode, Decomposition, Flow, decomp,
};
use nicole::factorize::{RsvdParams, Truncation};
use nicole::index::Index;
use nicole::maneuver::{DIAGONAL_LABEL, allclose};
use nicole::tensor::Tensor;
use nicole::typing::{Axis, Direction};
use tch::Kind;
use yuzuha::TestCacheGuard;

use super::{ATOL, RTOL, random, su2, u1};

use Direction::{In, Out};

const MODES: [DecompMode; 5] = [
    DecompMode::Svd,
    DecompMode::Rsvd(RsvdParams {
        oversample: 10,
        niter: 2,
    }),
    DecompMode::Ur,
    DecompMode::Lv,
    DecompMode::Qr,
];

const FLOWS: [Flow; 3] = [Flow::Right, Flow::Left, Flow::Inward];

/// A sink for the reports of the fallback ladder that drops them.
fn quiet(_: &str) {}

/// A truncation that keeps everything, and sets the target rank of a
/// randomized SVD past the full rank of every sector.
const EVERYTHING: Truncation = Truncation {
    nkeep: Some(100),
    thresh: None,
};

fn one(axis: usize) -> DecompAxes {
    DecompAxes::One(Axis::Position(axis))
}

fn tags(a: &str, b: &str) -> [String; 2] {
    [a.to_owned(), b.to_owned()]
}

/// A random tensor of three indices, the first outgoing, tagged `i`, `j`, and
/// `k`.
fn three(make: fn(Direction) -> Index, kind: Kind, seed: i64) -> Tensor {
    random(
        &[make(Out), make(In), make(In)],
        &["i", "j", "k"],
        kind,
        seed,
    )
}

/// The decomposition of a tensor that keeps everything.
fn run(
    tensor: &Tensor,
    axes: &DecompAxes,
    mode: DecompMode,
    flow: Flow,
    itags: Option<[String; 2]>,
) -> Decomposition {
    decomp(tensor, axes, mode, flow, itags, &EVERYTHING, &mut quiet).unwrap()
}

/// The product of the factors of a decomposition, bond by bond.
fn product(decomposition: Decomposition) -> Tensor {
    let mut factors = decomposition.into_factors().into_iter();
    let first = factors.next().unwrap();
    factors.fold(first, |product, factor| {
        contract(&product, &factor, ContractAxes::AUTO, None).unwrap()
    })
}

/// The directions of the bonds of a decomposition, from left to right, at
/// both ends of each.
fn bond_directions(decomposition: &Decomposition) -> Vec<Direction> {
    let last = |tensor: &Tensor| tensor.indices().last().unwrap().direction();
    let first = |tensor: &Tensor| tensor.indices()[0].direction();
    match decomposition {
        Decomposition::Svd { u, s, vh } => vec![last(u), first(s), last(s), first(vh)],
        Decomposition::Pair { left, right } => vec![last(left), first(right)],
    }
}

/// The tags of the bonds of a decomposition, as `bond_directions` lists
/// them.
fn bond_tags(decomposition: &Decomposition) -> Vec<String> {
    let last = |tensor: &Tensor| tensor.itags().last().unwrap().clone();
    let first = |tensor: &Tensor| tensor.itags()[0].clone();
    match decomposition {
        Decomposition::Svd { u, s, vh } => vec![last(u), first(s), last(s), first(vh)],
        Decomposition::Pair { left, right } => vec![last(left), first(right)],
    }
}

// Products

#[test]
fn every_form_multiplies_back_to_its_tensor_for_every_flow() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let tensor = three(make, Kind::Double, 0);
        for axis in 0..3 {
            let order: Vec<usize> = std::iter::once(axis)
                .chain((0..3).filter(|&k| k != axis))
                .collect();
            let expected = tensor.permute(&order).unwrap();
            for mode in MODES {
                for flow in FLOWS {
                    tch::manual_seed(0);
                    let product = product(run(&tensor, &one(axis), mode, flow, None));
                    assert!(
                        allclose(&product, &expected, RTOL, ATOL).unwrap(),
                        "{mode:?} at {axis} with {flow:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn several_axes_are_merged_and_split_back() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let tensor = three(make, Kind::ComplexDouble, 1);
        let axes = DecompAxes::Many(vec![Axis::Tag("k".to_owned()), Axis::Position(0)]);
        // The merged axes keep the order of the tensor.
        let expected = tensor.permute(&[0, 2, 1]).unwrap();
        for mode in MODES {
            tch::manual_seed(0);
            let decomposition = run(&tensor, &axes, mode, Flow::Inward, None);
            let factors = decomposition.into_factors();
            assert_eq!(&factors[0].itags()[..2], ["i", "k"]);
            let internal = [DECOMP_ROWS_TAG, DECOMP_COLS_TAG];
            for factor in &factors {
                assert!(
                    !factor
                        .itags()
                        .iter()
                        .any(|itag| internal.contains(&itag.as_str()))
                );
            }
            tch::manual_seed(0);
            let product = product(run(&tensor, &axes, mode, Flow::Inward, None));
            assert!(
                allclose(&product, &expected, RTOL, ATOL).unwrap(),
                "{mode:?}"
            );
        }
    }
}

#[test]
fn truncations_pass_to_the_factorization() {
    let _cache = TestCacheGuard::new();
    let tensor = three(u1, Kind::Double, 2);
    let trunc = Truncation {
        nkeep: Some(2),
        thresh: None,
    };
    let decomposition = decomp(
        &tensor,
        &one(0),
        DecompMode::Svd,
        Flow::Inward,
        None,
        &trunc,
        &mut quiet,
    )
    .unwrap();
    let Decomposition::Svd { s, .. } = decomposition else {
        panic!("not an SVD");
    };
    assert_eq!(s.indices()[0].dim(), 2);
}

// Flows and tags

#[test]
fn the_flow_sets_the_direction_of_every_bond() {
    let _cache = TestCacheGuard::new();
    let tensor = three(u1, Kind::Double, 3);
    let expected = |mode: DecompMode, flow: Flow| -> Vec<Direction> {
        match (mode, flow) {
            (DecompMode::Svd | DecompMode::Rsvd(_), Flow::Right) => vec![Out, In, Out, In],
            (DecompMode::Svd | DecompMode::Rsvd(_), Flow::Left) => vec![In, Out, In, Out],
            (DecompMode::Svd | DecompMode::Rsvd(_), Flow::Inward) => vec![Out, In, In, Out],
            (DecompMode::Lv, Flow::Left | Flow::Inward) | (_, Flow::Left) => vec![In, Out],
            _ => vec![Out, In],
        }
    };
    // The first index is outgoing and the second incoming, so both natural
    // flows of the SVD are met.
    for axis in [0, 1] {
        for mode in MODES {
            for flow in FLOWS {
                let decomposition = run(&tensor, &one(axis), mode, flow, None);
                assert_eq!(
                    bond_directions(&decomposition),
                    expected(mode, flow),
                    "{mode:?} at {axis} with {flow:?}"
                );
            }
        }
    }
}

#[test]
fn the_bonds_are_tagged_by_side() {
    let _cache = TestCacheGuard::new();
    let tensor = three(su2, Kind::Double, 4);
    let tagged = |mode, itags| bond_tags(&run(&tensor, &one(0), mode, Flow::Inward, itags));
    let (l, r) = ("_bond_L", "_bond_R");
    assert_eq!(tagged(DecompMode::Svd, None), [l, l, r, r]);
    assert_eq!(tagged(DecompMode::Ur, None), [l, l]);
    assert_eq!(tagged(DecompMode::Lv, None), [r, r]);
    assert_eq!(tagged(DecompMode::Qr, None), [l, l]);
    assert_eq!(
        tagged(DecompMode::Svd, Some(tags("x", "y"))),
        ["x", "x", "y", "y"]
    );
    assert_eq!(tagged(DecompMode::Qr, Some(tags("x", "y"))), ["x", "x"]);
}

#[test]
fn the_singular_values_take_the_precision_of_the_tensor() {
    let _cache = TestCacheGuard::new();
    for kind in [
        Kind::Float,
        Kind::ComplexFloat,
        Kind::Double,
        Kind::ComplexDouble,
    ] {
        let tensor = three(u1, kind, 5);
        let Decomposition::Svd { u, s, vh } =
            run(&tensor, &one(0), DecompMode::Svd, Flow::Inward, None)
        else {
            panic!("not an SVD");
        };
        assert_eq!(s.label(), DIAGONAL_LABEL);
        assert_eq!((u.kind(), s.kind(), vh.kind()), (kind, kind, kind));
        let factors = run(&tensor, &one(0), DecompMode::Ur, Flow::Inward, None).into_factors();
        assert_eq!(factors[1].kind(), kind);
    }
}

#[test]
fn flows_are_read_from_their_symbols() {
    for flow in FLOWS {
        assert_eq!(Flow::from_symbol(flow.symbol()).unwrap(), flow);
    }
    assert_eq!(Flow::default(), Flow::Inward);
    assert_eq!(
        Flow::from_symbol("->"),
        Err(Error::Value(
            "Invalid flow '->'. Must be '>>', '<<', or '><'".to_owned()
        ))
    );
}

// Refusals

#[test]
fn malformed_axes_are_refused() {
    let tensor = three(u1, Kind::Double, 6);
    let refusal = |axes: &DecompAxes| {
        decomp(
            &tensor,
            axes,
            DecompMode::Svd,
            Flow::Inward,
            None,
            &EVERYTHING,
            &mut quiet,
        )
        .unwrap_err()
    };
    assert_eq!(
        refusal(&DecompAxes::Many(vec![Axis::Position(0)])),
        Error::Value("When providing a sequence of axes, must specify at least 2 axes".to_owned())
    );
    assert_eq!(
        refusal(&one(3)),
        Error::Value("Axis index 3 out of range [0, 3)".to_owned())
    );
    assert_eq!(
        refusal(&DecompAxes::Many((0..3).map(Axis::Position).collect())),
        Error::Value(
            "Cannot decompose over every axis of a tensor: at least one axis must form the \
             columns"
                .to_owned()
        )
    );
    assert_eq!(
        refusal(&DecompAxes::One(Axis::Tag("x".to_owned()))),
        Error::Value("itag 'x' not found in tensor".to_owned())
    );
}

#[test]
fn a_randomized_decomposition_needs_a_target_rank() {
    let tensor = three(u1, Kind::Double, 7);
    let mode = DecompMode::Rsvd(RsvdParams::default());
    let outcome = decomp(
        &tensor,
        &one(0),
        mode,
        Flow::Inward,
        None,
        &Truncation::default(),
        &mut quiet,
    );
    assert!(matches!(outcome, Err(Error::Value(_))));
}
