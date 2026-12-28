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

//! The bare factorizations give back what they factorize: an SVD and a QR
//! decomposition multiply back to their tensor through isometric factors, an
//! eigendecomposition solves its eigenvalue equation, and a truncation keeps
//! what its criteria select and reports what it discards. An SVD that does
//! not converge climbs the fallback ladder, logging each step.

use nicole::Error;
use nicole::bridge::Bridge;
use nicole::contract::{ContractAxes, contract};
use nicole::factorize::{
    EIG_BOND_TAG, Eig, EigOrder, QR_BOND_TAG, RsvdParams, Svd, SvdEngine, Truncation, eig, qr, svd,
};
use nicole::index::Index;
use nicole::maneuver::{allclose, diag};
use nicole::symmetry::{SU2Group, U1Group};
use nicole::tensor::{Blocks, Tensor};
use nicole::typing::{Axis, Direction};
use tch::{Device, Kind, Tensor as Dense};
use yuzuha::TestCacheGuard;

use super::{ATOL, RTOL, random, su2, u1};

use Direction::{In, Out};

/// A sink for the reports of the fallback ladder that drops them.
fn quiet(_: &str) {}

fn position(axis: usize) -> Axis {
    Axis::Position(axis)
}

fn close(a: &Tensor, b: &Tensor) -> bool {
    allclose(a, b, RTOL, ATOL).unwrap()
}

fn tags(a: &str, b: &str) -> [String; 2] {
    [a.to_owned(), b.to_owned()]
}

/// A random tensor of three indices, tagged `i`, `j`, and `k`.
fn three(make: fn(Direction) -> Index, kind: Kind, seed: i64) -> Tensor {
    random(
        &[make(Out), make(In), make(In)],
        &["i", "j", "k"],
        kind,
        seed,
    )
}

/// A random square matrix of an index and its flip, tagged `a` at both
/// ends.
fn square(make: fn(Direction) -> Index, kind: Kind, seed: i64) -> Tensor {
    let index = make(Out);
    random(&[index.clone(), index.flip()], &["a", "a"], kind, seed)
}

/// The Hermitian matrix of a square matrix plus its adjoint.
fn hermitian(matrix: &Tensor) -> Tensor {
    matrix
        .add(&matrix.conj().unwrap().permute(&[1, 0]).unwrap())
        .unwrap()
}

/// The exact SVD of a tensor at `axis`, with its report.
fn exact(tensor: &Tensor, axis: usize, trunc: &Truncation) -> Svd {
    svd(
        tensor,
        &position(axis),
        trunc,
        SvdEngine::Exact,
        true,
        &mut quiet,
    )
    .unwrap()
}

/// The values of every block, in the order of the blocks.
fn values(blocks: &Blocks) -> Vec<f64> {
    blocks
        .values()
        .flat_map(|block| {
            Vec::<f64>::try_from(block.to_device(Device::Cpu).to_kind(Kind::Double)).unwrap()
        })
        .collect()
}

/// The values of every block, from the largest to the smallest.
fn descending(blocks: &Blocks) -> Vec<f64> {
    let mut values = values(blocks);
    values.sort_by(|a, b| b.total_cmp(a));
    values
}

/// The diagonal matrix of `values` on the bond at `axis` of `factor`.
fn diagonal(values: &Blocks, factor: &Tensor, axis: usize, itags: Option<[String; 2]>) -> Tensor {
    diag(values, &factor.indices()[axis], itags, None, Device::Cpu).unwrap()
}

/// The product of the factors of an SVD, of the left index and the others.
fn product(svd: &Svd) -> Tensor {
    let s = diagonal(&svd.s, &svd.u, 1, None);
    let us = contract(&svd.u, &s, ContractAxes::AUTO, None).unwrap();
    contract(&us, &svd.vh, ContractAxes::AUTO, None).unwrap()
}

/// A tensor with the axis `axis` moved to the front.
fn to_front(tensor: &Tensor, axis: usize) -> Tensor {
    let n = tensor.indices().len();
    let order: Vec<usize> = std::iter::once(axis)
        .chain((0..n).filter(|&k| k != axis))
        .collect();
    tensor.permute(&order).unwrap()
}

/// The identity of `kind` between the flip of `bond` and `bond`, tagged
/// `itag` at both ends.
fn identity_on(bond: &Index, itag: &str, kind: Kind) -> Tensor {
    let ones = bond
        .sectors()
        .iter()
        .map(|sector| {
            let charge = sector.charge().clone();
            let size = i64::try_from(sector.dim()).unwrap();
            let block = Dense::ones([size], (Kind::Double, Device::Cpu));
            (vec![charge.clone(), charge].into_boxed_slice(), block)
        })
        .collect();
    diag(&ones, bond, Some(tags(itag, itag)), Some(kind), Device::Cpu).unwrap()
}

/// Assert that a factor whose bond is its last axis is an isometry.
fn assert_isometric_left(left: &Tensor) {
    let n = left.indices().len();
    let rows: Vec<usize> = (0..n - 1).collect();
    let pairs = ContractAxes::Pairs { a: &rows, b: &rows };
    let gram = contract(&left.conj().unwrap(), left, pairs, None).unwrap();
    let identity = identity_on(&left.indices()[n - 1], &left.itags()[n - 1], left.kind());
    assert!(close(&gram, &identity));
}

/// Assert that a factor whose bond is its first axis is a coisometry.
fn assert_isometric_right(right: &Tensor) {
    let columns: Vec<usize> = (1..right.indices().len()).collect();
    let pairs = ContractAxes::Pairs {
        a: &columns,
        b: &columns,
    };
    let gram = contract(right, &right.conj().unwrap(), pairs, None).unwrap();
    let identity = identity_on(&right.indices()[0].flip(), &right.itags()[0], right.kind());
    assert!(close(&gram, &identity));
}

/// The relative squared distance between two tensors.
fn relative_error(approximation: &Tensor, tensor: &Tensor) -> f64 {
    let difference = approximation.sub(tensor).unwrap().norm().unwrap();
    (difference / tensor.norm().unwrap()).powi(2)
}

// SVD

#[test]
fn svds_multiply_back_to_their_tensor_through_isometries() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        for kind in [Kind::Double, Kind::ComplexDouble] {
            let tensor = three(make, kind, 0);
            for axis in 0..3 {
                let svd = exact(&tensor, axis, &Truncation::default());
                assert!(close(&product(&svd), &to_front(&tensor, axis)));
                assert_isometric_left(&svd.u);
                assert_isometric_right(&svd.vh);
                assert_eq!(svd.u.itags()[1], "_bond_L");
                assert_eq!(svd.vh.itags()[0], "_bond_R");
                assert_eq!((svd.u.kind(), svd.vh.kind()), (kind, kind));
            }
        }
    }
}

#[test]
fn a_tag_names_the_axis_it_tags() {
    let _cache = TestCacheGuard::new();
    let tensor = three(u1, Kind::Double, 1);
    let by_tag = svd(
        &tensor,
        &Axis::Tag("j".to_owned()),
        &Truncation::default(),
        SvdEngine::Exact,
        false,
        &mut quiet,
    )
    .unwrap();
    let by_position = exact(&tensor, 1, &Truncation::default());
    assert!(by_tag.u.equal(&by_position.u).unwrap());
    assert!(by_tag.info.is_none());
}

#[test]
fn generic_tensors_of_any_gauge_give_isometric_factors() {
    let _cache = TestCacheGuard::new();
    let mut tensor = three(su2, Kind::Double, 2);
    for bridge in tensor.intw_mut().unwrap().values_mut() {
        let weights = bridge.weights().f_mul_scalar(1.5).unwrap();
        *bridge = Bridge::new(bridge.cgspec().clone(), weights).unwrap();
    }
    for axis in 0..3 {
        let svd = exact(&tensor, axis, &Truncation::default());
        assert!(close(&product(&svd), &to_front(&tensor, axis)));
        assert_isometric_right(&svd.vh);
    }
}

#[test]
fn singular_values_descend_in_the_real_precision_of_the_tensor() {
    let _cache = TestCacheGuard::new();
    for (kind, real) in [
        (Kind::Float, Kind::Float),
        (Kind::ComplexFloat, Kind::Float),
        (Kind::Double, Kind::Double),
        (Kind::ComplexDouble, Kind::Double),
    ] {
        let svd = exact(&three(su2, kind, 3), 0, &Truncation::default());
        for block in svd.s.values() {
            assert_eq!(block.kind(), real);
            let values = Vec::<f64>::try_from(block.to_kind(Kind::Double)).unwrap();
            assert!(values.windows(2).all(|pair| pair[0] >= pair[1]));
            assert!(values.iter().all(|&value| value >= 0.0));
        }
    }
}

#[test]
fn nkeep_keeps_the_largest_values_and_reports_the_weight_it_discards() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let tensor = three(make, Kind::Double, 4);
        let full = descending(&exact(&tensor, 0, &Truncation::default()).s);
        for nkeep in [1, 3, full.len()] {
            let trunc = Truncation {
                nkeep: Some(nkeep),
                thresh: None,
            };
            let svd = exact(&tensor, 0, &trunc);
            assert_eq!(descending(&svd.s), full[..nkeep]);
            let info = svd.info.as_ref().unwrap();
            assert!(info.fallbacks.is_empty());
            let error = relative_error(&product(&svd), &to_front(&tensor, 0));
            assert!((info.discarded_weight - error).abs() < 1e-12);
        }
    }
}

#[test]
fn thresh_keeps_the_values_at_least_the_bound() {
    let _cache = TestCacheGuard::new();
    let tensor = three(su2, Kind::Double, 5);
    let full = descending(&exact(&tensor, 0, &Truncation::default()).s);
    let thresh = full[full.len() / 2];
    let sifted = Truncation {
        nkeep: None,
        thresh: Some(thresh),
    };
    let kept: Vec<f64> = full
        .iter()
        .copied()
        .filter(|&value| value >= thresh)
        .collect();
    assert_eq!(descending(&exact(&tensor, 0, &sifted).s), kept);
    let both = Truncation {
        nkeep: Some(1),
        thresh: Some(thresh),
    };
    assert_eq!(descending(&exact(&tensor, 0, &both).s), full[..1]);
}

#[test]
fn keeping_nothing_leaves_an_empty_bond() {
    let _cache = TestCacheGuard::new();
    let tensor = three(u1, Kind::Double, 6);
    let trunc = Truncation {
        nkeep: Some(0),
        thresh: None,
    };
    let svd = exact(&tensor, 0, &trunc);
    assert!(svd.s.is_empty() && svd.u.data().is_empty() && svd.vh.data().is_empty());
    assert_eq!(svd.u.indices()[1].sectors(), []);
    assert!((svd.info.unwrap().discarded_weight - 1.0).abs() < 1e-12);
}

// Randomized SVD

/// The samples of a randomized SVD come from the global generator of
/// libtorch, which the tests running in parallel share, so a seed does not
/// reproduce them here; the bindings test that it does.
#[test]
fn a_randomized_svd_past_the_full_rank_is_exact() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let tensor = three(make, Kind::Double, 7);
        let trunc = Truncation {
            nkeep: Some(3),
            thresh: None,
        };
        let expected = exact(&tensor, 0, &trunc);
        let engine = SvdEngine::Random(RsvdParams::default());
        let randomized = svd(&tensor, &position(0), &trunc, engine, true, &mut quiet).unwrap();
        for (expected, actual) in values(&expected.s).iter().zip(values(&randomized.s)) {
            assert!((expected - actual).abs() < 1e-10);
        }
        let weights = (&expected.info, &randomized.info);
        let (Some(expected_info), Some(actual_info)) = weights else {
            panic!("no report");
        };
        assert!((expected_info.discarded_weight - actual_info.discarded_weight).abs() < 1e-10);
        assert!(close(&product(&randomized), &product(&expected)));
    }
}

#[test]
fn a_randomized_svd_runs_on_mps_where_it_is_available() {
    if !tch::utils::has_mps() {
        return;
    }
    let tensor = three(u1, Kind::Float, 9);
    let trunc = Truncation {
        nkeep: Some(3),
        thresh: None,
    };
    let expected = exact(&tensor, 0, &trunc);
    let on_mps = tensor.to(Device::Mps, Kind::Float).unwrap();
    let engine = SvdEngine::Random(RsvdParams::default());
    let randomized = svd(&on_mps, &position(0), &trunc, engine, true, &mut quiet).unwrap();
    for factor in [&randomized.u, &randomized.vh] {
        assert_eq!(factor.device(), Some(Device::Mps));
    }
    assert!(
        randomized
            .s
            .values()
            .all(|block| block.device() == Device::Mps)
    );
    for (expected, actual) in values(&expected.s).iter().zip(values(&randomized.s)) {
        assert!((expected - actual).abs() < 1e-4);
    }
}

#[test]
fn a_randomized_svd_without_oversampling_resolves_its_target_rank() {
    let _cache = TestCacheGuard::new();
    let tensor = three(u1, Kind::ComplexDouble, 8);
    let params = RsvdParams {
        oversample: 0,
        niter: 0,
    };
    let trunc = Truncation {
        nkeep: Some(2),
        thresh: None,
    };
    tch::manual_seed(1);
    let svd = svd(
        &tensor,
        &position(0),
        &trunc,
        SvdEngine::Random(params),
        true,
        &mut quiet,
    )
    .unwrap();
    assert_eq!(values(&svd.s).len(), 2);
    assert_isometric_left(&svd.u);
    let weight = svd.info.unwrap().discarded_weight;
    assert!((0.0..1.0).contains(&weight));
}

#[test]
fn a_randomized_svd_needs_a_target_rank() {
    let tensor = three(u1, Kind::Double, 9);
    let engine = SvdEngine::Random(RsvdParams::default());
    let trunc = Truncation {
        nkeep: None,
        thresh: Some(0.1),
    };
    let error = svd(&tensor, &position(0), &trunc, engine, false, &mut quiet).unwrap_err();
    let Error::Value(message) = error else {
        panic!("not a value error: {error:?}");
    };
    assert!(message.starts_with("engine='random' requires trunc={'nkeep': ...}"));
    assert_eq!(engine.name(), "random");
    assert_eq!(SvdEngine::Exact.name(), "exact");
}

// Fallback ladder

#[test]
fn an_svd_that_does_not_converge_climbs_the_ladder_and_logs_each_step() {
    let _cache = TestCacheGuard::new();
    // LAPACK converges on a NaN matrix of fewer than three rows or columns.
    let wide = |direction| super::index(direction, U1Group.into(), &[(0, 3), (1, 1)]);
    let mut tensor = three(wide, Kind::Double, 10);
    for block in tensor.data_mut().values_mut() {
        let _ = block.fill_(f64::NAN);
    }
    let mut messages = Vec::new();
    let mut log = |message: &str| messages.push(message.to_owned());
    let outcome = svd(
        &tensor,
        &position(0),
        &Truncation::default(),
        SvdEngine::Exact,
        true,
        &mut log,
    );
    let Err(Error::LinAlg(message)) = outcome else {
        panic!("the SVD of NaN converged: {outcome:?}");
    };
    assert!(message.starts_with("SVD failed to converge and no fallback succeeded (sector "));
    assert!(
        message.ends_with("dtype torch.float64, device cpu). Tried: linalg.svd, full_rank_rsvd.")
    );
    assert_eq!(messages.len(), 2);
    assert!(messages[0].starts_with("torch.linalg.svd did not converge (sector "));
    assert!(messages[0].ends_with("Entering the fallback ladder."));
    assert!(messages[1].starts_with("The full-rank randomized SVD also failed (sector "));
}

#[test]
fn a_weight_matrix_that_does_not_converge_is_named_so() {
    let _cache = TestCacheGuard::new();
    // Four spins 1 couple in three ways, and three components of NaN weights
    // make a weight matrix on which LAPACK does not converge.
    let spin = |direction| super::index(direction, SU2Group.into(), &[(2, 1)]);
    let indices = [spin(Out), spin(In), spin(In), spin(In)];
    let mut tensor = random(&indices, &["a", "b", "c", "d"], Kind::Double, 11);
    for block in tensor.data_mut().values_mut() {
        *block = Dense::cat(&[&*block, &*block, &*block], -1);
    }
    for bridge in tensor.intw_mut().unwrap().values_mut() {
        let weights = Dense::full([3, 3], f64::NAN, (Kind::Double, Device::Cpu));
        *bridge = Bridge::new(bridge.cgspec().clone(), weights).unwrap();
    }
    let mut messages = Vec::new();
    let mut log = |message: &str| messages.push(message.to_owned());
    let outcome = svd(
        &tensor,
        &position(0),
        &Truncation::default(),
        SvdEngine::Exact,
        false,
        &mut log,
    );
    let Err(Error::LinAlg(message)) = outcome else {
        panic!("the SVD of NaN weights converged: {outcome:?}");
    };
    assert!(message.contains("(weight matrix, shape (3, 3), dtype torch.float64, device cpu)"));
    assert!(messages[0].starts_with("torch.linalg.svd did not converge (weight matrix, "));
}

// Refusals of the axis

#[test]
fn axes_that_name_no_single_index_are_refused() {
    let tensor = three(u1, Kind::Double, 12);
    let twice = random(&[u1(Out), u1(In)], &["i", "i"], Kind::Double, 12);
    let refusal = |tensor: &Tensor, axis: Axis| match qr(tensor, &axis) {
        Err(Error::Value(message)) => message,
        other => panic!("not refused: {other:?}"),
    };
    assert_eq!(
        refusal(&tensor, position(3)),
        "Axis index 3 out of range [0, 3)"
    );
    assert_eq!(
        refusal(&tensor, Axis::Tag("x".to_owned())),
        "itag 'x' not found in tensor"
    );
    assert_eq!(
        refusal(&twice, Axis::Tag("i".to_owned())),
        "Ambiguous axis specification: itag 'i' appears at multiple positions [0, 1]. Please \
         use integer axis instead."
    );
}

// QR

#[test]
fn qr_decompositions_multiply_back_through_an_isometry() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        for kind in [Kind::Double, Kind::ComplexFloat] {
            let tensor = three(make, kind, 13);
            for axis in 0..3 {
                let (q, r) = qr(&tensor, &position(axis)).unwrap();
                assert_eq!((q.kind(), r.kind()), (kind, kind));
                assert_eq!(
                    (q.itags()[1].as_str(), r.itags()[0].as_str()),
                    (QR_BOND_TAG, QR_BOND_TAG)
                );
                let product =
                    contract(&q, &r, ContractAxes::Pairs { a: &[1], b: &[0] }, None).unwrap();
                let tolerance = if kind == Kind::Double { RTOL } else { 1e-5 };
                assert!(
                    allclose(&product, &to_front(&tensor, axis), tolerance, tolerance).unwrap()
                );
            }
        }
    }
}

#[test]
fn the_q_factor_is_an_isometry() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let tensor = three(make, Kind::Double, 14);
        let (q, _) = qr(&tensor, &position(0)).unwrap();
        assert_isometric_left(&q);
    }
}

// Eigendecomposition

/// Assert that `U D U^dagger` gives back the Hermitian `matrix`.
fn assert_spectral(matrix: &Tensor, Eig { u, d }: &Eig) {
    let itag = &u.itags()[1];
    let d = diagonal(d, u, 1, Some(tags(itag, itag)));
    let pairs = ContractAxes::Pairs { a: &[1], b: &[0] };
    let ud = contract(u, &d, pairs, None).unwrap();
    let adjoint = u.conj().unwrap().permute(&[1, 0]).unwrap();
    assert!(close(
        &contract(&ud, &adjoint, pairs, None).unwrap(),
        matrix
    ));
}

#[test]
fn hermitian_eigendecompositions_give_back_their_matrix() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        for kind in [Kind::Double, Kind::ComplexDouble] {
            let mut matrix = hermitian(&square(make, kind, 15));
            let expected = matrix.deep_clone().unwrap();
            let eig = eig(
                &mut matrix,
                Some("e"),
                EigOrder::Ascend,
                &Truncation::default(),
                true,
            )
            .unwrap();
            assert_eq!(eig.u.itags(), ["a", "e"]);
            assert_eq!(eig.u.kind(), kind);
            assert!(eig.d.values().all(|block| block.kind() == Kind::Double));
            assert_spectral(&expected, &eig);
        }
    }
}

#[test]
fn general_eigendecompositions_solve_the_eigenvalue_equation() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let mut matrix = square(make, Kind::Float, 16);
        let eig = eig(
            &mut matrix,
            None,
            EigOrder::Ascend,
            &Truncation::default(),
            false,
        )
        .unwrap();
        assert_eq!(eig.u.itags()[1], EIG_BOND_TAG);
        assert_eq!(eig.u.kind(), Kind::ComplexDouble);
        assert!(
            eig.d
                .values()
                .all(|block| block.kind() == Kind::ComplexDouble)
        );
        let pairs = ContractAxes::Pairs { a: &[1], b: &[0] };
        let left = contract(&matrix, &eig.u, pairs, None).unwrap();
        let d = diagonal(&eig.d, &eig.u, 1, Some(tags(EIG_BOND_TAG, EIG_BOND_TAG)));
        let right = contract(&eig.u, &d, pairs, None).unwrap();
        assert!(allclose(&left, &right, 1e-5, 1e-5).unwrap());
    }
}

#[test]
fn eigenvalues_are_ordered_and_truncated_by_their_real_parts() {
    let _cache = TestCacheGuard::new();
    let matrix = hermitian(&square(u1, Kind::Double, 17));
    let spectrum = |order, trunc: Truncation| {
        let eig = eig(&mut matrix.deep_clone().unwrap(), None, order, &trunc, true).unwrap();
        for block in eig.d.values() {
            let values = Vec::<f64>::try_from(block).unwrap();
            let ordered = match order {
                EigOrder::Ascend => values.windows(2).all(|pair| pair[0] <= pair[1]),
                EigOrder::Descend => values.windows(2).all(|pair| pair[0] >= pair[1]),
            };
            assert!(ordered);
        }
        let mut values = values(&eig.d);
        values.sort_by(f64::total_cmp);
        values
    };
    let all = spectrum(EigOrder::Ascend, Truncation::default());
    let middle = all[all.len() / 2];
    let sifted = |thresh| Truncation {
        nkeep: None,
        thresh: Some(thresh),
    };
    let first = |nkeep| Truncation {
        nkeep: Some(nkeep),
        thresh: None,
    };
    let below: Vec<f64> = all
        .iter()
        .copied()
        .filter(|&value| value <= middle)
        .collect();
    let above: Vec<f64> = all
        .iter()
        .copied()
        .filter(|&value| value >= middle)
        .collect();
    assert_eq!(spectrum(EigOrder::Ascend, sifted(middle)), below);
    assert_eq!(spectrum(EigOrder::Descend, sifted(middle)), above);
    assert_eq!(spectrum(EigOrder::Ascend, first(2)), all[..2]);
    assert_eq!(spectrum(EigOrder::Descend, first(2)), all[all.len() - 2..]);
    assert_eq!(spectrum(EigOrder::Ascend, first(0)), Vec::<f64>::new());
}

#[test]
fn eigendecompositions_regularize_their_matrix_in_place() {
    let _cache = TestCacheGuard::new();
    let mut matrix = square(su2, Kind::Double, 18);
    let mut expected = matrix.deep_clone().unwrap();
    expected.regularize(nicole::tensor::DEFAULT_CUTOFF).unwrap();
    assert!(!matrix.equal(&expected).unwrap());
    eig(
        &mut matrix,
        None,
        EigOrder::Ascend,
        &Truncation::default(),
        false,
    )
    .unwrap();
    assert!(matrix.equal(&expected).unwrap());
}

#[test]
fn eigendecompositions_refuse_what_is_not_a_square_matrix() {
    let mut cube = three(u1, Kind::Double, 19);
    let mut parallel = random(&[u1(Out), u1(Out)], &["a", "b"], Kind::Double, 19);
    let refusal = |tensor: &mut Tensor| match eig(
        tensor,
        None,
        EigOrder::Ascend,
        &Truncation::default(),
        true,
    ) {
        Err(Error::Value(message)) => message,
        other => panic!("not refused: {other:?}"),
    };
    assert_eq!(
        refusal(&mut cube),
        "eig requires a square matrix, got 3 indices"
    );
    assert_eq!(
        refusal(&mut parallel),
        "Indices must have opposite directions for square matrix. Got both -1"
    );
}

#[test]
fn a_hermitian_eigendecomposition_that_does_not_converge_is_a_linalg_error() {
    let _cache = TestCacheGuard::new();
    let index = super::index(Out, U1Group.into(), &[(0, 3)]);
    let mut matrix = random(
        &[index.clone(), index.flip()],
        &["a", "a"],
        Kind::Double,
        20,
    );
    for block in matrix.data_mut().values_mut() {
        let _ = block.fill_(f64::NAN);
    }
    let outcome = eig(
        &mut matrix,
        None,
        EigOrder::Ascend,
        &Truncation::default(),
        true,
    );
    assert!(matches!(outcome, Err(Error::LinAlg(_))), "{outcome:?}");
}
