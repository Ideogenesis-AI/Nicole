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

//! The build is what it claims to be: versioned like the Python package, and
//! linked against a working libtorch of the recorded version.

use tch::{Device, Kind, Tensor};

/// The value of `version` in the `[project]` table of `pyproject.toml`.
fn python_package_version() -> &'static str {
    let manifest = include_str!("../../pyproject.toml");
    let project = manifest
        .split_once("[project]")
        .expect("a [project] table")
        .1;
    let line = project
        .lines()
        .find(|line| line.starts_with("version"))
        .expect("a version key in the [project] table");
    line.split('"').nth(1).expect("a quoted version")
}

#[test]
fn crate_and_python_package_share_one_version() {
    // The wheel carries both, and the two manifests are edited by hand.
    assert_eq!(nicole::VERSION, python_package_version());
}

#[test]
fn torch_version_is_a_release_triple() {
    let parts: Vec<&str> = nicole::TORCH_VERSION.split('.').collect();
    assert_eq!(parts.len(), 3, "{}", nicole::TORCH_VERSION);
    for part in parts {
        assert!(part.parse::<u32>().is_ok(), "{}", nicole::TORCH_VERSION);
    }
}

#[test]
fn libtorch_is_linked_and_computes() {
    // Reaching a kernel at all proves that the test binary found libtorch
    // without help from the environment.
    let a = Tensor::from_slice(&[1.0_f64, 2.0, 3.0, 4.0]).reshape([2, 2]);
    let b = Tensor::from_slice(&[0.0_f64, 1.0, 1.0, 0.0]).reshape([2, 2]);

    let product = a.matmul(&b);

    let expected = Tensor::from_slice(&[2.0_f64, 1.0, 4.0, 3.0]).reshape([2, 2]);
    assert!(product.equal(&expected));
}

#[test]
fn libtorch_supports_every_dtype_of_the_public_api() {
    // Nicole accepts real and complex floating dtypes in single and double
    // precision; a decomposition exercises LAPACK for each.
    for kind in [
        Kind::Float,
        Kind::Double,
        Kind::ComplexFloat,
        Kind::ComplexDouble,
    ] {
        let matrix = Tensor::eye(3, (kind, Device::Cpu));
        let (q, r) = Tensor::linalg_qr(&matrix, "reduced");
        assert_eq!(q.kind(), kind);
        assert!(
            q.matmul(&r).allclose(&matrix, 1e-6, 1e-6, false),
            "{kind:?}"
        );
    }
}
