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

//! Every preset loads its space, its operators in order, and its vacuum,
//! with the matrix elements of the prototype, and malformed requests are
//! refused.

#![allow(clippy::float_cmp, reason = "the matrix elements are exact")]

use nicole::Error;
use nicole::space::{Space, SpaceOption, load_space};
use nicole::tensor::Tensor;
use nicole::typing::{Charge, Direction, Sector};
use tch::{Device, Kind};
use yuzuha::TestCacheGuard;

const CPU: SpaceOption = SpaceOption {
    j: None,
    device: Device::Cpu,
};

fn spin(j: f64) -> SpaceOption {
    SpaceOption { j: Some(j), ..CPU }
}

fn names(space: &Space) -> Vec<&str> {
    space
        .operators
        .iter()
        .map(|(name, _)| name.as_str())
        .collect()
}

fn operator<'a>(space: &'a Space, name: &str) -> &'a Tensor {
    &space
        .operators
        .iter()
        .find(|(candidate, _)| candidate == name)
        .unwrap()
        .1
}

/// The single entry of each block of `tensor`, by key.
fn entries(tensor: &Tensor) -> Vec<(Vec<Charge>, f64)> {
    tensor
        .data()
        .iter()
        .map(|(key, block)| (key.to_vec(), block.double_value(&[])))
        .collect()
}

fn ints(charges: &[i64]) -> Vec<Charge> {
    charges.iter().copied().map(Charge::Int).collect()
}

#[test]
fn every_preset_lists_its_operators_in_order() {
    let _cache = TestCacheGuard::new();
    let cases: [(&str, &str, &[&str]); 8] = [
        ("Spin", "U1", &["Sz", "Sp", "Sm"]),
        ("Spin", "SU2", &["S"]),
        ("Ferm", "U1", &["F", "Z"]),
        ("Ferm", "Z2", &["F", "Z"]),
        ("Band", "U1,U1", &["F_up", "F_dn", "Z", "Sz", "Sp", "Sm"]),
        ("Band", "Z2, U1", &["F_up", "F_dn", "Z", "Sz", "Sp", "Sm"]),
        ("Band", "U1,SU2", &["F", "Z", "S"]),
        ("Band", "Z2,SU2", &["F", "Z", "S"]),
    ];
    for (preset, preserv, expected) in cases {
        let space = load_space(preset, preserv, &spin(0.5)).unwrap();
        assert_eq!(names(&space), expected, "{preset} {preserv}");
        assert_eq!(space.space.direction(), Direction::In);
        assert_eq!(space.vac.sectors().len(), 1);
        assert_eq!(
            space.vac.sectors()[0].charge(),
            &space.space.group().neutral()
        );
        for (_, tensor) in &space.operators {
            assert_eq!(tensor.label(), "Operator");
            assert_eq!(tensor.kind(), Kind::Double);
            assert_eq!(tensor.itags()[..2], ["_init_", "_init_"]);
        }
    }
}

#[test]
fn spin_ladders_hold_the_spherical_components() {
    let space = load_space("Spin", "U1", &spin(1.0)).unwrap();
    assert_eq!(space.space.sectors().len(), 3);
    assert_eq!(
        entries(operator(&space, "Sz")),
        [
            (ints(&[-2, -2]), -1.0),
            (ints(&[0, 0]), 0.0),
            (ints(&[2, 2]), 1.0)
        ]
    );
    // `sqrt(J(J+1) - m(m±1)) / sqrt(2)` is one for both steps of a spin one.
    assert_eq!(
        entries(operator(&space, "Sp")),
        [(ints(&[0, -2, 2]), -1.0), (ints(&[2, 0, 2]), -1.0)]
    );
    assert_eq!(
        entries(operator(&space, "Sm")),
        [(ints(&[-2, 0, -2]), 1.0), (ints(&[0, 2, -2]), 1.0)]
    );
    let half = load_space("Spin", "U1", &spin(0.5)).unwrap();
    assert_eq!(
        entries(operator(&half, "Sp")),
        [(ints(&[1, -1, 2]), -1.0 / 2.0_f64.sqrt())]
    );
    let zero = load_space("Spin", "U1", &spin(0.0)).unwrap();
    assert!(operator(&zero, "Sp").data().is_empty());
}

#[test]
fn su2_spins_split_the_reduced_matrix_element() {
    let _cache = TestCacheGuard::new();
    let space = load_space("Spin", "SU2", &spin(1.5)).unwrap();
    let s = operator(&space, "S");
    assert_eq!(entries(s), [(ints(&[3, 3, 2]), (1.5_f64 * 2.5).sqrt())]);
    let bridge = s.intw().unwrap().values().next().unwrap();
    assert_eq!(bridge.weights().double_value(&[0, 0]), 4.0_f64.sqrt());
    let zero = load_space("Spin", "SU2", &spin(0.0)).unwrap();
    assert!(operator(&zero, "S").data().is_empty());
}

#[test]
fn band_spaces_share_a_sector_where_parity_meets() {
    let _cache = TestCacheGuard::new();
    let z2u1 = load_space("Band", "Z2,U1", &CPU).unwrap();
    assert_eq!(z2u1.space.sectors()[0].dim(), 2);
    // `Sz` vanishes on the shared sector, whose block is trimmed.
    assert_eq!(operator(&z2u1, "Sz").data().len(), 2);
    let z2su2 = load_space("Band", "Z2,SU2", &CPU).unwrap();
    let dims: Vec<usize> = z2su2.space.sectors().iter().map(Sector::dim).collect();
    assert_eq!(dims, [2, 1]);
    for (_, block) in operator(&z2su2, "F").data() {
        assert_eq!(block.size().iter().product::<i64>(), 2);
    }
    let u1su2 = load_space("Band", "U1,SU2", &CPU).unwrap();
    assert_eq!(u1su2.space.sectors().len(), 3);
    assert_eq!(operator(&u1su2, "Z").data().len(), 3);
}

#[test]
fn malformed_requests_are_refused() {
    let refusal =
        |preset, preserv, option: &SpaceOption| load_space(preset, preserv, option).unwrap_err();
    assert_eq!(
        refusal("Boson", "U1", &CPU),
        Error::Value(
            "Unsupported system preset 'Boson'. Supported types: 'Spin', 'Ferm', 'Band'."
                .to_owned()
        )
    );
    for (preset, preserv) in [("Spin", "Z2"), ("Ferm", "SU2"), ("Band", "U1")] {
        let Error::Value(message) = refusal(preset, preserv, &spin(0.5)) else {
            panic!("{preset} {preserv}");
        };
        assert!(message.starts_with(&format!("Unsupported symmetry '{preserv}' for {preset}.")));
    }
    assert_eq!(
        refusal("Spin", "U1", &CPU),
        Error::Value("Option 'J' (total spin) is required for Spin systems.".to_owned())
    );
    assert_eq!(
        refusal("Spin", "SU2", &spin(-1.0)),
        Error::Value("J must be non-negative, got -1.0".to_owned())
    );
    for j in [0.3, f64::INFINITY, f64::NAN] {
        let Error::Value(message) = refusal("Spin", "U1", &spin(j)) else {
            panic!("{j}");
        };
        assert!(message.starts_with("J must be a half-integer"), "{message}");
    }
    assert!(matches!(
        refusal("Spin", "U1", &spin(1e10)),
        Error::Overflow(_)
    ));
}
