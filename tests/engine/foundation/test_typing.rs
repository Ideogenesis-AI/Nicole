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

//! The shared value types behave as plain values.

use std::collections::BTreeSet;

use nicole::Error;
use nicole::typing::{Charge, Direction, Sector};

#[test]
fn reversing_a_direction_twice_restores_it() {
    for direction in [Direction::In, Direction::Out] {
        assert_ne!(direction.reverse(), direction);
        assert_eq!(direction.reverse().reverse(), direction);
    }
}

#[test]
fn a_direction_round_trips_through_its_value() {
    for direction in [Direction::In, Direction::Out] {
        assert_eq!(Direction::from_value(direction.value()), Ok(direction));
        assert_eq!(direction.reverse().value(), -direction.value());
    }
}

#[test]
fn only_plus_and_minus_one_are_directions() {
    let valid: BTreeSet<i64> = (-3..=3)
        .filter(|&v| Direction::from_value(v).is_ok())
        .collect();
    assert_eq!(valid, BTreeSet::from([-1, 1]));
}

#[test]
fn a_sector_keeps_what_it_was_given() {
    for charge in [Charge::from(-4), Charge::from([1, 0, 3]), Charge::from([])] {
        for dim in [1, 2, 1000] {
            let sector = Sector::new(charge.clone(), dim).unwrap();
            assert_eq!(*sector.charge(), charge);
            assert_eq!(i64::try_from(sector.dim()), Ok(dim));
        }
    }
}

#[test]
fn a_sector_needs_a_positive_dimension() {
    for dim in [0, -1, i64::MIN] {
        assert!(
            matches!(Sector::new(Charge::from(0), dim), Err(Error::Value(_))),
            "{dim}"
        );
    }
}

#[test]
fn sectors_are_equal_exactly_when_charge_and_dimension_are() {
    let sectors = [
        Sector::new(Charge::from(1), 2).unwrap(),
        Sector::new(Charge::from(1), 3).unwrap(),
        Sector::new(Charge::from([1]), 2).unwrap(),
    ];
    for (i, a) in sectors.iter().enumerate() {
        for (j, b) in sectors.iter().enumerate() {
            assert_eq!(a == b, i == j);
        }
        assert_eq!(
            *a,
            Sector::new(a.charge().clone(), i64::try_from(a.dim()).unwrap()).unwrap()
        );
    }
}

#[test]
fn an_integer_and_a_one_entry_tuple_are_different_charges() {
    assert_ne!(Charge::from(3), Charge::from([3]));
    assert_eq!(Charge::from(3).to_string(), "3");
    assert_eq!(Charge::from([3]).to_string(), "(3,)");
}
