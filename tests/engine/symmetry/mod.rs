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

//! The symmetry groups obey the algebra of their representations.
//!
//! Each property is checked on every charge of a small domain. The groups are
//! reached through [`SymmetryGroup`], as the rest of the engine reaches them.
//! The groups and domains shared by the submodules live here, with the
//! properties that hold on every group.

mod test_abelian;
mod test_product;
mod test_unitary;

use std::collections::BTreeSet;

use nicole::symmetry::{ProductGroup, SU2Group, SymmetryGroup, U1Group, Z2Group};
use nicole::typing::Charge;

/// U(1) charges around the neutral one.
const U1_CHARGES: [i64; 7] = [-3, -2, -1, 0, 1, 2, 3];

/// Every Z(2) charge.
const Z2_CHARGES: [i64; 2] = [0, 1];

/// SU(2) labels `2j` from spin 0 to spin 5/2.
const SU2_CHARGES: [i64; 6] = [0, 1, 2, 3, 4, 5];

/// The product group of the elementary groups given.
fn product(components: Vec<SymmetryGroup>) -> SymmetryGroup {
    ProductGroup::new(components).unwrap().into()
}

/// Every charge of a product group built from the given component domains.
fn product_charges(domains: &[&[i64]]) -> Vec<Charge> {
    let mut tuples: Vec<Vec<i64>> = vec![Vec::new()];
    for domain in domains {
        tuples = tuples
            .iter()
            .flat_map(|prefix| {
                domain.iter().map(move |&q| {
                    let mut tuple = prefix.clone();
                    tuple.push(q);
                    tuple
                })
            })
            .collect();
    }
    tuples.into_iter().map(Charge::from).collect()
}

/// The Abelian groups under test, each with the charges to try on it.
fn abelian_groups() -> Vec<(SymmetryGroup, Vec<Charge>)> {
    let ints = |domain: &[i64]| domain.iter().copied().map(Charge::from).collect();
    vec![
        (U1Group.into(), ints(&U1_CHARGES)),
        (Z2Group.into(), ints(&Z2_CHARGES)),
        (
            product(vec![U1Group.into(), Z2Group.into()]),
            product_charges(&[&U1_CHARGES, &Z2_CHARGES]),
        ),
        (
            product(vec![Z2Group.into(), U1Group.into(), U1Group.into()]),
            product_charges(&[&Z2_CHARGES, &[-1, 0, 1], &[-1, 0, 1]]),
        ),
    ]
}

/// The groups with multi-channel fusion under test, each with its charges.
fn unitary_groups() -> Vec<(SymmetryGroup, Vec<Charge>)> {
    vec![
        (
            SU2Group.into(),
            SU2_CHARGES.iter().copied().map(Charge::from).collect(),
        ),
        (
            product(vec![U1Group.into(), SU2Group.into()]),
            product_charges(&[&[-1, 0, 1], &[0, 1, 2, 3]]),
        ),
        (
            product(vec![Z2Group.into(), U1Group.into(), SU2Group.into()]),
            product_charges(&[&Z2_CHARGES, &[-1, 1], &[0, 1, 2]]),
        ),
    ]
}

/// Fuse two charges of an Abelian group.
fn fuse(group: &SymmetryGroup, a: &Charge, b: &Charge) -> Charge {
    group.fuse_unique(&[a.clone(), b.clone()]).unwrap()
}

/// The fusion channels of the given charges, as a set.
fn channels(group: &SymmetryGroup, qs: &[Charge]) -> BTreeSet<Charge> {
    group.fuse_channels(qs).unwrap().into_iter().collect()
}

#[test]
fn every_charge_of_the_domains_is_valid() {
    for (group, charges) in abelian_groups().into_iter().chain(unitary_groups()) {
        for q in &charges {
            assert_eq!(group.validate_charge(q), Ok(()), "{} {q}", group.name());
        }
    }
}

#[test]
fn the_dual_is_an_involution_on_valid_charges() {
    for (group, charges) in abelian_groups().into_iter().chain(unitary_groups()) {
        for q in &charges {
            let twice = group.dual(&group.dual(q).unwrap()).unwrap();
            assert_eq!(twice, *q, "{} {q}", group.name());
        }
    }
}
