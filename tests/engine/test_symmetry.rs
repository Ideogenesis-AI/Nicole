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

// Abelian groups

#[test]
fn every_charge_of_the_domains_is_valid() {
    for (group, charges) in abelian_groups().into_iter().chain(unitary_groups()) {
        for q in &charges {
            assert_eq!(group.validate_charge(q), Ok(()), "{} {q}", group.name());
        }
    }
}

#[test]
fn abelian_fusion_is_commutative() {
    for (group, charges) in abelian_groups() {
        for a in &charges {
            for b in &charges {
                assert_eq!(
                    fuse(&group, a, b),
                    fuse(&group, b, a),
                    "{} {a} {b}",
                    group.name()
                );
            }
        }
    }
}

#[test]
fn abelian_fusion_is_associative_and_agrees_with_fusing_all_at_once() {
    for (group, charges) in abelian_groups() {
        for a in &charges {
            for b in &charges {
                for c in &charges {
                    let left = fuse(&group, &fuse(&group, a, b), c);
                    let right = fuse(&group, a, &fuse(&group, b, c));
                    let all = group
                        .fuse_unique(&[a.clone(), b.clone(), c.clone()])
                        .unwrap();
                    assert_eq!(left, right, "{} {a} {b} {c}", group.name());
                    assert_eq!(left, all, "{} {a} {b} {c}", group.name());
                }
            }
        }
    }
}

#[test]
fn the_neutral_charge_is_the_identity_of_abelian_fusion() {
    for (group, charges) in abelian_groups() {
        let neutral = group.neutral();
        assert_eq!(group.fuse_unique(&[]).unwrap(), neutral, "{}", group.name());
        for q in &charges {
            assert_eq!(fuse(&group, q, &neutral), *q, "{} {q}", group.name());
        }
    }
}

#[test]
fn a_charge_fuses_with_its_dual_to_the_neutral_charge() {
    for (group, charges) in abelian_groups() {
        for q in &charges {
            let dual = group.dual(q).unwrap();
            assert_eq!(
                fuse(&group, q, &dual),
                group.neutral(),
                "{} {q}",
                group.name()
            );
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

#[test]
fn abelian_irreps_are_one_dimensional() {
    for (group, charges) in abelian_groups() {
        assert!(group.is_abelian(), "{}", group.name());
        for q in &charges {
            assert_eq!(group.irrep_dim(q), Ok(1), "{} {q}", group.name());
        }
    }
}

#[test]
fn abelian_channel_fusion_is_the_unique_outcome() {
    // Only a product group offers both kinds of fusion.
    let group = product(vec![U1Group.into(), Z2Group.into()]);
    for a in product_charges(&[&U1_CHARGES, &Z2_CHARGES]) {
        let b = Charge::from([2, 1]);
        let unique = fuse(&group, &a, &b);
        assert_eq!(
            group.fuse_channels(&[a.clone(), b]).unwrap(),
            vec![unique],
            "{a}"
        );
    }
}

// Groups with multi-channel fusion

#[test]
fn fusion_channels_conserve_the_dimension() {
    // The tensor product of two irreps decomposes into the channels, each once.
    for (group, charges) in unitary_groups() {
        for a in &charges {
            for b in &charges {
                let total: i64 = group
                    .fuse_channels(&[a.clone(), b.clone()])
                    .unwrap()
                    .iter()
                    .map(|q| group.irrep_dim(q).unwrap())
                    .sum();
                let expected = group.irrep_dim(a).unwrap() * group.irrep_dim(b).unwrap();
                assert_eq!(total, expected, "{} {a} {b}", group.name());
            }
        }
    }
}

#[test]
fn fusion_channels_are_ascending_and_distinct() {
    for (group, charges) in unitary_groups() {
        for a in &charges {
            for b in &charges {
                let listed = group.fuse_channels(&[a.clone(), b.clone()]).unwrap();
                assert!(
                    listed.is_sorted_by(|x, y| x < y),
                    "{} {a} {b}",
                    group.name()
                );
            }
        }
    }
}

#[test]
fn channel_fusion_is_commutative() {
    for (group, charges) in unitary_groups() {
        for a in &charges {
            for b in &charges {
                assert_eq!(
                    group.fuse_channels(&[a.clone(), b.clone()]),
                    group.fuse_channels(&[b.clone(), a.clone()]),
                    "{} {a} {b}",
                    group.name()
                );
            }
        }
    }
}

#[test]
fn channel_fusion_is_associative() {
    // Fusing the first two charges and then the third reaches exactly the
    // channels of fusing all three at once, along any of the intermediates.
    for (group, charges) in unitary_groups() {
        for a in &charges {
            for b in &charges {
                for c in &charges {
                    let stepwise: BTreeSet<Charge> = channels(&group, &[a.clone(), b.clone()])
                        .into_iter()
                        .flat_map(|ab| channels(&group, &[ab, c.clone()]))
                        .collect();
                    let all = channels(&group, &[a.clone(), b.clone(), c.clone()]);
                    assert_eq!(stepwise, all, "{} {a} {b} {c}", group.name());
                }
            }
        }
    }
}

#[test]
fn the_neutral_charge_is_the_identity_of_channel_fusion() {
    for (group, charges) in unitary_groups() {
        let neutral = group.neutral();
        assert_eq!(group.fuse_channels(&[]).unwrap(), vec![neutral.clone()]);
        for q in &charges {
            let listed = group.fuse_channels(&[q.clone(), neutral.clone()]).unwrap();
            assert_eq!(listed, vec![q.clone()], "{} {q}", group.name());
        }
    }
}

#[test]
fn a_charge_and_its_dual_can_fuse_to_the_neutral_charge() {
    for (group, charges) in unitary_groups() {
        for q in &charges {
            let dual = group.dual(q).unwrap();
            let listed = channels(&group, &[q.clone(), dual]);
            assert!(listed.contains(&group.neutral()), "{} {q}", group.name());
        }
    }
}

#[test]
fn su2_irreps_have_dimension_two_j_plus_one() {
    let group = SymmetryGroup::from(SU2Group);
    assert!(!group.is_abelian());
    for two_j in SU2_CHARGES {
        assert_eq!(group.irrep_dim(&two_j.into()), Ok(two_j + 1), "{two_j}");
    }
}

#[test]
fn a_product_irrep_is_the_tensor_product_of_its_components() {
    let group = product(vec![U1Group.into(), Z2Group.into(), SU2Group.into()]);
    for q in product_charges(&[&[-2, 5], &Z2_CHARGES, &SU2_CHARGES]) {
        let Charge::Tuple(entries) = &q else {
            panic!("a product charge is a tuple")
        };
        assert_eq!(group.irrep_dim(&q), Ok(entries[2] + 1), "{q}");
    }
}
