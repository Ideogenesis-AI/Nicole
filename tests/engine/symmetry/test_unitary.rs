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

//! Multi-channel fusion decomposes a tensor product of irreps.
//!
//! The properties hold on SU(2) and on the products that contain it.

use std::collections::BTreeSet;

use nicole::symmetry::{SU2Group, SymmetryGroup};
use nicole::typing::Charge;

use super::{SU2_CHARGES, channels, unitary_groups};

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
