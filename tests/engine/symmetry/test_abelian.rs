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

//! Abelian fusion is a group law with the neutral charge as identity.
//!
//! The properties hold on U(1), Z(2), and their products alike.

use super::{abelian_groups, fuse};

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
fn abelian_irreps_are_one_dimensional() {
    for (group, charges) in abelian_groups() {
        assert!(group.is_abelian(), "{}", group.name());
        for q in &charges {
            assert_eq!(group.irrep_dim(q), Ok(1), "{} {q}", group.name());
        }
    }
}
