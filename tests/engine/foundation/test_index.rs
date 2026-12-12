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

//! Fusion, splitting, and union of indices obey the algebra of the charges
//! they carry.
//!
//! Each property is checked on every combination of a few indices per group,
//! in both directions.

use std::collections::BTreeMap;

use nicole::index::{Index, combine_indices, split_index, union_indices};
use nicole::symmetry::{ProductGroup, SU2Group, SymmetryGroup, U1Group, Z2Group};
use nicole::typing::{Charge, Direction, Sector};

/// Both directions.
const DIRECTIONS: [Direction; 2] = [Direction::In, Direction::Out];

/// A group, with the sectors `(charge, dim)` of each index to build of it.
type Case = (SymmetryGroup, Vec<Vec<(Charge, i64)>>);

/// An index of `group` carrying the sectors `(charge, dim)` in order.
fn index(direction: Direction, group: &SymmetryGroup, sectors: &[(Charge, i64)]) -> Index {
    let sectors = sectors
        .iter()
        .map(|(charge, dim)| Sector::new(charge.clone(), *dim).unwrap())
        .collect();
    Index::new(direction, group.clone(), sectors).unwrap()
}

/// The sectors of an index as a map, which forgets their order.
fn dim_map(index: &Index) -> BTreeMap<Charge, usize> {
    index
        .sectors()
        .iter()
        .map(|sector| (sector.charge().clone(), sector.dim()))
        .collect()
}

/// Sector lists of U(1), each a list of `(charge, dim)`.
fn u1_sectors() -> Vec<Vec<(Charge, i64)>> {
    vec![
        vec![(0.into(), 2)],
        vec![((-1).into(), 1), (1.into(), 3)],
        vec![(2.into(), 1), (0.into(), 2), ((-3).into(), 2)],
    ]
}

/// The Abelian groups under test, each with sector lists to build indices of.
fn abelian_cases() -> Vec<Case> {
    let pair = |a: i64, b: i64| Charge::from(vec![a, b]);
    vec![
        (U1Group.into(), u1_sectors()),
        (
            Z2Group.into(),
            vec![vec![(0.into(), 3)], vec![(0.into(), 1), (1.into(), 2)]],
        ),
        (
            ProductGroup::new(vec![U1Group.into(), Z2Group.into()])
                .unwrap()
                .into(),
            vec![
                vec![(pair(0, 0), 1), (pair(1, 1), 2)],
                vec![(pair(-1, 0), 2), (pair(2, 1), 1), (pair(0, 1), 1)],
            ],
        ),
    ]
}

/// The groups with multi-channel fusion under test, each with sector lists.
fn unitary_cases() -> Vec<Case> {
    let pair = |a: i64, b: i64| Charge::from(vec![a, b]);
    vec![
        (
            SU2Group.into(),
            vec![
                vec![(0.into(), 1), (1.into(), 2)],
                vec![(2.into(), 3)],
                vec![(1.into(), 1), (3.into(), 2), (4.into(), 1)],
            ],
        ),
        (
            ProductGroup::new(vec![U1Group.into(), SU2Group.into()])
                .unwrap()
                .into(),
            vec![
                vec![(pair(0, 1), 2), (pair(1, 0), 1)],
                vec![(pair(-1, 2), 1), (pair(1, 1), 3)],
            ],
        ),
    ]
}

/// The indices of each case, in both directions, one list per case.
fn indices(cases: &[Case]) -> Vec<Vec<Index>> {
    cases
        .iter()
        .map(|(group, lists)| {
            lists
                .iter()
                .flat_map(|sectors| DIRECTIONS.map(|direction| index(direction, group, sectors)))
                .collect()
        })
        .collect()
}

/// Every ordered pair of indices of one group, from each case.
fn pairs(cases: &[Case]) -> Vec<(Index, Index)> {
    indices(cases)
        .into_iter()
        .flat_map(|of_group| {
            let copy = of_group.clone();
            of_group
                .into_iter()
                .flat_map(move |a| copy.clone().into_iter().map(move |b| (a.clone(), b)))
        })
        .collect()
}

#[test]
fn fusion_multiplies_the_dimensions_of_abelian_indices() {
    for (a, b) in pairs(&abelian_cases()) {
        for direction in DIRECTIONS {
            let fused = combine_indices(direction, &[&a, &b]).unwrap();
            assert_eq!(fused.dim(), a.dim() * b.dim());
            assert_eq!(fused.num_states(), a.num_states() * b.num_states());
        }
    }
}

#[test]
fn fusion_multiplies_the_number_of_states_of_any_indices() {
    // The channels of a pair of irreps span their product, so the states are
    // preserved even where the multiplets are not.
    for (a, b) in pairs(&unitary_cases()) {
        for direction in DIRECTIONS {
            let fused = combine_indices(direction, &[&a, &b]).unwrap();
            assert_eq!(fused.num_states(), a.num_states() * b.num_states());
            assert!(fused.dim() >= a.dim() * b.dim());
        }
    }
}

#[test]
fn a_fusion_splits_back_into_its_parts() {
    for (a, b) in pairs(&abelian_cases())
        .into_iter()
        .chain(pairs(&unitary_cases()))
    {
        for direction in DIRECTIONS {
            let fused = combine_indices(direction, &[&a, &b]).unwrap();
            assert_eq!(split_index(&fused, &[&a, &b]), Ok(()));
        }
    }
}

#[test]
fn a_fusion_does_not_split_into_other_parts() {
    for (a, b) in pairs(&abelian_cases())
        .into_iter()
        .chain(pairs(&unitary_cases()))
    {
        let fused = combine_indices(Direction::Out, &[&a, &b]).unwrap();
        // A part of twice the dimension doubles every sector of the fusion.
        let doubled = index(
            a.direction(),
            a.group(),
            &a.sectors()
                .iter()
                .map(|sector| {
                    (
                        sector.charge().clone(),
                        2 * i64::try_from(sector.dim()).unwrap(),
                    )
                })
                .collect::<Vec<_>>(),
        );
        assert!(split_index(&fused, &[&doubled, &b]).is_err());
    }
}

#[test]
fn fusing_in_the_other_direction_gives_the_dual() {
    for (a, b) in pairs(&abelian_cases())
        .into_iter()
        .chain(pairs(&unitary_cases()))
    {
        let fused_out = combine_indices(Direction::Out, &[&a, &b]).unwrap();
        let fused_in = combine_indices(Direction::In, &[&a, &b]).unwrap();
        let dual = fused_out.dual().unwrap();
        assert_eq!(dual.direction(), fused_in.direction());
        assert_eq!(dim_map(&dual), dim_map(&fused_in));
    }
}

#[test]
fn a_single_index_fuses_into_itself_against_its_direction() {
    for of_group in indices(&abelian_cases())
        .iter()
        .chain(&indices(&unitary_cases()))
    {
        for a in of_group {
            if a.group().is_abelian() {
                let fused = combine_indices(a.direction().reverse(), &[a]).unwrap();
                assert_eq!(dim_map(&fused), dim_map(a));
            }
            // A trivial partner leaves the charges alone, in any group.
            let trivial = index(Direction::In, a.group(), &[(a.group().neutral(), 1)]);
            let fused = combine_indices(a.direction().reverse(), &[a, &trivial]).unwrap();
            assert_eq!(dim_map(&fused), dim_map(a));
        }
    }
}

#[test]
fn abelian_fusion_is_associative() {
    for of_group in indices(&abelian_cases()) {
        for a in &of_group {
            for b in &of_group {
                for c in &of_group {
                    let whole = combine_indices(Direction::Out, &[a, b, c]).unwrap();
                    // An outgoing fusion carries the total charge, which its
                    // flip contributes as an incoming index.
                    let ab = combine_indices(Direction::Out, &[a, b]).unwrap().flip();
                    let nested = combine_indices(Direction::Out, &[&ab, c]).unwrap();
                    assert_eq!(nested, whole);
                }
            }
        }
    }
}

#[test]
fn abelian_fusion_is_commutative() {
    for (a, b) in pairs(&abelian_cases()) {
        let ab = combine_indices(Direction::Out, &[&a, &b]).unwrap();
        let ba = combine_indices(Direction::Out, &[&b, &a]).unwrap();
        assert_eq!(ab, ba);
    }
}

#[test]
fn flip_and_dual_are_involutions() {
    for of_group in indices(&abelian_cases())
        .iter()
        .chain(&indices(&unitary_cases()))
    {
        for a in of_group {
            assert_eq!(&a.flip().flip(), a);
            assert_eq!(&a.dual().unwrap().dual().unwrap(), a);
            assert_eq!(a.dual().unwrap().num_states(), a.num_states());
        }
    }
}

#[test]
fn union_is_idempotent_and_commutative() {
    for (a, b) in pairs(&abelian_cases())
        .into_iter()
        .chain(pairs(&unitary_cases()))
    {
        assert_eq!(dim_map(&union_indices(&a, &a).unwrap()), dim_map(&a));
        // Indices of one direction whose shared charges agree in dimension.
        let b = if b.direction() == a.direction() {
            b
        } else {
            b.flip()
        };
        if let Ok(ab) = union_indices(&a, &b) {
            assert_eq!(union_indices(&b, &a).unwrap(), ab);
            let mut expected = dim_map(&a);
            expected.extend(dim_map(&b));
            assert_eq!(dim_map(&ab), expected);
        }
    }
}

#[test]
fn union_sorts_its_sectors_by_charge() {
    for (a, b) in pairs(&abelian_cases())
        .into_iter()
        .chain(pairs(&unitary_cases()))
    {
        if let Ok(ab) = union_indices(&a, &b) {
            let charges = ab.charges().collect::<Vec<_>>();
            assert!(charges.is_sorted());
        }
    }
}
