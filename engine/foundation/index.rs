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

//! Symmetry-aware tensor indices, and their fusion, splitting, and union.
//!
//! Mirrors `nicole.proto.index`, with the summary of `nicole.proto.display`
//! that an index prints as. Two orders matter to alignment, and both are the
//! prototype's:
//!
//! - [`combine_indices`] sorts the fused sectors by the text of their charges,
//!   so `-1` precedes `-2` and `10` precedes `2`.
//! - [`union_indices`] sorts the merged sectors by their charges, numerically
//!   or lexicographically.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::symmetry::SymmetryGroup;
use crate::typing::{Charge, Direction, Sector};
use crate::{Error, Result};

/// The error for a charge an index would carry twice.
pub(crate) fn duplicate_charge(charge: &Charge) -> Error {
    Error::Value(format!("Duplicate sector charge {charge} in index"))
}

/// The error for a dimension that leaves the address space.
fn dimension_overflow() -> Error {
    Error::Overflow("index dimension exceeds the platform's address space".to_owned())
}

/// A tensor index: a direction, a symmetry group, and the charge sectors the
/// index carries.
///
/// Every sector charge belongs to the group, and no charge appears twice,
/// which [`Index::new`] enforces.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Index {
    direction: Direction,
    group: SymmetryGroup,
    sectors: Box<[Sector]>,
    dim: usize,
    num_states: usize,
}

impl Index {
    /// An index of the given direction and group, carrying `sectors` in order.
    ///
    /// # Errors
    ///
    /// The group's [`Error::Type`] or [`Error::Value`] for a charge outside
    /// it, [`Error::Value`] for a charge carried twice, and [`Error::Overflow`]
    /// when the dimension or the number of states leaves the address space.
    pub fn new(direction: Direction, group: SymmetryGroup, sectors: Vec<Sector>) -> Result<Self> {
        let mut seen: HashSet<&Charge> = HashSet::with_capacity(sectors.len());
        let mut dim: usize = 0;
        let mut num_states: usize = 0;
        for sector in &sectors {
            let charge = sector.charge();
            group.validate_charge(charge)?;
            if !seen.insert(charge) {
                return Err(duplicate_charge(charge));
            }
            let irrep_dim =
                usize::try_from(group.irrep_dim(charge)?).map_err(|_| dimension_overflow())?;
            dim = dim
                .checked_add(sector.dim())
                .ok_or_else(dimension_overflow)?;
            num_states = sector
                .dim()
                .checked_mul(irrep_dim)
                .and_then(|states| num_states.checked_add(states))
                .ok_or_else(dimension_overflow)?;
        }
        Ok(Self {
            direction,
            group,
            sectors: sectors.into_boxed_slice(),
            dim,
            num_states,
        })
    }

    /// The orientation of the index.
    #[must_use]
    pub const fn direction(&self) -> Direction {
        self.direction
    }

    /// The symmetry group of the index.
    #[must_use]
    pub const fn group(&self) -> &SymmetryGroup {
        &self.group
    }

    /// The charge sectors of the index, in order.
    #[must_use]
    pub const fn sectors(&self) -> &[Sector] {
        &self.sectors
    }

    /// The total dimension, the sum of the sector dimensions.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// The number of physical states, each sector dimension weighted by the
    /// dimension of its irreducible representation.
    #[must_use]
    pub const fn num_states(&self) -> usize {
        self.num_states
    }

    /// The charges of the sectors, in order.
    pub fn charges(&self) -> impl Iterator<Item = &Charge> {
        self.sectors.iter().map(Sector::charge)
    }

    /// The dimension of the sector carrying `charge`, if the index has one.
    #[must_use]
    pub fn sector_dim(&self, charge: &Charge) -> Option<usize> {
        self.sectors
            .iter()
            .find(|sector| sector.charge() == charge)
            .map(Sector::dim)
    }

    /// The index with its direction reversed and its sectors untouched.
    #[must_use]
    pub fn flip(&self) -> Self {
        Self {
            direction: self.direction.reverse(),
            ..self.clone()
        }
    }

    /// The dual index: direction reversed, and every charge conjugated.
    ///
    /// # Errors
    ///
    /// [`Error::Overflow`] when a dual charge leaves the range of `i64`, and
    /// any error of [`Index::new`] on the conjugated sectors.
    pub fn dual(&self) -> Result<Self> {
        let sectors = self
            .sectors
            .iter()
            .map(|sector| {
                Ok(Sector::from_parts(
                    self.group.dual(sector.charge())?,
                    sector.dim(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Self::new(self.direction.reverse(), self.group.clone(), sectors)
    }

    /// The summary an index prints as: the group and direction, then a table
    /// of charges and dimensions.
    #[must_use]
    pub fn summary(&self) -> String {
        let sign = match self.direction {
            Direction::Out => '-',
            Direction::In => '+',
        };
        let header = format!("\n  Index having '{}' with {sign}\n", self.group.name());
        if self.sectors.is_empty() {
            return header + "\n  (no sectors)";
        }

        let charges: Vec<String> = self.charges().map(ToString::to_string).collect();
        let dims: Vec<String> = self.sectors.iter().map(|s| s.dim().to_string()).collect();
        let charge_width = charges.iter().map(String::len).max().unwrap_or(0).max(6);
        let dim_width = dims.iter().map(String::len).max().unwrap_or(0).max(4);
        // The prototype indents the rows of tuple charges further.
        let indent = if self.charges().any(|q| matches!(q, Charge::Tuple(_))) {
            "      "
        } else {
            "    "
        };

        let mut lines = vec![format!(
            "      {:>charge_width$}  {:>dim_width$}",
            "Charge", "Dims"
        )];
        for (charge, dim) in charges.iter().zip(&dims) {
            lines.push(format!(
                "{indent}{charge:>charge_width$}  {dim:>dim_width$}"
            ));
        }
        header + "\n" + &lines.join("\n")
    }
}

impl fmt::Display for Index {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.summary())
    }
}

/// The charge an index contributes to a fusion: its own for an incoming
/// index, the dual for an outgoing one.
fn contribution(index: &Index, charge: &Charge) -> Result<Charge> {
    match index.direction {
        Direction::In => Ok(charge.clone()),
        Direction::Out => index.group.dual(charge),
    }
}

/// Add `dim` to the dimension accumulated for `charge`.
fn accumulate(dims: &mut HashMap<Charge, usize>, charge: Charge, dim: usize) -> Result<()> {
    let total = dims.entry(charge).or_insert(0);
    *total = total.checked_add(dim).ok_or_else(dimension_overflow)?;
    Ok(())
}

/// Fuse indices into one, accumulating the dimensions of equal charges.
///
/// Each index contributes its charges as an incoming index would, conjugated
/// when it is outgoing, and the fused charge is conjugated back when
/// `direction` is incoming. For an Abelian group any number of indices fuse,
/// each combination of sectors to its unique outcome; otherwise exactly two
/// fuse, each pair of sectors to all of its channels. The sectors of the fused
/// index are sorted by the text of their charges.
///
/// # Errors
///
/// [`Error::Value`] when there are no indices, when their groups differ, or
/// when a group that is not Abelian is given other than two indices.
/// [`Error::Overflow`] when a charge or a dimension overflows.
pub fn combine_indices(direction: Direction, indices: &[&Index]) -> Result<Index> {
    let Some(first) = indices.first() else {
        return Err(Error::Value("No indices to combine".to_owned()));
    };
    let group = &first.group;
    if indices.iter().any(|index| index.group != *group) {
        return Err(Error::Value(
            "All indices must share the same group to combine".to_owned(),
        ));
    }
    if !group.is_abelian() && indices.len() != 2 {
        return Err(Error::Value(format!(
            "Non-Abelian group {} only supports pairwise fusion. Got {} indices, expected \
             exactly 2.",
            group.name(),
            indices.len()
        )));
    }

    let orient = |charge: Charge| match direction {
        Direction::In => group.dual(&charge),
        Direction::Out => Ok(charge),
    };
    let mut dims: HashMap<Charge, usize> = HashMap::new();
    if group.is_abelian() {
        for combination in SectorCombinations::new(indices) {
            let mut total = group.neutral();
            let mut dim: usize = 1;
            for (index, sector) in indices.iter().zip(combination) {
                let contributed = contribution(index, sector.charge())?;
                total = group.fuse_unique(&[total, contributed])?;
                dim = dim
                    .checked_mul(sector.dim())
                    .ok_or_else(dimension_overflow)?;
            }
            accumulate(&mut dims, orient(total)?, dim)?;
        }
    } else {
        let (a, b) = (indices[0], indices[1]);
        for sector_a in &a.sectors {
            for sector_b in &b.sectors {
                let charges = [
                    contribution(a, sector_a.charge())?,
                    contribution(b, sector_b.charge())?,
                ];
                let dim = sector_a
                    .dim()
                    .checked_mul(sector_b.dim())
                    .ok_or_else(dimension_overflow)?;
                for channel in group.fuse_channels(&charges)? {
                    accumulate(&mut dims, orient(channel)?, dim)?;
                }
            }
        }
    }

    let mut sectors: Vec<(String, Sector)> = dims
        .into_iter()
        .map(|(charge, dim)| (charge.to_string(), Sector::from_parts(charge, dim)))
        .collect();
    sectors.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
    Index::new(
        direction,
        group.clone(),
        sectors.into_iter().map(|(_, sector)| sector).collect(),
    )
}

/// Check that `parts` fuse back into `parent`.
///
/// The parts are fused in the direction of the parent, as [`combine_indices`]
/// fuses them, and must yield the same charges with the same dimensions, in
/// any order.
///
/// # Errors
///
/// [`Error::Value`] when the parts do not reproduce the parent, and any error
/// of [`combine_indices`] on the parts.
pub fn split_index(parent: &Index, parts: &[&Index]) -> Result<()> {
    let fused = combine_indices(parent.direction, parts)?;
    let matches = fused.sectors.len() == parent.sectors.len()
        && fused
            .sectors
            .iter()
            .all(|sector| parent.sector_dim(sector.charge()) == Some(sector.dim()));
    if matches {
        Ok(())
    } else {
        Err(Error::Value(
            "Split parts do not match parent index sectors".to_owned(),
        ))
    }
}

/// The index carrying the sectors of both `a` and `b`, sorted by charge.
///
/// # Errors
///
/// [`Error::Value`] when the indices differ in group or direction, or when a
/// charge they share has different dimensions.
pub fn union_indices(a: &Index, b: &Index) -> Result<Index> {
    if a.group != b.group {
        return Err(Error::Value(
            "Indices must have the same symmetry group".to_owned(),
        ));
    }
    if a.direction != b.direction {
        return Err(Error::Value(
            "Indices must have the same direction".to_owned(),
        ));
    }

    let mut dims: HashMap<&Charge, usize> =
        a.sectors.iter().map(|s| (s.charge(), s.dim())).collect();
    for sector in &b.sectors {
        match dims.entry(sector.charge()) {
            Entry::Occupied(entry) if *entry.get() != sector.dim() => {
                return Err(Error::Value(format!(
                    "Sector with charge {} has dimension {} in first index but {} in second",
                    sector.charge(),
                    entry.get(),
                    sector.dim()
                )));
            }
            Entry::Occupied(_) => {}
            Entry::Vacant(entry) => {
                entry.insert(sector.dim());
            }
        }
    }

    let mut sectors: Vec<Sector> = dims
        .into_iter()
        .map(|(charge, dim)| Sector::from_parts(charge.clone(), dim))
        .collect();
    sectors.sort_unstable_by(|x, y| x.charge().cmp(y.charge()));
    Index::new(a.direction, a.group.clone(), sectors)
}

/// Every combination of one sector from each index, in the order of
/// `itertools.product`: the last index varies fastest.
struct SectorCombinations<'a> {
    indices: &'a [&'a Index],
    positions: Vec<usize>,
    done: bool,
}

impl<'a> SectorCombinations<'a> {
    fn new(indices: &'a [&'a Index]) -> Self {
        Self {
            indices,
            positions: vec![0; indices.len()],
            done: indices.iter().any(|index| index.sectors.is_empty()),
        }
    }
}

impl<'a> Iterator for SectorCombinations<'a> {
    type Item = Vec<&'a Sector>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let combination = self
            .indices
            .iter()
            .zip(&self.positions)
            .map(|(index, &position)| &index.sectors[position])
            .collect();

        // Advance like an odometer, from the last index.
        self.done = true;
        for (index, position) in self.indices.iter().zip(&mut self.positions).rev() {
            *position += 1;
            if *position < index.sectors.len() {
                self.done = false;
                break;
            }
            *position = 0;
        }
        Some(combination)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symmetry::{ProductGroup, SU2Group, U1Group, Z2Group};

    fn sectors(pairs: &[(i64, usize)]) -> Vec<Sector> {
        pairs
            .iter()
            .map(|&(q, d)| Sector::from_parts(q.into(), d))
            .collect()
    }

    fn index(
        direction: Direction,
        group: impl Into<SymmetryGroup>,
        pairs: &[(i64, usize)],
    ) -> Index {
        Index::new(direction, group.into(), sectors(pairs)).unwrap()
    }

    fn dim_pairs(index: &Index) -> Vec<(Charge, usize)> {
        index
            .sectors()
            .iter()
            .map(|s| (s.charge().clone(), s.dim()))
            .collect()
    }

    #[test]
    fn construction_records_dimension_and_states() {
        let idx = index(Direction::Out, SU2Group, &[(0, 2), (2, 4), (3, 5)]);
        assert_eq!(idx.direction(), Direction::Out);
        assert_eq!(idx.group(), &SymmetryGroup::from(SU2Group));
        assert_eq!(idx.dim(), 11);
        assert_eq!(idx.num_states(), 2 + 4 * 3 + 5 * 4);
        assert_eq!(idx.sector_dim(&2.into()), Some(4));
        assert_eq!(idx.sector_dim(&1.into()), None);
        assert_eq!(
            idx.charges().cloned().collect::<Vec<_>>(),
            vec![0.into(), 2.into(), 3.into()]
        );
    }

    #[test]
    fn an_empty_index_has_no_dimension() {
        let idx = index(Direction::In, U1Group, &[]);
        assert_eq!((idx.dim(), idx.num_states()), (0, 0));
    }

    #[test]
    fn construction_validates_charges_against_the_group() {
        let error = Index::new(Direction::In, Z2Group.into(), sectors(&[(2, 1)])).unwrap_err();
        assert_eq!(error, Error::Value("Z2 charge must be 0 or 1".to_owned()));

        let error = Index::new(
            Direction::In,
            U1Group.into(),
            vec![Sector::from_parts([1].into(), 1)],
        );
        assert_eq!(
            error,
            Err(Error::Type("U1 charge must be an int".to_owned()))
        );
    }

    #[test]
    fn construction_rejects_a_charge_carried_twice() {
        let error = Index::new(Direction::In, U1Group.into(), sectors(&[(0, 1), (0, 2)]));
        assert_eq!(
            error,
            Err(Error::Value(
                "Duplicate sector charge 0 in index".to_owned()
            ))
        );
    }

    #[test]
    fn construction_reports_a_dimension_beyond_the_address_space() {
        let error = Index::new(
            Direction::In,
            U1Group.into(),
            sectors(&[(0, usize::MAX), (1, 1)]),
        );
        assert!(matches!(error, Err(Error::Overflow(_))));

        let error = Index::new(Direction::In, SU2Group.into(), sectors(&[(2, usize::MAX)]));
        assert!(matches!(error, Err(Error::Overflow(_))));

        let error = Index::new(Direction::In, SU2Group.into(), sectors(&[(i64::MAX, 1)]));
        assert!(matches!(error, Err(Error::Overflow(_))));
    }

    #[test]
    fn flip_reverses_the_direction_only() {
        let idx = index(Direction::Out, U1Group, &[(0, 2), (1, 3)]);
        let flipped = idx.flip();
        assert_eq!(flipped.direction(), Direction::In);
        assert_eq!(flipped.sectors(), idx.sectors());
    }

    #[test]
    fn dual_conjugates_the_charges_in_place() {
        let idx = index(Direction::Out, U1Group, &[(0, 2), (1, 3), (-1, 4)]);
        let dual = idx.dual().unwrap();
        assert_eq!(dual.direction(), Direction::In);
        assert_eq!(
            dim_pairs(&dual),
            vec![(0.into(), 2), ((-1).into(), 3), (1.into(), 4)]
        );
    }

    #[test]
    fn dual_reports_a_charge_without_a_dual() {
        let idx = index(Direction::Out, U1Group, &[(i64::MIN, 1)]);
        assert!(matches!(idx.dual(), Err(Error::Overflow(_))));
    }

    #[test]
    fn summary_of_an_elementary_index() {
        let idx = index(Direction::Out, U1Group, &[(-1, 12), (0, 3)]);
        assert_eq!(
            idx.to_string(),
            "\n  Index having 'U1' with -\n\n      Charge  Dims\n        -1    12\n         0     3"
        );
    }

    #[test]
    fn summary_of_a_product_index() {
        let group = ProductGroup::new(vec![U1Group.into(), Z2Group.into()]).unwrap();
        let idx = Index::new(
            Direction::In,
            group.into(),
            vec![Sector::from_parts([10, 1].into(), 2)],
        )
        .unwrap();
        assert_eq!(
            idx.summary(),
            "\n  Index having 'U1×Z2' with +\n\n       Charge  Dims\n      (10, 1)     2"
        );
    }

    #[test]
    fn summary_of_an_index_without_sectors() {
        let idx = index(Direction::In, Z2Group, &[]);
        assert_eq!(
            idx.summary(),
            "\n  Index having 'Z2' with +\n\n  (no sectors)"
        );
    }

    #[test]
    fn combining_follows_the_directions() {
        let a = index(Direction::Out, U1Group, &[(0, 2), (1, 1)]);
        let b = index(Direction::In, U1Group, &[(0, 3), (-1, 2)]);
        let fused = combine_indices(Direction::Out, &[&a, &b]).unwrap();
        // Sorted by text, so -1 precedes -2.
        assert_eq!(
            dim_pairs(&fused),
            vec![((-1).into(), 7), ((-2).into(), 2), (0.into(), 6)]
        );

        let fused = combine_indices(Direction::In, &[&a]).unwrap();
        assert_eq!(dim_pairs(&fused), vec![(0.into(), 2), (1.into(), 1)]);
    }

    #[test]
    fn combining_sorts_by_text() {
        let a = index(Direction::In, U1Group, &[(2, 1), (10, 1)]);
        let fused = combine_indices(Direction::Out, &[&a]).unwrap();
        assert_eq!(
            fused.charges().cloned().collect::<Vec<_>>(),
            vec![10.into(), 2.into()]
        );
    }

    #[test]
    fn combining_su2_enumerates_every_channel() {
        let a = index(Direction::In, SU2Group, &[(1, 2)]);
        let b = index(Direction::In, SU2Group, &[(1, 3), (2, 1)]);
        let fused = combine_indices(Direction::Out, &[&a, &b]).unwrap();
        assert_eq!(
            dim_pairs(&fused),
            vec![(0.into(), 6), (1.into(), 2), (2.into(), 6), (3.into(), 2)]
        );
    }

    #[test]
    fn combining_an_index_without_sectors_gives_none() {
        let a = index(Direction::In, U1Group, &[(1, 2)]);
        let b = index(Direction::In, U1Group, &[]);
        let fused = combine_indices(Direction::In, &[&a, &b]).unwrap();
        assert!(fused.sectors().is_empty());
    }

    #[test]
    fn combining_refuses_what_the_prototype_refuses() {
        assert_eq!(
            combine_indices(Direction::In, &[]),
            Err(Error::Value("No indices to combine".to_owned()))
        );

        let a = index(Direction::In, U1Group, &[(0, 1)]);
        let b = index(Direction::In, Z2Group, &[(0, 1)]);
        assert_eq!(
            combine_indices(Direction::In, &[&a, &b]),
            Err(Error::Value(
                "All indices must share the same group to combine".to_owned()
            ))
        );

        let c = index(Direction::In, SU2Group, &[(1, 1)]);
        assert_eq!(
            combine_indices(Direction::In, &[&c, &c, &c]),
            Err(Error::Value(
                "Non-Abelian group SU2 only supports pairwise fusion. Got 3 indices, expected \
                 exactly 2."
                    .to_owned()
            ))
        );
    }

    #[test]
    fn combining_reports_overflow() {
        let overflows = |group: SymmetryGroup, x: &[(i64, usize)], y: &[(i64, usize)]| {
            let x = index(Direction::In, group.clone(), x);
            let y = index(Direction::In, group, y);
            let fused = combine_indices(Direction::Out, &[&x, &y]);
            matches!(fused, Err(Error::Overflow(_)))
        };
        let (u1, su2) = (SymmetryGroup::from(U1Group), SymmetryGroup::from(SU2Group));
        let quarter = 1 << (usize::BITS - 2);
        // A fused charge, a product of dimensions, and a sum of products.
        assert!(overflows(u1.clone(), &[(i64::MAX, 1)], &[(1, 1)]));
        assert!(overflows(u1.clone(), &[(0, usize::MAX)], &[(0, 2)]));
        assert!(overflows(
            u1,
            &[(0, quarter), (1, quarter)],
            &[(0, 3), (-1, 3)]
        ));
        assert!(overflows(su2, &[(0, usize::MAX)], &[(0, 2)]));
    }

    #[test]
    fn splitting_accepts_the_parts_of_a_fusion() {
        let a = index(Direction::Out, U1Group, &[(0, 2), (1, 1)]);
        let b = index(Direction::In, U1Group, &[(0, 3), (-1, 2)]);
        let parent = combine_indices(Direction::Out, &[&a, &b]).unwrap();
        assert_eq!(split_index(&parent, &[&a, &b]), Ok(()));
    }

    #[test]
    fn splitting_refuses_parts_of_another_index() {
        let a = index(Direction::Out, U1Group, &[(0, 2), (1, 1)]);
        let parent = index(Direction::Out, U1Group, &[(0, 2)]);
        let mismatch = Err(Error::Value(
            "Split parts do not match parent index sectors".to_owned(),
        ));
        assert_eq!(split_index(&parent, &[&a]), mismatch);

        let other = index(Direction::Out, U1Group, &[(0, 3), (-1, 1)]);
        assert_eq!(split_index(&other, &[&a]), mismatch);
    }

    #[test]
    fn union_merges_and_sorts_by_charge() {
        let a = index(Direction::Out, U1Group, &[(0, 2), (10, 2)]);
        let b = index(Direction::Out, U1Group, &[(0, 2), (-1, 2), (2, 1)]);
        let merged = union_indices(&a, &b).unwrap();
        assert_eq!(
            dim_pairs(&merged),
            vec![
                ((-1).into(), 2),
                (0.into(), 2),
                (2.into(), 1),
                (10.into(), 2)
            ]
        );
    }

    #[test]
    fn union_refuses_what_the_prototype_refuses() {
        let a = index(Direction::Out, U1Group, &[(0, 2)]);
        assert_eq!(
            union_indices(&a, &index(Direction::Out, Z2Group, &[(0, 2)])),
            Err(Error::Value(
                "Indices must have the same symmetry group".to_owned()
            ))
        );
        assert_eq!(
            union_indices(&a, &a.flip()),
            Err(Error::Value(
                "Indices must have the same direction".to_owned()
            ))
        );
        assert_eq!(
            union_indices(&a, &index(Direction::Out, U1Group, &[(0, 3)])),
            Err(Error::Value(
                "Sector with charge 0 has dimension 2 in first index but 3 in second".to_owned()
            ))
        );
    }

    #[test]
    fn combinations_follow_itertools_product() {
        let a = index(Direction::In, U1Group, &[(0, 1), (1, 1)]);
        let b = index(Direction::In, U1Group, &[(5, 1), (6, 1), (7, 1)]);
        let indices = [&a, &b];
        let order: Vec<(i64, i64)> = SectorCombinations::new(&indices)
            .map(|c| match (c[0].charge(), c[1].charge()) {
                (Charge::Int(x), Charge::Int(y)) => (*x, *y),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(order, vec![(0, 5), (0, 6), (0, 7), (1, 5), (1, 6), (1, 7)]);
    }
}
