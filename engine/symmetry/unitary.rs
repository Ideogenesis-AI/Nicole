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

//! Special unitary symmetry groups with multi-channel fusion: SU(2).
//!
//! Mirrors `nicole.proto.symmetry.unitary`. The methods here take the integer
//! charges of their group directly. [`SymmetryGroup`](super::SymmetryGroup)
//! wraps them for charges of either form.

use super::overflow;
use crate::{Error, Result};

/// SU(2), with charges that are twice the spin.
///
/// A charge `2j` is a non-negative integer: `0, 1, 2, 3, …` label the spins
/// `0, 1/2, 1, 3/2, …`. The convention avoids fractions and keeps every
/// half-integer spin. Fusing two spins follows the triangle rule,
/// `2j1 ⊗ 2j2 → |2j1 − 2j2|, |2j1 − 2j2| + 2, …, 2j1 + 2j2`.
///
/// # Examples
///
/// ```
/// use nicole::symmetry::SU2Group;
///
/// // Spin-1/2 ⊗ spin-1/2 → spin-0 and spin-1.
/// assert_eq!(SU2Group.fuse_channels(&[1, 1]), Ok(vec![0, 2]));
/// // Spin-1 ⊗ spin-1 ⊗ spin-1/2 → spin-1/2, 3/2, and 5/2.
/// assert_eq!(SU2Group.fuse_channels(&[2, 2, 1]), Ok(vec![1, 3, 5]));
/// // Every representation is its own dual.
/// assert_eq!(SU2Group.dual(3), 3);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SU2Group;

#[expect(
    clippy::unused_self,
    reason = "methods keep the receiver so that every group is called alike, as in the prototype"
)]
impl SU2Group {
    /// The name of the group, `"SU2"`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        "SU2"
    }

    /// The neutral charge, spin `0`.
    #[must_use]
    pub const fn neutral(self) -> i64 {
        0
    }

    /// The dual of a charge, the charge itself: SU(2) irreps are self-dual.
    #[must_use]
    pub const fn dual(self, two_j: i64) -> i64 {
        two_j
    }

    /// The dimension `2j + 1` of the spin-`j` representation.
    ///
    /// # Errors
    ///
    /// [`Error::Overflow`] for `i64::MAX`.
    pub fn irrep_dim(self, two_j: i64) -> Result<i64> {
        two_j.checked_add(1).ok_or_else(overflow)
    }

    /// Every total spin reachable by fusing the given spins, in ascending
    /// order.
    ///
    /// The channels run from the largest spin minus all the others, or `0`
    /// when the others outweigh it, up to the sum of all the spins, in steps of
    /// `2`. Every channel shares the parity of the sum, which keeps integer and
    /// half-integer spins apart. Which fusion tree reaches a given channel is
    /// Yuzuha's business, not the group's.
    ///
    /// No spins fuse to spin `0`, and a single spin to itself.
    ///
    /// # Errors
    ///
    /// [`Error::Overflow`] when the sum of the spins leaves the range of
    /// `i64`.
    pub fn fuse_channels(self, two_js: &[i64]) -> Result<Vec<i64>> {
        match two_js {
            [] => return Ok(vec![0]),
            [two_j] => return Ok(vec![*two_j]),
            _ => {}
        }

        let two_j_max = two_js
            .iter()
            .try_fold(0_i64, |sum, &two_j| sum.checked_add(two_j))
            .ok_or_else(overflow)?;

        // Maximal cancellation has the largest spin opposing all the others.
        let largest = two_js.iter().copied().max().unwrap_or_default();
        let sum_others = two_j_max.checked_sub(largest).ok_or_else(overflow)?;
        let two_j_min = largest.checked_sub(sum_others).ok_or_else(overflow)?.max(0);

        // The prototype counts the channels with floor division, which
        // `div_euclid` reproduces. Negative spins can make the span negative,
        // and then there is no channel at all.
        let span = two_j_max.checked_sub(two_j_min).ok_or_else(overflow)?;
        let count = span.div_euclid(2) + 1;

        // Each channel lies between `two_j_min` and `two_j_max`, so stepping
        // down from the maximum stays in range.
        Ok((0..count).rev().map(|i| two_j_max - 2 * i).collect())
    }

    /// Whether two charges are the same.
    #[must_use]
    pub const fn equal(self, a: i64, b: i64) -> bool {
        a == b
    }

    /// Check that a charge is a non-negative integer.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for a negative charge.
    pub fn validate_charge(self, two_j: i64) -> Result<()> {
        if two_j < 0 {
            return Err(Error::Value(format!(
                "SU2 quantum number (2j) must be non-negative, got {two_j}"
            )));
        }
        Ok(())
    }

    /// The error for a charge that is not an integer at all.
    pub(crate) fn charge_type_error(self, type_name: &str) -> Error {
        Error::Type(format!(
            "SU2 quantum number (2j) must be int, got {type_name}"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity() {
        assert_eq!(SU2Group.name(), "SU2");
        assert_eq!(SU2Group.neutral(), 0);
    }

    #[test]
    fn representations_are_self_dual() {
        for two_j in [0, 1, 2, 3, -4] {
            assert_eq!(SU2Group.dual(two_j), two_j);
        }
    }

    #[test]
    fn irrep_dimension_is_two_j_plus_one() {
        assert_eq!(SU2Group.irrep_dim(0), Ok(1));
        assert_eq!(SU2Group.irrep_dim(1), Ok(2));
        assert_eq!(SU2Group.irrep_dim(4), Ok(5));
        assert_eq!(SU2Group.irrep_dim(i64::MAX), Err(overflow()));
    }

    #[test]
    fn fusion_of_no_spin_or_one_spin() {
        assert_eq!(SU2Group.fuse_channels(&[]), Ok(vec![0]));
        assert_eq!(SU2Group.fuse_channels(&[3]), Ok(vec![3]));
        // A single spin is returned as given, with no check.
        assert_eq!(SU2Group.fuse_channels(&[-2]), Ok(vec![-2]));
    }

    #[test]
    fn fusion_of_two_spins_follows_the_triangle_rule() {
        assert_eq!(SU2Group.fuse_channels(&[1, 1]), Ok(vec![0, 2]));
        assert_eq!(SU2Group.fuse_channels(&[2, 2]), Ok(vec![0, 2, 4]));
        assert_eq!(SU2Group.fuse_channels(&[3, 1]), Ok(vec![2, 4]));
        assert_eq!(SU2Group.fuse_channels(&[0, 5]), Ok(vec![5]));
    }

    #[test]
    fn fusion_of_many_spins() {
        assert_eq!(SU2Group.fuse_channels(&[1, 1, 1]), Ok(vec![1, 3]));
        assert_eq!(SU2Group.fuse_channels(&[2, 2, 1]), Ok(vec![1, 3, 5]));
        assert_eq!(SU2Group.fuse_channels(&[1, 1, 1, 1]), Ok(vec![0, 2, 4]));
        // One large spin keeps a floor above zero.
        assert_eq!(SU2Group.fuse_channels(&[6, 1, 1]), Ok(vec![4, 6, 8]));
    }

    #[test]
    fn fusion_of_negative_spins_leaves_no_channel_like_the_prototype() {
        for two_js in [&[-1, -3][..], &[-1, 2][..], &[3, -1][..], &[-2, -2, -1][..]] {
            assert_eq!(SU2Group.fuse_channels(two_js), Ok(vec![]), "{two_js:?}");
        }
    }

    #[test]
    fn fusion_overflows_only_when_the_sum_does() {
        assert_eq!(SU2Group.fuse_channels(&[i64::MAX, 1]), Err(overflow()));
        assert_eq!(SU2Group.fuse_channels(&[i64::MAX, 0]), Ok(vec![i64::MAX]));
    }

    #[test]
    fn fusion_overflows_when_the_bounds_do() {
        // The sum is in range, but the largest spin minus the others is not.
        assert_eq!(
            SU2Group.fuse_channels(&[i64::MAX, i64::MIN]),
            Err(overflow())
        );
        assert_eq!(
            SU2Group.fuse_channels(&[i64::MIN, i64::MAX, -1]),
            Err(overflow())
        );
    }

    #[test]
    fn equal_compares_values() {
        assert!(SU2Group.equal(2, 2));
        assert!(!SU2Group.equal(1, 3));
    }

    #[test]
    fn validation_accepts_non_negative_spins() {
        for two_j in [0, 1, 2, 3, 100] {
            assert_eq!(SU2Group.validate_charge(two_j), Ok(()));
        }
        assert_eq!(
            SU2Group.validate_charge(-1),
            Err(Error::Value(
                "SU2 quantum number (2j) must be non-negative, got -1".to_owned()
            ))
        );
    }

    #[test]
    fn type_error_quotes_the_offending_type() {
        assert_eq!(
            SU2Group.charge_type_error("float"),
            Error::Type("SU2 quantum number (2j) must be int, got float".to_owned())
        );
    }
}
