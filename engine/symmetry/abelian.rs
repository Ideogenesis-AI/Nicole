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

//! Abelian symmetry groups: U(1) and Z(2).
//!
//! Mirrors `nicole.proto.symmetry.abelian`. The methods here take the integer
//! charges of their group directly. [`SymmetryGroup`](super::SymmetryGroup)
//! wraps them for charges of either form.

use super::overflow;
use crate::{Error, Result};

/// U(1) with integer-valued charges, such as a particle number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct U1Group;

#[expect(
    clippy::unused_self,
    reason = "methods keep the receiver so that every group is called alike, as in the prototype"
)]
impl U1Group {
    /// The name of the group, `"U1"`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        "U1"
    }

    /// The neutral charge, `0`.
    #[must_use]
    pub const fn neutral(self) -> i64 {
        0
    }

    /// The dual of a charge, its negative.
    ///
    /// # Errors
    ///
    /// [`Error::Overflow`] for `i64::MIN`, whose negative is not an `i64`.
    pub fn dual(self, q: i64) -> Result<i64> {
        q.checked_neg().ok_or_else(overflow)
    }

    /// Fuse charges into their sum. No charges at all fuse to the neutral one.
    ///
    /// # Errors
    ///
    /// [`Error::Overflow`] when the sum leaves the range of `i64`.
    pub fn fuse_unique(self, qs: impl IntoIterator<Item = i64>) -> Result<i64> {
        qs.into_iter()
            .try_fold(0_i64, |sum, q| sum.checked_add(q).ok_or_else(overflow))
    }

    /// Whether two charges are the same.
    #[must_use]
    pub const fn equal(self, a: i64, b: i64) -> bool {
        a == b
    }

    /// Check that a charge belongs to the group, which every integer does.
    ///
    /// # Errors
    ///
    /// None: the method returns `Result` to match the other groups.
    pub const fn validate_charge(self, _q: i64) -> Result<()> {
        Ok(())
    }

    /// The dimension of an irreducible representation, always `1`.
    #[must_use]
    pub const fn irrep_dim(self, _q: i64) -> i64 {
        1
    }

    /// The error for a charge that is not an integer at all.
    pub(crate) fn charge_type_error(self, _type_name: &str) -> Error {
        Error::Type("U1 charge must be an int".to_owned())
    }
}

/// Z(2) with parities `0` and `1` as charges.
///
/// The arithmetic reduces every integer to its parity, as the prototype's
/// `& 1` does, so a charge outside `{0, 1}` acts as its parity, though it does
/// not pass [`Z2Group::validate_charge`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Z2Group;

#[expect(
    clippy::unused_self,
    reason = "methods keep the receiver so that every group is called alike, as in the prototype"
)]
impl Z2Group {
    /// The name of the group, `"Z2"`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        "Z2"
    }

    /// The neutral charge, `0`.
    #[must_use]
    pub const fn neutral(self) -> i64 {
        0
    }

    /// The dual of a charge, its own parity.
    #[must_use]
    pub const fn dual(self, q: i64) -> i64 {
        q & 1
    }

    /// Fuse charges into the parity of their sum.
    #[must_use]
    pub fn fuse_unique(self, qs: impl IntoIterator<Item = i64>) -> i64 {
        qs.into_iter().fold(0, |parity, q| parity ^ (q & 1))
    }

    /// Whether two charges have the same parity.
    #[must_use]
    pub const fn equal(self, a: i64, b: i64) -> bool {
        (a & 1) == (b & 1)
    }

    /// Check that a charge is `0` or `1`.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for any other integer.
    pub fn validate_charge(self, q: i64) -> Result<()> {
        if matches!(q, 0 | 1) {
            Ok(())
        } else {
            Err(Error::Value("Z2 charge must be 0 or 1".to_owned()))
        }
    }

    /// The dimension of an irreducible representation, always `1`.
    #[must_use]
    pub const fn irrep_dim(self, _q: i64) -> i64 {
        1
    }

    /// The error for a charge that is not an integer at all.
    pub(crate) fn charge_type_error(self, _type_name: &str) -> Error {
        Error::Type("Z2 charge must be an int (0 or 1)".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // U1Group

    #[test]
    fn u1_identity() {
        assert_eq!(U1Group.name(), "U1");
        assert_eq!(U1Group.neutral(), 0);
    }

    #[test]
    fn u1_dual_negates() {
        assert_eq!(U1Group.dual(4), Ok(-4));
        assert_eq!(U1Group.dual(-3), Ok(3));
        assert_eq!(U1Group.dual(0), Ok(0));
        assert_eq!(U1Group.dual(i64::MAX), Ok(-i64::MAX));
    }

    #[test]
    fn u1_dual_of_the_minimum_overflows() {
        assert_eq!(U1Group.dual(i64::MIN), Err(overflow()));
    }

    #[test]
    fn u1_fusion_sums() {
        assert_eq!(U1Group.fuse_unique([2, 3]), Ok(5));
        assert_eq!(U1Group.fuse_unique([2, 3, -5]), Ok(0));
        assert_eq!(U1Group.fuse_unique([7]), Ok(7));
        assert_eq!(U1Group.fuse_unique([]), Ok(0));
    }

    #[test]
    fn u1_fusion_overflows_only_when_the_sum_does() {
        assert_eq!(U1Group.fuse_unique([i64::MAX, 1]), Err(overflow()));
        assert_eq!(U1Group.fuse_unique([i64::MIN, -1]), Err(overflow()));
        // An intermediate sum in range is never an overflow.
        assert_eq!(U1Group.fuse_unique([i64::MAX, -1, 1]), Ok(i64::MAX));
    }

    #[test]
    fn u1_equal_compares_values() {
        assert!(U1Group.equal(7, 7));
        assert!(!U1Group.equal(7, 8));
        assert!(!U1Group.equal(-1, 1));
    }

    #[test]
    fn u1_accepts_every_integer() {
        for q in [0, 5, -10, i64::MAX, i64::MIN] {
            assert_eq!(U1Group.validate_charge(q), Ok(()));
            assert_eq!(U1Group.irrep_dim(q), 1);
        }
    }

    #[test]
    fn u1_type_error_is_the_prototype_message() {
        assert_eq!(
            U1Group.charge_type_error("float"),
            Error::Type("U1 charge must be an int".to_owned())
        );
    }

    // Z2Group

    #[test]
    fn z2_identity() {
        assert_eq!(Z2Group.name(), "Z2");
        assert_eq!(Z2Group.neutral(), 0);
    }

    #[test]
    fn z2_dual_is_the_parity() {
        assert_eq!(Z2Group.dual(0), 0);
        assert_eq!(Z2Group.dual(1), 1);
        assert_eq!(Z2Group.dual(4), 0);
        assert_eq!(Z2Group.dual(-1), 1);
    }

    #[test]
    fn z2_fusion_adds_parities() {
        assert_eq!(Z2Group.fuse_unique([0, 1]), 1);
        assert_eq!(Z2Group.fuse_unique([1, 1]), 0);
        assert_eq!(Z2Group.fuse_unique([1, 1, 1]), 1);
        assert_eq!(Z2Group.fuse_unique([]), 0);
        // Out-of-range integers count by their parity, as `& 1` makes them.
        assert_eq!(Z2Group.fuse_unique([3]), 1);
        assert_eq!(Z2Group.fuse_unique([-1, 2]), 1);
    }

    #[test]
    fn z2_equal_compares_parities() {
        assert!(Z2Group.equal(0, 0));
        assert!(Z2Group.equal(1, 3));
        assert!(!Z2Group.equal(0, 1));
    }

    #[test]
    fn z2_accepts_only_zero_and_one() {
        assert_eq!(Z2Group.validate_charge(0), Ok(()));
        assert_eq!(Z2Group.validate_charge(1), Ok(()));
        for q in [2, -1, 10] {
            assert_eq!(
                Z2Group.validate_charge(q),
                Err(Error::Value("Z2 charge must be 0 or 1".to_owned()))
            );
        }
    }

    #[test]
    fn z2_irreps_are_one_dimensional() {
        assert_eq!(Z2Group.irrep_dim(0), 1);
        assert_eq!(Z2Group.irrep_dim(1), 1);
    }

    #[test]
    fn z2_type_error_is_the_prototype_message() {
        assert_eq!(
            Z2Group.charge_type_error("str"),
            Error::Type("Z2 charge must be an int (0 or 1)".to_owned())
        );
    }
}
