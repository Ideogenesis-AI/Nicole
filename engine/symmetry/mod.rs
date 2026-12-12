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

//! Symmetry groups of block-symmetric tensors.
//!
//! Mirrors `nicole.proto.symmetry`. The prototype states the protocol as the
//! abstract classes `SymmetryGroup`, `AbelianGroup`, and `UnitaryGroup` in
//! `base.py`, open to subclasses. The engine supports a closed set of groups
//! and dispatches over it with enums:
//!
//! - [`ElementaryGroup`]: [`U1Group`] and [`Z2Group`], the Abelian groups, and
//!   [`SU2Group`], the unitary one. These are the groups a product may hold.
//! - [`SymmetryGroup`]: an elementary group or a [`ProductGroup`] of them,
//!   which is what a tensor index carries.
//!
//! The Abelian and unitary branches of the prototype's hierarchy are told
//! apart by [`SymmetryGroup::is_abelian`].
//!
//! The prototype installs hand-written fusion for the common two-component
//! products, because a Python loop over the components costs more than the
//! arithmetic inside it. The loop here costs nothing of the kind, so every
//! product runs the generic implementation, which is the prototype's
//! specification of those fast paths.

mod abelian;
mod product;
mod unitary;

pub use abelian::{U1Group, Z2Group};
pub use product::ProductGroup;
pub use unitary::SU2Group;

use crate::typing::Charge;
use crate::{Error, Result};

/// The error for charge arithmetic that leaves the range of `i64`.
pub(crate) fn overflow() -> Error {
    Error::Overflow("charge arithmetic overflows a 64-bit integer".to_owned())
}

/// A group that can stand alone or be a component of a [`ProductGroup`].
///
/// Its charges are integers, [`Charge::Int`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElementaryGroup {
    /// U(1), Abelian.
    U1(U1Group),
    /// Z(2), Abelian.
    Z2(Z2Group),
    /// SU(2), unitary.
    SU2(SU2Group),
}

impl ElementaryGroup {
    /// The name of the group, such as `"U1"`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::U1(group) => group.name(),
            Self::Z2(group) => group.name(),
            Self::SU2(group) => group.name(),
        }
    }

    /// The name of the prototype's class of the group, such as `"U1Group"`.
    #[must_use]
    pub const fn class_name(self) -> &'static str {
        match self {
            Self::U1(_) => "U1Group",
            Self::Z2(_) => "Z2Group",
            Self::SU2(_) => "SU2Group",
        }
    }

    /// The neutral charge of the group.
    #[must_use]
    pub const fn neutral(self) -> i64 {
        match self {
            Self::U1(group) => group.neutral(),
            Self::Z2(group) => group.neutral(),
            Self::SU2(group) => group.neutral(),
        }
    }

    /// Whether fusion in the group has a unique outcome.
    #[must_use]
    pub const fn is_abelian(self) -> bool {
        !matches!(self, Self::SU2(_))
    }

    /// The dual (contragredient) representation of a charge.
    ///
    /// # Errors
    ///
    /// [`Error::Overflow`] when the dual leaves the range of `i64`.
    pub fn dual(self, q: i64) -> Result<i64> {
        match self {
            Self::U1(group) => group.dual(q),
            Self::Z2(group) => Ok(group.dual(q)),
            Self::SU2(group) => Ok(group.dual(q)),
        }
    }

    /// The unique outcome of fusing charges in an Abelian group.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for SU(2), whose fusion has several outcomes, and
    /// [`Error::Overflow`] when the outcome leaves the range of `i64`.
    pub fn fuse_unique(self, qs: impl IntoIterator<Item = i64>) -> Result<i64> {
        match self {
            Self::U1(group) => group.fuse_unique(qs),
            Self::Z2(group) => Ok(group.fuse_unique(qs)),
            Self::SU2(group) => Err(Error::Type(format!(
                "{} is not Abelian; use fuse_channels() for multi-channel fusion instead",
                group.name()
            ))),
        }
    }

    /// Every outcome of fusing charges, in ascending order.
    ///
    /// An Abelian group has exactly one, its [`fuse_unique`](Self::fuse_unique)
    /// outcome. The prototype offers this method on unitary groups only.
    ///
    /// # Errors
    ///
    /// [`Error::Overflow`] when an outcome leaves the range of `i64`.
    pub fn fuse_channels(self, qs: &[i64]) -> Result<Vec<i64>> {
        match self {
            Self::SU2(group) => group.fuse_channels(qs),
            Self::U1(_) | Self::Z2(_) => Ok(vec![self.fuse_unique(qs.iter().copied())?]),
        }
    }

    /// Whether two charges are equal in the group.
    #[must_use]
    pub const fn equal(self, a: i64, b: i64) -> bool {
        match self {
            Self::U1(group) => group.equal(a, b),
            Self::Z2(group) => group.equal(a, b),
            Self::SU2(group) => group.equal(a, b),
        }
    }

    /// Check that a charge belongs to the group.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for an integer outside the group.
    pub fn validate_charge(self, q: i64) -> Result<()> {
        match self {
            Self::U1(group) => group.validate_charge(q),
            Self::Z2(group) => group.validate_charge(q),
            Self::SU2(group) => group.validate_charge(q),
        }
    }

    /// The dimension of the irreducible representation labeled by a charge.
    ///
    /// # Errors
    ///
    /// [`Error::Overflow`] when the dimension leaves the range of `i64`.
    pub fn irrep_dim(self, q: i64) -> Result<i64> {
        match self {
            Self::U1(group) => Ok(group.irrep_dim(q)),
            Self::Z2(group) => Ok(group.irrep_dim(q)),
            Self::SU2(group) => group.irrep_dim(q),
        }
    }

    /// The error for a charge of type `type_name` where an integer belongs, as
    /// the group's charge validation words it.
    #[must_use]
    pub fn charge_type_error(self, type_name: &str) -> Error {
        match self {
            Self::U1(group) => group.charge_type_error(type_name),
            Self::Z2(group) => group.charge_type_error(type_name),
            Self::SU2(group) => group.charge_type_error(type_name),
        }
    }

    /// The integer of a charge, which a charge of this group must be.
    fn int_of(self, q: &Charge) -> Result<i64> {
        match q {
            Charge::Int(value) => Ok(*value),
            Charge::Tuple(_) => Err(self.charge_type_error(q.type_name())),
        }
    }
}

impl From<U1Group> for ElementaryGroup {
    fn from(group: U1Group) -> Self {
        Self::U1(group)
    }
}

impl From<Z2Group> for ElementaryGroup {
    fn from(group: Z2Group) -> Self {
        Self::Z2(group)
    }
}

impl From<SU2Group> for ElementaryGroup {
    fn from(group: SU2Group) -> Self {
        Self::SU2(group)
    }
}

/// A symmetry group a tensor index can carry.
///
/// Every method takes and returns [`Charge`] values, in the form the group
/// uses: an integer for an elementary group, a tuple for a product. A charge
/// of the other form is an [`Error::Type`], worded as the group's charge
/// validation words it.
///
/// # Examples
///
/// ```
/// use nicole::symmetry::{ProductGroup, SU2Group, SymmetryGroup, U1Group};
/// use nicole::typing::Charge;
///
/// let group = SymmetryGroup::from(ProductGroup::new(vec![U1Group.into(), SU2Group.into()])?);
/// assert_eq!(group.name(), "U1×SU2");
/// assert!(!group.is_abelian());
///
/// let channels = group.fuse_channels(&[Charge::from([1, 1]), Charge::from([0, 1])])?;
/// assert_eq!(channels, vec![Charge::from([1, 0]), Charge::from([1, 2])]);
/// # Ok::<(), nicole::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SymmetryGroup {
    /// A group with integer charges.
    Elementary(ElementaryGroup),
    /// A product of elementary groups, with tuple charges.
    Product(ProductGroup),
}

impl SymmetryGroup {
    /// The name of the group, such as `"U1"` or `"U1×SU2"`.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Elementary(group) => group.name(),
            Self::Product(group) => group.name(),
        }
    }

    /// The name of the prototype's class of the group, such as `"U1Group"`,
    /// as its messages quote it.
    #[must_use]
    pub const fn class_name(&self) -> &'static str {
        match self {
            Self::Elementary(group) => group.class_name(),
            Self::Product(_) => "ProductGroup",
        }
    }

    /// The prototype's `repr` of the group, such as `"U1Group()"`, as its
    /// messages quote it.
    #[must_use]
    pub fn repr(&self) -> String {
        match self {
            Self::Elementary(group) => format!("{}()", group.class_name()),
            Self::Product(group) => group.repr(),
        }
    }

    /// The neutral charge of the group.
    #[must_use]
    pub fn neutral(&self) -> Charge {
        match self {
            Self::Elementary(group) => Charge::Int(group.neutral()),
            Self::Product(group) => group.neutral(),
        }
    }

    /// Whether fusion in the group has a unique outcome.
    ///
    /// A product is Abelian when it has no unitary component.
    #[must_use]
    pub const fn is_abelian(&self) -> bool {
        match self {
            Self::Elementary(group) => group.is_abelian(),
            Self::Product(group) => group.is_abelian(),
        }
    }

    /// The dual (contragredient) representation of a charge.
    ///
    /// For an Abelian group this coincides with the group inverse, though
    /// charges label representations, not group elements.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for a charge of the wrong form, except that SU(2)
    /// returns any charge unchanged, as the prototype does. [`Error::Overflow`]
    /// when the dual leaves the range of `i64`.
    pub fn dual(&self, q: &Charge) -> Result<Charge> {
        match self {
            Self::Elementary(ElementaryGroup::SU2(_)) => Ok(q.clone()),
            Self::Elementary(group) => Ok(Charge::Int(group.dual(group.int_of(q)?)?)),
            Self::Product(group) => group.dual(q),
        }
    }

    /// Whether two charges are equal in the group.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for a Z(2) charge of the wrong form. Every other group
    /// compares charges of any form, as the prototype does.
    pub fn equal(&self, a: &Charge, b: &Charge) -> Result<bool> {
        match self {
            Self::Elementary(group @ ElementaryGroup::Z2(_)) => {
                Ok(group.equal(group.int_of(a)?, group.int_of(b)?))
            }
            Self::Elementary(_) | Self::Product(_) => Ok(a == b),
        }
    }

    /// Check that a charge belongs to the group.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for a charge of the wrong form and [`Error::Value`] for
    /// one outside the group, with the messages of the prototype.
    pub fn validate_charge(&self, q: &Charge) -> Result<()> {
        match self {
            Self::Elementary(group) => group.validate_charge(group.int_of(q)?),
            Self::Product(group) => group.validate_charge(q),
        }
    }

    /// The dimension of the irreducible representation labeled by a charge.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for a charge of the wrong form, except that Abelian
    /// groups answer `1` for any charge, as the prototype does.
    /// [`Error::Overflow`] when the dimension leaves the range of `i64`.
    pub fn irrep_dim(&self, q: &Charge) -> Result<i64> {
        match self {
            Self::Elementary(group) if group.is_abelian() => Ok(1),
            Self::Elementary(group) => group.irrep_dim(group.int_of(q)?),
            Self::Product(group) => group.irrep_dim(q),
        }
    }

    /// The unique outcome of fusing charges in an Abelian group. No charges
    /// at all fuse to the neutral one.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for a group that is not Abelian or for a charge of the
    /// wrong form, [`Error::Index`] for a product charge with too few
    /// components, and [`Error::Overflow`] when the outcome leaves the range of
    /// `i64`.
    pub fn fuse_unique(&self, qs: &[Charge]) -> Result<Charge> {
        match self {
            Self::Elementary(group) => {
                let values = qs
                    .iter()
                    .map(|q| group.int_of(q))
                    .collect::<Result<Vec<_>>>()?;
                Ok(Charge::Int(group.fuse_unique(values)?))
            }
            Self::Product(group) => group.fuse_unique(qs),
        }
    }

    /// Every outcome of fusing charges, whatever the fusion tree.
    ///
    /// The outcomes come in ascending order of the unitary component. An
    /// Abelian group has exactly one; for a product, no charges fuse to the
    /// neutral one and a single charge to itself.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for a charge of the wrong form, [`Error::Index`] for a
    /// product charge with too few components, and [`Error::Overflow`] when an
    /// outcome leaves the range of `i64`.
    pub fn fuse_channels(&self, qs: &[Charge]) -> Result<Vec<Charge>> {
        match self {
            Self::Elementary(group) => {
                let values = qs
                    .iter()
                    .map(|q| group.int_of(q))
                    .collect::<Result<Vec<_>>>()?;
                Ok(group
                    .fuse_channels(&values)?
                    .into_iter()
                    .map(Charge::Int)
                    .collect())
            }
            Self::Product(group) => group.fuse_channels(qs),
        }
    }

    /// The error for a charge of type `type_name` where a charge of this
    /// group belongs, as the group's charge validation words it.
    #[must_use]
    pub fn charge_type_error(&self, type_name: &str) -> Error {
        match self {
            Self::Elementary(group) => group.charge_type_error(type_name),
            Self::Product(group) => group.charge_type_error(type_name),
        }
    }
}

impl<T: Into<ElementaryGroup>> From<T> for SymmetryGroup {
    fn from(group: T) -> Self {
        Self::Elementary(group.into())
    }
}

impl From<ProductGroup> for SymmetryGroup {
    fn from(group: ProductGroup) -> Self {
        Self::Product(group)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const U1: ElementaryGroup = ElementaryGroup::U1(U1Group);
    const Z2: ElementaryGroup = ElementaryGroup::Z2(Z2Group);
    const SU2: ElementaryGroup = ElementaryGroup::SU2(SU2Group);

    fn product(components: &[ElementaryGroup]) -> SymmetryGroup {
        let components = components
            .iter()
            .map(|&c| SymmetryGroup::Elementary(c))
            .collect();
        SymmetryGroup::Product(ProductGroup::new(components).unwrap())
    }

    fn ints(values: &[i64]) -> Vec<Charge> {
        values.iter().copied().map(Charge::Int).collect()
    }

    // ElementaryGroup

    #[test]
    fn elementary_groups_report_their_components() {
        assert_eq!([U1.name(), Z2.name(), SU2.name()], ["U1", "Z2", "SU2"]);
        assert_eq!([U1.neutral(), Z2.neutral(), SU2.neutral()], [0, 0, 0]);
        assert_eq!(
            [U1.is_abelian(), Z2.is_abelian(), SU2.is_abelian()],
            [true, true, false]
        );
    }

    #[test]
    fn groups_are_shown_as_the_prototype_shows_them() {
        let shown = [U1, Z2, SU2].map(|group| SymmetryGroup::Elementary(group).repr());
        assert_eq!(shown, ["U1Group()", "Z2Group()", "SU2Group()"]);
        assert_eq!(
            product(&[U1, SU2]).repr(),
            "ProductGroup(components=(U1Group(), SU2Group()), _has_unitary=True, _neutral=(0, 0))"
        );
        assert_eq!(
            product(&[Z2]).repr(),
            "ProductGroup(components=(Z2Group(),), _has_unitary=False, _neutral=(0,))"
        );
    }

    #[test]
    fn elementary_dispatch_reaches_each_group() {
        assert_eq!(
            [U1.dual(3), Z2.dual(3), SU2.dual(3)],
            [Ok(-3), Ok(1), Ok(3)]
        );
        assert_eq!(
            [U1.irrep_dim(3), Z2.irrep_dim(3), SU2.irrep_dim(3)],
            [Ok(1), Ok(1), Ok(4)]
        );
        assert_eq!(
            [U1.equal(1, 3), Z2.equal(1, 3), SU2.equal(1, 3)],
            [false, true, false]
        );
        assert_eq!(U1.validate_charge(-4), Ok(()));
        assert!(Z2.validate_charge(2).is_err());
        assert!(SU2.validate_charge(-1).is_err());
    }

    #[test]
    fn elementary_fusion_has_one_outcome_except_for_su2() {
        assert_eq!(U1.fuse_unique([1, 2]), Ok(3));
        assert_eq!(Z2.fuse_unique([1, 1]), Ok(0));
        assert_eq!(
            SU2.fuse_unique([1, 1]),
            Err(Error::Type(
                "SU2 is not Abelian; use fuse_channels() for multi-channel fusion instead"
                    .to_owned()
            ))
        );
        assert_eq!(U1.fuse_channels(&[1, 2]), Ok(vec![3]));
        assert_eq!(Z2.fuse_channels(&[1, 0]), Ok(vec![1]));
        assert_eq!(SU2.fuse_channels(&[1, 1]), Ok(vec![0, 2]));
    }

    #[test]
    fn elementary_type_errors_name_each_group() {
        assert_eq!(
            U1.charge_type_error("tuple").message(),
            "U1 charge must be an int"
        );
        assert_eq!(
            Z2.charge_type_error("tuple").message(),
            "Z2 charge must be an int (0 or 1)"
        );
        assert_eq!(
            SU2.charge_type_error("tuple").message(),
            "SU2 quantum number (2j) must be int, got tuple"
        );
    }

    // SymmetryGroup, elementary

    #[test]
    fn conversions_wrap_each_group() {
        assert_eq!(SymmetryGroup::from(U1Group), SymmetryGroup::Elementary(U1));
        assert_eq!(SymmetryGroup::from(Z2Group), SymmetryGroup::Elementary(Z2));
        assert_eq!(
            SymmetryGroup::from(SU2Group),
            SymmetryGroup::Elementary(SU2)
        );
        assert_eq!(ElementaryGroup::from(SU2Group), SU2);
    }

    #[test]
    fn elementary_charges_are_integers() {
        let group = SymmetryGroup::from(U1Group);
        assert_eq!(group.name(), "U1");
        assert_eq!(group.neutral(), Charge::Int(0));
        assert!(group.is_abelian());
        assert_eq!(group.dual(&Charge::Int(2)), Ok(Charge::Int(-2)));
        assert_eq!(group.fuse_unique(&ints(&[1, 2, 3])), Ok(Charge::Int(6)));
        assert_eq!(group.fuse_channels(&ints(&[1, 2])), Ok(ints(&[3])));
        assert_eq!(group.validate_charge(&Charge::Int(-1)), Ok(()));
    }

    #[test]
    fn a_tuple_is_the_wrong_form_for_an_elementary_group() {
        let tuple = Charge::from([1, 2]);
        let group = SymmetryGroup::from(U1Group);
        let expected = Error::Type("U1 charge must be an int".to_owned());
        assert_eq!(group.dual(&tuple), Err(expected.clone()));
        assert_eq!(group.validate_charge(&tuple), Err(expected.clone()));
        assert_eq!(
            group.fuse_unique(&[Charge::Int(0), tuple.clone()]),
            Err(expected)
        );

        let z2 = SymmetryGroup::from(Z2Group);
        assert!(matches!(
            z2.equal(&tuple, &Charge::Int(0)),
            Err(Error::Type(_))
        ));
        assert!(matches!(
            z2.equal(&Charge::Int(0), &tuple),
            Err(Error::Type(_))
        ));

        let su2 = SymmetryGroup::from(SU2Group);
        assert!(matches!(su2.irrep_dim(&tuple), Err(Error::Type(_))));
        assert!(matches!(su2.fuse_channels(&[tuple]), Err(Error::Type(_))));
    }

    #[test]
    fn some_methods_accept_any_form_as_the_prototype_does() {
        let tuple = Charge::from([1, 2]);
        // SU(2) duals return the charge itself, whatever it is.
        assert_eq!(
            SymmetryGroup::from(SU2Group).dual(&tuple),
            Ok(tuple.clone())
        );
        // Abelian irreps are one-dimensional for any label.
        assert_eq!(SymmetryGroup::from(U1Group).irrep_dim(&tuple), Ok(1));
        assert_eq!(SymmetryGroup::from(Z2Group).irrep_dim(&tuple), Ok(1));
        // U(1) and SU(2) compare charges by equality alone.
        assert_eq!(SymmetryGroup::from(U1Group).equal(&tuple, &tuple), Ok(true));
        assert_eq!(
            SymmetryGroup::from(SU2Group).equal(&tuple, &Charge::Int(1)),
            Ok(false)
        );
    }

    #[test]
    fn z2_equality_compares_parities() {
        let group = SymmetryGroup::from(Z2Group);
        assert_eq!(group.equal(&Charge::Int(1), &Charge::Int(3)), Ok(true));
        assert_eq!(group.equal(&Charge::Int(0), &Charge::Int(1)), Ok(false));
    }

    #[test]
    fn su2_irrep_dimension_needs_an_integer() {
        let group = SymmetryGroup::from(SU2Group);
        assert_eq!(group.irrep_dim(&Charge::Int(2)), Ok(3));
        assert_eq!(
            group.charge_type_error("str").message(),
            SU2.charge_type_error("str").message()
        );
    }

    #[test]
    fn su2_fusion_through_the_enum() {
        let group = SymmetryGroup::from(SU2Group);
        assert_eq!(group.fuse_channels(&ints(&[2, 2])), Ok(ints(&[0, 2, 4])));
        assert!(matches!(
            group.fuse_unique(&ints(&[1, 1])),
            Err(Error::Type(_))
        ));
    }

    // SymmetryGroup, product

    #[test]
    fn products_dispatch_to_the_product_group() {
        let group = product(&[U1, SU2]);
        assert_eq!(group.name(), "U1×SU2");
        assert_eq!(group.neutral(), Charge::from([0, 0]));
        assert!(!group.is_abelian());
        assert_eq!(group.dual(&Charge::from([2, 3])), Ok(Charge::from([-2, 3])));
        assert_eq!(group.irrep_dim(&Charge::from([2, 3])), Ok(4));
        assert_eq!(group.validate_charge(&Charge::from([2, 3])), Ok(()));
        assert_eq!(
            group.equal(&Charge::from([2, 3]), &Charge::from([2, 3])),
            Ok(true)
        );
        assert_eq!(
            group.fuse_channels(&[Charge::from([1, 1]), Charge::from([0, 1])]),
            Ok(vec![Charge::from([1, 0]), Charge::from([1, 2])])
        );
        assert!(matches!(group.fuse_unique(&[]), Err(Error::Type(_))));
        assert_eq!(
            group.charge_type_error("int").message(),
            "ProductGroup charge must be a tuple, got int"
        );
    }

    #[test]
    fn abelian_products_fuse_uniquely() {
        let group = product(&[U1, Z2]);
        assert!(group.is_abelian());
        assert_eq!(
            group.fuse_unique(&[Charge::from([2, 1]), Charge::from([3, 0])]),
            Ok(Charge::from([5, 1]))
        );
    }

    #[test]
    fn overflow_error_is_an_overflow() {
        assert!(matches!(overflow(), Error::Overflow(_)));
    }
}
