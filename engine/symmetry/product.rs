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

//! Product group for several independent symmetries.
//!
//! Mirrors `nicole.proto.symmetry.product`, following its generic methods.
//! The prototype's fast paths for two-component products are required to agree
//! with those, so the generic methods specify them too.

use super::{ElementaryGroup, SymmetryGroup, overflow};
use crate::typing::Charge;
use crate::{Error, Result};

/// The direct product of independent elementary groups.
///
/// A charge is a tuple with one entry per component. The components are
/// Abelian, except that the last may be unitary: a product holds at most one
/// unitary group, in the last position, and never another product.
///
/// # Examples
///
/// ```
/// use nicole::symmetry::{ProductGroup, U1Group, Z2Group};
/// use nicole::typing::Charge;
///
/// let group = ProductGroup::new(vec![U1Group.into(), Z2Group.into()])?;
/// assert_eq!(group.neutral(), Charge::from([0, 0]));
/// assert_eq!(
///     group.fuse_unique(&[Charge::from([3, 1]), Charge::from([-1, 0])])?,
///     Charge::from([2, 1]),
/// );
/// # Ok::<(), nicole::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProductGroup {
    components: Box<[ElementaryGroup]>,
    has_unitary: bool,
    neutral: Box<[i64]>,
    name: String,
}

impl ProductGroup {
    /// The product of the given groups, in order.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for no components, for more than one unitary
    /// component, or for a unitary component that is not the last.
    /// [`Error::Type`] for a component that is itself a product. The messages
    /// are those of the prototype.
    pub fn new(components: Vec<SymmetryGroup>) -> Result<Self> {
        if components.is_empty() {
            return Err(Error::Value(
                "ProductGroup requires at least one component".to_owned(),
            ));
        }

        let count = components.len();
        let mut elementary = Vec::with_capacity(count);
        let mut unitary_indices = Vec::new();
        for (i, component) in components.into_iter().enumerate() {
            match component {
                SymmetryGroup::Product(_) => {
                    return Err(Error::Type(format!(
                        "Component {i} is a ProductGroup. Nested ProductGroups are not allowed."
                    )));
                }
                SymmetryGroup::Elementary(group) => {
                    if !group.is_abelian() {
                        unitary_indices.push(i);
                    }
                    elementary.push(group);
                }
            }
        }

        if unitary_indices.len() > 1 {
            let indices: Vec<String> = unitary_indices.iter().map(ToString::to_string).collect();
            return Err(Error::Value(format!(
                "ProductGroup allows at most one UnitaryGroup component. Found at indices: [{}]",
                indices.join(", ")
            )));
        }
        if let Some(&index) = unitary_indices.first()
            && index != count - 1
        {
            return Err(Error::Value(format!(
                "UnitaryGroup component must be the last component. Found at index {index}, \
                 expected index {}",
                count - 1
            )));
        }

        let names: Vec<&str> = elementary.iter().map(|group| group.name()).collect();
        Ok(Self {
            neutral: elementary.iter().map(|group| group.neutral()).collect(),
            name: names.join("×"),
            has_unitary: !unitary_indices.is_empty(),
            components: elementary.into_boxed_slice(),
        })
    }

    /// The name of the group, the component names joined by `×`, such as
    /// `"U1×Z2"`.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The neutral charge, the tuple of the component neutrals.
    #[must_use]
    pub fn neutral(&self) -> Charge {
        Charge::Tuple(self.neutral.clone())
    }

    /// The prototype's `repr` of the group, that of a dataclass with the
    /// fields `components`, `_has_unitary`, and `_neutral`.
    #[must_use]
    pub fn repr(&self) -> String {
        let components: Vec<String> = self
            .components
            .iter()
            .map(|group| format!("{}()", group.class_name()))
            .collect();
        let components = match components.as_slice() {
            [one] => format!("({one},)"),
            _ => format!("({})", components.join(", ")),
        };
        let has_unitary = if self.has_unitary { "True" } else { "False" };
        format!(
            "ProductGroup(components={components}, _has_unitary={has_unitary}, _neutral={})",
            self.neutral()
        )
    }

    /// Whether every component is Abelian.
    #[must_use]
    pub const fn is_abelian(&self) -> bool {
        !self.has_unitary
    }

    /// The component groups, in order.
    #[must_use]
    pub fn components(&self) -> &[ElementaryGroup] {
        &self.components
    }

    /// The number of component groups.
    #[must_use]
    pub fn num_components(&self) -> usize {
        self.components.len()
    }

    /// The component group at position `i`.
    ///
    /// The position is signed, as Python passes it, so that a negative one is
    /// reported as out of range instead of counting from the end.
    ///
    /// # Errors
    ///
    /// [`Error::Index`] when `i` is negative or not below the number of
    /// components.
    pub fn get_component(&self, i: i64) -> Result<ElementaryGroup> {
        usize::try_from(i)
            .ok()
            .and_then(|position| self.components.get(position).copied())
            .ok_or_else(|| {
                Error::Index(format!(
                    "Component index {i} out of range [0, {})",
                    self.components.len()
                ))
            })
    }

    /// The dual of a charge, component by component.
    ///
    /// A tuple of the wrong length is paired with the components as far as
    /// both go, as the prototype's `zip` does.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for a charge that is not a tuple, and
    /// [`Error::Overflow`] when a component dual leaves the range of `i64`.
    pub fn dual(&self, q: &Charge) -> Result<Charge> {
        let values = self.tuple_of(q)?;
        let dual = self
            .components
            .iter()
            .zip(values)
            .map(|(group, &value)| group.dual(value))
            .collect::<Result<Vec<_>>>()?;
        Ok(Charge::from(dual))
    }

    /// The dimension of an irreducible representation, the product of the
    /// component dimensions.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for a charge that is not a tuple, and
    /// [`Error::Overflow`] when the dimension leaves the range of `i64`.
    pub fn irrep_dim(&self, q: &Charge) -> Result<i64> {
        let values = self.tuple_of(q)?;
        self.components
            .iter()
            .zip(values)
            .try_fold(1_i64, |dim, (group, &value)| {
                dim.checked_mul(group.irrep_dim(value)?)
                    .ok_or_else(overflow)
            })
    }

    /// Check that a charge is a tuple with one valid entry per component.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for a charge that is not a tuple, and [`Error::Value`]
    /// for a tuple of the wrong length or with an invalid entry.
    pub fn validate_charge(&self, q: &Charge) -> Result<()> {
        let values = self.tuple_of(q)?;
        if values.len() != self.components.len() {
            return Err(self.length_error(values.len()));
        }
        for (i, (group, &value)) in self.components.iter().zip(values).enumerate() {
            group
                .validate_charge(value)
                .map_err(|error| self.invalid_component(i, &error))?;
        }
        Ok(())
    }

    /// The unique outcome of fusing charges, component by component. No
    /// charges at all fuse to the neutral one.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] when a component is unitary or a charge is not a tuple,
    /// [`Error::Index`] for a tuple with fewer entries than components, and
    /// [`Error::Overflow`] when a component of the outcome leaves the range of
    /// `i64`.
    pub fn fuse_unique(&self, qs: &[Charge]) -> Result<Charge> {
        if self.has_unitary {
            return Err(Error::Type(format!(
                "ProductGroup {} contains a non-Abelian component. Use fuse_channels() for \
                 multi-channel fusion instead.",
                self.name
            )));
        }
        if qs.is_empty() {
            return Ok(self.neutral());
        }
        let tuples = self.tuples_of(qs, self.components.len())?;
        Ok(Charge::from(
            self.fuse_abelian(&tuples, self.components.len())?,
        ))
    }

    /// Every outcome of fusing charges, whatever the fusion tree, in ascending
    /// order of the unitary component.
    ///
    /// The Abelian components fuse uniquely, and the unitary one, if any,
    /// contributes its channels. No charges fuse to the neutral one, and a
    /// single charge to itself.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for a charge that is not a tuple, [`Error::Index`] for a
    /// tuple with too few entries, and [`Error::Overflow`] when a component of
    /// an outcome leaves the range of `i64`.
    pub fn fuse_channels(&self, qs: &[Charge]) -> Result<Vec<Charge>> {
        match qs {
            [] => return Ok(vec![self.neutral()]),
            [q] => return Ok(vec![q.clone()]),
            _ => {}
        }
        if !self.has_unitary {
            return Ok(vec![self.fuse_unique(qs)?]);
        }

        // The unitary component is the last one. The prototype reads its
        // charge as the last entry of each tuple, so a tuple needs one entry
        // even when it is the only component.
        let abelian_count = self.components.len() - 1;
        let tuples = self.tuples_of(qs, abelian_count.max(1))?;
        let abelian = self.fuse_abelian(&tuples, abelian_count)?;

        let unitary_charges: Vec<i64> = tuples
            .iter()
            .filter_map(|values| values.last().copied())
            .collect();
        let unitary = self.components[abelian_count];

        Ok(unitary
            .fuse_channels(&unitary_charges)?
            .into_iter()
            .map(|channel| {
                let mut values = abelian.clone();
                values.push(channel);
                Charge::from(values)
            })
            .collect())
    }

    /// The error for a charge of type `type_name` where a tuple belongs.
    #[must_use]
    pub fn charge_type_error(&self, type_name: &str) -> Error {
        Error::Type(format!(
            "ProductGroup charge must be a tuple, got {type_name}"
        ))
    }

    /// The error for a charge tuple with `len` entries.
    pub(crate) fn length_error(&self, len: usize) -> Error {
        Error::Value(format!(
            "Charge tuple length {len} does not match number of components {}",
            self.components.len()
        ))
    }

    /// The error for an invalid entry at position `i` of a charge tuple, given
    /// what the component's own validation reported.
    pub(crate) fn invalid_component(&self, i: usize, error: &Error) -> Error {
        let group = self.components.get(i).map_or("?", |group| group.name());
        Error::Value(format!(
            "Invalid charge for component {i} ({group}): {}",
            error.message()
        ))
    }

    /// The entries of a charge, which must be a tuple.
    fn tuple_of<'q>(&self, q: &'q Charge) -> Result<&'q [i64]> {
        match q {
            Charge::Tuple(values) => Ok(values),
            Charge::Int(_) => Err(self.charge_type_error(q.type_name())),
        }
    }

    /// The entries of every charge, each of which must be a tuple of at least
    /// `min_len` entries.
    fn tuples_of<'q>(&self, qs: &'q [Charge], min_len: usize) -> Result<Vec<&'q [i64]>> {
        qs.iter()
            .map(|q| {
                let values = self.tuple_of(q)?;
                if values.len() < min_len {
                    return Err(Error::Index("tuple index out of range".to_owned()));
                }
                Ok(values)
            })
            .collect()
    }

    /// Fuse the first `count` components, all Abelian, of tuples long enough
    /// to hold them.
    fn fuse_abelian(&self, tuples: &[&[i64]], count: usize) -> Result<Vec<i64>> {
        self.components[..count]
            .iter()
            .enumerate()
            .map(|(i, group)| group.fuse_unique(tuples.iter().map(|values| values[i])))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{SU2Group, U1Group, Z2Group};
    use super::*;

    fn product(components: Vec<SymmetryGroup>) -> ProductGroup {
        ProductGroup::new(components).unwrap()
    }

    fn u1_u1() -> ProductGroup {
        product(vec![U1Group.into(), U1Group.into()])
    }

    fn u1_z2() -> ProductGroup {
        product(vec![U1Group.into(), Z2Group.into()])
    }

    fn u1_su2() -> ProductGroup {
        product(vec![U1Group.into(), SU2Group.into()])
    }

    fn tuples(values: &[&[i64]]) -> Vec<Charge> {
        values.iter().map(|v| Charge::from(v.to_vec())).collect()
    }

    // Construction

    #[test]
    fn construction_records_name_neutral_and_components() {
        let group = product(vec![U1Group.into(), U1Group.into(), Z2Group.into()]);
        assert_eq!(group.name(), "U1×U1×Z2");
        assert_eq!(group.neutral(), Charge::from([0, 0, 0]));
        assert_eq!(group.num_components(), 3);
        assert_eq!(
            group.components(),
            [
                ElementaryGroup::U1(U1Group),
                ElementaryGroup::U1(U1Group),
                ElementaryGroup::Z2(Z2Group)
            ]
        );
        assert!(group.is_abelian());
    }

    #[test]
    fn a_single_component_is_a_product() {
        let group = product(vec![SU2Group.into()]);
        assert_eq!(group.name(), "SU2");
        assert_eq!(group.neutral(), Charge::from([0]));
        assert!(!group.is_abelian());
    }

    #[test]
    fn construction_rejects_no_components() {
        assert_eq!(
            ProductGroup::new(vec![]),
            Err(Error::Value(
                "ProductGroup requires at least one component".to_owned()
            ))
        );
    }

    #[test]
    fn construction_rejects_nested_products() {
        for position in [0, 1] {
            let mut components: Vec<SymmetryGroup> = vec![U1Group.into()];
            components.insert(position, u1_z2().into());
            assert_eq!(
                ProductGroup::new(components),
                Err(Error::Type(format!(
                    "Component {position} is a ProductGroup. Nested ProductGroups are not allowed."
                )))
            );
        }
    }

    #[test]
    fn construction_rejects_several_unitary_components() {
        let components = vec![SU2Group.into(), U1Group.into(), SU2Group.into()];
        assert_eq!(
            ProductGroup::new(components),
            Err(Error::Value(
                "ProductGroup allows at most one UnitaryGroup component. Found at indices: [0, 2]"
                    .to_owned()
            ))
        );
    }

    #[test]
    fn construction_requires_the_unitary_component_last() {
        assert_eq!(
            ProductGroup::new(vec![SU2Group.into(), U1Group.into(), Z2Group.into()]),
            Err(Error::Value(
                "UnitaryGroup component must be the last component. Found at index 0, expected \
                 index 2"
                    .to_owned()
            ))
        );
        assert!(ProductGroup::new(vec![U1Group.into(), Z2Group.into(), SU2Group.into()]).is_ok());
    }

    #[test]
    fn products_compare_by_their_components_in_order() {
        assert_eq!(u1_z2(), u1_z2());
        assert_ne!(u1_z2(), u1_u1());
        assert_ne!(u1_z2(), product(vec![Z2Group.into(), U1Group.into()]));
    }

    // Component access

    #[test]
    fn get_component_reads_in_range() {
        let group = u1_z2();
        assert_eq!(group.get_component(0), Ok(ElementaryGroup::U1(U1Group)));
        assert_eq!(group.get_component(1), Ok(ElementaryGroup::Z2(Z2Group)));
    }

    #[test]
    fn get_component_rejects_out_of_range_positions() {
        let group = u1_z2();
        for i in [2, -1, i64::MAX, i64::MIN] {
            assert_eq!(
                group.get_component(i),
                Err(Error::Index(format!(
                    "Component index {i} out of range [0, 2)"
                )))
            );
        }
    }

    // Dual and irrep dimension

    #[test]
    fn dual_acts_component_by_component() {
        assert_eq!(
            u1_u1().dual(&Charge::from([2, 3])),
            Ok(Charge::from([-2, -3]))
        );
        assert_eq!(
            u1_z2().dual(&Charge::from([3, 1])),
            Ok(Charge::from([-3, 1]))
        );
        assert_eq!(
            u1_z2().dual(&Charge::from([3, 3])),
            Ok(Charge::from([-3, 1]))
        );
        assert_eq!(
            u1_su2().dual(&Charge::from([-1, 3])),
            Ok(Charge::from([1, 3]))
        );
    }

    #[test]
    fn dual_pairs_a_tuple_of_the_wrong_length_as_far_as_it_goes() {
        assert_eq!(u1_u1().dual(&Charge::from([2])), Ok(Charge::from([-2])));
        assert_eq!(
            u1_u1().dual(&Charge::from([2, 3, 4])),
            Ok(Charge::from([-2, -3]))
        );
    }

    #[test]
    fn dual_needs_a_tuple_and_checks_overflow() {
        assert_eq!(
            u1_u1().dual(&Charge::Int(1)),
            Err(Error::Type(
                "ProductGroup charge must be a tuple, got int".to_owned()
            ))
        );
        assert_eq!(u1_u1().dual(&Charge::from([0, i64::MIN])), Err(overflow()));
    }

    #[test]
    fn irrep_dimension_is_the_product_of_the_components() {
        assert_eq!(u1_u1().irrep_dim(&Charge::from([2, 3])), Ok(1));
        assert_eq!(u1_su2().irrep_dim(&Charge::from([5, 4])), Ok(5));
        assert_eq!(u1_su2().irrep_dim(&Charge::from([5])), Ok(1));
        assert!(matches!(
            u1_su2().irrep_dim(&Charge::Int(0)),
            Err(Error::Type(_))
        ));
        assert_eq!(
            u1_su2().irrep_dim(&Charge::from([0, i64::MAX])),
            Err(overflow())
        );
    }

    // Validation

    #[test]
    fn validation_accepts_well_formed_charges() {
        assert_eq!(u1_u1().validate_charge(&Charge::from([5, -3])), Ok(()));
        assert_eq!(u1_su2().validate_charge(&Charge::from([-1, 3])), Ok(()));
    }

    #[test]
    fn validation_rejects_a_charge_that_is_not_a_tuple() {
        assert_eq!(
            u1_u1().validate_charge(&Charge::Int(5)),
            Err(Error::Type(
                "ProductGroup charge must be a tuple, got int".to_owned()
            ))
        );
    }

    #[test]
    fn validation_rejects_the_wrong_length() {
        for values in [&[1][..], &[1, 2, 3][..]] {
            assert_eq!(
                u1_u1().validate_charge(&Charge::from(values.to_vec())),
                Err(Error::Value(format!(
                    "Charge tuple length {} does not match number of components 2",
                    values.len()
                )))
            );
        }
    }

    #[test]
    fn validation_names_the_invalid_component() {
        assert_eq!(
            u1_z2().validate_charge(&Charge::from([3, 2])),
            Err(Error::Value(
                "Invalid charge for component 1 (Z2): Z2 charge must be 0 or 1".to_owned()
            ))
        );
        assert_eq!(
            u1_su2().validate_charge(&Charge::from([0, -2])),
            Err(Error::Value(
                "Invalid charge for component 1 (SU2): SU2 quantum number (2j) must be \
                 non-negative, got -2"
                    .to_owned()
            ))
        );
    }

    #[test]
    fn invalid_component_wraps_any_message() {
        let group = u1_z2();
        let error = group.invalid_component(0, &U1Group.charge_type_error("float"));
        assert_eq!(
            error,
            Error::Value(
                "Invalid charge for component 0 (U1): U1 charge must be an int".to_owned()
            )
        );
        // A position past the components still yields a message.
        assert_eq!(
            group
                .invalid_component(5, &Error::Value("bad".to_owned()))
                .message(),
            "Invalid charge for component 5 (?): bad"
        );
    }

    // Unique fusion

    #[test]
    fn unique_fusion_acts_component_by_component() {
        let group = u1_u1();
        assert_eq!(
            group.fuse_unique(&tuples(&[&[2, 3], &[1, -1]])),
            Ok(Charge::from([3, 2]))
        );
        assert_eq!(
            group.fuse_unique(&tuples(&[&[1, 2], &[3, 4], &[5, 6]])),
            Ok(Charge::from([9, 12]))
        );
        assert_eq!(
            group.fuse_unique(&tuples(&[&[4, -4]])),
            Ok(Charge::from([4, -4]))
        );
        assert_eq!(group.fuse_unique(&[]), Ok(Charge::from([0, 0])));
        assert_eq!(
            u1_z2().fuse_unique(&tuples(&[&[1, 1], &[2, 1]])),
            Ok(Charge::from([3, 0]))
        );
    }

    #[test]
    fn unique_fusion_ignores_extra_entries_and_rejects_missing_ones() {
        let group = u1_u1();
        assert_eq!(
            group.fuse_unique(&tuples(&[&[1, 2, 9], &[1, 2]])),
            Ok(Charge::from([2, 4]))
        );
        assert_eq!(
            group.fuse_unique(&tuples(&[&[1, 2], &[1]])),
            Err(Error::Index("tuple index out of range".to_owned()))
        );
        assert!(matches!(
            group.fuse_unique(&[Charge::Int(1)]),
            Err(Error::Type(_))
        ));
    }

    #[test]
    fn unique_fusion_is_refused_with_a_unitary_component() {
        assert_eq!(
            u1_su2().fuse_unique(&tuples(&[&[0, 0]])),
            Err(Error::Type(
                "ProductGroup U1×SU2 contains a non-Abelian component. Use fuse_channels() for \
                 multi-channel fusion instead."
                    .to_owned()
            ))
        );
    }

    #[test]
    fn unique_fusion_checks_overflow() {
        assert_eq!(
            u1_u1().fuse_unique(&tuples(&[&[i64::MAX, 0], &[1, 0]])),
            Err(overflow())
        );
    }

    // Channel fusion

    #[test]
    fn channel_fusion_of_no_charge_or_one_charge() {
        assert_eq!(u1_su2().fuse_channels(&[]), Ok(vec![Charge::from([0, 0])]));
        assert_eq!(
            u1_su2().fuse_channels(&tuples(&[&[3, 2]])),
            Ok(tuples(&[&[3, 2]]))
        );
        // A single charge is returned as given, with no check of its form.
        assert_eq!(
            u1_su2().fuse_channels(&[Charge::Int(7)]),
            Ok(vec![Charge::Int(7)])
        );
    }

    #[test]
    fn channel_fusion_of_abelian_products_has_one_channel() {
        let group = u1_z2();
        assert_eq!(
            group.fuse_channels(&tuples(&[&[2, 1], &[3, 0]])),
            Ok(tuples(&[&[5, 1]]))
        );
        assert_eq!(
            group.fuse_channels(&tuples(&[&[1, 1], &[2, 1], &[-1, 0], &[3, 1]])),
            Ok(tuples(&[&[5, 1]]))
        );
    }

    #[test]
    fn channel_fusion_with_a_unitary_component() {
        let group = u1_su2();
        assert_eq!(
            group.fuse_channels(&tuples(&[&[1, 1], &[0, 1]])),
            Ok(tuples(&[&[1, 0], &[1, 2]]))
        );
        assert_eq!(
            group.fuse_channels(&tuples(&[&[1, 1], &[0, 1], &[2, 1]])),
            Ok(tuples(&[&[3, 1], &[3, 3]]))
        );
        let three = product(vec![U1Group.into(), Z2Group.into(), SU2Group.into()]);
        assert_eq!(
            three.fuse_channels(&tuples(&[&[1, 1, 2], &[2, 1, 2]])),
            Ok(tuples(&[&[3, 0, 0], &[3, 0, 2], &[3, 0, 4]]))
        );
    }

    #[test]
    fn channel_fusion_reads_the_unitary_charge_from_the_last_entry() {
        // A tuple longer than the product contributes its last entry, as
        // indexing with -1 does in the prototype.
        assert_eq!(
            u1_su2().fuse_channels(&tuples(&[&[1, 9, 1], &[0, 1]])),
            Ok(tuples(&[&[1, 0], &[1, 2]]))
        );
        let su2 = product(vec![SU2Group.into()]);
        assert_eq!(
            su2.fuse_channels(&tuples(&[&[1], &[1]])),
            Ok(tuples(&[&[0], &[2]]))
        );
        assert_eq!(
            su2.fuse_channels(&tuples(&[&[1], &[]])),
            Err(Error::Index("tuple index out of range".to_owned()))
        );
    }

    #[test]
    fn channel_fusion_of_malformed_charges() {
        let group = u1_su2();
        // A one-entry tuple is read for both components, its only entry being
        // the first and the last, as the generic prototype reads it.
        assert_eq!(
            group.fuse_channels(&tuples(&[&[1, 1], &[0]])),
            Ok(tuples(&[&[1, 1]]))
        );
        assert!(matches!(
            group.fuse_channels(&[Charge::Int(0), Charge::Int(1)]),
            Err(Error::Type(_))
        ));
        assert!(matches!(
            group.fuse_channels(&tuples(&[&[1, 1], &[]])),
            Err(Error::Index(_))
        ));
    }

    #[test]
    fn channel_fusion_checks_overflow() {
        assert_eq!(
            u1_su2().fuse_channels(&tuples(&[&[i64::MAX, 0], &[1, 0]])),
            Err(overflow())
        );
        assert_eq!(
            u1_su2().fuse_channels(&tuples(&[&[0, i64::MAX], &[0, 1]])),
            Err(overflow())
        );
        assert_eq!(
            u1_z2().fuse_channels(&tuples(&[&[i64::MAX, 0], &[1, 0]])),
            Err(overflow())
        );
    }

    #[test]
    fn type_error_quotes_the_offending_type() {
        assert_eq!(
            u1_u1().charge_type_error("list").message(),
            "ProductGroup charge must be a tuple, got list"
        );
    }
}
