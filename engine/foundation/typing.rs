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

//! Value types shared across the engine: charges, directions, and sectors.
//!
//! Mirrors `nicole.proto.typing`. Of the dtype helpers of that module, only
//! [`normalize_kind_for_device`] is ported so far, for the intertwiners; the
//! others follow with the tensor core, which is their only user.

use std::fmt;

use tch::{Device, Kind};

use crate::{Error, Result};

/// A conserved quantity, the label of an irreducible representation.
///
/// The prototype admits any hashable value as a charge. The groups it ships
/// use exactly two forms, and these are the forms of the engine:
///
/// - [`Charge::Int`] for the elementary groups, a Python `int`. A `U1Group`
///   charge is any integer, a `Z2Group` charge a parity, and an `SU2Group`
///   charge twice the spin.
/// - [`Charge::Tuple`] for a `ProductGroup`, one integer per component, a
///   Python `tuple`. Products never nest, so the components are integers.
///
/// Python integers are unbounded and the engine's are 64 bits wide. Arithmetic
/// on charges is checked, and leaving that range is an [`Error::Overflow`].
///
/// The derived order agrees with Python on charges of one form, which are the
/// only ones Python can compare: integers numerically, tuples
/// lexicographically.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Charge {
    /// A charge of an elementary group.
    Int(i64),
    /// A charge of a product group, one entry per component.
    Tuple(Box<[i64]>),
}

impl Charge {
    /// The name of the Python type this charge converts to, `int` or `tuple`.
    ///
    /// Error messages of the prototype quote the type of an offending charge.
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Int(_) => "int",
            Self::Tuple(_) => "tuple",
        }
    }
}

impl From<i64> for Charge {
    fn from(value: i64) -> Self {
        Self::Int(value)
    }
}

impl From<Vec<i64>> for Charge {
    fn from(values: Vec<i64>) -> Self {
        Self::Tuple(values.into_boxed_slice())
    }
}

impl<const N: usize> From<[i64; N]> for Charge {
    fn from(values: [i64; N]) -> Self {
        Self::Tuple(Box::new(values))
    }
}

/// Formats the charge as Python's `repr` would: `3`, `(1, -2)`, or `(4,)`.
impl fmt::Display for Charge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(value) => write!(f, "{value}"),
            Self::Tuple(values) => {
                f.write_str("(")?;
                for (i, value) in values.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{value}")?;
                }
                // A one-element tuple keeps its trailing comma in Python.
                f.write_str(if values.len() == 1 { ",)" } else { ")" })
            }
        }
    }
}

/// Orientation flag of a tensor index.
///
/// The prototype's `Direction` is an `IntEnum` with `IN = +1` and `OUT = -1`;
/// [`Direction::value`] gives those integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Direction {
    /// An incoming index, `Direction.IN` with value `+1`.
    In,
    /// An outgoing index, `Direction.OUT` with value `-1`.
    Out,
}

impl Direction {
    /// The integer value of the direction, `+1` or `-1`.
    #[must_use]
    pub const fn value(self) -> i64 {
        match self {
            Self::In => 1,
            Self::Out => -1,
        }
    }

    /// The direction with the given integer value.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] for any value other than `+1` and `-1`, worded as
    /// Python's `Direction(value)` words it.
    pub fn from_value(value: i64) -> Result<Self> {
        match value {
            1 => Ok(Self::In),
            -1 => Ok(Self::Out),
            _ => Err(Error::Value(format!("{value} is not a valid Direction"))),
        }
    }

    /// The opposite orientation, `In` for `Out` and `Out` for `In`.
    #[must_use]
    pub const fn reverse(self) -> Self {
        match self {
            Self::In => Self::Out,
            Self::Out => Self::In,
        }
    }
}

/// A charge sector: a conserved charge and the number of states or multiplets
/// it spans.
///
/// The dimension is strictly positive, which [`Sector::new`] enforces.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Sector {
    charge: Charge,
    dim: usize,
}

impl Sector {
    /// A sector of `dim` states or multiplets carrying `charge`.
    ///
    /// The dimension is taken as a signed integer, as Python passes it, so that
    /// a negative dimension is reported like a zero one.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] when `dim` is not positive, as [`Sector::validate_dim`]
    /// reports it.
    pub fn new(charge: Charge, dim: i64) -> Result<Self> {
        let dim = Self::validate_dim(dim)?;
        Ok(Self { charge, dim })
    }

    /// A sector of a dimension already known to be positive, such as one
    /// computed from the dimensions of other sectors.
    pub(crate) fn from_parts(charge: Charge, dim: usize) -> Self {
        debug_assert!(dim > 0, "a sector dimension is positive");
        Self { charge, dim }
    }

    /// Check a sector dimension, and return it as a size.
    ///
    /// # Errors
    ///
    /// [`Error::Value`] when `dim` is zero or negative, and [`Error::Overflow`]
    /// when it exceeds the address space of the platform.
    pub fn validate_dim(dim: i64) -> Result<usize> {
        if dim <= 0 {
            return Err(Error::Value("Sector dimension must be positive".to_owned()));
        }
        usize::try_from(dim).map_err(|_| {
            Error::Overflow(format!(
                "Sector dimension {dim} exceeds the platform's address space"
            ))
        })
    }

    /// The conserved charge of the sector.
    #[must_use]
    pub const fn charge(&self) -> &Charge {
        &self.charge
    }

    /// The number of states or multiplets in the sector.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }
}

/// The dtype a tensor of `kind` takes on `device`.
///
/// The prototype's `normalize_dtype_for_device`. MPS has no double precision,
/// so `float64` becomes `float32` and `complex128` becomes `complex64` there;
/// every other combination is returned unchanged.
#[must_use]
pub const fn normalize_kind_for_device(kind: Kind, device: Device) -> Kind {
    match (device, kind) {
        (Device::Mps, Kind::Double) => Kind::Float,
        (Device::Mps, Kind::ComplexDouble) => Kind::ComplexFloat,
        _ => kind,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Charge

    #[test]
    fn charges_convert_from_integers_and_sequences() {
        assert_eq!(Charge::from(-3), Charge::Int(-3));
        assert_eq!(Charge::from(vec![1, 2]), Charge::Tuple(Box::new([1, 2])));
        assert_eq!(Charge::from([0, 0, 1]), Charge::Tuple(Box::new([0, 0, 1])));
    }

    #[test]
    fn type_names_are_those_of_python() {
        assert_eq!(Charge::Int(0).type_name(), "int");
        assert_eq!(Charge::from([0]).type_name(), "tuple");
    }

    #[test]
    fn display_is_the_python_repr() {
        assert_eq!(Charge::Int(-7).to_string(), "-7");
        assert_eq!(Charge::from([1, -2]).to_string(), "(1, -2)");
        assert_eq!(Charge::from([4]).to_string(), "(4,)");
        assert_eq!(Charge::from(Vec::new()).to_string(), "()");
    }

    #[test]
    fn order_agrees_with_python_within_a_form() {
        assert!(Charge::Int(-1) < Charge::Int(0));
        assert!(Charge::from([0, 5]) < Charge::from([1, -5]));
        assert!(Charge::from([1]) < Charge::from([1, 0]));
    }

    // Direction

    #[test]
    fn direction_values_are_those_of_the_prototype() {
        assert_eq!(Direction::In.value(), 1);
        assert_eq!(Direction::Out.value(), -1);
    }

    #[test]
    fn direction_round_trips_through_its_value() {
        for direction in [Direction::In, Direction::Out] {
            assert_eq!(Direction::from_value(direction.value()), Ok(direction));
        }
    }

    #[test]
    fn direction_rejects_other_values() {
        for value in [0, 2, -2, i64::MAX, i64::MIN] {
            assert_eq!(
                Direction::from_value(value),
                Err(Error::Value(format!("{value} is not a valid Direction")))
            );
        }
    }

    #[test]
    fn reverse_swaps_the_directions() {
        assert_eq!(Direction::In.reverse(), Direction::Out);
        assert_eq!(Direction::Out.reverse(), Direction::In);
        assert_eq!(Direction::In.reverse().reverse(), Direction::In);
    }

    // Sector

    #[test]
    fn sector_keeps_its_charge_and_dimension() {
        let sector = Sector::new(Charge::from([1, 2]), 3).unwrap();
        assert_eq!(sector.charge(), &Charge::from([1, 2]));
        assert_eq!(sector.dim(), 3);
    }

    #[test]
    fn sector_rejects_a_dimension_that_is_not_positive() {
        let expected = Err(Error::Value("Sector dimension must be positive".to_owned()));
        for dim in [0, -1, i64::MIN] {
            assert_eq!(Sector::new(Charge::Int(0), dim), expected);
        }
    }

    #[test]
    fn validate_dim_returns_the_size() {
        assert_eq!(Sector::validate_dim(1), Ok(1));
        assert_eq!(
            Sector::validate_dim(i64::MAX),
            usize::try_from(i64::MAX).map_err(|_| {
                Error::Overflow(format!(
                    "Sector dimension {} exceeds the platform's address space",
                    i64::MAX
                ))
            })
        );
    }

    #[test]
    fn sectors_compare_by_charge_and_dimension() {
        let sector = Sector::new(Charge::Int(0), 5).unwrap();
        assert_eq!(sector, Sector::new(Charge::Int(0), 5).unwrap());
        assert_ne!(sector, Sector::new(Charge::Int(1), 5).unwrap());
        assert_ne!(sector, Sector::new(Charge::Int(0), 3).unwrap());
    }

    // normalize_kind_for_device

    #[test]
    fn mps_has_no_double_precision() {
        assert_eq!(
            normalize_kind_for_device(Kind::Double, Device::Mps),
            Kind::Float
        );
        assert_eq!(
            normalize_kind_for_device(Kind::ComplexDouble, Device::Mps),
            Kind::ComplexFloat
        );
    }

    #[test]
    fn other_kinds_and_devices_are_left_alone() {
        for kind in [
            Kind::Float,
            Kind::ComplexFloat,
            Kind::Half,
            Kind::Int64,
            Kind::Bool,
        ] {
            assert_eq!(normalize_kind_for_device(kind, Device::Mps), kind);
        }
        for device in [Device::Cpu, Device::Cuda(0), Device::Vulkan] {
            for kind in [Kind::Double, Kind::ComplexDouble, Kind::Float] {
                assert_eq!(normalize_kind_for_device(kind, device), kind);
            }
        }
    }
}
