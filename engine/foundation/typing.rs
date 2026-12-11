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

//! Value types shared across the engine: charges, directions, sectors, axes,
//! and scalars, with the dtype helpers of the tensor core.
//!
//! Mirrors `nicole.proto.typing`. A dtype of torch is a [`Kind`] of `tch`.

use std::fmt;

use tch::{Device, Kind, Tensor};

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

/// An axis of a tensor: the position of one of its indices, or the tag of
/// the indices that carry it.
///
/// The prototype takes either one where an argument accepts an `int` or a
/// `str`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    /// The position of an index, a Python `int`.
    Position(usize),
    /// The `itag` of an index, a Python `str`.
    Tag(String),
}

/// A Python number, as the engine takes a scalar and as it gives back the
/// value of a one-element tensor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
    /// A Python `bool`.
    Bool(bool),
    /// A Python `int`, within the range of `i64`.
    Int(i64),
    /// A Python `float`.
    Float(f64),
    /// A Python `complex`.
    Complex {
        /// The real part.
        re: f64,
        /// The imaginary part.
        im: f64,
    },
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

/// The name of the dtype of `kind`, the attribute of `torch` that holds it,
/// such as `float64`.
#[must_use]
pub const fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Uint8 => "uint8",
        Kind::Int8 => "int8",
        Kind::Int16 => "int16",
        Kind::Int => "int32",
        Kind::Int64 => "int64",
        Kind::Half => "float16",
        Kind::Float => "float32",
        Kind::Double => "float64",
        Kind::ComplexHalf => "complex32",
        Kind::ComplexFloat => "complex64",
        Kind::ComplexDouble => "complex128",
        Kind::Bool => "bool",
        Kind::QInt8 => "qint8",
        Kind::QUInt8 => "quint8",
        Kind::QInt32 => "qint32",
        Kind::BFloat16 => "bfloat16",
        Kind::Float8e5m2 => "float8_e5m2",
        Kind::Float8e4m3fn => "float8_e4m3fn",
        Kind::Float8e5m2fnuz => "float8_e5m2fnuz",
        Kind::Float8e4m3fnuz => "float8_e4m3fnuz",
    }
}

/// Whether `kind` is a complex dtype, as `dtype.is_complex` tells.
#[must_use]
pub const fn is_complex(kind: Kind) -> bool {
    matches!(
        kind,
        Kind::ComplexHalf | Kind::ComplexFloat | Kind::ComplexDouble
    )
}

/// Whether `kind` is a real floating-point dtype, as
/// `dtype.is_floating_point` tells.
#[must_use]
pub const fn is_floating_point(kind: Kind) -> bool {
    matches!(
        kind,
        Kind::Half
            | Kind::BFloat16
            | Kind::Float
            | Kind::Double
            | Kind::Float8e5m2
            | Kind::Float8e4m3fn
            | Kind::Float8e5m2fnuz
            | Kind::Float8e4m3fnuz
    )
}

/// The complex dtype that pairs with `kind`.
///
/// The prototype's `complex_dtype_for`. A complex dtype is returned
/// unchanged, a floating-point dtype gives the complex dtype of its
/// precision, with `bfloat16` giving `complex64`, and any other dtype gives
/// `complex128`.
#[must_use]
pub const fn complex_kind_for(kind: Kind) -> Kind {
    match kind {
        Kind::Half | Kind::ComplexHalf => Kind::ComplexHalf,
        Kind::BFloat16 | Kind::Float | Kind::ComplexFloat => Kind::ComplexFloat,
        _ => Kind::ComplexDouble,
    }
}

/// The real dtype that pairs with `kind`.
///
/// The prototype's `real_dtype_for`. A complex dtype gives the real dtype of
/// its precision, and any other dtype is returned unchanged.
#[must_use]
pub const fn real_kind_for(kind: Kind) -> Kind {
    match kind {
        Kind::ComplexHalf => Kind::Half,
        Kind::ComplexFloat => Kind::Float,
        Kind::ComplexDouble => Kind::Double,
        _ => kind,
    }
}

/// The common dtype of `a` and `b`, as `torch.promote_types` gives it.
///
/// `bool` gives way to any dtype, an integer to any floating-point or complex
/// dtype, and a real dtype to a complex one of at least its precision.
/// Within a category the wider dtype wins, with two exceptions: `uint8` and
/// `int8` meet at `int16`, and `float16` and `bfloat16` at `float32`.
///
/// # Errors
///
/// [`Error::Runtime`] for two distinct dtypes of which one is quantized or of
/// eight-bit floating point, which torch does not promote either.
pub fn promote_kinds(a: Kind, b: Kind) -> Result<Kind> {
    use Category::{Bool, Complex, Floating, Integer};
    if a == b {
        return Ok(a);
    }
    let unsupported = || {
        Error::Runtime(format!(
            "Promotion of {} and {} is not supported",
            kind_name(a),
            kind_name(b)
        ))
    };
    let (Some(category_a), Some(category_b)) = (category(a), category(b)) else {
        return Err(unsupported());
    };
    let wider = |a: Kind, b: Kind| if bits(a) >= bits(b) { a } else { b };
    Ok(match (category_a, category_b) {
        (Bool, _) => b,
        (_, Bool) => a,
        (Integer, Integer) => match (a, b) {
            (Kind::Uint8, Kind::Int8) | (Kind::Int8, Kind::Uint8) => Kind::Int16,
            _ => wider(a, b),
        },
        (Integer, _) => b,
        (_, Integer) => a,
        (Floating, Floating) => match (a, b) {
            (Kind::Half, Kind::BFloat16) | (Kind::BFloat16, Kind::Half) => Kind::Float,
            _ => wider(a, b),
        },
        (Complex, Complex) => wider(a, b),
        (Floating, Complex) => complex_holding(a, b),
        (Complex, Floating) => complex_holding(b, a),
    })
}

/// The dtype a tensor of `kind` takes on after meeting `scalar`.
///
/// The prototype's `scalar_result_dtype`. A complex scalar gives the complex
/// dtype that pairs with `kind`, by [`complex_kind_for`]. A floating-point or
/// complex `kind` is kept under any other scalar, and so is an integer or
/// boolean `kind` under an integer or boolean scalar. An integer or boolean
/// `kind` meeting a `float` widens to the default dtype of torch, which
/// `torch.set_default_dtype` sets for Python and Rust alike.
///
/// # Errors
///
/// [`Error::Runtime`] when libtorch fails to report its default dtype.
pub fn scalar_result_kind(kind: Kind, scalar: Scalar) -> Result<Kind> {
    match scalar {
        Scalar::Complex { .. } => Ok(complex_kind_for(kind)),
        _ if is_floating_point(kind) || is_complex(kind) => Ok(kind),
        Scalar::Float(_) => default_float_kind(),
        Scalar::Bool(_) | Scalar::Int(_) => Ok(kind),
    }
}

/// The default floating-point dtype of torch.
///
/// `tch` does not expose it, so it is read off the dtype an integer tensor
/// takes when scaled by a `float`, which is the default dtype by the rules
/// of type promotion.
fn default_float_kind() -> Result<Kind> {
    Ok(Tensor::f_from_slice(&[0_i64])?.f_mul_scalar(0.5)?.kind())
}

/// The categories of `torch.promote_types`, from the lowest to the highest.
#[derive(Clone, Copy)]
enum Category {
    Bool,
    Integer,
    Floating,
    Complex,
}

/// The promotion category of `kind`, or `None` for a quantized or eight-bit
/// floating-point dtype, which promote to nothing else.
const fn category(kind: Kind) -> Option<Category> {
    match kind {
        Kind::Bool => Some(Category::Bool),
        Kind::Uint8 | Kind::Int8 | Kind::Int16 | Kind::Int | Kind::Int64 => Some(Category::Integer),
        Kind::Half | Kind::BFloat16 | Kind::Float | Kind::Double => Some(Category::Floating),
        Kind::ComplexHalf | Kind::ComplexFloat | Kind::ComplexDouble => Some(Category::Complex),
        _ => None,
    }
}

/// The width of `kind` in bits; for a complex dtype, that of each part.
const fn bits(kind: Kind) -> u32 {
    match kind {
        Kind::Uint8 | Kind::Int8 => 8,
        Kind::Int16 | Kind::Half | Kind::BFloat16 | Kind::ComplexHalf => 16,
        Kind::Int | Kind::Float | Kind::ComplexFloat => 32,
        _ => 64,
    }
}

/// The narrowest complex dtype that holds both the floating-point `real` and
/// the complex `complex`.
const fn complex_holding(real: Kind, complex: Kind) -> Kind {
    match (real, complex) {
        (Kind::Double, _) | (_, Kind::ComplexDouble) => Kind::ComplexDouble,
        // `complex32` has the parts of `float16`, which cannot hold a
        // `bfloat16` or a `float32`.
        (Kind::Half, Kind::ComplexHalf) => Kind::ComplexHalf,
        _ => Kind::ComplexFloat,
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

    // Dtype predicates and pairs

    #[test]
    fn kind_names_are_the_attributes_of_torch() {
        let names = [
            (Kind::Uint8, "uint8"),
            (Kind::Int8, "int8"),
            (Kind::Int16, "int16"),
            (Kind::Int, "int32"),
            (Kind::Int64, "int64"),
            (Kind::Half, "float16"),
            (Kind::Float, "float32"),
            (Kind::Double, "float64"),
            (Kind::ComplexHalf, "complex32"),
            (Kind::ComplexFloat, "complex64"),
            (Kind::ComplexDouble, "complex128"),
            (Kind::Bool, "bool"),
            (Kind::QInt8, "qint8"),
            (Kind::QUInt8, "quint8"),
            (Kind::QInt32, "qint32"),
            (Kind::BFloat16, "bfloat16"),
            (Kind::Float8e5m2, "float8_e5m2"),
            (Kind::Float8e4m3fn, "float8_e4m3fn"),
            (Kind::Float8e5m2fnuz, "float8_e5m2fnuz"),
            (Kind::Float8e4m3fnuz, "float8_e4m3fnuz"),
        ];
        for (kind, name) in names {
            assert_eq!(kind_name(kind), name);
        }
    }

    #[test]
    fn predicates_split_complex_from_floating_point() {
        assert!(is_complex(Kind::ComplexFloat));
        assert!(!is_complex(Kind::Double));
        assert!(is_floating_point(Kind::BFloat16));
        assert!(!is_floating_point(Kind::ComplexDouble));
        assert!(!is_floating_point(Kind::Int64));
    }

    #[test]
    fn complex_and_real_kinds_pair_by_precision() {
        let pairs = [
            (Kind::Half, Kind::ComplexHalf),
            (Kind::Float, Kind::ComplexFloat),
            (Kind::Double, Kind::ComplexDouble),
        ];
        for (real, complex) in pairs {
            assert_eq!(complex_kind_for(real), complex);
            assert_eq!(complex_kind_for(complex), complex);
            assert_eq!(real_kind_for(complex), real);
            assert_eq!(real_kind_for(real), real);
        }
        assert_eq!(complex_kind_for(Kind::BFloat16), Kind::ComplexFloat);
        assert_eq!(complex_kind_for(Kind::Int64), Kind::ComplexDouble);
        assert_eq!(real_kind_for(Kind::Bool), Kind::Bool);
    }

    // promote_kinds

    #[test]
    fn promotion_follows_torch() {
        let cases = [
            (Kind::Bool, Kind::Uint8, Kind::Uint8),
            (Kind::Uint8, Kind::Int8, Kind::Int16),
            (Kind::Int, Kind::Int64, Kind::Int64),
            (Kind::Int64, Kind::Half, Kind::Half),
            (Kind::Half, Kind::BFloat16, Kind::Float),
            (Kind::Float, Kind::Double, Kind::Double),
            (Kind::Double, Kind::ComplexFloat, Kind::ComplexDouble),
            (Kind::Half, Kind::ComplexHalf, Kind::ComplexHalf),
            (Kind::BFloat16, Kind::ComplexHalf, Kind::ComplexFloat),
            (Kind::Int64, Kind::ComplexHalf, Kind::ComplexHalf),
            (Kind::ComplexFloat, Kind::ComplexDouble, Kind::ComplexDouble),
        ];
        for (a, b, expected) in cases {
            assert_eq!(promote_kinds(a, b), Ok(expected));
            assert_eq!(promote_kinds(b, a), Ok(expected));
        }
    }

    #[test]
    fn promotion_refuses_quantized_and_eight_bit_floats() {
        assert_eq!(promote_kinds(Kind::QInt8, Kind::QInt8), Ok(Kind::QInt8));
        assert_eq!(
            promote_kinds(Kind::Float8e5m2, Kind::Float),
            Err(Error::Runtime(
                "Promotion of float8_e5m2 and float32 is not supported".to_owned()
            ))
        );
        assert!(promote_kinds(Kind::Int, Kind::QUInt8).is_err());
    }

    // scalar_result_kind

    #[test]
    fn scalars_keep_or_widen_the_kind() {
        let complex = Scalar::Complex { re: 0.0, im: 1.0 };
        assert_eq!(
            scalar_result_kind(Kind::Float, complex),
            Ok(Kind::ComplexFloat)
        );
        assert_eq!(
            scalar_result_kind(Kind::Int64, complex),
            Ok(Kind::ComplexDouble)
        );
        assert_eq!(
            scalar_result_kind(Kind::Half, Scalar::Float(0.5)),
            Ok(Kind::Half)
        );
        assert_eq!(scalar_result_kind(Kind::Int, Scalar::Int(2)), Ok(Kind::Int));
        assert_eq!(
            scalar_result_kind(Kind::Bool, Scalar::Bool(true)),
            Ok(Kind::Bool)
        );
        assert_eq!(
            scalar_result_kind(Kind::Int, Scalar::Float(0.5)),
            default_float_kind()
        );
    }
}
