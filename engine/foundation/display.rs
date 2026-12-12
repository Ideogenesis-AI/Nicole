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

//! The text form of a tensor.
//!
//! Mirrors `tensor_summary` of `nicole.proto.display`, character for
//! character, numbers included: they are formatted as Python's `%g` formats
//! them. The summary of an index is [`Index::summary`](crate::index::Index).

use tch::Tensor as Dense;

use crate::blocks::BlockKey;
use crate::index::Index;
use crate::symmetry::{ElementaryGroup, SymmetryGroup};
use crate::tensor::{Tensor, first_value, prune_unused_sectors};
use crate::typing::{Charge, Direction, Scalar, kind_name};
use crate::{Error, Result};

/// The number of blocks a summary lists unless told which.
const MAX_LINES: usize = 9;

/// The blocks a summary lists.
#[derive(Clone, Copy)]
pub(crate) enum Rows<'a> {
    /// The first [`MAX_LINES`] in display order, numbered from one, with a
    /// count of the others.
    Leading,
    /// Those at the given 1-based positions in display order, all of them.
    Selected(&'a [usize]),
}

/// The multiline summary of `tensor` listing `rows`.
pub(crate) fn tensor_summary(tensor: &Tensor, rows: Rows<'_>) -> Result<String> {
    let data = tensor.data();
    let total_bytes: usize = data.values().map(nbytes).sum();
    let dtype_name = kind_name(tensor.kind());
    let label = tensor.label();

    if tensor.is_scalar() {
        let info_line = format!("\n  info:  0x {{ 1 x 0 }},   {label}");
        let Some(block) = data.get(&[][..]) else {
            return Ok(format!(
                "{info_line}\n  data:  0-D {dtype_name} (0 B)    [ empty ]"
            ));
        };
        if block.numel() != 1 {
            return Err(Error::Runtime(format!(
                "a Tensor with {} elements cannot be converted to Scalar",
                block.numel()
            )));
        }
        let value = format_scalar(first_value(block)?, 6);
        return Ok(format!(
            "{info_line}\n  data:  0-D {dtype_name} ({})    [ {value} ]",
            format_bytes(total_bytes)
        ));
    }

    let indices = prune_unused_sectors(tensor.indices(), data)?;
    let order = indices.len();
    let components = indices
        .first()
        .and_then(|index| index.sectors().first())
        .map_or(1, |sector| charge_components(sector.charge()).len());
    let itag_list: Vec<String> = tensor
        .itags()
        .iter()
        .zip(&indices)
        .map(|(tag, index)| {
            let star = if index.direction() == Direction::Out {
                "*"
            } else {
                ""
            };
            format!("{tag}{star}")
        })
        .collect();
    let info_line = format!(
        "\n  info:  {order}x {{ {} x {} }}  having '{}',  {label:>7},  {{ {} }}",
        data.len(),
        components.max(1),
        group_signature(&indices, components),
        itag_list.join(", ")
    );
    let multiplets: Vec<usize> = indices.iter().map(Index::dim).collect();
    let states: Vec<usize> = indices.iter().map(Index::num_states).collect();
    let data_line = format!(
        "  data:  {order}-D {dtype_name} ({})    {} => {}  @ norm = {}\n",
        format_bytes(total_bytes),
        count_list(&multiplets),
        count_list(&states),
        format_general(tensor.norm()?, 6)
    );

    let mut lines = vec![info_line, data_line];
    if data.is_empty() {
        lines.push("  (no sectors)".to_owned());
        return Ok(lines.join("\n"));
    }

    // Charges are padded to the widest component at their position over all
    // blocks, so the columns line up whichever blocks are listed.
    let mut widths: Vec<usize> = Vec::new();
    for key in data.keys() {
        for (position, charge) in key.iter().enumerate() {
            if widths.len() <= position {
                widths.push(1);
            }
            for component in charge_components(charge) {
                widths[position] = widths[position].max(component.to_string().len());
            }
        }
    }

    let (listed, omitted): (Vec<(usize, &BlockKey)>, usize) = match rows {
        Rows::Leading => {
            let keys = tensor.sorted_keys();
            let listed = keys
                .iter()
                .take(MAX_LINES)
                .enumerate()
                .map(|(i, key)| (i + 1, key));
            (listed.collect(), keys.len().saturating_sub(MAX_LINES))
        }
        Rows::Selected(ids) => {
            let listed = ids
                .iter()
                .map(|&id| Ok((id, tensor.key(id)?)))
                .collect::<Result<_>>()?;
            (listed, 0)
        }
    };
    for (id, key) in listed {
        lines.push(block_line(tensor, &indices, &widths, id, key)?);
    }
    if omitted > 0 {
        lines.push(format!("    ... ({omitted} more)"));
    }
    Ok(lines.join("\n"))
}

/// The line of the block of `key`, listed as number `id`.
fn block_line(
    tensor: &Tensor,
    indices: &[Index],
    widths: &[usize],
    id: usize,
    key: &BlockKey,
) -> Result<String> {
    let block = tensor
        .data()
        .get(key)
        .ok_or_else(|| Error::Key(crate::blocks::tuple_repr(key)))?;
    let shape = block.size();
    let intw = tensor.intw();

    // A generic block trails its components, which are no states, and its
    // charges label irreps of their own dimensions.
    let (state_shape, cgc_dims) = if intw.is_some() {
        let dims = key
            .iter()
            .enumerate()
            .map(|(i, charge)| {
                let index = indices.get(i).ok_or_else(|| {
                    Error::Index("Key length does not match number of indices".to_owned())
                })?;
                Ok(index.group().irrep_dim(charge)?.to_string())
            })
            .collect::<Result<Vec<_>>>()?;
        (&shape[..shape.len().saturating_sub(1)], dims.join("x"))
    } else {
        (&shape[..], vec!["1"; shape.len()].join("x"))
    };
    let state_dims = state_shape
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("x");
    let state_dims = or_one(state_dims);
    let cgc_dims = or_one(cgc_dims);

    let padded: Vec<String> = key
        .iter()
        .enumerate()
        .map(|(position, charge)| {
            let width = widths.get(position).copied().unwrap_or(1);
            charge_components(charge)
                .iter()
                .map(|component| format!("{component:>width$}"))
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    let charges = format!("[ {} ]", padded.join(" ; "));

    // The sign of a single weight shows how the block enters the tensor.
    let sign = match intw.and_then(|intw| intw.get(key)) {
        Some(bridge) if bridge.weights().numel() == 1 => match first_value(bridge.weights())? {
            Scalar::Complex { .. } => "{✕}",
            weight if scalar_is_non_negative(weight) => "{+}",
            _ => "{-}",
        },
        _ => "",
    };
    let head = format!("  {id:>4}.  {state_dims:<7} |  {cgc_dims:<7} {charges}");
    if block.numel() == 1 {
        let value = format_entry(first_value(block)?);
        Ok(format!("{head}  {value:>7}  {sign:>3}"))
    } else {
        Ok(format!(
            "{head}  {:>6}  {sign:>4}",
            format_bytes(nbytes(block))
        ))
    }
}

/// The signature of the group of `indices`: the name of a product, `A` per
/// component for U(1), the name of another Abelian group, and the name per
/// component for a generic group.
fn group_signature(indices: &[Index], components: usize) -> String {
    let Some(first) = indices.first() else {
        return String::new();
    };
    let group = first.group();
    let repeated = |label: &str| vec![label; components.max(1)].join(",");
    match group {
        SymmetryGroup::Product(_) => group.name().to_owned(),
        SymmetryGroup::Elementary(ElementaryGroup::U1(_)) => repeated("A"),
        SymmetryGroup::Elementary(_) if group.is_abelian() => group.name().to_owned(),
        SymmetryGroup::Elementary(_) => repeated(group.name()),
    }
}

/// The components of a charge: its entries, or the charge itself.
fn charge_components(charge: &Charge) -> Vec<i64> {
    match charge {
        Charge::Int(value) => vec![*value],
        Charge::Tuple(values) => values.to_vec(),
    }
}

/// Counts joined by ` x `, or `0` for none.
fn count_list(counts: &[usize]) -> String {
    if counts.is_empty() {
        return "0".to_owned();
    }
    counts
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(" x ")
}

/// `text`, or `1` when it is empty.
fn or_one(text: String) -> String {
    if text.is_empty() {
        "1".to_owned()
    } else {
        text
    }
}

/// The number of bytes the entries of a block take.
fn nbytes(block: &Dense) -> usize {
    block.numel() * block.kind().elt_size_in_bytes()
}

/// A number of bytes with a unit, such as `512 B` or `1.5 kB`.
fn format_bytes(size: usize) -> String {
    const UNITS: [&str; 5] = ["B", "kB", "MB", "GB", "TB"];
    #[allow(
        clippy::cast_precision_loss,
        reason = "a summary shows three digits, as Python's float() of the size does"
    )]
    let mut value = size as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{size} B")
    } else {
        format!("{} {}", format_general(value, 3), UNITS[unit])
    }
}

/// The entry of a one-element block, to four digits, with a trailing point
/// for a real value that shows neither a point nor an exponent.
fn format_entry(value: Scalar) -> String {
    if let Scalar::Complex { .. } = value {
        return format_scalar(value, 4);
    }
    let text = format_scalar(value, 4);
    if text.contains('.') || text.contains('e') {
        text
    } else {
        text + "."
    }
}

/// A scalar to `precision` significant digits; a complex one as its real
/// part, the sign of its imaginary part, and the modulus of that part.
fn format_scalar(value: Scalar, precision: usize) -> String {
    match value {
        Scalar::Complex { re, im } => {
            let sign = if im >= 0.0 { "+" } else { "-" };
            format!(
                "{}{sign}{}i",
                format_general(re, precision),
                format_general(im.abs(), precision)
            )
        }
        real => format_general(real_value(real), precision),
    }
}

/// The value of a real scalar as a float, as Python's `float()` gives it.
#[allow(
    clippy::cast_precision_loss,
    reason = "Python formats an int with `g` through its float"
)]
fn real_value(value: Scalar) -> f64 {
    match value {
        Scalar::Bool(value) => f64::from(u8::from(value)),
        Scalar::Int(value) => value as f64,
        Scalar::Float(value) => value,
        Scalar::Complex { re, .. } => re,
    }
}

/// Whether a real scalar is at least zero; `false` for NaN, as in Python.
fn scalar_is_non_negative(value: Scalar) -> bool {
    real_value(value) >= 0.0
}

/// `value` with `precision` significant digits, as Python's
/// `format(value, f".{precision}g")` gives it.
///
/// The value is rounded correctly to `precision` digits. With the decimal
/// exponent `exp` of the rounded value, it is written in positional notation
/// when `-4 <= exp < precision` and in scientific notation otherwise, with an
/// exponent of at least two digits. Trailing zeros are dropped, and so is a
/// point left without digits. A precision of zero counts as one.
pub(crate) fn format_general(value: f64, precision: usize) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    let precision = precision.max(1);
    // Rust's scientific notation rounds correctly, half to even, as Python
    // does; its digits and exponent are those of the rounded value.
    let scientific = format!("{value:.*e}", precision - 1);
    let (mantissa, exponent) = scientific
        .split_once('e')
        .unwrap_or((scientific.as_str(), "0"));
    let exp: i64 = exponent.parse().unwrap_or(0);
    let (sign, mantissa) = mantissa
        .strip_prefix('-')
        .map_or(("", mantissa), |unsigned| ("-", unsigned));
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();

    #[allow(
        clippy::cast_possible_wrap,
        reason = "a precision is a handful of digits"
    )]
    let positional = -4 <= exp && exp < precision as i64;
    let text = if positional {
        let (integer, fraction) = if let Ok(point) = usize::try_from(exp) {
            (digits[..=point].to_owned(), digits[point + 1..].to_owned())
        } else {
            let zeros = "0".repeat(usize::try_from(-exp - 1).unwrap_or(0));
            ("0".to_owned(), format!("{zeros}{digits}"))
        };
        with_fraction(integer, &fraction)
    } else {
        let mantissa = with_fraction(digits[..1].to_owned(), &digits[1..]);
        let exp_sign = if exp < 0 { '-' } else { '+' };
        format!("{mantissa}e{exp_sign}{:02}", exp.unsigned_abs())
    };
    format!("{sign}{text}")
}

/// `integer` followed by the point and `fraction` stripped of trailing zeros,
/// or by nothing when no digit is left.
fn with_fraction(integer: String, fraction: &str) -> String {
    let fraction = fraction.trim_end_matches('0');
    if fraction.is_empty() {
        integer
    } else {
        format!("{integer}.{fraction}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The expected texts are those of Python.

    #[test]
    fn general_format_is_that_of_python() {
        let cases = [
            (0.125, 2, "0.12"),
            (2.5, 1, "2"),
            (1e16, 6, "1e+16"),
            (-0.0, 6, "-0"),
            (123_456.0, 4, "1.235e+05"),
            (1e-5, 4, "1e-05"),
            (0.0001, 4, "0.0001"),
            (0.5, 0, "0.5"),
            (99_999.5, 5, "1e+05"),
            (1.0, 6, "1"),
            (1_234_567.0, 6, "1.23457e+06"),
            (1e-300, 3, "1e-300"),
            (1.5e300, 6, "1.5e+300"),
        ];
        for (value, precision, expected) in cases {
            assert_eq!(format_general(value, precision), expected, "{value}");
        }
    }

    #[test]
    fn general_format_names_what_is_not_finite() {
        assert_eq!(format_general(f64::NAN, 6), "nan");
        assert_eq!(format_general(f64::INFINITY, 6), "inf");
        assert_eq!(format_general(f64::NEG_INFINITY, 6), "-inf");
    }

    #[test]
    fn sizes_take_a_binary_unit() {
        let cases = [
            (0, "0 B"),
            (1023, "1023 B"),
            (1024, "1 kB"),
            (1536, "1.5 kB"),
            (1_000_000, "977 kB"),
            (5 << 30, "5 GB"),
            (3 << 50, "3.07e+03 TB"),
        ];
        for (size, expected) in cases {
            assert_eq!(format_bytes(size), expected);
        }
    }

    #[test]
    fn entries_show_a_point_or_an_exponent() {
        assert_eq!(format_entry(Scalar::Float(2.0)), "2.");
        assert_eq!(format_entry(Scalar::Float(0.25)), "0.25");
        assert_eq!(format_entry(Scalar::Float(1e7)), "1e+07");
        assert_eq!(format_entry(Scalar::Int(3)), "3.");
        assert_eq!(format_entry(Scalar::Bool(true)), "1.");
        assert_eq!(
            format_entry(Scalar::Complex { re: 1.0, im: -0.5 }),
            "1-0.5i"
        );
    }

    #[test]
    fn complex_scalars_show_the_modulus_of_their_imaginary_part() {
        assert_eq!(
            format_scalar(Scalar::Complex { re: 0.0, im: 2.0 }, 6),
            "0+2i"
        );
        assert_eq!(
            format_scalar(Scalar::Complex { re: -1.5, im: -2.0 }, 6),
            "-1.5-2i"
        );
    }

    #[test]
    fn nan_is_not_non_negative() {
        assert!(scalar_is_non_negative(Scalar::Int(0)));
        assert!(!scalar_is_non_negative(Scalar::Float(-1.0)));
        assert!(!scalar_is_non_negative(Scalar::Float(f64::NAN)));
    }

    #[test]
    fn scalars_show_their_entry_or_none() {
        let mut scalar =
            Tensor::from_scalar(Scalar::Int(7), tch::Kind::Int, "s", tch::Device::Cpu, false)
                .unwrap();
        assert_eq!(
            tensor_summary(&scalar, Rows::Leading).unwrap(),
            "\n  info:  0x { 1 x 0 },   s\n  data:  0-D int32 (4 B)    [ 7 ]"
        );
        scalar.set_data(crate::tensor::Blocks::from([(
            BlockKey::default(),
            Dense::zeros([2], (tch::Kind::Int, tch::Device::Cpu)),
        )]));
        assert_eq!(
            tensor_summary(&scalar, Rows::Leading),
            Err(Error::Runtime(
                "a Tensor with 2 elements cannot be converted to Scalar".to_owned()
            ))
        );
        scalar.set_data(crate::tensor::Blocks::new());
        assert_eq!(
            tensor_summary(&scalar, Rows::Leading).unwrap(),
            "\n  info:  0x { 1 x 0 },   s\n  data:  0-D int32 (0 B)    [ empty ]"
        );
    }

    #[test]
    fn counts_join_or_fall_back_to_zero() {
        assert_eq!(count_list(&[]), "0");
        assert_eq!(count_list(&[2, 3]), "2 x 3");
        assert_eq!(or_one(String::new()), "1");
        assert_eq!(or_one("2x2".to_owned()), "2x2");
    }
}
