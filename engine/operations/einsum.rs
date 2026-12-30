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

//! Einstein summation over symmetry-aware tensors.
//!
//! Mirrors `nicole.proto.einsum`. An equation such as `ij,jk->ik` names the
//! axes of each operand by letters and the axes of the outcome after `->`.
//! [`einsum`] carries it out by the operations of the engine: a letter
//! repeated within one operand traces the two axes by [`trace`], operands are
//! contracted from left to right by [`contract`] over the letters they share
//! and the outcome lacks, and the axes are finally permuted into the order
//! of the outcome by [`Tensor::permute`], whose blocks are views. No
//! contraction order is optimized.

use std::borrow::Cow;
use std::collections::HashSet;

use super::contract::{ContractAxes, TraceAxes, contract, trace};
use crate::tensor::{Tensor, promote_tensors};
use crate::{Error, Result};

/// Evaluate an Einstein summation equation on tensors.
///
/// The equation has the form `<inputs>-><output>`, the inputs one subscript
/// per tensor, separated by commas, and each subscript one letter per axis.
/// The tensors are cast to their common dtype first, by [`promote_tensors`].
///
/// A letter may appear at most twice in one subscript, which traces its two
/// axes. Each tensor after the first is then contracted with the outcome so
/// far over the letters both carry and the output lacks, each letter once;
/// no letters in common make the outer product. A letter both carry that the
/// output keeps stays on both sides, as `contract` cannot keep an axis
/// without summing over it. The output finally orders the axes, by
/// [`Tensor::permute`], so the blocks of a reordered operand are views of
/// its own.
///
/// A single tensor whose axes need neither a trace nor a new order, or an
/// output without letters, returns the outcome so far, which is the operand
/// itself, borrowed, when it was not cast.
///
/// # Errors
///
/// [`Error::Value`] for no tensors, an equation without `->`, a number of
/// subscripts other than that of the tensors, a subscript of a length other
/// than the order of its tensor, a letter that appears more than twice in
/// one subscript, and an output letter that labels no axis of the outcome;
/// the errors of [`promote_tensors`], [`trace`], [`contract`], and
/// [`Tensor::permute`], among them [`Error::Value`] for an output that does not
/// list every axis once.
///
/// # Examples
///
/// ```
/// use std::borrow::Cow;
///
/// use nicole::einsum::einsum;
/// use nicole::index::Index;
/// use nicole::symmetry::U1Group;
/// use nicole::tensor::Tensor;
/// use nicole::typing::{Charge, Direction, Sector};
/// use tch::{Device, Kind};
///
/// let sectors = vec![Sector::new(Charge::Int(0), 2)?, Sector::new(Charge::Int(1), 1)?];
/// let index = Index::new(Direction::Out, U1Group.into(), sectors)?;
/// let tags = Some(vec!["i".to_owned(), "i".to_owned()]);
/// let a = Tensor::zeros(&[index.clone(), index.flip()], Kind::Double, tags, Device::Cpu, false)?;
///
/// // A full trace gives a scalar; nothing to do gives the operand back.
/// assert!(einsum("ii->", &[&a])?.is_scalar());
/// assert!(matches!(einsum("ij->ij", &[&a])?, Cow::Borrowed(_)));
/// # Ok::<(), nicole::Error>(())
/// ```
pub fn einsum<'a>(equation: &str, tensors: &[&'a Tensor]) -> Result<Cow<'a, Tensor>> {
    if tensors.is_empty() {
        return Err(Error::Value(
            "einsum requires at least one input tensor.".to_owned(),
        ));
    }
    let tensors = promote_tensors(tensors)?;
    let (inputs, output) = parse_equation(equation, &tensors)?;
    let mut operands = tensors
        .into_iter()
        .zip(inputs)
        .map(|(tensor, subscript)| trace_within(tensor, subscript))
        .collect::<Result<Vec<_>>>()?
        .into_iter();
    let Some((mut current, mut current_sub)) = operands.next() else {
        return Err(Error::Value(
            "einsum requires at least one input tensor.".to_owned(),
        ));
    };

    let kept: HashSet<char> = output.iter().copied().collect();
    for (next, next_sub) in operands {
        let mut letters: Vec<char> = Vec::new();
        for &letter in &current_sub {
            if next_sub.contains(&letter) && !kept.contains(&letter) && !letters.contains(&letter) {
                letters.push(letter);
            }
        }
        let axes_a = positions(&current_sub, &letters)?;
        let axes_b = positions(&next_sub, &letters)?;
        let axes = ContractAxes::Pairs {
            a: &axes_a,
            b: &axes_b,
        };
        current = Cow::Owned(contract(&current, &next, axes, None)?);
        current_sub = current_sub
            .iter()
            .chain(&next_sub)
            .filter(|letter| !letters.contains(letter))
            .copied()
            .collect();
    }
    permute_to_output(current, &current_sub, &output)
}

/// The subscript of each input and the output of an equation, as letters,
/// checked against the tensors.
fn parse_equation(
    equation: &str,
    tensors: &[Cow<'_, Tensor>],
) -> Result<(Vec<Vec<char>>, Vec<char>)> {
    let Some((lhs, output)) = equation.split_once("->") else {
        return Err(Error::Value(
            "einsum equation must contain '->'. Implicit output subscripts are not supported."
                .to_owned(),
        ));
    };
    let inputs: Vec<&str> = lhs.split(',').collect();
    if inputs.len() != tensors.len() {
        return Err(Error::Value(format!(
            "einsum equation has {} subscript(s) but {} tensor(s) were provided.",
            inputs.len(),
            tensors.len()
        )));
    }
    for (i, (subscript, tensor)) in inputs.iter().zip(tensors).enumerate() {
        let length = subscript.chars().count();
        let order = tensor.indices().len();
        if length != order {
            return Err(Error::Value(format!(
                "Subscript '{subscript}' for tensor {i} has length {length} but the tensor has \
                 order {order}."
            )));
        }
    }
    Ok((
        inputs
            .iter()
            .map(|subscript| subscript.chars().collect())
            .collect(),
        output.chars().collect(),
    ))
}

/// Trace the axes of each letter that appears twice in the subscript of a
/// tensor, and return the outcome with the letters that remain.
fn trace_within(
    tensor: Cow<'_, Tensor>,
    subscript: Vec<char>,
) -> Result<(Cow<'_, Tensor>, Vec<char>)> {
    // The letters in the order of their first appearance, each with its
    // positions.
    let mut letters: Vec<(char, Vec<usize>)> = Vec::new();
    for (position, &letter) in subscript.iter().enumerate() {
        match letters.iter_mut().find(|(seen, _)| *seen == letter) {
            Some((_, positions)) => positions.push(position),
            None => letters.push((letter, vec![position])),
        }
    }
    let mut pairs = Vec::new();
    for (letter, positions) in &letters {
        match positions.as_slice() {
            [_] => {}
            [first, second] => pairs.push((*first, *second)),
            _ => {
                return Err(Error::Value(format!(
                    "Subscript letter '{letter}' appears {} times. At most two occurrences (one \
                     trace pair) are supported per input tensor.",
                    positions.len()
                )));
            }
        }
    }
    if pairs.is_empty() {
        return Ok((tensor, subscript));
    }

    let traced = trace(&tensor, TraceAxes::Pairs(&pairs))?.into_owned();
    let remaining = subscript
        .iter()
        .enumerate()
        .filter(|(position, _)| !pairs.iter().any(|&(a, b)| a == *position || b == *position))
        .map(|(_, &letter)| letter)
        .collect();
    Ok((Cow::Owned(traced), remaining))
}

/// The tensor with its axes, labeled by `subscript`, in the order of
/// `output`, its blocks permuted views; the tensor as it is for an empty
/// output or an order that changes nothing.
fn permute_to_output<'a>(
    tensor: Cow<'a, Tensor>,
    subscript: &[char],
    output: &[char],
) -> Result<Cow<'a, Tensor>> {
    if output.is_empty() {
        return Ok(tensor);
    }
    let order = positions(subscript, output)?;
    if order.iter().copied().eq(0..subscript.len()) {
        return Ok(tensor);
    }
    Ok(Cow::Owned(tensor.permute(&order)?))
}

/// The first position in `subscript` of each of `letters`.
fn positions(subscript: &[char], letters: &[char]) -> Result<Vec<usize>> {
    letters
        .iter()
        .map(|letter| {
            subscript
                .iter()
                .position(|candidate| candidate == letter)
                .ok_or_else(|| Error::Value(format!("'{letter}' is not in list")))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use tch::{Device, Kind};

    use super::*;
    use crate::index::Index;
    use crate::symmetry::U1Group;
    use crate::typing::{Charge, Direction, Sector};

    fn pair() -> Tensor {
        let sectors = vec![
            Sector::new(Charge::Int(0), 2).unwrap(),
            Sector::new(Charge::Int(1), 1).unwrap(),
        ];
        let index = Index::new(Direction::Out, U1Group.into(), sectors).unwrap();
        let itags = Some(vec!["i".to_owned(), "i".to_owned()]);
        Tensor::zeros(
            &[index.clone(), index.flip()],
            Kind::Double,
            itags,
            Device::Cpu,
            false,
        )
        .unwrap()
    }

    fn value(message: &str) -> Error {
        Error::Value(message.to_owned())
    }

    #[test]
    fn equations_are_checked_against_the_tensors() {
        let tensor = pair();
        let error = |equation, tensors: &[&Tensor]| einsum(equation, tensors).unwrap_err();
        assert_eq!(
            error("ij->ij", &[]),
            value("einsum requires at least one input tensor.")
        );
        assert_eq!(
            error("ij", &[&tensor]),
            value(
                "einsum equation must contain '->'. Implicit output subscripts are not supported."
            )
        );
        assert_eq!(
            error("ij,jk->ik", &[&tensor]),
            value("einsum equation has 2 subscript(s) but 1 tensor(s) were provided.")
        );
        assert_eq!(
            error("ijk->ijk", &[&tensor]),
            value("Subscript 'ijk' for tensor 0 has length 3 but the tensor has order 2.")
        );
        assert_eq!(error("ij->iz", &[&tensor]), value("'z' is not in list"));
    }

    #[test]
    fn letters_trace_at_most_one_pair_per_tensor() {
        let tensor = pair();
        let traced = trace_within(Cow::Borrowed(&tensor), vec!['i', 'j', 'i', 'i']);
        assert_eq!(
            traced.map(|_| ()).unwrap_err(),
            value(
                "Subscript letter 'i' appears 3 times. At most two occurrences (one trace pair) \
                 are supported per input tensor."
            )
        );
        let (traced, remaining) = trace_within(Cow::Borrowed(&tensor), vec!['i', 'i']).unwrap();
        assert!(traced.is_scalar());
        assert_eq!(remaining, Vec::new());
    }

    #[test]
    fn operands_needing_nothing_are_returned_borrowed() {
        let tensor = pair();
        for equation in ["ij->ij", "ij->"] {
            let outcome = einsum(equation, &[&tensor]).unwrap();
            assert!(
                matches!(outcome, Cow::Borrowed(borrowed) if std::ptr::eq(borrowed, &raw const tensor))
            );
        }
        let transposed = einsum("ij->ji", &[&tensor]).unwrap();
        assert!(matches!(transposed, Cow::Owned(_)));
        assert!(einsum("ii->", &[&tensor]).unwrap().is_scalar());
    }

    #[test]
    fn reorderings_are_views_of_the_operand() {
        let tensor = pair();
        let transposed = einsum("ij->ji", &[&tensor]).unwrap();
        for (key, block) in transposed.data() {
            let source = &tensor.data()[&[key[1].clone(), key[0].clone()][..]];
            assert_eq!(block.data_ptr(), source.data_ptr());
        }
    }

    #[test]
    fn positions_are_those_of_first_appearance() {
        assert_eq!(positions(&['a', 'b', 'a'], &['a', 'b']).unwrap(), [0, 1]);
        assert_eq!(positions(&['a', 'b'], &[]).unwrap(), Vec::<usize>::new());
    }
}
