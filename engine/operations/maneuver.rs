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

//! Standalone tensor maneuvers.
//!
//! Mirrors `nicole.proto.maneuver`. Where a method of [`Tensor`] returns
//! blocks that are views of its own, the function of the same name here
//! returns a tensor that owns its blocks, as the prototype's functions do.

use crate::Result;
use crate::bridge::deep_copy;
use crate::tensor::{Blocks, Tensor};

/// The tensor with its axes in the given order, holding copies of the
/// permuted blocks.
///
/// As [`Tensor::permute`], whose blocks are views, with every block copied
/// into storage of its own. The intertwiners take the R-symbol of the
/// permutation, which gives them new weights in either form.
///
/// # Errors
///
/// The errors of [`Tensor::permute`], and [`crate::Error::Runtime`] when
/// libtorch cannot copy a block.
pub fn permute(tensor: &Tensor, order: &[usize]) -> Result<Tensor> {
    let mut permuted = tensor.permute(order)?;
    let data = permuted
        .data()
        .iter()
        .map(|(key, block)| Ok((key.clone(), deep_copy(block)?)))
        .collect::<Result<Blocks>>()?;
    permuted.set_data(data);
    Ok(permuted)
}

#[cfg(test)]
mod tests {
    use tch::{Device, Kind};

    use super::*;
    use crate::index::Index;
    use crate::symmetry::U1Group;
    use crate::typing::{Charge, Direction, Sector};

    fn u1_tensor() -> Tensor {
        let index = |direction| {
            let sectors = vec![
                Sector::new(Charge::Int(0), 2).unwrap(),
                Sector::new(Charge::Int(1), 3).unwrap(),
            ];
            Index::new(direction, U1Group.into(), sectors).unwrap()
        };
        let indices = [index(Direction::Out), index(Direction::In)];
        Tensor::random(
            &indices,
            Kind::Double,
            None,
            Device::Cpu,
            false,
            |shape, kind, device| {
                Ok::<_, crate::Error>(tch::Tensor::f_randn(shape, (kind, device))?)
            },
        )
        .unwrap()
    }

    #[test]
    fn permuted_blocks_are_copies() {
        let tensor = u1_tensor();
        let viewed = tensor.permute(&[1, 0]).unwrap();
        let copied = permute(&tensor, &[1, 0]).unwrap();
        assert!(copied.equal(&viewed).unwrap());
        for (key, block) in copied.data() {
            assert_ne!(block.data_ptr(), viewed.data()[key].data_ptr());
        }
    }

    #[test]
    fn invalid_orders_are_refused() {
        let error = permute(&u1_tensor(), &[0, 0]).unwrap_err();
        assert_eq!(
            error,
            crate::Error::Value("Invalid permutation order".to_owned())
        );
    }
}
