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

//! A product group combines its components entry by entry.

use nicole::symmetry::{SU2Group, U1Group, Z2Group};
use nicole::typing::Charge;

use super::{SU2_CHARGES, U1_CHARGES, Z2_CHARGES, fuse, product, product_charges};

#[test]
fn abelian_channel_fusion_is_the_unique_outcome() {
    // Only a product group offers both kinds of fusion.
    let group = product(vec![U1Group.into(), Z2Group.into()]);
    for a in product_charges(&[&U1_CHARGES, &Z2_CHARGES]) {
        let b = Charge::from([2, 1]);
        let unique = fuse(&group, &a, &b);
        assert_eq!(
            group.fuse_channels(&[a.clone(), b]).unwrap(),
            vec![unique],
            "{a}"
        );
    }
}

#[test]
fn a_product_irrep_is_the_tensor_product_of_its_components() {
    let group = product(vec![U1Group.into(), Z2Group.into(), SU2Group.into()]);
    for q in product_charges(&[&[-2, 5], &Z2_CHARGES, &SU2_CHARGES]) {
        let Charge::Tuple(entries) = &q else {
            panic!("a product charge is a tuple")
        };
        assert_eq!(group.irrep_dim(&q), Ok(entries[2] + 1), "{q}");
    }
}
