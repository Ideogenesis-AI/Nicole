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

//! The functional maneuvers give what the methods of the same name give, in
//! storage of their own.

use nicole::maneuver::permute;
use nicole::typing::Direction;
use tch::Kind;
use yuzuha::TestCacheGuard;

use super::{random, su2, u1};

use Direction::{In, Out};

#[test]
fn permutations_agree_with_the_method_and_own_their_blocks() {
    let _cache = TestCacheGuard::new();
    for make in [u1, su2] {
        let indices = [make(Out), make(In), make(In)];
        let tensor = random(&indices, &["i", "j", "k"], Kind::Double, 0);
        for order in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
            let copied = permute(&tensor, &order).unwrap();
            let viewed = tensor.permute(&order).unwrap();
            assert!(copied.equal(&viewed).unwrap());
            for (key, block) in copied.data() {
                assert_ne!(block.data_ptr(), viewed.data()[key].data_ptr());
            }
        }
    }
}
