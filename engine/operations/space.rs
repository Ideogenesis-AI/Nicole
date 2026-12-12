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

//! Local Hilbert spaces and their operators.
//!
//! Mirrors `nicole.proto.space`: the presets `Spin`, `Ferm`, and `Band`,
//! each under the symmetries it supports. Every operator is built in
//! `float64` and then moved to the requested device, where MPS takes it in
//! `float32`.

use tch::{Device, Kind, Tensor as Dense};

use crate::blocks::BlockKey;
use crate::bridge::Bridge;
use crate::index::Index;
use crate::symmetry::{ProductGroup, SU2Group, SymmetryGroup, U1Group, Z2Group};
use crate::tensor::{Blocks, DEFAULT_ITAG, Intertwiners, Tensor};
use crate::typing::{Charge, Direction, Sector};
use crate::{Error, Result};

/// The label of every operator of a space.
pub const OPERATOR_LABEL: &str = "Operator";

/// The tag of the auxiliary index of an operator that changes charge.
pub const AUX_TAG: &str = "_aux_";

/// The options of [`load_space`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpaceOption {
    /// The total spin `J` of a `Spin` preset, a non-negative half-integer.
    pub j: Option<f64>,
    /// The device of the operators.
    pub device: Device,
}

/// A local Hilbert space, its operators, and its vacuum.
#[derive(Debug)]
pub struct Space {
    /// The index of the space, incoming.
    pub space: Index,
    /// The operators by name, in the order the prototype lists them.
    pub operators: Vec<(String, Tensor)>,
    /// The index of the vacuum: the neutral charge, of one dimension.
    pub vac: Index,
}

/// The space of the preset `preset` under the symmetry `preserv`.
///
/// | `preset` | `preserv` | operators |
/// | --- | --- | --- |
/// | `Spin` | `U1` | `Sz`, `Sp`, `Sm` |
/// | `Spin` | `SU2` | `S` |
/// | `Ferm` | `U1`, `Z2` | `F`, `Z` |
/// | `Band` | `U1,U1`, `Z2,U1` | `F_up`, `F_dn`, `Z`, `Sz`, `Sp`, `Sm` |
/// | `Band` | `U1,SU2`, `Z2,SU2` | `F`, `Z`, `S` |
///
/// A `Spin` preset takes its total spin from [`SpaceOption::j`]; a `Band`
/// preset ignores the spaces in `preserv`. The charge of a spin projection
/// `m` under U(1) is `2m`, and of a spin `j` under SU(2) is `2j`. The
/// operators of a generic group hold reduced matrix elements, split
/// between the blocks and the weights of their bridges.
///
/// # Errors
///
/// [`Error::Value`] for a preset or a symmetry not in the table, a `Spin`
/// preset without its total spin, and a total spin that is negative or not
/// a half-integer; [`Error::Overflow`] for a total spin too large for its
/// charges; and the errors of [`Tensor::to`].
pub fn load_space(preset: &str, preserv: &str, option: &SpaceOption) -> Result<Space> {
    let device = option.device;
    match preset {
        "Spin" => match preserv {
            "U1" => spin_u1(spin_charge(option.j)?, device),
            "SU2" => spin_su2(spin_charge(option.j)?, device),
            _ => Err(Error::Value(format!(
                "Unsupported symmetry '{preserv}' for Spin. Supported: 'U1', 'SU2'."
            ))),
        },
        "Ferm" => match preserv {
            "U1" => ferm(&U1Group.into(), [-1, 1], -2, device),
            "Z2" => ferm(&Z2Group.into(), [0, 1], 1, device),
            _ => Err(Error::Value(format!(
                "Unsupported symmetry '{preserv}' for Ferm. Supported: 'U1', 'Z2'."
            ))),
        },
        "Band" => match preserv.replace(' ', "").as_str() {
            "U1,U1" => band_u1u1(device),
            "Z2,U1" => band_z2u1(device),
            "U1,SU2" => band_su2(U1Group.into(), [-1, 0, 1], -1, device),
            "Z2,SU2" => band_su2(Z2Group.into(), [0, 1, 0], 1, device),
            _ => Err(Error::Value(format!(
                "Unsupported symmetry '{preserv}' for Band. Supported: 'U1,U1', 'Z2,U1', \
                 'U1,SU2', 'Z2,SU2'."
            ))),
        },
        _ => Err(Error::Value(format!(
            "Unsupported system preset '{preset}'. Supported types: 'Spin', 'Ferm', 'Band'."
        ))),
    }
}

/// The charge `2J` of a valid total spin `J`.
fn spin_charge(j: Option<f64>) -> Result<i64> {
    let Some(j) = j else {
        return Err(Error::Value(
            "Option 'J' (total spin) is required for Spin systems.".to_owned(),
        ));
    };
    if j < 0.0 {
        return Err(Error::Value(format!("J must be non-negative, got {j:?}")));
    }
    let two_j = 2.0 * j;
    if !two_j.is_finite() || two_j.fract() != 0.0 {
        return Err(Error::Value(format!(
            "J must be a half-integer (0, 0.5, 1, 1.5, ...), got {j:?}"
        )));
    }
    if two_j > f64::from(i32::MAX) {
        return Err(Error::Overflow(format!(
            "J = {j:?} exceeds the range of a spin charge"
        )));
    }
    #[allow(
        clippy::cast_possible_truncation,
        reason = "`two_j` is a whole number within the range of `i32`"
    )]
    Ok(two_j as i64)
}

/// `Spin` under U(1): one sector per projection `m`, of charge `2m`.
fn spin_u1(two_j: i64, device: Device) -> Result<Space> {
    let group = SymmetryGroup::from(U1Group);
    let j = half(two_j);
    let charges: Vec<i64> = (-two_j..=two_j).step_by(2).collect();
    let space = incoming(&group, charges.iter().map(|&q| (Charge::Int(q), 1)))?;

    let sz = collect(
        charges
            .iter()
            .map(|&q| (key(&[q, q]), block(&[half(q)], &[1, 1]))),
    )?;
    // The spherical components of the spin, `-S⁺/√2` and `S⁻/√2`.
    let sp = charges
        .windows(2)
        .map(|pair| {
            let m = half(pair[0]);
            let coeff = -(j * (j + 1.0) - m * (m + 1.0)).sqrt() / 2.0_f64.sqrt();
            (key(&[pair[1], pair[0], 2]), block(&[coeff], &[1, 1, 1]))
        })
        .collect::<Vec<_>>();
    let sm = charges
        .windows(2)
        .map(|pair| {
            let m = half(pair[1]);
            let coeff = (j * (j + 1.0) - m * (m - 1.0)).sqrt() / 2.0_f64.sqrt();
            (key(&[pair[0], pair[1], -2]), block(&[coeff], &[1, 1, 1]))
        })
        .collect::<Vec<_>>();

    let operators = vec![
        ("Sz", diagonal_operator(&space, sz, None, device)?),
        (
            "Sp",
            aux_operator(&space, Charge::Int(2), collect(sp)?, None, device)?,
        ),
        (
            "Sm",
            aux_operator(&space, Charge::Int(-2), collect(sm)?, None, device)?,
        ),
    ];
    finish(space, operators, &group)
}

/// `Spin` under SU(2): one sector of charge `2J`, and the spin as a rank-1
/// tensor of reduced matrix element `sqrt(J(J+1)(2J+1))`, `sqrt(J(J+1))` in
/// the block and `sqrt(2J+1)` in the weight.
fn spin_su2(two_j: i64, device: Device) -> Result<Space> {
    let group = SymmetryGroup::from(SU2Group);
    let j = half(two_j);
    let space = incoming(&group, [(Charge::Int(two_j), 1)])?;
    let mut data = Blocks::new();
    let mut intw = Intertwiners::new();
    // A spin of zero has no block that conserves charge.
    if two_j > 0 {
        let key = key(&[two_j, two_j, 2]);
        intw.insert(key.clone(), rank_bridge(&group, &key, 2.0 * j + 1.0)?);
        data.insert(key, root(j * (j + 1.0), &[1, 1, 1, 1])?);
    }
    let s = aux_operator(&space, Charge::Int(2), data, Some(intw), device)?;
    finish(space, vec![("S", s)], &group)
}

/// `Ferm`: the empty and the occupied state of charges `charges`, and the
/// annihilation operator of auxiliary charge `aux`.
fn ferm(group: &SymmetryGroup, charges: [i64; 2], aux: i64, device: Device) -> Result<Space> {
    let [empty, full] = charges;
    let space = incoming(group, charges.map(|q| (Charge::Int(q), 1)))?;
    let f = collect([(key(&[empty, full, aux]), block(&[1.0], &[1, 1, 1]))])?;
    let mut f = aux_operator(&space, Charge::Int(aux), f, None, device)?;
    f.normalize_sectors()?;
    let z = collect([
        (key(&[empty, empty]), block(&[1.0], &[1, 1])),
        (key(&[full, full]), block(&[-1.0], &[1, 1])),
    ])?;
    let z = diagonal_operator(&space, z, None, device)?;
    finish(space, vec![("F", f), ("Z", z)], group)
}

/// `Band` under U(1)×U(1): the charges count the particles from half
/// filling and twice the spin projection.
fn band_u1u1(device: Device) -> Result<Space> {
    let group = product(U1Group.into(), U1Group.into())?;
    let [empty, down, up, double] = [pair(-1, 0), pair(0, -1), pair(0, 1), pair(1, 0)];
    let space = incoming(
        &group,
        [&empty, &down, &up, &double].map(|q| (q.clone(), 1)),
    )?;
    let one = |a: &Charge, b: &Charge, c: &Charge, value: f64| {
        (tuple_key(&[a, b, c]), block(&[value], &[1, 1, 1]))
    };
    let aux_up = pair(-1, -1);
    let aux_down = pair(-1, 1);
    let f_up = [
        one(&empty, &up, &aux_up, 1.0),
        one(&down, &double, &aux_up, 1.0),
    ];
    let f_dn = [
        one(&empty, &down, &aux_down, 1.0),
        one(&up, &double, &aux_down, -1.0),
    ];
    let diagonal = |values: [f64; 4]| {
        collect(
            [&empty, &down, &up, &double]
                .into_iter()
                .zip(values)
                .map(|(q, value)| (tuple_key(&[q, q]), block(&[value], &[1, 1]))),
        )
    };
    let sp = [one(&up, &down, &pair(0, 2), -1.0 / 2.0_f64.sqrt())];
    let sm = [one(&down, &up, &pair(0, -2), 1.0 / 2.0_f64.sqrt())];
    let ladders = [
        ("F_up", aux_up, collect(f_up)?),
        ("F_dn", aux_down, collect(f_dn)?),
    ];
    band_abelian(
        space,
        &group,
        ladders,
        diagonal([1.0, -1.0, -1.0, 1.0])?,
        diagonal([0.0, -0.5, 0.5, 0.0])?,
        [collect(sp)?, collect(sm)?],
        device,
    )
}

/// `Band` under Z2×U(1): the charges are the parity and twice the spin
/// projection, so that the empty and the doubly occupied state share a
/// sector of two dimensions, in this order.
fn band_z2u1(device: Device) -> Result<Space> {
    let group = product(Z2Group.into(), U1Group.into())?;
    let [even, down, up] = [pair(0, 0), pair(1, -1), pair(1, 1)];
    let space = incoming(
        &group,
        [(even.clone(), 2), (down.clone(), 1), (up.clone(), 1)],
    )?;
    let entry =
        |qs: [&Charge; 3], values: &[f64], shape: &[i64]| (tuple_key(&qs), block(values, shape));
    let (aux_up, aux_down) = (pair(1, -1), pair(1, 1));
    let f_up = [
        entry([&even, &up, &aux_up], &[1.0, 0.0], &[2, 1, 1]),
        entry([&down, &even, &aux_up], &[0.0, 1.0], &[1, 2, 1]),
    ];
    let f_dn = [
        entry([&even, &down, &aux_down], &[1.0, 0.0], &[2, 1, 1]),
        entry([&up, &even, &aux_down], &[0.0, -1.0], &[1, 2, 1]),
    ];
    let diagonal = |even_values: &[f64], down_value: f64, up_value: f64| {
        collect([
            (tuple_key(&[&even, &even]), block(even_values, &[2, 2])),
            (tuple_key(&[&down, &down]), block(&[down_value], &[1, 1])),
            (tuple_key(&[&up, &up]), block(&[up_value], &[1, 1])),
        ])
    };
    let sp = [entry(
        [&up, &down, &pair(0, 2)],
        &[-1.0 / 2.0_f64.sqrt()],
        &[1, 1, 1],
    )];
    let sm = [entry(
        [&down, &up, &pair(0, -2)],
        &[1.0 / 2.0_f64.sqrt()],
        &[1, 1, 1],
    )];
    let ladders = [
        ("F_up", aux_up, collect(f_up)?),
        ("F_dn", aux_down, collect(f_dn)?),
    ];
    band_abelian(
        space,
        &group,
        ladders,
        diagonal(&[1.0, 0.0, 0.0, 1.0], -1.0, -1.0)?,
        diagonal(&[0.0; 4], -0.5, 0.5)?,
        [collect(sp)?, collect(sm)?],
        device,
    )
}

/// The operators of an Abelian `Band` preset, from their blocks: the two
/// annihilation operators with their auxiliary charges, the string, the
/// spin projection, and the two spherical components of the spin.
fn band_abelian(
    space: Index,
    group: &SymmetryGroup,
    ladders: [(&'static str, Charge, Blocks); 2],
    z: Blocks,
    sz: Blocks,
    [sp, sm]: [Blocks; 2],
    device: Device,
) -> Result<Space> {
    let mut operators = Vec::new();
    for (name, aux, data) in ladders {
        let mut f = aux_operator(&space, aux, data, None, device)?;
        f.normalize_sectors()?;
        operators.push((name, f));
    }
    operators.push(("Z", diagonal_operator(&space, z, None, device)?));
    let mut sz = diagonal_operator(&space, sz, None, device)?;
    sz.trim_zero_blocks(None)?;
    operators.push(("Sz", sz));
    operators.push(("Sp", aux_operator(&space, pair(0, 2), sp, None, device)?));
    operators.push(("Sm", aux_operator(&space, pair(0, -2), sm, None, device)?));
    finish(space, operators, group)
}

/// `Band` under a group of a first component `first` and SU(2): the empty
/// state, the spin doublet, and the doubly occupied state, of the first
/// charges `firsts`, with the first charge `aux_first` of the auxiliary
/// index of the annihilation operator. Under Z2 the two singlets share a
/// sector of two dimensions, the empty state first.
///
/// The annihilation operator is a rank-1/2 tensor of reduced matrix element
/// `sqrt(2)`, all of it in the weight, and the spin a rank-1 tensor of
/// `sqrt(3/2)`, `sqrt(3/4)` in the block and `sqrt(2)` in the weight.
fn band_su2(
    first: SymmetryGroup,
    firsts: [i64; 3],
    aux_first: i64,
    device: Device,
) -> Result<Space> {
    let group = product(first, SU2Group.into())?;
    let [empty, doublet, double] = [pair(firsts[0], 0), pair(firsts[1], 1), pair(firsts[2], 0)];
    let shared = empty == double;
    let sectors: Vec<(Charge, usize)> = if shared {
        vec![(empty.clone(), 2), (doublet.clone(), 1)]
    } else {
        vec![
            (empty.clone(), 1),
            (doublet.clone(), 1),
            (double.clone(), 1),
        ]
    };
    let space = incoming(&group, sectors)?;
    let aux_f = pair(aux_first, 1);

    let (f_keys, f_blocks) = if shared {
        (
            [[&empty, &doublet, &aux_f], [&doublet, &empty, &aux_f]],
            [
                block(&[1.0, 0.0], &[2, 1, 1, 1])?,
                block(&[0.0, 1.0], &[1, 2, 1, 1])?,
            ],
        )
    } else {
        (
            [[&empty, &doublet, &aux_f], [&doublet, &double, &aux_f]],
            [block(&[1.0], &[1, 1, 1, 1])?, block(&[1.0], &[1, 1, 1, 1])?],
        )
    };
    let mut f_data = Blocks::new();
    let mut f_intw = Intertwiners::new();
    for (charges, data) in f_keys.into_iter().zip(f_blocks) {
        let key = tuple_key(&charges);
        f_intw.insert(key.clone(), rank_bridge(&group, &key, 2.0)?);
        f_data.insert(key, data);
    }
    let mut f = aux_operator(&space, aux_f, f_data, Some(f_intw), device)?;
    f.normalize_sectors()?;

    let z_entries: Vec<(&Charge, Dense)> = if shared {
        vec![
            (&empty, block(&[1.0, 0.0, 0.0, 1.0], &[2, 2, 1])?),
            (&doublet, block(&[-1.0], &[1, 1, 1])?),
        ]
    } else {
        vec![
            (&empty, block(&[1.0], &[1, 1, 1])?),
            (&doublet, block(&[-1.0], &[1, 1, 1])?),
            (&double, block(&[1.0], &[1, 1, 1])?),
        ]
    };
    let mut z_data = Blocks::new();
    let mut z_intw = Intertwiners::new();
    for (q, data) in z_entries {
        let key = tuple_key(&[q, q]);
        let irrep_dim = i32::try_from(group.irrep_dim(q)?)
            .map_err(|_| Error::Overflow("irrep dimension exceeds the range of i32".to_owned()))?;
        z_intw.insert(
            key.clone(),
            scalar_bridge(&group, &key, f64::from(irrep_dim))?,
        );
        z_data.insert(key, data);
    }
    let z = diagonal_operator(&space, z_data, Some(z_intw), device)?;

    let s_key = tuple_key(&[&doublet, &doublet, &pair(0, 2)]);
    let s_intw = Intertwiners::from([(s_key.clone(), rank_bridge(&group, &s_key, 2.0)?)]);
    let s_data = Blocks::from([(s_key, root(3.0 / 4.0, &[1, 1, 1, 1])?)]);
    let mut s = aux_operator(&space, pair(0, 2), s_data, Some(s_intw), device)?;
    s.normalize_sectors()?;

    finish(space, vec![("F", f), ("Z", z), ("S", s)], &group)
}

/// The space with its operators named, and the vacuum of `group`.
fn finish(space: Index, operators: Vec<(&str, Tensor)>, group: &SymmetryGroup) -> Result<Space> {
    let vac = incoming(group, [(group.neutral(), 1)])?;
    Ok(Space {
        space,
        operators: operators
            .into_iter()
            .map(|(name, operator)| (name.to_owned(), operator))
            .collect(),
        vac,
    })
}

/// An operator between `space` and its flip.
fn diagonal_operator(
    space: &Index,
    data: Blocks,
    intw: Option<Intertwiners>,
    device: Device,
) -> Result<Tensor> {
    operator(vec![space.clone(), space.flip()], data, intw, device)
}

/// An operator between `space` and its flip, with an outgoing auxiliary
/// index of the charge `aux`.
fn aux_operator(
    space: &Index,
    aux: Charge,
    data: Blocks,
    intw: Option<Intertwiners>,
    device: Device,
) -> Result<Tensor> {
    let aux = Index::new(
        Direction::Out,
        space.group().clone(),
        vec![Sector::from_parts(aux, 1)],
    )?;
    operator(vec![space.clone(), space.flip(), aux], data, intw, device)
}

/// An operator of `indices`, built in `float64` and moved to `device`.
fn operator(
    indices: Vec<Index>,
    data: Blocks,
    intw: Option<Intertwiners>,
    device: Device,
) -> Result<Tensor> {
    let mut itags = vec![DEFAULT_ITAG.to_owned(); 2];
    if indices.len() == 3 {
        itags.push(AUX_TAG.to_owned());
    }
    Tensor::new(
        indices,
        itags,
        data,
        intw,
        Some(Kind::Double),
        OPERATOR_LABEL,
    )?
    .to(device, Kind::Double)
}

/// An incoming index of the sectors `sectors`.
fn incoming(
    group: &SymmetryGroup,
    sectors: impl IntoIterator<Item = (Charge, usize)>,
) -> Result<Index> {
    let sectors = sectors
        .into_iter()
        .map(|(charge, dim)| Sector::from_parts(charge, dim))
        .collect();
    Index::new(Direction::In, group.clone(), sectors)
}

/// The bridge of a rank-carrying block, whose weight is `sqrt(value)`.
fn rank_bridge(group: &SymmetryGroup, key: &[Charge], value: f64) -> Result<Bridge> {
    let directions = [Direction::In, Direction::Out, Direction::Out];
    Bridge::from_block(
        group,
        key,
        &directions,
        Some(root(value, &[1, 1])?),
        Kind::Double,
        Device::Cpu,
    )
}

/// The bridge of a scalar block, whose weight is `sqrt(value)`.
fn scalar_bridge(group: &SymmetryGroup, key: &[Charge], value: f64) -> Result<Bridge> {
    let directions = [Direction::In, Direction::Out];
    Bridge::from_block(
        group,
        key,
        &directions,
        Some(root(value, &[1, 1])?),
        Kind::Double,
        Device::Cpu,
    )
}

/// The product of two groups.
fn product(first: SymmetryGroup, second: SymmetryGroup) -> Result<SymmetryGroup> {
    Ok(ProductGroup::new(vec![first, second])?.into())
}

/// The charge of a product of two groups.
fn pair(a: i64, b: i64) -> Charge {
    Charge::Tuple(Box::new([a, b]))
}

/// The key of charges of an elementary group.
fn key(charges: &[i64]) -> BlockKey {
    charges.iter().copied().map(Charge::Int).collect()
}

/// The key of the charges `charges`.
fn tuple_key(charges: &[&Charge]) -> BlockKey {
    charges.iter().map(|&charge| charge.clone()).collect()
}

/// A `float64` block of `values` in row-major order, of shape `shape`.
fn block(values: &[f64], shape: &[i64]) -> Result<Dense> {
    Ok(Dense::f_from_slice(values)?.f_reshape(shape)?)
}

/// A `float64` block of shape `shape` holding `sqrt(value)`, the root taken
/// by libtorch as the prototype takes it.
fn root(value: f64, shape: &[i64]) -> Result<Dense> {
    Ok(block(&[value], shape)?.f_sqrt()?)
}

/// Blocks from entries whose blocks may have failed to build.
fn collect(entries: impl IntoIterator<Item = (BlockKey, Result<Dense>)>) -> Result<Blocks> {
    entries
        .into_iter()
        .map(|(key, block)| Ok((key, block?)))
        .collect()
}

/// Half of `value`, a charge of twice a spin.
#[allow(
    clippy::cast_precision_loss,
    reason = "spin charges are bounded by `i32::MAX`, which `f64` holds exactly"
)]
fn half(value: i64) -> f64 {
    value as f64 / 2.0
}
