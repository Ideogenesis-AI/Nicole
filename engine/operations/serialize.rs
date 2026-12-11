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

//! Tensors taken apart into plain values, and put back together.
//!
//! Mirrors `nicole.proto.serialize`. A [`SerializedTensor`] holds what the
//! prototype's serialized dict holds, field for field: the label, the dtype,
//! the tags, each index as its direction, group, and sectors, each block by
//! its key, and each bridge as its edges and weights. The Python layer turns
//! it into that dict, of Python primitives and `torch.Tensor` values only,
//! so a payload saved by either implementation loads in the other.
//!
//! The blocks and the bridges keep the order of the tensor, and the blocks
//! and weights are shared with it, not copied.

use tch::{Device, Kind, Tensor as Dense};

use crate::blocks::BlockKey;
use crate::bridge::{self, SerializedBridge};
use crate::index::Index;
use crate::symmetry::{ElementaryGroup, ProductGroup, SU2Group, SymmetryGroup, U1Group, Z2Group};
use crate::tensor::{Blocks, Intertwiners, Tensor};
use crate::typing::{Direction, Sector};
use crate::{Error, Result};

/// The version of the serialized format, which the Python layer writes and
/// requires.
pub const VERSION: i64 = 1;

/// The type of a serialized product group.
pub const PRODUCT_TYPE: &str = "Product";

/// A symmetry group as the serialized format names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SerializedGroup {
    /// An elementary group by its type, `"U1"`, `"Z2"`, or `"SU2"`. Any other
    /// type is refused by [`deserialize_group`].
    Elementary(String),
    /// A product group by its components, of type [`PRODUCT_TYPE`].
    Product(Vec<SerializedGroup>),
}

/// An index taken apart into plain values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SerializedIndex {
    /// The direction of the index.
    pub direction: Direction,
    /// The group of the index.
    pub group: SerializedGroup,
    /// The sectors of the index, in order.
    pub sectors: Vec<Sector>,
}

/// A tensor taken apart into plain values, as [`serialize`] gives it.
#[derive(Debug)]
pub struct SerializedTensor {
    /// The label of the tensor.
    pub label: String,
    /// The dtype of the tensor.
    pub kind: Kind,
    /// The tags of the indices.
    pub itags: Vec<String>,
    /// The indices, in order.
    pub indices: Vec<SerializedIndex>,
    /// The blocks by their keys, in the order of the tensor.
    pub data: Vec<(BlockKey, Dense)>,
    /// The bridges by their keys, in the order of the tensor; `None` for a
    /// tensor without intertwiners.
    pub intw: Option<Vec<(BlockKey, SerializedBridge)>>,
}

/// Name a group as the serialized format does.
#[must_use]
pub fn serialize_group(group: &SymmetryGroup) -> SerializedGroup {
    match group {
        SymmetryGroup::Elementary(group) => SerializedGroup::Elementary(group.name().to_owned()),
        SymmetryGroup::Product(product) => SerializedGroup::Product(
            product
                .components()
                .iter()
                .map(|&component| SerializedGroup::Elementary(component.name().to_owned()))
                .collect(),
        ),
    }
}

/// Rebuild a group from its serialized name.
///
/// # Errors
///
/// [`Error::Value`] for an unknown type, and the errors of
/// [`ProductGroup::new`] for components that make no product.
pub fn deserialize_group(group: &SerializedGroup) -> Result<SymmetryGroup> {
    match group {
        SerializedGroup::Elementary(name) => {
            let elementary: ElementaryGroup = match name.as_str() {
                "U1" => U1Group.into(),
                "Z2" => Z2Group.into(),
                "SU2" => SU2Group.into(),
                _ => {
                    return Err(Error::Value(format!(
                        "Unknown group type in serialized data: '{name}'"
                    )));
                }
            };
            Ok(SymmetryGroup::Elementary(elementary))
        }
        SerializedGroup::Product(components) => {
            let components = components
                .iter()
                .map(deserialize_group)
                .collect::<Result<Vec<_>>>()?;
            Ok(ProductGroup::new(components)?.into())
        }
    }
}

/// Take an index apart into plain values.
#[must_use]
pub fn serialize_index(index: &Index) -> SerializedIndex {
    SerializedIndex {
        direction: index.direction(),
        group: serialize_group(index.group()),
        sectors: index.sectors().to_vec(),
    }
}

/// Rebuild an index from its plain values.
///
/// # Errors
///
/// The errors of [`deserialize_group`] and [`Index::new`].
pub fn deserialize_index(index: &SerializedIndex) -> Result<Index> {
    Index::new(
        index.direction,
        deserialize_group(&index.group)?,
        index.sectors.clone(),
    )
}

/// Take a tensor apart into plain values, sharing its blocks and weights.
#[must_use]
pub fn serialize(tensor: &Tensor) -> SerializedTensor {
    SerializedTensor {
        label: tensor.label().to_owned(),
        kind: tensor.kind(),
        itags: tensor.itags().to_vec(),
        indices: tensor.indices().iter().map(serialize_index).collect(),
        data: tensor
            .data()
            .iter()
            .map(|(key, block)| (key.clone(), block.shallow_clone()))
            .collect(),
        intw: tensor.intw().map(|intw| {
            intw.iter()
                .map(|(key, bridge)| (key.clone(), bridge::serialize(bridge)))
                .collect()
        }),
    }
}

/// Rebuild a tensor from what [`serialize`] gives, with its blocks and
/// weights moved to `device` and converted to its dtype.
///
/// A key given twice keeps its first position and its last block, as a
/// Python `dict` built from the entries keeps them.
///
/// # Errors
///
/// The errors of [`deserialize_index`], [`bridge::deserialize`], and
/// [`Tensor::new`], and [`Error::Runtime`] when libtorch cannot move a
/// block.
pub fn deserialize(serialized: &SerializedTensor, device: Device) -> Result<Tensor> {
    let kind = serialized.kind;
    let indices = serialized
        .indices
        .iter()
        .map(deserialize_index)
        .collect::<Result<Vec<_>>>()?;
    let mut data = Blocks::with_capacity(serialized.data.len());
    for (key, block) in &serialized.data {
        data.insert(key.clone(), block.f_to_device_(device, kind, false, false)?);
    }
    let intw = match &serialized.intw {
        None => None,
        Some(entries) => {
            let mut intw = Intertwiners::with_capacity(entries.len());
            for (key, entry) in entries {
                let bridge = bridge::deserialize(&entry.edges, &entry.weights, device, Some(kind))?;
                intw.insert(key.clone(), bridge);
            }
            Some(intw)
        }
    };
    Tensor::new(
        indices,
        serialized.itags.clone(),
        data,
        intw,
        Some(kind),
        serialized.label.clone(),
    )
}
