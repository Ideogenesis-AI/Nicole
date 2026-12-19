# isometry_n

Build the tensor that fuses n indices into one, generalizing [isometry](isometry.md) beyond a single pair. The first n indices mirror the inputs with reversed directions and the last carries the fully fused sectors, so one contraction collapses n axes of a tensor into one and a contraction against the conjugate restores them. It is the dense form of the [ReshapeMap](../manipulation/reshape_map.md) of the indices, so the contraction gives exactly what [merge_axes](../manipulation/merge_axes.md) returns.

::: nicole.isometry_n
    options:
      show_source: false
      heading_level: 2

## Description

The output is an (n+1)th-order tensor, defined for any n ≥ 2. Its first n indices take the directions opposite to the inputs, which lets the isometry contract against them directly, and the final fused index takes the direction given by the `direction` parameter.

The indices fuse left-associatively in their given order. Each combination of sectors embeds an identity at its row range of the fused sector, the first index varying slowest; for a generic group, each fusion path of the combination embeds its own identity as one component of the block, with an intertwiner obtained by chaining 2-to-1 fusions on the weights. No intermediate tensor is built.

Merging axes of a tensor needs no isometry at all: [merge_axes](../manipulation/merge_axes.md) copies the blocks into their row ranges, which avoids both building this tensor and the cost of contracting with it. Reach for `isometry_n` when the isometry itself is wanted, for instance as part of a network.

## Usage

### Basic fusion

```python
from nicole import Index, Sector, Direction, U1Group, isometry_n

group = U1Group()
idx1 = Index(Direction.OUT, group, sectors=(Sector(0, 2), Sector(1, 1)))
idx2 = Index(Direction.OUT, group, sectors=(Sector(0, 3), Sector(1, 2)))
idx3 = Index(Direction.OUT, group, sectors=(Sector(0, 1), Sector(1, 1)))

# Create 3-to-1 isometry
iso = isometry_n([idx1, idx2, idx3], itags=("a", "b", "c", "fused"))

# iso has 4 indices: first 3 are flipped (IN), last is fused (OUT by default)
print(iso.itags)  # ('a', 'b', 'c', 'fused')
```

### Contract with tensor to merge axes

```python
from nicole import Tensor, contract

# Create a 4-index tensor
T = Tensor.random([idx1, idx2, idx3, idx1.flip()], itags=["a", "b", "c", "d"])

# Create isometry and contract to merge the first three axes
iso = isometry_n([idx1, idx2, idx3], itags=("a", "b", "c", "merged"))
merged = contract(iso, T)  # Indices ("merged", "d"), as merge_axes returns them
```

### Specify fused direction

```python
# Create isometry with IN direction for fused index
iso = isometry_n(
    [idx1, idx2, idx3],
    direction=Direction.IN,
    itags=("a", "b", "c", "fused_in")
)
```

## See Also

- [isometry](isometry.md): 2-to-1 fusion isometry
- [merge_axes](../manipulation/merge_axes.md): Merge axes without an isometry
- [ReshapeMap](../manipulation/reshape_map.md): Layout of the fused index
- [contract](../contraction/contract.md): Tensor contraction
- [identity](identity.md): Identity tensor

## Notes

- At least two indices are required, and all of them must share one symmetry group.
- The indices fuse in their given order, whatever their dimensions, so reordering them changes the layout of the fused index but not its sectors.
- For two indices and a fused index pointing OUT, the result matches [isometry](isometry.md) of the flipped indices. For a generic group and a fused index pointing IN, it is the conjugate of the isometry that fuses the flipped indices OUT, which can differ from `isometry` by signs.
- If `itags` is provided, its length must be n + 1, the last tag going to the fused index.
