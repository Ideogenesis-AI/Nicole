# merge_axes

Fuse several axes of a tensor into one, and receive alongside the result the [ReshapeMap](reshape_map.md) that records how. The merge loses nothing: every state of the merged axes owns a row of the fused index, so [split_axis](split_axis.md) restores them with the same map. It is the standard way to reshape a tensor for an operation that expects fewer axes, such as a matrix decomposition across a chosen partition.

::: nicole.merge_axes
    options:
      show_source: false
      heading_level: 2

## Description

Merging is a relabeling of states, done by copying. Each combination of sectors of the merged indices owns a contiguous range of rows inside one sector of the fused index, and each block of the tensor is copied into its range, in one pass over the data. For a generic group, a combination of sectors reaches a fused sector along several fusion paths, each with its own rows, and the intertwiners of the blocks combine with those of the paths through X-symbols, at a cost independent of the sector dimensions.

The result equals the contraction of the tensor with [isometry_n](../creation/isometry_n.md) over the same indices, which is the dense form of the map. The merged axis comes first in the output, followed by the axes left alone in their original order.

The selection accepts integer positions and itags interchangeably, and at least two axes are required. The merged axis takes `merged_tag` as its tag, defaulting to `"_merged_"`, and `direction` as its orientation, defaulting to `Direction.OUT`. Fewer than two axes, a duplicate axis, an axis absent from the tensor, a specification that is neither `int` nor `str`, or a selection of every axis raises an error.

### Compact Layout

By default the fused index has rows for every combination of sectors that the merged indices allow, whether or not the tensor has blocks there. With `compact=True`, it keeps only the slots that blocks of the tensor fill, a slot being a combination of sectors together with a fused charge, so it holds no rows that are zero by symmetry alone. [decomp](../decomposition/decomp.md) merges this way, so that empty rows never inflate the rank of a sector. The fused index then depends on the blocks of the tensor, so merging another tensor over the same indices may give a different one.

## Usage

```python
from nicole import Tensor, merge_axes, split_axis, decomp

tensor = Tensor.random([idx1, idx2, idx3, idx4], itags=['a', 'b', 'c', 'd'])

# Merge three axes, by tags or by positions
merged, reshape_map = merge_axes(tensor, ['a', 'b', 'c'], merged_tag='abc')
print(merged.itags)  # ('abc', 'd')

# Split them back, here on a factor of a decomposition of the merged tensor
U, S, Vh = decomp(merged, 'abc')
U = split_axis(U, 'abc', reshape_map)
print(U.itags)  # ('a', 'b', 'c', '_bond_L')
```

## See Also

- [split_axis](split_axis.md): Split a merged axis back into the axes it merged
- [ReshapeMap](reshape_map.md): Layout of a merged axis
- [isometry_n](../creation/isometry_n.md): Dense isometry of the same merge
- [permute](permute.md): Reorder axes

## Notes

- Axes fuse in the order they occupy in the tensor, not the order given in `axes`, so the fused index is the same whichever way the selection is written.
- The map is the only route back. It splits any tensor that carries the fused index or its flip.
- Merging a tensor and merging, into the opposite direction, a tensor that carries the flipped indices give fused indices that contract with each other, so the two sides of a contraction can be merged independently. A compact merge keeps this only when the two tensors fill the same slots, as a tensor and its conjugate do.
- For a generic group, the merged tensor is regularized, which compresses dependent components of its blocks.
