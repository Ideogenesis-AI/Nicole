# split_axis

Split a merged axis back into the axes it merged, using the [ReshapeMap](reshape_map.md) that [merge_axes](merge_axes.md) returned. The restored axes take the place of the split axis, with their original indices and itags. It undoes a merge on the merged tensor itself, and on anything derived from it that still carries the fused index, such as a factor of a decomposition.

::: nicole.split_axis
    options:
      show_source: false
      heading_level: 2

## Description

Splitting cuts each block along the split axis into the row ranges of the map and reshapes every range into the sectors it stands for, by copying. For a generic group, the ranges of several fusion paths, or of several fused sectors, can land in one output block, where their contributions add up through the X-symbols of their intertwiners, and the output is regularized.

The split axis may carry the fused index of the map or its flip. In the latter case the restored indices are flipped too, so splitting the conjugate of a merged tensor restores the conjugate of the original, and splitting both fused axes of `merged @ merged.conj()` restores `T @ T.conj()`. An axis that carries neither raises an error, as does an axis absent from the tensor.

The result equals the contraction with the conjugate of [isometry_n](../creation/isometry_n.md) over the split axis, without building it.

## Usage

```python
from nicole import contract, merge_axes, split_axis

merged, reshape_map = merge_axes(tensor, ['b', 'd'], merged_tag='bd')
print(merged.itags)  # ('bd', 'a', 'c')

# The restored axes land where the split axis is
moved = merged.permute([1, 0, 2])
print(split_axis(moved, 'bd', reshape_map).itags)  # ('a', 'b', 'd', 'c')

# The flipped fused index restores the flipped indices
env = contract(merged, merged.conj(), axes=([1, 2], [1, 2]))
env = split_axis(split_axis(env, 0, reshape_map), 2, reshape_map)
print(env.itags)  # ('b', 'd', 'b', 'd')
```

## See Also

- [merge_axes](merge_axes.md): Merge axes and receive the map
- [ReshapeMap](reshape_map.md): Layout of a merged axis
- [decomp](../decomposition/decomp.md): Decomposition across merged axes

## Notes

- The blocks of the result own their storage; neither the input nor the map is changed.
- A row range yields a block whenever the tensor has a block in its sector, even if its rows are zero. Use `Tensor.trim_zero_blocks` to drop such blocks.
- Moving the restored axes away from the front applies the R-symbols of a generic group, as `Tensor.permute` does.
