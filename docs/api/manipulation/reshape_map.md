# ReshapeMap

The layout of a merged axis in terms of the indices it merges, as [merge_axes](merge_axes.md) returns it and [split_axis](split_axis.md) consumes it. It assigns every combination of sectors, and every fusion path for a generic group, a contiguous range of rows inside one sector of the fused index. The layout depends on the merged indices, the direction of the fused index and an optional support, so one map serves every tensor that carries the fused index.

::: nicole.ReshapeMap
    options:
      show_source: false
      heading_level: 2
      members:
        - build
        - group
        - slots_of
        - slots_in
        - isometry_bridge
        - isometry

## Description

A map holds the merged indices and their itags, the fused index, and its slots. A slot names the charges of one combination of sectors, the fusion path through which they reach a fused charge, the dimensions of their sectors, and the first row of its range in the fused sector. The indices fuse left-associatively in their order, `((q1 ⊗ q2) ⊗ q3) ⊗ ...`, the first index varying slowest within a fused sector, and a path records the running total after each step. An Abelian group has one path per combination of sectors.

A support restricts the layout to a set of pairs of a combination of sectors and a fused charge, with every fusion path between them; the other pairs get no rows. A compact [merge_axes](merge_axes.md) builds its map with the pairs that blocks of the tensor fill. Without a support, every pair the indices allow is laid out.

For a generic group, the map also stands for the intertwiners of its isometry, one per combination of sectors and fused charge, with one weight row per path. They are built by chaining 2-to-1 fusions on the weights alone, and cached. A fused index pointing IN takes the conjugate of the isometry that fuses the flipped indices OUT, so merging the two sides of a contraction independently leaves the contraction unchanged.

`isometry` materializes the dense isometry, which [isometry_n](../creation/isometry_n.md) returns too.

## Usage

```python
from nicole import ReshapeMap, merge_axes

merged, reshape_map = merge_axes(tensor, ['a', 'b'])
print(reshape_map.fused)  # The fused index
for slot in reshape_map.slots_in(reshape_map.fused.charges()[0]):
    print(slot.charges, slot.offset, slot.rows)

# The same layout, built from the indices alone
same = ReshapeMap.build(reshape_map.indices, reshape_map.itags)
```

## See Also

- [merge_axes](merge_axes.md): Merge axes and receive the map
- [split_axis](split_axis.md): Split a merged axis with the map
- [isometry_n](../creation/isometry_n.md): Dense isometry of a merge

## Notes

- Maps are frozen; the cache of intertwiners is derived state, filled on first use.
- Two maps built from the same indices, itags, direction and support have the same layout, so a map built for one tensor splits another merged over the same indices.
