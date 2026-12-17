# qr

QR decomposition of a matrix returning orthogonal and upper triangular tensors. The matrix is factored as `M = Q @ R`, with the isometric factor `Q` carrying the row index and `R` carrying the column index. No truncation is involved, so the factorization is exact and the bond it opens is as small as the matrix allows: this is the cheap way to put a tensor into canonical form when no compression is required.

::: nicole.proto.decomp.qr
    options:
      show_source: false
      heading_level: 2

## Description

The input is a matrix, a tensor of two indices whose first axis forms the rows; a tensor of higher order raises `ValueError`. The bond index between the two factors carries exactly the charges of the row index, with its direction reversed, so `Q` comes out with `(row_index, bond_index)` and `R` with the flipped bond followed by the column index. Each bond sector holds the rank of its charge block, meaning the smaller of its row and column dimensions, so the bond never grows beyond what the factorization supports.

Both bond indices are tagged `"_bond"`, and the other itags are carried over from the matrix. To decompose a tensor of higher order over any split of its axes, or to choose the bond itag and arrows, go through [decomp](decomp.md) with `mode="QR"`, which merges each side into one index first and splits the factors back after calling this function.

## Import

```python
from nicole.decomp import qr
```

(Not exported in public API - use `decomp(..., mode="QR")` for most cases)

## Usage Examples

```python
from nicole.decomp import qr

# QR decomposition of a matrix
Q, R = qr(M)

# The columns of a transposed matrix, as rows
Q, R = qr(M.permute([1, 0]))

# Verify orthogonality: Q†Q = I
from nicole import contract
QdagQ = contract(Q.conj(), Q)
```

## See Also

- [decomp](decomp.md): High-level decomposition with QR mode
- [svd](svd.md): Low-level SVD function
- [eig](eig.md): Eigenvalue decomposition
- [Examples: Decomposition](../../examples/operations/decomposition-examples.md)

## Notes

- Use `decomp(..., mode="QR")` for most cases with additional options (flow, itag customization)
- Use `qr()` directly when you need simple, low-level QR decomposition of a matrix
- No truncation is applied in QR decomposition
- QR is useful for obtaining canonical forms without compression
- Contracting `Q` with its conjugate over the row axis gives the identity on the bond, one identity block per bond charge
- For a generic group, `R` carries the intertwiners of the matrix at the weight `sqrt(irrep_dim(q))` of [identity](../creation/identity.md), the weights of the input being absorbed into its data
