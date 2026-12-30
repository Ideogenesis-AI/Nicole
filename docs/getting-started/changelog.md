# Changelog

All notable changes to Nicole will be documented in this file.

## [0.6.4] - 2026-12-31

**Static Typing, Packaging, and Fixes**

The prototype now type-checks under mypy, and the Python sources follow
the default rule set of current Ruff. Annotations use PEP 585 built-in
generics and PEP 604 unions. Development tools move from optional extras
to PEP 735 dependency groups, and the package metadata uses an SPDX
license expression. `oplus` of an Abelian tensor with an empty first
operand now keeps the device of the blocks. A `trunc` that is not a dict,
and a spin `J` that is not a number, raise `TypeError`. Out-of-range
permutation and edge axes raise `IndexError`, matching Yuzuha 0.3.1,
which is now the minimum.

### Fixes

- The Abelian branch of `oplus` allocated every output block on the
  device of the first operand. A tensor without blocks reports the
  default device, so an empty first operand silently moved the data of
  the second. The device now comes from an operand that has blocks. The
  generic branch and the engine already followed the blocks
- Randomized SVD accumulated the kept weight with built-in `sum`. From
  Python 3.12 that sum uses compensated addition, so `discarded_weight`
  could differ by one ulp from Python 3.11 and from the engine. The
  kept weight now uses the same `+=` accumulation as the total weight
- A `trunc` that is not a dict raises `TypeError` in `decomp`, `svd`,
  and `eig`, on both implementations. A spin `J` that is not a number
  raises `TypeError` in `load_space`, on both implementations
- `compute_rsymbol` raises `IndexError` when a permutation entry is out
  of range. The engine maps Yuzuha's out-of-range edge axes to
  `IndexError` as well, matching the prototype

### Typing and lint

- `SymmetryGroup`, `AbelianGroup`, and `UnitaryGroup` are generic in the
  charge type. U(1) and Z₂ specialize `AbelianGroup[int]`, SU(2)
  specializes `UnitaryGroup[int]`, and a product group specializes
  `SymmetryGroup[tuple[Any, ...]]`
- `Tensor.dtype` is annotated as present on every constructed tensor.
  Block dicts use `BlockKey`, and optional intertwiner mappings are
  narrowed inside the generic branches. Dispatch still follows the
  group flag and the original intertwiner tests
- Annotations across the package, stubs, tests, benchmarks, and scripts
  use built-in generics, `collections.abc`, and `|` unions. `Charge` is
  `collections.abc.Hashable` and `BlockKey` is `tuple[Charge, ...]` on
  both implementations
- Imports are sorted. Multi-group imports sit on dedicated lines before
  the other internal imports, ordered parent before child, Abelian
  before generic, with `ProductGroup` last
- Ruff enforces the 100-character line limit, trailing whitespace, and
  quote style. `ruff format` remains optional

### Packaging

- Development tools are PEP 735 dependency groups. Install them with
  `pip install --group test` or `uv sync --all-groups`. The extras
  `nicole[test]`, `nicole[docs]`, and `nicole[lint]` are gone
- The license is the SPDX expression `GPL-3.0-or-later`, with
  `LICENSE` listed in `license-files`. The classifiers include
  `Typing :: Typed`, and the project URLs include the changelog
- The build requires `maturin>=1.9.2`. Ruff and mypy are pinned.
  pytest runs with strict markers, strict config, and strict xfail
- The crate drops the redundant homepage field. `Bridge::weights` is
  marked `#[must_use]`

### Documentation

- The installation guide requires Yuzuha 0.3.1 and describes dependency
  groups in place of extras. The contributing guide uses the same
  install commands and notes that `ruff format` is optional
- API pages and examples use built-in typing labels. `AGENTS.md`
  records the typing syntax and the symmetry-group import order

### Test Suite (7979 Python tests, 427 Rust tests)

- Python, on the Python engine: **7972 passed**, 7 skipped (5 CUDA
  unavailable, 2 where MPS has no `torch.linalg.eig`)
- Python, on the Rust engine: **7475 passed**, 504 skipped (419 of
  prototype internals, 78 namespace checks against the prototype, 5 CUDA
  unavailable, 2 where MPS has no `torch.linalg.eig`)
- Rust: **427 passed** (246 unit, 174 integration, 7 doc), 0 skipped
- Device tests cover `oplus` with an empty operand over every group.
  Prototype, binding, and alignment tests expect `TypeError` for a
  non-dict `trunc` and a non-numeric spin `J`, and `IndexError` for an
  out-of-range R-symbol permutation
- The default suite runs the representative position sweeps. `pytest
  --exhaustive` is not part of the counts above

### Statistics

- **100 commits** since v0.6.3
- **116 files changed**: 3422 insertions, 2713 deletions
- Source modules touched: the prototype under `src/nicole/proto/`,
  `src/nicole/__init__.py`, `src/nicole/_engine.pyi`,
  `src/nicole/config.py`, and the engine bindings, error mapping, and
  bridge
- Test modules touched: the 53 files under `tests/` changed since
  v0.6.3
- Documentation touched: `AGENTS.md`, `docs/getting-started/changelog.md`,
  `docs/getting-started/installation.md`,
  `docs/getting-started/contributing.md`, the API pages and examples
  whose typing labels changed, and `docs/hooks.py`
- Metadata touched: `pyproject.toml`, `Cargo.toml`

### Compatibility

**Breaking Changes:** None in the public signatures or return
structures. `oplus` of an Abelian tensor whose first operand is empty
now stays on the device of the blocks. Invalid `trunc`, spin `J`, and
out-of-range R-symbol permutations raise a different exception type.
Development installs use dependency groups in place of extras. Yuzuha
0.3.1 or higher is required.

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5 (the engine is built against
2.15.0 and loads only beside that release), Yuzuha ≥ 0.3.1, and Rust ≥ 1.85 to
build from source.

---

## [0.6.3] - 2026-12-24

**Operation, Group, and Support Tests**

The remaining prototype tests now share the builders of the contraction
suite and run over the Abelian, generic, and product groups. Each
function has an arguments section and a correctness section. Correctness
is checked against the dense expansion of the tensors through the
Clebsch-Gordan bases of yuzuha, which holds for every group and does not
depend on the intertwiner gauge. `regularize` of a generic matrix now
folds the components of each block into one of weight
`sqrt(irrep_dim(q))`, matching `identity`. Both engines now support
`copy.copy`, `copy.deepcopy`, and pickle on tensors and bridges. The
alignment, binding, and dispatch suites gained the same section banners
and kept their checks.

### Builders

- `make_index` is the public palette index of a letter, with default
  direction and palette switches
- `dense` expands any number of tensors, of any group, into arrays that
  share one layout keyed by itag, so two computations can be compared
  without an einsum equation
- The module is divided into banner sections for groups, builders, axis
  positions, and references and helpers

### Regularize

- A generic matrix block with several components used to end with weight
  1 instead of `sqrt(irrep_dim(q))`. The compression that followed the
  rescaling merged the identical weight rows into one of unit weight, and
  a second call then changed the stored blocks again
- Schur's lemma gives every component of a matrix block the same CG
  tensor, so the components are now summed into one carrying the
  canonical weight. Compression runs only for higher orders, and a
  single call reaches the canonical form
- A tensor with an intertwiner but no block is rejected before any block
  is rescaled. Dense values are unchanged. Both engines implement the
  same fold
- The matrix test starts from several components and asserts that one
  component per block remains at weight `sqrt(irrep_dim(q))`. The
  idempotency test starts from several components at every order. The
  alignment test appends a seeded component of data and weights to each
  generic block

### Copies and pickle

- A `yuzuha.CGSpec` does not pickle, so an SU(2) tensor could be neither
  deep-copied nor pickled. `Bridge` now reduces to the dict of
  `serialize`, rebuilt by `deserialize` on the device of the weights. A
  shallow copy keeps sharing the weights
- The engine `Tensor` could not be copied at all, since Python fell back
  to pickling it. A shallow copy now shares the blocks, the
  intertwiners, and the `Index` objects, and has mappings of its own
- A deep copy of an engine tensor copies each block and each weight
  matrix by `copy.deepcopy`, so it follows the rules of torch on
  autograd. `Tensor.clone` keeps its own semantics
- Pickling an engine tensor reduces it to its six fields, which the
  constructor takes back, so tensors can cross process boundaries in
  `multiprocessing` and be saved by `torch.save`
- A shallow copy of the prototype `Tensor` now has dicts of its own, so
  removing a block from a copy leaves the original as it was. The copy
  still shares the blocks and the bridges
- Binding and alignment tests cover copies and pickle on Abelian and
  SU(2) tensors, and require both engines to agree on storage sharing
  and on the autograd rules of a deep copy

### Operation tests

- `maneuver`, arithmetic, `oplus`, `diag` and `inv`, reshape, and
  `capcup` each have arguments and correctness sections, and the
  correctness checks run over every builder group against the dense
  reference
- `maneuver` checks `conj`, `permute`, `transpose`, `insert_index`, and
  `squeeze` against the same operation on the dense tensor. `invert`
  keeps the data and undoes itself, `allclose` compares physical
  tensors, and `trim_zero_blocks` drops the negligible blocks
- Arithmetic checks equality, addition, scaling, and the norm against
  the dense reference, then the laws of a vector space. Dtype promotion
  has a section of its own
- `oplus` compares the dense result with a block-diagonal arrangement of
  the operands, including operands whose merged axes carry different
  sectors, and checks that the squared norms add and that the sum is
  associative
- `diag` is the diagonal matrix of the values, each repeated over the
  irrep of its sector, and `inv` is the inverse of the dense input
- Reshape checks a merge against contraction with `isometry_n`, and the
  round trips of merge and split, including decompositions over merged
  axes
- `capcup` checks that every contraction over the bond is unchanged, at
  every position of the bond on either operand
- `contract`, `einsum`, `decomp`, factorize, and `randsvd` keep their
  checks and now use banners. The costliest Z₂×SU(2) dense references
  of `contract` and `trace` run at complex128 only, and order-6
  Z₂×SU(2) reconstruction runs one case per decomposition kernel

### Primary, symmetry, and support

- Index, construction, identity, and blocks have arguments and
  correctness sections over every group. Construction checks that
  `zeros` and `random` fill exactly the charge-conserving keys, found
  here by brute force. `identity`, `isometry`, and `isometry_n` are
  checked as dense identity and unitary matrices
- The group axioms run once over every group. U(1), Z₂, SU(2), and the
  product groups then check their own rules. Bridge has one section for
  each method, from construction and conjugation to the R- and
  X-symbols
- `clone`, the block accessors, `filter_blocks`, `regularize`, `real`
  and `imag`, and serialization each have arguments and correctness
  sections over every group
- Gradients through `permute`, `contract`, `trace`, and a chain of them
  are checked over every group by pairing the gradient of a real loss
  with a random direction
- Device tests cover `Tensor.to`, operations keeping the device, and the
  CUDA and MPS backends, comparing tensors moved between devices through
  the dense reference

### Integration

- Consistency now also checks that `contract` distributes over `oplus`
  on an axis that is not merged
- The workflow, spectrum, device-propagation, and property tests keep
  their physical examples under banners. The property tests use the
  Tensor methods and the inverse of the builders

### Alignment, bindings, and dispatch

- `tests/align`, `tests/engine/bindings`, and `tests/dispatch` gained
  section banners. Their checks are unchanged, apart from the
  regularize alignment test, which now compares blocks of two
  components, and the new copy and pickle tests

### Tightened checks

- Combined SVD and `decomp` truncation now keeps at least two values
  and then drops one more, so every case cuts something and keeps
  something
- The randomized SVD comparison truncates the SU(2) case below its
  rank. `eig` `nkeep` keeps two eigenvalues, fewer than every group has
  at that seed, and `eig` truncation now empties one sector while
  keeping the other
- Pattern matching tests of `Tensor`, `Sector`, and the reshape slot
  fail when no case matches. The truncated tensor summary asserts the
  block count before the more indicator
- The combined threshold and `nkeep` case of SVD used to keep no value
  on the three-value spectra of U(1)×Z₂, SU(2), and U(1)×SU(2), and
  its discarded weight rounded to one ulp above 1 on the Linux
  runners. Every case now cuts something and keeps something, and the
  bound on the discarded weight is below 1

### Test Suite (7968 Python tests, 427 Rust tests)

- Python, on the Python engine: **7961 passed**, 7 skipped (5 CUDA
  unavailable, 2 where MPS has no `torch.linalg.eig`)
- Python, on the Rust engine: **7463 passed**, 505 skipped (420 of
  prototype internals, 78 namespace checks against the prototype, 5 CUDA
  unavailable, 2 where MPS has no `torch.linalg.eig`)
- Rust: **427 passed** (246 unit, 174 integration, 7 doc), 0 skipped
- The 67 changed test files keep their names, so `ENGINE_REPLAY_PATHS`
  is unchanged. Tests of prototype internals carry the `proto_only`
  marker
- The default suite runs the representative position sweeps. `pytest
  --exhaustive` is not part of the counts above

### Statistics

- **104 commits** since v0.6.2
- **75 files changed**: 7994 insertions, 19155 deletions
- Source modules touched: `src/nicole/proto/tensor.py`,
  `src/nicole/proto/symmetry/delegate.py`,
  `engine/foundation/tensor.rs`, `engine/bindings/tensor.rs`, and
  `engine/bindings/bridge.rs`
- Test modules touched: the 67 files under `tests/` changed since
  v0.6.2, including `tests/proto/builders.py` and the prototype,
  alignment, binding, and dispatch suites
- Documentation touched: `docs/getting-started/changelog.md`
- Metadata touched: `pyproject.toml`, `Cargo.toml`

### Compatibility

**Breaking Changes:** None. No signature, return structure, or default
changes. `regularize` of a generic matrix with several components now
leaves one component per block at the canonical weight. The dense tensor
is unchanged. A shallow copy of a prototype tensor now has dicts of its
own, so storing or removing a block in the copy leaves the original as
it was.

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5 (the engine is built against
2.15.0 and loads only beside that release), Yuzuha ≥ 0.3, and Rust ≥ 1.85 to
build from source.

---

## [0.6.2] - 2026-12-21

**Contraction and Decomposition Tests**

The prototype tests of `contract`, `trace`, `einsum`, `decomp`, `svd`, `qr`,
`eig`, and the isometries now share one set of builders and run over the
Abelian, generic, and product groups. Each operation file separates how its
arguments are read from what the operation computes. Abelian results are
compared with a blockwise `torch.einsum` of the operands, and generic
results with `torch.einsum` of the dense expansion through the
Clebsch-Gordan bases of yuzuha. Generic contraction, trace, and
decomposition also sweep the positions of the axes they act on. The library
itself is unchanged. On Windows the engine build locates libtorch the way
torch-sys does and puts the Python import library on the link path of the
extension. The README presents Nicole as a Python and Rust library and asks
for a citation with the exact version.

### Builders

- `tests/proto/builders.py` is new. `operands` lays out random tensors from
  einsum-style subscripts: each letter becomes an itag, the first occurrence
  creates an index from a per-group palette, and every later occurrence is
  the flipped copy of that index
- `random_tensor` builds one tensor of a given order from the same palettes.
  The palettes cover U(1), Z₂, U(1)×Z₂, SU(2), U(1)×SU(2), and
  Z₂×SU(2), with a wide palette of many sectors for the charge-indexed
  pairing of blocks
- Small palettes of dimension-one sectors keep high-order generic tensors
  cheap for the position sweeps
- `blockwise_einsum` is the Abelian reference: blocks whose repeated letters
  carry equal charges contribute `torch.einsum` of those blocks
- `dense_einsum` expands every block through its intertwiner weights and the
  canonical CG basis from yuzuha, then runs `torch.einsum` on the dense
  operands. The reference holds for every group and does not depend on the
  intertwiner gauge
- `contraction_layouts`, `trace_layouts`, `row_layouts`, and `axis_layouts`
  pick axes by a greedy cover of the roles a position plays in the coupling
  tree: the first two edges, a middle edge, or the terminal edge. For
  contraction this keeps 85 of 24355 layouts up to order 6
- `paired_subscripts` and `traced_subscripts` place shared or repeated
  letters at given axes, and `swept_tensor` builds a generic tensor from the
  small palettes
- `parametrize_positions` is the `pytest_generate_tests` hook of the
  position sweeps, for every generic group and both direction patterns
- `tolerance`, `align_itags`, and `inverse` replace the scattered helpers of
  the old files

### Position sweeps

- The generic contraction and decomposition tests sweep the positions of the
  axes they act on. By default they run a selection that covers every role a
  position plays in the coupling tree
- `pytest --exhaustive` switches those sweeps from the representative
  selection to every choice of axes. The default selection already covers
  each role, so the exhaustive run is meant for occasional checks and is not
  part of the counts below
- SU(2) tensors are swept up to order 6, and product-group tensors up to
  order 4, because a product multiplies the sectors of every index

### Operation tests

- Each of `contract` and `trace` has an arguments section that compares
  every form of `axes`, `excl`, and `perm` with the explicit form it
  abbreviates, and lists every refusal in one table
- Abelian contractions and traces equal the blockwise reference over a
  table of layouts, at real and complex double precision, including layouts
  with many sectors. Generic contractions and traces equal the dense CG
  reference over the same layouts, and also at the swept axis positions, in
  both direction patterns
- Every group is checked for associativity, neutrality of the identity,
  symmetry under swapping the operands, and the full contraction with a
  conjugate giving the squared norm
- The `einsum` arguments section covers output itags, refusals with their
  messages, storage sharing of a pure permutation, and dtype promotion of
  every operand. Abelian and generic results are checked against the two
  dense references over one table of permutations, traces, and contractions
- `decomp` puts mode spellings, axes forms, itags, flow, and every refusal
  in parametrized tables over U(1) and SU(2). Reconstruction and isometry of
  the factors run over every builder group, a table of row selections, and
  every mode. Every mode also reconstructs a generic tensor over the swept
  row layouts, in both direction patterns
- `svd`, `qr`, and `eig` have an arguments section for return forms, itags,
  bond conventions, generic layout, dtypes, and refusals. Abelian factors
  equal a dense torch factorization of each charge sector. For every group
  the factors reconstruct the input, `U`, `Q`, and `Vh` are isometries, and
  `R` is upper triangular
- `svd` and `qr` also reconstruct a generic tensor with the row axis on a
  first, second, middle, or terminal edge at every swept order
- The public tests of `engine="random"` move to `test_factorize`.
  `test_randsvd` keeps the prototype-only checks of the sampling budget,
  the random generator, the exact fallback, and the private matrix routine

### Integration

- `tests/proto/integration/test_consistency.py` now states agreements
  between functions: linearity and the sesquilinear inner product,
  commuting with `permute`, partial contraction followed by `trace`,
  tracing against identities, `insert_index` at either end, outer products,
  and `einsum` against its stepwise calls. Every check runs over the
  builder groups
- `tests/proto/integration/test_unitarity.py` checks orthonormality of
  `isometry` for all four direction pairs and of `isometry_n` for every
  three-input combination plus selected four- and five-input ones, and the
  fusion round trips and linearity on fused tensors, over all builder
  groups
- Cross-function tests left the operation files for the integration suite,
  and the conjugate-norm checks moved from `test_unitarity` to
  `test_contract`
- The seven restructured files keep their names, so `ENGINE_REPLAY_PATHS`
  is unchanged

### Windows build

- With `LIBTORCH_USE_PYTORCH` set, `engine/build.rs` locates libtorch from
  the installed `torch` package, as torch-sys does. On Windows that query
  now runs `python.exe`
- The Python extension on MSVC puts the `libs` directory of the base
  interpreter on the link path, so the link finds `pythonXY.lib`

### Documentation

- The README introduction presents Nicole as a Python and Rust library,
  with one API in two forms: a PyTorch-based Python prototype and a
  libtorch-based Rust engine
- Key features cover the Rust engine and multi-device support through
  PyTorch
- A new section describes Python for prototyping and Rust for performance:
  the prototype is the reference specification, and the engine is the
  default backend
- The license section asks for a citation that names the exact version

### Test Suite (6191 Python tests, 427 Rust tests)

- Python, on the Python engine: **6183 passed**, 8 skipped (6 CUDA
  unavailable, 2 where MPS has no `torch.linalg.eig`)
- Python, on the Rust engine: **5794 passed**, 397 skipped (311 of
  prototype internals, 78 namespace checks against the prototype, 6 CUDA
  unavailable, 2 where MPS has no `torch.linalg.eig`)
- Rust: **427 passed** (246 unit, 174 integration, 7 doc), 0 skipped
- `tests/proto/builders.py` is new. The seven restructured files keep
  their names. Cross-function tests left the operation files for the
  integration suite
- The default suite runs the representative position sweeps. `pytest
  --exhaustive` is not part of the counts above

### Statistics

- **25 commits** since v0.6.1
- **14 files changed**: 3312 insertions, 12184 deletions
- Source modules touched: `engine/build.rs`
- Test modules touched: `tests/proto/builders.py` (new),
  `tests/conftest.py`, `tests/proto/operations/test_contract.py`,
  `tests/proto/operations/test_decomp.py`,
  `tests/proto/operations/test_einsum.py`,
  `tests/proto/operations/test_factorize.py`,
  `tests/proto/operations/test_randsvd.py`,
  `tests/proto/integration/test_consistency.py`, and
  `tests/proto/integration/test_unitarity.py`
- Documentation touched: `README.md` and
  `docs/getting-started/changelog.md`
- Metadata touched: `pyproject.toml`, `Cargo.toml`

### Compatibility

**Breaking Changes:** None. No signature, return structure, or default
changes. The library itself is unchanged.

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5 (the engine is built against
2.15.0 and loads only beside that release), Yuzuha ≥ 0.3, and Rust ≥ 1.85 to
build from source.

---

## [0.6.1] - 2026-12-20

**Direct Axis Merge and Split**

Nicole now merges axes by copying each block into a contiguous row range of a
fused index, recorded by a `ReshapeMap`, and splits them back with
`split_axis`. The merge no longer builds an n-to-1 isometry and contracts it
with the tensor. A compact merge lays out only the slots a tensor fills, which
`decomp` uses when it merges rows of several axes, so the bond holds no
singular value that is zero by symmetry. `isometry_n` is the dense form of the
same map and fuses indices left-associatively in their given order. Both
engines implement the reshape. `merge_axes` now returns the map in place of
the conjugate isometry that the contraction merge used to unmerge.

### Reshape

- `ReshapeMap` lays out the fusion of several indices into one: each
  combination of sectors, and each fusion path for a generic group, owns a
  contiguous row range of the fused index
- Indices fuse left-associatively in their order in the tensor. Inside a
  fused sector, the rows enumerate the last merged index first, so the first
  index changes only after the later ones have run through their states
- `merge_axes` copies each block into its row range in one pass, and for a
  generic group combines intertwiners with those of the paths through
  X-symbols
- `compact=True` restricts the fused index to the slots the blocks of the
  tensor fill, so it holds no rows that are zero by symmetry alone
- `split_axis` restores the merged axes from the map. The split axis may
  carry the fused index of the map or its flip, as on the conjugate of a
  merged tensor; in the latter case the restored indices are flipped too, so
  splitting the conjugate restores the conjugate
- The package exports `ReshapeMap`, `merge_axes`, and `split_axis`;
  `merge_axes` leaves `maneuver`
- Merging every axis of a tensor raises `ValueError` naming that refusal.
  The same call in 0.6.0 failed later, when the one-index result could not
  be built

### isometry_n

- The isometry is the materialization of `ReshapeMap.build` of the indices,
  with one identity embedding per sector combination and fusion path
- Fusion follows the given order of the indices, so contracting the isometry
  with a tensor gives what `merge_axes` returns
- Merging axes of a tensor no longer builds this isometry

### decomp

- Rows of several axes are merged compactly with `merge_axes`, the tensor is
  decomposed over the fused row index, and the first factor is split back
  with `split_axis`
- The columns are never merged; the blocks of each row charge are stacked
  along them
- An axis that is neither an `int` nor a `str` raises `TypeError` naming its
  type
- `svd` and `qr` keep their axis signatures

### Fixed

- `einsum` raised the `ValueError` of `list.index` for an output letter the
  subscript does not contain, and Python 3.14 changed that text; the
  prototype now raises the earlier sentence, matching the engine on every
  supported Python
- A `decomp` axis that was neither an `int` nor a `str` fell through to the
  integer branch and failed with an incidental message; it now raises
  `TypeError` naming its type

### Documentation

- `docs/api/manipulation/reshape_map.md` and `split_axis.md` document the new
  public names, and both are registered in `mkdocs.yml` and the API index
- `merge_axes.md` describes the direct copy, the `ReshapeMap` it returns, and
  the compact layout
- `isometry_n.md` describes the dense form of a `ReshapeMap` and the given
  fusion order
- `decomp.md` describes merging only the rows
- The crate documents on docs.rs through a `doc-only` feature that skips
  linking libtorch

### Test Suite (3388 Python tests, 427 Rust tests)

- Python, on the Python engine: **3380 passed**, 8 skipped (6 CUDA
  unavailable, 2 where MPS has no `torch.linalg.eig`)
- Python, on the Rust engine: **2967 passed**, 421 skipped (335 of prototype
  internals, 78 namespace checks against the prototype, 6 CUDA unavailable, 2
  where MPS has no `torch.linalg.eig`)
- Rust: **427 passed** (246 unit, 174 integration, 7 doc), 0 skipped
- `tests/proto/operations/test_reshape.py` covers round trips for Abelian and
  generic groups, the layout against `isometry_n`, conjugate layout, compact
  merges, splitting decomposition factors, storage isolation, and autograd
- `tests/align/test_reshape.py` compares `merge_axes`, `split_axis`,
  `ReshapeMap.build`, and their refusals bit for bit between the engines
- `tests/engine/bindings/test_reshape.py` checks the PyO3 layer of the
  reshape module
- `tests/engine/operations/test_reshape.rs` covers the Rust merge and split
  through the public API
- `merge_axes` tests leave `test_maneuver`, and `isometry_n` tests check
  fusion in the given order and agreement with `merge_axes`

### Statistics

- **69 commits** since v0.6.0
- **49 files changed**: 5907 insertions, 2222 deletions
- Source modules touched: `src/nicole/proto/reshape.py` (new),
  `src/nicole/proto/identity.py`, `src/nicole/proto/decomp.py`,
  `src/nicole/proto/maneuver.py`, `src/nicole/proto/einsum.py`,
  `src/nicole/__init__.py`, and the engine crate under `engine/`
- Test modules touched: `tests/proto/operations/test_reshape.py` (new),
  `tests/align/test_reshape.py` (new),
  `tests/engine/bindings/test_reshape.py` (new),
  `tests/engine/operations/test_reshape.rs` (new), and the suites that
  previously covered `merge_axes` through `maneuver`
- Documentation touched: `docs/api/manipulation/merge_axes.md`,
  `docs/api/manipulation/reshape_map.md`,
  `docs/api/manipulation/split_axis.md`,
  `docs/api/creation/isometry.md`, `docs/api/creation/isometry_n.md`,
  `docs/api/decomposition/decomp.md`, `docs/api/index.md`,
  `docs/getting-started/changelog.md`, and `mkdocs.yml`
- Metadata touched: `pyproject.toml`, `Cargo.toml`

### Compatibility

**Breaking Changes:** Two, both in the reshape of several axes.

1. `merge_axes` returns `(merged, reshape_map)` in place of
   `(merged, isometry_conj)`. Unmerge with `split_axis(merged, axis,
   reshape_map)` in place of contracting the conjugate isometry. The public
   name is unchanged; `from nicole.maneuver import merge_axes` no longer
   resolves.
2. `isometry_n` fuses indices left-associatively in their given order. In
   0.6.0 it fused in order of increasing dimension, and `merge_axes` inherited
   that order. The sectors of the fused index are unchanged; the layout of
   its rows is not. Rebuild a fused tensor, or an isometry stored from 0.6.0,
   before splitting it with a 0.6.1 map.

`svd` and `qr` keep the axis signatures of 0.6.0. A multi-axis `decomp`
reconstructs the input as before; its bond no longer carries singular values
that are zero by symmetry.

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5 (the engine is built against
2.15.0 and loads only beside that release), Yuzuha ≥ 0.3, and Rust ≥ 1.85 to
build from source.

---

## [0.6.0] - 2026-12-12

**Rust Engine**

Nicole now carries two implementations of one public API. The Python code of
0.5.1 moves to `nicole.proto`, where it serves as the prototype and the
specification, and a Rust engine, built on libtorch through `tch` and exposed
through PyO3 as `nicole._engine`, reproduces it and becomes the default.
`import nicole` binds the public names to one of the two, chosen once per
process. Every name of the public API is available on both.

### Engine Selection

- The `NICOLE_ENGINE` environment variable selects `rust` or `python`, and
  `nicole.get_engine()` reports the active engine
- Without the variable, Nicole uses the engine and falls back to the prototype
  with a `RuntimeWarning` when the extension cannot be loaded; an explicit
  request for an engine that cannot be loaded raises
- The engine is compiled against one release of PyTorch, currently 2.15.0, and
  counts as unavailable alongside any other
- The engine's crate is also a Rust library, `nicole`, for Rust-based
  algorithms to be built upon directly

### Agreement With the Prototype

The engine produces the same blocks as the prototype, bit for bit, and in the
same order except where an operation such as addition collects them in another
one. Iterative diagonalization benchmarks of 50 sites, keeping 300 states
for an Abelian symmetry and 300 multiplets for SU(2), agree in energy to
5e-14 on spin and fermion chains. The two-band chains agree to
within the truncation error but not beyond it: their spectra are degenerate at
the cut, and with the blocks in another order, the engine keeps a different but
equally valid set of states. The engine refuses malformed input with exceptions
of its own, and with the prototype's messages where both refuse an input for
the same reason.

### Performance

Wall-clock time of the iterative diagonalization benchmarks on CPU, 50 sites
keeping 300 states for an Abelian symmetry and 300 multiplets for SU(2):

| Model | Prototype | Engine | Speedup |
| --- | ---: | ---: | ---: |
| Spin chain, U(1) | 0.59 s | 0.38 s | 1.55× |
| Spin chain, SU(2) | 1.12 s | 0.82 s | 1.37× |
| Fermion chain, U(1) | 0.48 s | 0.28 s | 1.68× |
| Fermion chain, Z2 | 0.85 s | 0.72 s | 1.19× |
| Two-band chain, U1,U1 | 1.72 s | 0.71 s | 2.42× |
| Two-band chain, Z2,U1 | 1.59 s | 1.21 s | 1.32× |
| Two-band chain, U1,SU2 | 4.14 s | 2.73 s | 1.51× |
| Two-band chain, Z2,SU2 | 2.67 s | 2.22 s | 1.20× |

### Fixed

- `load_space` computed the ladder coefficients of the spin presets in the
  default dtype of torch, float32 unless changed, before storing them in
  float64 blocks; they are now exact in float64
- `einsum` deep-copied every block when it reordered its outcome, so even
  `'ij->ji'` detached the outcome from its input; the blocks are now views,
  and an equation that changes nothing returns the input itself
- `oplus` with an empty sequence of axes overwrote Abelian blocks and added
  generic ones; it now raises `ValueError`
- `decomp(mode="QR")` computed and discarded a full SVD of every sector, and
  could raise a `LinAlgError` where only that SVD failed to converge; it now
  factorizes by QR without computing that SVD
- `compute_xsymbol` refuses axis lists of different lengths with a
  `ValueError` naming both lengths

### Dependencies

- Yuzuha 0.3 or higher. Recoupling symbols are read through its persistent
  caches, which the engine shares
- Building from source needs a Rust toolchain, 1.85 or newer, and PyTorch
  2.15.0

### Test Suite (2962 Python tests, 423 Rust tests)

- Python, on the Python engine: **2954 passed**, 8 skipped (6 CUDA
  unavailable, 2 where MPS has no `torch.linalg.eig`)
- Python, on the Rust engine: **2545 passed**, 417 skipped (335 of prototype
  internals, 74 namespace checks against the prototype, 6 CUDA unavailable, 2
  where MPS has no `torch.linalg.eig`)
- Rust: **423 passed** (246 unit, 170 integration, 7 doc), 0 skipped
- The former suite moves to `tests/proto` and is replayed on the engine.
  Tests of prototype internals carry the `proto_only` marker
- `tests/align` runs each operation on both implementations and compares the
  blocks bit for bit
- `tests/dispatch` covers engine selection and the namespace republished
  under `nicole`
- `tests/engine` holds the Rust tests, and `tests/engine/bindings` the PyO3
  layer

### Statistics

- **89 commits** since v0.5.1
- **182 files changed**: 36044 insertions, 357 deletions
- The Python implementation moves to `src/nicole/proto`. Engine selection
  lives in `src/nicole/__init__.py` and `src/nicole/config.py`
- The engine is the `engine/` crate, compiled to `nicole._engine`
- Test suites added: `tests/align`, `tests/dispatch`, `tests/engine`, and the
  replay configuration in `tests/conftest.py`
- Documentation touched: the installation and contributing guides, the
  README, and the API pages retargeted after the move

### Compatibility

**Breaking Changes:** None in the public signatures. `import nicole` binds
the same names. The default implementation is now the Rust engine. Addition,
and the operations built on it, may collect blocks in another order; the
blocks themselves agree bit for bit. `NICOLE_ENGINE=python` selects the
prototype, and an installation whose extension cannot be loaded falls back
to it with a `RuntimeWarning`.

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5 (the engine is built against
2.15.0 and loads only beside that release), Yuzuha ≥ 0.3, and Rust ≥ 1.85 to
build from source.

---

## [0.5.1] - 2026-11-18

**API Reference and Test Coverage**

A quality release covering the API reference and the test suite. Every page
under `docs/api` is brought to a comparable depth, and verifying each claim
against a running interpreter turned up seven statements the library does not
make. Coverage goes from 97 percent line and 96 percent branch to 99 and 99,
with branch measurement now enabled permanently. The 181 tests added along the
way found one real defect: `decomp` in SVD mode was unusable on any complex
tensor. That fix is the only behavioral change in the release.

### Fixed

`decomp(mode="SVD")` built its diagonal `S` blocks with `torch.diag` on the
raw singular values, which are real whatever the input, so for a complex
tensor, `S` declared a complex dtype while holding real blocks, and contracting
the factors back together failed. Both the Abelian and the generic-symmetry
arm now cast each diagonal block to the target dtype. Found by a Hypothesis
round-trip property, on code every line of which was already covered.

### API Reference

Each page now opens with a lede of two or three sentences and carries prose
where it previously carried fragments. Twenty-six of the forty pages sit
between 264 and 466 words, against a previous spread of 84 to 1298; the eight
above the band are the deep reference pages whose length is earned.

Factual corrections:

- `core/direction.md`: the published enum values were reversed; `IN` is `+1`
  and `OUT` is `-1`
- `manipulation/retag.md`: documented a keyword form, `retag(old_tag=...)`,
  that the method does not accept, and listed two calling modes where there
  are three
- `arithmetic/addition.md`: an example adding a bare scalar to a tensor, which
  raises, and overstated operand requirements
- `symmetry/product-group.md`: a product admits at most one `SU2Group`, not
  merely one in last position
- `utilities/blocks.md`: `iter_admissible_keys` yields the full cartesian
  product, conservation being a separate test
- `utilities/display.md`: the print block limit is nine, not ten
- `core/sector.md`: validation attributed to the wrong class

Newly documented behavior:

- `contraction/contract.md`: the `excl` and `perm` parameters, and the output
  ordering a caller needs to predict what `perm` reorders
- `contraction/trace.md`: pairs are traced sequentially, and a trace leaving
  exactly one free axis raises `ValueError`
- `decomposition/decomp.md`: the arrow directions each flow setting produces
- `decomposition/eig.md`: `eig` regularizes its argument, and a sector emptied
  by truncation leaves both the bond index and the returned mapping
- `decomposition/qr.md`: the bond index carries the charges of the separated
  axis with reversed direction, each sector holding its rank
- `symmetry/z2-group.md`: the charge arithmetic reads only the low bit
- `symmetry/overview.md`: groups compare by value, so indices built apart
  interoperate
- The creation pages: the admissibility rule, sector pruning, and the
  intertwiner weights a generic group carries

Hand-written Parameters, Returns and Raises sections are dropped from `qr.md`,
`decomp.md`, `eig.md`, `serialize.md` and `deserialize.md`, all of which
restated what mkdocstrings renders; none remain under `docs/api`.

### Coverage

- `branch = true` under `[tool.coverage.run]`, so both arms of a conditional
  are measured
- 89 statements and 78 branch arms were never reached; 17 and 12 remain, all
  of them needing hardware a CPU run does not have
- Nothing is marked `# pragma: no cover` and nothing is forced through a mock
- Error paths and guards covered for `contract`, `trace`, `retag`,
  `merge_axes`, `squeeze`, `einsum`, `decomp`, `eig`, `Index`,
  `Bridge.remove_edge`, `ProductGroup`, `Tensor.item` and `trim_zero_blocks`
- `tests/utils.py` gains an `OpaqueGroup` stub, a `SymmetryGroup` outside both
  the Abelian and the unitary branch, needed to reach the serialization
  registry boundaries
- `nkeep` is pinned to a global selection by comparing the kept spectrum
  against the untruncated one; the existing tests counted survivors only

### Other Changes

- The README coverage badge reads `>99%`, and the PyTorch badge takes the
  Python badge's minimum-version form
- The Arithmetic nav entries in `mkdocs.yml` read by what they do in place of
  bracketed function names
- Comments and docstrings across the source tree, the test suite, the
  documentation and the benchmark harness are rephrased for convention

### Test Suite (2021 tests)

- **2009 tests pass**, 12 skipped: 6 requiring CUDA, and 6 where MPS has no
  `torch.linalg.qr` or `torch.linalg.eig`
- **181 new tests**, 1840 to 2021, across one new and eighteen existing files;
  each extends the module that already owns the behavior it exercises
  - `tests/operations/test_decomp.py` (71): decomposition across every group
    and dtype, the two-factor modes for complex dtype coherence, QR mode on a
    single axis, and the itag resolution guards
  - `tests/operations/test_contract.py` (35): complex dtypes across groups,
    and the validation and pair bookkeeping of `contract` and `trace`
  - `tests/integration/test_property.py` (12, new): twelve Hypothesis
    properties over generated indices and tensors, covering permutation round
    trips, conjugation, norm and scalar invariants, and SVD reconstruction
  - `tests/support/test_display.py` (10), `tests/operations/test_oplus.py`
    (9), `tests/operations/test_maneuver.py` (8),
    `tests/operations/test_factorize.py` (7),
    `tests/primary/test_construction.py` (7),
    `tests/support/test_helpers.py` (5), `tests/primary/test_blocks.py` (4),
    and 10 more across seven further files

### Statistics

- **105 commits** since v0.5.0
- **79 files changed**: 1735 insertions, 432 deletions
- Source modules touched: `src/nicole/decomp.py` (the dtype cast),
  `src/nicole/symmetry/delegate.py` and `src/nicole/symmetry/product.py`
  (comments only)
- Test modules touched: 29 files, among them
  `tests/integration/test_property.py` (new) and `tests/utils.py`
- Documentation touched: 43 files, covering every page under `docs/api`
- Metadata touched: `pyproject.toml`, `mkdocs.yml`, `README.md`

### Compatibility

**Breaking Changes:** None. No signature, return structure or default changes.
One behavioral change, and it only turns a failure into a success:
`decomp(mode="SVD")` on a complex tensor now returns an `S` factor whose
blocks carry the declared complex dtype, so the three factors contract back
together. Real input is unaffected and bit-for-bit identical to v0.5.0.

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5, Yuzuha ≥ 0.1.5

---

## [0.5.0] - 2026-11-07

**Randomized SVD and Optimizations**

Adds a randomized SVD engine alongside the exact one, a fallback ladder for a
non-converging `torch.linalg.svd`, and specialized charge arithmetic for
two-component product groups. Keeping a few hundred singular values out of a
few thousand spends almost all of its time resolving a tail that is discarded
immediately afterwards, which the randomized engine skips when the kept rank
is small and the spectrum decays. A single badly scaled sector previously
brought down an entire tensor decomposition, and is now retried along the
ladder. Charge fusion runs in the innermost loop of block enumeration, and the
specialized routines take the component loop out of it. The exact engine
remains the default, and every existing call produces the same result as in
the previous versions.

### Randomized SVD

#### New API

- `svd` gains a keyword-only `engine` parameter, `"exact"` (default,
  `torch.linalg.svd`) or `"random"` (`torch.svd_lowrank` per charge sector)
- `decomp` gains the mode `"RSVD"`, identical to `"SVD"` except for the
  solver underneath
- `trunc` gains three keys read only by the randomized engine: `oversample`
  (default 10), `niter` (default 2) and `seed`
- `engine="random"` without `trunc["nkeep"]` raises `ValueError`

#### Behavior

`"nkeep"` sets the target rank, split across sectors as
`k_q = max(1, ceil(rho * r_q))` with `rho = nkeep / (sum of full ranks)`, so
every sector keeps at least one value and the candidate pool covers `"nkeep"`.
Each sector returns `k_q + oversample` triplets, and the global selection
ranks them across all sectors at once. `"discarded_weight"` is computed from
each sector's Frobenius norm instead of the uncomputed tail; the exact
engine's accounting is unchanged. A `seed` makes a run reproducible and leaves
the caller's global RNG stream untouched.

### Fallback on Non-convergence

A non-converging `torch.linalg.svd` is retried per sector along a ladder:
the direct call; the `gesvd` cuSOLVER driver on CUDA only; a full-rank
randomized SVD, whose result is treated as exact by the truncation
bookkeeping; then `torch.linalg.LinAlgError` naming the sector, shape, dtype
and device. The ladder applies in `svd` and to the Bridge weight matrix in
`_regularize_for_svd`. Steps are reported at `DEBUG` on the new
`nicole.decomp` logger, which carries no handler of its own, and `svd`'s
`info` dict gains `"engine"` and `"fallbacks"` keys.

### Specialized Charge Arithmetic for Product Groups

A two-component `ProductGroup` installs specialized `fuse_unique`,
`fuse_channels` and `dual` routines on the instance at construction. The six
built-in pairs — U(1)×U(1), U(1)×Z(2), Z(2)×U(1), Z(2)×Z(2), U(1)×SU(2) and
Z(2)×SU(2) — get hand-written bodies; any other pair gets a closure over the
component methods; products of three or more components keep the generic
methods. Results are bit-identical, and equality, hashing and repr are
unchanged. `ProductGroup` now reduces to a call of its own constructor when
pickled, so pickle and deepcopy round trips re-run the selection.

### Other Changes

- `BlockSchema.charge_totals` fuses the direction-adjusted contributions in
  one n-ary call instead of folding them pairwise
- `decomp` validates `mode` before merging any axes, and no longer overwrites
  the parameter when normalizing its case
- The trove classifiers declare Python 3.13, 3.14 and 3.15
- The README's Python badge is static at `≥ 3.11` instead of the shields.io
  `pyversions` badge

### Documentation

- `docs/api/decomposition/svd.md`: Engines section, tuning table, measured
  crossover, per-sector budget, fallback ladder with the logging needed to
  observe it, and the MPS limitation
- `docs/api/decomposition/decomp.md`: `"RSVD"` listed among the modes with
  its `nkeep` requirement
- `docs/api/symmetry/product-group.md`: the fast paths and their speedups
- `docs/getting-started/installation.md`: rewritten around the verified
  requirements, correcting the Yuzuha floor, the Python range, the CUDA index
  URL and a duplicated development section

### Test Suite (1840 tests)

- **1828 tests pass**, 12 skipped: 6 requiring CUDA, and 6 where MPS has no
  `torch.linalg.qr` or `torch.linalg.eig`, two of them the new RSVD cases
- **138 new tests** across one new and two existing files
  - `tests/operations/test_randsvd.py` (37, new): the randomized engine
    against the exact one, isometry of the factors, the per-sector budget and
    oversampling, seeding in both directions, each rung of the fallback
    ladder under a forced non-convergence, validation, and `decomp`
    integration
  - `tests/symmetry/test_group_prod.py` (99): every installed routine pinned
    to the generic implementation it shadows, over zero to three charges and
    across nine groups, together with the dataclass protocol and pickle
    round trips
  - `tests/integration/test_propagation.py` (2): RSVD device propagation for
    U(1) and SU(2), skipped on MPS on the same grounds as QR and `eig`

### Statistics

- **32 commits** since v0.4.2
- **12 files changed**: 1677 insertions, 165 deletions
- Source modules touched: `src/nicole/decomp.py`,
  `src/nicole/symmetry/product.py`, `src/nicole/blocks.py`
- Test modules touched: `tests/operations/test_randsvd.py` (new),
  `tests/symmetry/test_group_prod.py`, `tests/integration/test_propagation.py`
- Documentation touched: `docs/getting-started/installation.md`,
  `docs/api/decomposition/svd.md`, `docs/api/decomposition/decomp.md`,
  `docs/api/symmetry/product-group.md`, `README.md`
- Metadata touched: `pyproject.toml`

### Compatibility

**Breaking Changes:** None. `engine` is keyword-only and defaults to
`"exact"`, `"RSVD"` is a new `decomp` mode alongside the existing four, and
the three tuning keys are additions to `trunc` that the exact engine ignores.
Output for every call valid in the previous versions is unchanged, and the
fast paths are bit-identical to the generic `ProductGroup` methods they
shadow. One behavioral change is worth noting: a non-converging
`torch.linalg.svd` that previously raised immediately now runs the fallback
ladder first, raising only once every rung is exhausted.

**Known Limitation:** the randomized engine does not run on MPS, where
PyTorch has not implemented the `torch.linalg.qr` that `torch.svd_lowrank`
builds its subspace basis with. An MPS tensor raises `NotImplementedError`;
use `engine="exact"` there, or move to the CPU first.

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5, Yuzuha ≥ 0.1.5

---

## [0.4.2] - 2026-10-16

**Complex Tensors and a Coherent Dtype**

Makes `dtype` a coherent property of a `Tensor`: the dense blocks and the
Bridge intertwiner weights are guaranteed to agree, `to(dtype=...)` is the
explicit cast, and every operation combining two tensors promotes its operands
automatically. Complex tensors work throughout the library, for Abelian and
generic symmetry groups alike. Four complex-math bugs are fixed alongside, one
of which produced silently wrong eigenvectors. Separately, the library no
longer forces the process-wide default device to CPU at import, which both
respects the caller's choice and makes every benchmarked operation 16% to 50%
faster.

### Complex Dtype Support

#### A Coherent Dtype

A tensor carried dtype in three independent places — the `dtype` field, the
dense blocks, and each Bridge's weight matrix — and nothing kept them in sync.
The field now defaults to "take it from the data", resolved by sampling one
block, which keeps the cost constant in the block count. An explicitly passed
`dtype` that disagrees with the blocks is treated as a cast request covering
both data and intertwiner weights. The public constructors (`zeros`, `random`,
`from_scalar`, `rand_fill`, and the `identity` family) keep their
`dtype=torch.float64` default, so the user-facing default is unchanged.

#### New API

- `Tensor.to(dtype=...)` casts blocks and intertwiner weights together.
  `device` is now optional, so a dtype-only call is possible. A lossy
  complex-to-real cast raises `ValueError` naming `.real`/`.imag`
- `Tensor.real` and `Tensor.imag` return a real-dtype tensor of matching
  precision. `real` returns a real tensor unchanged, as torch does; `imag`
  returns zeros for a real tensor, following NumPy rather than torch, which
  rejects a real input

#### Automatic Promotion

Operations combining two tensors promote their operands to a common dtype, so
a real tensor can be mixed with a complex one directly: `+`, `-`, `contract`,
`trace`, `oplus`, and `einsum`, the last promoting once over all operands, not
pair by pair down the chain, so a mixed-precision expression is evaluated at
the final precision throughout, with no rounding at the intermediate steps.
The promotion short-circuits on an identity check, so operands that already
agree cost nothing, which is what keeps complex support off the real path.

Scalar operations preserve precision: a `float32` tensor times `1j` gives
`complex64`, not `complex128`. This also fixes `float32_tensor * (1+0j)`
producing `complex64` blocks while `Tensor.dtype` recorded `complex128`. A
product no longer shares mutable `Bridge` objects with its original. `__eq__`
treats dtype as part of the comparison and returns `False` when it differs.

### Complex-math Fixes

#### Hermitian Eigenvectors Keep Their Imaginary Part

`eig(is_hermitian=True)` took the eigenvector dtype from `eigh`'s real
eigenvalues, discarding the imaginary part of complex eigenvectors. A complex
Hermitian tensor has real eigenvalues but genuinely complex eigenvectors.
So eigenvectors now carry the input dtype and eigenvalues its real counterpart.

#### Phase-shifted Intertwiner Weights are Recognized as Collinear

`BlockSchema.bridge_collinear` compared weight matrices with a real dot
product, so two differing by a pure phase were reported as non-collinear,
forcing a needless concatenation. It now recovers the exact complex scale
factor.

#### Singular Values are Returned at a Real Dtype

`svd` now stores singular values at the real counterpart dtype, since they are
real whatever the input. This makes a complex SVD cheaper as well as more
correct.

#### `diag` Places Its Blocks on the Requested Device

`maneuver.diag` now moves each diagonal vector onto the requested `device` and
`dtype` before building its block, where the request previously reached only
the output `Tensor`'s metadata.

### Performance

#### The Default Device Is No Longer Forced at Import

`src/nicole/tensor.py` called `torch.set_default_device('cpu')` at import.
CPU is already torch's default, so the call changed nothing about where tensors
land; it only pushed a device mode onto torch's function stack, which then
intercepted every torch call for the life of the process, at roughly 530 ns
apiece. It was also wrong on its own terms: a caller who selected a device
before importing had that choice silently reverted.

Against v0.4.1, from an equal yuzuha cache with alternating passes and medians
taken across them, **all 41 benchmark cases are faster, by a median of 30.4%**,
ranging from 16.2% to 49.5%. The largest gains are metadata-bound: `U1 norm`
49.5%, `SU2 norm` 48.5%, `U1 trace` 44.7%, `SU2 conj` 41.0%. `SU2 einsum
3-operand`, 3.3 ms of genuine numerical work, improves 28.4%.
`torch.set_grad_enabled(False)` is unaffected and stays.

#### The Complex Support Itself Costs Nothing

Measured separately against v0.4.1 under the same protocol: median -2.0%, worst
case +0.50%, no operation regressing by more than 1%. The block-count sweep
stays flat at 1, 8 and 32 sectors, confirming the dtype decision is O(1), not
per-block.

### Other Changes

- `identity`, `isometry`, `maneuver.diag` and `Bridge.from_block` now normalize
  dtype for the target device, so each honors the precision MPS actually has
- MPS has no complex kernel for the norm, so `bridge_collinear` and
  `regularize` take moduli before the norm, which leaves the value unchanged
  because the 2-norm of a vector equals the 2-norm of its moduli
- `regularize` no longer writes intertwiner weights in place, which would throw
  on a dtype change
- Constructing a Bridge is about twice as cheap, which `contract`, `permute`,
  `decomp` and `regularize` each pay once per block
- The `decomp` docstring states the isometry condition as `W W† = d·I`
- `src/nicole/space.py` is deliberately untouched, being a real-valued operator
  template by design; a complex Hamiltonian is obtained with `to(dtype=...)`

### Documentation

- `docs/api/core/tensor.md` adds `real` and `imag` to the rendered members,
  and a Data Types section covering the coherence guarantee, casting, and the
  promotion rules, with scalar precision and dtype-aware equality called out as
  the two surprises, and a note that a tensor built directly from a block
  dictionary takes its dtype from one of the blocks
- The `Bridge.conj` docstring records that intertwiner weight values are real
  at any dtype

### Test Suite (1702 tests)

- **1692 tests pass**, 10 skipped: 6 requiring CUDA, and 4 pre-existing skips
  where MPS has no `torch.linalg.qr` or `torch.linalg.eig`
- **67 new tests** across 10 existing test files; no new test file was added,
  the suite being organized per module
  - `tests/support/test_types.py` (15): the dtype helpers, with the real path
    asserted by object identity
  - `tests/support/test_helpers.py` (12): dtype coherence across U(1), SU(2),
    `ProductGroup` and Z2, the `real`/`imag` accessors, and `regularize` on a
    complex higher-order tensor
  - `tests/support/test_device.py` (13): `to(dtype=...)`, MPS allocation for
    `identity`, `isometry`, `diag` and `Bridge.from_block`, the two MPS moduli
    workarounds, and that importing nicole leaves the default device alone
  - `tests/operations/test_einsum.py` (6): dtype promotion, including that
    promoting up front keeps a mixed-precision chain at the final precision
  - `tests/operations/test_arithmetic.py` (4): the real-weights invariant, a
    real tensor's dtype surviving every operation, and equality across dtypes
  - `tests/operations/test_factorize.py` (4): complex Hermitian `eig` for U(1)
    and SU(2), and real singular values at both precisions
  - `tests/symmetry/test_delegate.py` (4): shared-Bridge caching and
    `Bridge.conj` leaving weight values real
  - `tests/primary/test_blocks.py` (3): `bridge_collinear` on phase-shifted
    and genuinely independent complex weights
  - `tests/primary/test_construction.py` (3): the dtype resolved when the
    constructor is given none
  - `tests/operations/test_diag_inv.py` (3): `diag` reaching the blocks with
    its requested dtype and device
- Coverage was verified by mutation, not by inspection: each of the 16
  non-trivial source changes was reverted in turn and the suite re-run,
  confirming every one is guarded by a test that fails without it
- 2 pre-existing `trim_zero_blocks` tests in
  `tests/operations/test_maneuver.py` now pass `dtype=torch.float64`
  explicitly, their blocks having been built from bare `torch.tensor([[...]])`
  literals that default to `float32`

### Statistics

- **60 commits** since v0.4.1
- **23 files changed**: 1596 insertions, 110 deletions
- Source modules touched: `src/nicole/tensor.py`, `src/nicole/typing.py`,
  `src/nicole/symmetry/delegate.py`, `src/nicole/blocks.py`,
  `src/nicole/decomp.py`, `src/nicole/contract.py`, `src/nicole/maneuver.py`,
  `src/nicole/identity.py`, `src/nicole/einsum.py`
- Test modules touched: 12 files across `tests/support/`, `tests/operations/`,
  `tests/primary/`, `tests/symmetry/`, and the shared `tests/utils.py`
- Documentation touched: `docs/api/core/tensor.md`
- Metadata touched: `pyproject.toml`

### Compatibility

**Breaking Changes:** Three, all narrow.

1. A `Tensor` constructed directly from the dataclass now reports its blocks'
   dtype instead of a declared `float64`, so
   `Tensor(..., data={k: torch.tensor([[1.0]])})` reports `float32`, a bare
   `torch.tensor` literal being `float32`. In v0.4.1 the same call declared
   `float64` while holding `float32` blocks, so the label was simply wrong.
   Pass `dtype=` explicitly to pin it. The public constructors are unaffected
   and still default to `float64`.
2. Importing nicole no longer sets the process-wide default device. Code that
   relied on `import nicole` resetting it to CPU must call
   `torch.set_default_device('cpu')` itself. Since CPU is torch's own default,
   this affects only callers who deliberately set a non-CPU default before
   importing and expected it to be overridden.
3. `eig(is_hermitian=True)` on a complex Hermitian tensor now returns complex
   eigenvectors where it previously returned real ones with the imaginary part
   discarded, and complex `svd` returns real-dtype singular values. Both are
   fixes, but code asserting the old dtypes needs updating. Results for
   real-valued inputs are unchanged, and `U`, `S` and `Vh` for a real input are
   bit-for-bit identical to v0.4.1.

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5, Yuzuha ≥ 0.1.5

---

## [0.4.1] - 2026-09-20

**Relative Squared Discarded Weight in SVD**

Redefines the `"discarded_weight"` diagnostic reported by
`svd(..., requires_info=True)`. It was previously the raw sum of truncated
singular values; it is now the relative squared weight
`‖T − T_trunc‖²/‖T‖²`, the fractional squared 2-norm lost by truncation. For
SU(2) tensors, each reduced singular value is weighted by the dimension of
its irrep so that the reported value is the physical norm loss in the full
state space. Package metadata is updated with new author and maintainer
contact information. The `svd` signature and return structure are unchanged.

### API Changes

#### `"discarded_weight"` is now a Relative Squared Weight

`info["discarded_weight"]` is now defined as
`(Σ_q d_q Σ_dropped s²) / (Σ_q d_q Σ_all s²)`, where `d_q = irrep_dim(q)` is
the multiplicity of left charge sector `q` in the full state space. The
denominator equals `T.norm()**2`, so the value lies in `[0, 1)` and equals
`1 − ‖T_trunc‖²/‖T‖²`. For Abelian groups `d_q = 1`. The multiplicity factor
weights the reported value only and does not enter the truncation criteria.
An identically-zero tensor reports `0.0`.

#### Package Metadata

The author email in `pyproject.toml` is updated to `c.zhang@ideogenesis.ai`,
and a `maintainers` entry for `Ideogenesis AI <developer@ideogenesis.ai>` is
added.

### Documentation

- `docs/api/decomposition/svd.md` states the `[0, 1)` range and the
  `‖T − T_trunc‖²/‖T‖²` definition, and adds a note on the irrep-dimension
  factor for generic symmetry groups
- `docs/examples/operations/decomposition-examples.md` explains that the
  weight is relative and squared, with a worked interpretation of `1e-8` as a
  relative 2-norm error of `1e-4`
- The `svd` docstring gains a Notes paragraph giving the formula and the role
  of `d_q`
- The documentation hero image is refreshed

### Test Suite (1635 tests)

- **1625 tests pass**, 10 skipped (CUDA-only tests on a CUDA-less CI runner)
- 5 existing `info` tests in `tests/operations/test_factorize.py` are updated
  to assert the relative squared weight against the full and truncated
  `S_dict` spectra
- 3 new tests in `tests/operations/test_factorize.py`: bounded range
  `[0, 1)`, agreement with `1 − ‖T_trunc‖²/‖T‖²` from a reconstructed
  `U · S · Vh`, and the SU(2) multiplicity weighting reproducing
  `T.norm()**2` and the reconstruction norm loss

### Statistics

- **8 commits** since v0.4.0
- **6 files changed**: 111 insertions, 26 deletions
- Source module touched: `src/nicole/decomp.py`
- Test module touched: `tests/operations/test_factorize.py`
- Documentation touched: `docs/api/decomposition/svd.md`,
  `docs/examples/operations/decomposition-examples.md`,
  `docs/images/hero.png`
- Metadata touched: `pyproject.toml`

### Compatibility

**Breaking Changes:** The numerical meaning of `info["discarded_weight"]`
returned by `svd(..., requires_info=True)` has changed; absolute thresholds
calibrated to the old sum-of-singular-values definition must be recalibrated
to the relative squared scale in `[0, 1)`. The `svd` signature, return tuple,
`info` keys, and all truncation behavior are unchanged, and `U`, `S_dict`,
and `Vh` are bit-for-bit identical to v0.4.0. Calls without
`requires_info=True` are unaffected.

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5, Yuzuha ≥ 0.1.5

---

## [0.4.0] - 2026-07-15

**Entering Beta Stage**

Promotes Nicole from Alpha to Beta: the public API is now considered stable,
and future changes will follow the compatibility expectations of a
Beta-stage project. Alongside this milestone, `contract()` gains a
charge-indexed block-pairing scheme that cuts pairing cost from
`O(N_A · N_B)` to `O(N_A + N_B + M)`, and two minor fixes address a
complex-weight display bug and an insecure third-party script in the
documentation site. No public API is changed.

### Entering Beta Stage

Nicole's `Development Status` classifier moves from `3 - Alpha` to
`4 - Beta`, reflecting the maturity of the public API surface after seven
Alpha releases (v0.3.0-v0.3.7) covering SU(2) support, device propagation,
and index maneuvering, and current test coverage of over 1600 tests.

### Enhancements

#### Charge-indexed Block Pairing in `contract()`

The compatibility condition for a block pair always reduces to
`qb == group.dual(qa)` per contracted axis, for both Abelian groups (unique
group inverse) and non-Abelian groups (Schur orthogonality). `contract()` now
indexes `B.data` once into a signature-keyed dictionary and looks up each
`A.data` block's required partner signature directly, instead of scanning all
of `B.data` for every block in `A`. This turns block-pair discovery into
`O(N_A + N_B + M)`, where `M` is the number of actually compatible pairs. The
per-pair shape check is retained as a defensive guard. `_dir_weight` is
simplified to return only the orientation-adjusted charge.

### Minor Fixes

#### Complex-weight Sign Indicator

`tensor_summary` no longer raises `TypeError` when displaying an SU(2)
intertwiner weight that is complex-valued; complex weights are now shown with
a dedicated `{✕}` suffix instead of being compared for sign.

#### Insecure Polyfill Script Removed from Documentation Site

The `polyfill.io` script referenced in `mkdocs.yml` has been removed, since
the domain has changed ownership and been used to serve malicious code.
MathJax rendering is unaffected.

### Test Suite (1632 tests)

- **1622 tests pass**, 10 skipped (CUDA-only tests on a CUDA-less CI runner)
- 7 new tests in `tests/operations/test_contract.py` covering many-sector
  contraction for `U1Group`, `ProductGroup`, and SU(2) against brute-force
  manual references, multi-axis contraction, the zero-contracted-axes
  outer-product case, and a sparse many-block case

### Statistics

- **6 commits** since v0.3.7
- **5 files changed**: 240 insertions, 38 deletions
- Source modules touched: `src/nicole/contract.py`, `src/nicole/display.py`
- Test module touched: `tests/operations/test_contract.py`
- Documentation touched: `mkdocs.yml`

### Compatibility

**Breaking Changes:** None — all previously valid calls continue to work.

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5, Yuzuha ≥ 0.1.5

---

## [0.3.7] - 2026-05-17

**Squeeze Method for Tensors**

Adds `Tensor.squeeze(position)` as the exact inverse of `insert_index`,
removing a trivial index (neutral charge, dimension 1) from the tensor
in-place. All previously valid calls continue to work unchanged.

### New Features

#### `Tensor.squeeze`

`Tensor.squeeze(position)` removes the trivial index at `position`, squeezes
the singleton axis from all data blocks, and rebuilds the block-key mapping
with the neutral charge dropped. The method raises `ValueError` if the index
is not trivial, the position is out of range, or the result would leave exactly
one index.

#### `Bridge.remove_edge`

Internal counterpart that backs `Tensor.squeeze` for SU(2) tensors.
`Bridge.remove_edge(position)` applies the R-symbol to slide the
spin-0 edge to position 0, then drops it from the `CGSpec`; the
outer-multiplicity dimension is preserved exactly. Raises `ValueError` if the
edge at `position` is not spin-0.

### Test Suite (1625 tests)

- **1615 tests pass**, 10 skipped (accelerator-only tests on CPU-only CI)
- 22 new tests in `tests/operations/test_maneuver.py` covering Abelian and
  SU(2) groups, error paths, and weight roundtrips

### Statistics

- **6 commits** since v0.3.6
- **4 files changed**: 566 insertions, 7 deletions
- Source modules touched: `src/nicole/tensor.py`, `src/nicole/symmetry/delegate.py`
- Test module touched: `tests/operations/test_maneuver.py`

### Compatibility

**Breaking Changes:** None — all previously valid calls continue to work.

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5, Yuzuha ≥ 0.1.5

---

## [0.3.6] - 2026-04-30

**API Versioning and Hot-path Optimization**

Exposes the package version as `nicole.__version__` and removes redundant charge
validation calls from hot paths in all symmetry group classes, together with a
neutral-element cache in `ProductGroup`. All previously valid calls continue to
work unchanged.

### New Features

#### `nicole.__version__`

`__version__` is now a public attribute of the `nicole` package, populated at
import time via `importlib.metadata.version("nicole")`. Users can check the running
version with `import nicole; nicole.__version__`.

### Enhancements

#### Symmetry Group Hot-path Cleanup

Redundant `validate_charge` guard calls have been removed from the internal paths of
`U1Group.fuse_unique`, `Z2Group.fuse_unique`, `SU2Group.dual`, `SU2Group.irrep_dim`,
`SU2Group.fuse_channels`, and several `ProductGroup` methods. Validation still runs at
tensor construction time and through the public `validate_charge` method; removing the
extra per-call guards eliminates repeated type and range checks on charges that are
already known to be valid at the call site.

`U1Group.fuse_unique` and `Z2Group.fuse_unique` are further simplified to use built-in
`sum` and bitwise XOR, respectively. `ProductGroup.equal` is simplified to `a == b`,
delegating to built-in tuple equality.

#### `ProductGroup` Neutral-element Cache

`ProductGroup.__init__` now stores the neutral element as a private `_neutral` tuple at
construction time. The `neutral` property returns the cached value directly, avoiding a
fresh generator expression over all component groups on every call.

### Test Suite (1603 tests)

- **1593 tests pass**, 10 skipped (accelerator-only tests on CPU-only CI)
- No new tests added in this release

### Statistics

- **7 commits** since v0.3.5
- **4 files changed**: 10 insertions, 29 deletions
- Source modules touched: `src/nicole/__init__.py`, `src/nicole/symmetry/abelian.py`,
  `src/nicole/symmetry/product.py`, `src/nicole/symmetry/unitary.py`

### Compatibility

**Breaking Changes:** None — all previously valid calls continue to work. The new
`__version__` attribute does not conflict with any existing public name.

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5, Yuzuha ≥ 0.1.5

---

## [0.3.5] - 2026-04-26

**Arithmetic Completions and SVD Diagnostics**

Rounds out the Tensor arithmetic surface with equality operators (`==`), `allclose` for
numerical near-equality, unary negation (`-tensor`), and scalar division (`tensor /
scalar`). Adds an optional `info` dict to `svd` for monitoring truncation loss
(`"discarded_weight"`). All previously valid calls continue to work unchanged.

### New Features

#### Equality — `Tensor.__eq__` and `Bridge.__eq__`

`Tensor` and `Bridge` now implement the Python equality operator `==`. `Tensor.__eq__`
checks index count, full index structure, block key sets, exact element-wise block data
(`torch.equal`), and, for non-Abelian tensors, exact intertwiner equality via
`Bridge.__eq__`.

#### `allclose` — Numerical Near-Equality

A new `allclose(A, B, rtol=1e-5, atol=1e-8)` function tests numerical equality within
floating-point tolerances. For SU(2) tensors, the physical tensor `R @ W` is compared
block-by-block, making the check **gauge-invariant**: tensors that represent the same
physical content but differ in their internal `(R, W)` factorization compare as equal.

#### Unary Negation and Scalar Division

`Tensor.__neg__` (`-T`) and `Tensor.__truediv__` (`T / scalar`) round out the arithmetic
operators. Both are implemented through the existing `__mul__` path and therefore support
autograd and all device / dtype combinations.

#### SVD `requires_info` — Truncation Loss Monitoring

`svd` accepts a new keyword argument `requires_info: bool = False`. When `True`, it
returns a 4-tuple whose last element is an `info` dict; `info["discarded_weight"]` records
the sum of all singular values truncated away across all charge sectors (zero when no
truncation is applied). The default 3-tuple return is unchanged.

### Documentation

- **`allclose` API page**: New reference page `docs/api/arithmetic/allclose.md` with Notes
  on the SU(2) gauge-invariance guarantee and cross-links to `Tensor.__eq__`
- **SVD page updated**: Documents the `requires_info` parameter and the `"discarded_weight"`
  key in the returned `info` dict
- **Decomposition examples**: Extended to demonstrate monitoring of truncation loss via
  `requires_info=True`

### Test Suite (1603 tests)

- **1593 tests pass**, 10 skipped (accelerator-only tests on CPU-only CI)
- 63 new tests covering `Tensor.__eq__`, `Bridge.__eq__`, `allclose`, `__neg__`,
  `__truediv__`, SVD `info` dict, and `index_summary` for all four symmetry groups

### Statistics

- **43 commits** since v0.3.4
- **32 files changed**: 1,028 insertions, 105 deletions
- Source modules touched: `src/nicole/tensor.py`, `src/nicole/maneuver.py`,
  `src/nicole/decomp.py`, `src/nicole/symmetry/delegate.py`, `src/nicole/__init__.py`

### Compatibility

**Breaking Changes:** None — all previously valid calls continue to work. The new `==`
operator performs value-based comparison rather than identity comparison; any code that
relied on identity-based `==` returning `True` will now receive the correct value-based
result.

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5, Yuzuha ≥ 0.1.5

---

## [0.3.4] - 2026-04-24

**SVD Isometry for SU(2) Tensors**

Fixes a bug where `Vh` (and `V` in LV mode) returned by `decomp` and `svd` was not a
physical isometry for higher-order SU(2) tensors. The fix is transparent: all existing
calls produce the same physical tensor up to a change of basis in the bond dimension;
the isometry guarantee now holds universally.

### Bug Fixes

#### SVD — `Vh` Isometry for SU(2)

For SU(2) tensors, the isometry condition `Vh @ Vh† = I` requires the intertwiner weight
matrix `W` to satisfy `W W^T = irrep_dim(q) · I`. Prior operations (contractions,
`regularize()`, etc.) may leave `W` in any state — row-normalized but not row-orthogonal,
or with non-canonical scaling — so this condition was not generally guaranteed.

The fix introduces an internal SVD-based canonicalization step that transforms `W` to a
scaled unitary form (`W_new = √irrep_dim · Vhᵀ`) before the tensor SVD, while absorbing
the change into the reduced data so the physical tensor is invariant. Gradient flow
through `torch.autograd` is preserved: the canonicalization is a differentiable linear
map from the original data blocks.

The bug was latent because no existing test verified `Vh @ Vh† = I` via explicit
contraction; reconstruction tests (`T ≈ U @ S @ Vh`) pass regardless of the weight basis.

**Affected functions:** `svd` (low-level), `decomp` in SVD, UR, and LV modes.

### Test Suite (1540 tests)

- **1530 tests pass**, 10 skipped (accelerator-only tests on CPU-only CI)
- Five new tests in `tests/operations/test_factorize.py` verifying `Vh @ Vh† = I` via
  `contract(Vh, Vh.conj())` for 2nd- through 6th-order SU(2) tensors

### Statistics

- **8 commits** since v0.3.3
- **8 files changed**: 135 insertions, 25 deletions
- Source modules touched: `src/nicole/decomp.py`, `src/nicole/blocks.py`, `src/nicole/tensor.py`
- Test module touched: `tests/operations/test_factorize.py`

### Compatibility

**Breaking Changes:** None — all previously valid calls continue to work. The output
tensors are physically identical; only the internal intertwiner representation changes.

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5, Yuzuha ≥ 0.1.5

---

## [0.3.3] - 2026-04-21

**Benchmark Modernization and oplus Extension**

Modernizes the benchmark suite to use `einsum` and the chainable method API introduced in v0.3.2, replacing multi-step functional contraction chains with concise subscript notation. Also extends `oplus` to accept tensors whose non-merged axes carry partially overlapping charge sectors: only sectors shared by both tensors must agree in dimension; sectors exclusive to one tensor are included in the output via sector union.

### Enhancements

#### Benchmark Modernization

The five benchmark modules (`bench/network.py`, `bench/conductor.py`, `bench/fermionic.py`, `bench/bosonic.py`, `bench/system.py`) are refactored to use `einsum` for contractions and the chainable method API (`tensor.permute(...)`, `tensor.conj().transpose()`) in place of functional-style chains, and functional-form imports are removed from module headers.

#### `oplus` — Relaxed Non-Merged Axis Constraint

Previously, non-merged axes required both tensors to carry identical charge sector sets; any mismatch raised a `ValueError`. The constraint is now relaxed:

- Charge sectors present in **both** tensors must have the **same dimension** (unchanged).
- Charge sectors present in **only one** tensor are accepted and included in the output index via sector union.

Block data for exclusive sectors is taken from whichever tensor owns the sector; positions from the other tensor remain zero.

### Test Suite (1536 tests)

- **1526 tests pass**, 10 skipped (accelerator-only tests on CPU-only CI)
- Six new tests in `tests/operations/test_oplus.py` covering disjoint sector sets, dimension-mismatch errors, exclusive sectors in A, exclusive sectors in B, partial overlap, and numerical block-value preservation

### Documentation

- **`oplus` API page**: Description and Notes updated to describe the sector-union semantics for non-merged axes

### Statistics

- **13 commits** since v0.3.2
- **8 files changed**: 426 insertions, 209 deletions
- Source module touched: `src/nicole/maneuver.py`
- Bench modules modernized: `bench/network.py`, `bench/conductor.py`, `bench/fermionic.py`, `bench/bosonic.py`, `bench/system.py`

### Compatibility

**Breaking Changes:** None — the `oplus` change relaxes a precondition; all previously valid calls continue to work unchanged.

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5, Yuzuha ≥ 0.1.5

---

## [0.3.2] - 2026-04-07

**Einstein Summation and Tensor Serialization**

Version 0.3.2 introduces two significant new capabilities: `einsum` brings Einstein summation notation to symmetry-aware tensors, and `serialize`/`deserialize` enable portable, `torch.save`-compatible persistence of Tensor instances including their SU(2) intertwiner weights. The release also cleans up several API inconsistencies — most notably the simplification of `transpose`, the standardization of block-identifier terminology, the refactoring of compression logic into `BlockSchema.block_compress`, and the removal of the now-redundant `Tensor.compress`.

### New Features

#### `einsum` — Einstein Summation Notation

A new `einsum(equation, *tensors)` function parses a subscript equation string and dispatches to `contract`, `trace`, and `permute` to carry out the requested operation.

Three equation forms are supported:

- **Permutation** — single input tensor with a reordered output subscript, e.g. `'ij->ji'`
- **Trace** — single input tensor with one repeated subscript letter, e.g. `'ii->'`; surviving axes are permuted as needed
- **Sequential contraction** — two or more tensors contracted left-to-right, e.g. `'ij,jk->ik'`; tensors are contracted pairwise in order (no contraction-order optimization)

`einsum` supports both Abelian and SU(2) symmetry groups and is exposed as a top-level public API function.

#### `serialize` / `deserialize` — Tensor Persistence

A new `serialize.py` module provides `serialize(tensor)` and `deserialize(payload, device=None)` for lossless round-trip conversion of Tensor instances to and from plain Python dicts.

The serialized payload:

- Uses only Python primitives (`str`, `int`, `tuple`, `dict`, `None`) and `torch.Tensor` values
- Is directly compatible with `torch.save` / `torch.load(..., weights_only=True)`
- Encodes the full block-sparse data structure, index metadata (direction, symmetry group, sectors), and SU(2) intertwiner weights
- Carries a `"version"` key for forward-compatibility

`Bridge` serialization is also supported internally. Both `serialize` and `deserialize` are exposed as top-level public API functions.

#### `BlockSchema.block_compress` — Automatic Component Compression

A new static method `BlockSchema.block_compress(data, bridge, cutoff=1e-14)` removes linearly dependent components from a single non-Abelian tensor block via thin SVD on the Bridge weight matrix. Singular vectors whose singular values fall below `cutoff` are discarded; the retained factors are absorbed back into the reduced data so that the physical block `R @ W` is exactly preserved.

`block_compress` is now called automatically by:

- `Tensor.regularize` — after the normalization pass (cutoff forwarded via a new `cutoff` kwarg)
- `Tensor.__add__` and `Tensor.__sub__` — per block after `block_add`, to reclaim rank deficiencies that arise when operands carry identical or collinear components
- `oplus` — same treatment as addition and subtraction
- `contract` and `trace` — via the now unconditional `regularize()` call that replaces the previous conditional `compress()`

### API Changes

- **`transpose` simplified**: `transpose` no longer accepts a positional `*order` argument; it now unconditionally reverses all tensor axes. Callers that previously passed an explicit axis ordering should use `permute` instead. Applies to both `maneuver.transpose(tensor)` and `Tensor.transpose(in_place=False)`.
- **`Tensor.compress` removed**: `Tensor.compress()` has been removed from the public API. Its logic now lives in `BlockSchema.block_compress` and is invoked automatically through `regularize`. Callers should use `Tensor.regularize()` instead, which now covers both normalization and compression.
- **`block_ids` terminology**: Block-identifier parameter names standardized across the display layer — `tensor_summary`: `block_numbers` renamed to `block_ids`; `Tensor.show`: `block_indices` renamed to `block_ids`.

### Documentation

#### New API Pages

- **`einsum`**: Full reference with equation syntax, supported forms, and worked examples for Abelian and SU(2) tensors
- **`serialize`**: Reference documentation with the full serialized dict schema and `torch.save` / `torch.load` usage examples
- **`deserialize`**: Reference documentation including the `device` argument and version-error behavior

#### New and Extended Examples

- **Serialization examples**: New advanced examples page demonstrating round-trip persistence with `torch.save` and `torch.load`
- **Contraction examples**: Extended with `einsum` equation examples covering permutation, trace, and multi-tensor contractions
- **Examples index**: New entries for Autograd, GPU Acceleration, and Serialization

#### Other Updates

- **`transpose` documentation**: Updated to reflect the removed `order` argument and the new always-reverse semantics
- **`identity` documentation**: Corrected namespace reference and removed outdated notes
- **Display documentation**: Enhanced with additional details on Nicole's tensor summary format
- **SU(2) Protocol page**: Added a references section

### Test Suite (1521 tests)

- **1521 tests pass**, 10 skipped (accelerator-only tests on CPU-only CI)
- New test module: `tests/operations/test_einsum.py` (39 tests) covering permutation, trace, and sequential contraction for Abelian and SU(2) tensors, including higher-order multi-tensor equations
- Serialization tests added to `tests/support/test_helpers.py` (11 new tests): round-trip for U(1), Z2, product-Abelian, SU(2), and product-SU(2) tensors; complex dtype; scalar tensors; `torch.save` / `torch.load` integration; `device` forwarding; unknown-version error
- Bridge serialization tests added to `tests/symmetry/test_delegate.py` (7 new tests)
- Outer product consistency tests added to `tests/integration/test_consistency.py` (8 new tests) for U(1) and SU(2) groups
- `tests/operations/test_maneuver.py`: transpose tests rewritten to reflect the simplified signature
- `tests/primary/test_blocks.py`: five new tests for `block_compress` covering single-component no-op, independent rows unchanged, dependent rows reduced, cutoff sensitivity, and input immutability
- `tests/support/test_helpers.py`: four new tests for the compression aspect of `Tensor.regularize`; existing tests updated to use physical-tensor comparison where SVD sign ambiguity would break strict weight equality
- `tests/operations/test_arithmetic.py` and `test_oplus.py`: assertions updated to compare physical content `R @ W` rather than raw component counts; oplus weight tests upgraded to 4-index spin-1 tensors where component count assertions remain meaningful

### Statistics

- **65 commits** since v0.3.1
- **46 files changed**: 3,187 insertions, 705 deletions
- New source modules: `src/nicole/einsum.py`, `src/nicole/serialize.py`
- Source modules touched: `tensor.py`, `blocks.py`, `contract.py`, `display.py`, `maneuver.py`, `symmetry/delegate.py`, `__init__.py`
- New test module: `tests/operations/test_einsum.py`

### Compatibility

**Breaking Changes:**

- `transpose(tensor, *order)` / `Tensor.transpose(*order, in_place)` — the `order` argument is removed; use `permute` for custom axis orderings
- `tensor_summary(..., block_numbers=...)` → `tensor_summary(..., block_ids=...)`
- `Tensor.show(block_indices=...)` → `Tensor.show(block_ids=...)`
- `Tensor.compress()` — removed; use `Tensor.regularize()` instead

All other changes are backward compatible with v0.3.1.

**Requirements:** Python ≥ 3.11, PyTorch ≥ 2.5, Yuzuha ≥ 0.1.5

---

## [0.3.1] - 2026-03-31

**Documentation and GPU Enhancements**

Patch release delivering comprehensive documentation for the SU(2) features introduced in v0.3.0, new Getting Started content, and end-to-end GPU device propagation across all Abelian and SU(2) tensor operations.

### Documentation

#### New Getting Started Pages

- **Landing page** with hero section for the documentation site
- **"Why Nicole?"** page comparing Nicole against TensorKit, ITensor, and QSpace; includes a "Why Python over Julia?" section on the PyTorch ecosystem and AI coding-agent compatibility
- **"Terminology"** page defining Axis / Index / Edge, Sector / Block, and reverse / flip / invert / fuse / combine / merge

#### New SU(2) API Reference Pages

- `SU2Group` — full reference including Wigner-Eckart and R-W-C decomposition details
- `Bridge` — complete reference for intertwiner manipulation methods
- `capcup` — bond inversion documentation with warnings on the distinction from `Tensor.invert()`
- `filter_blocks` — replaces the old `subsector` page
- `ProductGroup` — extended with non-Abelian examples for `fuse_channels` and `irrep_dim`
- `Tensor` members extended: `normalize_sectors`, `compress`, `regularize`
- Symmetry overview split into Abelian and non-Abelian subsections
- `load_space` examples extended with U(1)×SU(2) and Z2×SU(2) walkthroughs and state-convention admonitions

#### Accuracy and Terminology Fixes (25+ pages)

- "n-leg tensor" → "nth-order tensor"; "tensor leg" → "tensor index / tensor axis"
- "matrix elements" → "tensor elements" in non-second-order contexts
- `fuse()` → `fuse_unique()` across all Abelian examples and API pages
- Manipulation examples rewritten to demonstrate the chainable method-based API (`T.conj()`, `T.permute()`, `T.transpose()`)

### GPU Device Propagation

Explicit `device=` arguments are now forwarded through every layer of the computation graph, so no intermediate tensor silently falls back to CPU:

- **`Bridge` and CG symbols**: `Bridge.from_block`, `compute_xsymbol`, `compute_rsymbol`, and `Bridge.permute` all propagate device and dtype
- **`identity`, `isometry`, `isometry_n`**: Accept and forward a `device` keyword argument
- **`oplus`, `diag`, `merge_axes`**: Forward device to all internal tensor allocations
- **`svd`, `qr`, `eig`, `decomp`**: Forward `device=T.device` to `Bridge.from_block`
- **`trace`**: Forwards `device=T.device` to `torch.full`
- **`Tensor.zeros`, `Tensor.random`, `regularize`**: Device forwarded to `Bridge.from_block` and scalar allocations
- **`load_space`**: New `_get_device(option)` helper; all 8 operator construction functions call `.to(device)` on output tensors
- **`BlockSchema`**: Collinearity check pins intermediate tensors to the correct device
- **31 new integration tests** in `tests/integration/test_propagation.py` covering all operations and all 10 `load_space` presets for both Abelian and SU(2) groups; 27 pass unconditionally, 4 skipped without MPS

### API Changes

- **`filter_blocks`**: `subsector` renamed to `filter_blocks` in `maneuver.py` and removed from public exports; update call sites accordingly
- **`Tensor.normalize_sectors()`**: New public method to prune unused sectors from tensor indices; `__str__` and `print` now use pruned indices for cleaner summaries
- `load_space` fermionic operators migrated from internal `_prune_unused_sectors` to `normalize_sectors`

### Display Improvements

- SU(2) tensor blocks with a single-value weight matrix now display a sign indicator (`+`/`-`) in the block summary for quick inspection of Wigner-Eckart reduced matrix elements

### Code Quality

- `Tensor.to()`, `Tensor.cpu()`, `Tensor.cuda()`, and `Tensor._align_for_binary()` now use concrete `Tensor` return type annotations instead of forward-reference strings

---

## [0.3.0] - 2026-02-15

**SU(2) Non-Abelian Symmetry Release**

Major release introducing full SU(2) non-Abelian symmetry support through an intertwiner-based reduced tensor algebra, backed by the [yuzuha](https://github.com/Ideogenesis-AI/yuzuha) Clebsch–Gordan engine.

### New: SU(2) Symmetry Group

#### `SU2Group`
- New `SU2Group` class in `nicole.symmetry` (and re-exported at top level)
- Charges are non-negative integers using the **2j convention**: `0, 1, 2, 3, ...` for spins `0, 1/2, 1, 3/2, ...`
- `irrep_dim(2j)` returns `2j + 1` (dimension of the spin-j multiplet)
- `fuse_channels(*two_js)` returns all achievable total spin channels via the triangular inequality
- All representations are self-dual: `dual(2j) = 2j`
- `is_abelian` property: `False` for `SU2Group`

#### `ProductGroup` extended
- `ProductGroup` now accepts `SU2Group` as the **last** component, e.g. `ProductGroup([U1Group(), SU2Group()])`
- `is_abelian` returns `False` for any `ProductGroup` containing `SU2Group`
- Tuple charges: `(n, 2j)` for U(1) × SU(2); `(p, 2j)` for Z(2) × SU(2)

### New: Intertwiner Engine

#### `Bridge` class (yuzuha integration)
- `Bridge` in `nicole.symmetry.delegate` stores Clebsch–Gordan tensors (intertwiners) for each data block in an SU(2) tensor
- Handles outer-multiplicity dimensions, Frobenius–Schur phases, and direction conventions
- `Bridge.conj()`, `Bridge.clone()`, `Bridge.to(device)`, `Bridge.insert_edge()`, `Bridge.invert_edges()`

#### `Tensor.intw` field
- Non-Abelian tensors carry a per-block intertwiner dictionary `{BlockKey: Bridge}`
- Intertwiners are automatically managed by all operations; users rarely need to access them directly

#### `capcup` function (new top-level export)
- `capcup(A, axis_a, B, axis_b)` inverts a bond direction between two tensors, inserting Frobenius–Schur phase corrections required for SU(2)

### SU(2) Support in All Operations

All existing operations now handle SU(2) and SU(2)-containing `ProductGroup` transparently:

| Operation | SU(2) behaviour |
|-----------|----------------|
| `contract` | Uses X/R symbols for intertwiner algebra |
| `trace` | Enforces SU(2) selection rules for vanishing contributions |
| `identity` | CG-weighted 2-index delta with Bridge intertwiners |
| `isometry`, `isometry_n` | Fusion isometries with multi-channel Bridge |
| `conj` | Flips intertwiner edge directions via `Bridge.conj()` |
| `permute`, `transpose` | Updates intertwiners with R-symbol corrections |
| `merge_axes` | Non-Abelian axis fusion via CG structure |
| `svd`, `qr`, `eig`, `decomp` | Intertwiner-aware factorizations; OM trailing dimension |
| `inv` | Preserves intertwiner field through block inversion |
| `oplus`, `diag` | Non-Abelian direct sum and diagonal construction |
| `filter_blocks` | Clones intertwiner weights for extracted blocks |

### New Tensor Methods

- **`Tensor.regularize()`**: Canonicalizes intertwiner weights to a standard form (identity-like bridges)
- **`Tensor.compress()`**: Removes redundant components from SU(2) tensor blocks, reducing outer multiplicity
- **`Tensor.trim_zero_blocks(epsilon=...)`**: Removes near-zero blocks; works for both Abelian and SU(2) tensors
- **`Tensor.normalize_sectors()`**: Canonicalizes sector ordering across Abelian and non-Abelian tensors

### `Index.num_states`

- New `Index.num_states` property returns the total number of physical states, accounting for irrep dimensions: `sum(irrep_dim(q) × dim for each sector)`
- For Abelian indices, `num_states == dim`; for SU(2) indices, `num_states > dim` whenever spin > 0

### `load_space` SU(2) Presets

New symmetry options for `load_space`:

| `preset` | `preserv` | Operators |
|----------|-----------|-----------|
| `"Spin"` | `"SU2"` | `S`, `vac` — rank-1 spherical tensor (reduced tensor element) |
| `"Band"` | `"U1,SU2"` | `F`, `Z`, `S`, `vac` — fermionic annihilation + spin tensor |
| `"Band"` | `"Z2,SU2"` | `F`, `Z`, `S`, `vac` — same with Z2 parity instead of U1 |

### API Changes

- **`permute` default changed**: `in_place` parameter now defaults to `False` (functional style); pass `in_place=True` for in-place behaviour
- **`eig` new parameter**: `is_hermitian` flag (default `False`); set to `True` to use the Hermitian eigensolver for improved numerical stability
- **`is_abelian` property**: Added to all symmetry group classes (`U1Group`, `Z2Group`, `SU2Group`, `ProductGroup`)
- **`irrep_dim` method**: Added to all symmetry group classes; returns 1 for Abelian groups, `2j+1` for SU(2)

### Statistics

- 150+ commits across the `feature/su2-group` and related branches
- SU(2) test coverage added in `test_su2_*` modules, integration tests for Heisenberg, Hubbard, and band models
- All existing Abelian tests continue to pass unchanged

---

## [0.2.1] - 2026-02-08

**QR Decomposition and Documentation Enhancement Release**

Release version 0.2.1 of Nicole, introducing QR decomposition for orthogonal tensor factorization, API improvements for more flexible tensor operations, and comprehensive documentation enhancements covering the PyTorch backend transition.

### QR Decomposition

#### Core Functionality
- Added `qr()` function in `decomp` module for symmetry-preserving QR decomposition
- Separates tensors into orthogonal (Q) and upper triangular (R) components
- Block-wise decomposition preserving symmetry structure
- No truncation applied, useful for canonical forms without compression

#### Integration with decomp()
- New **"QR"** mode in `decomp()` function alongside SVD, UR, and LV modes
- Consistent API with existing decomposition modes
- Custom bond index tags and flow direction control via `itag` and `flow` parameters
- Full support for axis specification (integer positions or string itags)

#### Testing
- Comprehensive test coverage in `test_factorize.py` (new)
- Tests for standard 2-index and multi-index tensors
- Validation of orthogonality (Q†Q = I) and reconstruction accuracy
- Stress tests for high-order tensors with complex symmetry structures
- Refactored test organization: `test_decomp.py` for high-level API, `test_factorize.py` for low-level functions

### API Enhancements

#### oplus Function Improvements
- Enhanced `oplus()` to accept single integer or string for `axes` parameter
- Previously required sequences: now `axes=0` works alongside `axes=[0]`
- Single string itag support: `axes='i'` alongside `axes=['i']`
- Improved ergonomics for common single-axis direct sum operations
- Added validation and error messages for non-existent itags

#### Operator Labeling
- Added `label="Operator"` parameter to all operator tensors in `load_space()`
- Operators created for spin systems, fermions, and band structures now properly labeled
- Improved tensor identification and debugging capabilities
- Enhances clarity in tensor network diagrams and summaries

#### Display Improvements
- Refined tensor summary output formatting for consistent alignment
- Enhanced readability of charge and value representations
- Improved spacing and comma placement in info lines

### Documentation Infrastructure

#### Comprehensive PyTorch Transition Documentation
- Updated all code examples from NumPy to PyTorch syntax
- Added GPU acceleration guide with CUDA and MPS (Apple Silicon) support
- Added autograd documentation for gradient tracking in tensor networks
- Updated installation guide with PyTorch dependency requirements
- Revised API reference to reflect device management and autograd features

#### QR Decomposition Documentation
- Complete API reference page for `qr()` function with examples
- Updated `decomp()` documentation to include QR mode
- Added QR section to decomposition examples with working code
- Cross-references between SVD, QR, and eigenvalue decomposition docs
- Usage patterns for orthogonal factorization without truncation

#### MkDocs Hooks for Enhanced Rendering
- Implemented custom post-processing hook for bullet list conversion
- Automatically converts markdown bullets to proper HTML `<ul>/<li>` tags in tables
- Handles multi-line bullet items with continuation line detection
- Supports inline HTML tags (code, emphasis, links) within bullet lists
- Debug logging mode (`NICOLE_HOOKS_DEBUG=1`) for troubleshooting
- Logs stored in `.logging/hooks.log` with detailed transformation tracking

#### Documentation Quality Improvements
- Fixed bullet list rendering in parameter tables across API docs
- Enhanced navigation structure with clear decomposition method organization
- Added "linalg" labels for low-level functions (svd, qr, eig)
- Improved cross-referencing between related functions
- Updated performance recommendations for CPU vs GPU usage in tensor networks

### Code Quality and Maintenance

#### Test Organization
- Refactored decomposition tests into focused modules:
    - `test_decomp.py`: High-level `decomp()` API tests
    - `test_factorize.py`: Low-level SVD, QR, EIG function tests
- Enhanced test clarity with descriptive names and documentation
- Renamed "flip" tests to "invert" for consistency with API changes

#### Project Hygiene
- Cleaned up `.gitignore` for better project management
- Added `.logging/` directory to gitignore for Nicole logging
- Improved code formatting consistency in tensor summary outputs

### Statistics and Scope

#### Code Changes
- 27 commits focused on QR decomposition, API enhancements, and documentation
- New function: `qr()` in `decomp.py` (~200 lines)
- Enhanced: `decomp()` with QR mode support
- Enhanced: `oplus()` with flexible axis specification
- New test file: `test_factorize.py` with comprehensive factorization tests

#### Documentation Expansion
- 3 new documentation pages: `qr.md`, `eig.md`, hooks implementation
- Updated 15+ existing documentation pages for PyTorch transition
- Added 2 comprehensive guides: GPU acceleration and autograd
- Enhanced API index with clearer categorization

#### Test Coverage
- Added 10+ new tests for QR decomposition
- Enhanced 5+ tests for oplus functionality
- Maintained 100% pass rate across CPU, CUDA, and MPS devices
- Stress tests validate correctness for high-order tensors

### Rationale

Version 0.2.1 completes the tensor decomposition toolkit with QR factorization, providing researchers with orthogonal decomposition capabilities essential for canonical forms in tensor network algorithms. The flexible axis specification in `oplus()` improves code ergonomics for direct sum operations common in symmetry-adapted basis constructions. The comprehensive documentation updates ensure users can effectively leverage the new PyTorch backend, GPU acceleration, and autograd features introduced in v0.2.0.

The MkDocs hooks enhancement addresses a long-standing rendering issue with bullet lists in parameter tables, ensuring professional-quality documentation that properly displays multi-line parameter descriptions with inline code formatting.

**Breaking Changes**: None - fully backward compatible with v0.2.0 API.

**Target Users**: Researchers in quantum many-body physics and tensor network methods requiring orthogonal decompositions, improved API ergonomics, and comprehensive documentation for PyTorch-based workflows.

---

## [0.2.0] - 2026-02-06

**PyTorch Backend Migration with Autograd and Device Management**

Release version 0.2 of Nicole, introducing a major backend migration from NumPy to PyTorch, enabling automatic differentiation, GPU acceleration, and enhanced device management for tensor network computations with Abelian symmetries.

### Backend Migration - NumPy to PyTorch

#### Core Infrastructure Changes
- Complete migration from NumPy to PyTorch as the tensor backend
- All tensor operations now leverage PyTorch's optimized kernels
- Backward compatibility maintained for existing user code
- Updated dependencies: `torch>=2.5` replaces `numpy>=2.0` as primary backend
- Preserved block-sparse semantics with PyTorch tensors

### Autograd Support

#### Gradient Tracking
- Added `requires_grad` property for gradient computation control
- Automatic differentiation through all tensor operations
- `Tensor.backward()` method for scalar tensors (0D)
- Full computational graph support for optimization workflows
- Element-wise operations (add, sub, mul) preserve gradient flow
- Contraction and decomposition operations support autograd

#### Gradient Management
- `requires_grad` parameter in constructors (`zeros`, `random`, `from_scalar`)
- Setter for `requires_grad` to enable/disable gradient tracking
- Integration with PyTorch's autograd engine
- Access to gradients via underlying `torch.Tensor` blocks
- Default: gradients disabled (`torch.set_grad_enabled(False)`) for performance

### Device Management

#### Multi-Device Support
- **CPU**: Full dtype support (`float32`, `float64`, `complex64`, `complex128`)
- **CUDA (NVIDIA)**: Full dtype support with optimal GPU performance
- **MPS (Apple Silicon)**: `float32`/`complex64` with automatic dtype normalization

#### Device Operations
- `Tensor.device` property for querying tensor placement
- `Tensor.to(device)` method for device transfer
- `Tensor.cpu()` convenience method
- `Tensor.cuda()` convenience method
- `device` parameter in constructors (`zeros`, `random`, `from_scalar`)
- Automatic device consistency validation in operations

#### MPS Dtype Normalization
- `normalize_dtype_for_device()` utility function in typing module
- Automatic `float64` → `float32` conversion on MPS
- Automatic `complex128` → `complex64` conversion on MPS
- Transparent handling in constructors and `.to()` method
- Comprehensive test coverage for MPS compatibility

### Testing Infrastructure

#### Comprehensive Test Coverage
- **708 tests** covering all functionality (up from 662 in v0.1)
- New test modules: `test_autograd.py`, `test_device.py`
- MPS dtype normalization tests integrated into `test_device.py`
- Device management tests for CPU, CUDA, MPS
- Autograd tests for gradient computation and `backward()`
- Gradient flow tests for operations (add, sub, mul, contract)
- All existing tests updated for PyTorch backend

#### Test Organization
- Device tests in `tests/support/test_device.py` (new)
- Autograd tests in `tests/support/test_autograd.py` (new)
- GPU tests skip gracefully when hardware unavailable
- MPS-specific tests for dtype normalization

### Implementation Highlights

#### Backend Changes
- Replaced numpy arrays with torch tensors throughout codebase
- Updated `torch.randn()` for random generation with generator support
- `torch.eye()` for identity matrices
- `torch.zeros()` for zero initialization
- `torch.complex()` for complex number construction
- Maintained block-sparse structure with PyTorch tensors

#### Performance Optimizations
- Disabled autograd by default (`torch.set_grad_enabled(False)`)
- Set default device to CPU (`torch.set_default_device('cpu')`)
- Efficient device transfers with minimal overhead
- GPU acceleration for large-scale computations
- Block-sparse algorithms unchanged, now with PyTorch backend

### API Surface Updates

- **Core (enhanced)**: `Tensor.requires_grad`, `Tensor.backward()`, `Tensor.device`, `Tensor.to()`, `Tensor.cpu()`, `Tensor.cuda()`
- **Utilities (new)**: `normalize_dtype_for_device()`
- **Constructors (enhanced)**: `device` and `requires_grad` parameters
- **Operations**: All operations now support autograd and device management

### Statistics and Scope

#### Code Changes
- 161 commits across develop branch
- 17 files changed: 195 insertions, 56 deletions
- Major refactors: `tensor.py`, test suite updates
- New helper functions: `normalize_dtype_for_device()` in typing module

#### Test Coverage
- 708 comprehensive tests (46 new tests since v0.1)
- 16 device management tests (including MPS)
- 21 autograd tests for gradient computation
- All tests pass on CPU, CUDA, and MPS devices

### Development Workflow

Version 0.2 represents a major evolution of Nicole, transitioning from a pure NumPy library to a PyTorch-powered framework. This migration unlocks critical capabilities for modern tensor network research:

- Automatic differentiation for variational algorithms (variational MPS, PEPS optimization)
- GPU acceleration for large-scale simulations
- Seamless integration with the broader PyTorch ecosystem
- Apple Silicon (MPS) support for Mac users

Despite the significant backend change, the migration maintains full API compatibility with v0.1.x, ensuring existing user code continues to work without modification. The enhanced testing suite validates correctness across all devices and operations.

**Breaking Changes**: None - fully backward compatible with v0.1.x API. Internal backend changed from NumPy to PyTorch, but user-facing API unchanged.

**Target Users**: Researchers in quantum many-body physics, machine learning, and quantum information who require GPU acceleration, automatic differentiation, or modern optimization workflows for tensor network methods.

---

## [0.1.1] - 2026-02-01

**Documentation and Developer Experience Release**

Release version 0.1.1 of Nicole, introducing complete documentation infrastructure with live code execution, comprehensive API references, extensive examples, and enhanced developer experience for tensor network computations with Abelian symmetries.

### Documentation Infrastructure

#### MkDocs Configuration with Material Theme
- Professional documentation site with modern Material Design
- Configured navigation with hierarchical structure (Getting Started, Examples, API Reference)
- Custom branding with Nicole logo (nicole-font-awesome.png, 1.6 MB)
- Responsive design for desktop and mobile viewing
- Search functionality with indexed content
- Dark/light theme switching with system preference support

#### Live Code Execution (markdown-exec)
- All code examples execute automatically during documentation build
- Real-time output generation ensures documentation accuracy
- Session-based execution for shared imports across code blocks
- Source code and console output displayed side-by-side using material-block format
- ANSI color support for enhanced terminal output visualization
- Pyodide integration for future web-based interactive examples

#### Documentation Plugins and Extensions
- mkdocstrings: Automatic API documentation from Python docstrings with NumPy style
- git-revision-date-localized: Last modified timestamps on each page
- git-committers: Contributor tracking and author information
- pymdownx.arithmatex: LaTeX math rendering via MathJax
- pymdownx.superfences: Enhanced code blocks with syntax highlighting
- pymdownx.tabbed: Tabbed content for alternative implementations
- pymdownx.emoji: Icon support with Material Design and FontAwesome

### API Reference Documentation

**45+ documentation pages covering:**

- **Core Concepts**: Tensor, Index, Sector, Direction with detailed explanations
- **Symmetry Groups**: U1Group, Z2Group, ProductGroup with mathematical foundations
- **Operations**: contract, trace, decomp, svd with comprehensive examples
- **Arithmetic**: Addition, subtraction, oplus, diag, inv with sector handling
- **Creation Functions**: identity, isometry, isometry_n, random, zeros
- **Manipulation**: retag, subsector, merge_axes, flip, permute, transpose, conjugate
- **Utilities**: load_space, blocks, display with usage patterns

### Example Documentation with Live Execution

**20+ pages of executable examples:**

#### Basic Examples
- Creating Your First Tensor: Introduction to Index, Sector, block structure
- Arithmetic Operations: Addition, subtraction, norms with symmetries
- Indexing: Block access, sector filtering, index properties, trivial indices

#### Symmetry Examples
- U(1) Examples: Particle number conservation, multi-particle states, Fock space
- Z(2) Examples: Fermion parity, parity operators, Jordan-Wigner strings
- Product Group Examples: Charge-spin systems, SU(2) via U(1)⊗U(1), multi-quantum numbers

#### Operations Examples
- Contraction Examples: Matrix multiplication, multi-index contractions, MPS-like patterns, trace operations
- Decomposition Examples: SVD for entanglement, truncation strategies, UR/LV decompositions
- Manipulation Examples: Index reordering, axis merging, conjugation, retag workflows

#### Advanced Examples
- Build Operators: Custom operator construction (identity, number, ladder, spin)
- Load Space: Physical system presets with spherical tensor conventions
- Performance Tips: Memory optimization, computational efficiency, profiling strategies

### Getting Started Guide

**7 pages of comprehensive introduction:**

- **What is Nicole**: Philosophy, design principles, target audience
- **Installation**: pip installation, development setup, dependency management
- **Core Concepts**: Symmetries, sectors, blocks, charge conservation explained
- **Quick Examples**: Complete workflows from tensor creation to decomposition
- **Contributing**: Guidelines for community contributions and development practices
- **Changelog**: Version history and release notes

### Configuration and Build System

#### Build System Migration
- Migrated from setuptools to Hatchling for modern Python packaging
- Simplified build configuration with cleaner pyproject.toml structure
- Added project URLs: homepage, documentation, repository, issues
- Removed setuptools-specific configuration sections

#### Documentation Dependencies
- mkdocs>=1.5, mkdocs-material>=9.5: Core documentation framework
- mkdocstrings[python]>=0.24: API documentation generator
- markdown-exec[ansi]>=1.12: Live code execution with ANSI support
- mkdocs-git-revision-date-localized-plugin>=1.2: Date tracking
- mkdocs-git-committers-plugin-2>=2.0: Contributor information

### Visual Branding

- nicole-font-awesome.png (1.6 MB): Navigation header logo with FontAwesome styling
- Consistent branding across documentation site
- Professional visual identity for the library
- Custom CSS styling (extra.css) for enhanced presentation

### Statistics

- **57 files changed**, 4,663 lines added
- **45+ documentation pages** across Getting Started, Examples, API Reference
- **100+ code examples** with live execution
- **20+ API reference pages** with function signatures and descriptions
- Complete coverage of all core classes, operations, and utilities

### Rationale

Version 0.1.1 focuses on documentation and developer experience, addressing the critical need for comprehensive, accessible documentation as Nicole gains users. The live code execution via markdown-exec ensures all examples are accurate, executable, and up-to-date, eliminating documentation drift that plagues many scientific libraries. The complete API references, extensive practical examples, and clear getting-started guides significantly lower the barrier to entry for new users while providing depth for advanced use cases. The professional documentation infrastructure with modern tooling (MkDocs Material, mkdocstrings, live execution) establishes Nicole as a mature, well-maintained library suitable for research and production use in the quantum physics and tensor network communities.

### Breaking Changes

None - fully backward compatible with v0.1.0

---

## [0.1.0] - 2026-01-26

**Initial stable release of Nicole Tensor Library**

Release the first stable version of Nicole, a Python library for block-sparse tensor computations with Abelian symmetries, designed for tensor network algorithms in quantum many-body physics.

### Core Features

#### Symmetry-Aware Tensor Framework
- Tensor class with automatic block-sparse structure for Abelian symmetries
- Support for U(1) and Z(2) symmetry groups with automatic charge conservation
- ProductGroup implementation for direct products of multiple Abelian symmetries
- Efficient memory usage through block-sparse representation
- Index class with directional quantum number flow (IN/OUT)
- Flexible index tagging system (itags) for intuitive tensor operations

#### Tensor Operations
- **Contraction**: np.tensordot-style interface with automatic index pairing
    - Flexible axes specification with exclusion support
    - Automatic ambiguity detection and validation
    - Full support for scalar tensors (0D)
- **Trace**: Automatic pairing with exclusion options
- **Arithmetic**: Element-wise addition, subtraction with sector union
- **Manipulation**: permute, transpose, conjugate, retag, merge_axes, flip
- **Block access**: Efficient block extraction with getsub/subsector

#### Tensor Decomposition
- SVD with symmetry preservation and truncation support
    - Bond dimension (chi) and singular value (tol) truncation
    - Automatic index direction handling
- Eigenvalue decomposition for symmetric tensors
- High-level decomp function with customizable truncation
- Multi-axis decomposition support

#### Tensor Construction
- Identity tensors with automatic sector matching
- Isometry for index fusion (isometry, isometry_n for multi-index)
- Random tensor generation with symmetry constraints
- Zero tensors for initialization
- Direct sum operation (oplus) for selective axis merging

#### Specialized Operators
- `diag`: Diagonal matrix tensor construction
- `inv`: Tensor inversion with automatic index flipping
- Operator arithmetic for quantum systems

#### Quantum Many-Body Systems (load_space)
- Preset-based Hilbert space construction with physical operators:
    - **Ferm**: Spinless fermions with U(1) charge conservation
    - **FermU1U1/FermZ2U1**: Spinful fermions with spin and charge symmetries
    - **Band**: Hardcore bosons with U(1)⊗U(1) or Z(2)⊗U(1) symmetries
    - **Spin**: Spin-1/2 chains with U(1) or Z(2) symmetries
- Automatic operator generation (creation, annihilation, number, spin)
- Charge conventions optimized for half-filling calculations
- Spherical tensor convention for spin operators
- Vacuum sector support for open boundary conditions

#### Utilities and Display
- Comprehensive tensor summary with customizable block display
- Index summary for debugging and inspection
- Sector pruning for zero-dimension removal
- Block enumeration and manipulation tools
- Trim zero sectors functionality

### Documentation and Testing
- **662 comprehensive tests** covering all functionality
- Test suite organized by feature area
- Documentation infrastructure using MkDocs with Material theme
- Enhanced README with project overview and contributing guidelines
- Visual branding with Nicole logo

### Implementation Highlights
- Pure Python implementation with NumPy backend
- Type hints throughout for better IDE support
- Modular architecture: symmetry, tensor, operators, decomposition, contraction
- Efficient block-sparse algorithms with automatic charge validation
- Sector pruning to maintain minimal representation
- Direction-aware charge contributions for index operations

### API Surface

**Core Classes:**
- `Tensor`, `Index`, `Direction`

**Symmetry Groups:**
- `U1Group`, `Z2Group`, `ProductGroup`, `AbelianGroup` (base)

**Operations:**
- `contract`, `trace`, `decomp`, `svd`, `eig`

**Manipulation:**
- `permute`, `transpose`, `conjugate`, `retag`, `merge_axes`, `flip`

**Construction:**
- `identity`, `isometry`, `isometry_n`, `random`, `zeros`

**Operators:**
- `diag`, `inv`, `oplus`

**Utilities:**
- `load_space`, `blocks`, `tensor_summary`, `index_summary`, `subsector`

**Types:**
- `Sector`, `SectorPair`, `GroupElem` (type aliases)

### Statistics

- **38 files**: 19 source modules, 18 test modules, 1 utility module
- **~18,000 lines of code** added
- **Core modules**: `tensor.py` (766 lines), `decomp.py` (784 lines), `space.py` (802 lines), `operators.py` (830 lines), `contract.py` (639 lines)
- **Comprehensive test coverage**: `test_decomp.py` (2193 lines), `test_manipulation.py` (1638 lines), `test_contract.py` (1197 lines), `test_construction.py` (1030 lines), `test_space.py` (970 lines)

### Development History

- **119 commits** across 8 feature branches
- **Major features**: product groups, scalar tensors, oplus, easy decomposition, isometry_n, contract syntax, load_space, documentation
- Extensive stress testing and edge case coverage
- Continuous refinement of API and conventions

### Rationale

Version 0.1 represents the first stable release of Nicole, providing a solid foundation for tensor network computations with Abelian symmetries. The library has been thoroughly tested and is ready for use in quantum many-body physics applications, including DMRG, TEBD, PEPS, and related algorithms. The combination of intuitive API design, comprehensive symmetry support, and efficient block-sparse implementation makes Nicole a powerful tool for the tensor network community. This release establishes the core functionality and conventions that will guide future development.

### Target Users

Researchers and students in quantum many-body physics, condensed matter theory, and quantum information who work with tensor network methods and require efficient handling of Abelian symmetries.

---

[0.6.4]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.6.4
[0.6.3]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.6.3
[0.6.2]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.6.2
[0.6.1]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.6.1
[0.6.0]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.6.0
[0.5.1]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.5.1
[0.5.0]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.5.0
[0.4.2]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.4.2
[0.4.1]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.4.1
[0.4.0]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.4.0
[0.3.7]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.3.7
[0.3.6]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.3.6
[0.3.5]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.3.5
[0.3.4]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.3.4
[0.3.3]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.3.3
[0.3.2]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.3.2
[0.3.1]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.3.1
[0.3.0]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.3.0
[0.2.1]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.2.1
[0.2.0]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.2.0
[0.1.1]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.1.1
[0.1.0]: https://github.com/Ideogenesis-AI/Nicole/releases/tag/v0.1.0
