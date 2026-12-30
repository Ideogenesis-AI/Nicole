# AGENTS.md

Guidance for AI coding agents working on Nicole. The full contributor guide is [docs/getting-started/contributing.md](docs/getting-started/contributing.md); read it before changing the engine or adding tests.

## Project overview

Nicole is a library for symmetry-aware, block-sparse tensor computations, with one public API in two implementations:

- The **prototype** (`src/nicole/proto/`) is pure Python on PyTorch. It is the specification: its behavior defines what Nicole does.
- The **engine** (`engine/`) is written in Rust on libtorch and compiled into `nicole._engine`. It reproduces the prototype bit for bit on every valid input, and is the default backend.

| Path | Holds |
| --- | --- |
| `src/nicole/` | The Python package: the dispatcher, configuration, and prototype |
| `engine/` | The Rust crate; its PyO3 layer is in `engine/bindings/` |
| `tests/` | The Python and Rust test suites |
| `docs/` | The MkDocs site |
| `bench/` | Benchmarks |
| `scripts/coverage.py` | The coverage gate |

## Ground rules

- Land every change of behavior in the prototype first, with tests. Then port it to the engine and add alignment tests.
- If the two implementations disagree on a valid input, the prototype is right by definition. If the prototype itself looks wrong, fix it there and let the engine follow.
- Never weaken or skip an existing test to make the engine pass.
- Do not install packages or change project dependencies unless explicitly asked.

## Commands

Run these from an environment with the development dependencies installed. The contributor guide covers the setup, including the exact `torch` release the engine needs.

```bash
pytest                                # Python suites on the default engine
pytest --engine python                # the same on the prototype
pytest --engine rust                  # the same on the engine
ruff check src/                       # Python linter
mkdocs serve                          # local documentation site

export LIBTORCH_USE_PYTORCH=1         # let Cargo link the libtorch of torch
maturin develop --release             # rebuild nicole._engine after editing Rust
cargo test --features test-utils      # Rust unit and integration tests
cargo fmt --check
cargo clippy --all-targets --features python,test-utils -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

## Terminology

Use these terms consistently in code, comments, and documentation:

- **index**: an `Index` object or the concept it represents (direction, symmetry group, sectors).
- **axis**: an `int` or `str` referring to a position or `itag` of an index within a tensor.
- **edge**: an index of a CG tensor or basis object from `yuzuha`.
- Never use "leg" or "legs" for any of the above.
- Use **non-Abelian** sparingly. **generic** is an acceptable alternative where it fits (e.g. "generic symmetry group").

## Tensor conventions

Prefer `Tensor` methods (e.g. `.permute()`, `.conj()`) over their functional counterparts. Use the functional forms (e.g. `permute(t, ...)`, `conj(t, ...)`) only when a deep copy is explicitly needed.

In einsum equations, choose single-letter names by role:

- `a, b, c, …` for virtual (bond) indices of an MPS.
- `o, p, q` for virtual (bond) indices of an MPO.
- `r, s, u, v` for physical indices.

## Code style

Write idiomatic Python and Rust, and match the conventions of surrounding files where the rules below do not specify otherwise.

### Both languages

- Inline a small helper that has a single caller.
- Avoid `result` as a variable name or as part of one.
- Comment generously. Explain the reasoning behind decisions, algorithmic choices, edge cases, and non-obvious constraints. Brief comments on what the code does are welcome where it is dense or mathematical.
- In prose, comments, and docstrings, use American English and one space between sentences.
- In Python docstrings and Markdown, use single backticks for inline code, never double, and do not use `::` as punctuation or markup. Rust paths and mkdocstrings directives are exempt.

### Python

- Order each file as: GPL license header, module docstring, `from __future__ import annotations`, then standard library, third-party, and local relative imports.
- Place imports of multiple symmetry groups before other internal imports on dedicated lines wrapped in `# isort: off` / `# isort: on`, ordered parent before child (`SymmetryGroup`, `AbelianGroup`, `UnitaryGroup`), Abelian before generic (`U1Group`, `Z2Group`, `SU2Group`), and `ProductGroup` last (and by submodule: `base`, `abelian`, `unitary`, `product`).
- Place private helpers before the public functions that use them.
- Name functions and variables in `snake_case`, classes in `PascalCase`, and private helpers with a leading underscore.
- Keep lines within 100 characters.
- Annotate all public function signatures. Use PEP 585 built-in generics (`list`, `tuple`, `dict`, `collections.abc`) and PEP 604 unions (`X | Y`, `X | None`).
- Write docstrings in NumPy style, never Sphinx/RST style (no `:param x:`, `:returns:`, `:func:`, or `:attr:`). A single line is enough for simple functions and private helpers. Non-trivial public functions use underlined sections, with each parameter name on its own line:

```python
def foo(x: int, y: str) -> bool:
    """One-line summary.

    Parameters
    ----------
    x:
        Description of x.
    y:
        Description of y.

    Returns
    -------
    bool
        Description of return value.

    Raises
    ------
    ValueError
        When something is wrong.
    """
```

### Rust

- Place module-level `const`, `static`, and shared type aliases at the top of a file (or beside their sole user when narrowly scoped). Otherwise place public items first, followed by private helpers, both at module level and within an `impl` block.
- Give types, functions, and modules the names they have in the prototype.
- Document every public item, with `# Errors` and `# Panics` sections where they apply.
- Never call `unwrap`, `expect`, or `panic!` in library code. Return failures as `nicole::Error`, and use the `f_` form of any tch call that can fail.
- Avoid `unsafe`. Where the PyO3 layer needs it, allow it locally with a `// SAFETY:` comment.

## Tests

Place a test by what it asserts:

| Location | Holds |
| --- | --- |
| `tests/proto/` | The behavior of the public API, written against the prototype |
| Inline `#[cfg(test)]` modules in `engine/` | Unit tests of Rust functions, error branches, and private items |
| `tests/engine/**/*.rs` | Mathematical properties of the engine, through its public Rust API |
| `tests/engine/bindings/` | The PyO3 layer alone |
| `tests/align/` | The same computation on both implementations, compared bit for bit |
| `tests/dispatch/` | Engine selection and the public namespace |

Mark a test in `tests/proto/` that needs prototype internals with `proto_only`. Line coverage must stay above 95% for the engine, the bindings, the dispatcher, and the prototype independently.

## Documentation pages

Update the documentation for every user-facing change. Pages under `docs/api/` follow this structure:

1. An H1 with the symbol or topic name only, such as `# einsum`.
2. A lede of two or three sentences: what the call returns, the mechanism, and when to reach for it.
3. The mkdocstrings block:

```yaml
::: nicole.<module>.<symbol>
    options:
      show_source: false
      heading_level: 2
```

4. Optional sections, in order: `## Description`, topical sections such as `## Usage`, `## See Also`, and `## Notes`. Include only those that add information not already in the docstring.

Further conventions:

- Aim for 250 to 450 words of connected prose. Exceed this only for genuine reference material.
- Cover the mechanism, input constraints, and nearest alternative in `## Description`. Write `## Notes` in complete sentences.
- If a function shares its name with its module (e.g. `nicole.einsum.einsum`), document the function only.
- Link to other pages of the site by relative Markdown path, never by absolute URL.
- Use fenced `python` blocks for runnable examples, and fences without a language tag for ASCII diagrams and terminal output.

## Commits and pull requests

- Branch from `develop`.
- Give each commit exactly one topic: a self-contained change that one subject line can describe without "and". Keep features, fixes, refactors, and cleanups in separate commits.
- When the changes to one file span several topics, split them into several commits, one per topic.
- Write an imperative subject line in sentence case with no trailing period, then a blank line and a prose paragraph explaining what was done and why.
- Keep each pull request focused, make sure all tests pass, and update the changelog where applicable.
