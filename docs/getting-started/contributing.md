# Contributing

We welcome contributions from the community! Whether you're fixing bugs, adding features, implementing new symmetry groups, or improving documentation, your help is appreciated. You can also contribute by requesting new features or reporting performance bottlenecks.

## Ways to Contribute

- **Report issues and request features** via [GitHub Issues](https://github.com/Ideogenesis-AI/Nicole/issues)
- **Submit pull requests** with bug fixes or enhancements
- **Improve documentation** and add examples
- **Share your use cases** and provide constructive feedback

## Development Guidelines

When contributing to Nicole, please follow these guidelines:

- **Testing**: Ensure all contributions include appropriate tests
- **Code style**: Follow the existing code style (enforced by `ruff` for Python, `rustfmt` and `clippy` for Rust)
- **Prototype first**: Land new behavior in the Python prototype before porting it to the Rust engine
- **Type hints**: Add type hints for new functions and classes
- **Documentation**: Update documentation for user-facing changes

## Development Setup

Nicole is a mixed Python and Rust project. Besides Python you need a [Rust toolchain](https://rustup.rs) (1.85 or newer), since the editable install compiles the Rust engine:

```bash
# Clone the repository
git clone https://github.com/Ideogenesis-AI/Nicole.git
cd Nicole

# Install in editable mode with all development dependencies (or: uv sync --all-groups)
pip install -e . --group test --group docs --group lint

# Run tests
pytest

# Run linter
ruff check src/

# Build documentation
mkdocs serve
```

The engine links the libtorch inside the installed `torch` package and is compiled against exactly one release of it, currently 2.15.0. Keep that release in your development environment. With any other, Nicole still works, on the Python prototype, and the engine counts as unavailable.

Edits to Python files take effect immediately. After editing Rust, rebuild the extension, and run Cargo from the same environment so that it finds the same `torch`. Maturin is told where libtorch lives by `pyproject.toml`; Cargo run on its own needs `LIBTORCH_USE_PYTORCH=1` in the environment, without which torch-sys stops and asks for a libtorch install:

```bash
export LIBTORCH_USE_PYTORCH=1         # let Cargo link the libtorch of torch
maturin develop --release             # rebuild nicole._engine
cargo test --features test-utils      # Rust unit and integration tests
```

To avoid exporting the variable in every shell, set it in a local Cargo configuration at `.cargo/config.toml`, which Cargo reads for every command run inside the repository. The `.cargo/` directory is ignored by git, so the file stays on your machine:

```toml
[env]
LIBTORCH_USE_PYTORCH = "1"
```

## Engines

Nicole carries two implementations of one public API, and `import nicole` binds the public names to one of them, chosen once at import time:

- The **prototype** is pure Python, in `src/nicole/proto/`. It is the specification: its behavior defines what Nicole does.
- The **engine** is written in Rust, in `engine/`, and compiled into the extension module `nicole._engine`. On every valid input it reproduces the prototype: the same blocks, equal bit for bit, and in the same order except where an operation, such as addition, collects them in another one. The same crate is an ordinary Rust library, `nicole`, that Rust-based algorithms can depend on directly, so its public Rust API is held to the standard of a public interface.

Set the `NICOLE_ENGINE` environment variable to `python` or `rust` to choose explicitly, and call `nicole.get_engine()` to see which one is active. The engine is the default. An explicit request for an engine that cannot be loaded is an error; without a request, Nicole warns and falls back to the prototype. A public name the prototype has gained but the engine has not ported yet is missing on the engine, and looking it up raises an `AttributeError` that says so.

### Prototype First

A change to behavior always lands in the prototype first:

1. Implement it in `src/nicole/proto/`, with tests in `tests/proto/`. This settles what the feature does.
2. Port it to `engine/`, with inline unit tests and, for mathematical properties, tests in `tests/engine/`.
3. Add cases to `tests/align/` that run the feature on both implementations and require identical output.

If the two disagree on a valid input, the prototype is right by definition. When the prototype itself looks wrong, fix it there, with a test, and let the engine follow; never make the engine deviate on its own.

Agreement is required within the domain of an operation, not outside it. The engine reads its arguments by their types, as Rust does, and may refuse an input the prototype accepts by accident or fails on in passing, such as a charge of the wrong form or a key of the wrong length. Such a refusal raises the exception the engine finds fitting, with its own message, and is tested in `tests/engine/bindings/` or inline. The engine never carries code whose only purpose is to reproduce how the prototype fails.

## Testing

Nicole uses `pytest` for the Python suites and Cargo for the Rust ones:

```bash
# Run all Python suites on the default engine
pytest

# Run specific test file
pytest tests/proto/operations/test_contract.py

# Run the session on a specific engine
pytest --engine rust

# Run the Rust unit and integration tests, with LIBTORCH_USE_PYTORCH=1 set
cargo test --features test-utils
```

### Where to Place a Test

Where a test lives is determined by what it asserts, not by what it happens to call.

| Location | Holds | Runs with |
| --- | --- | --- |
| `tests/proto/` | The behavior of the public API, written against the prototype | `pytest` |
| Inline `#[cfg(test)]` modules in `engine/` | Unit tests of one Rust function, every error branch, and anything touching a private item | `cargo test` |
| `tests/engine/**/*.rs` | Mathematical properties of the engine, through its public Rust API only | `cargo test` |
| `tests/engine/bindings/` | The PyO3 layer alone: exported names, argument conversion, exception mapping | `pytest` |
| `tests/align/` | The same computation on both implementations, required to agree bit for bit | `pytest` |
| `tests/dispatch/` | Engine selection and the namespace republished under `nicole` | `pytest` |

A few rules follow from this table:

- A test in `tests/proto/` uses the public API, imported from `nicole`. One that has to reach into prototype internals imports them from `nicole.proto` and carries the `proto_only` marker.
- `pytest --engine rust` replays the unmarked tests of `tests/proto/` on the engine, for the directories and modules listed in `ENGINE_REPLAY_PATHS` in `tests/conftest.py`. A port is finished when its tests are on that list and pass.
- Alignment is exact. `tests/align/` compares blocks with `assert_bitwise_equal`, never with a tolerance, because both implementations run the same libtorch kernels in the same order. Block order is compared too, except for the operations that may collect blocks in another order; their tests compare the keys as a set and the norm to within rounding.
- Alignment draws valid inputs. A refusal belongs in `tests/align/` only where both implementations refuse an input for the same reason, which `assert_refused_alike` checks without comparing messages.
- Alignment stays fast. Strategies keep shapes and spins small, and a test that builds bridges through yuzuha draws a few dozen examples, so the suite runs in seconds.
- The Rust integration tests mirror the source tree: those of `engine/foundation/tensor.rs` live in `tests/engine/foundation/test_tensor.rs`. A new file is registered in the `mod.rs` of its directory, or in `tests/engine/main.rs` at the top level, the single entry point Cargo compiles.
- No existing test is weakened or skipped to make the engine pass.

### Test Coverage

The project holds production line coverage above 95% for the engine, the bindings, the dispatcher, and the prototype independently. Production coverage excludes the lines inside inline `#[cfg(test)]` modules, so a file cannot raise its score by testing its own test code. One script measures all four and fails if any falls below the gate:

```bash
# One-off tooling setup
cargo install cargo-llvm-cov
rustup component add llvm-tools-preview

python scripts/coverage.py                # everything
python scripts/coverage.py --rust-only    # the engine alone
```

The script builds the extension with coverage instrumentation, runs pytest once per engine, and restores a clean release build before it exits. When adding code, look at the uncovered lines it lists instead of the percentage.

## Code Style

Python follows modern best practices:

- Use `ruff check` for linting (`ruff format` is optional)
- Follow PEP 8 conventions
- Use type hints throughout
- Write clear docstrings in NumPy style

Rust is held to the following, all of which must pass without warnings:

```bash
cargo fmt --check
cargo clippy --all-targets --features python,test-utils -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

- Every public item is documented, with `# Errors` and `# Panics` sections where they apply; undocumented items do not compile.
- `unsafe` code is denied. Where the PyO3 layer cannot avoid it, the exception is allowed locally with a `// SAFETY:` comment.
- Library code never calls `unwrap`, `expect`, or `panic!`. Failures are returned as `nicole::Error`, which carries the exception type and the message, those of the prototype wherever it refuses the input for the same reason. A tch call that can fail goes through its `f_` form; note that even these panic when libtorch rejects a `Scalar` argument, so the engine checks such arguments before the call.
- Types, functions, and modules carry the prototype's names, so the two implementations read side by side.

## Submitting Changes

1. **Fork the repository** on GitHub
2. **Create a feature branch** from `develop`
3. **Make your changes** with clear commit messages
4. **Add tests** for new functionality
5. **Update documentation** as needed
6. **Submit a pull request** with a clear description

## Pull Request Guidelines

When submitting a pull request:

- Provide a clear description of the changes
- Reference any related issues
- Ensure all tests pass
- Update the changelog if applicable
- Keep the scope focused and atomic

## Authors and Maintainers

Nicole is created and maintained by [Changkai Zhang](https://chx-zh.cc) as part of the Ideogenesis-AI effort in studying quantum many-body systems. If you have questions about contributing to the project or are interested in collaboration opportunities, please feel free to open an issue on GitHub or contact the maintainer directly.

## Code of Conduct

We are committed to providing a welcoming and inclusive environment for all contributors. Please be respectful, constructive, and professional in all interactions.

## Questions?

If you have questions about contributing:

- Open a [GitHub Issue](https://github.com/Ideogenesis-AI/Nicole/issues)
- Check existing documentation and examples
- Review closed pull requests for guidance

Thank you for contributing to Nicole!
