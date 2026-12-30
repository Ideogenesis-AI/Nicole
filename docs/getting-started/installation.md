# Installation

Nicole is distributed on PyPI as prebuilt wheels for Linux, macOS, and Windows. It installs like any other scientific Python library: no compiler, no CUDA toolkit, and no build step are required. Each wheel carries the Rust engine, which runs the library's bookkeeping in compiled code and delegates the dense numerical work to PyTorch, together with the Python prototype it reproduces. This guide covers the user install, the choice of engine, the editable install used for development, GPU setup, and the problems that come up most often.

## Requirements

| Requirement | Version | Notes |
| --- | --- | --- |
| Python | 3.11 – 3.15 | Tested on CPython; 3.11 is the minimum supported release |
| [PyTorch](https://pytorch.org) | 2.5 or higher | Provides the dense block backend and GPU support; the Rust engine needs exactly 2.15.0 |
| [NumPy](https://numpy.org) | 2.0 or higher | Used for interoperability and array conversion |
| [Yuzuha](https://ideogenesis-ai.github.io/Yuzuha/) | 0.3.1 or higher | Supplies Clebsch-Gordan data for non-Abelian groups |

All three dependencies are installed automatically with Nicole, so the commands below are all you need.

## Installing from PyPI

=== "pip"

    ```bash
    pip install nicole
    ```

=== "uv"

    ```bash
    uv add nicole
    ```

To upgrade an existing installation, run `pip install --upgrade nicole` (or `uv lock --upgrade-package nicole`).

## Verifying Installation

Run the following to confirm that Nicole, its backend, and symmetry machinery all work together:

```python
import torch
import nicole
from nicole import Tensor, Index, Sector, Direction, U1Group

print(f"Nicole version:  {nicole.__version__}")
print(f"PyTorch version: {torch.__version__}")
print(f"Default device:  {torch.get_default_device()}")
print(f"Active engine:   {nicole.get_engine()}")

group = U1Group()
index = Index(Direction.OUT, group, sectors=(Sector(charge=0, dim=2),))
tensor = Tensor.random([index, index.flip()], itags=["i", "j"], seed=42)
print(tensor)
```

The last line prints a block-sparse tensor summary that looks like this:

```
  info:  2x { 1 x 1 }  having 'A',   Tensor,  { i*, j }
  data:  2-D float64 (32 B)    2 x 2 => 2 x 2  @ norm = 0.48783

     1.  2x2     |  1x1     [ 0 ; 0 ]    32 B
```

If you see a tensor summary instead of a traceback, the installation is complete. The [Quick Examples](quick-examples.md) page explains how to read this output in detail.

## Choosing an Engine

Nicole carries two implementations of one public API, and `import nicole` binds the public names to one of them:

- The **Rust engine**, `rust`, is the default. It is compiled against one release of PyTorch, currently 2.15.0, and loads only alongside that release.
- The **Python prototype**, `python`, is the reference implementation the engine reproduces. It runs with any supported release of PyTorch.

When the engine cannot be loaded, Nicole falls back to the prototype with a `RuntimeWarning`, so an installation keeps working. To choose explicitly, set the `NICOLE_ENGINE` environment variable before Nicole is first imported; an explicit request for an engine that cannot be loaded is an error:

```bash
NICOLE_ENGINE=python python my_script.py
```

The engine is fixed for the lifetime of the process, and `nicole.get_engine()` reports which one is active. The two produce the same blocks, bit for bit. Only the order in which some operations, addition among them, list their blocks may differ, and a truncation that cuts through a degenerate level may then keep a different but equally valid set of states.

## Installing from Source

Install from source if you want the latest development version or intend to contribute. A source install compiles the Rust engine, so it needs a [Rust toolchain](https://rustup.rs) (1.85 or newer) in addition to Python:

=== "pip"

    ```bash
    git clone https://github.com/Ideogenesis-AI/Nicole.git
    cd Nicole
    pip install -e . --group test --group docs --group lint
    ```

=== "uv"

    ```bash
    git clone https://github.com/Ideogenesis-AI/Nicole.git
    cd Nicole
    uv sync --all-groups
    ```

The editable install means edits to the Python files under `src/nicole/` take effect immediately, without reinstalling. Edits to the Rust engine under `engine/` need a rebuild with `maturin develop --release`. Cargo, when run directly, needs `LIBTORCH_USE_PYTORCH=1` to link the libtorch of the installed `torch`. Day-to-day commands once the environment is ready:

```bash
export LIBTORCH_USE_PYTORCH=1       # once per shell, for Cargo
pytest                              # run the Python test suites
cargo test --features test-utils    # run the Rust test suites
ruff check src/                     # lint
mypy src/                           # type check
mkdocs serve                        # preview the documentation at http://127.0.0.1:8000
```

The engine is compiled against one release of PyTorch, currently 2.15.0, so keep that release in a development environment; with any other, Nicole runs on the prototype, as described in [Choosing an Engine](#choosing-an-engine).

Development on Nicole starts from the `develop` branch; see [Contributing](contributing.md) for the branch workflow, code style, and pull request guidelines.

### Dependency Groups

Development tools are declared as PEP 735 dependency groups in `pyproject.toml`:

| Group | Installs | Use for |
| --- | --- | --- |
| `test` | `pytest`, `pytest-cov`, `pytest-benchmark`, `hypothesis` | Running the test suite and benchmarks |
| `lint` | `ruff`, `mypy` | Linting and static type checking |
| `docs` | `mkdocs`, `mkdocs-material`, `mkdocstrings` and plugins | Building this documentation site |

Install individual groups with `pip install --group test` (pip 25.1 or newer) or `uv sync --group test`, or install all of them with `uv sync --all-groups`.

## GPU Support

Nicole runs on any device PyTorch supports, including NVIDIA GPUs through CUDA and Apple Silicon through MPS. Nicole itself needs no extra configuration — it follows whichever device PyTorch is set up for.

**NVIDIA (CUDA)**: the default PyPI wheels of PyTorch already bundle CUDA on Linux. If you need a build for a specific CUDA version, install it from the PyTorch index and pick the tag matching your driver (see [PyTorch's install selector](https://pytorch.org/get-started/locally/) for the current list):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128

python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

**Apple Silicon (MPS)**: MPS support is part of the standard macOS wheel, so nothing extra is required:

```bash
python -c "import torch; print(f'MPS available: {torch.backends.mps.is_available()}')"
```

For moving tensors between devices and the performance trade-offs involved, see the [GPU Acceleration](../examples/advanced/gpu-acceleration.md) guide.

## Troubleshooting

### Wrong Python Version

Nicole supports Python 3.11 through 3.15. Check which version you are running:

```bash
python --version
```

If your system has several versions installed, `python` may not point at the one you expect, so name the interpreter explicitly, for example `python3.11` or `python3.15`.

### Outdated PyTorch

An `ImportError` or an unexpected failure in a tensor operation often means PyTorch is older than 2.5:

```bash
python -c "import torch; print(torch.__version__)"
pip install --upgrade torch
```

### Outdated Yuzuha

SU(2) and other non-Abelian groups rely on Clebsch-Gordan data from Yuzuha. If constructing a non-Abelian `Index` or contracting such tensors raises an unexpected error, upgrade Yuzuha to 0.3.1 or higher:

```bash
pip install --upgrade yuzuha
```

Yuzuha stores computed Clebsch-Gordan coefficients in a local cache directory, so the first non-Abelian computation in a fresh environment is slower than subsequent ones. See the [SU(2) Protocol](yuzuha-protocol.md) page for background.

### Engine Falls Back to the Prototype

A warning at import that begins with "The Rust engine is unavailable because" means Nicole is running on the prototype. The reason it gives is most often a PyTorch release other than the one the engine was built against:

```bash
python -c "import torch; print(torch.__version__)"
pip install torch==2.15.0
```

The prototype gives the same results, more slowly. If that is acceptable, set `NICOLE_ENGINE=python` to select it explicitly and silence the warning.

## Next Steps

Once installed, continue with:

- **[Core Concepts](core-concepts.md)**: Understand the fundamentals of symmetry-aware tensors
- **[Quick Examples](quick-examples.md)**: Create your first tensors and learn basic operations
