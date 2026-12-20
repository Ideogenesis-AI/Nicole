<h1 align="center">
  <img src="docs/images/nicole-next.png" alt="Nicole Tensor Library" width="300">
</h1>

<!-- ## Nicole: A Symmetry-Aware Tensor Library -->

<p align="center">
  <a href="https://pypi.org/project/nicole/"><img src="https://img.shields.io/pypi/v/nicole?color=red" alt="PyPI Version"></a>
  <a href="https://github.com/Ideogenesis-AI/Nicole/blob/stable/LICENSE"><img src="https://img.shields.io/github/license/Ideogenesis-AI/Nicole?color=orange" alt="License"></a>
  <a href="https://ideogenesis-ai.github.io/Nicole"><img src="https://img.shields.io/badge/docs-github.io-c9a400" alt="Documentation"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-%E2%89%A5_3.11-228b22" alt="Python ≥ 3.11"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/rust-%E2%89%A5_1.85-blue?logo=rust&logoColor=white" alt="Rust ≥ 1.85"></a>
  <a href="#"><img src="https://img.shields.io/badge/coverage-%3E99%25-9400d3" alt="Coverage"></a>
  <a href="https://pypi.org/project/nicole/"><img src="https://img.shields.io/pypi/status/nicole?color=4b0082" alt="Status"></a>
</p>

Nicole is a Python and Rust library for symmetry-aware tensor computations, specifically designed for quantum many-body physics and tensor network algorithms. It provides efficient block-sparse tensor operations that respect both Abelian (U(1), Z₂) and non-Abelian (SU(2)) symmetries, enabling memory-efficient and computationally optimized tensor network calculations with exact quantum number conservation.

With the assistance of various AI coding agents, Nicole reimagines the block-symmetric tensor approach through one API in two forms: a PyTorch-based Python prototype, and a libtorch-based Rust engine that powers high-performance computations. This makes Nicole accessible to both the broader scientific Python ecosystem and native Rust applications, while maintaining the mathematical rigor needed for quantum physics applications.


## Key Features

- **Block-Sparse Tensors**: Memory-efficient representation of tensors with conserved quantum numbers
- **Abelian Symmetries**: Built-in support for U(1) (particle number, magnetization) and Z₂ (parity), etc.
- **Non-Abelian SU(2)**: Full SU(2) spin symmetry via Clebsch-Gordan intertwiners powered by [Yuzuha](https://github.com/Ideogenesis-AI/Yuzuha)
- **Rust Acceleration**: High-performance Rust engine powering diverse block-sparse tensor operations
- **PyTorch Backend**: Dense block operations built upon PyTorch and its highly optimized kernels
- **Multi-Device Support**: Execution on CPU, GPU, and other accelerators (e.g. TPU, NPU) via PyTorch
- **Autograd Control**: Optional automatic gradient tracking for efficient optimization tasks
- **Type-Safe API**: Fully typed interfaces for better IDE/AI support and fewer runtime errors
- **Extensible Design**: Clean abstractions for adding custom symmetry groups (following Yuzuha protocol)


## Python for Prototyping, Rust for Performance

Nicole adopts a two-language design, using Python for prototyping and Rust for performance. Every feature is first implemented in Python, whose readability, fast iteration, and rich scientific ecosystem make it well suited for exploring new algorithms and verifying correctness. This prototype also serves as the reference specification of the library, and benefits from the strong support of AI coding agents.

Once settled, each feature is reimplemented in Rust, whose compiled performance, memory safety, and strict type system are well suited for production-level computations on large tensor networks. This engine aligns exactly with the prototype and serves as the default backend of the library, while also being available as a standalone Rust crate. AI coding agents keep the two implementations in synchronization at low cost.


## Contributing

We welcome contributions from the community! Whether you're fixing bugs, adding features, implementing new symmetry groups, or improving documentation, your help is appreciated. You can also contribute by requesting new features or reporting performance bottlenecks.

**Ways to contribute:**
- Report issues and request features via [GitHub Issues](https://github.com/Ideogenesis-AI/Nicole/issues)
- Submit pull requests with bug fixes or enhancements
- Improve documentation and add examples
- Share your use cases and provide constructive feedback

**Development guidelines:**
- Ensure all contributions include appropriate tests
- Follow the existing code style (enforced by `ruff`)
- Add type hints for new functions and classes
- Update documentation for user-facing changes

**Authors and Maintainers:**

Nicole is created and maintained by [Changkai Zhang](https://chx-zh.cc) as part of the Ideogenesis-AI effort in studying quantum many-body systems. If you have questions about contributing to the project or are interested in collaboration opportunities, please feel free to open an issue on GitHub or contact the maintainer directly.


## Acknowledgments

Nicole is inspired by the [QSpace](https://bitbucket.org/qspace4u/) tensor library developed for MATLAB. While QSpace excels in complex symmetries (e.g. SU(N), Sp(N), SO(N)) with a C++ backend, Nicole focuses on providing a Python implementation supporting both Abelian (U(1), Z₂) and non-Abelian (SU(2)) symmetries, with an emphasis on clarity, extensibility, and integration with the scientific Python ecosystem.


## License & Citation

Nicole is licensed under the **GNU General Public License v3.0 (GPL-3.0)**. This means you are free to use, modify, and distribute this software under the terms of the GPL-3.0 license. See the [LICENSE](LICENSE) file for the full license text. For more information about GPL-3.0, visit https://www.gnu.org/licenses/gpl-3.0.html

If Nicole contributes to your research, you are advised to provide proper citations in your publications, together with the exact version(s) involved; if your work relies on a customized version of Nicole, please cite the release from which your modifications are derived:

> C. Zhang, *Nicole: A Symmetry-Aware Tensor Library*, open source software, version x.x.x (YYYY), https://github.com/Ideogenesis-AI/Nicole

Citing the library acknowledges the effort behind its development, and helps other researchers discover the tools and reproduce your findings. If you have tailored Nicole for your research, we also encourage you to make the customized source code publicly available, so that the community can benefit from and build upon your work.
