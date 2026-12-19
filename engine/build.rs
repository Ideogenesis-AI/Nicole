// Copyright (C) 2026 Changkai Zhang.
//
// This file is part of Nicole library.
//
// Nicole is free software: you can redistribute it and/or modify it
// under the terms of the GNU General Public License as published
// by the Free Software Foundation, either version 3 of the License,
// or (at your option) any later version.
//
// Nicole is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Nicole. If not, see <https://www.gnu.org/licenses/>.

//! Build script of the Nicole engine.
//!
//! It does three things, the first two about the libtorch the engine links
//! against:
//!
//! 1. It records the version of that libtorch in the `NICOLE_TORCH_VERSION`
//!    compile-time variable. The dispatcher compares it with the installed
//!    `torch` before it activates the engine. The `doc-only` feature records
//!    the release this crate is written against, which is how docs.rs builds
//!    the crate.
//! 2. It tells the loader where libtorch lives, which differs between the
//!    Python extension and the test binaries.
//! 3. On Windows, it puts the import library of Python on the link path of the
//!    extension.
//!
//! Setting `NICOLE_TORCH_VERSION` in the environment overrides the detection,
//! for layouts of libtorch this script does not know.

// A build script reports a failure by panicking, which Cargo turns into a
// build error carrying the message.
#![allow(clippy::panic)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Environment variable that overrides the detected libtorch version.
const VERSION_OVERRIDE: &str = "NICOLE_TORCH_VERSION";

/// Metadata key under which torch-sys publishes the libtorch library directory.
const LIBTORCH_LIB: &str = "DEP_TCH_LIBTORCH_LIB";

/// Environment variable that makes torch-sys link the libtorch of the `torch`
/// package installed in the Python on PATH.
const USE_PYTORCH: &str = "LIBTORCH_USE_PYTORCH";

/// libtorch release this crate is written against.
///
/// The `doc-only` feature records this release. A normal build reads the
/// version from the libtorch it links.
const DOC_ONLY_TORCH_VERSION: &str = "2.15.0";

fn main() {
    println!("cargo:rerun-if-changed=engine/build.rs");
    println!("cargo:rerun-if-env-changed={VERSION_OVERRIDE}");

    // Set for the `doc-only` feature. Cargo renames the hyphen to an underscore.
    let doc_only = env::var_os("CARGO_FEATURE_DOC_ONLY").is_some();
    // torch-sys publishes no library directory for a documentation build, and
    // publishes it on Linux and macOS only for any other. Elsewhere this script
    // looks where torch-sys does.
    let libtorch_lib = if doc_only {
        None
    } else {
        env::var_os(LIBTORCH_LIB)
            .map(PathBuf::from)
            .or_else(locate_libtorch_lib)
    };

    let version = if let Ok(version) = env::var(VERSION_OVERRIDE) {
        version
    } else if doc_only {
        DOC_ONLY_TORCH_VERSION.to_owned()
    } else {
        libtorch_lib
            .as_deref()
            .and_then(detect_version)
            .unwrap_or_else(|| {
                panic!(
                    "cannot determine the version of libtorch at {libtorch_lib:?}; \
                     set {VERSION_OVERRIDE} to the version of torch being linked"
                )
            })
    };
    println!(
        "cargo:rustc-env={VERSION_OVERRIDE}={}",
        public_version(&version)
    );

    if !doc_only {
        emit_rpath(libtorch_lib.as_deref());
        emit_python_lib_dir();
    }
}

/// Find the libtorch library directory the way torch-sys does.
///
/// With `LIBTORCH_USE_PYTORCH` set, that is the `lib` directory of the `torch`
/// package. Otherwise it is the `lib` directory under `LIBTORCH_LIB` or, when
/// that is unset, under `LIBTORCH`. A libtorch that torch-sys downloads for
/// itself is out of reach.
fn locate_libtorch_lib() -> Option<PathBuf> {
    println!("cargo:rerun-if-env-changed={USE_PYTORCH}");
    println!("cargo:rerun-if-env-changed=LIBTORCH_LIB");
    println!("cargo:rerun-if-env-changed=LIBTORCH");

    if env::var_os(USE_PYTORCH).is_some() {
        return query_python(
            "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))",
        )
        .map(PathBuf::from);
    }
    env::var_os("LIBTORCH_LIB")
        .or_else(|| env::var_os("LIBTORCH"))
        .map(|root| PathBuf::from(root).join("lib"))
}

/// Run `code` in the Python that torch-sys asks, and return what it prints.
fn query_python(code: &str) -> Option<String> {
    let interpreter = if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        "python.exe"
    } else if env::var_os("VIRTUAL_ENV").is_some() {
        "python"
    } else {
        "python3"
    };
    let output = Command::new(interpreter).args(["-c", code]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let printed = String::from_utf8(output.stdout).ok()?;
    let printed = printed.trim();
    (!printed.is_empty()).then(|| printed.to_owned())
}

/// Read the libtorch version from the files that accompany the library.
///
/// `lib` is the library directory. A PyTorch wheel keeps `version.py` next to
/// it, and a standalone libtorch distribution keeps `build-version` there.
fn detect_version(lib: &Path) -> Option<String> {
    let root = lib.parent()?;
    let version_py = root.join("version.py");
    let build_version = root.join("build-version");

    // Upgrading torch in place rewrites these files without touching anything
    // else Cargo watches, and must not leave a stale version behind.
    println!("cargo:rerun-if-changed={}", version_py.display());
    println!("cargo:rerun-if-changed={}", build_version.display());

    if let Ok(source) = fs::read_to_string(version_py) {
        return parse_version_py(&source);
    }
    fs::read_to_string(build_version).ok()
}

/// Extract the value of `__version__` from the source of `torch/version.py`.
fn parse_version_py(source: &str) -> Option<String> {
    source.lines().find_map(|line| {
        let value = line
            .strip_prefix("__version__")?
            .trim_start()
            .strip_prefix('=')?;
        Some(value.trim().trim_matches(['\'', '"']).to_owned())
    })
}

/// Drop the local segment of a version: `2.15.0+cu129` becomes `2.15.0`.
///
/// The local segment names the accelerator a build targets. It does not change
/// the interface of libtorch, so it takes no part in the compatibility check.
fn public_version(version: &str) -> &str {
    let version = version.trim();
    version
        .split_once('+')
        .map_or(version, |(public, _)| public)
}

/// Tell the loader where to find libtorch at run time.
fn emit_rpath(libtorch_lib: Option<&Path>) {
    let python = env::var_os("CARGO_FEATURE_PYTHON").is_some();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    match (python, target_os.as_str()) {
        // The Python extension is installed at `site-packages/nicole/`, next
        // to `site-packages/torch/lib/`. A relative path keeps the wheel
        // relocatable and makes the extension share the libtorch that Python
        // itself loads.
        (true, "macos") => {
            println!("cargo:rustc-cdylib-link-arg=-Wl,-rpath,@loader_path/../torch/lib");
        }
        (true, "linux") => {
            println!("cargo:rustc-cdylib-link-arg=-Wl,-rpath,$ORIGIN/../torch/lib");
        }
        // Test binaries live in `target/`, far from any Python environment, so
        // they get the absolute path. `cargo test` then needs no loader
        // variable.
        (false, "macos" | "linux") => {
            if let Some(lib) = libtorch_lib {
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
            }
        }
        // Windows has no rpath. The dispatcher imports `torch` before the
        // extension, which leaves the libraries already loaded.
        _ => {}
    }
}

/// Put the directory of `pythonXY.lib` on the link path of the extension.
///
/// torch-sys compiles its Python bindings against `Python.h`, which on MSVC
/// names `pythonXY.lib` as a default library. PyO3 links the interpreter
/// through `raw-dylib` and never adds the directory holding that import
/// library, the `libs` directory of the base installation.
fn emit_python_lib_dir() {
    let python = env::var_os("CARGO_FEATURE_PYTHON").is_some();
    let msvc = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    if !(python && msvc) {
        return;
    }
    match query_python("import os, sys; print(os.path.join(sys.base_prefix, 'libs'))") {
        Some(libs) => println!("cargo:rustc-link-search=native={libs}"),
        None => println!(
            "cargo:warning=cannot locate the Python import library; \
             the link may not find pythonXY.lib"
        ),
    }
}
