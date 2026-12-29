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

//! Error type of the Nicole engine.
//!
//! The prototype reports failures by raising built-in Python exceptions, and
//! its tests match on both the exception type and the message. The engine has
//! to raise the same exception with the same text, so [`Error`] is organized
//! by the Python exception a failure becomes: one variant per exception type
//! the prototype raises, each holding the message verbatim. The one addition is
//! [`Error::Overflow`], for the bounded integers of the engine.
//!
//! Two libraries fail on the engine's behalf, and their errors convert into
//! [`Error`] as the prototype sees them:
//!
//! - **yuzuha.** The prototype calls the Python bindings of yuzuha, which turn
//!   a [`yuzuha::YuzuhaError`] into a `ValueError` or a `RuntimeError` with a
//!   message of their own. The conversion here repeats theirs.
//! - **libtorch.** A [`tch::TchError`] becomes [`Error::Runtime`], the class of
//!   most exceptions torch raises, with libtorch's message stripped of its C++
//!   backtrace. A failure of a linear-algebra routine on its input, as a
//!   decomposition that does not converge, becomes [`Error::LinAlg`], which
//!   torch raises as `torch.linalg.LinAlgError`. torch raises a few other
//!   failures as other classes, such as `IndexError` for a dimension out of
//!   range, which the engine reports as [`Error::Runtime`] all the same.
//!
//! The conversion into a Python exception belongs to the PyO3 layer. This
//! module stays free of Python so the core of the crate can be tested without
//! an interpreter.

/// A failure of an engine operation, classified by the Python exception that
/// the prototype raises for it.
///
/// The message of every variant is the prototype's message, character for
/// character. `Display` prints it unchanged.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum Error {
    /// An argument has the right type but an unacceptable value. Raised in
    /// Python as `ValueError`.
    #[error("{0}")]
    Value(String),

    /// An argument has the wrong type. Raised in Python as `TypeError`.
    #[error("{0}")]
    Type(String),

    /// A lookup by key found nothing. Raised in Python as `KeyError`.
    #[error("{0}")]
    Key(String),

    /// A position is out of range. Raised in Python as `IndexError`.
    #[error("{0}")]
    Index(String),

    /// An operation failed for a reason no other variant describes. Raised in
    /// Python as `RuntimeError`.
    #[error("{0}")]
    Runtime(String),

    /// A division by zero. Raised in Python as `ZeroDivisionError`.
    #[error("{0}")]
    ZeroDivision(String),

    /// A linear-algebra routine failed on its input, as a decomposition that
    /// does not converge. Raised in Python as `torch.linalg.LinAlgError`.
    #[error("{0}")]
    LinAlg(String),

    /// An integer left the range the engine represents it in. Raised in Python
    /// as `OverflowError`.
    ///
    /// Python integers are unbounded, so the prototype never fails this way:
    /// this is the one variant whose message is the engine's own.
    #[error("{0}")]
    Overflow(String),
}

impl Error {
    /// The message of the error, as the prototype words it.
    #[must_use]
    pub fn message(&self) -> &str {
        match self {
            Self::Value(message)
            | Self::Type(message)
            | Self::Key(message)
            | Self::Index(message)
            | Self::Runtime(message)
            | Self::ZeroDivision(message)
            | Self::LinAlg(message)
            | Self::Overflow(message) => message,
        }
    }
}

/// Classifies and words a yuzuha error as the Python bindings of yuzuha do.
impl From<yuzuha::YuzuhaError> for Error {
    fn from(error: yuzuha::YuzuhaError) -> Self {
        use yuzuha::YuzuhaError as Y;
        match error {
            Y::InvalidSpin(j) => Self::Value(format!("Invalid spin value: {j}")),
            Y::InvalidMagneticNumber { j, m } => {
                Self::Value(format!("Invalid magnetic number {m} for spin {j}"))
            }
            Y::InvalidCGTSpec(message) => Self::Value(format!("Invalid CGSpec: {message}")),
            Y::TriangleViolation(j1, j2, j3) => Self::Value(format!(
                "Triangle inequality violation: j1={j1}, j2={j2}, j3={j3}"
            )),
            Y::InvalidContraction(message) => {
                Self::Value(format!("Invalid contraction: {message}"))
            }
            Y::CacheError(message) => Self::Runtime(format!("Cache error: {message}")),
            Y::IndexOutOfBounds(..) => Self::Index(error.to_string()),
            other => Self::Runtime(format!("Yuzuha error: {other}")),
        }
    }
}

/// The start of the backtrace libtorch appends to the message of an exception.
const BACKTRACE: &str = "\nException raised from ";

/// The function of libtorch that raises every `torch.linalg.LinAlgError`,
/// which the backtrace names first.
const LINALG_CHECK: &str = "_linalg_check_errors ";

/// Keeps the message of a libtorch exception and drops its C++ backtrace, as
/// torch's Python layer shows it.
///
/// libtorch reports its failures to `tch` as text alone. An exception raised
/// from `_linalg_check_errors` is the one torch raises as
/// `torch.linalg.LinAlgError`, and becomes [`Error::LinAlg`].
impl From<tch::TchError> for Error {
    fn from(error: tch::TchError) -> Self {
        match error {
            tch::TchError::Torch(message) => match message.split_once(BACKTRACE) {
                Some((head, origin)) if origin.starts_with(LINALG_CHECK) => {
                    Self::LinAlg(head.to_owned())
                }
                Some((head, _)) => Self::Runtime(head.to_owned()),
                None => Self::Runtime(message),
            },
            other => Self::Runtime(other.to_string()),
        }
    }
}

/// Result type of engine operations.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;

    /// One error of each variant, all carrying the same message.
    fn every_variant(message: &str) -> [Error; 8] {
        [
            Error::Value(message.to_owned()),
            Error::Type(message.to_owned()),
            Error::Key(message.to_owned()),
            Error::Index(message.to_owned()),
            Error::Runtime(message.to_owned()),
            Error::ZeroDivision(message.to_owned()),
            Error::LinAlg(message.to_owned()),
            Error::Overflow(message.to_owned()),
        ]
    }

    #[test]
    fn display_is_the_message_verbatim() {
        // Punctuation, quotes, and braces must survive: the prototype's tests
        // match on the exact text.
        let message = "Sector charge 3 not in index {0, 1}: expected 'OUT'";
        for error in every_variant(message) {
            assert_eq!(error.to_string(), message);
        }
    }

    #[test]
    fn message_is_the_text_the_error_was_built_with() {
        for error in every_variant("axis 4 out of range") {
            assert_eq!(error.message(), "axis 4 out of range");
        }
    }

    #[test]
    fn an_empty_message_is_preserved() {
        for error in every_variant("") {
            assert_eq!(error.message(), "");
            assert_eq!(error.to_string(), "");
        }
    }

    #[test]
    fn variants_with_the_same_message_stay_distinct() {
        // The variant decides the Python exception type, so it is part of the
        // identity of an error.
        let errors = every_variant("same text");
        for (i, left) in errors.iter().enumerate() {
            for (j, right) in errors.iter().enumerate() {
                assert_eq!(left == right, i == j);
            }
        }
    }

    #[test]
    fn errors_cross_threads_and_convert_to_boxed_errors() {
        fn assert_send_sync<T: Send + Sync + 'static>() {}
        assert_send_sync::<Error>();

        let boxed: Box<dyn std::error::Error> = Box::new(Error::Value("boxed".to_owned()));
        assert_eq!(boxed.to_string(), "boxed");
    }

    #[test]
    fn yuzuha_errors_read_as_the_python_bindings_word_them() {
        use yuzuha::YuzuhaError as Y;
        let cases = [
            (
                Y::InvalidSpin(-1),
                Error::Value("Invalid spin value: -1".to_owned()),
            ),
            (
                Y::InvalidMagneticNumber { j: 1, m: 3 },
                Error::Value("Invalid magnetic number 3 for spin 1".to_owned()),
            ),
            (
                Y::InvalidCGTSpec("bad".to_owned()),
                Error::Value("Invalid CGSpec: bad".to_owned()),
            ),
            (
                Y::TriangleViolation(1, 1, 4),
                Error::Value("Triangle inequality violation: j1=1, j2=1, j3=4".to_owned()),
            ),
            (
                Y::InvalidContraction("axes".to_owned()),
                Error::Value("Invalid contraction: axes".to_owned()),
            ),
            (
                Y::CacheError("locked".to_owned()),
                Error::Runtime("Cache error: locked".to_owned()),
            ),
            (
                Y::IndexOutOfBounds(5, 3),
                Error::Index("Edge index 5 out of bounds (number of edges: 3)".to_owned()),
            ),
            (
                Y::IncompatibleEdges(1, 2),
                Error::Runtime(
                    "Yuzuha error: Incompatible edge spins for contraction: J1=1, J2=2".to_owned(),
                ),
            ),
        ];
        for (error, expected) in cases {
            assert_eq!(Error::from(error), expected);
        }
    }

    #[test]
    fn torch_errors_keep_the_message_of_libtorch_without_its_backtrace() {
        let error = tch::TchError::Torch(
            "shape mismatch: [2] vs [3]\nException raised from check at Foo.h:13 (most recent \
             call first):\nframe #0: c10::Error::Error"
                .to_owned(),
        );
        assert_eq!(
            Error::from(error),
            Error::Runtime("shape mismatch: [2] vs [3]".to_owned())
        );
        let bare = tch::TchError::Torch("no backtrace".to_owned());
        assert_eq!(Error::from(bare), Error::Runtime("no backtrace".to_owned()));
    }

    #[test]
    fn torch_errors_from_the_linalg_check_are_linalg_errors() {
        let error = tch::TchError::Torch(
            "linalg.svd: The algorithm failed to converge (error code: 2).\nException raised \
             from _linalg_check_errors at BatchLinearAlgebra.cpp:1664 (most recent call \
             first):\nframe #0: c10::Error::Error"
                .to_owned(),
        );
        assert_eq!(
            Error::from(error),
            Error::LinAlg(
                "linalg.svd: The algorithm failed to converge (error code: 2).".to_owned()
            )
        );
        // A function that merely starts with the same name is another origin.
        let other = tch::TchError::Torch(
            "failed\nException raised from _linalg_check_errors_v2 at Foo.cpp:1".to_owned(),
        );
        assert_eq!(Error::from(other), Error::Runtime("failed".to_owned()));
    }

    #[test]
    fn a_real_non_convergence_of_libtorch_is_a_linalg_error() {
        let nan = tch::Tensor::full([3, 3], f64::NAN, (tch::Kind::Double, tch::Device::Cpu));
        let Err(error) = nan.f_linalg_eigh("L") else {
            panic!("the eigendecomposition of NaN converged");
        };
        let Error::LinAlg(message) = Error::from(error) else {
            panic!("not a linalg error");
        };
        assert!(message.starts_with("linalg.eigh: The algorithm failed to converge"));
        assert!(!message.contains('\n'));
    }

    #[test]
    fn other_tch_errors_keep_their_display() {
        let error = tch::TchError::Kind("unsupported kind".to_owned());
        let message = error.to_string();
        assert_eq!(Error::from(error), Error::Runtime(message));
    }

    #[test]
    fn result_alias_carries_the_engine_error() {
        fn fail() -> Result<()> {
            Err(Error::Index("out of range".to_owned()))
        }
        assert_eq!(fail(), Err(Error::Index("out of range".to_owned())));
    }
}
