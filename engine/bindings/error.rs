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

//! Conversion of engine errors into the Python exceptions of the prototype.

use pyo3::PyErr;
use pyo3::exceptions::{
    PyIndexError, PyKeyError, PyOverflowError, PyRuntimeError, PyTypeError, PyValueError,
    PyZeroDivisionError,
};

use crate::Error;

pyo3::import_exception!(torch.linalg, LinAlgError);

impl From<Error> for PyErr {
    fn from(error: Error) -> Self {
        match error {
            Error::Value(message) => PyValueError::new_err(message),
            Error::Type(message) => PyTypeError::new_err(message),
            Error::Key(message) => PyKeyError::new_err(message),
            Error::Index(message) => PyIndexError::new_err(message),
            Error::Runtime(message) => PyRuntimeError::new_err(message),
            Error::ZeroDivision(message) => PyZeroDivisionError::new_err(message),
            Error::LinAlg(message) => LinAlgError::new_err(message),
            Error::Overflow(message) => PyOverflowError::new_err(message),
        }
    }
}
