# Copyright (C) 2025-2026 Changkai Zhang.
#
# This file is part of Nicole library.
#
# Nicole is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published
# by the Free Software Foundation, either version 3 of the License,
# or (at your option) any later version.
#
# Nicole is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Nicole. If not, see <https://www.gnu.org/licenses/>.


"""Integration tests for multi-component interactions in Nicole.

This module contains integration-level tests that verify correct behavior
when multiple tensor operations interact. These tests ensure that operations
compose correctly and maintain mathematical consistency properties across
the library.

Test Modules
------------
test_consistency.py
    Tests for algebraic consistency properties:
    - Identity contraction preservation (A ⊗ I = A)
    - Distributivity of contraction over addition
    - Scalar multiplication linearity
    - Permutation commutativity with contraction
    - Bilinearity of inner products

test_unitarity.py
    Tests for unitarity and orthogonality properties:
    - Isometry fusion-unfusion roundtrips (V† V A ≈ A)
    - Isometry linearity (V(A + B) = VA + VB)
    - Isometry scalar multiplication commutation
    - Conjugate self-contraction (<A|A> = ||A||²)
    - Phase correctness in SU(2) contractions

test_integration.py
    Tests for complex multi-operation workflows:
    - Composition of multiple contractions
    - Decomposition followed by reconstruction
    - Index manipulation with contractions
    - End-to-end tensor network algorithms
    - Cross-operation compatibility

test_spectrum.py
    Tests for physically correct eigenvalue spectra:
    - Two-site Heisenberg model under U(1) and SU(2) symmetry
    - Parameterized over spin-j to verify analytic eigenvalues
    - Two-site free-fermion hopping under U(1) and Z2 symmetry

test_propagation.py
    Tests for device argument propagation (accelerator required):
    - Explicit device= argument correctly forwarded in identity,
      isometry, isometry_n, oplus, diag, merge_axes, split_axis, decomp,
      contract, load_space
    - CPU default vs. accelerator (MPS/CUDA) disambiguation strategy
    - Skipped when no accelerator device is available

test_property.py
    Hypothesis-driven invariants over generated tensors:
    - Strategies producing indices and tensors for U1, Z2, SU2, and U1xSU2
    - Charge neutrality and dtype coherence of generated tensors
    - Round trips: permute, transpose, conj, clone, serialize
    - Norm preservation under permutation and zero-block trimming
    - Direct sum sector doubling, identity contraction, SVD reconstruction

Key Properties Tested
---------------------
- Gauge invariance in SU(2) tensor contractions
- Physical tensor equality (R@W) vs reduced space equality
- Charge conservation across operation sequences
- Numerical stability in operation chains
- Correctness of X-symbols and recoupling coefficients
- Physical spectrum correctness against analytic models
- Device argument propagation across all major operations
"""
