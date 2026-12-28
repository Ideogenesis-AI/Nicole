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


"""Physical space and operator construction for quantum many-body systems."""

from __future__ import annotations

import math
from typing import Any

import torch

# isort: off
from .symmetry import U1Group, Z2Group, SU2Group, ProductGroup
# isort: on

from .blocks import BlockKey
from .index import Direction, Index, Sector
from .symmetry import delegate as dg
from .tensor import Tensor


def load_space(
    preset: str,
    preserv: str,
    option: dict[str, Any] | None = None
) -> tuple[Index, dict[str, Tensor | Index]]:
    """Load physical space and operators for quantum many-body systems.

    Parameters
    ----------
    preset : str
        System preset: "Spin" for bosonic spin systems, "Ferm" for spinless fermions,
        "Band" for spinful fermions in conduction band
    preserv : str
        Symmetry to preserve:
        - "U1" for U(1) charge conservation
        - "SU2" for full SU(2) spin rotation (Spin only)
        - "Z2" for Z2 parity
        - "Z2,U1" for Z2 parity + U1 spin (Band only)
        - "U1,U1" for U1 particle number + U1 spin (Band only)
        - "U1,SU2" for U1 particle number + full SU(2) spin (Band only)
        - "Z2,SU2" for Z2 parity + full SU(2) spin (Band only)
    option : dict, optional
        Additional options specific to the system:
        - For "Spin": {"J": float} where J is the total spin (half-integer)
        - For "Ferm": No options required for spinless fermions
        - For "Band": No options required for spinful fermions

    Returns
    -------
    Spc : Index
        Physical space index containing all sectors of the local Hilbert space
    Op : dict[str, Tensor | Index]
        Dictionary of operators and indices.

    Description
    -----------
    For spin systems with U(1): {"Sp", "Sm", "Sz", "vac"}
    - Sz: 2-index tensor (IN, OUT) - charge neutral
    - Sp: 3-index tensor (IN, OUT, auxiliary) - charge neutral with auxiliary index
    - Sm: 3-index tensor (IN, OUT, auxiliary) - charge neutral with auxiliary index
    - vac: Index representing trivial vacuum space with charge 0

    For spin systems with SU(2): {"S", "vac"}
    - S: 3-index tensor (IN, OUT, auxiliary) - rank-1 spherical tensor (spin operator)
        Stores the reduced matrix element split as:
        data block = sqrt(J(J+1)), Bridge weight = sqrt(2J+1)
    - vac: Index representing trivial vacuum space with charge 0

    For spinless fermion systems: {"F", "Z", "vac"}
    - F: 3-index tensor (IN, OUT, auxiliary) - annihilation operator, charge neutral
    - Z: 2-index tensor (IN, OUT) - Jordan-Wigner string, charge neutral
    - vac: Index representing trivial vacuum space with charge 0

    For spinful fermion (Band) systems with U(1)xU(1) or Z2xU(1):
        {"F_up", "F_dn", "Z", "Sz", "Sp", "Sm", "vac"}
    - F_up: 3-index tensor (IN, OUT, auxiliary) - spin-up annihilation operator
    - F_dn: 3-index tensor (IN, OUT, auxiliary) - spin-down annihilation operator
    - Z: 2-index tensor (IN, OUT) - Jordan-Wigner string
    - Sz: 2-index tensor (IN, OUT) - spin z-component
    - Sp: 3-index tensor (IN, OUT, auxiliary) - spin raising operator
    - Sm: 3-index tensor (IN, OUT, auxiliary) - spin lowering operator
    - vac: Index representing trivial vacuum space

    For spinful fermion (Band) systems with U(1)xSU(2) or Z2xSU(2): {"F", "Z", "S", "vac"}
    - F: 3-index tensor (IN, OUT, auxiliary) - rank-1/2 fermionic annihilation operator
        Stores the reduced matrix element split as:
        data block = 1.0, Bridge weight = sqrt(2)
        Full RME: ⟨j'||F||j⟩ = sqrt(2) for all transitions
    - Z: 2-index tensor (IN, OUT) - Jordan-Wigner string (scalar, rank-0)
    - S: 3-index tensor (IN, OUT, auxiliary) - rank-1 spin tensor
        Stores the reduced matrix element split as:
        data block = sqrt(3/4), Bridge weight = sqrt(2)
        Full RME: ⟨J=1/2||T^1||J=1/2⟩ = sqrt(3/2)
    - vac: Index representing trivial vacuum space

    Raises
    ------
    ValueError
        If `preset` or `preserv` are not supported, or if required options are missing
        or out of range.
    TypeError
        If option `J` is not an `int` or `float`.

    Examples
    --------
    >>> # Create spin-1/2 system with U(1) symmetry
    >>> Spc, Op = load_space("Spin", "U1", {"J": 0.5})
    >>> Spc.dim  # 2 states: m_z = -1/2, +1/2
    2
    >>> list(Op.keys())
    ['Sp', 'Sm', 'Sz', 'vac']

    >>> # Create spin-1 system
    >>> Spc, Op = load_space("Spin", "U1", {"J": 1.0})
    >>> Spc.dim  # 3 states: m_z = -1, 0, +1
    3

    >>> # Create spin-1/2 system with full SU(2) symmetry
    >>> Spc, Op = load_space("Spin", "SU2", {"J": 0.5})
    >>> Spc.dim       # 1 multiplet (multiplicity space)
    1
    >>> Spc.num_states  # 2 physical states: m_z = ±1/2
    2
    >>> list(Op.keys())
    ['S', 'vac']

    >>> # Create spinless fermion system with U(1) symmetry
    >>> Spc, Op = load_space("Ferm", "U1")
    >>> Spc.dim  # 2 states: |0⟩, |1⟩
    2
    >>> list(Op.keys())
    ['F', 'Z', 'vac']

    >>> # Create spinful fermion system with U(1)xU(1) symmetry
    >>> Spc, Op = load_space("Band", "U1,U1")
    >>> Spc.dim  # 4 states: |0⟩, |↑⟩, |↓⟩, |↑↓⟩
    4
    >>> list(Op.keys())
    ['F_up', 'F_dn', 'Z', 'Sz', 'Sp', 'Sm', 'vac']

    >>> # Create spinful fermion system with U(1)xSU(2) symmetry
    >>> Spc, Op = load_space("Band", "U1,SU2")
    >>> Spc.dim       # 3 multiplets: |0⟩, {|↑⟩,|↓⟩}, |↑↓⟩
    3
    >>> Spc.num_states  # 4 physical states
    4
    >>> list(Op.keys())
    ['F', 'Z', 'S', 'vac']
    """
    if option is None:
        option = {}

    if preset == "Spin":
        return _load_spin_space(preserv, option)
    elif preset == "Ferm":
        return _load_ferm_space(preserv, option)
    elif preset == "Band":
        return _load_band_space(preserv, option)
    else:
        raise ValueError(
            f"Unsupported system preset '{preset}'. Supported types: 'Spin', 'Ferm', 'Band'."
        )


def _get_device(option: dict[str, Any]) -> torch.device:
    """Return the device specified in option, defaulting to torch.get_default_device()."""
    device = option.get("device", None)
    if device is None:
        device = torch.get_default_device()
    return torch.device(device)


def _load_spin_space(
    preserv: str, option: dict[str, Any]
) -> tuple[Index, dict[str, Tensor | Index]]:
    """Load spin space and operators.

    Parameters
    ----------
    preserv : str
        Symmetry to preserve: "U1" or "SU2"
    option : dict
        Options including "J" (total spin)

    Returns
    -------
    Spc : Index
        Physical space index for spin
    Op : dict[str, Tensor | Index]
        Spin operators and indices
    """
    if preserv == "U1":
        return _load_spin_u1(option)
    elif preserv == "SU2":
        return _load_spin_su2(option)
    else:
        raise ValueError(f"Unsupported symmetry '{preserv}' for Spin. Supported: 'U1', 'SU2'.")


def _validate_spin_J(option: dict[str, Any]) -> float:
    """Validate and return J from option dict. Shared by U1 and SU2 spin loaders."""
    if "J" not in option:
        raise ValueError("Option 'J' (total spin) is required for Spin systems.")

    J = option["J"]

    # Validate J is a half-integer
    if not isinstance(J, (int, float)):
        raise TypeError(f"J must be a number, got {type(J)}")
    if J < 0:
        raise ValueError(f"J must be non-negative, got {J}")
    if not (2 * float(J)).is_integer():
        raise ValueError(f"J must be a half-integer (0, 0.5, 1, 1.5, ...), got {J}")
    return float(J)


def _load_spin_u1(option: dict[str, Any]) -> tuple[Index, dict[str, Tensor | Index]]:
    """Load spin space and operators with U(1) symmetry.

    Parameters
    ----------
    option : dict
        Options including "J" (total spin)

    Returns
    -------
    Spc : Index
        Physical space index for spin (2J+1 sectors, one per m_z value)
    Op : dict[str, Tensor | Index]
        Spin operators and indices {Sp, Sm, Sz, vac}
    """
    device = _get_device(option)
    J = _validate_spin_J(option)

    # Create physical space index
    # For spin-J system: m_z ranges from -J to J in steps of 1
    # Each m_z value is a separate sector with dimension 1
    # Note: U1Group requires integer charges, so we use 2*m_z as the charge
    # This maps spin-1/2 (m_z = ±0.5) to charges ±1, spin-1 (m_z = -1,0,1) to charges -2,0,2, etc.
    group = U1Group()
    sectors = []

    # Generate all m_z values: -J, -J+1, ..., J-1, J
    m_z = -J
    while m_z <= J + 1e-10:  # Small tolerance for float comparison
        # For U1 symmetry, charge is 2*m_z (integer)
        charge = round(2 * m_z)
        # Each state has dimension 1
        sectors.append(Sector(charge=charge, dim=1))
        m_z += 1.0

    Spc = Index(
        direction=Direction.IN,
        group=group,
        sectors=tuple(sectors)
    )

    # Create operators
    Op: dict[str, Tensor | Index] = {}

    # Build S^z operator (diagonal)
    # S^z |m_z⟩ = m_z |m_z⟩
    Sz_data: dict[BlockKey, torch.Tensor] = {}
    for sector in sectors:
        assert isinstance(sector.charge, int)
        charge = sector.charge
        m_z = charge / 2.0  # Convert back from 2*m_z to m_z
        # Block key: (charge_in, charge_out) = (charge, charge) for diagonal
        key: BlockKey = (charge, charge)
        # Value is m_z (1x1 matrix)
        Sz_data[key] = torch.tensor([[m_z]], dtype=torch.float64)

    Op["Sz"] = Tensor(
        indices=(Spc, Spc.flip()),
        itags=("_init_", "_init_"),
        data=Sz_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)

    # Build S^+ operator (raising operator)
    # S^+ |m_z⟩ = sqrt(J(J+1) - m_z(m_z+1)) |m_z+1⟩
    # With directions (IN, OUT, OUT): first index is output, second is input
    # Block (q_out, q_in, q_aux) represents ⟨m_z_out| S^+ |m_z_in⟩
    # Charge conservation: -q_out + q_in + q_aux = 0
    # For S^+: input m_z (charge 2*m_z), output m_z+1 (charge 2*m_z+2)
    # So: -(2*m_z+2) + 2*m_z + q_aux = 0 → q_aux = +2
    aux_plus = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=2, dim=1),)
    )

    Sp_data: dict[BlockKey, torch.Tensor] = {}
    for i, sector in enumerate(sectors[:-1]):  # Exclude highest m_z
        assert isinstance(sector.charge, int)
        charge = sector.charge  # input charge (2*m_z)
        charge_next = sectors[i + 1].charge  # output charge (2*m_z+2)
        m_z = charge / 2.0  # input m_z value

        # Matrix element: -⟨m_z+1| S^+ |m_z⟩ / sqrt(2)
        # Additional minus sign for spherical tensor component convention
        # Scaled by 1/sqrt(2) so that S^+S^- + S^-S^+ = S_x^2 + S_y^2
        coeff = -math.sqrt(J * (J + 1) - m_z * (m_z + 1)) / math.sqrt(2.0)

        # Block key: (charge_out, charge_in, charge_aux)
        key = (charge_next, charge, 2)
        Sp_data[key] = torch.tensor([[[coeff]]], dtype=torch.float64)

    Op["Sp"] = Tensor(
        indices=(Spc, Spc.flip(), aux_plus),
        itags=("_init_", "_init_", "_aux_"),
        data=Sp_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)

    # Build S^- operator (lowering operator)
    # S^- |m_z⟩ = sqrt(J(J+1) - m_z(m_z-1)) |m_z-1⟩
    # With directions (IN, OUT, OUT): first index is output, second is input
    # Block (q_out, q_in, q_aux) represents ⟨m_z_out| S^- |m_z_in⟩
    # Charge conservation: -q_out + q_in + q_aux = 0
    # For S^-: input m_z (charge 2*m_z), output m_z-1 (charge 2*m_z-2)
    # So: -(2*m_z-2) + 2*m_z + q_aux = 0 → q_aux = -2
    aux_minus = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=-2, dim=1),)
    )

    Sm_data: dict[BlockKey, torch.Tensor] = {}
    for i, sector in enumerate(sectors[1:], start=1):  # Exclude lowest m_z
        assert isinstance(sector.charge, int)
        charge = sector.charge  # input charge (2*m_z)
        charge_prev = sectors[i - 1].charge  # output charge (2*m_z-2)
        m_z = charge / 2.0  # input m_z value

        # Matrix element: ⟨m_z-1| S^- |m_z⟩ / sqrt(2)
        # Scaled by 1/sqrt(2) so that S^+S^- + S^-S^+ = S_x^2 + S_y^2
        coeff = math.sqrt(J * (J + 1) - m_z * (m_z - 1)) / math.sqrt(2.0)

        # Block key: (charge_out, charge_in, charge_aux)
        key = (charge_prev, charge, -2)
        Sm_data[key] = torch.tensor([[[coeff]]], dtype=torch.float64)

    Op["Sm"] = Tensor(
        indices=(Spc, Spc.flip(), aux_minus),
        itags=("_init_", "_init_", "_aux_"),
        data=Sm_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)

    # Create vacuum index (trivial space with charge 0)
    vac_index = Index(
        direction=Direction.IN,
        group=group,
        sectors=(Sector(charge=0, dim=1),)
    )
    Op["vac"] = vac_index

    return Spc, Op


def _load_spin_su2(option: dict[str, Any]) -> tuple[Index, dict[str, Tensor | Index]]:
    """Load spin space and operators with full SU(2) symmetry.

    Under SU(2) the full spin-J multiplet forms a single irreducible sector.
    Operators are stored as reduced matrix elements (Wigner-Eckart theorem);
    the full matrix element is recovered externally via Clebsch-Gordan coefficients.

    The reduced matrix element of the rank-1 spherical tensor T^1 is split as:
        ⟨J||T^1||J⟩ = sqrt(J(J+1)(2J+1))
                     = sqrt(J(J+1))        [stored in data block]
                       × sqrt(2J+1)        [stored in Bridge weight]

    Parameters
    ----------
    option : dict
        Options including "J" (total spin)

    Returns
    -------
    Spc : Index
        Physical space index: one sector (charge=2J, dim=1); Spc.num_states = 2J+1
    Op : dict[str, Tensor | Index]
        {"S": rank-1 spin tensor, "vac": vacuum Index}
    """
    device = _get_device(option)
    J = _validate_spin_J(option)
    two_J = round(2 * J)

    group = SU2Group()

    # Physical space: single irrep labeled by 2J, multiplicity 1.
    # Spc.dim = 1 (one multiplet), Spc.num_states = 2J+1 (physical states).
    Spc = Index(
        direction=Direction.IN,
        group=group,
        sectors=(Sector(charge=two_J, dim=1),)
    )

    # Auxiliary index carrying the rank-1 (spin-1) tensor character.
    aux_S = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=2, dim=1),)
    )

    directions = [Direction.IN, Direction.OUT, Direction.OUT]

    S_data: dict = {}
    S_intw: dict = {}

    if J > 0:
        # Charge conservation forbids the block (0, 0, 2) for J=0, since
        # fuse_channels(0, 0, 2) = (2,) which does not contain neutral 0.
        key = (two_J, two_J, 2)

        # Bridge weight = sqrt(2J+1); data value = sqrt(J(J+1)).
        # Together: full RME = sqrt(J(J+1)) * sqrt(2J+1) = sqrt(J(J+1)(2J+1)).
        bridge_weights = torch.sqrt(torch.tensor(
            [[2 * J + 1]], dtype=torch.float64
        ))
        S_intw[key] = dg.Bridge.from_block(
            group, key, directions, weights=bridge_weights, dtype=torch.float64
        )

        # Block shape: (dim_out, dim_in, dim_aux, num_components) = (1, 1, 1, 1).
        S_data[key] = torch.sqrt(torch.tensor(
            [[[[J * (J + 1)]]]], dtype=torch.float64
        ))

    Op: dict = {}
    Op["S"] = Tensor(
        indices=(Spc, Spc.flip(), aux_S),
        itags=("_init_", "_init_", "_aux_"),
        data=S_data,
        intw=S_intw,
        dtype=torch.float64,
        label="Operator"
    ).to(device)

    vac_index = Index(
        direction=Direction.IN,
        group=group,
        sectors=(Sector(charge=0, dim=1),)
    )
    Op["vac"] = vac_index

    return Spc, Op


def _load_ferm_space(
    preserv: str, option: dict[str, Any]
) -> tuple[Index, dict[str, Tensor | Index]]:
    """Load spinless fermion space and operators.

    Parameters
    ----------
    preserv : str
        Symmetry to preserve: "U1" or "Z2"
    option : dict
        Options (none required for spinless fermions)

    Returns
    -------
    Spc : Index
        Physical space index for spinless fermion (2 states: empty and occupied)
    Op : dict[str, Tensor | Index]
        Fermionic operators and indices {F, Z, vac}
        - F: annihilation operator (3-index tensor)
        - Z: Jordan-Wigner string operator (2-index tensor)
        - vac: vacuum index (trivial space)
    """
    if preserv == "U1":
        return _load_ferm_u1(option)
    elif preserv == "Z2":
        return _load_ferm_z2(option)
    else:
        raise ValueError(f"Unsupported symmetry '{preserv}' for Ferm. Supported: 'U1', 'Z2'.")


def _load_ferm_u1(option: dict[str, Any]) -> tuple[Index, dict[str, Tensor | Index]]:
    """Load spinless fermion space with U(1) symmetry.

    For spinless fermions (half-filling at charge 0):
    - |0⟩: empty state, charge = -1
    - |1⟩: occupied state, charge = 1

    Returns F (annihilation) and Z (Jordan-Wigner string) operators.
    """
    device = _get_device(option)
    group = U1Group()

    # Create physical space: two sectors for |0⟩ and |1⟩
    sectors = [
        Sector(charge=-1, dim=1),  # |0⟩: empty state
        Sector(charge=1, dim=1),   # |1⟩: occupied state
    ]

    Spc = Index(
        direction=Direction.IN,
        group=group,
        sectors=tuple(sectors)
    )

    Op: dict[str, Tensor | Index] = {}

    # Build F operator (annihilation operator)
    # F|1⟩ = |0⟩, F|0⟩ = 0
    # This is a 3-index tensor with directions (IN, OUT, OUT)
    # Charge conservation: (+1)*q₀ + (-1)*q₁ + (-1)*q₂ = 0
    # For ⟨0|F|1⟩: q₀=-1 (out), q₁=1 (in), q₂=?
    # (+1)*(-1) + (-1)*(1) + (-1)*q₂ = 0 → q₂ = -2

    aux_F = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=-2, dim=1),)
    )

    F_data: dict[BlockKey, torch.Tensor] = {}
    # Matrix element: ⟨0|F|1⟩ = 1
    # Block key: (q_out, q_in, q_aux) = (-1, 1, -2)
    F_data[(-1, 1, -2)] = torch.tensor([[[1.0]]], dtype=torch.float64)

    F = Tensor(
        indices=(Spc, Spc.flip(), aux_F),
        itags=("_init_", "_init_", "_aux_"),
        data=F_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)
    F.normalize_sectors()
    Op["F"] = F

    # Build Z operator (Jordan-Wigner string / Z-string)
    # Z|0⟩ = |0⟩, Z|1⟩ = -|1⟩
    # This is a diagonal 2-index tensor
    Z_data: dict[BlockKey, torch.Tensor] = {}
    Z_data[(-1, -1)] = torch.tensor([[1.0]], dtype=torch.float64)   # ⟨0|Z|0⟩ = 1
    Z_data[(1, 1)] = torch.tensor([[-1.0]], dtype=torch.float64)    # ⟨1|Z|1⟩ = -1

    Op["Z"] = Tensor(
        indices=(Spc, Spc.flip()),
        itags=("_init_", "_init_"),
        data=Z_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)

    # Create vacuum index (trivial space with charge 0)
    vac_index = Index(
        direction=Direction.IN,
        group=group,
        sectors=(Sector(charge=0, dim=1),)
    )
    Op["vac"] = vac_index

    return Spc, Op


def _load_ferm_z2(option: dict[str, Any]) -> tuple[Index, dict[str, Tensor | Index]]:
    """Load spinless fermion space with Z2 symmetry.

    For spinless fermions:
    - |0⟩: empty state, parity = 0 (even)
    - |1⟩: occupied state, parity = 1 (odd)

    Returns F (annihilation) and Z (Jordan-Wigner string) operators.
    """
    device = _get_device(option)
    group = Z2Group()

    # Create physical space: two sectors for |0⟩ and |1⟩
    sectors = [
        Sector(charge=0, dim=1),  # |0⟩: empty state, even parity
        Sector(charge=1, dim=1),  # |1⟩: occupied state, odd parity
    ]

    Spc = Index(
        direction=Direction.IN,
        group=group,
        sectors=tuple(sectors)
    )

    Op: dict[str, Tensor | Index] = {}

    # Build F operator (annihilation operator)
    # F|1⟩ = |0⟩, F|0⟩ = 0
    # This is a 3-index tensor (IN, OUT, auxiliary)
    # Charge conservation (mod 2): -q_out + q_in + q_aux = 0 (mod 2)
    # For F: input parity 1 → output parity 0
    # -0 + 1 + q_aux = 0 (mod 2) → q_aux = -1 (mod 2) = 1

    aux_F = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=1, dim=1),)
    )

    F_data: dict[BlockKey, torch.Tensor] = {}
    # Matrix element: ⟨0|F|1⟩ = 1
    # Block key: (parity_out, parity_in, parity_aux) = (0, 1, 1)
    F_data[(0, 1, 1)] = torch.tensor([[[1.0]]], dtype=torch.float64)

    F = Tensor(
        indices=(Spc, Spc.flip(), aux_F),
        itags=("_init_", "_init_", "_aux_"),
        data=F_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)
    F.normalize_sectors()
    Op["F"] = F

    # Build Z operator (Jordan-Wigner string / Z-string)
    # Z|0⟩ = |0⟩, Z|1⟩ = -|1⟩
    # This is a diagonal 2-index tensor
    Z_data: dict[BlockKey, torch.Tensor] = {}
    Z_data[(0, 0)] = torch.tensor([[1.0]], dtype=torch.float64)   # ⟨0|Z|0⟩ = 1
    Z_data[(1, 1)] = torch.tensor([[-1.0]], dtype=torch.float64)  # ⟨1|Z|1⟩ = -1

    Op["Z"] = Tensor(
        indices=(Spc, Spc.flip()),
        itags=("_init_", "_init_"),
        data=Z_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)

    # Create vacuum index (trivial space with parity 0)
    vac_index = Index(
        direction=Direction.IN,
        group=group,
        sectors=(Sector(charge=0, dim=1),)
    )
    Op["vac"] = vac_index

    return Spc, Op


def _load_band_space(
    preserv: str, option: dict[str, Any]
) -> tuple[Index, dict[str, Tensor | Index]]:
    """Load spinful fermion (Band) space and operators.

    Parameters
    ----------
    preserv : str
        Symmetry to preserve: "U1,U1", "Z2,U1", "U1,SU2", or "Z2,SU2"
    option : dict
        Options (none required for Band systems)

    Returns
    -------
    Spc : Index
        Physical space index for spinful fermion (4 states: empty, up, down, doubly occupied)
    Op : dict[str, Tensor | Index]
        Fermionic and spin operators
    """
    # Normalize: remove spaces for comparison
    preserv_normalized = preserv.replace(" ", "")

    if preserv_normalized == "U1,U1":
        return _load_band_u1u1(option)
    elif preserv_normalized == "Z2,U1":
        return _load_band_z2u1(option)
    elif preserv_normalized == "U1,SU2":
        return _load_band_u1su2(option)
    elif preserv_normalized == "Z2,SU2":
        return _load_band_z2su2(option)
    else:
        raise ValueError(
            f"Unsupported symmetry '{preserv}' for Band. "
            f"Supported: 'U1,U1', 'Z2,U1', 'U1,SU2', 'Z2,SU2'."
        )


def _load_band_u1u1(option: dict[str, Any]) -> tuple[Index, dict[str, Tensor | Index]]:
    """Load spinful fermion space with U(1)xU(1) symmetry (particle number, spin).

    States (half-filling at charge 0):
    - |0⟩: empty, charge = (-1, 0)
    - |↑⟩: spin-up, charge = (0, 1)  [2*Sz = 1]
    - |↓⟩: spin-down, charge = (0, -1)  [2*Sz = -1]
    - |↑↓⟩: doubly occupied, charge = (1, 0)
    """
    device = _get_device(option)
    group = ProductGroup([U1Group(), U1Group()])

    # Create physical space: four sectors
    # Order: |0⟩, |↓⟩, |↑⟩, |↑↓⟩ (sorted by charge for consistency)
    sectors = [
        Sector(charge=(-1, 0), dim=1),   # |0⟩: empty
        Sector(charge=(0, -1), dim=1),   # |↓⟩: spin-down
        Sector(charge=(0, 1), dim=1),    # |↑⟩: spin-up
        Sector(charge=(1, 0), dim=1),    # |↑↓⟩: doubly occupied
    ]

    Spc = Index(
        direction=Direction.IN,
        group=group,
        sectors=tuple(sectors)
    )

    Op: dict[str, Tensor | Index] = {}

    # Build F_up operator (annihilates spin-up electron)
    # F_up|↑⟩ = |0⟩, F_up|↑↓⟩ = |↓⟩
    # Directions (IN, OUT, OUT): (+1)*q₀ + (-1)*q₁ + (-1)*q₂ = 0
    # For |↑⟩ → |0⟩: q₀=(-1,0), q₁=(0,1), solve for q₂
    # (+1)*(-1,0) + (-1)*(0,1) + (-1)*q₂ = 0
    # (-1,0) + (0,-1) + (-1)*q₂ = 0 → q₂ = (-1,-1)
    aux_F_up = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=(-1, -1), dim=1),)
    )

    F_up_data: dict[BlockKey, torch.Tensor] = {}
    # |↑⟩ → |0⟩: (0,1) → (-1,0)
    F_up_data[((-1, 0), (0, 1), (-1, -1))] = torch.tensor([[[1.0]]], dtype=torch.float64)
    # |↑↓⟩ → |↓⟩: (1,0) → (0,-1)
    F_up_data[((0, -1), (1, 0), (-1, -1))] = torch.tensor([[[1.0]]], dtype=torch.float64)

    F_up = Tensor(
        indices=(Spc, Spc.flip(), aux_F_up),
        itags=("_init_", "_init_", "_aux_"),
        data=F_up_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)
    F_up.normalize_sectors()
    Op["F_up"] = F_up

    # Build F_dn operator (annihilates spin-down electron)
    # F_dn|↓⟩ = |0⟩, F_dn|↑↓⟩ = -|↑⟩
    # For |↓⟩ → |0⟩: q₀=(-1,0), q₁=(0,-1)
    # (+1)*(-1,0) + (-1)*(0,-1) + (-1)*q₂ = 0
    # (-1,0) + (0,1) + (-1)*q₂ = 0 → q₂ = (-1,1)
    aux_F_dn = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=(-1, 1), dim=1),)
    )

    F_dn_data: dict[BlockKey, torch.Tensor] = {}
    # |↓⟩ → |0⟩: (0,-1) → (-1,0)
    F_dn_data[((-1, 0), (0, -1), (-1, 1))] = torch.tensor([[[1.0]]], dtype=torch.float64)
    # |↑↓⟩ → |↑⟩: (1,0) → (0,1), with a minus sign from anticommutation
    F_dn_data[((0, 1), (1, 0), (-1, 1))] = torch.tensor([[[-1.0]]], dtype=torch.float64)

    F_dn = Tensor(
        indices=(Spc, Spc.flip(), aux_F_dn),
        itags=("_init_", "_init_", "_aux_"),
        data=F_dn_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)
    F_dn.normalize_sectors()
    Op["F_dn"] = F_dn

    # Build Z operator (Jordan-Wigner string)
    # Z|0⟩ = |0⟩, Z|↑⟩ = -|↑⟩, Z|↓⟩ = -|↓⟩, Z|↑↓⟩ = |↑↓⟩
    Z_data: dict[BlockKey, torch.Tensor] = {}
    Z_data[((-1, 0), (-1, 0))] = torch.tensor([[1.0]], dtype=torch.float64)
    Z_data[((0, -1), (0, -1))] = torch.tensor([[-1.0]], dtype=torch.float64)
    Z_data[((0, 1), (0, 1))] = torch.tensor([[-1.0]], dtype=torch.float64)
    Z_data[((1, 0), (1, 0))] = torch.tensor([[1.0]], dtype=torch.float64)

    Op["Z"] = Tensor(
        indices=(Spc, Spc.flip()),
        itags=("_init_", "_init_"),
        data=Z_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)

    # Build Sz operator (spin z-component)
    # Sz|0⟩ = 0, Sz|↑⟩ = +1/2|↑⟩, Sz|↓⟩ = -1/2|↓⟩, Sz|↑↓⟩ = 0
    Sz_data: dict[BlockKey, torch.Tensor] = {}
    Sz_data[((-1, 0), (-1, 0))] = torch.tensor([[0.0]], dtype=torch.float64)
    Sz_data[((0, -1), (0, -1))] = torch.tensor([[-0.5]], dtype=torch.float64)
    Sz_data[((0, 1), (0, 1))] = torch.tensor([[0.5]], dtype=torch.float64)
    Sz_data[((1, 0), (1, 0))] = torch.tensor([[0.0]], dtype=torch.float64)

    Sz = Tensor(
        indices=(Spc, Spc.flip()),
        itags=("_init_", "_init_"),
        data=Sz_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)
    Sz.trim_zero_blocks()
    Op["Sz"] = Sz

    # Build Sp operator (spin raising: |↓⟩ → |↑⟩)
    # (0,1) = (0,-1) + q_aux → q_aux = (0, 2)
    aux_Sp = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=(0, 2), dim=1),)
    )

    Sp_data: dict[BlockKey, torch.Tensor] = {}
    # |↓⟩ → |↑⟩ with spherical convention coefficient
    coeff_Sp = -1.0 / math.sqrt(2.0)
    Sp_data[((0, 1), (0, -1), (0, 2))] = torch.tensor([[[coeff_Sp]]], dtype=torch.float64)

    Op["Sp"] = Tensor(
        indices=(Spc, Spc.flip(), aux_Sp),
        itags=("_init_", "_init_", "_aux_"),
        data=Sp_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)

    # Build Sm operator (spin lowering: |↑⟩ → |↓⟩)
    # (0,-1) = (0,1) + q_aux → q_aux = (0, -2)
    aux_Sm = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=(0, -2), dim=1),)
    )

    Sm_data: dict[BlockKey, torch.Tensor] = {}
    # |↑⟩ → |↓⟩ with spherical convention coefficient
    coeff_Sm = +1.0 / math.sqrt(2.0)
    Sm_data[((0, -1), (0, 1), (0, -2))] = torch.tensor([[[coeff_Sm]]], dtype=torch.float64)

    Op["Sm"] = Tensor(
        indices=(Spc, Spc.flip(), aux_Sm),
        itags=("_init_", "_init_", "_aux_"),
        data=Sm_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)

    # Create vacuum index
    vac_index = Index(
        direction=Direction.IN,
        group=group,
        sectors=(Sector(charge=(0, 0), dim=1),)
    )
    Op["vac"] = vac_index

    return Spc, Op


def _load_band_z2u1(option: dict[str, Any]) -> tuple[Index, dict[str, Tensor | Index]]:
    """Load spinful fermion space with Z2xU(1) symmetry (parity, spin).

    States:
    - |0⟩: empty, charge = (0, 0)
    - |↑⟩: spin-up, charge = (1, 1)  [odd parity, 2*Sz = 1]
    - |↓⟩: spin-down, charge = (1, -1)  [odd parity, 2*Sz = -1]
    - |↑↓⟩: doubly occupied, charge = (0, 0)  [even parity]
    """
    device = _get_device(option)
    group = ProductGroup([Z2Group(), U1Group()])

    # Create physical space: three sectors
    # Note: (0,0) appears twice: for |0⟩ and |↑↓⟩, so it has dim=2
    # |0⟩ (index 0 in sector (0,0)) and |↑↓⟩ (index 1 in sector (0,0))
    # |↓⟩ (sector (1,-1)) and |↑⟩ (sector (1,1))
    sectors = [
        Sector(charge=(0, 0), dim=2),    # |0⟩ and |↑↓⟩
        Sector(charge=(1, -1), dim=1),   # |↓⟩
        Sector(charge=(1, 1), dim=1),    # |↑⟩
    ]

    Spc = Index(
        direction=Direction.IN,
        group=group,
        sectors=tuple(sectors)
    )

    Op: dict[str, Tensor | Index] = {}

    # Build F_up operator
    # F_up|↑⟩ = |0⟩, F_up|↑↓⟩ = |↓⟩
    # -(0,0) + (1,1) + q_aux = 0 (mod 2, exact) → q_aux = (-1, -1) = (1, -1) mod 2
    aux_F_up = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=(1, -1), dim=1),)
    )

    F_up_data: dict[BlockKey, torch.Tensor] = {}
    # |↑⟩ → |0⟩: from sector (1,1) to sector (0,0) index 0
    # Block key: (charge_out, charge_in, charge_aux)
    # Shape: (dim_out, dim_in, dim_aux) = (2, 1, 1)
    # Output to |0⟩
    F_up_data[((0, 0), (1, 1), (1, -1))] = torch.tensor([[[1.0]], [[0.0]]], dtype=torch.float64)
    # |↑↓⟩ → |↓⟩: from sector (0,0) index 1 to sector (1,-1)
    # Shape: (dim_out, dim_in, dim_aux) = (1, 2, 1)
    # Input from |↑↓⟩
    F_up_data[((1, -1), (0, 0), (1, -1))] = torch.tensor([[[0.0], [1.0]]], dtype=torch.float64)

    F_up = Tensor(
        indices=(Spc, Spc.flip(), aux_F_up),
        itags=("_init_", "_init_", "_aux_"),
        data=F_up_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)
    F_up.normalize_sectors()
    Op["F_up"] = F_up

    # Build F_dn operator
    # F_dn|↓⟩ = |0⟩, F_dn|↑↓⟩ = |↑⟩
    # -(0,0) + (1,-1) + q_aux = 0 (mod 2, exact) → q_aux = (1, 1)
    aux_F_dn = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=(1, 1), dim=1),)
    )

    F_dn_data: dict[BlockKey, torch.Tensor] = {}
    # |↓⟩ → |0⟩: Shape: (2, 1, 1)
    F_dn_data[((0, 0), (1, -1), (1, 1))] = torch.tensor([[[1.0]], [[0.0]]], dtype=torch.float64)
    # |↑↓⟩ → |↑⟩ with minus sign: Shape: (1, 2, 1)
    F_dn_data[((1, 1), (0, 0), (1, 1))] = torch.tensor([[[0.0], [-1.0]]], dtype=torch.float64)

    F_dn = Tensor(
        indices=(Spc, Spc.flip(), aux_F_dn),
        itags=("_init_", "_init_", "_aux_"),
        data=F_dn_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)
    F_dn.normalize_sectors()
    Op["F_dn"] = F_dn

    # Build Z operator
    # Z|0⟩ = |0⟩, Z|↑⟩ = -|↑⟩, Z|↓⟩ = -|↓⟩, Z|↑↓⟩ = |↑↓⟩
    Z_data: dict[BlockKey, torch.Tensor] = {}
    # (0,0) sector: diagonal 2x2 with [1, 0; 0, 1] for |0⟩ and |↑↓⟩
    Z_data[((0, 0), (0, 0))] = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    Z_data[((1, -1), (1, -1))] = torch.tensor([[-1.0]], dtype=torch.float64)
    Z_data[((1, 1), (1, 1))] = torch.tensor([[-1.0]], dtype=torch.float64)

    Op["Z"] = Tensor(
        indices=(Spc, Spc.flip()),
        itags=("_init_", "_init_"),
        data=Z_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)

    # Build Sz operator
    Sz_data: dict[BlockKey, torch.Tensor] = {}
    # (0,0) sector: both |0⟩ and |↑↓⟩ have Sz = 0
    Sz_data[((0, 0), (0, 0))] = torch.tensor([[0.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    Sz_data[((1, -1), (1, -1))] = torch.tensor([[-0.5]], dtype=torch.float64)
    Sz_data[((1, 1), (1, 1))] = torch.tensor([[0.5]], dtype=torch.float64)

    Sz = Tensor(
        indices=(Spc, Spc.flip()),
        itags=("_init_", "_init_"),
        data=Sz_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)
    Sz.trim_zero_blocks()
    Op["Sz"] = Sz

    # Build Sp operator (|↓⟩ → |↑⟩)
    # Following spherical tensor convention (consistent with Spin preset)
    # For spin-1/2: coefficient = -1/sqrt(2)
    # -(1,1) + (1,-1) + q_aux = 0 → q_aux = (0, 2)
    aux_Sp = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=(0, 2), dim=1),)
    )

    Sp_data: dict[BlockKey, torch.Tensor] = {}
    coeff_Sp = -1.0 / math.sqrt(2.0)
    Sp_data[((1, 1), (1, -1), (0, 2))] = torch.tensor([[[coeff_Sp]]], dtype=torch.float64)

    Op["Sp"] = Tensor(
        indices=(Spc, Spc.flip(), aux_Sp),
        itags=("_init_", "_init_", "_aux_"),
        data=Sp_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)

    # Build Sm operator (|↑⟩ → |↓⟩)
    # Following spherical tensor convention (consistent with Spin preset)
    # For spin-1/2: coefficient = +1/sqrt(2)
    # -(1,-1) + (1,1) + q_aux = 0 → q_aux = (0, -2)
    aux_Sm = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=(0, -2), dim=1),)
    )

    Sm_data: dict[BlockKey, torch.Tensor] = {}
    coeff_Sm = +1.0 / math.sqrt(2.0)
    Sm_data[((1, -1), (1, 1), (0, -2))] = torch.tensor([[[coeff_Sm]]], dtype=torch.float64)

    Op["Sm"] = Tensor(
        indices=(Spc, Spc.flip(), aux_Sm),
        itags=("_init_", "_init_", "_aux_"),
        data=Sm_data,
        dtype=torch.float64,
        label="Operator"
    ).to(device)

    # Create vacuum index
    vac_index = Index(
        direction=Direction.IN,
        group=group,
        sectors=(Sector(charge=(0, 0), dim=1),)
    )
    Op["vac"] = vac_index

    return Spc, Op


def _load_band_u1su2(option: dict[str, Any]) -> tuple[Index, dict[str, Tensor | Index]]:
    """Load spinful fermion space with U(1)xSU(2) symmetry (particle number, full spin).

    Under U(1)xSU(2) the spin-1/2 doublet {|↑⟩, |↓⟩} forms one irreducible
    sector, so the four physical states collapse to three symmetry sectors.
    Operators carrying spin are stored as reduced matrix elements (Wigner-Eckart
    theorem); full matrix elements are recovered externally via Clebsch-Gordan
    coefficients.

    States and sectors (U1 charge = particle number offset by -1, SU2 label = 2j):
    - |0⟩:       charge = (-1, 0), dim = 1, irrep_dim = 1
    - {|↑⟩,|↓⟩}: charge = ( 0, 1), dim = 1, irrep_dim = 2
    - |↑↓⟩:      charge = (+1, 0), dim = 1, irrep_dim = 1

    Spc.dim = 3 (three multiplets), Spc.num_states = 4 (physical states).
    """
    device = _get_device(option)
    group = ProductGroup([U1Group(), SU2Group()])

    # Physical space: three sectors
    Spc = Index(
        direction=Direction.IN,
        group=group,
        sectors=(
            Sector(charge=(-1, 0), dim=1),   # |0⟩: U1 = -1, SU2 singlet
            Sector(charge=(0, 1), dim=1),    # {|↑⟩,|↓⟩}: U1 = 0, SU2 doublet
            Sector(charge=(1, 0), dim=1),    # |↑↓⟩: U1 = +1, SU2 singlet
        )
    )

    Op: dict[str, Tensor | Index] = {}

    # ------------------------------------------------------------------ F ---
    # F (fermionic annihilation): removes one particle and carries spin-1/2.
    # Rank-1/2 tensor: transforms as SU(2) doublet with U1 charge = -1.
    # Auxiliary index: charge = (-1, 1) = (U1=-1, SU2=spin-1/2).
    #
    # Non-zero blocks (charge_out + charge_aux = charge_in, in OUT convention):
    #   (-1, 0) + (-1, 1) fused channels contain (0, 1) ✓  → block ((-1,0), (0,1), (-1,1))
    #   ( 0, 1) + (-1, 1) fused channels contain (1, 0) ✓  → block (( 0,1), (1,0), (-1,1))
    #
    # RME = sqrt(2), split as: data = 1.0, Bridge weight = sqrt(2).
    aux_F = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=(-1, 1), dim=1),)
    )

    F_directions = [Direction.IN, Direction.OUT, Direction.OUT]
    F_data: dict[BlockKey, torch.Tensor] = {}
    F_intw: dict[BlockKey, dg.Bridge] = {}

    # Block: out=(-1,0), in=(0,1), aux=(-1,1)
    k_F1 = ((-1, 0), (0, 1), (-1, 1))
    F_intw[k_F1] = dg.Bridge.from_block(
        group, k_F1, F_directions,
        weights=torch.sqrt(torch.tensor([[2.0]], dtype=torch.float64)),
        dtype=torch.float64
    )
    F_data[k_F1] = torch.ones((1, 1, 1, 1), dtype=torch.float64)

    # Block: out=(0,1), in=(1,0), aux=(-1,1)
    k_F2 = ((0, 1), (1, 0), (-1, 1))
    F_intw[k_F2] = dg.Bridge.from_block(
        group, k_F2, F_directions,
        weights=torch.sqrt(torch.tensor([[2.0]], dtype=torch.float64)),
        dtype=torch.float64
    )
    F_data[k_F2] = torch.ones((1, 1, 1, 1), dtype=torch.float64)

    F = Tensor(
        indices=(Spc, Spc.flip(), aux_F),
        itags=("_init_", "_init_", "_aux_"),
        data=F_data,
        intw=F_intw,
        dtype=torch.float64,
        label="Operator"
    ).to(device)
    F.normalize_sectors()
    Op["F"] = F

    # ------------------------------------------------------------------ Z ---
    # Z (Jordan-Wigner string): scalar operator, no spin auxiliary index.
    # Z|0⟩ = +|0⟩,  Z|↑⟩ = -|↑⟩,  Z|↓⟩ = -|↓⟩,  Z|↑↓⟩ = +|↑↓⟩.
    # For a scalar (rank-0) operator with non-Abelian SU(2), the block shape
    # gains a trailing num_components = 1 dimension: (dim_out, dim_in, 1).
    Z_directions = [Direction.IN, Direction.OUT]
    Z_data: dict[BlockKey, torch.Tensor] = {}
    Z_intw: dict[BlockKey, dg.Bridge] = {}

    for q, val in [((-1, 0), 1.0), ((0, 1), -1.0), ((1, 0), 1.0)]:
        key = (q, q)
        # weights = sqrt(irrep_dim) = sqrt(2j+1) for the SU(2) part of the sector.
        # Singlet sectors (2j=0) get weight 1; the doublet (2j=1) gets sqrt(2).
        irrep_dim = group.irrep_dim(q)
        Z_intw[key] = dg.Bridge.from_block(
            group, key, Z_directions,
            weights=torch.sqrt(torch.tensor([[irrep_dim]], dtype=torch.float64)),
            dtype=torch.float64
        )
        Z_data[key] = torch.tensor([[[val]]], dtype=torch.float64)

    Op["Z"] = Tensor(
        indices=(Spc, Spc.flip()),
        itags=("_init_", "_init_"),
        data=Z_data,
        intw=Z_intw,
        dtype=torch.float64,
        label="Operator"
    ).to(device)

    # ------------------------------------------------------------------ S ---
    # S (rank-1 spin tensor): acts only on the spin-1/2 sector (charge (0,1)).
    # Auxiliary index: charge = (0, 2) = (U1=0, SU2=spin-1).
    #
    # Non-zero block: out=(0,1), in=(0,1), aux=(0,2).
    # RME = sqrt(J(J+1)(2J+1)) at J=1/2 = sqrt(3/2).
    # Split: data = sqrt(3/4), Bridge weight = sqrt(2).
    aux_S = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=(0, 2), dim=1),)
    )

    S_directions = [Direction.IN, Direction.OUT, Direction.OUT]
    S_data: dict[BlockKey, torch.Tensor] = {}
    S_intw: dict[BlockKey, dg.Bridge] = {}

    key_S = ((0, 1), (0, 1), (0, 2))
    S_intw[key_S] = dg.Bridge.from_block(
        group, key_S, S_directions,
        weights=torch.sqrt(torch.tensor([[2.0]], dtype=torch.float64)),
        dtype=torch.float64
    )
    S_data[key_S] = torch.sqrt(torch.tensor([[[[3.0 / 4.0]]]], dtype=torch.float64))

    S = Tensor(
        indices=(Spc, Spc.flip(), aux_S),
        itags=("_init_", "_init_", "_aux_"),
        data=S_data,
        intw=S_intw,
        dtype=torch.float64,
        label="Operator"
    ).to(device)
    S.normalize_sectors()
    Op["S"] = S

    # --------------------------------------------------------------- vac ---
    vac_index = Index(
        direction=Direction.IN,
        group=group,
        sectors=(Sector(charge=(0, 0), dim=1),)
    )
    Op["vac"] = vac_index

    return Spc, Op


def _load_band_z2su2(option: dict[str, Any]) -> tuple[Index, dict[str, Tensor | Index]]:
    """Load spinful fermion space with Z2xSU(2) symmetry (parity, full spin).

    Under Z2xSU(2) the two-particle singlet |↑↓⟩ and the vacuum |0⟩ share
    the same Z2 parity (even), while {|↑⟩, |↓⟩} have odd parity. The SU(2)
    doublet {|↑⟩, |↓⟩} forms one irreducible sector.

    States and sectors (Z2 charge = particle parity mod 2, SU2 label = 2j):
    - |0⟩, |↑↓⟩:  charge = (0, 0), dim = 2, irrep_dim = 1  (even, singlet)
    - {|↑⟩, |↓⟩}: charge = (1, 1), dim = 1, irrep_dim = 2  (odd, doublet)

    Within the (0, 0) sector, the ordering is:  index 0 → |0⟩, index 1 → |↑↓⟩.

    Spc.dim = 3 (three multiplets), Spc.num_states = 4 (physical states).
    """
    device = _get_device(option)
    group = ProductGroup([Z2Group(), SU2Group()])

    # Physical space: two sectors
    Spc = Index(
        direction=Direction.IN,
        group=group,
        sectors=(
            Sector(charge=(0, 0), dim=2),   # |0⟩ (idx 0) and |↑↓⟩ (idx 1)
            Sector(charge=(1, 1), dim=1),   # {|↑⟩, |↓⟩}: doublet
        )
    )

    Op: dict[str, Tensor | Index] = {}

    # ------------------------------------------------------------------ F ---
    # F (fermionic annihilation): rank-1/2 tensor, flips Z2 parity.
    # Auxiliary index: charge = (1, 1) = (Z2=odd, SU2=spin-1/2).
    #
    # Non-zero blocks (charge conservation with OUT convention):
    #   (0,0) → can receive from (1,1) via aux (1,1): block ((0,0), (1,1), (1,1))
    #   (1,1) → can receive from (0,0) via aux (1,1): block ((1,1), (0,0), (1,1))
    #
    # RME = sqrt(2), split as: data = 1.0, Bridge weight = sqrt(2).
    # The dim=2 multiplicity of sector (0,0) yields non-trivial block shapes.
    aux_F = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=(1, 1), dim=1),)
    )

    F_directions = [Direction.IN, Direction.OUT, Direction.OUT]
    F_data: dict[BlockKey, torch.Tensor] = {}
    F_intw: dict[BlockKey, dg.Bridge] = {}

    # Block: out=(0,0), in=(1,1), aux=(1,1)
    # Shape: (dim_out=2, dim_in=1, dim_aux=1, num_components=1)
    # Row 0 = |0⟩ receives from {|↑⟩,|↓⟩}; row 1 = |↑↓⟩ receives nothing here.
    k_F1 = ((0, 0), (1, 1), (1, 1))
    F_intw[k_F1] = dg.Bridge.from_block(
        group, k_F1, F_directions,
        weights=torch.sqrt(torch.tensor([[2.0]], dtype=torch.float64)),
        dtype=torch.float64
    )
    F_data[k_F1] = torch.tensor([[[[1.0]]], [[[0.0]]]], dtype=torch.float64)

    # Block: out=(1,1), in=(0,0), aux=(1,1)
    # Shape: (dim_out=1, dim_in=2, dim_aux=1, num_components=1)
    # Col 0 = |0⟩ contributes nothing; col 1 = |↑↓⟩ annihilates to {|↑⟩,|↓⟩}.
    k_F2 = ((1, 1), (0, 0), (1, 1))
    F_intw[k_F2] = dg.Bridge.from_block(
        group, k_F2, F_directions,
        weights=torch.sqrt(torch.tensor([[2.0]], dtype=torch.float64)),
        dtype=torch.float64
    )
    F_data[k_F2] = torch.tensor([[[[0.0]], [[1.0]]]], dtype=torch.float64)

    F = Tensor(
        indices=(Spc, Spc.flip(), aux_F),
        itags=("_init_", "_init_", "_aux_"),
        data=F_data,
        intw=F_intw,
        dtype=torch.float64,
        label="Operator"
    ).to(device)
    F.normalize_sectors()
    Op["F"] = F

    # ------------------------------------------------------------------ Z ---
    # Z (Jordan-Wigner string): scalar operator.
    # Z|0⟩ = +|0⟩,  Z|↑↓⟩ = +|↑↓⟩,  Z|↑⟩ = -|↑⟩,  Z|↓⟩ = -|↓⟩.
    # Block shape for scalar: (1, dim_out, dim_in) with trailing num_components.
    Z_directions = [Direction.IN, Direction.OUT]
    Z_data: dict[BlockKey, torch.Tensor] = {}
    Z_intw: dict[BlockKey, dg.Bridge] = {}

    # (0,0) sector: shape (dim_out=2, dim_in=2, num_components=1)
    # +1 diagonal for both |0⟩ and |↑↓⟩; SU(2) singlet → irrep_dim = 1, weights = 1.
    k_Z1 = ((0, 0), (0, 0))
    Z_intw[k_Z1] = dg.Bridge.from_block(
        group, k_Z1, Z_directions,
        weights=torch.sqrt(torch.tensor(
            [[group.irrep_dim((0, 0))]], dtype=torch.float64
        )),
        dtype=torch.float64
    )
    Z_data[k_Z1] = torch.tensor([[[1.0], [0.0]], [[0.0], [1.0]]], dtype=torch.float64)

    # (1,1) sector: shape (dim_out=1, dim_in=1, num_components=1)
    # SU(2) doublet → irrep_dim = 2, weights = sqrt(2).
    k_Z2 = ((1, 1), (1, 1))
    Z_intw[k_Z2] = dg.Bridge.from_block(
        group, k_Z2, Z_directions,
        weights=torch.sqrt(torch.tensor(
            [[group.irrep_dim((1, 1))]], dtype=torch.float64
        )),
        dtype=torch.float64
    )
    Z_data[k_Z2] = torch.tensor([[[-1.0]]], dtype=torch.float64)

    Op["Z"] = Tensor(
        indices=(Spc, Spc.flip()),
        itags=("_init_", "_init_"),
        data=Z_data,
        intw=Z_intw,
        dtype=torch.float64,
        label="Operator"
    ).to(device)

    # ------------------------------------------------------------------ S ---
    # S (rank-1 spin tensor): acts only on the spin-1/2 sector (charge (1,1)).
    # Auxiliary index: charge = (0, 2) = (Z2=even, SU2=spin-1).
    # Same RME split as U1xSU2 case: data = sqrt(3/4), Bridge weight = sqrt(2).
    aux_S = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=(0, 2), dim=1),)
    )

    S_directions = [Direction.IN, Direction.OUT, Direction.OUT]
    S_data: dict[BlockKey, torch.Tensor] = {}
    S_intw: dict[BlockKey, dg.Bridge] = {}

    key_S = ((1, 1), (1, 1), (0, 2))
    S_intw[key_S] = dg.Bridge.from_block(
        group, key_S, S_directions,
        weights=torch.sqrt(torch.tensor([[2.0]], dtype=torch.float64)),
        dtype=torch.float64
    )
    S_data[key_S] = torch.sqrt(torch.tensor([[[[3.0 / 4.0]]]], dtype=torch.float64))

    S = Tensor(
        indices=(Spc, Spc.flip(), aux_S),
        itags=("_init_", "_init_", "_aux_"),
        data=S_data,
        intw=S_intw,
        dtype=torch.float64,
        label="Operator"
    ).to(device)
    S.normalize_sectors()
    Op["S"] = S

    # --------------------------------------------------------------- vac ---
    vac_index = Index(
        direction=Direction.IN,
        group=group,
        sectors=(Sector(charge=(0, 0), dim=1),)
    )
    Op["vac"] = vac_index

    return Spc, Op
