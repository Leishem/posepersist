"""In-memory complex used by preparation, typing, and the rule engine.

Coordinates are Angstrom. Formal charge is in elementary charge units.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class AtomRecord:
    """One atom after altloc and model selection."""

    index: int
    serial: int
    name: str
    element: str
    resname: str
    chain_id: str
    resseq: int
    icode: str
    coord: np.ndarray
    occupancy: float
    bfactor: float
    altloc: str
    formal_charge: int
    role: str
    flags: set[str] = field(default_factory=set)

    def residue_id(self) -> dict[str, str | int]:
        """Return the residue identifier. No physical units."""
        return {
            "chain_id": self.chain_id,
            "resseq": self.resseq,
            "icode": self.icode.strip(),
            "resname": self.resname,
        }

    def residue_key(self) -> tuple[str, int, str, str]:
        """Return a hashable residue key. No physical units."""
        return (self.chain_id, self.resseq, self.icode.strip(), self.resname)


@dataclass
class BondRecord:
    """A covalent bond. Order is a bond-order number, not an energy."""

    i: int
    j: int
    order: float


@dataclass
class RingFeature:
    """A ring used by pi contacts. Centroid is Angstrom. Normal is a unit vector."""

    atom_indices: tuple[int, ...]
    centroid: np.ndarray
    normal: np.ndarray
    aromatic: bool
    planar: bool
    role: str
    kind: str


@dataclass
class ChargeCenter:
    """A charge site. Coordinate is Angstrom. Charge is in elementary units."""

    atom_indices: tuple[int, ...]
    coord: np.ndarray
    charge: int
    role: str
    residue_key: tuple[str, int, str, str]


@dataclass
class Structure:
    """A prepared or raw complex. Coordinates on atoms are Angstrom."""

    atoms: list[AtomRecord]
    bonds: list[BondRecord]
    ligand_name: str
    source: str
    metadata: dict[str, object] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def coords(self) -> np.ndarray:
        """Return all coordinates as an (N, 3) array in Angstrom."""
        if not self.atoms:
            return np.zeros((0, 3), dtype=float)
        return np.vstack([atom.coord for atom in self.atoms])

    def by_role(self, role: str) -> list[AtomRecord]:
        """Return atoms with one role. No physical units."""
        return [atom for atom in self.atoms if atom.role == role]


@dataclass
class TypedComplex:
    """A complex plus ring and charge features. Coordinates are Angstrom."""

    structure: Structure
    rings: list[RingFeature] = field(default_factory=list)
    charge_centers: list[ChargeCenter] = field(default_factory=list)
    neighbors: dict[int, list[int]] = field(default_factory=dict)
    prep_log: dict[str, object] = field(default_factory=dict)

    @property
    def atoms(self) -> list[AtomRecord]:
        """Return the atom list. Coordinates on each atom are Angstrom."""
        return self.structure.atoms
