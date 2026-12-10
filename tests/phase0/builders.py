"""Synthetic complexes for phase 0. Coordinates are Angstrom."""

from __future__ import annotations

import numpy as np
from core.structure import AtomRecord, BondRecord, Structure, TypedComplex
from core.typing import type_structure
from rdkit import Chem


def _atom(
    index: int,
    element: str,
    coord: tuple[float, float, float],
    *,
    name: str | None = None,
    resname: str,
    chain_id: str,
    resseq: int,
    role: str,
    formal_charge: int = 0,
) -> AtomRecord:
    """Build one atom. The coordinate is Angstrom."""
    return AtomRecord(
        index=index,
        serial=index + 1,
        name=name or element,
        element=element,
        resname=resname,
        chain_id=chain_id,
        resseq=resseq,
        icode="",
        coord=np.array(coord, dtype=float),
        occupancy=1.0,
        bfactor=0.0,
        altloc="",
        formal_charge=formal_charge,
        role=role,
    )


def complex_from_parts(
    atoms: list[AtomRecord],
    bonds: list[tuple[int, int, float]],
    ligand_name: str = "LIG",
) -> TypedComplex:
    """Type a hand-built complex. Coordinates are Angstrom.

    Atom.index values must already match the bond indices. They are rewritten
    to a contiguous range in that same order.
    """
    ordered = sorted(atoms, key=lambda atom: atom.index)
    remap = {atom.index: new_index for new_index, atom in enumerate(ordered)}
    for new_index, atom in enumerate(ordered):
        atom.index = new_index
        atom.serial = new_index + 1
    index_bonds = [BondRecord(remap[i], remap[j], order) for i, j, order in bonds]
    structure = Structure(atoms=ordered, bonds=index_bonds, ligand_name=ligand_name, source="fixture")
    return type_structure(structure)


def water_dimer() -> TypedComplex:
    """Classic linear water dimer. Distances are Angstrom."""
    # Donor oxygen at the origin, hydrogen along +x, acceptor oxygen at 2.90 A.
    ligand = [
        _atom(0, "O", (0.0, 0.0, 0.0), name="O", resname="HOH", chain_id="L", resseq=1, role="ligand"),
        _atom(1, "H", (0.97, 0.0, 0.0), name="H1", resname="HOH", chain_id="L", resseq=1, role="ligand"),
        _atom(2, "H", (-0.24, 0.93, 0.0), name="H2", resname="HOH", chain_id="L", resseq=1, role="ligand"),
    ]
    protein = [
        _atom(3, "O", (2.90, 0.0, 0.0), name="O", resname="HOH", chain_id="A", resseq=1, role="protein"),
        _atom(4, "H", (3.52, 0.75, 0.0), name="H1", resname="HOH", chain_id="A", resseq=1, role="protein"),
        _atom(5, "H", (3.52, -0.75, 0.0), name="H2", resname="HOH", chain_id="A", resseq=1, role="protein"),
    ]
    bonds = [(0, 1, 1.0), (0, 2, 1.0), (3, 4, 1.0), (3, 5, 1.0)]
    return complex_from_parts(ligand + protein, bonds, "HOH")


def bad_angle_hbond() -> TypedComplex:
    """Donor-acceptor distance is a hydrogen-bond distance, but the angle is 60 degrees."""
    # D at origin, A at 3.0 A. H is placed so angle D-H-A is 60 deg and D-H is 0.97 A.
    donor = np.array([0.0, 0.0, 0.0])
    acceptor = np.array([3.0, 0.0, 0.0])
    hydrogen = _hydrogen_at_angle(donor, acceptor, dh=0.97, angle_deg=60.0)
    ligand = [
        _atom(0, "O", tuple(donor), name="O", resname="HOH", chain_id="L", resseq=1, role="ligand"),
        _atom(1, "H", tuple(hydrogen), name="H1", resname="HOH", chain_id="L", resseq=1, role="ligand"),
        _atom(2, "H", (-0.24, 0.0, 0.93), name="H2", resname="HOH", chain_id="L", resseq=1, role="ligand"),
    ]
    protein = [
        _atom(3, "O", tuple(acceptor), name="O", resname="HOH", chain_id="A", resseq=1, role="protein"),
        _atom(4, "H", (3.62, 0.75, 0.0), name="H1", resname="HOH", chain_id="A", resseq=1, role="protein"),
        _atom(5, "H", (3.62, -0.75, 0.0), name="H2", resname="HOH", chain_id="A", resseq=1, role="protein"),
    ]
    bonds = [(0, 1, 1.0), (0, 2, 1.0), (3, 4, 1.0), (3, 5, 1.0)]
    return complex_from_parts(ligand + protein, bonds, "HOH")


def _hydrogen_at_angle(donor: np.ndarray, acceptor: np.ndarray, dh: float, angle_deg: float) -> np.ndarray:
    """Place H at dh Angstrom from the donor with a D-H-A angle in degrees."""
    axis = acceptor - donor
    axis = axis / np.linalg.norm(axis)
    # A local perpendicular direction.
    perp = np.array([-axis[1], axis[0], 0.0])
    if np.linalg.norm(perp) < 1e-8:
        perp = np.array([0.0, 1.0, 0.0])
    perp = perp / np.linalg.norm(perp)
    # Place H by searching bond directions. The D-H-A angle is degrees.
    # Bond direction from D toward H makes angle (180 - angle_at_H) with D->A
    # when H, D, A are not colinear. Use law of cosines via a numeric search.
    best = None
    for phi in np.linspace(0.0, np.pi, 181):
        direction = np.cos(phi) * axis + np.sin(phi) * perp
        hydrogen = donor + dh * direction
        v1 = donor - hydrogen
        v2 = acceptor - hydrogen
        cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        cos = max(-1.0, min(1.0, cos))
        found = float(np.degrees(np.arccos(cos)))
        error = abs(found - angle_deg)
        if best is None or error < best[0]:
            best = (error, hydrogen)
    assert best is not None
    return best[1]


def donor_donor() -> TypedComplex:
    """Two hydroxyl donors pointing at each other. Distances are Angstrom."""
    ligand = [
        _atom(0, "O", (0.0, 0.0, 0.0), name="O", resname="LIG", chain_id="L", resseq=1, role="ligand"),
        _atom(1, "H", (0.97, 0.0, 0.0), name="H", resname="LIG", chain_id="L", resseq=1, role="ligand"),
        _atom(2, "C", (-1.43, 0.0, 0.0), name="C", resname="LIG", chain_id="L", resseq=1, role="ligand"),
    ]
    protein = [
        _atom(3, "O", (2.80, 0.0, 0.0), name="O", resname="SER", chain_id="A", resseq=10, role="protein"),
        _atom(4, "H", (1.83, 0.0, 0.0), name="HG", resname="SER", chain_id="A", resseq=10, role="protein"),
        _atom(5, "C", (4.23, 0.0, 0.0), name="CB", resname="SER", chain_id="A", resseq=10, role="protein"),
    ]
    bonds = [(0, 1, 1.0), (0, 2, 1.0), (3, 4, 1.0), (3, 5, 1.0)]
    return complex_from_parts(ligand + protein, bonds)


def benzene_pair(separation: float, offset: float = 0.0, t_shaped: bool = False) -> TypedComplex:
    """Two benzene rings. Separation and offset are Angstrom."""
    lig_coords = _hexagon()
    if t_shaped:
        prot_coords = _hexagon()
        # Stand the second ring in the xz plane and move it along z.
        prot_coords = np.stack([prot_coords[:, 0], np.zeros(6), prot_coords[:, 1]], axis=1)
        prot_coords = prot_coords + np.array([0.0, 0.0, separation])
    else:
        prot_coords = _hexagon() + np.array([offset, 0.0, separation])
    ligand = _ring_atoms(lig_coords, role="ligand", resname="PHE", chain="L", resseq=1, names=_PHE_NAMES)
    protein = _ring_atoms(prot_coords, role="protein", resname="PHE", chain="A", resseq=20, names=_PHE_NAMES, start=6)
    bonds = _ring_bonds(0) + _ring_bonds(6)
    return complex_from_parts(ligand + protein, bonds, "PHE")


_PHE_NAMES = ("CG", "CD1", "CE1", "CZ", "CE2", "CD2")


def _hexagon(bond: float = 1.40) -> np.ndarray:
    """Return a regular hexagon in the xy plane. Bond length is Angstrom."""
    angles = np.arange(6) * (np.pi / 3.0)
    return np.stack([bond * np.cos(angles), bond * np.sin(angles), np.zeros(6)], axis=1)


def _ring_atoms(coords, *, role, resname, chain, resseq, names, start=0) -> list[AtomRecord]:
    """Build six aromatic carbons. Coordinates are Angstrom."""
    atoms = []
    for offset, (name, coord) in enumerate(zip(names, coords, strict=True)):
        atoms.append(
            _atom(
                start + offset,
                "C",
                tuple(float(v) for v in coord),
                name=name,
                resname=resname,
                chain_id=chain,
                resseq=resseq,
                role=role,
            )
        )
    return atoms


def _ring_bonds(start: int) -> list[tuple[int, int, float]]:
    """Aromatic ring bonds. Bond order 1.5 is dimensionless."""
    return [(start + i, start + (i + 1) % 6, 1.5) for i in range(6)]


def lys_phe() -> TypedComplex:
    """Ammonium nitrogen 4.0 Angstrom above a phenyl ring, on the normal."""
    protein = _ring_atoms(_hexagon(), role="protein", resname="PHE", chain="A", resseq=5, names=_PHE_NAMES)
    ligand = [
        _atom(6, "N", (0.0, 0.0, 4.0), name="NZ", resname="LYS", chain_id="L", resseq=1, role="ligand", formal_charge=1),
        _atom(7, "C", (0.0, 0.0, 5.5), name="CE", resname="LYS", chain_id="L", resseq=1, role="ligand"),
    ]
    bonds = _ring_bonds(0) + [(6, 7, 1.0)]
    return complex_from_parts(protein + ligand, bonds, "LYS")


def halogen_bond() -> TypedComplex:
    """Chlorobenzene chlorine to an acetone oxygen. Distances are Angstrom."""
    # C-Cl along +x, Cl at the origin, carbonyl O at 3.0 A, acceptor angle 120 deg.
    ligand = [
        _atom(0, "C", (-1.74, 0.0, 0.0), name="C1", resname="LIG", chain_id="L", resseq=1, role="ligand"),
        _atom(1, "Cl", (0.0, 0.0, 0.0), name="CL1", resname="LIG", chain_id="L", resseq=1, role="ligand"),
    ]
    carbon = np.array([3.0, 0.0, 0.0]) + 1.22 * np.array([0.5, 0.8660254, 0.0])
    protein = [
        _atom(2, "O", (3.0, 0.0, 0.0), name="O", resname="ACE", chain_id="A", resseq=1, role="protein"),
        _atom(3, "C", tuple(float(v) for v in carbon), name="C", resname="ACE", chain_id="A", resseq=1, role="protein"),
    ]
    bonds = [(0, 1, 1.0), (2, 3, 2.0)]
    return complex_from_parts(ligand + protein, bonds)


def salt_bridge() -> TypedComplex:
    """Asp carboxylate oxygens 3.5 Angstrom from an Arg CZ."""
    ligand = [
        _atom(0, "C", (0.0, 0.0, 0.0), name="CZ", resname="ARG", chain_id="L", resseq=1, role="ligand", formal_charge=1),
        _atom(1, "N", (0.0, 1.15, 0.0), name="NH1", resname="ARG", chain_id="L", resseq=1, role="ligand"),
        _atom(2, "N", (0.0, -1.15, 0.0), name="NH2", resname="ARG", chain_id="L", resseq=1, role="ligand"),
    ]
    protein = [
        _atom(3, "O", (3.5, 0.6, 0.0), name="OD1", resname="ASP", chain_id="A", resseq=8, role="protein"),
        _atom(4, "O", (3.5, -0.6, 0.0), name="OD2", resname="ASP", chain_id="A", resseq=8, role="protein"),
        _atom(5, "C", (4.3, 0.0, 0.0), name="CG", resname="ASP", chain_id="A", resseq=8, role="protein"),
    ]
    bonds = [(0, 1, 1.0), (0, 2, 1.0), (5, 3, 1.0), (5, 4, 2.0)]
    return complex_from_parts(ligand + protein, bonds, "ARG")


def metal_above_ring() -> TypedComplex:
    """Zinc 4 Angstrom above benzene. It must not be called a pi-cation."""
    protein = _ring_atoms(_hexagon(), role="protein", resname="PHE", chain="A", resseq=1, names=_PHE_NAMES)
    ligand = [
        _atom(6, "Zn", (0.0, 0.0, 4.0), name="ZN", resname="ZN", chain_id="L", resseq=1, role="ligand"),
    ]
    return complex_from_parts(protein + ligand, _ring_bonds(0), "ZN")


def smiles_with_coords(smiles: str) -> Chem.Mol:
    """Parse SMILES. No coordinates yet, so no Angstrom values are assigned."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(smiles)
    return mol
