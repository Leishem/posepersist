"""Tests for MD persistence symmetry grouping and H-capped fragment cutting."""

from __future__ import annotations

import numpy as np
from core.structure import AtomRecord, BondRecord, Structure
from labels.fragment import CAP_BOND_LENGTH_A, cut_contact_fragments
from labels.symmetry import equivalent_protein_indices, ligand_symmetry_groups, min_symmetric_distance


def _asp_and_phenyl_ligand() -> Structure:
    """Build an Asp-like side chain and a phenyl-substituted ligand. Coordinates are Angstrom."""
    atoms = [
        # Protein ASP A:50 (CA - CB - CG - OD1/OD2)
        AtomRecord(0, 1, "CA", "C", "ASP", "A", 50, "", np.array([0.0, 0.0, 0.0]), 1.0, 0.0, "", 0, "protein"),
        AtomRecord(1, 2, "CB", "C", "ASP", "A", 50, "", np.array([1.54, 0.0, 0.0]), 1.0, 0.0, "", 0, "protein"),
        AtomRecord(2, 3, "CG", "C", "ASP", "A", 50, "", np.array([2.30, 1.30, 0.0]), 1.0, 0.0, "", 0, "protein"),
        AtomRecord(3, 4, "OD1", "O", "ASP", "A", 50, "", np.array([3.54, 1.30, 0.0]), 1.0, 0.0, "", 0, "protein"),
        AtomRecord(4, 5, "OD2", "O", "ASP", "A", 50, "", np.array([1.70, 2.40, 0.0]), 1.0, 0.0, "", -1, "protein"),
        # Ligand: phenyl ring (5..10) + ethyl tail (11, 12) + donor NH (13)
        AtomRecord(5, 6, "C1", "C", "LIG", "L", 1, "", np.array([6.0, 0.0, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(6, 7, "C2", "C", "LIG", "L", 1, "", np.array([7.39, 0.0, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(7, 8, "C3", "C", "LIG", "L", 1, "", np.array([8.08, 1.20, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(8, 9, "C4", "C", "LIG", "L", 1, "", np.array([7.39, 2.40, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(9, 10, "C5", "C", "LIG", "L", 1, "", np.array([6.0, 2.40, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(10, 11, "C6", "C", "LIG", "L", 1, "", np.array([5.31, 1.20, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(11, 12, "C7", "C", "LIG", "L", 1, "", np.array([9.58, 1.20, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(12, 13, "C8", "C", "LIG", "L", 1, "", np.array([10.38, 2.40, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(13, 14, "N1", "N", "LIG", "L", 1, "", np.array([3.92, 1.20, 0.0]), 1.0, 0.0, "", 1, "ligand"),
    ]
    bonds = [
        BondRecord(0, 1, 1.0),
        BondRecord(1, 2, 1.0),
        BondRecord(2, 3, 2.0),
        BondRecord(2, 4, 1.0),
        BondRecord(5, 6, 1.5),
        BondRecord(6, 7, 1.5),
        BondRecord(7, 8, 1.5),
        BondRecord(8, 9, 1.5),
        BondRecord(9, 10, 1.5),
        BondRecord(10, 5, 1.5),
        BondRecord(7, 11, 1.0),
        BondRecord(11, 12, 1.0),
        BondRecord(10, 13, 1.0),
    ]
    return Structure(atoms=atoms, bonds=bonds, ligand_name="LIG", source="fixture")


def test_protein_and_ligand_symmetry_equivalence() -> None:
    structure = _asp_and_phenyl_ligand()
    assert equivalent_protein_indices(structure, 3) == (3, 4)
    assert equivalent_protein_indices(structure, 4) == (3, 4)
    assert equivalent_protein_indices(structure, 0) == (0,)

    lig_sym = ligand_symmetry_groups(structure)
    assert lig_sym[5] == (5, 9)  # ortho carbons C1 and C5
    assert lig_sym[6] == (6, 8)  # meta carbons C2 and C4

    # Swapping OD1 and OD2 coordinates gives the same min_symmetric_distance
    coords = structure.coords()
    d_before = min_symmetric_distance(coords, (13,), (3, 4))
    flipped = coords.copy()
    flipped[[3, 4]] = flipped[[4, 3]]
    d_after = min_symmetric_distance(flipped, (13,), (3, 4))
    assert abs(d_before - d_after) < 1e-9


def test_cut_contact_fragments_keeps_rings_and_caps_with_h() -> None:
    structure = _asp_and_phenyl_ligand()
    contact = {
        "ligand_atoms": [{"index": 13, "name": "N1", "element": "N"}],
        "protein_atoms": [{"index": 3, "name": "OD1", "element": "O"}],
        "residue_id": {"chain_id": "A", "resseq": 50, "icode": "", "resname": "ASP"},
    }
    pair = cut_contact_fragments(structure, contact, max_hops=1)
    assert pair.ligand.formal_charge == 1
    assert pair.protein.formal_charge == -1
    # Ring (6 C) + N1 kept whole; distant C8 cut and capped with H
    assert pair.ligand.elements.count("C") >= 6
    assert "H" in pair.ligand.elements
    assert len(pair.chemistry_hash) == 16

    # Verify capping H distance matches CAP_BOND_LENGTH_A["C"] when a C-C bond is cut
    if "H" in pair.ligand.elements:
        h_idx = pair.ligand.elements.index("H")
        h_coord = pair.ligand.coords[h_idx]
        heavy_coords = pair.ligand.coords[:h_idx]
        nearest = float(np.min(np.linalg.norm(heavy_coords - h_coord, axis=1)))
        assert abs(nearest - CAP_BOND_LENGTH_A["C"]) < 0.05
