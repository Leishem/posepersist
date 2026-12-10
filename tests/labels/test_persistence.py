"""Tests for MD trajectory persistence labeling with symmetry flips and pocket exit."""

from __future__ import annotations

import numpy as np
from core.structure import AtomRecord, BondRecord, Structure
from core.typing import type_structure
from labels.persistence import align_prepared_trajectory, half_trajectory_pearson_r, label_trajectory_persistence


def _complex_for_traj():
    """Build an ASP + PHE pocket with a ligand having a salt-bridge/H-bond and a transient contact."""
    atoms = [
        # Protein CA backbone anchors for Kabsch alignment (0, 1, 2)
        AtomRecord(0, 1, "CA", "C", "ASP", "A", 10, "", np.array([0.0, 0.0, 0.0]), 1.0, 0.0, "", 0, "protein"),
        AtomRecord(1, 2, "CA", "C", "PHE", "A", 20, "", np.array([8.0, 0.0, 0.0]), 1.0, 0.0, "", 0, "protein"),
        AtomRecord(2, 3, "CA", "C", "ALA", "A", 30, "", np.array([4.0, 8.0, 0.0]), 1.0, 0.0, "", 0, "protein"),
        # ASP OD1 (3), OD2 (4)
        AtomRecord(3, 4, "OD1", "O", "ASP", "A", 10, "", np.array([2.8, 2.0, 0.0]), 1.0, 0.0, "", 0, "protein"),
        AtomRecord(4, 5, "OD2", "O", "ASP", "A", 10, "", np.array([4.8, 2.0, 0.0]), 1.0, 0.0, "", -1, "protein"),
        # ALA CB (5)
        AtomRecord(5, 6, "CB", "C", "ALA", "A", 30, "", np.array([4.0, 7.0, 0.0]), 1.0, 0.0, "", 0, "protein"),
        # Ligand N1 (6) and C2 (7)
        AtomRecord(6, 7, "N1", "N", "LIG", "L", 1, "", np.array([2.8, 4.9, 0.0]), 1.0, 0.0, "", 1, "ligand"),
        AtomRecord(7, 8, "C2", "C", "LIG", "L", 1, "", np.array([4.0, 3.5, 0.0]), 1.0, 0.0, "", 0, "ligand"),
    ]
    bonds = [BondRecord(6, 7, 1.0)]
    structure = Structure(atoms=atoms, bonds=bonds, ligand_name="LIG", source="fixture")
    typed = type_structure(structure)
    contacts = [
        {
            "contact_id": "c_sb",
            "type": "salt_bridge",
            "ligand_atoms": [{"index": 6, "name": "N1", "element": "N"}],
            "protein_atoms": [{"index": 3, "name": "OD1", "element": "O"}],
            "residue_id": {"chain_id": "A", "resseq": 10, "icode": "", "resname": "ASP"},
            "distance": 2.9,
        },
        {
            "contact_id": "c_hyd",
            "type": "hydrophobic",
            "ligand_atoms": [{"index": 7, "name": "C2", "element": "C"}],
            "protein_atoms": [{"index": 5, "name": "CB", "element": "C"}],
            "residue_id": {"chain_id": "A", "resseq": 30, "icode": "", "resname": "ALA"},
            "distance": 3.5,
        },
    ]
    return typed, contacts


def test_symmetric_flip_preserves_occupancy_and_transient_drops() -> None:
    typed, contacts = _complex_for_traj()
    base = typed.structure.coords()
    traj = np.repeat(base[None, :, :], 10, axis=0)
    # Frames 5..9: ASP carboxylate flips so OD1 and OD2 swap coordinates
    for f in range(5, 10):
        traj[f, 3], traj[f, 4] = base[4].copy(), base[3].copy()
        # Move ligand C2 away from ALA CB after frame 3
        traj[f, 7] = base[7] + np.array([0.0, -4.0, 0.0])
    for f in range(3, 5):
        traj[f, 7] = base[7] + np.array([0.0, -4.0, 0.0])

    summary = label_trajectory_persistence(typed, contacts, traj, equilibration_fraction=0.1)
    by_id = {lbl.contact_id: lbl for lbl in summary.labels}
    assert by_id["c_sb"].strict_occupancy == 1.0
    assert by_id["c_sb"].persistent_binary is True
    assert by_id["c_hyd"].strict_occupancy < 0.3
    assert by_id["c_hyd"].persistent_binary is False
    r = half_trajectory_pearson_r(summary.labels)
    assert abs(r - 1.0) < 1e-6


def test_ligand_pocket_exit_flagged() -> None:
    typed, contacts = _complex_for_traj()
    base = typed.structure.coords()
    traj = np.repeat(base[None, :, :], 6, axis=0)
    traj[3:, 6:8] += np.array([6.0, 0.0, 0.0])
    summary = label_trajectory_persistence(typed, contacts, traj, equilibration_fraction=0.2)
    assert summary.ligand_left_pocket is True
    assert summary.max_ligand_rmsd_a > 4.0


def test_align_prepared_trajectory_maps_heavy_and_added_h() -> None:
    typed, contacts = _complex_for_traj()
    raw_base = typed.structure.coords()
    raw_traj = np.repeat(raw_base[None, :, :], 4, axis=0)
    raw_traj[1:, 6] += np.array([1.2, 0.0, 0.0])
    # Simulate prepare() adding one H bonded to ligand atom 6 and removing nothing
    prep_atoms = list(typed.structure.atoms) + [
        AtomRecord(8, 9, "HN1", "H", "LIG", "L", 1, "", raw_base[6] + np.array([0.0, 1.0, 0.0]), 1.0, 0.0, "", 0, "ligand")
    ]
    prep_bonds = list(typed.structure.bonds) + [BondRecord(6, 8, 1.0)]
    prep = Structure(atoms=prep_atoms, bonds=prep_bonds, ligand_name="LIG", source="fixture")
    aligned = align_prepared_trajectory(prep, raw_traj, np.array([6, 6, 6, 8, 8, 6, 7, 6]))
    assert aligned.shape == (4, 9, 3)
    assert np.allclose(aligned[:, :8, :], raw_traj, atol=1e-5)
    # Bonded H rides with heavy atom 6
    assert np.allclose(aligned[2, 8] - aligned[0, 8], np.array([1.2, 0.0, 0.0]), atol=1e-5)
