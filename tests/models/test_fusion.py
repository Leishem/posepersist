"""Tests for Phase 4 fusion, schema validation, damping fit, and viz integration."""

from __future__ import annotations

import numpy as np
from core.structure import AtomRecord, BondRecord, Structure
from core.typing import type_structure
from models.energy.typing import SAPTComponents
from models.fusion.fuse import (
    ContactPrediction,
    fit_damping_and_tier_edges,
    fuse_report,
    load_fusion_config,
    validate_scored_report,
)
from viz.export import to_svg
from viz.layout2d import build_layout


def test_fusion_end_to_end_schema_ood_and_viz() -> None:
    atoms = [
        AtomRecord(0, 1, "C1", "C", "LIG", "L", 1, "", np.array([0.0, 0.0, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(1, 2, "O1", "O", "LIG", "L", 1, "", np.array([1.2, 0.0, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(2, 3, "N1", "N", "LIG", "L", 1, "", np.array([-1.3, 0.0, 0.0]), 1.0, 0.0, "", 1, "ligand"),
        AtomRecord(3, 4, "OD1", "O", "ASP", "A", 40, "", np.array([-4.1, 0.0, 0.0]), 1.0, 0.0, "", -1, "protein"),
        AtomRecord(4, 5, "NH", "N", "SER", "A", 80, "", np.array([4.0, 0.0, 0.0]), 1.0, 0.0, "", 0, "protein"),
    ]
    bonds = [BondRecord(0, 1, 2.0), BondRecord(0, 2, 1.0)]
    structure = Structure(atoms=atoms, bonds=bonds, ligand_name="LIG", source="fixture.pdb")
    typed = type_structure(structure)
    report = {
        "source": "fixture.pdb",
        "ligand": "LIG",
        "contacts": [
            {
                "contact_id": "c1",
                "type": "salt_bridge",
                "ligand_atoms": [{"index": 2, "serial": 3, "name": "N1", "element": "N"}],
                "protein_atoms": [{"index": 3, "serial": 4, "name": "OD1", "element": "O"}],
                "residue_id": {"chain_id": "A", "resseq": 40, "icode": "", "resname": "ASP"},
                "distance": 2.8,
                "preset_flags": {"strict": True, "plip_like": True, "ds_compat": True, "candidates": True},
            },
            {
                "contact_id": "c2",
                "type": "hbond",
                "ligand_atoms": [{"index": 1, "serial": 2, "name": "O1", "element": "O"}],
                "protein_atoms": [{"index": 4, "serial": 5, "name": "NH", "element": "N"}],
                "residue_id": {"chain_id": "A", "resseq": 80, "icode": "", "resname": "SER"},
                "distance": 2.8,
                "preset_flags": {"strict": True, "plip_like": True, "ds_compat": True, "candidates": True},
            },
        ],
        "warnings": [],
    }
    preds = {
        "c1": ContactPrediction(persistence=0.91, uncertainty=0.05, sapt=SAPTComponents(-80.0, 15.0, -10.0, -3.0), ood=False),
        "c2": ContactPrediction(persistence=0.45, uncertainty=0.40, sapt=SAPTComponents(-4.0, 2.0, -0.8, -0.9), ood=True),
    }
    cfg = load_fusion_config()
    scored = fuse_report(typed, report, preds, config=cfg)
    assert validate_scored_report(scored) == []
    by_id = {c["contact_id"]: c for c in scored["contacts"]}
    assert by_id["c1"]["type"] == "salt_bridge"
    assert by_id["c1"]["tier"] == "strong"
    assert by_id["c2"]["type"] == "hbond"  # OOD fallback keeps rule_type
    assert by_id["c2"]["ood"] is True

    # Hand off directly to Phase 5 layout and SVG
    layout = build_layout(structure, scored, mode="ml", seed=7)
    assert layout.collision_free
    svg = to_svg(layout)
    assert 'stroke-dasharray="6,4"' in svg


def test_fit_damping_and_tier_edges() -> None:
    rows = [
        {"type": "salt_bridge", "sapt_all": -80.0, "persistence": 0.9},
        {"type": "hbond", "sapt_all": -6.0, "persistence": 0.8},
        {"type": "hydrophobic", "sapt_all": -2.0, "persistence": 0.6},
        {"type": "hydrophobic", "sapt_all": -0.6, "persistence": 0.2},
    ]
    cfg = fit_damping_and_tier_edges(rows)
    assert cfg.fitted_on_val is True
    assert cfg.solvent_damping["salt_bridge"] < cfg.solvent_damping["hbond"] < cfg.solvent_damping["hydrophobic"]
    assert cfg.tier_edges.strong_max < cfg.tier_edges.moderate_max < cfg.tier_edges.weak_max


def test_ml_scorer_end_to_end_with_models() -> None:
    from models.energy.apnet_model import PairwiseSAPTEnergyModel
    from models.energy.ensemble import SAPTEnergyEnsemble
    from models.fusion.score_complex import MLScorer
    from models.gnn.pocket_gnn import PersistenceEnsemble, PocketPersistenceGNN

    atoms = [
        AtomRecord(0, 1, "C1", "C", "LIG", "L", 1, "", np.array([0.0, 0.0, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(1, 2, "O1", "O", "LIG", "L", 1, "", np.array([1.2, 0.0, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(2, 3, "CA", "C", "SER", "A", 80, "", np.array([4.8, 0.0, 0.0]), 1.0, 0.0, "", 0, "protein"),
        AtomRecord(3, 4, "OG", "O", "SER", "A", 80, "", np.array([4.0, 0.0, 0.0]), 1.0, 0.0, "", 0, "protein"),
    ]
    bonds = [BondRecord(0, 1, 2.0), BondRecord(2, 3, 1.0)]
    structure = Structure(atoms=atoms, bonds=bonds, ligand_name="LIG", source="fixture.pdb")
    typed = type_structure(structure)
    report = {
        "source": "fixture.pdb",
        "ligand": "LIG",
        "contacts": [
            {
                "contact_id": "c1",
                "type": "hbond",
                "ligand_atoms": [{"index": 1, "serial": 2, "name": "O1", "element": "O"}],
                "protein_atoms": [{"index": 3, "serial": 4, "name": "OG", "element": "O"}],
                "residue_id": {"chain_id": "A", "resseq": 80, "icode": "", "resname": "SER"},
                "distance": 2.8,
                "preset_flags": {"strict": True, "plip_like": True, "ds_compat": True, "candidates": True},
            }
        ],
        "warnings": [],
    }
    gnn = PersistenceEnsemble([PocketPersistenceGNN()])
    en = SAPTEnergyEnsemble([PairwiseSAPTEnergyModel()])
    scorer = MLScorer(lgbm=None, gnn=gnn, energy=en, device="cpu")
    scored = scorer(typed, report)
    assert validate_scored_report(scored) == []
    assert len(scored["contacts"]) == 1
    assert "sapt_kcal_mol" in scored["contacts"][0]
