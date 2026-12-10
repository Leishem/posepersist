"""Tests for Phase 2 contact feature extraction."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from core.io import read_complex
from core.prep import prepare
from core.typing import type_structure
from models.lgbm.features import (
    EXTENDED_FEATURE_NAMES,
    FEATURE_NAMES,
    GEOMETRIC_FEATURE_NAMES,
    RESTORED_ANGLE_NAMES,
    extract_contact_features,
    mask_unrecorded_geometry,
)
from rules.engine import detect


def test_feature_schema_no_id_leakage_and_values() -> None:
    pdb_path = Path("data/raw/pdb20/3ptb.pdb")
    sdf_path = Path("data/ccd/BEN.sdf")
    if not pdb_path.is_file() or not sdf_path.is_file():
        return
    structure = read_complex(pdb_path, "BEN", ligand_sdf=sdf_path)
    prepared, _ = prepare(structure, use_propka=False)
    typed = type_structure(prepared)
    report = detect(typed, "candidates")
    rows = extract_contact_features(typed, report)

    assert len(rows) == len(report["contacts"])
    assert len(rows) > 0
    for name in FEATURE_NAMES:
        assert "resseq" not in name
        assert "pdb" not in name
        assert name in rows[0]
    assert len(EXTENDED_FEATURE_NAMES) == len(FEATURE_NAMES) + 2
    for name in RESTORED_ANGLE_NAMES:
        assert name in rows[0]
    for contact, row in zip(report["contacts"], rows, strict=True):
        angles = contact.get("angles", {})
        if contact["type"] in {"pi_donor_hbond", "pi_sigma"} and ("xh_centroid" in angles or "dh_centroid" in angles):
            expected = float(angles.get("dh_centroid", angles.get("xh_centroid")))
            assert math.isclose(row["pi_h_angle_deg"], expected, abs_tol=1e-4)
        if contact["type"] == "donor_donor" and "pointing" in angles:
            assert math.isclose(row["donor_donor_angle_deg"], float(angles["pointing"]), abs_tol=1e-4)

    assert set(GEOMETRIC_FEATURE_NAMES).issubset(set(FEATURE_NAMES))
    # Every contact has positive distance and nonzero 8 A pocket density
    for row in rows:
        assert row["distance_a"] > 0.0
        assert row["lig_heavy_within_8a"] >= 1.0
        assert row["prot_heavy_within_8a"] >= 1.0
        assert row["lig_sasa_a2"] >= 0.0
        assert row["prot_sasa_a2"] >= 0.0
        assert row["sse_helix"] + row["sse_sheet"] + row["sse_coil"] == 1.0
        flags = [name for name in FEATURE_NAMES if name.startswith("type_") and row[name] == 1.0]
        assert len(flags) == 1
        if flags[0] == "type_hydrophobic":
            assert math.isnan(row["angle_dha_deg"])


def test_unrecorded_angle_is_missing() -> None:
    """A hydrophobic contact has no hydrogen-bond angle. Degrees must not be stored as 0."""
    names = FEATURE_NAMES
    x = np.zeros((2, len(names)), dtype=np.float32)
    dha = names.index("angle_dha_deg")
    x[0, dha] = 160.0
    out = mask_unrecorded_geometry(x, np.array(["hbond", "hydrophobic"]))
    assert out[0, dha] == 160.0
    assert math.isnan(float(out[1, dha]))
