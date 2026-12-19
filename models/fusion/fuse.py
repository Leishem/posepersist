"""Phase 4 fusion of persistence, SAPT energy, OOD flags, and solvent damping.

Distances are Angstrom, angles are degrees, energies are kcal/mol (negative =
attractive).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import jsonschema
import numpy as np
import yaml
from core.structure import AtomRecord, TypedComplex

from models.energy.typing import SAPTComponents, TierThresholds, classify_sapt_contact

_DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "fusion.yaml"
_SCHEMA_PATH = Path(__file__).resolve().with_name("scored_report.schema.json")


@dataclass(frozen=True)
class ContactPrediction:
    """Inputs from the persistence and energy ML heads for one candidate contact."""

    persistence: float
    uncertainty: float
    sapt: SAPTComponents
    ood: bool = False
    report_energy: bool = True


@dataclass(frozen=True)
class FusionConfig:
    """Solvent damping scales and tier edges (kcal/mol)."""

    tier_edges: TierThresholds
    solvent_damping: dict[str, float]
    uncertainty_ood_threshold: float = 0.35
    fitted_on_val: bool = False
    gnn_blend_weight: float = 0.5


def load_fusion_config(path: str | Path | None = None) -> FusionConfig:
    """Load `configs/fusion.yaml`. Energy thresholds are kcal/mol."""
    src = Path(path) if path is not None else _DEFAULT_CONFIG
    raw = yaml.safe_load(src.read_text(encoding="utf-8"))
    te = raw["tier_edges"]
    thresholds = TierThresholds(
        strong_max=float(te["strong_max"]),
        moderate_max=float(te["moderate_max"]),
        weak_max=float(te["weak_max"]),
        repulsive_min=float(te["repulsive_min"]),
    )
    damping = {str(k): float(v) for k, v in raw["solvent_damping"].items()}
    return FusionConfig(
        tier_edges=thresholds,
        solvent_damping=damping,
        uncertainty_ood_threshold=float(raw.get("uncertainty_ood_threshold", 0.35)),
        fitted_on_val=bool(raw.get("fitted_on_val", False)),
        gnn_blend_weight=float(raw.get("gnn_blend_weight", 0.5)),
    )


def _tier_from_damped_energy(damped_kcal: float, edges: TierThresholds) -> str:
    """Map damped interaction energy (kcal/mol) to strength tier."""
    if damped_kcal >= edges.repulsive_min:
        return "repulsive"
    if damped_kcal <= edges.strong_max:
        return "strong"
    if damped_kcal <= edges.moderate_max:
        return "moderate"
    if damped_kcal <= edges.weak_max:
        return "weak"
    return "negligible"


def fuse_contact(
    contact: dict,
    prediction: ContactPrediction,
    ligand_flags: set[str],
    protein_flags: set[str],
    config: FusionConfig,
) -> dict:
    """Combine rule candidate, persistence, and SAPT prediction into one scored contact.

    Energies are kcal/mol. When `ood` is True, falls back to the Phase 0 rule type.
    """
    rule_type = str(contact.get("type", "vdw"))
    ring_ang = contact.get("angles", {}).get("normal", contact.get("angles", {}).get("plane"))
    classified = classify_sapt_contact(
        prediction.sapt,
        ligand_flags,
        protein_flags,
        ring_angle_deg=float(ring_ang) if ring_ang is not None else None,
        candidate_type=rule_type,
        thresholds=config.tier_edges,
    )
    # The geometric rule type is the contact class. The energy label is not used.
    final_type = rule_type
    _ = classified.contact_type
    damping = float(config.solvent_damping.get(final_type, config.solvent_damping.get("default", 0.5)))
    damped_kcal = float(prediction.sapt.total * damping)
    tier = _tier_from_damped_energy(damped_kcal, config.tier_edges)

    pers = max(0.0, min(1.0, float(prediction.persistence)))
    unc = max(0.0, float(prediction.uncertainty))

    scored = {
        "contact_id": str(contact["contact_id"]),
        "type": final_type,
        "rule_type": rule_type,
        "persistence": round(pers, 4),
        "uncertainty": round(unc, 4),
        "ligand_atoms": list(contact["ligand_atoms"]),
        "protein_atoms": list(contact["protein_atoms"]),
        "residue_id": dict(contact["residue_id"]),
        "distance": float(contact["distance"]),
        "preset_flags": dict(contact.get("preset_flags", {})),
    }
    # The tier and the out-of-domain flag are readings of the energy head. When
    # that head did not run they are not written at all, rather than written
    # from an all-zero energy, which would label every contact negligible and
    # hide it. Without them the display falls back to the preset flags, which
    # is the geometric strength the rule engine actually measured.
    if prediction.report_energy:
        scored["tier"] = tier
        scored["ood"] = bool(prediction.ood)
        scored["solvent_damping"] = round(damping, 4)
        scored["damped_kcal_mol"] = round(damped_kcal, 4)
        scored["sapt_kcal_mol"] = prediction.sapt.as_dict()
    if "angles" in contact:
        scored["angles"] = dict(contact["angles"])
    if "geometry" in contact:
        scored["geometry"] = dict(contact["geometry"])
    return scored


def fuse_report(
    typed: TypedComplex,
    report: dict,
    predictions: dict[str, ContactPrediction],
    *,
    config: FusionConfig | None = None,
) -> dict:
    """Fuse ML head predictions for all contacts in a Phase 0 report.

    Distances are Angstrom, angles are degrees, energies are kcal/mol.
    """
    cfg = config or load_fusion_config()
    by_idx: dict[int, AtomRecord] = {a.index: a for a in typed.atoms}

    scored_contacts: list[dict] = []
    for contact in report.get("contacts", []):
        cid = str(contact["contact_id"])
        pred = predictions.get(cid)
        if pred is None:
            continue
        lflags: set[str] = set()
        for a in contact.get("ligand_atoms", []):
            rec = by_idx.get(int(a["index"]))
            if rec is not None:
                lflags.update(rec.flags)
        pflags: set[str] = set()
        for a in contact.get("protein_atoms", []):
            rec = by_idx.get(int(a["index"]))
            if rec is not None:
                pflags.update(rec.flags)
        scored_contacts.append(fuse_contact(contact, pred, lflags, pflags, cfg))

    # Residue summary
    res_groups: dict[tuple[str, int, str, str], list[dict]] = {}
    for c in scored_contacts:
        r = c["residue_id"]
        key = (str(r["chain_id"]), int(r["resseq"]), str(r["icode"]), str(r["resname"]))
        res_groups.setdefault(key, []).append(c)

    summaries: list[dict] = []
    for key in sorted(res_groups):
        items = res_groups[key]
        summaries.append(
            {
                "residue_id": dict(items[0]["residue_id"]),
                "types": sorted({str(item["type"]) for item in items}),
                # Absent when the energy head did not run, which is the default.
                "tiers": sorted({str(item["tier"]) for item in items if "tier" in item}),
                "n_contacts": len(items),
                "max_persistence": max(float(item["persistence"]) for item in items),
                "min_distance": min(float(item["distance"]) for item in items),
            }
        )

    energy_used = any("sapt_kcal_mol" in item for item in scored_contacts)
    return {
        "schema_version": "1.0.0",
        "units": {"distance": "angstrom", "angle": "degree", "energy": "kcal/mol"},
        "source": str(report.get("source", typed.structure.source)),
        "ligand": str(report.get("ligand", typed.structure.ligand_name)),
        "caveats": {
            "persistence": "Stable over the 8 ns MISATO label window, starting from this pose.",
            "energy": (
                "Relative interaction strength from a gas-phase SAPT model, not binding affinity."
                if energy_used
                else "No interaction energy was computed for this report."
            ),
        },
        "contacts": scored_contacts,
        "residue_summary": summaries,
        "covalent_links": list(report.get("covalent_links", [])),
        "warnings": list(report.get("warnings", [])),
    }


def fit_damping_and_tier_edges(val_rows: list[dict[str, object]]) -> FusionConfig:
    """Fit per-type solvent damping and tier edges on validation data.

    Each row in `val_rows` provides `type`, `sapt_all` (kcal/mol), and
    `persistence` (fraction in [0, 1]).
    """
    by_type: dict[str, list[tuple[float, float]]] = {}
    for row in val_rows:
        ctype = str(row["type"])
        sapt_all = float(row["sapt_all"])  # type: ignore[arg-type]
        pers = float(row["persistence"])  # type: ignore[arg-type]
        by_type.setdefault(ctype, []).append((sapt_all, pers))

    # Scale each type so persistent attractive contacts sit near -2.5 kcal/mol
    damping: dict[str, float] = {"default": 0.5}
    damped_attractive: list[float] = []
    for ctype, pairs in by_type.items():
        neg = [abs(e) for e, p in pairs if e < -0.1 and p >= 0.5]
        if neg:
            med = float(np.median(neg))
            scale = max(0.05, min(1.0, 2.5 / med))
        else:
            scale = 0.5
        damping[ctype] = round(scale, 4)
        for e, _ in pairs:
            if e < 0.0:
                damped_attractive.append(e * scale)

    if len(damped_attractive) >= 3:
        arr = np.sort(np.asarray(damped_attractive, dtype=float))
        strong_max = float(np.quantile(arr, 0.25))
        moderate_max = float(np.quantile(arr, 0.55))
        weak_max = min(-0.2, float(np.quantile(arr, 0.85)))
    else:
        strong_max, moderate_max, weak_max = -3.5, -1.5, -0.4

    edges = TierThresholds(
        strong_max=round(strong_max, 4),
        moderate_max=round(max(strong_max + 0.1, moderate_max), 4),
        weak_max=round(max(moderate_max + 0.1, weak_max), 4),
        repulsive_min=0.4,
    )
    return FusionConfig(tier_edges=edges, solvent_damping=damping, fitted_on_val=True)


def validate_scored_report(report: dict) -> list[str]:
    """Validate a Phase 4 scored report against `scored_report.schema.json`. No units."""
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    return [error.message for error in validator.iter_errors(report)]
