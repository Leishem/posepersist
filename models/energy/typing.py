"""Map 4-component SAPT predictions and Phase 0 chemistry to interaction type and tier.

All energies are kcal/mol using the DES sign convention: negative values are
attractive (`elst`, `ind`, `disp`, and `total`) and positive `exch` is repulsive.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SAPTComponents:
    """Four SAPT0/SAPT energy components in kcal/mol."""

    elst: float
    exch: float
    ind: float
    disp: float

    @property
    def total(self) -> float:
        """Return total SAPT interaction energy in kcal/mol."""
        return float(self.elst + self.exch + self.ind + self.disp)

    def as_dict(self) -> dict[str, float]:
        """Return full component vector in kcal/mol for JSON/GUI serialization."""
        return {
            "sapt_elst": round(float(self.elst), 4),
            "sapt_exch": round(float(self.exch), 4),
            "sapt_ind": round(float(self.ind), 4),
            "sapt_disp": round(float(self.disp), 4),
            "sapt_all": round(self.total, 4),
        }


@dataclass(frozen=True)
class TierThresholds:
    """Energy thresholds (kcal/mol) for strength tiers, intended to be fitted on val."""

    strong_max: float = -5.0
    moderate_max: float = -2.0
    weak_max: float = -0.5
    repulsive_min: float = 0.5


DEFAULT_TIER_THRESHOLDS = TierThresholds()


@dataclass(frozen=True)
class SAPTTypedContact:
    """Classified interaction type, tier, and component vector (kcal/mol)."""

    contact_type: str
    tier: str
    dominant_term: str
    components: SAPTComponents


def _dominant_attractive_term(comp: SAPTComponents) -> str:
    """Return the most attractive SAPT term ('elst', 'ind', or 'disp'). Units: kcal/mol."""
    terms = {"elst": float(comp.elst), "ind": float(comp.ind), "disp": float(comp.disp)}
    return min(terms, key=lambda name: terms[name])


def _assign_tier(total_kcal: float, thresholds: TierThresholds) -> str:
    """Map total SAPT interaction energy (kcal/mol) to strength tier."""
    if total_kcal >= thresholds.repulsive_min:
        return "repulsive"
    if total_kcal <= thresholds.strong_max:
        return "strong"
    if total_kcal <= thresholds.moderate_max:
        return "moderate"
    if total_kcal <= thresholds.weak_max:
        return "weak"
    return "negligible"


def classify_sapt_contact(
    components: SAPTComponents,
    ligand_flags: set[str],
    protein_flags: set[str],
    *,
    ring_angle_deg: float | None = None,
    candidate_type: str | None = None,
    thresholds: TierThresholds = DEFAULT_TIER_THRESHOLDS,
) -> SAPTTypedContact:
    """Map predicted SAPT components (kcal/mol) and Phase 0 flags to contact type & tier.

    `ring_angle_deg` is degrees between ring normals when both partners are rings.
    """
    total = components.total
    tier = _assign_tier(total, thresholds)
    dominant = _dominant_attractive_term(components)

    if tier == "repulsive":
        if ("cation" in ligand_flags and "cation" in protein_flags) or ("anion" in ligand_flags and "anion" in protein_flags):
            ctype = "same_charge"
        elif "hbd" in ligand_flags and "hbd" in protein_flags and "hba" not in ligand_flags and "hba" not in protein_flags:
            ctype = "donor_donor"
        elif "hba" in ligand_flags and "hba" in protein_flags and "hbd" not in ligand_flags and "hbd" not in protein_flags:
            ctype = "acceptor_acceptor"
        else:
            ctype = "bump"
        return SAPTTypedContact(contact_type=ctype, tier=tier, dominant_term=dominant, components=components)

    if tier == "negligible":
        return SAPTTypedContact(contact_type="vdw", tier=tier, dominant_term=dominant, components=components)

    lig_ring = "aromatic" in ligand_flags or "pi" in ligand_flags
    prot_ring = "aromatic" in protein_flags or "pi" in protein_flags
    elst_mag = abs(min(0.0, components.elst))
    ind_mag = abs(min(0.0, components.ind))
    disp_mag = abs(min(0.0, components.disp))

    # 1. Metal coordination
    if "metal" in protein_flags or "metal" in ligand_flags:
        return SAPTTypedContact(contact_type="metal_coordination", tier=tier, dominant_term=dominant, components=components)

    # 2. Ionic / salt bridge
    both_charged = ("cation" in ligand_flags and "anion" in protein_flags) or ("anion" in ligand_flags and "cation" in protein_flags)
    if both_charged and elst_mag >= disp_mag:
        ctype = candidate_type if candidate_type in {"salt_bridge", "attractive_charge"} else "salt_bridge"
        return SAPTTypedContact(contact_type=ctype, tier=tier, dominant_term=dominant, components=components)

    # 3. Cation-pi / anion-pi (strong elst + induction with a ring)
    if ("cation" in ligand_flags and prot_ring) or ("cation" in protein_flags and lig_ring):
        if (elst_mag + ind_mag) >= 0.4 * (elst_mag + ind_mag + disp_mag):
            return SAPTTypedContact(contact_type="pi_cation", tier=tier, dominant_term=dominant, components=components)
    if ("anion" in ligand_flags and prot_ring) or ("anion" in protein_flags and lig_ring):
        if (elst_mag + ind_mag) >= 0.4 * (elst_mag + ind_mag + disp_mag):
            return SAPTTypedContact(contact_type="pi_anion", tier=tier, dominant_term=dominant, components=components)

    # 4. Halogen bond
    if ("halogen_donor" in ligand_flags and "hba" in protein_flags) or ("halogen_donor" in protein_flags and "hba" in ligand_flags):
        if elst_mag > 0.25 * (elst_mag + disp_mag):
            return SAPTTypedContact(contact_type="halogen", tier=tier, dominant_term=dominant, components=components)

    # 5. Hydrogen bond (elst-dominant + donor/acceptor)
    is_da = ("hbd" in ligand_flags and "hba" in protein_flags) or ("hba" in ligand_flags and "hbd" in protein_flags)
    if is_da and (dominant == "elst" or elst_mag >= 0.9 * disp_mag):
        return SAPTTypedContact(contact_type="hbond", tier=tier, dominant_term=dominant, components=components)

    # 6. Pi-pi stacking (disp-dominant + two rings)
    if lig_ring and prot_ring and disp_mag >= 0.45 * (elst_mag + disp_mag):
        if ring_angle_deg is not None and ring_angle_deg >= 50.0:
            return SAPTTypedContact(contact_type="pi_pi_t_shaped", tier=tier, dominant_term=dominant, components=components)
        return SAPTTypedContact(contact_type="pi_pi_parallel", tier=tier, dominant_term=dominant, components=components)

    # 7. Pi-alkyl / hydrophobic
    if (lig_ring and "hydrophobic" in protein_flags) or (prot_ring and "hydrophobic" in ligand_flags):
        return SAPTTypedContact(contact_type="pi_alkyl", tier=tier, dominant_term=dominant, components=components)

    if ("hydrophobic" in ligand_flags or "hydrophobic" in protein_flags) and dominant == "disp":
        return SAPTTypedContact(contact_type="hydrophobic", tier=tier, dominant_term=dominant, components=components)

    if candidate_type:
        return SAPTTypedContact(contact_type=candidate_type, tier=tier, dominant_term=dominant, components=components)
    return SAPTTypedContact(contact_type="vdw", tier=tier, dominant_term=dominant, components=components)
