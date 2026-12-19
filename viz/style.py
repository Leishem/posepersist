"""Colour-blind-safe styling for 2D/3D interaction diagrams.

Distances in hover/legend metadata are Angstrom. Energies are kcal/mol.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.elements import WATER_NAMES

# What the displayed number is, and what it is not. The energy head is not part
# of the default view, so no energy is named here: a reader who sees a figure
# without the surrounding text should not infer one was used.
CAVEAT_TEXT = (
    "Persistence is the forecast probability that a contact present in this pose "
    "survives at least half of an 8 ns window of molecular dynamics, the window the "
    "MISATO training labels cover. It is not a binding affinity and it is not a "
    "measurement."
)

# The two contact types the test split cannot support a within-type score for:
# steric clash carries no persistent contact at all, and pi-sigma carries three
# in 141,002 rows. The scorer still returns a probability for them, because it
# is handed a candidate like any other, but the interface prints Unvalidated
# instead, so a number no part of the evaluation supports is never shown beside
# numbers that are supported. Both the interface and the submission audit read
# this one definition, so the two cannot drift apart.
UNSCOREABLE_TYPES: frozenset[str] = frozenset({"bump", "pi_sigma", "covalent"})
UNSCOREABLE_LABEL = "Unvalidated"

# Okabe-Ito / Paul Tol inspired palette grouped by interaction family.
# Colors are hex sRGB strings; checked for deuteranopia and protanopia separation.
TYPE_COLORS: dict[str, str] = {
    # Hydrogen bonds: deep blue / sky / cyan-teal
    "hbond": "#0072B2",
    "ch_o": "#4477AA",
    "pi_donor_hbond": "#3399CC",
    "water_bridge": "#2EC4B6",
    # Electrostatic / ionic: warm amber / gold / magenta
    "salt_bridge": "#E69F00",
    "attractive_charge": "#F0C808",
    "pi_cation": "#CC79A7",
    "pi_anion": "#AA3377",
    # Aromatic / pi stacking: indigo / purple
    "pi_pi_parallel": "#332288",
    "pi_pi_t_shaped": "#6A3D9A",
    "amide_pi": "#756BB1",
    "pi_lone_pair": "#9E9AC8",
    # Hydrophobic / aliphatic / sulfur: Okabe-Ito bluish-green / slate
    "hydrophobic": "#009E73",
    "alkyl": "#8D6E63",
    "pi_alkyl": "#E07A3D",
    "pi_sigma": "#7B2D8E",
    "pi_sulfur": "#B2AB20",
    "vdw": "#999999",
    # Halogen & metal: sky cyan / dark navy
    "halogen": "#56B4E9",
    "metal_coordination": "#1D3557",
    # Unfavorable / clashes: Tol bright vermilion-red / wine
    "bump": "#CC3311",
    "donor_donor": "#D55E00",
    "acceptor_acceptor": "#C51B7D",
    "same_charge": "#882255",
    # Covalent annotation: near-black, distinct from polar and clash colours
    "covalent": "#222222",
}

# Contacts drawn from a ring or plane center, Discovery Studio style.
RING_CENTER_TYPES: frozenset[str] = frozenset(
    {
        "pi_pi_parallel",
        "pi_pi_t_shaped",
        "amide_pi",
        "pi_cation",
        "pi_anion",
        "pi_alkyl",
        "pi_sigma",
        "pi_sulfur",
        "pi_lone_pair",
        "pi_donor_hbond",
    }
)

# A ring stack already accounts for that pair. Atom-pair lines are not drawn again.
STACK_TYPES: frozenset[str] = frozenset({"pi_pi_parallel", "pi_pi_t_shaped", "amide_pi"})
CROWD_TYPES: frozenset[str] = frozenset({"hydrophobic", "alkyl", "pi_alkyl"})
# Atom-pair contacts that repeat a pi-pi stack and should not be drawn again.
REPEATED_BY_STACK: frozenset[str] = CROWD_TYPES | {"pi_lone_pair"}
# Extra lines that end on a ring atom and hide the center-to-center stack.
HIDDEN_WHEN_STACKED: frozenset[str] = REPEATED_BY_STACK | {"pi_sigma", "ch_o", "vdw", "pi_donor_hbond"}
# Pi-alkyl is a weak contact. It stays out of the conventional and pi-stack groups.
_PI_STACK_TYPES: frozenset[str] = RING_CENTER_TYPES - {"pi_alkyl"}

# Display groups for the analyzer. "all" is handled by in_contact_group.
CONTACT_GROUPS: dict[str, frozenset[str]] = {
    "conventional": frozenset(
        {
            "hbond",
            "water_bridge",
            "salt_bridge",
            "attractive_charge",
            "halogen",
            "metal_coordination",
            "covalent",
            *_PI_STACK_TYPES,
        }
    ),
    "hydrogen bonds": frozenset({"hbond", "water_bridge", "pi_donor_hbond"}),
    "pi contacts": _PI_STACK_TYPES,
    "hydrophobic": CROWD_TYPES,
    "weak": frozenset({"hydrophobic", "alkyl", "pi_alkyl", "ch_o", "vdw"}),
    "unfavorable": frozenset({"bump", "donor_donor", "acceptor_acceptor", "same_charge"}),
}


def in_contact_group(contact_type: str, group: str) -> bool:
    """Return whether a contact type belongs to a display group. No units."""
    if group in {"", "all"}:
        return True
    allowed = CONTACT_GROUPS.get(group)
    if allowed is None:
        return True
    return contact_type in allowed


def is_ring_ring_stack(contact: dict) -> bool:
    """Return whether a contact joins two rings. No units.

    A ring side lists at least three atoms. A stack record with no atom lists
    is kept, because older reports stored only the type.
    """
    ctype = str(contact.get("type", ""))
    rule = str(contact.get("rule_type") or "")
    if ctype not in STACK_TYPES and rule not in STACK_TYPES:
        return False
    ligand = contact.get("ligand_atoms")
    protein = contact.get("protein_atoms")
    if not isinstance(ligand, list) or not isinstance(protein, list):
        return ctype in STACK_TYPES
    if len(ligand) == 0 and len(protein) == 0:
        return ctype in STACK_TYPES
    return len(ligand) >= 3 and len(protein) >= 3


def shown_contact_type(contact: dict) -> str:
    """Return the geometric contact type to draw. No units.

    `rule_type` is the rule-engine class. The stored `type` is ignored when
    `rule_type` is present, so an energy label cannot rename the contact.
    """
    rule = contact.get("rule_type")
    if isinstance(rule, str) and rule:
        return rule
    return str(contact.get("type", ""))


def is_water_contact(contact: dict) -> bool:
    """Return whether a contact is a water bridge or touches a water residue. No units."""
    if str(contact.get("type", "")) == "water_bridge":
        return True
    residue = contact.get("residue_id")
    if isinstance(residue, dict) and str(residue.get("resname", "")).upper() in WATER_NAMES:
        return True
    for key in ("ligand_atoms", "protein_atoms"):
        atoms = contact.get(key, [])
        if not isinstance(atoms, list):
            continue
        for atom in atoms:
            if isinstance(atom, dict) and str(atom.get("resname", "")).upper() in WATER_NAMES:
                return True
    return False


TIER_ORDER: dict[str, int] = {
    "strong": 4,
    "moderate": 3,
    "weak": 2,
    "negligible": 1,
    "repulsive": 0,
}

TIER_WIDTHS_PT: dict[str, float] = {
    "strong": 3.4,
    "moderate": 2.4,
    "weak": 1.6,
    "negligible": 1.0,
    "repulsive": 2.0,
}

_TYPE_LABELS: dict[str, str] = {
    "hbond": "Hydrogen bond",
    "ch_o": "C-H...O bond",
    "pi_donor_hbond": "Pi-donor H-bond",
    "water_bridge": "Water bridge",
    "salt_bridge": "Salt bridge",
    "attractive_charge": "Attractive charge",
    "pi_cation": "Pi-cation",
    "pi_anion": "Pi-anion",
    "pi_pi_parallel": "Pi-pi parallel",
    "pi_pi_t_shaped": "Pi-pi T-shaped",
    "amide_pi": "Amide-pi",
    "pi_lone_pair": "Pi-lone pair",
    "hydrophobic": "Hydrophobic",
    "alkyl": "Alkyl",
    "pi_alkyl": "Pi-alkyl",
    "pi_sigma": "Pi-sigma",
    "pi_sulfur": "Pi-sulfur",
    "vdw": "vdW contact",
    "halogen": "Halogen bond",
    "metal_coordination": "Metal coordination",
    "bump": "Unfavorable bump",
    "donor_donor": "Donor-donor clash",
    "acceptor_acceptor": "Acceptor-acceptor clash",
    "same_charge": "Same-charge repulsion",
    "covalent": "Covalent bond",
}


@dataclass(frozen=True)
class ContactStyle:
    """Visual encoding for one contact edge. Width is points, opacity is 0..1."""

    color: str
    width_pt: float
    opacity: float
    dashed: bool
    tier: str
    label: str


def type_label(contact_type: str) -> str:
    """Return human-readable label for a contact type. No physical units."""
    return _TYPE_LABELS.get(contact_type, contact_type.replace("_", " "))


def covalent_display_rows(report: dict) -> list[dict]:
    """Return covalent annotations as display contacts. Distances stay Angstrom."""
    from rules.engine import covalent_annotations

    return covalent_annotations(report)


def display_contacts(report: dict) -> list[dict]:
    """Return scored contacts plus covalent annotations. Distances stay Angstrom."""
    return [*list(report.get("contacts", [])), *covalent_display_rows(report)]


def infer_tier(contact: dict) -> str:
    """Return strength tier from ML score or Phase 0 preset fallback. No units."""
    explicit = contact.get("tier")
    if isinstance(explicit, str) and explicit in TIER_ORDER:
        return explicit
    ctype = str(contact.get("type", ""))
    if ctype == "covalent":
        return "strong"
    if ctype in {"bump", "donor_donor", "acceptor_acceptor", "same_charge"}:
        return "repulsive"
    flags = contact.get("preset_flags", {})
    if isinstance(flags, dict):
        if flags.get("strict"):
            return "strong"
        if flags.get("plip_like"):
            return "moderate"
        if flags.get("ds_compat"):
            return "weak"
    return "negligible"


def edge_style(contact: dict, *, uncertainty_threshold: float = 0.35) -> ContactStyle:
    """Map a scored or rule-only contact dict to visual style.

    Width encodes strength tier in points and opacity encodes persistence
    probability (0.30..0.95). A dashed line means an out-of-domain prediction,
    high uncertainty, or an unfavorable contact.
    """
    ctype = str(contact.get("type", "vdw"))
    color = TYPE_COLORS.get(ctype, "#666666")
    tier = infer_tier(contact)
    width_pt = TIER_WIDTHS_PT.get(tier, 1.4)

    persistence = contact.get("persistence")
    if isinstance(persistence, (int, float)):
        p_clamped = max(0.0, min(1.0, float(persistence)))
        opacity = 0.30 + 0.65 * p_clamped
    else:
        opacity = 0.85 if tier in {"strong", "moderate"} else 0.55

    ood = bool(contact.get("ood", False))
    uncertainty = contact.get("uncertainty")
    high_unc = isinstance(uncertainty, (int, float)) and float(uncertainty) >= uncertainty_threshold
    dashed = ood or high_unc
    if ctype in {"bump", "donor_donor", "acceptor_acceptor", "same_charge"}:
        dashed = True
    if ctype == "covalent":
        dashed = False
        opacity = 0.95

    dist = contact.get("distance")
    dist_txt = f"{float(dist):.2f} A" if isinstance(dist, (int, float)) else ""
    label = f"{type_label(ctype)} ({tier}{', ' + dist_txt if dist_txt else ''})"
    return ContactStyle(
        color=color,
        width_pt=width_pt,
        opacity=round(opacity, 3),
        dashed=dashed,
        tier=tier,
        label=label,
    )


def _hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    """Convert #RRGGBB to normalized linear-ish [0, 1] RGB. No units."""
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _srgb_to_linear(c: float) -> float:
    """Convert one sRGB channel to linear light. No units."""
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _simulate_cvd(hex_color: str, deficiency: str) -> tuple[float, float, float]:
    """Simulate deuteranopia or protanopia using Brettel/Vienot linear LMS matrices.

    Input and output are sRGB tuples in [0, 1]. No physical units.
    """
    r, g, b = (_srgb_to_linear(v) for v in _hex_to_rgb01(hex_color))
    # Vienot 1999 sRGB -> simulated sRGB linear approximations
    if deficiency == "deuteranopia":
        sr = 0.29275 * r + 0.70725 * g + 0.0 * b
        sg = 0.29275 * r + 0.70725 * g + 0.0 * b
        sb = -0.02234 * r + 0.02234 * g + 1.0 * b
    elif deficiency == "protanopia":
        sr = 0.11238 * r + 0.88762 * g + 0.0 * b
        sg = 0.11238 * r + 0.88762 * g + 0.0 * b
        sb = 0.00401 * r - 0.00401 * g + 1.0 * b
    else:
        raise ValueError(f"unknown deficiency: {deficiency}")
    return (max(0.0, min(1.0, sr)), max(0.0, min(1.0, sg)), max(0.0, min(1.0, sb)))


def check_palette_colorblind_safe(min_distance: float = 0.08) -> dict[str, object]:
    """Verify major interaction family colors stay distinct under deuteranopia/protanopia.

    Uses Euclidean distance in linear simulated RGB across core functional groups.
    Returns summary dict; `min_distance` is dimensionless in [0, sqrt(3)].
    """
    core_types = ("hbond", "salt_bridge", "pi_pi_parallel", "hydrophobic", "halogen", "bump")
    report: dict[str, object] = {"ok": True, "min_pair_distance": {}}
    min_map: dict[str, float] = {}
    for cvd in ("deuteranopia", "protanopia"):
        vecs = {t: _simulate_cvd(TYPE_COLORS[t], cvd) for t in core_types}
        smallest = 999.0
        for i, t1 in enumerate(core_types):
            for t2 in core_types[i + 1 :]:
                v1, v2 = vecs[t1], vecs[t2]
                d = ((v1[0] - v2[0]) ** 2 + (v1[1] - v2[1]) ** 2 + (v1[2] - v2[2]) ** 2) ** 0.5
                smallest = min(smallest, d)
        min_map[cvd] = round(smallest, 4)
        if smallest < min_distance:
            report["ok"] = False
    report["min_pair_distance"] = min_map
    return report
