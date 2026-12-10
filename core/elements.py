"""Element tables. Distances that use these radii are in Angstrom."""

from __future__ import annotations

# Bondi, J. Phys. Chem. 1964, 68, 441-451. Missing elements use 1.80 A.
BONDI_RADIUS_A: dict[str, float] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "ZN": 1.39,
    "MG": 1.73,
    "FE": 1.56,
    "CA": 2.31,
    "MN": 1.61,
    "CU": 1.40,
    "NA": 2.27,
    "K": 2.75,
}

METALS: frozenset[str] = frozenset(
    {
        "LI",
        "NA",
        "K",
        "MG",
        "CA",
        "MN",
        "FE",
        "CO",
        "NI",
        "CU",
        "ZN",
        "MO",
        "CD",
        "HG",
    }
)

WATER_NAMES: frozenset[str] = frozenset({"HOH", "WAT", "DOD", "H2O", "TIP", "SOL"})

STANDARD_AMINO_ACIDS: frozenset[str] = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
        "HID",
        "HIE",
        "HIP",
        "ASH",
        "GLH",
        "LYN",
        "CYM",
        "CYX",
    }
)

# Main-chain atom name to interaction flags. PRO nitrogen has no hydrogen-bond donor.
MAIN_CHAIN_FLAGS: dict[str, frozenset[str]] = {
    "N": frozenset({"hbd"}),
    "O": frozenset({"hba"}),
    "OXT": frozenset({"hba", "anion"}),
}

# Side-chain flags used when a residue graph cannot be sanitized.
SIDE_CHAIN_FLAGS: dict[str, dict[str, frozenset[str]]] = {
    "SER": {"OG": frozenset({"hbd", "hba"})},
    "THR": {"OG1": frozenset({"hbd", "hba"})},
    "TYR": {"OH": frozenset({"hbd", "hba"})},
    "CYS": {"SG": frozenset({"hbd", "hba"})},
    "CYM": {"SG": frozenset({"hba", "anion"})},
    "ASN": {"OD1": frozenset({"hba"}), "ND2": frozenset({"hbd"})},
    "GLN": {"OE1": frozenset({"hba"}), "NE2": frozenset({"hbd"})},
    "ASP": {"OD1": frozenset({"hba", "anion"}), "OD2": frozenset({"hba", "anion"})},
    "ASH": {"OD1": frozenset({"hba"}), "OD2": frozenset({"hbd", "hba"})},
    "GLU": {"OE1": frozenset({"hba", "anion"}), "OE2": frozenset({"hba", "anion"})},
    "GLH": {"OE1": frozenset({"hba"}), "OE2": frozenset({"hbd", "hba"})},
    "LYS": {"NZ": frozenset({"hbd", "cation"})},
    "LYN": {"NZ": frozenset({"hbd", "hba"})},
    "ARG": {
        "NE": frozenset({"hbd"}),
        "NH1": frozenset({"hbd", "cation"}),
        "NH2": frozenset({"hbd", "cation"}),
        "CZ": frozenset({"cation"}),
    },
    "HIS": {"ND1": frozenset({"hba"}), "NE2": frozenset({"hbd"})},
    "HIE": {"ND1": frozenset({"hba"}), "NE2": frozenset({"hbd"})},
    "HID": {"ND1": frozenset({"hbd"}), "NE2": frozenset({"hba"})},
    "HIP": {"ND1": frozenset({"hbd", "cation"}), "NE2": frozenset({"hbd", "cation"})},
    "TRP": {"NE1": frozenset({"hbd"})},
}

# Formal charge placed on the charge-center atom at pH 7.4.
# Carboxylate charge is shared by recording both oxygens as anions; the center
# used for salt bridges is the mean of those oxygens, so the formal charge on
# each oxygen is -1 only as a flag. Salt-bridge geometry uses one center.
RESIDUE_FORMAL_CHARGE: dict[str, int] = {
    "ASP": -1,
    "GLU": -1,
    "CYM": -1,
    "LYS": 1,
    "ARG": 1,
    "HIP": 1,
}

CHARGE_CENTER_ATOMS: dict[str, tuple[str, ...]] = {
    "ASP": ("OD1", "OD2"),
    "GLU": ("OE1", "OE2"),
    "CYM": ("SG",),
    "LYS": ("NZ",),
    "ARG": ("CZ",),
    "HIP": ("ND1", "NE2"),
}

CHARGED_AT_PH74: frozenset[str] = frozenset({"ASP", "GLU", "LYS", "ARG"})


def normalize_element(symbol: str) -> str:
    """Return a conventional element symbol such as Cl or Zn. No physical units."""
    text = symbol.strip()
    if not text:
        return ""
    if len(text) == 1:
        return text.upper()
    return text[0].upper() + text[1:].lower()


def element_key(symbol: str) -> str:
    """Return the uppercase key used in radius tables. No physical units."""
    return symbol.strip().upper()


def bondi_radius(symbol: str) -> float:
    """Return the Bondi van der Waals radius in Angstrom."""
    return BONDI_RADIUS_A.get(element_key(symbol), 1.80)


def vdw_sum(element_a: str, element_b: str) -> float:
    """Return the sum of Bondi radii in Angstrom."""
    return bondi_radius(element_a) + bondi_radius(element_b)
