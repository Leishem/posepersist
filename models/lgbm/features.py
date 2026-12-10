"""Contact-level feature extraction for the Phase 2 persistence model.

Distances are Angstrom, angles are degrees, SASA is Angstrom^2.
No residue sequence IDs or PDB-derived identifiers are included as features.
"""

from __future__ import annotations

import biotite.structure as bs
import numpy as np
from core.elements import BONDI_RADIUS_A
from core.structure import AtomRecord, Structure, TypedComplex
from rdkit import Chem
from scipy.spatial import cKDTree

_BACKBONE_NAMES = frozenset({"N", "CA", "C", "O", "OXT"})
_ROTATABLE_SMARTS = Chem.MolFromSmarts("[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]")

GEOMETRIC_FEATURE_NAMES: tuple[str, ...] = (
    "distance_a",
    "angle_dha_deg",
    "angle_haa_deg",
    "angle_normal_deg",
    "offset_a",
    "donor_angle_deg",
    "acceptor_angle_deg",
    "pass_strict",
    "pass_plip_like",
    "pass_ds_compat",
)

# One column per emitted contact type. Coarse buckets such as is_hydrophobic
# merge types whose persistence rates differ by orders of magnitude.
CONTACT_TYPES: tuple[str, ...] = (
    "hbond",
    "ch_o",
    "pi_donor_hbond",
    "water_bridge",
    "salt_bridge",
    "attractive_charge",
    "pi_cation",
    "pi_anion",
    "pi_pi_parallel",
    "pi_pi_t_shaped",
    "amide_pi",
    "pi_lone_pair",
    "hydrophobic",
    "alkyl",
    "pi_alkyl",
    "pi_sigma",
    "pi_sulfur",
    "vdw",
    "halogen",
    "metal_coordination",
    "bump",
    "donor_donor",
    "acceptor_acceptor",
    "same_charge",
)
TYPE_FEATURE_NAMES: tuple[str, ...] = tuple(f"type_{name}" for name in CONTACT_TYPES)

# Geometry columns the rule engine records for that type. Anything else is
# missing, not a real 0 degree angle or a 0 Angstrom offset.
RECORDED_GEOMETRY: dict[str, frozenset[str]] = {
    "hbond": frozenset({"angle_dha_deg", "angle_haa_deg"}),
    "ch_o": frozenset({"angle_dha_deg"}),
    "pi_donor_hbond": frozenset({"angle_dha_deg", "pi_h_angle_deg"}),
    "pi_sigma": frozenset({"angle_dha_deg", "pi_h_angle_deg"}),
    "pi_pi_parallel": frozenset({"angle_normal_deg", "offset_a"}),
    "pi_pi_t_shaped": frozenset({"angle_normal_deg", "offset_a"}),
    "amide_pi": frozenset({"angle_normal_deg", "offset_a"}),
    "pi_cation": frozenset({"angle_normal_deg"}),
    "pi_anion": frozenset({"angle_normal_deg"}),
    "pi_lone_pair": frozenset({"angle_normal_deg"}),
    "halogen": frozenset({"donor_angle_deg", "acceptor_angle_deg"}),
    "donor_donor": frozenset({"donor_angle_deg", "donor_donor_angle_deg"}),
}
_GEOMETRY_COLUMNS: tuple[str, ...] = (
    "angle_dha_deg",
    "angle_haa_deg",
    "angle_normal_deg",
    "offset_a",
    "donor_angle_deg",
    "acceptor_angle_deg",
)

FEATURE_NAMES: tuple[str, ...] = (
    *GEOMETRIC_FEATURE_NAMES,
    "is_hbond",
    "is_ch_o",
    "is_salt_bridge",
    "is_pi_pi",
    "is_pi_cation",
    "is_hydrophobic",
    "is_halogen",
    "is_metal",
    "is_water_bridge",
    "is_repulsive",
    "lig_hbd",
    "lig_hba",
    "lig_cation",
    "lig_anion",
    "lig_aromatic",
    "lig_hydrophobic",
    "lig_halogen_donor",
    "prot_hbd",
    "prot_hba",
    "prot_cation",
    "prot_anion",
    "prot_aromatic",
    "prot_hydrophobic",
    "prot_metal",
    "is_backbone",
    "sse_helix",
    "sse_sheet",
    "sse_coil",
    "lig_heavy_within_8a",
    "prot_heavy_within_8a",
    "lig_sasa_a2",
    "prot_sasa_a2",
    "competing_donors_within_3_5a",
    "competing_acceptors_within_3_5a",
    "waters_within_3_5a",
    "lig_rot_bonds_adj",
    "lig_rot_bonds_2hop",
    *TYPE_FEATURE_NAMES,
)

# Angles the rule engine already computes, in degrees. They are not part of
# FEATURE_NAMES, so the frozen 71-column checkpoint still lines up.
# pi_h_angle_deg is the X-H to centroid angle for pi_donor_hbond and pi_sigma.
# donor_donor_angle_deg is the donor-donor pointing angle.
RESTORED_ANGLE_NAMES: tuple[str, ...] = ("pi_h_angle_deg", "donor_donor_angle_deg")
EXTENDED_FEATURE_NAMES: tuple[str, ...] = (*FEATURE_NAMES, *RESTORED_ANGLE_NAMES)

# Columns written before per-type indicators. Saved matrices from full_v2 have this width.
LEGACY_FEATURE_COUNT: int = len(FEATURE_NAMES) - len(TYPE_FEATURE_NAMES)


def _recorded(mapping: dict, *keys: str) -> float:
    """First recorded number, or NaN when the contact does not carry that key.

    Angles are degrees and offsets are Angstrom. A missing measurement must not
    become 0, which is a real angle and a real offset.
    """
    for key in keys:
        if key not in mapping or mapping[key] is None:
            continue
        value = float(mapping[key])
        if value == value:
            return value
    return float("nan")


def mask_unrecorded_geometry(
    x: np.ndarray,
    contact_types: np.ndarray,
    names: tuple[str, ...] = FEATURE_NAMES,
) -> np.ndarray:
    """Replace geometry a contact type never records with NaN.

    `x` columns follow `names`. Angles are degrees and `offset_a` is Angstrom.
    A saved matrix that filled those cells with 0 is corrected here.
    """
    out = np.array(x, dtype=np.float32, copy=True)
    index = {name: pos for pos, name in enumerate(names)}
    geometry = [index[name] for name in _GEOMETRY_COLUMNS if name in index]
    if not geometry or len(contact_types) != out.shape[0]:
        return out
    known = np.zeros(len(contact_types), dtype=bool)
    for ctype, columns in RECORDED_GEOMETRY.items():
        rows = contact_types == ctype
        if not np.any(rows):
            continue
        known |= rows
        drop = [col for col in geometry if names[col] not in columns]
        if drop:
            out[np.ix_(rows, drop)] = np.nan
    if np.any(~known):
        out[np.ix_(~known, geometry)] = np.nan
    return out


def mask_submission_geometry(
    x: np.ndarray,
    contact_types: np.ndarray,
    names: tuple[str, ...],
) -> np.ndarray:
    """Blank every geometry column a contact type never records, restored angles included.

    This is the one place the submission model's missing-value convention lives,
    so a matrix built for training and a matrix built for scoring one complex
    agree cell for cell. Without it the served score would differ from the score
    the paper reports, because training saw a missing value where scoring would
    pass a real-looking number.

    `x` columns follow `names`. Angles are degrees and offsets are Angstrom.
    """
    out = mask_unrecorded_geometry(x, contact_types, names)
    if len(contact_types) != out.shape[0]:
        return out
    index = {name: position for position, name in enumerate(names)}
    for name in RESTORED_ANGLE_NAMES:
        if name not in index:
            continue
        allowed = np.zeros(len(contact_types), dtype=bool)
        for kind, columns in RECORDED_GEOMETRY.items():
            if name in columns:
                allowed |= contact_types == kind
        out[~allowed, index[name]] = np.nan
    return out


def _to_biotite_array(atoms: list[AtomRecord]) -> tuple[bs.AtomArray, np.ndarray]:
    """Convert AtomRecords to a Biotite AtomArray and Bondi radii array (Angstrom)."""
    arr = bs.AtomArray(len(atoms))
    if not atoms:
        return arr, np.zeros(0, dtype=float)
    arr.coord = np.vstack([a.coord for a in atoms]).astype(np.float32)
    arr.element = np.array([a.element.upper() for a in atoms])
    arr.res_name = np.array([a.resname.upper()[:3] or "UNK" for a in atoms])
    arr.atom_name = np.array([a.name.strip() or a.element.upper() for a in atoms])
    arr.chain_id = np.array([a.chain_id or "A" for a in atoms])
    arr.res_id = np.array([int(a.resseq) for a in atoms])
    radii = np.array([BONDI_RADIUS_A.get(a.element.upper(), 1.80) for a in atoms], dtype=float)
    return arr, radii


def _complex_sasa(atoms: list[AtomRecord]) -> np.ndarray:
    """Compute per-atom SASA (Angstrom^2) using Bondi radii."""
    if not atoms:
        return np.zeros(0, dtype=float)
    arr, radii = _to_biotite_array(atoms)
    sasa = bs.sasa(arr, probe_radius=1.4, point_number=200, vdw_radii=radii)
    return np.nan_to_num(np.asarray(sasa, dtype=float), nan=0.0)


def _residue_sse(atoms: list[AtomRecord]) -> dict[tuple[str, int, str, str], str]:
    """Annotate residue secondary structure ('a', 'b', 'c') from protein backbone."""
    protein = [a for a in atoms if a.role == "protein"]
    if not protein:
        return {}
    arr, _ = _to_biotite_array(protein)
    try:
        sse = bs.annotate_sse(arr)
    except Exception:
        return {}
    res_keys: list[tuple[str, int, str, str]] = []
    seen: set[tuple[str, int, str, str]] = set()
    for a in protein:
        rk = a.residue_key()
        if rk not in seen:
            seen.add(rk)
            res_keys.append(rk)
    # annotate_sse returns one label per residue in atom-array order
    return {rk: str(code) for rk, code in zip(res_keys, sse, strict=False)}


def _ligand_rotatable_counts(structure: Structure) -> tuple[dict[int, int], dict[int, int]]:
    """Count adjacent and 2-hop rotatable bonds for each ligand atom index. No units."""
    lig_atoms = [a for a in structure.atoms if a.role == "ligand"]
    if not lig_atoms:
        return {}, {}
    idx_map = {a.index: i for i, a in enumerate(lig_atoms)}
    rw = Chem.RWMol()
    for a in lig_atoms:
        try:
            ra = Chem.Atom(a.element.capitalize())
        except Exception:
            ra = Chem.Atom(6)
        ra.SetFormalCharge(int(a.formal_charge))
        rw.AddAtom(ra)
    seen: set[tuple[int, int]] = set()
    for b in structure.bonds:
        if b.i in idx_map and b.j in idx_map:
            u, v = idx_map[b.i], idx_map[b.j]
            if u == v:
                continue
            pair = (min(u, v), max(u, v))
            if pair in seen:
                continue
            seen.add(pair)
            order = float(b.order)
            btype = (
                Chem.BondType.AROMATIC
                if abs(order - 1.5) < 0.2
                else Chem.BondType.DOUBLE
                if 1.8 <= order < 2.5
                else Chem.BondType.TRIPLE
                if order >= 2.5
                else Chem.BondType.SINGLE
            )
            rw.AddBond(u, v, btype)
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol, catchErrors=True)
        matches = mol.GetSubstructMatches(_ROTATABLE_SMARTS) if _ROTATABLE_SMARTS is not None else ()
    except Exception:
        matches = ()

    rot_bonds = {(min(u, v), max(u, v)) for u, v in matches}
    adj_count: dict[int, int] = {a.index: 0 for a in lig_atoms}
    hop2_count: dict[int, int] = {a.index: 0 for a in lig_atoms}
    for local_i, atom in enumerate(lig_atoms):
        rd_atom = mol.GetAtomWithIdx(local_i)
        nbs1 = [nb.GetIdx() for nb in rd_atom.GetNeighbors()]
        c1 = sum(1 for nb in nbs1 if (min(local_i, nb), max(local_i, nb)) in rot_bonds)
        seen_2hop = set()
        for nb in nbs1:
            if (min(local_i, nb), max(local_i, nb)) in rot_bonds:
                seen_2hop.add((min(local_i, nb), max(local_i, nb)))
            for nb2 in mol.GetAtomWithIdx(nb).GetNeighbors():
                n2 = nb2.GetIdx()
                pair = (min(nb, n2), max(nb, n2))
                if pair in rot_bonds:
                    seen_2hop.add(pair)
        adj_count[atom.index] = c1
        hop2_count[atom.index] = len(seen_2hop)
    return adj_count, hop2_count


def _union_flags(atoms: list[AtomRecord]) -> set[str]:
    """Return combined Phase 0 typing flags for a list of atoms. No units."""
    out: set[str] = set()
    for a in atoms:
        out.update(a.flags)
    return out


def extract_contact_features(typed: TypedComplex, report: dict) -> list[dict[str, float]]:
    """Extract numeric features for every contact in `report`.

    Distances are Angstrom, angles are degrees, SASA values are Angstrom^2.
    Returns one dict per contact aligned with `FEATURE_NAMES`.
    """
    contacts = list(report.get("contacts", []))
    if not contacts:
        return []

    structure = typed.structure
    atoms = structure.atoms
    by_idx: dict[int, AtomRecord] = {a.index: a for a in atoms}

    heavy_indices = [i for i, a in enumerate(atoms) if a.element.upper() != "H"]
    heavy_coords = np.vstack([atoms[i].coord for i in heavy_indices]) if heavy_indices else np.zeros((0, 3), dtype=float)
    heavy_tree = cKDTree(heavy_coords) if len(heavy_coords) > 0 else None

    donor_coords = np.vstack([a.coord for a in atoms if a.element.upper() != "H" and "hbd" in a.flags]) if any(
        a.element.upper() != "H" and "hbd" in a.flags for a in atoms
    ) else np.zeros((0, 3), dtype=float)
    donor_tree = cKDTree(donor_coords) if len(donor_coords) > 0 else None

    acc_coords = np.vstack([a.coord for a in atoms if a.element.upper() != "H" and "hba" in a.flags]) if any(
        a.element.upper() != "H" and "hba" in a.flags for a in atoms
    ) else np.zeros((0, 3), dtype=float)
    acc_tree = cKDTree(acc_coords) if len(acc_coords) > 0 else None

    water_coords = np.vstack([a.coord for a in atoms if a.role == "water" and a.element.upper() != "H"]) if any(
        a.role == "water" and a.element.upper() != "H" for a in atoms
    ) else np.zeros((0, 3), dtype=float)
    water_tree = cKDTree(water_coords) if len(water_coords) > 0 else None

    sasa = _complex_sasa(atoms)
    sasa_by_idx = {a.index: float(sasa[pos]) for pos, a in enumerate(atoms)}
    sse_map = _residue_sse(atoms)
    rot_adj, rot_2hop = _ligand_rotatable_counts(structure)

    rows: list[dict[str, float]] = []
    for contact in contacts:
        ctype = str(contact.get("type", ""))
        angles = contact.get("angles", {}) or {}
        geom = contact.get("geometry", {}) or {}
        flags = contact.get("preset_flags", {}) or {}

        latoms = [by_idx[int(a["index"])] for a in contact.get("ligand_atoms", []) if int(a["index"]) in by_idx]
        patoms = [by_idx[int(a["index"])] for a in contact.get("protein_atoms", []) if int(a["index"]) in by_idx]
        lflags = _union_flags(latoms)
        pflags = _union_flags(patoms)

        l_center = np.mean(np.vstack([a.coord for a in latoms]), axis=0) if latoms else np.zeros(3, dtype=float)
        p_center = np.mean(np.vstack([a.coord for a in patoms]), axis=0) if patoms else np.zeros(3, dtype=float)
        midpoint = 0.5 * (l_center + p_center)

        rkey = patoms[0].residue_key() if patoms else ("", 0, "", "")
        sse = sse_map.get(rkey, "c")

        lig_8a = float(len(heavy_tree.query_ball_point(l_center, 8.0))) if heavy_tree is not None else 0.0
        prot_8a = float(len(heavy_tree.query_ball_point(p_center, 8.0))) if heavy_tree is not None else 0.0

        comp_d_l = len(donor_tree.query_ball_point(l_center, 3.5)) if donor_tree is not None else 0
        comp_d_p = len(donor_tree.query_ball_point(p_center, 3.5)) if donor_tree is not None else 0
        comp_a_l = len(acc_tree.query_ball_point(l_center, 3.5)) if acc_tree is not None else 0
        comp_a_p = len(acc_tree.query_ball_point(p_center, 3.5)) if acc_tree is not None else 0
        waters = float(len(water_tree.query_ball_point(midpoint, 3.5))) if water_tree is not None else 0.0

        lig_sasa = float(np.mean([sasa_by_idx.get(a.index, 0.0) for a in latoms])) if latoms else 0.0
        prot_sasa = float(np.mean([sasa_by_idx.get(a.index, 0.0) for a in patoms])) if patoms else 0.0

        rot1 = float(max((rot_adj.get(a.index, 0) for a in latoms), default=0))
        rot2 = float(max((rot_2hop.get(a.index, 0) for a in latoms), default=0))

        row = {
            "distance_a": float(contact.get("distance", 0.0)),
            "angle_dha_deg": _recorded(angles, "dha", "dh_centroid", "xh_centroid"),
            "angle_haa_deg": _recorded(angles, "haa"),
            "angle_normal_deg": _recorded(angles, "normal", "plane"),
            "offset_a": _recorded(geom, "offset"),
            "donor_angle_deg": _recorded(angles, "donor", "pointing"),
            "acceptor_angle_deg": _recorded(angles, "acceptor"),
            "pass_strict": float(bool(flags.get("strict", False))),
            "pass_plip_like": float(bool(flags.get("plip_like", False))),
            "pass_ds_compat": float(bool(flags.get("ds_compat", False))),
            "is_hbond": float(ctype == "hbond"),
            "is_ch_o": float(ctype in {"ch_o", "pi_donor_hbond"}),
            "is_salt_bridge": float(ctype in {"salt_bridge", "attractive_charge"}),
            "is_pi_pi": float(ctype in {"pi_pi_parallel", "pi_pi_t_shaped", "amide_pi"}),
            "is_pi_cation": float(ctype in {"pi_cation", "pi_anion"}),
            "is_hydrophobic": float(ctype in {"hydrophobic", "alkyl", "pi_alkyl", "pi_sigma", "pi_sulfur"}),
            "is_halogen": float(ctype == "halogen"),
            "is_metal": float(ctype == "metal_coordination"),
            "is_water_bridge": float(ctype == "water_bridge"),
            "is_repulsive": float(ctype in {"bump", "donor_donor", "acceptor_acceptor", "same_charge"}),
            "lig_hbd": float("hbd" in lflags),
            "lig_hba": float("hba" in lflags),
            "lig_cation": float("cation" in lflags),
            "lig_anion": float("anion" in lflags),
            "lig_aromatic": float("aromatic" in lflags or "pi" in lflags),
            "lig_hydrophobic": float("hydrophobic" in lflags),
            # core.typing records this as "halogen"; "halogen_donor" is set nowhere,
            # so the feature read zero for every contact on every input.
            "lig_halogen_donor": float("halogen" in lflags),
            "prot_hbd": float("hbd" in pflags),
            "prot_hba": float("hba" in pflags),
            "prot_cation": float("cation" in pflags),
            "prot_anion": float("anion" in pflags),
            "prot_aromatic": float("aromatic" in pflags or "pi" in pflags),
            "prot_hydrophobic": float("hydrophobic" in pflags),
            "prot_metal": float("metal" in pflags),
            "is_backbone": float(any(a.name.strip().upper() in _BACKBONE_NAMES for a in patoms)),
            "sse_helix": float(sse == "a"),
            "sse_sheet": float(sse == "b"),
            "sse_coil": float(sse == "c"),
            "lig_heavy_within_8a": lig_8a,
            "prot_heavy_within_8a": prot_8a,
            "lig_sasa_a2": round(lig_sasa, 4),
            "prot_sasa_a2": round(prot_sasa, 4),
            "competing_donors_within_3_5a": float(max(0, comp_d_l + comp_d_p - int("hbd" in lflags) - int("hbd" in pflags))),
            "competing_acceptors_within_3_5a": float(max(0, comp_a_l + comp_a_p - int("hba" in lflags) - int("hba" in pflags))),
            "waters_within_3_5a": waters,
            "lig_rot_bonds_adj": rot1,
            "lig_rot_bonds_2hop": rot2,
            "pi_h_angle_deg": _recorded(angles, "dh_centroid", "xh_centroid"),
            "donor_donor_angle_deg": _recorded(angles, "pointing") if ctype == "donor_donor" else float("nan"),
        }
        for name, kind in zip(TYPE_FEATURE_NAMES, CONTACT_TYPES, strict=True):
            row[name] = float(ctype == kind)
        rows.append(row)
    return rows
