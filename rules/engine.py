"""Candidate contact detection.

Distances are Angstrom. Angles are degrees. No interaction energy is computed.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml
from core.elements import element_key, vdw_sum
from core.geometry import angle_deg, distance, neighbor_pairs, ring_normal_angle, ring_ring_offset
from core.misato_naming import COVALENT_RADII_A
from core.structure import AtomRecord, ChargeCenter, RingFeature, TypedComplex

PRESETS = ("strict", "plip_like", "ds_compat", "candidates")
_PRESET_FILES = ("strict", "plip_like", "ds_compat")
_DISTANCE_TOKENS = ("dist", "offset", "margin", "overlap")
_COVALENT_MAX_A = 2.0
_COVALENT_TOLERANCE_A = 0.50
_DEPOSIT_COVALENT_MAX_A = 3.0
_COVALENT_SEARCH_A = 3.2
_NEIGHBOR_A = 7.0
_RING_ATOM_A = 8.0
_ALL_PRESET_FLAGS = {name: True for name in PRESETS}

_HALOGENS = {"F", "Cl", "Br", "I"}
_LIGATING = {"N", "O", "S", "F", "Cl", "Br", "I"}


def load_presets(directory: str | Path | None = None) -> dict[str, dict]:
    """Load nested presets. Cutoff numbers are Angstrom or degrees, by key name."""
    folder = Path(directory) if directory else Path(__file__).resolve().parent / "presets"
    tables = {}
    for name in _PRESET_FILES:
        with (folder / f"{name}.yaml").open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        raw.pop("name", None)
        tables[name] = raw
    _assert_nested(tables["strict"], tables["plip_like"], tables["ds_compat"])
    tables["candidates"] = _candidates(tables["strict"], tables["plip_like"], tables["ds_compat"])
    return tables


def detect(typed: TypedComplex, preset: str = "candidates") -> dict:
    """Detect contacts for one preset.

    The returned distances are Angstrom and the angles are degrees.
    Preset flags are always filled for all four modes. `preset` selects which
    contacts are returned. `candidates` is the union plus the documented margin.
    """
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset}")
    covalent_links(typed)
    tables = load_presets()
    found = _all_contacts(typed, tables)
    visible = [contact for contact in found if contact["preset_flags"][preset]]
    visible.sort(key=_sort_key)
    return _report(typed, preset, visible)


def _assert_nested(strict: dict, plip: dict, ds: dict) -> None:
    """Raise if strict is not a subset of plip_like and ds_compat. No units."""
    for interaction in strict:
        if interaction not in plip or interaction not in ds:
            raise ValueError(f"{interaction} is missing from a preset")
        for key, value in strict[interaction].items():
            if not isinstance(value, (int, float)):
                continue
            left = float(value)
            mid = float(plip[interaction][key])
            right = float(ds[interaction][key])
            if key.endswith("_min"):
                if not (left + 1e-9 >= mid and mid + 1e-9 >= right):
                    raise ValueError(f"nesting failed for {interaction}.{key}")
            elif key.endswith("_max"):
                if not (left <= mid + 1e-9 and mid <= right + 1e-9):
                    raise ValueError(f"nesting failed for {interaction}.{key}")


def _candidates(strict: dict, plip: dict, ds: dict) -> dict:
    """Loosen the widest cutoff. Distances gain 0.5 Angstrom. Angles gain 10 degrees."""
    loosened: dict[str, dict] = {}
    for interaction in strict:
        params: dict[str, float | bool] = {}
        for key in strict[interaction]:
            values = [strict[interaction][key], plip[interaction][key], ds[interaction][key]]
            if key == "use_vdw_sum":
                params[key] = False
                continue
            if not all(isinstance(item, (int, float)) for item in values):
                continue
            numbers = [float(item) for item in values]
            if key.endswith("_max"):
                params[key] = max(numbers) + _margin(key)
            elif key.endswith("_min"):
                params[key] = min(numbers) - _margin(key)
        loosened[interaction] = params
    return loosened


def _margin(key: str) -> float:
    """Return the candidates margin. Distance margins are Angstrom, angles are degrees."""
    if "overlap" in key:
        return 0.1
    if any(token in key for token in _DISTANCE_TOKENS):
        return 0.5
    return 10.0


def _all_contacts(typed: TypedComplex, tables: dict[str, dict]) -> list[dict]:
    """Find every contact that passes at least the candidates preset."""
    atoms = typed.atoms
    by_index = {atom.index: atom for atom in atoms}
    ligand = [atom for atom in atoms if atom.role == "ligand" and atom.element != "H"]
    partners = [atom for atom in atoms if atom.role in {"protein", "water", "metal"} and atom.element != "H"]
    if not ligand or not partners:
        return []
    lig_xyz = np.vstack([atom.coord for atom in ligand])
    par_xyz = np.vstack([atom.coord for atom in partners])
    pairs = neighbor_pairs(lig_xyz, par_xyz, _NEIGHBOR_A)
    covalent = _covalent_pair_indices(typed)
    contacts: list[dict] = []
    occupied: set[tuple[int, int]] = set(covalent)
    contacts.extend(_hbonds(typed, by_index, ligand, partners, pairs, tables, covalent))
    contacts.extend(_charge_contacts(typed, tables))
    contacts.extend(_ring_contacts(typed, tables))
    contacts.extend(_halogen(by_index, typed.neighbors, ligand, partners, pairs, tables, covalent))
    contacts.extend(_metal(ligand, partners, pairs, tables))
    contacts.extend(_unfavorable(by_index, typed.neighbors, ligand, partners, pairs, tables, covalent))
    for contact in contacts:
        for i in contact["ligand_indices"]:
            for j in contact["protein_indices"]:
                if by_index[i].element != "H" and by_index[j].element != "H":
                    occupied.add((i, j))
    contacts.extend(_hydrophobic_family(by_index, ligand, partners, pairs, tables, covalent))
    contacts.extend(_vdw_and_bump(ligand, partners, pairs, tables, occupied, covalent))
    return [contact for contact in contacts if not _contact_hits_covalent(contact, covalent)]


def _hbonds(
    typed: TypedComplex,
    by_index: dict[int, AtomRecord],
    ligand: list[AtomRecord],
    partners: list[AtomRecord],
    pairs: list[tuple[int, int, float]],
    tables: dict[str, dict],
    covalent: set[tuple[int, int]],
) -> list[dict]:
    """Conventional and carbon hydrogen bonds, plus water bridges. Distances are Angstrom."""
    contacts: list[dict] = []
    water_hits: list[dict] = []
    for i, j, _dist in pairs:
        donor_side = ligand[i]
        acceptor_side = partners[j]
        if (donor_side.index, acceptor_side.index) in covalent:
            continue
        for donor, acceptor, ligand_is_donor in (
            (donor_side, acceptor_side, True),
            (acceptor_side, donor_side, False),
        ):
            if "hbd" not in donor.flags or "hba" not in acceptor.flags:
                ch = _carbon_hbond(donor, acceptor, by_index, typed.neighbors, tables, ligand_is_donor)
                if ch is not None:
                    contacts.append(ch)
                continue
            if _is_donor_donor(donor, acceptor, by_index, typed.neighbors, tables):
                continue
            best = _best_hbond(donor, acceptor, by_index, typed.neighbors, tables)
            if best is None:
                continue
            hydrogens, metrics, flags = best
            if acceptor.role == "water" or donor.role == "water":
                water_hits.append(
                    {
                        "donor": donor,
                        "acceptor": acceptor,
                        "ligand_is_donor": ligand_is_donor,
                        "flags": flags,
                        "metrics": metrics,
                    }
                )
            lig_atoms = [donor.index, *hydrogens] if ligand_is_donor else [acceptor.index]
            prot_atoms = [acceptor.index] if ligand_is_donor else [donor.index, *hydrogens]
            residue = acceptor if ligand_is_donor else donor
            if residue.role == "ligand":
                residue = acceptor_side if acceptor_side.role != "ligand" else donor_side
            contacts.append(
                _contact(
                    "hbond",
                    lig_atoms,
                    prot_atoms,
                    residue,
                    metrics["dist_ha"],
                    {"dha": metrics["angle_dha"], **_optional_angle("haa", metrics.get("angle_haa"))},
                    {"dist_da": metrics["dist_da"]},
                    flags,
                    by_index,
                )
            )
    contacts.extend(_water_bridges(water_hits, by_index))
    return contacts


def _best_hbond(donor, acceptor, by_index, neighbors, tables):
    """Pick the hydrogen with the most linear angle. Distances are Angstrom."""
    best = None
    for hydrogen in _hydrogens(donor, by_index, neighbors):
        metrics = _hbond_metrics(donor, hydrogen, acceptor, by_index, neighbors)
        flags = _flags(metrics, tables, "hbond", ("dist_ha", "dist_da"), ("angle_dha", "angle_haa"))
        if not flags["candidates"]:
            continue
        rank = (sum(flags.values()), metrics["angle_dha"])
        if best is None or rank > best[0]:
            best = (rank, [hydrogen.index], metrics, flags)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _hbond_metrics(donor, hydrogen, acceptor, by_index, neighbors) -> dict[str, float]:
    """Measure one hydrogen bond. Distances are Angstrom and angles are degrees."""
    metrics = {
        "dist_ha": distance(hydrogen.coord, acceptor.coord),
        "dist_da": distance(donor.coord, acceptor.coord),
        "angle_dha": angle_deg(donor.coord, hydrogen.coord, acceptor.coord),
    }
    heavy = [
        by_index[index]
        for index in neighbors.get(acceptor.index, [])
        if by_index[index].element != "H"
    ]
    if heavy:
        angles = [angle_deg(hydrogen.coord, acceptor.coord, other.coord) for other in heavy]
        finite = [value for value in angles if not math.isnan(value)]
        if finite:
            metrics["angle_haa"] = max(finite)
    return metrics


def _carbon_hbond(donor, acceptor, by_index, neighbors, tables, ligand_is_donor):
    """Polarized C-H...O/N contact. Distances are Angstrom."""
    if "polarized_ch" not in donor.flags or "hba" not in acceptor.flags:
        return None
    best = None
    for hydrogen in _hydrogens(donor, by_index, neighbors):
        metrics = _hbond_metrics(donor, hydrogen, acceptor, by_index, neighbors)
        flags = _flags(metrics, tables, "ch_o", ("dist_ha", "dist_da"), ("angle_dha",))
        if not flags["candidates"]:
            continue
        if best is None or metrics["angle_dha"] > best[0]:
            best = (metrics["angle_dha"], hydrogen, metrics, flags)
    if best is None:
        return None
    _, hydrogen, metrics, flags = best
    lig = [donor.index, hydrogen.index] if ligand_is_donor else [acceptor.index]
    prot = [acceptor.index] if ligand_is_donor else [donor.index, hydrogen.index]
    residue = acceptor if ligand_is_donor else donor
    return _contact(
        "ch_o",
        lig,
        prot,
        residue,
        metrics["dist_ha"],
        {"dha": metrics["angle_dha"]},
        {"dist_da": metrics["dist_da"]},
        flags,
        by_index,
    )


def _water_bridges(hits: list[dict], by_index: dict[int, AtomRecord]) -> list[dict]:
    """A water that hydrogen-bonds to the ligand and to the protein. Distances are Angstrom."""
    ligand_legs = []
    protein_legs = []
    for hit in hits:
        roles = {hit["donor"].role, hit["acceptor"].role}
        if "water" not in roles or "ligand" not in roles:
            if "water" in roles and "protein" in roles:
                protein_legs.append(hit)
            continue
        ligand_legs.append(hit)
    bridges = []
    for lig_hit in ligand_legs:
        water = lig_hit["donor"] if lig_hit["donor"].role == "water" else lig_hit["acceptor"]
        for prot_hit in protein_legs:
            other = prot_hit["donor"] if prot_hit["donor"].role == "water" else prot_hit["acceptor"]
            if other.index != water.index:
                continue
            protein = prot_hit["donor"] if prot_hit["donor"].role == "protein" else prot_hit["acceptor"]
            flags = {name: lig_hit["flags"][name] and prot_hit["flags"][name] for name in PRESETS}
            if not flags["candidates"]:
                continue
            ligand_atom = lig_hit["donor"] if lig_hit["donor"].role == "ligand" else lig_hit["acceptor"]
            bridges.append(
                _contact(
                    "water_bridge",
                    [ligand_atom.index],
                    [protein.index, water.index],
                    protein,
                    min(lig_hit["metrics"]["dist_da"], prot_hit["metrics"]["dist_da"]),
                    {},
                    {
                        "dist_ligand_water": lig_hit["metrics"]["dist_da"],
                        "dist_protein_water": prot_hit["metrics"]["dist_da"],
                    },
                    flags,
                    by_index,
                )
            )
    return bridges


def _charge_contacts(typed: TypedComplex, tables: dict[str, dict]) -> list[dict]:
    """Salt bridges, attractive charges, and same-charge pairs. Distances are Angstrom."""
    by_index = {atom.index: atom for atom in typed.atoms}
    contacts = []
    centers = typed.charge_centers
    ligand = [center for center in centers if center.role == "ligand"]
    protein = [center for center in centers if center.role == "protein"]
    for left in ligand:
        for right in protein:
            dist = distance(left.coord, right.coord)
            if left.charge * right.charge < 0:
                kind = "salt_bridge" if _classic_salt(left, right, by_index) else "attractive_charge"
                flags = _flags({"dist": dist}, tables, kind, ("dist",), ())
                if flags["candidates"]:
                    contacts.append(_center_contact(kind, left, right, dist, {}, flags, by_index))
            elif left.charge * right.charge > 0:
                flags = _flags({"dist": dist}, tables, "same_charge", ("dist",), ())
                if flags["candidates"]:
                    contacts.append(_center_contact("same_charge", left, right, dist, {}, flags, by_index))
    return contacts


def _classic_salt(left: ChargeCenter, right: ChargeCenter, by_index: dict[int, AtomRecord]) -> bool:
    """Return True for carboxylate, ammonium, or guanidinium centers. No physical units."""
    names = {by_index[index].resname for index in (*left.atom_indices, *right.atom_indices)}
    classic = {"ASP", "GLU", "LYS", "ARG", "HIP", "CYM"}
    return bool(names & classic)


def _ring_contacts(typed: TypedComplex, tables: dict[str, dict]) -> list[dict]:
    """Pi contacts between ligand and protein rings or atoms. Distances are Angstrom."""
    by_index = {atom.index: atom for atom in typed.atoms}
    contacts: list[dict] = []
    lig_rings = [ring for ring in typed.rings if ring.role == "ligand" and ring.kind in {"aromatic", "pi"}]
    prot_rings = [ring for ring in typed.rings if ring.role == "protein" and ring.kind in {"aromatic", "pi"}]
    lig_amides = [ring for ring in typed.rings if ring.role == "ligand" and ring.kind == "amide"]
    prot_amides = [ring for ring in typed.rings if ring.role == "protein" and ring.kind == "amide"]
    stacked_atoms: set[tuple[int, int]] = set()
    for left in lig_rings:
        for right in prot_rings:
            contact = _pi_pi(left, right, tables, by_index)
            if contact is not None:
                contacts.append(contact)
                for i in left.atom_indices:
                    for j in right.atom_indices:
                        stacked_atoms.add((i, j))
    for amide, ring, amide_is_ligand in (
        *((amide, ring, True) for amide in lig_amides for ring in prot_rings),
        *((amide, ring, False) for amide in prot_amides for ring in lig_rings),
    ):
        contact = _amide_pi(amide, ring, amide_is_ligand, tables, by_index)
        if contact is not None:
            contacts.append(contact)
    contacts.extend(_atom_ring_contacts(typed, lig_rings, prot_rings, tables, by_index))
    typed.structure.metadata["stacked_pairs"] = stacked_atoms
    return contacts


def _pi_pi(left: RingFeature, right: RingFeature, tables, by_index) -> dict | None:
    """Classify parallel or T-shaped stacking. Distances are Angstrom, angles degrees."""
    dist = distance(left.centroid, right.centroid)
    plane = ring_normal_angle(left.normal, right.normal)
    off_left = ring_ring_offset(right.centroid, left.normal, left.centroid)
    off_right = ring_ring_offset(left.centroid, right.normal, right.centroid)
    vector = right.centroid - left.centroid
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        return None
    align_left = abs(float(np.dot(left.normal, vector / norm)))
    align_right = abs(float(np.dot(right.normal, vector / norm)))
    face_offset = off_left if align_left >= align_right else off_right
    parallel_metrics = {"dist": dist, "angle": plane, "offset": max(off_left, off_right)}
    t_metrics = {"dist": dist, "angle": plane, "offset": face_offset}
    parallel_flags = _flags(parallel_metrics, tables, "pi_pi_parallel", ("dist", "offset"), (), max_keys=("angle",))
    t_flags = _flags(t_metrics, tables, "pi_pi_t_shaped", ("dist", "offset"), ("angle",))
    # A ring pair is only one stacking mode. Prefer the mode that passes more presets.
    if sum(parallel_flags.values()) >= sum(t_flags.values()) and parallel_flags["candidates"]:
        kind, flags, metrics = "pi_pi_parallel", parallel_flags, parallel_metrics
    elif t_flags["candidates"]:
        kind, flags, metrics = "pi_pi_t_shaped", t_flags, t_metrics
    else:
        return None
    residue = by_index[right.atom_indices[0]]
    return _contact(
        kind,
        list(left.atom_indices),
        list(right.atom_indices),
        residue,
        dist,
        {"plane": plane},
        {"offset": metrics["offset"]},
        flags,
        by_index,
    )


def _amide_pi(amide, ring, amide_is_ligand, tables, by_index) -> dict | None:
    """Amide plane against an aromatic ring. Distances are Angstrom."""
    dist = distance(amide.centroid, ring.centroid)
    plane = ring_normal_angle(amide.normal, ring.normal)
    offset = ring_ring_offset(amide.centroid, ring.normal, ring.centroid)
    metrics = {"dist": dist, "angle": plane, "offset": offset}
    flags = _flags(metrics, tables, "amide_pi", ("dist", "offset"), (), max_keys=("angle",))
    if not flags["candidates"]:
        return None
    lig = list(amide.atom_indices) if amide_is_ligand else list(ring.atom_indices)
    prot = list(ring.atom_indices) if amide_is_ligand else list(amide.atom_indices)
    residue = by_index[prot[0]]
    return _contact( "amide_pi", lig, prot, residue, dist, {"plane": plane}, {"offset": offset}, flags, by_index)


def _atom_ring_contacts(typed, lig_rings, prot_rings, tables, by_index) -> list[dict]:
    """Cation-pi, anion-pi, pi-alkyl, pi-sigma, pi-sulfur, pi-lone pair, pi-donor. Angstrom."""
    contacts = []
    for ring in lig_rings:
        contacts.extend(_ring_versus_atoms(ring, typed, "protein", True, tables, by_index))
    for ring in prot_rings:
        contacts.extend(_ring_versus_atoms(ring, typed, "ligand", False, tables, by_index))
    return contacts


def _ring_versus_atoms(ring, typed, atom_role, ring_is_ligand, tables, by_index) -> list[dict]:
    """Score one ring against atoms on the other side. Distances are Angstrom."""
    contacts = []
    atoms = [atom for atom in typed.atoms if atom.role == atom_role and atom.element != "H"]
    if atoms:
        coords = np.vstack([atom.coord for atom in atoms])
        close = np.linalg.norm(coords - np.asarray(ring.centroid, dtype=float), axis=1) <= _RING_ATOM_A
        atoms = [atoms[index] for index in np.flatnonzero(close)]
    for atom in atoms:
        dist = distance(atom.coord, ring.centroid)
        axis = ring_normal_angle(ring.normal, atom.coord - ring.centroid)
        if "metal" in atom.flags:
            continue
        if "cation" in atom.flags:
            flags = _flags({"dist": dist, "angle_normal": axis}, tables, "pi_cation", ("dist",), (), max_keys=("angle_normal",))
            if flags["candidates"]:
                contacts.append(_ring_atom_contact("pi_cation", ring, atom, ring_is_ligand, dist, {"normal": axis}, flags, by_index))
            continue
        if "anion" in atom.flags:
            flags = _flags({"dist": dist, "angle_normal": axis}, tables, "pi_anion", ("dist",), (), max_keys=("angle_normal",))
            if flags["candidates"]:
                contacts.append(_ring_atom_contact("pi_anion", ring, atom, ring_is_ligand, dist, {"normal": axis}, flags, by_index))
            continue
        if atom.element == "S":
            flags = _flags({"dist": dist}, tables, "pi_sulfur", ("dist",), ())
            if flags["candidates"]:
                contacts.append(_ring_atom_contact("pi_sulfur", ring, atom, ring_is_ligand, dist, {}, flags, by_index))
        if "hba" in atom.flags and atom.element in {"N", "O"}:
            flags = _flags({"dist": dist, "angle_normal": axis}, tables, "pi_lone_pair", ("dist",), (), max_keys=("angle_normal",))
            if flags["candidates"]:
                contacts.append(_ring_atom_contact("pi_lone_pair", ring, atom, ring_is_ligand, dist, {"normal": axis}, flags, by_index))
        if "hydrophobic" in atom.flags and not _in_ring(atom.index, typed.rings):
            flags = _flags({"dist": dist}, tables, "pi_alkyl", ("dist",), ())
            if flags["candidates"]:
                contacts.append(_ring_atom_contact("pi_alkyl", ring, atom, ring_is_ligand, dist, {}, flags, by_index))
        contacts.extend(
            _pi_hydrogen(ring, atom, typed, ring_is_ligand, tables, by_index)
        )
    for center in typed.charge_centers:
        if center.role != atom_role or center.charge == 0:
            continue
        # Atom flags already covered single-atom ions. Multi-atom centers (Arg CZ,
        # carboxylate midpoint) are scored here when no single atom carried the flag
        # at the same coordinate.
        if any(distance(center.coord, by_index[index].coord) < 0.05 for index in center.atom_indices if "cation" in by_index[index].flags or "anion" in by_index[index].flags):
            continue
        dist = distance(center.coord, ring.centroid)
        axis = ring_normal_angle(ring.normal, center.coord - ring.centroid)
        kind = "pi_cation" if center.charge > 0 else "pi_anion"
        flags = _flags({"dist": dist, "angle_normal": axis}, tables, kind, ("dist",), (), max_keys=("angle_normal",))
        if not flags["candidates"]:
            continue
        dummy = by_index[center.atom_indices[0]]
        contacts.append(_ring_atom_contact(kind, ring, dummy, ring_is_ligand, dist, {"normal": axis}, flags, by_index))
    return contacts


def _pi_hydrogen(ring, atom, typed, ring_is_ligand, tables, by_index) -> list[dict]:
    """X-H pointing at a ring centroid. Distances are Angstrom, angles degrees."""
    found = []
    for hydrogen in _hydrogens(atom, by_index, typed.neighbors):
        dist = distance(hydrogen.coord, ring.centroid)
        ang = angle_deg(atom.coord, hydrogen.coord, ring.centroid)
        if "hbd" in atom.flags and atom.element != "C":
            metrics = {"dist_h_centroid": dist, "angle_dh_centroid": ang}
            flags = _flags(metrics, tables, "pi_donor_hbond", ("dist_h_centroid",), ("angle_dh_centroid",))
            kind = "pi_donor_hbond"
        elif "polarized_ch" in atom.flags or atom.element == "C":
            metrics = {"dist_h_centroid": dist, "angle": ang}
            flags = _flags(metrics, tables, "pi_sigma", ("dist_h_centroid",), ("angle",))
            kind = "pi_sigma"
        else:
            continue
        if flags["candidates"]:
            found.append(
                _ring_atom_contact(kind, ring, atom, ring_is_ligand, dist, {"xh_centroid": ang}, flags, by_index, extra=[hydrogen.index])
            )
    return found


def _halogen(by_index, neighbors, ligand, partners, pairs, tables, covalent) -> list[dict]:
    """Halogen bonds. Distances are Angstrom and angles are degrees."""
    contacts = []
    for i, j, _dist in pairs:
        lig = ligand[i]
        par = partners[j]
        if (lig.index, par.index) in covalent:
            continue
        for donor, acceptor in ((lig, par), (par, lig)):
            if donor.element not in _HALOGENS or "halogen" not in donor.flags:
                continue
            if acceptor.element not in {"N", "O", "S"} and "hba" not in acceptor.flags:
                continue
            parent = _heavy_neighbors(donor, by_index, neighbors)
            antecedent = _heavy_neighbors(acceptor, by_index, neighbors)
            if not parent:
                continue
            donor_angle = angle_deg(parent[0].coord, donor.coord, acceptor.coord)
            acceptor_angle = (
                angle_deg(donor.coord, acceptor.coord, antecedent[0].coord) if antecedent else float("nan")
            )
            dist = distance(donor.coord, acceptor.coord)
            metrics = {
                "dist": dist,
                "donor_angle": donor_angle,
                "acceptor_angle": acceptor_angle,
            }
            flags = _halogen_flags(metrics, tables, donor.element, acceptor.element)
            if not flags["candidates"]:
                continue
            lig_atoms = [lig.index]
            prot_atoms = [par.index]
            contacts.append(
                _contact(
                    "halogen",
                    lig_atoms,
                    prot_atoms,
                    par,
                    dist,
                    {"donor": donor_angle, "acceptor": acceptor_angle},
                    {},
                    flags,
                    by_index,
                )
            )
    return contacts


def _halogen_flags(metrics, tables, element_donor, element_acceptor) -> dict[str, bool]:
    """Apply halogen windows. Distances are Angstrom and angles are degrees."""
    flags = {}
    for name in PRESETS:
        params = tables[name]["halogen"]
        limit = float(params["dist_max"])
        if params.get("use_vdw_sum"):
            limit = min(limit, vdw_sum(element_donor, element_acceptor))
        ok = metrics["dist"] <= limit + 1e-6
        ok = ok and _inside(metrics["donor_angle"], params["donor_angle_min"], params["donor_angle_max"])
        if not math.isnan(metrics["acceptor_angle"]):
            ok = ok and _inside(metrics["acceptor_angle"], params["acceptor_angle_min"], params["acceptor_angle_max"])
        flags[name] = bool(ok)
    return flags


def _metal(ligand, partners, pairs, tables) -> list[dict]:
    """Metal to N/O/S/halogen coordination. Distances are Angstrom."""
    by_index = {atom.index: atom for atom in (*ligand, *partners)}
    contacts = []
    for i, j, dist in pairs:
        lig = ligand[i]
        par = partners[j]
        pair = None
        if "metal" in lig.flags and par.element in _LIGATING:
            pair = (lig, par, par)
        elif "metal" in par.flags and lig.element in _LIGATING:
            pair = (par, lig, par)
        if pair is None:
            continue
        _metal_atom, other, residue = pair
        flags = _flags({"dist": dist}, tables, "metal_coordination", ("dist",), ())
        if flags["candidates"]:
            contacts.append(
                _contact(
                    "metal_coordination",
                    [lig.index],
                    [par.index],
                    residue,
                    dist,
                    {},
                    {},
                    flags,
                    by_index,
                )
            )
    return contacts


def _unfavorable(by_index, neighbors, ligand, partners, pairs, tables, covalent) -> list[dict]:
    """Donor-donor, acceptor-acceptor. Distances are Angstrom and angles are degrees."""
    contacts = []
    for i, j, dist in pairs:
        lig = ligand[i]
        par = partners[j]
        if (lig.index, par.index) in covalent:
            continue
        if _is_donor_donor(lig, par, by_index, neighbors, tables):
            angle = _pointing_angle(lig, par, by_index, neighbors)
            flags = _flags({"dist": dist, "angle": angle}, tables, "donor_donor", ("dist",), (), max_keys=("angle",))
            if flags["candidates"]:
                contacts.append(_contact("donor_donor", [lig.index], [par.index], par, dist, {"pointing": angle}, {}, flags, by_index))
        elif _is_acceptor_acceptor(lig, par, by_index, neighbors):
            flags = _flags({"dist": dist}, tables, "acceptor_acceptor", ("dist",), ())
            if flags["candidates"]:
                contacts.append(_contact("acceptor_acceptor", [lig.index], [par.index], par, dist, {}, {}, flags, by_index))
    return contacts


def _hydrophobic_family(by_index, ligand, partners, pairs, tables, covalent) -> list[dict]:
    """Hydrophobic and alkyl contacts. Distances are Angstrom.

    A pi-stack or pi-alkyl on the same atoms does not hide this contact.
    ProLIF reports the hydrophobic pair on its own.
    """
    contacts = []
    for i, j, dist in pairs:
        lig = ligand[i]
        par = partners[j]
        if (lig.index, par.index) in covalent:
            continue
        if "hydrophobic" not in lig.flags or "hydrophobic" not in par.flags:
            continue
        both_alkyl = "hydrophobic" in lig.flags and "hydrophobic" in par.flags and not _looks_aromatic(lig) and not _looks_aromatic(par)
        kind = "alkyl" if both_alkyl else "hydrophobic"
        flags = _flags({"dist": dist}, tables, kind, ("dist",), ())
        if flags["candidates"]:
            contacts.append(_contact(kind, [lig.index], [par.index], par, dist, {}, {}, flags, by_index))
    return contacts


def _vdw_and_bump(ligand, partners, pairs, tables, occupied, covalent) -> list[dict]:
    """Van der Waals contacts and steric bumps. Distances and overlaps are Angstrom."""
    by_index = {atom.index: atom for atom in (*ligand, *partners)}
    contacts = []
    for i, j, dist in pairs:
        lig = ligand[i]
        par = partners[j]
        key = (lig.index, par.index)
        if key in covalent or "metal" in lig.flags or "metal" in par.flags:
            continue
        overlap = vdw_sum(lig.element, par.element) - dist
        if key not in occupied:
            flags = {}
            for name in PRESETS:
                margin = float(tables[name]["vdw"]["margin_max"])
                flags[name] = dist <= vdw_sum(lig.element, par.element) + margin + 1e-6 and overlap < float(tables[name]["bump"]["overlap_min"])
            if flags["candidates"] and any(flags[name] for name in ("strict", "plip_like", "ds_compat", "candidates")):
                contacts.append(_contact("vdw", [lig.index], [par.index], par, dist, {}, {"overlap": overlap}, flags, by_index))
        bump_flags = _flags({"overlap": overlap}, tables, "bump", (), ("overlap",))
        # overlap_min is a minimum, so _flags with min key treats larger overlap as stricter.
        if bump_flags["candidates"] and key not in covalent:
            contacts.append(_contact("bump", [lig.index], [par.index], par, dist, {}, {"overlap": overlap}, bump_flags, by_index))
    return contacts


def _flags(metrics, tables, interaction, max_names, min_names, max_keys=()) -> dict[str, bool]:
    """Compare one measurement with every preset. Distances are Angstrom, angles degrees."""
    flags = {}
    for name in PRESETS:
        params = tables[name][interaction]
        ok = True
        for key in max_names:
            limit = params.get(f"{key}_max")
            if limit is None:
                continue
            value = metrics.get(key)
            if value is None or (isinstance(value, float) and math.isnan(value)) or value > float(limit) + 1e-6:
                ok = False
        for key in min_names:
            limit = params.get(f"{key}_min")
            if limit is None or key not in metrics:
                continue
            value = metrics[key]
            if value is None or (isinstance(value, float) and math.isnan(value)) or value < float(limit) - 1e-6:
                ok = False
        for key in max_keys:
            limit = params.get(f"{key}_max")
            value = metrics.get(key)
            if limit is None or value is None or (isinstance(value, float) and math.isnan(value)) or value > float(limit) + 1e-6:
                ok = False
        flags[name] = bool(ok)
    return flags


def _is_donor_donor(a, b, by_index, neighbors, tables) -> bool:
    """Both donors point a hydrogen at each other. Distances are Angstrom."""
    if "hbd" not in a.flags or "hbd" not in b.flags:
        return False
    if distance(a.coord, b.coord) > float(tables["candidates"]["donor_donor"]["dist_max"]) + 1e-6:
        return False
    return _points_at(a, b, by_index, neighbors, tables) and _points_at(b, a, by_index, neighbors, tables)


def _points_at(donor, other, by_index, neighbors, tables) -> bool:
    """Return True if a hydrogen lies toward the partner.

    The angle is measured at the heavy atom, in degrees. 0 means the hydrogen
    points straight at the partner.
    """
    limit = float(tables["candidates"]["donor_donor"]["angle_max"])
    for hydrogen in _hydrogens(donor, by_index, neighbors):
        ang = angle_deg(hydrogen.coord, donor.coord, other.coord)
        if not math.isnan(ang) and ang <= limit + 1e-6:
            return True
    return False


def _pointing_angle(a, b, by_index, neighbors) -> float:
    """Return the smaller heavy-atom pointing angle, in degrees."""
    values = []
    for donor, other in ((a, b), (b, a)):
        for hydrogen in _hydrogens(donor, by_index, neighbors):
            values.append(angle_deg(hydrogen.coord, donor.coord, other.coord))
    finite = [value for value in values if not math.isnan(value)]
    return min(finite) if finite else float("nan")


def _is_acceptor_acceptor(a, b, by_index, neighbors) -> bool:
    """Two acceptors with neither hydrogen pointing across. No physical units."""
    if "hba" not in a.flags or "hba" not in b.flags:
        return False
    if _points_at(a, b, by_index, neighbors, {"candidates": {"donor_donor": {"angle_max": 60.0}}}) or _points_at(
        b, a, by_index, neighbors, {"candidates": {"donor_donor": {"angle_max": 60.0}}}
    ):
        return False
    return True


def _hydrogens(atom, by_index, neighbors) -> list[AtomRecord]:
    """Return hydrogen neighbors. No physical units."""
    return [by_index[index] for index in neighbors.get(atom.index, []) if by_index[index].element == "H"]


def _heavy_neighbors(atom, by_index, neighbors) -> list[AtomRecord]:
    """Return non-hydrogen neighbors. No physical units."""
    return [by_index[index] for index in neighbors.get(atom.index, []) if by_index[index].element != "H"]


def _in_ring(index: int, rings: list[RingFeature]) -> bool:
    """Return True if the atom is in a pi ring. No physical units."""
    return any(index in ring.atom_indices and ring.kind in {"aromatic", "pi"} for ring in rings)


def _looks_aromatic(atom: AtomRecord) -> bool:
    """Aromatic carbons are not alkyl. No physical units."""
    return atom.element == "C" and atom.name.strip() in {
        "CG",
        "CD1",
        "CD2",
        "CE1",
        "CE2",
        "CE3",
        "CZ",
        "CZ2",
        "CZ3",
        "CH2",
        "ND1",
        "NE1",
        "NE2",
    }


def _inside(value: float, low: float, high: float) -> bool:
    """Return True when value is inside a closed interval. Angles are degrees."""
    if math.isnan(value):
        return False
    return float(low) - 1e-6 <= value <= float(high) + 1e-6


def _optional_angle(name: str, value: float | None) -> dict[str, float]:
    """Drop a missing angle. Angles are degrees."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return {}
    return {name: value}


def _contact(kind, lig_indices, prot_indices, residue, dist, angles, geometry, flags, by_index) -> dict:
    """Build one contact record. Distance is Angstrom and angles are degrees."""
    residue_atom = residue if isinstance(residue, AtomRecord) else by_index[prot_indices[0]]
    return {
        "type": kind,
        "ligand_indices": list(lig_indices),
        "protein_indices": list(prot_indices),
        "residue": residue_atom,
        "distance": float(dist),
        "angles": {key: float(value) for key, value in angles.items() if value is not None and not (isinstance(value, float) and math.isnan(value))},
        "geometry": {key: float(value) for key, value in geometry.items()},
        "preset_flags": flags,
        "by_index": by_index,
    }


def _center_contact(kind, left, right, dist, angles, flags, by_index) -> dict:
    """Build a charge-center contact. Distance is Angstrom."""
    return _contact(kind, list(left.atom_indices), list(right.atom_indices), by_index[right.atom_indices[0]], dist, angles, {}, flags, by_index)


def _ring_atom_contact(kind, ring, atom, ring_is_ligand, dist, angles, flags, by_index, extra=None) -> dict:
    """Build a ring-atom contact. Distance is Angstrom and angles are degrees."""
    extra = extra or []
    if ring_is_ligand:
        lig = list(ring.atom_indices)
        prot = [atom.index, *extra] if atom.role != "ligand" else list(ring.atom_indices)
        if atom.role == "ligand":
            lig = [atom.index, *extra]
            prot = list(ring.atom_indices)
        residue = by_index[prot[0]]
    else:
        lig = [atom.index, *extra]
        prot = list(ring.atom_indices)
        residue = by_index[prot[0]]
    return _contact(kind, lig, prot, residue, dist, angles, {}, flags, by_index)


def _sort_key(contact: dict) -> tuple:
    """Sort contacts without changing geometry. No physical units."""
    residue = contact["residue"]
    return (
        contact["type"],
        residue.chain_id,
        residue.resseq,
        residue.icode,
        round(contact["distance"], 4),
        tuple(contact["ligand_indices"]),
        tuple(contact["protein_indices"]),
    )


def _report(typed: TypedComplex, preset: str, contacts: list[dict]) -> dict:
    """Serialize contacts. Distances are Angstrom and angles are degrees."""
    rows = []
    for ordinal, contact in enumerate(contacts, start=1):
        by_index = contact["by_index"]
        residue = contact["residue"]
        rows.append(
            {
                "contact_id": f"{contact['type']}-{ordinal}",
                "type": contact["type"],
                "ligand_atoms": [_atom_json(by_index[index]) for index in contact["ligand_indices"]],
                "protein_atoms": [_atom_json(by_index[index]) for index in contact["protein_indices"]],
                "residue_id": residue.residue_id(),
                "distance": round(contact["distance"], 4),
                "angles": {key: round(value, 2) for key, value in contact["angles"].items()},
                "geometry": {key: round(value, 4) for key, value in contact["geometry"].items()},
                "preset_flags": {name: bool(contact["preset_flags"][name]) for name in PRESETS},
            }
        )
    summary = _residue_summary(rows)
    covalent = typed.structure.metadata.get("covalent_links", [])
    return {
        "schema_version": "1.0.0",
        "units": {"distance": "angstrom", "angle": "degree"},
        "source": typed.structure.source,
        "ligand": typed.structure.ligand_name,
        "preset": preset,
        "contacts": rows,
        "residue_summary": summary,
        "covalent_links": covalent,
        "warnings": list(typed.structure.warnings),
    }


def _atom_json(atom: AtomRecord) -> dict:
    """Serialize one atom. Coordinates are not repeated; they stay on the structure."""
    return {
        "index": atom.index,
        "serial": atom.serial,
        "name": atom.name,
        "element": atom.element,
        "resname": atom.resname,
        "chain_id": atom.chain_id,
        "resseq": atom.resseq,
        "icode": atom.icode.strip(),
    }


def _residue_summary(rows: list[dict]) -> list[dict]:
    """Collapse contacts to one row per residue. Distances are Angstrom."""
    grouped: dict[tuple, dict] = {}
    for row in rows:
        residue = row["residue_id"]
        key = (residue["chain_id"], residue["resseq"], residue["icode"], residue["resname"])
        bucket = grouped.setdefault(
            key,
            {"residue_id": residue, "types": [], "n_contacts": 0, "min_distance": row["distance"]},
        )
        bucket["n_contacts"] += 1
        bucket["min_distance"] = min(bucket["min_distance"], row["distance"])
        if row["type"] not in bucket["types"]:
            bucket["types"].append(row["type"])
    summary = list(grouped.values())
    for row in summary:
        row["types"] = sorted(row["types"])
        row["min_distance"] = round(float(row["min_distance"]), 4)
    summary.sort(key=lambda row: (row["residue_id"]["chain_id"], row["residue_id"]["resseq"], row["residue_id"]["icode"]))
    return summary


def covalent_pair_limit(element_a: str, element_b: str) -> float:
    """Return the covalent distance limit for one element pair, in Angstrom.

    The limit is the sum of Cordero covalent radii plus 0.50 Angstrom. An
    element missing from that table falls back to 2.0 Angstrom.
    """
    radius_a = COVALENT_RADII_A.get(element_key(element_a))
    radius_b = COVALENT_RADII_A.get(element_key(element_b))
    if radius_a is None or radius_b is None:
        return _COVALENT_MAX_A
    return float(radius_a + radius_b + _COVALENT_TOLERANCE_A)


def covalent_links(typed: TypedComplex) -> list[dict]:
    """Flag ligand-protein covalent bonds. Distances are Angstrom.

    A pair is covalent when a deposit LINK, CONECT, or mmCIF covale record
    names it, or when the heavy-atom distance is within the element-pair
    covalent radii plus 0.50 Angstrom. Metals are excluded. These links are
    annotations. They are not added to the scored contact list.
    """
    ligand = [atom for atom in typed.atoms if atom.role == "ligand" and atom.element != "H"]
    protein = [atom for atom in typed.atoms if atom.role == "protein" and atom.element != "H"]
    found: dict[tuple[int, int], dict] = {}
    if ligand and protein:
        pairs = neighbor_pairs(
            np.vstack([atom.coord for atom in ligand]),
            np.vstack([atom.coord for atom in protein]),
            _COVALENT_SEARCH_A,
        )
        for i, j, dist in pairs:
            left = ligand[i]
            right = protein[j]
            if "metal" in left.flags or "metal" in right.flags:
                continue
            if dist <= covalent_pair_limit(left.element, right.element) + 1e-9:
                found[(left.index, right.index)] = {
                    "ligand": left,
                    "protein": right,
                    "distance": float(dist),
                    "source": "radii",
                }
    for ligand_atom, protein_atom in _deposit_pairs(typed):
        dist = distance(ligand_atom.coord, protein_atom.coord)
        if dist > _DEPOSIT_COVALENT_MAX_A:
            typed.structure.warnings.append(
                "deposit covalent record "
                f"{ligand_atom.chain_id}:{ligand_atom.resseq}:{ligand_atom.name}-"
                f"{protein_atom.chain_id}:{protein_atom.resseq}:{protein_atom.name} "
                f"is {dist:.2f} Angstrom apart and was not drawn"
            )
            continue
        key = (ligand_atom.index, protein_atom.index)
        current = found.get(key)
        found[key] = {
            "ligand": ligand_atom,
            "protein": protein_atom,
            "distance": float(dist),
            "source": "deposit" if current is None or current["source"] == "radii" else current["source"],
        }
        if current is not None:
            found[key]["source"] = "deposit"
    links = []
    ordered = sorted(found.values(), key=lambda item: (item["protein"].chain_id, item["protein"].resseq, item["distance"], item["ligand"].index))
    for ordinal, item in enumerate(ordered, start=1):
        ligand_atom = item["ligand"]
        protein_atom = item["protein"]
        links.append(
            {
                "contact_id": f"covalent-{ordinal}",
                "type": "covalent",
                "ligand_atom": ligand_atom.index,
                "protein_atom": protein_atom.index,
                "ligand_atoms": [_atom_json(ligand_atom)],
                "protein_atoms": [_atom_json(protein_atom)],
                "residue_id": protein_atom.residue_id(),
                "distance": round(float(item["distance"]), 4),
                "angles": {},
                "geometry": {},
                "preset_flags": dict(_ALL_PRESET_FLAGS),
                "source": item["source"],
            }
        )
    typed.structure.metadata["covalent_links"] = links
    return links


def covalent_annotations(report: dict) -> list[dict]:
    """Return covalent links as display contacts. Distances stay Angstrom."""
    rows: list[dict] = []
    for ordinal, link in enumerate(report.get("covalent_links") or [], start=1):
        if not isinstance(link, dict):
            continue
        if not isinstance(link.get("ligand_atoms"), list) or not isinstance(link.get("residue_id"), dict):
            continue
        row = dict(link)
        row["type"] = "covalent"
        row.setdefault("contact_id", f"covalent-{ordinal}")
        row.setdefault("angles", {})
        row.setdefault("preset_flags", dict(_ALL_PRESET_FLAGS))
        rows.append(row)
    return rows


def _covalent_pair_indices(typed: TypedComplex) -> set[tuple[int, int]]:
    """Return ligand-protein covalent index pairs. Distances are Angstrom."""
    links = typed.structure.metadata.get("covalent_links")
    if not isinstance(links, list):
        links = covalent_links(typed)
    pairs: set[tuple[int, int]] = set()
    for link in links:
        if not isinstance(link, dict):
            continue
        ligand_index = link.get("ligand_atom")
        protein_index = link.get("protein_atom")
        if isinstance(ligand_index, int) and isinstance(protein_index, int):
            pairs.add((ligand_index, protein_index))
    return pairs


def _contact_hits_covalent(contact: dict, covalent: set[tuple[int, int]]) -> bool:
    """Return True when a contact uses a covalent heavy-atom pair. No units."""
    for ligand_index in contact["ligand_indices"]:
        for protein_index in contact["protein_indices"]:
            if (int(ligand_index), int(protein_index)) in covalent:
                return True
    return False


def _deposit_pairs(typed: TypedComplex) -> list[tuple[AtomRecord, AtomRecord]]:
    """Resolve deposit covalent records onto ligand-protein atoms. No units."""
    records = typed.structure.metadata.get("deposit_covalent")
    if not isinstance(records, list):
        return []
    by_site: dict[tuple[str, int, str, str], list[AtomRecord]] = {}
    for atom in typed.atoms:
        if atom.element == "H":
            continue
        key = (atom.chain_id, atom.resseq, atom.icode.strip(), atom.name.strip())
        by_site.setdefault(key, []).append(atom)
    pairs: list[tuple[AtomRecord, AtomRecord]] = []
    seen: set[tuple[int, int]] = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        left = _match_deposit_atom(record.get("atom1"), by_site)
        right = _match_deposit_atom(record.get("atom2"), by_site)
        if left is None or right is None:
            continue
        if left.role == "ligand" and right.role == "protein":
            ligand_atom, protein_atom = left, right
        elif right.role == "ligand" and left.role == "protein":
            ligand_atom, protein_atom = right, left
        else:
            continue
        if "metal" in ligand_atom.flags or "metal" in protein_atom.flags:
            continue
        key = (ligand_atom.index, protein_atom.index)
        if key in seen:
            continue
        seen.add(key)
        pairs.append((ligand_atom, protein_atom))
    return pairs


def _match_deposit_atom(
    site: object,
    by_site: dict[tuple[str, int, str, str], list[AtomRecord]],
) -> AtomRecord | None:
    """Return the atom named by a deposit record. No physical units."""
    if not isinstance(site, dict):
        return None
    try:
        key = (
            str(site.get("chain_id", "")).strip(),
            int(site.get("resseq", 0)),
            str(site.get("icode", "")).strip(),
            str(site.get("name", "")).strip(),
        )
    except (TypeError, ValueError):
        return None
    hits = by_site.get(key) or []
    if len(hits) == 1:
        return hits[0]
    resname = str(site.get("resname", "")).strip().upper()
    named = [atom for atom in hits if atom.resname.upper() == resname]
    if len(named) == 1:
        return named[0]
    return hits[0] if hits else None

