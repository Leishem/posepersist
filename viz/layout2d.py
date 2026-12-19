"""2D interaction diagram layout with CoordGen, Kabsch alignment, and force relaxation.

2D coordinates are Angstrom in the projected ligand drawing frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from core.structure import AtomRecord, Structure
from rdkit import Chem
from rdkit.Chem import AllChem, rdCoordGen

from viz.style import (
    CAVEAT_TEXT,
    CROWD_TYPES,
    HIDDEN_WHEN_STACKED,
    RING_CENTER_TYPES,
    STACK_TYPES,
    TIER_ORDER,
    ContactStyle,
    display_contacts,
    edge_style,
    in_contact_group,
    infer_tier,
    is_ring_ring_stack,
    is_water_contact,
    shown_contact_type,
)


@dataclass(frozen=True)
class LigandAtom2D:
    """One heavy ligand atom in 2D drawing coordinates (Angstrom)."""

    struct_index: int
    rdkit_index: int
    name: str
    element: str
    x: float
    y: float
    formal_charge: int = 0


@dataclass(frozen=True)
class LigandBond2D:
    """One covalent bond between heavy ligand atoms. Order is bond-order number."""

    a_rdkit: int
    b_rdkit: int
    order: float


@dataclass
class ResidueDisc:
    """One residue node placed around the ligand in 2D coordinates (Angstrom)."""

    key: str
    resname: str
    chain_id: str
    resseq: int
    icode: str
    x: float
    y: float
    radius: float
    n_contacts: int
    max_tier: str
    vdw_only: bool = False
    label: str = ""


@dataclass(frozen=True)
class ContactEdge:
    """One visual interaction edge between a ligand heavy atom and a residue disc."""

    contact_id: str
    contact_type: str
    ligand_rdkit_index: int
    residue_key: str
    distance_a: float
    style: ContactStyle
    persistence: float | None = None
    sapt_kcal_mol: float | None = None
    ood: bool = False
    anchor_xy: tuple[float, float] | None = None
    anchor_radius: float | None = None

    def ligand_xy(self, fallback_x: float, fallback_y: float) -> tuple[float, float]:
        """2D line start in Angstrom. Ring contacts start at the ring center."""
        if self.anchor_xy is not None:
            return self.anchor_xy
        return (fallback_x, fallback_y)


@dataclass
class DiagramLayout:
    """Complete deterministic 2D layout ready for SVG, PNG, or GUI rendering.

    Coordinates `x`, `y`, `radius`, `bounds` are in 2D Angstrom units.
    """

    ligand_name: str
    source: str
    mode: str
    seed: int
    atoms: list[LigandAtom2D]
    bonds: list[LigandBond2D]
    discs: list[ResidueDisc]
    edges: list[ContactEdge]
    collapsed_weak_count: int = 0
    crossings: int = 0
    disc_disc_overlaps: int = 0
    disc_ligand_overlaps: int = 0
    collision_free: bool = True
    bounds: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    caveat: str = CAVEAT_TEXT
    warnings: list[str] = field(default_factory=list)


# Contacts that meet one atom even when the same residue also has a pi-pi stack.
_ATOM_END_TYPES: frozenset[str] = frozenset(
    {
        "hbond",
        "water_bridge",
        "salt_bridge",
        "attractive_charge",
        "halogen",
        "metal_coordination",
        "pi_donor_hbond",
        "bump",
        "donor_donor",
        "acceptor_acceptor",
        "same_charge",
    }
)


def _ring_anchor_xy(
    contact: dict,
    struct_to_rdkit: dict[int, int],
    atom_xy: dict[int, tuple[float, float]],
    ligand_rings: list[tuple[int, ...]],
) -> tuple[tuple[float, float], float] | None:
    """Ligand ring center and the dashed-circle radius, both Angstrom.

    None unless at least three ring atoms have 2D coordinates. The radius sits
    inside the ring, the way a pi-pi line meets the ring center.
    """
    if str(contact.get("type", "")) not in RING_CENTER_TYPES:
        return None
    points: list[tuple[float, float]] = []
    seen: set[int] = set()
    for atom in contact.get("ligand_atoms", []):
        mapped = struct_to_rdkit.get(int(atom["index"]))
        if mapped is None or mapped in seen or mapped not in atom_xy:
            continue
        seen.add(mapped)
        points.append(atom_xy[mapped])
    if len(points) < 3:
        for ring in ligand_rings:
            if not seen.intersection(ring):
                continue
            points = [atom_xy[index] for index in ring if index in atom_xy]
            if len(points) >= 3:
                break
    if len(points) < 3:
        return None
    arr = np.asarray(points, dtype=float)
    center = (float(arr[:, 0].mean()), float(arr[:, 1].mean()))
    spread = float(np.hypot(arr[:, 0] - center[0], arr[:, 1] - center[1]).mean())
    return center, max(0.45, 0.62 * spread)


def _ligand_rings(mol: Chem.Mol) -> list[tuple[int, ...]]:
    """Return 5-membered and larger ligand rings as RDKit atom indices. No units."""
    if mol.GetNumAtoms() == 0:
        return []
    try:
        Chem.GetSymmSSSR(mol)
        rings = mol.GetRingInfo().AtomRings()
    except Exception:
        return []
    return [tuple(ring) for ring in rings if len(ring) >= 5]


def _residue_key_str(res: dict) -> str:
    """Format residue dict as chain:resseq[icode]:resname. No physical units."""
    icode = str(res.get("icode", "")).strip()
    return f"{res['chain_id']}:{res['resseq']}{icode}:{res['resname']}"


def _residue_label(res: dict) -> str:
    """Short residue label shown inside the disc. No physical units."""
    return f"{res['resname']}{res['resseq']}"


def _ligand_mol_and_map(structure: Structure) -> tuple[Chem.Mol, dict[int, int], list[LigandBond2D]]:
    """Build an RDKit heavy-atom Mol from Structure ligand atoms and bonds.

    Returns `(mol, struct_to_rdkit_heavy_map, bonds_2d)`. Contacted H atoms are
    mapped to their bonded heavy atom so 2D edges terminate on heavy atoms.
    """
    lig_atoms = [atom for atom in structure.atoms if atom.role == "ligand"]
    by_idx = {atom.index: atom for atom in lig_atoms}
    heavy = [atom for atom in lig_atoms if atom.element.upper() != "H"]
    if not heavy:
        heavy = lig_atoms

    rw = Chem.RWMol()
    struct_to_rdkit: dict[int, int] = {}
    for atom in heavy:
        sym = atom.element.capitalize() if atom.element else "C"
        try:
            rd_atom = Chem.Atom(sym)
        except Exception:
            rd_atom = Chem.Atom(6)
        rd_atom.SetFormalCharge(int(atom.formal_charge))
        ridx = rw.AddAtom(rd_atom)
        struct_to_rdkit[atom.index] = ridx

    # Map ligand hydrogens to bonded heavy atoms
    h_to_heavy: dict[int, int] = {}
    bonds_2d: list[LigandBond2D] = []
    seen_bonds: set[tuple[int, int]] = set()
    for bond in structure.bonds:
        if bond.i in struct_to_rdkit and bond.j in struct_to_rdkit:
            a, b = struct_to_rdkit[bond.i], struct_to_rdkit[bond.j]
            if a == b:
                continue
            pair = (min(a, b), max(a, b))
            if pair in seen_bonds:
                continue
            seen_bonds.add(pair)
            order = float(bond.order)
            btype = (
                Chem.BondType.AROMATIC
                if abs(order - 1.5) < 0.2
                else Chem.BondType.DOUBLE
                if order >= 1.8 and order < 2.5
                else Chem.BondType.TRIPLE
                if order >= 2.5
                else Chem.BondType.SINGLE
            )
            rw.AddBond(a, b, btype)
            bonds_2d.append(LigandBond2D(a_rdkit=a, b_rdkit=b, order=order))
        elif bond.i in struct_to_rdkit and bond.j in by_idx and by_idx[bond.j].element.upper() == "H":
            h_to_heavy[bond.j] = struct_to_rdkit[bond.i]
        elif bond.j in struct_to_rdkit and bond.i in by_idx and by_idx[bond.i].element.upper() == "H":
            h_to_heavy[bond.i] = struct_to_rdkit[bond.j]

    # Fallback: connect unbonded heavy atoms by 1.9 A proximity if Structure had no ligand bonds
    if not bonds_2d and len(heavy) > 1:
        coords = np.vstack([atom.coord for atom in heavy])
        dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        for i in range(len(heavy)):
            for j in range(i + 1, len(heavy)):
                if 0.4 <= dmat[i, j] <= 1.9:
                    rw.AddBond(i, j, Chem.BondType.SINGLE)
                    bonds_2d.append(LigandBond2D(a_rdkit=i, b_rdkit=j, order=1.0))

    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol, catchErrors=True)
    except Exception:
        pass
    try:
        rdCoordGen.AddCoords(mol)
    except Exception:
        AllChem.Compute2DCoords(mol)

    full_map = dict(struct_to_rdkit)
    full_map.update(h_to_heavy)
    return mol, full_map, bonds_2d


def _pca_projection_3d(coords_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D heavy-atom coordinates (Angstrom) onto their top-2 SVD axes.

    Returns `(center_3d, basis_2x3, proj_2d)`.
    """
    center = coords_3d.mean(axis=0)
    centered = coords_3d - center
    if len(coords_3d) >= 2:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        basis = vt[:2]
    else:
        basis = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    if basis.shape[0] < 2:
        basis = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    proj = centered @ basis.T
    return center, basis, proj


def _kabsch_align_2d(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Rotate and translate 2D `src` coordinates onto `ref` (Angstrom).

    Uses proper rotation (`det = +1`) so 2D stereochemistry is preserved.
    """
    if len(src) == 0:
        return src
    src_c = src - src.mean(axis=0)
    ref_c = ref - ref.mean(axis=0)
    if len(src) == 1 or np.allclose(src_c, 0.0) or np.allclose(ref_c, 0.0):
        return src_c + ref.mean(axis=0)
    cov = src_c.T @ ref_c
    u, _, vt = np.linalg.svd(cov)
    d = 1.0 if np.linalg.det(vt.T @ u.T) >= 0.0 else -1.0
    rot = u @ np.diag([1.0, d]) @ vt
    return src_c @ rot


def _segments_intersect(p1: tuple[float, float], p2: tuple[float, float], q1: tuple[float, float], q2: tuple[float, float]) -> bool:
    """Return True if open segments p1-p2 and q1-q2 strictly cross. Coordinates are Angstrom."""
    # Shared endpoints are not crossings
    if p1 == q1 or p1 == q2 or p2 == q1 or p2 == q2:
        return False

    def ccw(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    d1 = ccw(p1, p2, q1)
    d2 = ccw(p1, p2, q2)
    d3 = ccw(q1, q2, p1)
    d4 = ccw(q1, q2, p2)
    return (d1 * d2 < -1e-9) and (d3 * d4 < -1e-9)


def _count_crossings(edges: list[ContactEdge], atom_xy: dict[int, tuple[float, float]], disc_xy: dict[str, tuple[float, float]]) -> int:
    """Count pairwise crossings between contact edges. Result is dimensionless count."""
    segs = []
    for edge in edges:
        if edge.residue_key not in disc_xy:
            continue
        if edge.anchor_xy is not None:
            start = edge.anchor_xy
        elif edge.ligand_rdkit_index in atom_xy:
            start = atom_xy[edge.ligand_rdkit_index]
        else:
            continue
        segs.append((start, disc_xy[edge.residue_key]))
    count = 0
    for i in range(len(segs)):
        p1, p2 = segs[i]
        for j in range(i + 1, len(segs)):
            q1, q2 = segs[j]
            if _segments_intersect(p1, p2, q1, q2):
                count += 1
    return count


def _select_contacts(
    contacts: list[dict],
    *,
    mode: str,
    show_weak: bool,
    show_vdw: bool,
    contact_group: str = "all",
    show_water: bool = True,
) -> list[dict]:
    """Filter contacts by view mode, display group, and the water switch. No units."""
    selected: list[dict] = []
    for contact in contacts:
        ctype = shown_contact_type(contact)
        flags = contact.get("preset_flags", {})
        if ctype != "covalent" and mode == "ds_compat":
            if ctype == "vdw":
                if not (show_vdw and isinstance(flags, dict) and flags.get("ds_compat")):
                    continue
            elif not (isinstance(flags, dict) and flags.get("ds_compat")):
                continue
        elif ctype != "covalent":
            tier = infer_tier(contact)
            if ctype == "vdw":
                if not show_vdw:
                    continue
            elif tier == "negligible":
                continue
            elif tier == "weak" and not show_weak:
                continue
        if is_water_contact(contact) and not show_water:
            continue
        if not in_contact_group(ctype, contact_group):
            continue
        selected.append(contact)
    return selected


def _stack_rank(contact: dict) -> tuple[int, int, float, str]:
    """Prefer a geometry stack, then a stronger and shorter one. Distance is Angstrom."""
    rule = str(contact.get("rule_type") or contact.get("type", ""))
    geometry = 0 if rule in STACK_TYPES else 1
    tier = TIER_ORDER.get(infer_tier(contact), 0)
    return (geometry, -tier, float(contact.get("distance", 99.0)), str(contact.get("contact_id", "")))


def keep_one_ring_stack(contacts: list[dict]) -> list[dict]:
    """Keep one ring-to-ring stack per residue and stack type. Distances are Angstrom."""
    best: dict[tuple[str, str], dict] = {}
    others: list[dict] = []
    for contact in contacts:
        if not is_ring_ring_stack(contact):
            others.append(contact)
            continue
        residue = contact.get("residue_id")
        residue_key = _residue_key_str(residue) if isinstance(residue, dict) else ""
        key = (residue_key, str(contact.get("type", "")))
        current = best.get(key)
        if current is None or _stack_rank(contact) < _stack_rank(current):
            best[key] = contact
    return [*best.values(), *others]


def without_stacked_crowd(contacts: list[dict], *, show_hydrophobic: bool = False) -> list[dict]:
    """Keep the pi-pi stack for a residue and drop the lines that repeat it. No units.

    Hydrophobic pairs, pi-sigma, and C-H...O contacts on that residue end on a
    ring atom. The stack is the center-to-center contact. `show_hydrophobic`
    puts the hydrophobic, alkyl, and pi-alkyl pairs back.
    """
    stacked = {
        _residue_key_str(contact["residue_id"])
        for contact in contacts
        if is_ring_ring_stack(contact) and isinstance(contact.get("residue_id"), dict)
    }
    if not stacked:
        return list(contacts)
    kept: list[dict] = []
    for contact in contacts:
        shown = shown_contact_type(contact)
        residue = contact.get("residue_id")
        on_stack = isinstance(residue, dict) and _residue_key_str(residue) in stacked
        if on_stack and shown in HIDDEN_WHEN_STACKED:
            if show_hydrophobic and shown in CROWD_TYPES:
                kept.append(contact)
            continue
        if on_stack and str(contact.get("type", "")) in STACK_TYPES and not is_ring_ring_stack(contact):
            continue
        kept.append(contact)
    return kept


def visible_contacts(
    contacts: list[dict],
    *,
    mode: str,
    show_weak: bool,
    show_vdw: bool,
    contact_group: str = "all",
    show_water: bool = True,
    show_hydrophobic: bool = False,
) -> list[dict]:
    """Return the contacts drawn for the current toggles. Distances stay Angstrom."""
    selected = _select_contacts(
        contacts,
        mode=mode,
        show_weak=show_weak,
        show_vdw=show_vdw,
        contact_group=contact_group,
        show_water=show_water,
    )
    return without_stacked_crowd(keep_one_ring_stack(selected), show_hydrophobic=show_hydrophobic)


def _optimize_ring_order(
    discs: list[ResidueDisc],
    edges: list[ContactEdge],
    atom_xy: dict[int, tuple[float, float]],
    hull_r: float,
    center_xy: tuple[float, float],
    *,
    seed: int,
    restarts: int,
) -> list[float]:
    """Order discs on the ring via greedy swaps to minimize crossings. Angles in radians."""
    n = len(discs)
    if n <= 2:
        return [math.atan2(d.y - center_xy[1], d.x - center_xy[0]) for d in discs]

    base_angles = sorted(math.atan2(d.y - center_xy[1], d.x - center_xy[0]) for d in discs)
    # Enforce minimum angular spacing around the circle
    min_step = 2.0 * math.pi / max(n, 1)
    evenly_spaced = [base_angles[0] + i * min_step for i in range(n)]
    # Blend toward initial angles while keeping monotonic order
    ring_angles = [0.5 * a + 0.5 * b for a, b in zip(base_angles, evenly_spaced, strict=True)]

    initial_order = list(range(n))

    def score_order(perm: list[int]) -> int:
        pos = {discs[perm[slot]].key: (center_xy[0] + hull_r * math.cos(ring_angles[slot]), center_xy[1] + hull_r * math.sin(ring_angles[slot])) for slot in range(n)}
        return _count_crossings(edges, atom_xy, pos)

    best_perm = initial_order
    best_cross = score_order(best_perm)
    rng = np.random.default_rng(seed)

    for restart in range(max(1, restarts)):
        perm = list(initial_order)
        if restart > 0 and n > 3:
            # Local perturbations around initial 3D order
            swaps = max(1, n // 3)
            for _ in range(swaps):
                a, b = rng.choice(n, size=2, replace=False)
                perm[a], perm[b] = perm[b], perm[a]
        cur = score_order(perm)
        improved = True
        while improved:
            improved = False
            for i in range(n):
                for j in range(i + 1, n):
                    perm[i], perm[j] = perm[j], perm[i]
                    cand = score_order(perm)
                    if cand < cur:
                        cur = cand
                        improved = True
                    else:
                        perm[i], perm[j] = perm[j], perm[i]
        if cur < best_cross:
            best_cross = cur
            best_perm = list(perm)
        if best_cross == 0:
            break

    assigned = [0.0] * n
    for slot, disc_idx in enumerate(best_perm):
        assigned[disc_idx] = ring_angles[slot]
    return assigned


def _relax_positions(
    discs: list[ResidueDisc],
    edges: list[ContactEdge],
    atom_xy: dict[int, tuple[float, float]],
    ligand_coords: np.ndarray,
    center_xy: np.ndarray,
    hull_r: float,
    *,
    iterations: int = 160,
) -> None:
    """Constrained force relaxation avoiding disc-disc and disc-ligand overlaps (Angstrom)."""
    if not discs:
        return
    # Target anchor on ligand per residue = mean of its contacted ligand atoms
    anchors: dict[str, np.ndarray] = {}
    for d in discs:
        pts = []
        for edge in edges:
            if edge.residue_key != d.key:
                continue
            if edge.anchor_xy is not None:
                pts.append(edge.anchor_xy)
            elif edge.ligand_rdkit_index in atom_xy:
                pts.append(atom_xy[edge.ligand_rdkit_index])
        anchors[d.key] = np.mean(np.asarray(pts, dtype=float), axis=0) if pts else center_xy.copy()

    pos = np.array([[d.x, d.y] for d in discs], dtype=float)
    radii = np.array([d.radius for d in discs], dtype=float)
    lig_clear = 0.85

    for step in range(iterations):
        forces = np.zeros_like(pos)
        # 1. Disc-disc repulsion
        for i in range(len(discs)):
            for j in range(i + 1, len(discs)):
                delta = pos[i] - pos[j]
                dist = float(np.linalg.norm(delta))
                min_d = float(radii[i] + radii[j] + 0.45)
                if dist < 1e-6:
                    delta = np.array([1.0, 0.0])
                    dist = 1e-6
                if dist < min_d:
                    push = (min_d - dist) * 0.55 * (delta / dist)
                    forces[i] += push
                    forces[j] -= push

        # 2. Disc-ligand repulsion
        if len(ligand_coords) > 0:
            for i in range(len(discs)):
                diffs = pos[i] - ligand_coords
                dists = np.linalg.norm(diffs, axis=1)
                min_d = float(radii[i] + lig_clear)
                mask = dists < min_d
                if np.any(mask):
                    for idx in np.where(mask)[0]:
                        dval = float(dists[idx])
                        vec = diffs[idx] / dval if dval > 1e-6 else np.array([1.0, 0.0])
                        forces[i] += (min_d - dval) * 0.65 * vec

        # 3. Gentle spring to contacted ligand atom (off during final settle) & minimum hull radius
        for i, _d in enumerate(discs):
            if step < iterations - 25:
                to_anchor = anchors[_d.key] - pos[i]
                dist_a = float(np.linalg.norm(to_anchor))
                ideal_len = max(2.2, hull_r * 0.45)
                if dist_a > ideal_len:
                    forces[i] += 0.08 * (dist_a - ideal_len) * (to_anchor / dist_a)
            from_center = pos[i] - center_xy
            dist_c = float(np.linalg.norm(from_center))
            min_hull = hull_r * 0.72 + radii[i]
            if dist_c < min_hull and dist_c > 1e-6:
                forces[i] += 0.35 * (min_hull - dist_c) * (from_center / dist_c)

        damping = 0.85 if step < iterations // 2 else 0.45
        step_vec = np.clip(forces * damping, -0.45, 0.45)
        pos += step_vec

    for i, d in enumerate(discs):
        d.x = float(pos[i, 0])
        d.y = float(pos[i, 1])


def _count_overlaps(discs: list[ResidueDisc], ligand_coords: np.ndarray) -> tuple[int, int]:
    """Count disc-disc and disc-ligand overlaps. Returns integer counts."""
    dd = 0
    for i in range(len(discs)):
        for j in range(i + 1, len(discs)):
            dist = math.hypot(discs[i].x - discs[j].x, discs[i].y - discs[j].y)
            if dist < discs[i].radius + discs[j].radius + 0.05:
                dd += 1
    dl = 0
    lig_pad = 0.45
    for d in discs:
        if len(ligand_coords) == 0:
            continue
        dists = np.linalg.norm(ligand_coords - np.array([d.x, d.y]), axis=1)
        if float(np.min(dists)) < d.radius + lig_pad:
            dl += 1
    return dd, dl


def build_layout(
    structure: Structure,
    report: dict,
    *,
    mode: str = "ml",
    show_weak: bool = True,
    show_vdw: bool = False,
    contact_group: str = "all",
    show_water: bool = True,
    show_hydrophobic: bool = False,
    max_residues: int | None = 15,
    seed: int = 7,
    restarts: int = 12,
) -> DiagramLayout:
    """Build a deterministic 2D interaction diagram layout from a Structure and contact report.

    Coordinates are Angstrom in the CoordGen 2D frame aligned to the 3D pose.
    """
    mol, struct_to_rdkit, bonds_2d = _ligand_mol_and_map(structure)
    heavy = [atom for atom in structure.atoms if atom.role == "ligand" and atom.element.upper() != "H"]
    if not heavy:
        heavy = [atom for atom in structure.atoms if atom.role == "ligand"]

    if mol.GetNumConformers() > 0 and len(heavy) > 0:
        conf = mol.GetConformer()
        raw_2d = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())], dtype=float)
        coords_3d = np.vstack([atom.coord for atom in heavy])
        center_3d, basis_2x3, proj_2d = _pca_projection_3d(coords_3d)
        aligned_2d = _kabsch_align_2d(raw_2d, proj_2d)
    else:
        center_3d = np.zeros(3, dtype=float)
        basis_2x3 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
        aligned_2d = np.zeros((mol.GetNumAtoms(), 2), dtype=float)

    atoms_2d: list[LigandAtom2D] = []
    atom_xy: dict[int, tuple[float, float]] = {}
    for ridx, atom in enumerate(heavy):
        x, y = float(aligned_2d[ridx, 0]), float(aligned_2d[ridx, 1])
        atoms_2d.append(
            LigandAtom2D(
                struct_index=atom.index,
                rdkit_index=ridx,
                name=atom.name,
                element=atom.element,
                x=x,
                y=y,
                formal_charge=atom.formal_charge,
            )
        )
        atom_xy[ridx] = (x, y)

    ligand_rings = _ligand_rings(mol)
    lig_coords_2d = aligned_2d if len(aligned_2d) > 0 else np.zeros((0, 2), dtype=float)
    center_xy = lig_coords_2d.mean(axis=0) if len(lig_coords_2d) > 0 else np.zeros(2, dtype=float)
    lig_radius = float(np.max(np.linalg.norm(lig_coords_2d - center_xy, axis=1))) if len(lig_coords_2d) > 0 else 1.5
    hull_r = max(3.6, lig_radius + 2.4)

    contacts = display_contacts(report)
    filtered = visible_contacts(
        contacts,
        mode=mode,
        show_weak=show_weak,
        show_vdw=show_vdw,
        contact_group=contact_group,
        show_water=show_water,
        show_hydrophobic=show_hydrophobic,
    )

    # Group contacts by residue
    by_idx: dict[int, AtomRecord] = {atom.index: atom for atom in structure.atoms}
    res_contacts: dict[str, list[dict]] = {}
    for contact in filtered:
        rkey = _residue_key_str(contact["residue_id"])
        res_contacts.setdefault(rkey, []).append(contact)

    # Collapse excess weak-only residues if crowded
    collapsed_weak = 0
    if max_residues is not None and len(res_contacts) > max_residues:
        def res_priority(key: str) -> tuple[int, int, str]:
            items = res_contacts[key]
            best_tier = max(TIER_ORDER.get(infer_tier(c), 0) for c in items)
            return (best_tier, len(items), key)

        weak_keys = [
            k
            for k in res_contacts
            if max(TIER_ORDER.get(infer_tier(c), 0) for c in res_contacts[k]) <= TIER_ORDER["weak"]
        ]
        weak_keys.sort(key=res_priority)
        while len(res_contacts) > max_residues and weak_keys:
            drop_key = weak_keys.pop(0)
            res_contacts.pop(drop_key)
            collapsed_weak += 1

    discs: list[ResidueDisc] = []
    edges: list[ContactEdge] = []

    for rkey in sorted(res_contacts):
        items = res_contacts[rkey]
        res = items[0]["residue_id"]
        # 3D centroid of contacted protein atoms for initial angular placement
        p_coords = []
        for c in items:
            for patom in c.get("protein_atoms", []):
                rec = by_idx.get(int(patom["index"]))
                if rec is not None:
                    p_coords.append(rec.coord)
        if p_coords:
            rel_3d = np.mean(np.vstack(p_coords), axis=0) - center_3d
            rel_2d = rel_3d @ basis_2x3.T
            theta = math.atan2(float(rel_2d[1]), float(rel_2d[0]))
        else:
            theta = 0.0

        tiers = [infer_tier(c) for c in items]
        best_tier = max(tiers, key=lambda t: TIER_ORDER.get(t, 0))
        vdw_only = all(shown_contact_type(c) == "vdw" for c in items)
        has_stack = any(is_ring_ring_stack(contact) or shown_contact_type(contact) in STACK_TYPES for contact in items)
        edges_before = len(edges)
        seen_edge_keys: set[tuple[str, int]] = set()
        diffuse_types = {
            "hydrophobic",
            "alkyl",
            "pi_alkyl",
            "pi_sigma",
            "pi_pi_parallel",
            "pi_pi_t_shaped",
            "amide_pi",
            "pi_cation",
            "pi_anion",
            "pi_sulfur",
            "pi_lone_pair",
            "vdw",
        }
        # Prefer a contact that can start at a ligand ring center, then the stronger and shorter one.
        ordered_items = sorted(
            items,
            key=lambda c: (
                0 if _ring_anchor_xy(c, struct_to_rdkit, atom_xy, ligand_rings) is not None else 1,
                -TIER_ORDER.get(infer_tier(c), 0),
                float(c.get("distance", 99.0)),
                str(c.get("contact_id", "")),
            ),
        )
        for c in ordered_items:
            latoms = c.get("ligand_atoms", [])
            ridx = None
            for la in latoms:
                cand = struct_to_rdkit.get(int(la["index"]))
                if cand is not None:
                    ridx = cand
                    break
            if ridx is None:
                continue
            ctype = shown_contact_type(c)
            anchor = _ring_anchor_xy(c, struct_to_rdkit, atom_xy, ligand_rings)
            reveal_hydrophobic = show_hydrophobic and ctype in CROWD_TYPES
            if has_stack and ctype in HIDDEN_WHEN_STACKED and not reveal_hydrophobic:
                continue
            if has_stack and anchor is None and ctype not in _ATOM_END_TYPES and not reveal_hydrophobic:
                continue
            dedup_key = (ctype, -1 if ctype in diffuse_types else ridx)
            if dedup_key in seen_edge_keys:
                continue
            seen_edge_keys.add(dedup_key)
            sapt_val = c.get("sapt_kcal_mol")
            if isinstance(sapt_val, dict):
                sapt_scalar = float(sapt_val.get("sapt_all", 0.0)) if "sapt_all" in sapt_val else None
            elif isinstance(sapt_val, (int, float)):
                sapt_scalar = float(sapt_val)
            else:
                sapt_scalar = None
            pers = c.get("persistence")
            edges.append(
                ContactEdge(
                    contact_id=str(c.get("contact_id", "")),
                    contact_type=ctype,
                    ligand_rdkit_index=ridx,
                    residue_key=rkey,
                    distance_a=float(c.get("distance", 0.0)),
                    style=edge_style(c),
                    persistence=float(pers) if isinstance(pers, (int, float)) else None,
                    sapt_kcal_mol=sapt_scalar,
                    ood=bool(c.get("ood", False)),
                    anchor_xy=None if anchor is None else anchor[0],
                    anchor_radius=None if anchor is None else anchor[1],
                )
            )
        drawn = len(edges) - edges_before
        if drawn == 0:
            continue
        discs.append(
            ResidueDisc(
                key=rkey,
                resname=str(res["resname"]),
                chain_id=str(res["chain_id"]),
                resseq=int(res["resseq"]),
                icode=str(res.get("icode", "")).strip(),
                x=float(center_xy[0] + hull_r * math.cos(theta)),
                y=float(center_xy[1] + hull_r * math.sin(theta)),
                radius=min(1.35, 0.72 + 0.10 * drawn),
                n_contacts=drawn,
                max_tier=best_tier,
                vdw_only=vdw_only,
                label=_residue_label(res),
            )
        )

    if discs:
        angles = _optimize_ring_order(discs, edges, atom_xy, hull_r, (float(center_xy[0]), float(center_xy[1])), seed=seed, restarts=restarts)
        for d, ang in zip(discs, angles, strict=True):
            d.x = float(center_xy[0] + hull_r * math.cos(ang))
            d.y = float(center_xy[1] + hull_r * math.sin(ang))
        _relax_positions(discs, edges, atom_xy, lig_coords_2d, center_xy, hull_r)

    disc_xy = {d.key: (d.x, d.y) for d in discs}
    crossings = _count_crossings(edges, atom_xy, disc_xy)
    dd, dl = _count_overlaps(discs, lig_coords_2d)

    all_x = [a.x for a in atoms_2d] + [d.x - d.radius for d in discs] + [d.x + d.radius for d in discs]
    all_y = [a.y for a in atoms_2d] + [d.y - d.radius for d in discs] + [d.y + d.radius for d in discs]
    if all_x and all_y:
        pad = 1.4
        bounds = (min(all_x) - pad, min(all_y) - pad, max(all_x) + pad, max(all_y) + pad)
    else:
        bounds = (-5.0, -5.0, 5.0, 5.0)

    return DiagramLayout(
        ligand_name=structure.ligand_name,
        source=structure.source,
        mode=mode,
        seed=seed,
        atoms=atoms_2d,
        bonds=bonds_2d,
        discs=discs,
        edges=edges,
        collapsed_weak_count=collapsed_weak,
        crossings=crossings,
        disc_disc_overlaps=dd,
        disc_ligand_overlaps=dl,
        collision_free=(dd == 0 and dl == 0),
        bounds=bounds,
        warnings=list(report.get("warnings", [])),
    )
