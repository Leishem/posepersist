"""MD trajectory contact persistence labeling with symmetric partner equivalence.

Coordinates are Angstrom. Angles are degrees. Occupancies are dimensionless
fractions in [0.0, 1.0].

An occupancy is the fraction of scored frames on which a contact found in the
starting structure still satisfies the strict geometric gate. Frame 0 is the
starting structure itself, where every candidate passes by construction, so it
is the reference and is not scored. By default every later frame is scored, so
for MISATO's 100 stored frames the denominator is 99 and the label means
"persists over the stored window that follows the starting structure".

`equilibration_fraction` can discard an opening fraction of the trajectory, for
a sensitivity check. It defaults to 0.0, because discarding frames would make
the label describe a window that does not begin at the starting structure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from core.elements import vdw_sum
from core.structure import AtomRecord, Structure, TypedComplex
from rules.engine import load_presets
from scipy.spatial import cKDTree

from labels.symmetry import equivalent_protein_indices, ligand_symmetry_groups, min_symmetric_distance


@dataclass(frozen=True)
class ContactPersistenceLabel:
    """MD survival metrics for one candidate contact over post-equilibration frames."""

    contact_id: str
    contact_type: str
    strict_occupancy: float
    loose_occupancy: float
    first_half_occupancy: float
    second_half_occupancy: float
    persistent_binary: bool


@dataclass(frozen=True)
class TrajectoryPersistenceSummary:
    """Per-system persistence labels and pocket-exit diagnostics (RMSD in Angstrom)."""

    system_id: str
    n_frames: int
    equilibration_frames: int
    first_scored_frame: int
    n_scored_frames: int
    median_ligand_rmsd_a: float
    max_ligand_rmsd_a: float
    ligand_left_pocket: bool
    labels: list[ContactPersistenceLabel]


def _kabsch_align_coords(mobile: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(rot, mob_center, ref_center)` aligning `mobile` onto `reference` (Angstrom)."""
    mob_c = mobile.mean(axis=0)
    ref_c = reference.mean(axis=0)
    cov = (mobile - mob_c).T @ (reference - ref_c)
    u, _, vt = np.linalg.svd(cov)
    d = 1.0 if np.linalg.det(vt.T @ u.T) >= 0.0 else -1.0
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return rot, mob_c, ref_c


def ligand_rmsd_trajectory(typed: TypedComplex, coords_traj: np.ndarray) -> np.ndarray:
    """Compute ligand heavy-atom RMSD (Angstrom) to frame 0 after protein alignment.

    Alignment uses protein CA atoms, falling back to all protein heavy atoms
    when fewer than three CA atoms carry that name. Without alignment the value
    would include whole-system drift and rotation, not ligand displacement.
    """
    atoms = typed.structure.atoms
    lig_heavy = np.array([a.index for a in atoms if a.role == "ligand" and a.element.upper() != "H"], dtype=int)
    if len(lig_heavy) == 0:
        return np.zeros(len(coords_traj), dtype=float)
    ca_idx = np.array(
        [a.index for a in atoms if a.role == "protein" and a.name.strip().upper() == "CA"],
        dtype=int,
    )
    if len(ca_idx) < 3:
        # Fall back to protein heavy atoms rather than reporting an unaligned
        # RMSD, which would mix global drift into the ligand displacement and
        # silently make the pocket-exit flag meaningless.
        ca_idx = np.array(
            [a.index for a in atoms if a.role == "protein" and a.element.upper() != "H"],
            dtype=int,
        )
    ref_lig = coords_traj[0, lig_heavy]
    ref_ca = coords_traj[0, ca_idx] if len(ca_idx) >= 3 else None

    rmsds = np.zeros(len(coords_traj), dtype=float)
    for f in range(len(coords_traj)):
        cur_lig = coords_traj[f, lig_heavy]
        if ref_ca is not None:
            rot, mob_c, ref_c = _kabsch_align_coords(coords_traj[f, ca_idx], ref_ca)
            cur_lig = (cur_lig - mob_c) @ rot + ref_c
        diff = cur_lig - ref_lig
        rmsds[f] = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    return rmsds


def _angle_deg_vec(v1: np.ndarray, v2: np.ndarray) -> float:
    """Return angle in degrees between two 3D vectors."""
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 180.0
    cos_t = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
    return math.degrees(math.acos(cos_t))


def _ring_normal_3d(pts: np.ndarray) -> np.ndarray:
    """Unit SVD normal vector of a ring point cloud (Angstrom)."""
    centered = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return vt[-1]


def _hbond_passes_on_frame(
    frame_coords: np.ndarray,
    donor_heavy: int,
    hydrogens: list[int],
    acceptors: tuple[int, ...],
    acceptor_neighbors: dict[int, list[int]],
    by_idx: dict[int, AtomRecord],
    params: dict,
) -> bool:
    """Apply the full hydrogen-bond gate on one frame (Angstrom, degrees).

    This mirrors `rules.engine._best_hbond` so that a contact found at frame 0
    is judged later by the same criteria: H to acceptor distance, donor to
    acceptor distance, the D-H-A angle, and where a threshold exists the
    H-A-antecedent angle. Any hydrogen paired with any symmetry-equivalent
    acceptor may satisfy the gate.
    """
    ha_max = float(params.get("dist_ha_max", 2.5))
    da_max = float(params.get("dist_da_max", params.get("dist_max", 3.5)))
    dha_min = float(params.get("angle_dha_min", 130.0))
    haa_min = params.get("angle_haa_min")

    d_pos = frame_coords[donor_heavy]
    for h_idx in hydrogens:
        h_pos = frame_coords[h_idx]
        for a_idx in acceptors:
            a_pos = frame_coords[a_idx]
            if float(np.linalg.norm(h_pos - a_pos)) > ha_max:
                continue
            if float(np.linalg.norm(d_pos - a_pos)) > da_max:
                continue
            if _angle_deg_vec(d_pos - h_pos, a_pos - h_pos) < dha_min:
                continue
            if haa_min is not None:
                heavy = [
                    n
                    for n in acceptor_neighbors.get(a_idx, [])
                    if n in by_idx and by_idx[n].element.upper() != "H"
                ]
                if heavy:
                    best = max(
                        _angle_deg_vec(h_pos - a_pos, frame_coords[n] - a_pos) for n in heavy
                    )
                    if best < float(haa_min):
                        continue
            return True
    return False


def _split_hbond_roles(
    lig_indices: list[int],
    prot_indices: list[int],
    by_idx: dict[int, AtomRecord],
) -> tuple[int, list[int], bool] | None:
    """Find (donor heavy atom, its hydrogens, ligand_is_donor) for a D-H...A contact.

    `rules.engine` records the donor side as the heavy donor plus the chosen
    hydrogen, and the acceptor side as a single heavy atom, so the side holding a
    hydrogen is the donor side. No units.
    """
    for indices, ligand_is_donor in ((lig_indices, True), (prot_indices, False)):
        hydrogens = [i for i in indices if i in by_idx and by_idx[i].element.upper() == "H"]
        heavy = [i for i in indices if i in by_idx and by_idx[i].element.upper() != "H"]
        if hydrogens and heavy:
            return heavy[0], hydrogens, ligand_is_donor
    return None


def _frame_passes_strict(
    frame_coords: np.ndarray,
    ctype: str,
    lig_indices: list[int],
    prot_indices: list[int],
    lig_sym: tuple[int, ...],
    prot_sym: tuple[int, ...],
    by_idx: dict[int, AtomRecord],
    strict_cfg: dict,
    neighbors: dict[int, list[int]] | None = None,
) -> bool:
    """Evaluate whether a candidate contact satisfies the strict cutoff on one frame (Angstrom, degrees)."""
    params = strict_cfg.get(ctype, {})
    heavy_lig = [i for i in lig_indices if by_idx[i].element.upper() != "H"] or lig_indices
    heavy_prot = [i for i in prot_indices if by_idx[i].element.upper() != "H"] or prot_indices

    # Multi-atom ring contacts
    if ctype in {"pi_pi_parallel", "pi_pi_t_shaped", "amide_pi"} and len(heavy_lig) >= 3 and len(heavy_prot) >= 3:
        pts_l = frame_coords[heavy_lig]
        pts_p = frame_coords[heavy_prot]
        c_l = pts_l.mean(axis=0)
        c_p = pts_p.mean(axis=0)
        dist = float(np.linalg.norm(c_l - c_p))
        if dist > float(params.get("dist_max", 5.2)):
            return False
        n_l = _ring_normal_3d(pts_l)
        n_p = _ring_normal_3d(pts_p)
        ang = _angle_deg_vec(n_l, n_p)
        if ang > 90.0:
            ang = 180.0 - ang
        if ctype == "pi_pi_t_shaped":
            return ang >= float(params.get("angle_min", 75.0))
        return ang <= float(params.get("angle_max", 20.0))

    if ctype in {"pi_cation", "pi_anion", "pi_lone_pair", "pi_sulfur"}:
        # Either ligand is ring or protein is ring
        if len(heavy_lig) >= 3:
            c_ring = frame_coords[heavy_lig].mean(axis=0)
            c_other = frame_coords[list(prot_sym)].mean(axis=0)
            n_ring = _ring_normal_3d(frame_coords[heavy_lig])
        elif len(heavy_prot) >= 3:
            c_ring = frame_coords[heavy_prot].mean(axis=0)
            c_other = frame_coords[list(lig_sym)].mean(axis=0)
            n_ring = _ring_normal_3d(frame_coords[heavy_prot])
        else:
            return min_symmetric_distance(frame_coords, lig_sym, prot_sym) <= float(params.get("dist_max", 4.5))
        vec = c_other - c_ring
        dist = float(np.linalg.norm(vec))
        if dist > float(params.get("dist_max", 4.5)):
            return False
        if "angle_normal_max" in params:
            ang = _angle_deg_vec(vec, n_ring)
            if ang > 90.0:
                ang = 180.0 - ang
            return ang <= float(params["angle_normal_max"])
        return True

    if ctype in {"pi_alkyl", "pi_donor_hbond", "pi_sigma"}:
        if len(heavy_lig) >= 3:
            c_ring = frame_coords[heavy_lig].mean(axis=0)
            dists = np.linalg.norm(frame_coords[list(prot_sym)] - c_ring, axis=1)
        elif len(heavy_prot) >= 3:
            c_ring = frame_coords[heavy_prot].mean(axis=0)
            dists = np.linalg.norm(frame_coords[list(lig_sym)] - c_ring, axis=1)
        else:
            dists = np.array([min_symmetric_distance(frame_coords, lig_sym, prot_sym)])
        cutoff = float(params.get("dist_max", params.get("dist_h_centroid_max", 4.2)))
        return float(np.min(dists)) <= cutoff

    # Atom-pair distance contacts with symmetric equivalence
    d_min = min_symmetric_distance(frame_coords, lig_sym, prot_sym)
    if ctype == "vdw":
        el_l = by_idx[heavy_lig[0]].element
        el_p = by_idx[heavy_prot[0]].element
        return d_min <= vdw_sum(el_l, el_p) + float(params.get("margin_max", 0.0))
    if ctype == "bump":
        el_l = by_idx[heavy_lig[0]].element
        el_p = by_idx[heavy_prot[0]].element
        return (vdw_sum(el_l, el_p) - d_min) >= float(params.get("overlap_min", 0.6))
    if ctype in {"hbond", "ch_o"}:
        roles = _split_hbond_roles(lig_indices, prot_indices, by_idx)
        if roles is not None:
            donor_heavy, hydrogens, ligand_is_donor = roles
            acceptors = prot_sym if ligand_is_donor else lig_sym
            acceptors = tuple(i for i in acceptors if by_idx[i].element.upper() != "H") or acceptors
            return _hbond_passes_on_frame(
                frame_coords,
                donor_heavy,
                hydrogens,
                acceptors,
                neighbors or {},
                by_idx,
                params,
            )
        # No hydrogen was recorded for this contact, so only the heavy-atom
        # donor to acceptor distance can be checked.
    cutoff = float(params.get("dist_da_max", params.get("dist_max", 3.5)))
    return d_min <= cutoff


def label_trajectory_persistence(
    typed: TypedComplex,
    contacts: list[dict],
    coords_traj: np.ndarray,
    *,
    system_id: str = "system",
    equilibration_fraction: float = 0.0,
    loose_cutoff_a: float = 4.5,
    pocket_exit_rmsd_a: float = 4.0,
    persistent_threshold: float = 0.5,
) -> TrajectoryPersistenceSummary:
    """Compute strict and loose MD occupancy labels over the scored frames.

    `coords_traj` has shape `(n_frames, n_atoms, 3)` in Angstrom. Frame 0 is the
    reference and is never scored. With the default `equilibration_fraction` of
    0.0, frames 1 to `n_frames - 1` are scored, so the occupancy denominator is
    `n_frames - 1`. A non-zero `equilibration_fraction` discards that fraction of
    the opening frames instead, which is only for sensitivity checks.
    """
    n_frames = int(coords_traj.shape[0])
    if n_frames < 2:
        raise ValueError("trajectory must have at least 2 frames")
    eq_frames = max(1, min(n_frames - 1, int(round(equilibration_fraction * n_frames))))
    eval_indices = list(range(eq_frames, n_frames))
    mid = eq_frames + max(1, len(eval_indices) // 2)
    first_half = list(range(eq_frames, mid))
    second_half = list(range(mid, n_frames)) or first_half

    rmsds = ligand_rmsd_trajectory(typed, coords_traj)
    eval_rmsds = rmsds[eq_frames:]
    median_rmsd = float(np.median(eval_rmsds))
    max_rmsd = float(np.max(eval_rmsds))
    left_pocket = max_rmsd > pocket_exit_rmsd_a

    strict_cfg = load_presets()["strict"]
    by_idx = {a.index: a for a in typed.structure.atoms}
    neighbors = dict(getattr(typed, "neighbors", {}) or {})
    lig_sym_map = ligand_symmetry_groups(typed.structure)

    labels: list[ContactPersistenceLabel] = []
    for contact in contacts:
        ctype = str(contact.get("type", ""))
        lig_indices = [int(a["index"]) for a in contact.get("ligand_atoms", []) if int(a["index"]) in by_idx]
        prot_indices = [int(a["index"]) for a in contact.get("protein_atoms", []) if int(a["index"]) in by_idx]
        if not lig_indices or not prot_indices:
            continue

        heavy_lig = [i for i in lig_indices if by_idx[i].element.upper() != "H"] or lig_indices
        heavy_prot = [i for i in prot_indices if by_idx[i].element.upper() != "H"] or prot_indices

        lig_sym_set: set[int] = set()
        for idx in heavy_lig:
            lig_sym_set.update(lig_sym_map.get(idx, (idx,)))
        prot_sym_set: set[int] = set()
        for idx in heavy_prot:
            prot_sym_set.update(equivalent_protein_indices(typed.structure, idx))
        lig_sym = tuple(sorted(lig_sym_set))
        prot_sym = tuple(sorted(prot_sym_set))

        strict_hits = np.zeros(n_frames, dtype=bool)
        loose_hits = np.zeros(n_frames, dtype=bool)
        for f in eval_indices:
            frame = coords_traj[f]
            loose_hits[f] = min_symmetric_distance(frame, lig_sym, prot_sym) < loose_cutoff_a
            strict_hits[f] = _frame_passes_strict(
                frame,
                ctype,
                lig_indices,
                prot_indices,
                lig_sym,
                prot_sym,
                by_idx,
                strict_cfg,
                neighbors,
            )

        strict_occ = float(np.mean(strict_hits[eval_indices]))
        loose_occ = float(np.mean(loose_hits[eval_indices]))
        occ_h1 = float(np.mean(strict_hits[first_half]))
        occ_h2 = float(np.mean(strict_hits[second_half]))

        labels.append(
            ContactPersistenceLabel(
                contact_id=str(contact.get("contact_id", "")),
                contact_type=ctype,
                strict_occupancy=round(strict_occ, 4),
                loose_occupancy=round(loose_occ, 4),
                first_half_occupancy=round(occ_h1, 4),
                second_half_occupancy=round(occ_h2, 4),
                persistent_binary=(strict_occ >= persistent_threshold),
            )
        )

    return TrajectoryPersistenceSummary(
        system_id=system_id,
        n_frames=n_frames,
        equilibration_frames=eq_frames,
        first_scored_frame=eq_frames,
        n_scored_frames=len(eval_indices),
        median_ligand_rmsd_a=round(median_rmsd, 4),
        max_ligand_rmsd_a=round(max_rmsd, 4),
        ligand_left_pocket=left_pocket,
        labels=labels,
    )


def half_trajectory_pearson_r(labels: list[ContactPersistenceLabel]) -> float:
    """Return Pearson r between first-half and second-half occupancy (label noise ceiling)."""
    if len(labels) < 2:
        return float("nan")
    x = np.array([item.first_half_occupancy for item in labels], dtype=float)
    y = np.array([item.second_half_occupancy for item in labels], dtype=float)
    if float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def align_prepared_trajectory(
    prepared: Structure,
    raw_coords: np.ndarray,
    raw_atomic_numbers: np.ndarray | None = None,
    *,
    match_tol_a: float = 0.05,
) -> np.ndarray:
    """Align prepared Structure atoms onto raw MD frames (Angstrom).

    `prepare()` adds pocket hydrogens and drops distant waters, changing atom
    indices relative to raw `MD.hdf5` trajectories. Every kept heavy atom
    retains its frame-0 coordinate, so exact KDTree lookup maps each prepared
    heavy atom to its raw trajectory index. A prepared hydrogen is matched to the
    raw hydrogen at the same frame-0 position when one exists, which is the case
    for MISATO because it stores explicit hydrogens; only a hydrogen that
    `prepare()` added rides rigidly on its bonded heavy atom.
    """
    coords = np.asarray(raw_coords, dtype=np.float32)
    if coords.ndim != 3 or coords.shape[0] < 1:
        raise ValueError("raw_coords must have shape (n_frames, n_raw_atoms, 3)")
    n_frames, n_raw, _ = coords.shape
    frame0 = np.asarray(coords[0], dtype=float)

    if raw_atomic_numbers is not None:
        nums = np.asarray(raw_atomic_numbers)
        heavy_raw_idx = np.flatnonzero(nums != 1)
        hydrogen_raw_idx = np.flatnonzero(nums == 1)
    else:
        heavy_raw_idx = np.arange(n_raw, dtype=int)
        hydrogen_raw_idx = np.zeros(0, dtype=int)
    if len(heavy_raw_idx) == 0:
        raise ValueError("no heavy atoms found in raw trajectory")

    tree = cKDTree(frame0[heavy_raw_idx])
    out = np.zeros((n_frames, len(prepared.atoms), 3), dtype=np.float32)
    heavy_map: dict[int, int] = {}
    max_err = 0.0
    for atom in prepared.atoms:
        if atom.element.upper() == "H":
            continue
        dist, pos = tree.query(np.asarray(atom.coord, dtype=float), k=1)
        if not math.isfinite(float(dist)) or float(dist) > match_tol_a:
            raise ValueError(
                f"prepared heavy atom {atom.index} ({atom.resname} {atom.name}) "
                f"exceeded frame-0 alignment tolerance ({dist:.4f} > {match_tol_a} A)"
            )
        max_err = max(max_err, float(dist))
        raw_idx = int(heavy_raw_idx[int(pos)])
        heavy_map[atom.index] = raw_idx
        out[:, atom.index, :] = coords[:, raw_idx, :]

    # Hydrogens: MISATO stores explicit hydrogens for every frame, so prefer the
    # real hydrogen trajectory. Angular hydrogen-bond criteria are only
    # meaningful on real hydrogen motion; a hydrogen that rides rigidly on its
    # heavy atom cannot change the D-H-A angle at all.
    bonded_heavy: dict[int, int] = {}
    for bond in prepared.bonds:
        if bond.i in heavy_map and prepared.atoms[bond.j].element.upper() == "H":
            bonded_heavy.setdefault(bond.j, bond.i)
        elif bond.j in heavy_map and prepared.atoms[bond.i].element.upper() == "H":
            bonded_heavy.setdefault(bond.i, bond.j)

    h_tree = cKDTree(frame0[hydrogen_raw_idx]) if len(hydrogen_raw_idx) else None
    for atom in prepared.atoms:
        if atom.element.upper() != "H":
            continue
        matched = False
        if h_tree is not None:
            dist, pos = h_tree.query(np.asarray(atom.coord, dtype=float), k=1)
            if math.isfinite(float(dist)) and float(dist) <= match_tol_a:
                raw_idx = int(hydrogen_raw_idx[int(pos)])
                out[:, atom.index, :] = coords[:, raw_idx, :]
                matched = True
        if matched:
            continue
        # A hydrogen that `prepare()` added has no counterpart in the raw file,
        # so it has to ride on the heavy atom it is bonded to.
        anchor = bonded_heavy.get(atom.index)
        if anchor is not None:
            raw_anchor = heavy_map[anchor]
            delta = np.asarray(atom.coord, dtype=np.float32) - coords[0, raw_anchor, :]
            out[:, atom.index, :] = coords[:, raw_anchor, :] + delta[None, :]
        else:
            out[:, atom.index, :] = np.asarray(atom.coord, dtype=np.float32)[None, :]
    return out
