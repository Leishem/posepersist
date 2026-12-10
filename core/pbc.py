"""Periodic image handling for MD trajectories that were written wrapped.

MISATO's MD.hdf5 stores no box vectors, yet its coordinates are wrapped into the
primary cell: a molecule that drifts across a face reappears on the opposite
side, so its centre of mass appears to jump by one box length.

What that does and does not affect, measured on MISATO rather than assumed:

A wrap in these files moves the whole solute together. Across 24 systems, 13 of
which showed a centre-of-mass jump above 8 Angstrom and one of 41 Angstrom, the
per-frame step in the minimum ligand to protein heavy-atom distance stayed at a
median of 0.35 Angstrom and a 90th percentile of 0.74 Angstrom, and no system
had a ligand split across a cell face. Contact labelling compares atoms inside
one frame, and a translation applied to every atom of a frame leaves those
distances unchanged, so the wrap does not corrupt the labels. Alignment-based
quantities are likewise unaffected, because the Kabsch fit absorbs a rigid
translation.

Unwrapping is therefore NOT applied to the labelling path. It is kept here as an
opt-in tool, because applying it blindly is harmful: the one system in that set
with a genuine ligand departure, 2YBK, has a real 28 Angstrom excursion that the
unwrap mistakes for a wrap and removes. Use `max_contact_distance_step` to find
the systems that merit attention, which are the ones with a real discontinuity.

The box is recovered from the wrap signature rather than assumed. A thermal
displacement of a whole molecule between two stored frames is small, while a
wrap displaces it by exactly one box vector, so per-axis displacement magnitudes
above a threshold cluster at the box length. The median of those large
magnitudes estimates the box edge along each axis, after which the usual minimum
image convention removes the jumps.

Units: all coordinates, box lengths, and thresholds are Angstrom.
"""

from __future__ import annotations

import numpy as np


def estimate_box_lengths(
    coords: np.ndarray,
    molecule_bounds: list[tuple[int, int]],
    *,
    jump_threshold_a: float = 8.0,
) -> np.ndarray:
    """Estimate the periodic box edge along each axis in Angstrom.

    coords has shape (n_frames, n_atoms, 3) in Angstrom. molecule_bounds holds
    (start, stop) atom index pairs, one per molecule. Returns a length-3 array;
    an axis with no detected wrap is returned as infinity, which disables the
    correction along that axis.

    A displacement above jump_threshold_a Angstrom between consecutive stored
    frames is treated as a wrap rather than as motion.
    """
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 3:
        raise ValueError("coords must have shape (n_frames, n_atoms, 3)")
    if coords.shape[0] < 2:
        return np.full(3, np.inf)

    deltas: list[np.ndarray] = []
    for start, stop in molecule_bounds:
        if stop <= start:
            continue
        com = coords[:, start:stop, :].mean(axis=1)
        deltas.append(np.diff(com, axis=0))
    if not deltas:
        return np.full(3, np.inf)
    disp = np.vstack(deltas)

    lengths = np.full(3, np.inf)
    for axis in range(3):
        mags = np.abs(disp[:, axis])
        large = mags[mags > jump_threshold_a]
        if large.size:
            lengths[axis] = float(np.median(large))
    return lengths


def unwrap_trajectory(
    coords: np.ndarray,
    molecule_bounds: list[tuple[int, int]],
    *,
    jump_threshold_a: float = 8.0,
    box_lengths_a: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Remove periodic image jumps, molecule by molecule, over time.

    coords has shape (n_frames, n_atoms, 3) in Angstrom and is not modified.
    Each molecule is kept continuous with its own previous frame, so molecules
    that start in one image at frame 0, as a crystal pose does, stay in that
    image for the whole trajectory.

    Returns the unwrapped coordinates in Angstrom and a diagnostics mapping with
    the estimated box edges in Angstrom, the number of corrections applied, and
    the largest single correction in Angstrom.
    """
    coords = np.asarray(coords, dtype=np.float32)
    if coords.ndim != 3:
        raise ValueError("coords must have shape (n_frames, n_atoms, 3)")
    n_frames = int(coords.shape[0])
    lengths = (
        estimate_box_lengths(coords, molecule_bounds, jump_threshold_a=jump_threshold_a)
        if box_lengths_a is None
        else np.asarray(box_lengths_a, dtype=float)
    )
    finite = np.isfinite(lengths) & (lengths > 1e-6)
    out = coords.copy()
    n_corrections = 0
    max_shift = 0.0
    if n_frames < 2 or not bool(np.any(finite)):
        return out, {
            "box_lengths_a": [float(v) for v in lengths],
            "corrections": 0,
            "max_shift_a": 0.0,
            "unwrapped": False,
        }

    safe = np.where(finite, lengths, np.inf)
    for start, stop in molecule_bounds:
        if stop <= start:
            continue
        com = coords[:, start:stop, :].mean(axis=1).astype(float)
        offset = np.zeros(3, dtype=float)
        prev = com[0]
        for frame in range(1, n_frames):
            delta = com[frame] + offset - prev
            steps = np.where(finite, np.round(delta / safe), 0.0)
            if np.any(steps != 0.0):
                offset = offset - steps * np.where(finite, lengths, 0.0)
                n_corrections += 1
                max_shift = max(max_shift, float(np.max(np.abs(steps * np.where(finite, lengths, 0.0)))))
            prev = com[frame] + offset
            if np.any(offset != 0.0):
                out[frame, start:stop, :] = coords[frame, start:stop, :] + offset.astype(np.float32)
    return out, {
        "box_lengths_a": [float(v) for v in lengths],
        "corrections": int(n_corrections),
        "max_shift_a": round(float(max_shift), 4),
        "unwrapped": bool(n_corrections > 0),
    }


def molecule_bounds_from_starts(starts: list[int], n_atoms: int) -> list[tuple[int, int]]:
    """Turn MISATO `molecules_begin_atom_index` into (start, stop) atom ranges.

    No units: these are atom indices.
    """
    clean = sorted({int(v) for v in starts if 0 <= int(v) < n_atoms})
    if not clean or clean[0] != 0:
        clean = [0, *[v for v in clean if v != 0]]
    edges = [*clean, n_atoms]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] > edges[i]]


def min_pair_distance_series(
    coords: np.ndarray,
    group_a: np.ndarray,
    group_b: np.ndarray,
) -> np.ndarray:
    """Minimum distance between two atom groups on every frame, in Angstrom.

    coords has shape (n_frames, n_atoms, 3) in Angstrom. group_a and group_b are
    atom index arrays, normally ligand and protein heavy atoms.
    """
    from scipy.spatial import cKDTree

    coords = np.asarray(coords, dtype=float)
    a = np.asarray(group_a, dtype=int)
    b = np.asarray(group_b, dtype=int)
    if a.size == 0 or b.size == 0:
        return np.full(coords.shape[0], np.inf)
    out = np.zeros(coords.shape[0], dtype=float)
    for frame in range(coords.shape[0]):
        tree = cKDTree(coords[frame, b])
        dist, _ = tree.query(coords[frame, a], k=1)
        out[frame] = float(np.min(dist))
    return out


def max_contact_distance_step(
    coords: np.ndarray,
    group_a: np.ndarray,
    group_b: np.ndarray,
) -> float:
    """Largest frame-to-frame change in the minimum group distance, in Angstrom.

    This is the quantity that matters for contact labelling. A whole-system wrap
    leaves it near thermal size, around 0.3 to 0.7 Angstrom for MISATO's stored
    frame spacing, so a large value marks either a real binding event or a
    genuine per-molecule image change, both of which deserve a look rather than
    a silent correction.
    """
    series = min_pair_distance_series(coords, group_a, group_b)
    if series.size < 2 or not np.all(np.isfinite(series)):
        return float("nan")
    return float(np.max(np.abs(np.diff(series))))
