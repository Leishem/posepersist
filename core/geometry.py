"""Vector geometry for contacts.

Distances are Angstrom. Angles and dihedrals are degrees.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

_EPS = 1e-12


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Return the Euclidean distance between two points, in Angstrom."""
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def pairwise_distances(points: np.ndarray) -> np.ndarray:
    """Return an (N, N) distance matrix in Angstrom."""
    coords = np.asarray(points, dtype=float)
    delta = coords[:, None, :] - coords[None, :, :]
    return np.linalg.norm(delta, axis=2)


def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return the angle at b formed by points a, b, c, in degrees (0 to 180)."""
    v1 = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    v2 = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < _EPS or n2 < _EPS:
        return float("nan")
    cos = float(np.dot(v1, v2) / (n1 * n2))
    cos = max(-1.0, min(1.0, cos))
    return float(np.degrees(np.arccos(cos)))


def angles_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Return angles at each row of b, in degrees. Inputs have shape (N, 3)."""
    v1 = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    v2 = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    denom = n1 * n2
    cos = np.ones(len(denom), dtype=float)
    ok = denom > _EPS
    cos[ok] = np.sum(v1[ok] * v2[ok], axis=1) / denom[ok]
    cos = np.clip(cos, -1.0, 1.0)
    out = np.degrees(np.arccos(cos))
    out[~ok] = np.nan
    return out


def dihedral_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    """Return the torsion a-b-c-d in degrees, range -180 to 180."""
    p = [np.asarray(x, dtype=float) for x in (a, b, c, d)]
    b0 = p[0] - p[1]
    b1 = p[2] - p[1]
    b2 = p[3] - p[2]
    n_b1 = float(np.linalg.norm(b1))
    if n_b1 < _EPS:
        return float("nan")
    b1u = b1 / n_b1
    v = b0 - np.dot(b0, b1u) * b1u
    w = b2 - np.dot(b2, b1u) * b1u
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1u, v), w))
    if abs(x) < _EPS and abs(y) < _EPS:
        return float("nan")
    return float(np.degrees(np.arctan2(y, x)))


def ring_centroid(coords: np.ndarray) -> np.ndarray:
    """Return the mean of ring atom coordinates, in Angstrom."""
    pts = np.asarray(coords, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 3:
        raise ValueError("ring coordinates must have shape (N, 3) with N >= 3")
    return pts.mean(axis=0)


def ring_normal(coords: np.ndarray) -> np.ndarray:
    """Return a unit normal from an SVD plane fit.

    The sign follows the right-hand rule of the first three atoms in the
    given order. The result is dimensionless. Input coordinates are Angstrom.
    """
    pts = np.asarray(coords, dtype=float)
    centroid = ring_centroid(pts)
    centered = pts - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1].copy()
    nrm = float(np.linalg.norm(normal))
    if nrm < _EPS:
        raise ValueError("ring atoms are degenerate")
    normal /= nrm
    ref = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    if float(np.dot(normal, ref)) < 0.0:
        normal = -normal
    return normal


def ring_ring_offset(centroid_a: np.ndarray, normal_b: np.ndarray, centroid_b: np.ndarray) -> float:
    """Return the in-plane offset of centroid_a from the axis of ring b, in Angstrom.

    This is the distance between centroid_b and the projection of centroid_a
    onto the plane of ring b.
    """
    c_a = np.asarray(centroid_a, dtype=float)
    c_b = np.asarray(centroid_b, dtype=float)
    n_b = np.asarray(normal_b, dtype=float)
    nrm = float(np.linalg.norm(n_b))
    if nrm < _EPS:
        return float("nan")
    n_b = n_b / nrm
    delta = c_a - c_b
    projected = delta - np.dot(delta, n_b) * n_b
    return float(np.linalg.norm(projected))


def ring_normal_angle(normal_a: np.ndarray, normal_b: np.ndarray) -> float:
    """Return the acute angle between two normals, in degrees (0 to 90)."""
    n1 = np.asarray(normal_a, dtype=float)
    n2 = np.asarray(normal_b, dtype=float)
    n1 = n1 / max(float(np.linalg.norm(n1)), _EPS)
    n2 = n2 / max(float(np.linalg.norm(n2)), _EPS)
    cos = abs(float(np.dot(n1, n2)))
    cos = max(0.0, min(1.0, cos))
    return float(np.degrees(np.arccos(cos)))


def plane_distance(point: np.ndarray, origin: np.ndarray, normal: np.ndarray) -> float:
    """Return the signed distance from a point to a plane, in Angstrom."""
    n = np.asarray(normal, dtype=float)
    n = n / max(float(np.linalg.norm(n)), _EPS)
    return float(np.dot(np.asarray(point, dtype=float) - np.asarray(origin, dtype=float), n))


def neighbor_pairs(
    query_coords: np.ndarray,
    target_coords: np.ndarray,
    cutoff: float = 7.0,
) -> list[tuple[int, int, float]]:
    """Return query/target index pairs within cutoff Angstrom, via cKDTree.

    Each tuple is (query_index, target_index, distance_angstrom), sorted by
    query index, target index, then distance.
    """
    if cutoff < 0.0:
        raise ValueError("cutoff must be >= 0 Angstrom")
    query = np.asarray(query_coords, dtype=float)
    target = np.asarray(target_coords, dtype=float)
    if len(query) == 0 or len(target) == 0:
        return []
    tree = cKDTree(target)
    raw = tree.query_ball_point(query, r=cutoff)
    pairs: list[tuple[int, int, float]] = []
    for i, hits in enumerate(raw):
        for j in hits:
            dist = distance(query[i], target[j])
            if dist <= cutoff + 1e-9:
                pairs.append((i, int(j), dist))
    pairs.sort(key=lambda item: (item[0], item[1], item[2]))
    return pairs
