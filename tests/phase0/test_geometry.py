"""Exact geometry checks. Distances are Angstrom and angles are degrees."""

import numpy as np
from core.geometry import (
    angle_deg,
    dihedral_deg,
    distance,
    neighbor_pairs,
    ring_centroid,
    ring_normal,
    ring_normal_angle,
    ring_ring_offset,
)


def test_right_angle_is_90_degrees() -> None:
    value = angle_deg(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    assert abs(value - 90.0) < 0.01


def test_distance_is_5_angstrom() -> None:
    assert abs(distance(np.array([0.0, 0.0, 0.0]), np.array([3.0, 4.0, 0.0])) - 5.0) < 1e-9


def test_dihedral_is_90_degrees() -> None:
    value = dihedral_deg(
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 1.0, 1.0]),
    )
    assert abs(abs(value) - 90.0) < 0.01


def test_ring_centroid_and_normal() -> None:
    coords = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ]
    )
    centroid = ring_centroid(coords)
    normal = ring_normal(coords)
    assert np.allclose(centroid, np.zeros(3), atol=1e-6)
    assert np.allclose(normal, np.array([0.0, 0.0, 1.0]), atol=1e-6)


def test_ring_offset_and_plane_angle() -> None:
    normal = np.array([0.0, 0.0, 1.0])
    offset = ring_ring_offset(np.array([1.5, 0.0, 3.8]), normal, np.zeros(3))
    assert abs(offset - 1.5) < 1e-6
    assert abs(ring_normal_angle(normal, np.array([0.0, 1.0, 0.0])) - 90.0) < 0.01


def test_neighbor_pairs_within_7_angstrom() -> None:
    query = np.array([[0.0, 0.0, 0.0]])
    target = np.array([[6.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
    pairs = neighbor_pairs(query, target, 7.0)
    assert pairs == [(0, 0, 6.0)] or (len(pairs) == 1 and pairs[0][1] == 0)
