"""Structure I/O, preparation, atom typing, and geometry. No machine learning."""

try:
    from rdkit import RDLogger

    getattr(RDLogger, "DisableLog")("rdApp.*")
except Exception:
    pass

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
from core.structure import AtomRecord, Structure, TypedComplex

__all__ = [
    "AtomRecord",
    "Structure",
    "TypedComplex",
    "angle_deg",
    "dihedral_deg",
    "distance",
    "neighbor_pairs",
    "ring_centroid",
    "ring_normal",
    "ring_normal_angle",
    "ring_ring_offset",
]
