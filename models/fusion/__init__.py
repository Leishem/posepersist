"""Phase 4 contact fusion, solvent damping, and scored-report schema validation.

Energies are kcal/mol (negative = attractive).
"""

from models.fusion.fuse import (
    ContactPrediction,
    FusionConfig,
    fit_damping_and_tier_edges,
    fuse_contact,
    fuse_report,
    load_fusion_config,
    validate_scored_report,
)
from models.fusion.score_complex import MLScorer

__all__ = [
    "ContactPrediction",
    "FusionConfig",
    "MLScorer",
    "fit_damping_and_tier_edges",
    "fuse_contact",
    "fuse_report",
    "load_fusion_config",
    "validate_scored_report",
]
