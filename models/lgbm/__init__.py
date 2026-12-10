"""LightGBM persistence head and contact feature extraction.

Distances are Angstrom, angles are degrees, SASA is Angstrom^2.
"""

from models.lgbm.features import (
    FEATURE_NAMES,
    GEOMETRIC_FEATURE_NAMES,
    extract_contact_features,
)
from models.lgbm.train import (
    PersistenceLGBMArtifacts,
    evaluate_persistence_models,
    feature_matrix,
    group_cv_auroc,
    shap_top_features,
    shuffle_geometric_features,
    train_persistence_lgbm,
)

__all__ = [
    "FEATURE_NAMES",
    "GEOMETRIC_FEATURE_NAMES",
    "PersistenceLGBMArtifacts",
    "evaluate_persistence_models",
    "extract_contact_features",
    "feature_matrix",
    "group_cv_auroc",
    "shap_top_features",
    "shuffle_geometric_features",
    "train_persistence_lgbm",
]
