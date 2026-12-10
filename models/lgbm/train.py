"""LightGBM persistence training, distance-only baseline, isotonic calibration, and SHAP.

Distances are Angstrom, angles are degrees, occupancies are dimensionless in [0, 1].
Splits and group CV always use protein clusters, never random contact splits.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import shap
from bench.stats import compute_auprc, compute_auroc, expected_calibration_error
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from models.lgbm.features import FEATURE_NAMES, GEOMETRIC_FEATURE_NAMES


@dataclass
class PersistenceLGBMArtifacts:
    """Trained LightGBM classifier/regressor, distance baseline, and isotonic calibrator."""

    classifier: lgb.LGBMClassifier
    regressor: lgb.LGBMRegressor
    distance_baseline: LogisticRegression
    calibrator: IsotonicRegression
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def predict_calibrated(self, x: np.ndarray) -> np.ndarray:
        """Return calibrated persistence probability in [0, 1]."""
        raw = self.classifier.predict_proba(x)[:, 1]
        return np.clip(self.calibrator.predict(raw), 0.0, 1.0)

    def predict_baseline(self, x: np.ndarray) -> np.ndarray:
        """Return distance-only baseline persistence probability in [0, 1]."""
        dist_col = self.feature_names.index("distance_a")
        return self.distance_baseline.predict_proba(x[:, [dist_col]])[:, 1]


def feature_matrix(rows: list[dict[str, float]], names: tuple[str, ...] = FEATURE_NAMES) -> np.ndarray:
    """Convert feature dicts to float32 `(N, D)` matrix aligned with `FEATURE_NAMES`."""
    if not rows:
        return np.zeros((0, len(names)), dtype=np.float32)
    return np.array([[float(r[k]) for k in names] for r in rows], dtype=np.float32)


def shuffle_geometric_features(x: np.ndarray, *, seed: int = 7, names: tuple[str, ...] = FEATURE_NAMES) -> np.ndarray:
    """Shuffle geometric columns across rows for Phase 2 sanity ablation."""
    rng = np.random.default_rng(seed)
    out = x.copy()
    for col_name in GEOMETRIC_FEATURE_NAMES:
        idx = names.index(col_name)
        rng.shuffle(out[:, idx])
    return out


def group_cv_auroc(
    x: np.ndarray,
    y_bin: np.ndarray,
    clusters: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 7,
) -> float:
    """Run protein-cluster GroupKFold CV on training data and return OOF AUROC."""
    unique_clusters = np.unique(clusters)
    k = min(n_splits, len(unique_clusters))
    if k < 2:
        raise ValueError("need at least 2 protein clusters for group CV")
    splitter = GroupKFold(n_splits=k)
    oof = np.zeros(len(y_bin), dtype=float)
    for tr_idx, va_idx in splitter.split(x, y_bin, groups=clusters):
        clf = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            random_state=seed,
            verbose=-1,
        )
        clf.fit(x[tr_idx], y_bin[tr_idx])
        oof[va_idx] = clf.predict_proba(x[va_idx])[:, 1]
    return compute_auroc(y_bin, oof)


def train_persistence_lgbm(
    x_train: np.ndarray,
    y_occ_train: np.ndarray,
    x_val: np.ndarray,
    y_occ_val: np.ndarray,
    *,
    persistent_threshold: float = 0.5,
    seed: int = 7,
    n_estimators: int = 300,
    names: tuple[str, ...] = FEATURE_NAMES,
) -> PersistenceLGBMArtifacts:
    """Fit LightGBM classifier & regressor, distance baseline, and isotonic calibrator on val."""
    y_bin_train = (y_occ_train >= persistent_threshold).astype(int)
    y_bin_val = (y_occ_val >= persistent_threshold).astype(int)

    clf = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        random_state=seed,
        verbose=-1,
    )
    clf.fit(x_train, y_bin_train)

    reg = lgb.LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        random_state=seed,
        verbose=-1,
    )
    reg.fit(x_train, y_occ_train)

    dist_col = names.index("distance_a")
    baseline = LogisticRegression(random_state=seed)
    baseline.fit(x_train[:, [dist_col]], y_bin_train)

    val_raw = clf.predict_proba(x_val)[:, 1]
    cal = IsotonicRegression(out_of_bounds="clip")
    cal.fit(val_raw, y_bin_val)

    return PersistenceLGBMArtifacts(
        classifier=clf,
        regressor=reg,
        distance_baseline=baseline,
        calibrator=cal,
        feature_names=names,
    )


def evaluate_persistence_models(
    artifacts: PersistenceLGBMArtifacts,
    x_eval: np.ndarray,
    y_occ_eval: np.ndarray,
    *,
    persistent_threshold: float = 0.5,
    seed: int = 7,
) -> dict[str, object]:
    """Evaluate LightGBM, distance baseline, ECE, and geometry-shuffle sanity ablation."""
    y_bin = (y_occ_eval >= persistent_threshold).astype(int)
    p_lgbm = artifacts.predict_calibrated(x_eval)
    p_base = artifacts.predict_baseline(x_eval)
    x_shuf = shuffle_geometric_features(x_eval, seed=seed, names=artifacts.feature_names)
    p_shuf = artifacts.predict_calibrated(x_shuf)

    return {
        "lgbm_auroc": compute_auroc(y_bin, p_lgbm),
        "lgbm_auprc": compute_auprc(y_bin, p_lgbm),
        "lgbm_ece": expected_calibration_error(y_bin, p_lgbm),
        "baseline_auroc": compute_auroc(y_bin, p_base),
        "baseline_auprc": compute_auprc(y_bin, p_base),
        "shuffled_geom_auroc": compute_auroc(y_bin, p_shuf),
    }


def shap_top_features(
    artifacts: PersistenceLGBMArtifacts,
    x_sample: np.ndarray,
    *,
    top_k: int = 12,
) -> list[tuple[str, float]]:
    """Return top-k features by mean absolute SHAP value (dimensionless)."""
    explainer = shap.TreeExplainer(artifacts.classifier)
    values = explainer.shap_values(x_sample)
    arr = np.asarray(values[1] if isinstance(values, list) else values, dtype=float)
    if arr.ndim == 3:
        arr = arr[:, :, 1]
    mean_abs = np.mean(np.abs(arr), axis=0)
    order = np.argsort(-mean_abs)[:top_k]
    return [(artifacts.feature_names[int(i)], round(float(mean_abs[int(i)]), 5)) for i in order]
