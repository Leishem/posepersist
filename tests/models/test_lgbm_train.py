"""Tests for LightGBM persistence training/SHAP/ablation and energy training loop."""

from __future__ import annotations

import numpy as np
import torch
from models.energy.apnet_model import PairwiseSAPTEnergyModel
from models.energy.ensemble import SAPTEnergyEnsemble
from models.energy.train import DimerSample, check_radial_smoothness, evaluate_dimer_mae, train_energy_epoch
from models.lgbm.features import FEATURE_NAMES
from models.lgbm.train import (
    evaluate_persistence_models,
    group_cv_auroc,
    shap_top_features,
    train_persistence_lgbm,
)


def _synthetic_persistence_dataset(n: int = 240, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.2, size=(n, len(FEATURE_NAMES))).astype(np.float32)
    dist_idx = FEATURE_NAMES.index("distance_a")
    ang_idx = FEATURE_NAMES.index("angle_dha_deg")
    dist = rng.uniform(2.2, 5.5, size=n)
    angle = rng.uniform(80.0, 175.0, size=n)
    x[:, dist_idx] = dist
    x[:, ang_idx] = angle
    # Signal depends cleanly on short distance + good angle
    score = (3.8 - dist) * 1.4 + (angle - 120.0) * 0.04 + rng.normal(0.0, 0.25, size=n)
    y_occ = 1.0 / (1.0 + np.exp(-score))
    clusters = np.array([f"c{i % 8}" for i in range(n)])
    return x, y_occ, clusters


def test_lgbm_training_calibration_shap_and_geom_ablation() -> None:
    x, y_occ, clusters = _synthetic_persistence_dataset()
    x_tr, y_tr, c_tr = x[:160], y_occ[:160], clusters[:160]
    x_va, y_va = x[160:200], y_occ[160:200]
    x_te, y_te = x[200:], y_occ[200:]

    cv_auc = group_cv_auroc(x_tr, (y_tr >= 0.5).astype(int), c_tr, n_splits=4)
    assert cv_auc > 0.85

    art = train_persistence_lgbm(x_tr, y_tr, x_va, y_va, n_estimators=60)
    metrics = evaluate_persistence_models(art, x_te, y_te)
    assert float(metrics["lgbm_auroc"]) > 0.85  # type: ignore[arg-type]
    assert float(metrics["shuffled_geom_auroc"]) < float(metrics["lgbm_auroc"]) - 0.15  # type: ignore[operator]

    top = shap_top_features(art, x_te, top_k=5)
    top_names = {name for name, _ in top}
    assert "distance_a" in top_names or "angle_dha_deg" in top_names


def test_energy_training_ensemble_ood_and_radial_scan() -> None:
    torch.manual_seed(7)
    za = torch.tensor([8, 1, 1], dtype=torch.long)
    pa = torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], dtype=torch.float32)
    zb = torch.tensor([8, 1, 1], dtype=torch.long)
    pb = torch.tensor([[3.0, 0.0, 0.0], [3.96, 0.0, 0.0], [2.76, 0.93, 0.0]], dtype=torch.float32)
    sample = DimerSample(za, pa, zb, pb, 0.0, 0.0, torch.tensor([-6.0, 3.2, -1.1, -1.0]))

    model = PairwiseSAPTEnergyModel(hidden_dim=24, vec_dim=4, num_layers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    mae_before = evaluate_dimer_mae(model, [sample])["total_mae"]
    for _ in range(25):
        train_energy_epoch(model, [sample], opt)
    mae_after = evaluate_dimer_mae(model, [sample])["total_mae"]
    assert mae_after < mae_before

    scan = check_radial_smoothness(model, za, pa, zb, pb)
    assert scan["far_zero"] is True

    m2 = PairwiseSAPTEnergyModel(hidden_dim=24, vec_dim=4, num_layers=2)
    ens = SAPTEnergyEnsemble([model, m2], ood_std_kcal=0.1)
    pred = ens.predict(za, pa, zb, pb)
    assert "uncertainty_kcal_mol" in pred
    assert isinstance(pred["ood"], bool)
