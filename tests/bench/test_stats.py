"""Tests for Phase 2/4/6 statistics, ECE, cluster bootstrap, and Holm correction."""

from __future__ import annotations

import numpy as np
from bench.stats import (
    agreement_summary,
    cluster_bootstrap_ci,
    compute_auprc,
    compute_auroc,
    expected_calibration_error,
    holm_bonferroni,
    paired_cluster_bootstrap_test,
)


def test_auroc_auprc_and_ece() -> None:
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.7, 0.4, 0.1])
    assert abs(compute_auroc(y, s) - 1.0) < 1e-9
    assert abs(compute_auprc(y, s) - 1.0) < 1e-9
    ece = expected_calibration_error(np.array([1, 0, 1, 0]), np.array([0.5, 0.5, 0.5, 0.5]))
    assert ece < 1e-9


def test_cluster_bootstrap_and_holm() -> None:
    clusters = ["c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4", "c5", "c5", "c6", "c6", "c7", "c7", "c8", "c8"]
    y = np.array([1, 0] * 8)
    good = np.array([0.9, 0.1] * 8)
    weak = np.array([0.4, 0.6, 0.45, 0.55, 0.35, 0.65, 0.5, 0.5, 0.4, 0.6, 0.3, 0.7, 0.45, 0.55, 0.4, 0.6])

    ci = cluster_bootstrap_ci(clusters, y, good, compute_auroc, n_resamples=200, seed=7)
    assert ci["point"] == 1.0
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]

    comp = paired_cluster_bootstrap_test(clusters, y, good, weak, compute_auroc, n_resamples=200, seed=7)
    assert comp["diff"] > 0.5
    assert comp["p_value"] < 0.05

    adj = holm_bonferroni([0.005, 0.02, 0.04])
    assert abs(adj[0] - 0.015) < 1e-9
    assert abs(adj[1] - 0.04) < 1e-9
    assert abs(adj[2] - 0.04) < 1e-9


def test_b1_agreement_summary() -> None:
    contacts = [
        {"rule_type": "hbond", "tier": "strong", "preset_flags": {"ds_compat": True}},
        {"rule_type": "hbond", "tier": "negligible", "preset_flags": {"ds_compat": True}},
        {"rule_type": "hydrophobic", "tier": "repulsive", "preset_flags": {"ds_compat": True}},
    ]
    summary = agreement_summary(contacts)
    assert summary["hbond"]["ds_compat"] == 2
    assert summary["hbond"]["ml_negligible_or_repulsive"] == 1
    assert summary["hydrophobic"]["ml_negligible_or_repulsive"] == 1
