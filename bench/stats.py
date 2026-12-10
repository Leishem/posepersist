"""Evaluation metrics, calibration ECE, protein-cluster bootstrap CIs, and Holm correction.

All metrics are dimensionless unless stated otherwise.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC AUC using exact rank statistics. Dimensionless in [0, 1]."""
    y = np.asarray(y_true, dtype=int).ravel()
    s = np.asarray(y_score, dtype=float).ravel()
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty_like(sorted_s, dtype=float)
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_rank
        i = j
    pos_ranks = np.sum(ranks[y[order] == 1])
    return float((pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute average precision (area under precision-recall curve). Dimensionless."""
    y = np.asarray(y_true, dtype=int).ravel()
    s = np.asarray(y_score, dtype=float).ravel()
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    precision = tp / np.maximum(tp + fp, 1)
    return float(np.sum(precision[y_sorted == 1]) / n_pos)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, *, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability bins. Dimensionless."""
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    if len(y) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(y[mask]))
        conf = float(np.mean(p[mask]))
        ece += (float(np.sum(mask)) / len(y)) * abs(acc - conf)
    return float(ece)


def cluster_bootstrap_ci(
    clusters: list[str] | np.ndarray,
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_resamples: int = 1000,
    seed: int = 7,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute protein-cluster bootstrap point estimate and CI (dimensionless).

    Sampling unit is the protein cluster, never individual contacts.
    """
    cluster_arr = np.asarray(clusters)
    y = np.asarray(y_true)
    s = np.asarray(y_score)
    unique_clusters = np.unique(cluster_arr)
    by_cluster = {c: np.where(cluster_arr == c)[0] for c in unique_clusters}

    point = float(metric_fn(y, s))
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n_resamples):
        drawn = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
        idx = np.concatenate([by_cluster[c] for c in drawn])
        val = float(metric_fn(y[idx], s[idx]))
        if not np.isnan(val):
            vals.append(val)
    if not vals:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan")}
    arr = np.asarray(vals, dtype=float)
    return {
        "point": point,
        "ci_low": float(np.quantile(arr, alpha / 2.0)),
        "ci_high": float(np.quantile(arr, 1.0 - alpha / 2.0)),
    }


def paired_cluster_bootstrap_test(
    clusters: list[str] | np.ndarray,
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_resamples: int = 1000,
    seed: int = 7,
) -> dict[str, float]:
    """Two-sided paired cluster-bootstrap comparison of `metric(a) - metric(b)`."""
    cluster_arr = np.asarray(clusters)
    y = np.asarray(y_true)
    a = np.asarray(score_a)
    b = np.asarray(score_b)
    unique_clusters = np.unique(cluster_arr)
    by_cluster = {c: np.where(cluster_arr == c)[0] for c in unique_clusters}

    diff_obs = float(metric_fn(y, a) - metric_fn(y, b))
    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    for _ in range(n_resamples):
        drawn = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
        idx = np.concatenate([by_cluster[c] for c in drawn])
        va = float(metric_fn(y[idx], a[idx]))
        vb = float(metric_fn(y[idx], b[idx]))
        if not (np.isnan(va) or np.isnan(vb)):
            diffs.append(va - vb)
    if not diffs:
        return {"diff": diff_obs, "ci_low": float("nan"), "ci_high": float("nan"), "p_value": 1.0}
    arr = np.asarray(diffs, dtype=float)
    p_le = float((np.sum(arr < 0.0) + 0.5 * np.sum(arr == 0.0)) / len(arr))
    p_ge = float((np.sum(arr > 0.0) + 0.5 * np.sum(arr == 0.0)) / len(arr))
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    # A bootstrap of n resamples cannot resolve a p-value below 1/n, so report
    # that floor instead of an exact zero, and say what the floor was.
    resolution = 1.0 / float(len(arr))
    return {
        "diff": diff_obs,
        "ci_low": float(np.quantile(arr, 0.025)),
        "ci_high": float(np.quantile(arr, 0.975)),
        "p_value": p_val,
        "p_value_is_below_resolution": bool(p_val < resolution),
        "p_value_resolution": resolution,
        "n_resamples_used": int(len(arr)),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Adjust p-values with the Holm-Bonferroni step-down procedure. Dimensionless."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, pval) in enumerate(indexed):
        scaled = min(1.0, float(pval) * (m - rank))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def agreement_summary(scored_contacts: list[dict]) -> dict[str, dict[str, int]]:
    """Summarize Phase 6 B1 counts: ds_compat vs ML negligible/repulsive by rule type."""
    by_type: dict[str, dict[str, int]] = {}
    for c in scored_contacts:
        flags = c.get("preset_flags", {})
        if not flags.get("ds_compat"):
            continue
        rtype = str(c.get("rule_type", c.get("type", "unknown")))
        bucket = by_type.setdefault(rtype, {"ds_compat": 0, "ml_strong_moderate": 0, "ml_weak": 0, "ml_negligible_or_repulsive": 0})
        bucket["ds_compat"] += 1
        tier = str(c.get("tier", ""))
        if tier in {"strong", "moderate"}:
            bucket["ml_strong_moderate"] += 1
        elif tier == "weak":
            bucket["ml_weak"] += 1
        else:
            bucket["ml_negligible_or_repulsive"] += 1
    return by_type
