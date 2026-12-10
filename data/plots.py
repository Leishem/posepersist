"""Plots and KS tests for Phase 1 split checks.

A KS p-value is dimensionless. Each value array uses one unit, named by the
caller: dalton for molecular weight, elementary charge, a ring count, or
kcal/mol for a SAPT component.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def ks_against_train(groups: dict[str, np.ndarray]) -> dict[str, float]:
    """Return two-sample KS p-values of each split against train.

    `groups` maps a split name to a 1-D array in one unit. The train entry
    is the reference and is not included in the result.
    """
    from scipy import stats

    if "train" not in groups:
        raise KeyError("train")
    train = np.asarray(groups["train"], dtype=float)
    pvalues: dict[str, float] = {}
    for name, values in groups.items():
        if name == "train":
            continue
        result = stats.ks_2samp(train, np.asarray(values, dtype=float))
        pvalues[name] = float(result.pvalue)
    return pvalues


def ks_details_against_train(groups: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Return two-sample KS statistic D and p-value of each split against train."""
    from scipy import stats

    if "train" not in groups:
        raise KeyError("train")
    train = np.asarray(groups["train"], dtype=float)
    details: dict[str, dict[str, float]] = {}
    for name, values in groups.items():
        if name == "train":
            continue
        result = stats.ks_2samp(train, np.asarray(values, dtype=float))
        details[name] = {"statistic": round(float(result.statistic), 5), "pvalue": float(result.pvalue)}
    return details


def write_split_histograms(groups: dict[str, np.ndarray], path: Path, xlabel: str) -> Path:
    """Write one histogram per split. `xlabel` names the quantity and its unit."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    names = [name for name in ("train", "val", "test") if name in groups]
    figure, axes = plt.subplots(len(names), 1, figsize=(6, 2.2 * len(names)), squeeze=False)
    for axis, name in zip(axes[:, 0], names, strict=True):
        axis.hist(np.asarray(groups[name], dtype=float), bins=30)
        axis.set_ylabel(name)
    axes[-1, 0].set_xlabel(xlabel)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return path
