"""Reload 100 items through the loader and compare the arrays.

The sample is fixed by seed 0. Coordinates are Angstrom. SAPT values are
kcal/mol. The comparison is exact, including sign.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from data.loaders import _csv_name, get_dimer, get_trajectory
from data.paths import DES5M, DES370K, MISATO, ROOT


def _sample_geom_ids(archive: Path, dataset: str, count: int, rng: np.random.Generator) -> list[str]:
    """Reservoir-sample geometry ids. The ids are labels, not physical units."""
    chosen: list[str] = []
    seen = 0
    with zipfile.ZipFile(archive) as handle:
        with handle.open(_csv_name(handle, dataset)) as raw:
            for chunk in pd.read_csv(raw, usecols=["geom_id"], chunksize=200_000):
                for geom_id in chunk["geom_id"].astype(str):
                    seen += 1
                    if len(chosen) < count:
                        chosen.append(geom_id)
                        continue
                    index = int(rng.integers(0, seen))
                    if index < count:
                        chosen[index] = geom_id
    return chosen


def _same(left: object, right: object) -> bool:
    """Return whether two loaded values are identical. Arrays compare elementwise."""
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return isinstance(left, np.ndarray) and isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    return left == right


def _check_record(load, identifier: str) -> str:  # type: ignore[no-untyped-def]
    """Load one item twice. Return an empty string when the arrays match."""
    first = load()
    second = load()
    if _same(first, second):
        return ""
    return identifier


def main() -> None:
    """Check 80 MISATO frames and 20 DES geometries. Write runs/phase1/roundtrip.json."""
    rng = np.random.default_rng(0)
    misato_ids = []
    for name in ("train_MD.txt", "val_MD.txt", "test_MD.txt"):
        misato_ids.extend(line.strip().upper() for line in (MISATO / name).read_text(encoding="utf-8").splitlines() if line.strip())
    picked = [misato_ids[int(index)] for index in rng.choice(len(misato_ids), size=80, replace=False)]
    failures: list[str] = []
    for pdb_id in picked:
        message = _check_record(lambda pdb_id=pdb_id: get_trajectory(f"misato:{pdb_id}", frame=0), f"misato:{pdb_id}")
        if message:
            failures.append(message)
    dimer_ids = _sample_geom_ids(DES370K / "DES370K.zip", "des370k", 10, rng)
    dimer_ids += _sample_geom_ids(DES5M / "DESS5M.zip", "des5m", 10, rng)
    datasets = ["des370k"] * 10 + ["des5m"] * 10
    for dimer_id, dataset in zip(dimer_ids, datasets, strict=True):
        message = _check_record(lambda dimer_id=dimer_id, dataset=dataset: get_dimer(dimer_id, dataset=dataset), f"{dataset}:{dimer_id}")
        if message:
            failures.append(message)
    report = {"checked": 100, "failures": failures, "match": not failures}
    destination = ROOT / "runs" / "phase1" / "roundtrip.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report), encoding="utf-8")
    print(destination, report["match"], flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} items changed on reload")


if __name__ == "__main__":
    main()
