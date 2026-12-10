"""Offline Psi4 SAPT0 label generator with input-hash caching and process isolation.

Coordinates are Angstrom. Returned SAPT energies are kcal/mol (negative =
attractive). Psi4 runs in an isolated child process to avoid OpenMP/MKL
runtime clashes with PyTorch and VTK, using Windows-safe `NUL` output.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from labels.fragment import FragmentPair

HARTREE_TO_KCAL_MOL = 627.5094740631

_CHILD_RUNNER = """
import json, os, sys, psi4
payload = json.loads(sys.stdin.read())
psi4.core.set_output_file(payload["log_target"], False)
if "scratch_dir" in payload:
    psi4.core.IOManager.shared_object().set_default_path(payload["scratch_dir"])
psi4.set_memory(payload["memory"])
psi4.set_num_threads(int(payload["threads"]))
psi4.set_options({"basis": payload["basis"], "scf_type": "df", "freeze_core": "true"})
mol = psi4.geometry(payload["geometry"])
psi4.energy(f"sapt0/{payload['basis']}", molecule=mol)
conv = 627.5094740631
elst = float(psi4.variable("SAPT ELST ENERGY")) * conv
exch = float(psi4.variable("SAPT EXCH ENERGY")) * conv
ind = float(psi4.variable("SAPT IND ENERGY")) * conv
disp = float(psi4.variable("SAPT DISP ENERGY")) * conv
print(json.dumps({
    "psi4_version": str(getattr(psi4, "__version__", "unknown")),
    "sapt_elst": round(elst, 6),
    "sapt_exch": round(exch, 6),
    "sapt_ind": round(ind, 6),
    "sapt_disp": round(disp, 6),
    "sapt_all": round(elst + exch + ind + disp, 6),
}))
"""


def _psi4_version() -> str:
    """Return installed Psi4 version string without importing Psi4 C++ extensions."""
    for dist_name in ("psi4", "Psi4"):
        try:
            return importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "unknown"


def _geometry_block(pair: FragmentPair) -> str:
    """Build a Psi4 dimer geometry string in Angstrom with explicit monomer charges."""
    lines = [f"{pair.ligand.formal_charge} 1"]
    for el, (x, y, z) in zip(pair.ligand.elements, pair.ligand.coords, strict=True):
        lines.append(f"{el} {float(x):.6f} {float(y):.6f} {float(z):.6f}")
    lines.append("--")
    lines.append(f"{pair.protein.formal_charge} 1")
    for el, (x, y, z) in zip(pair.protein.elements, pair.protein.coords, strict=True):
        lines.append(f"{el} {float(x):.6f} {float(y):.6f} {float(z):.6f}")
    lines.append("units angstrom")
    lines.append("no_reorient")
    lines.append("no_com")
    return "\n".join(lines)


def sapt_cache_key(pair: FragmentPair, basis: str, psi4_version: str | None = None) -> str:
    """Return deterministic SHA256 cache key for geometry, basis, and Psi4 version."""
    ver = psi4_version if psi4_version is not None else _psi4_version()
    geom = _geometry_block(pair)
    payload = f"{ver}|{basis}|{pair.chemistry_hash}|{geom}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def run_sapt0(
    pair: FragmentPair,
    *,
    basis: str = "jun-cc-pvdz",
    cache_dir: str | Path = "runs/phase3/sapt_cache",
    memory: str = "4 GB",
    threads: int = 4,
    log_path: str | Path | None = None,
) -> dict[str, object]:
    """Compute SAPT0 components in kcal/mol for one H-capped FragmentPair, with disk cache."""
    psi4_ver = _psi4_version()
    key = sapt_cache_key(pair, basis, psi4_ver)
    cache_folder = Path(cache_dir)
    cache_file = cache_folder / f"{key}.json"
    if cache_file.is_file():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    out_target = str(log_path) if log_path is not None else "NUL"
    with tempfile.TemporaryDirectory(prefix="iaml_psi4_") as scratch_dir:
        payload = {
            "geometry": _geometry_block(pair),
            "basis": basis,
            "memory": memory,
            "threads": threads,
            "log_target": out_target,
            "scratch_dir": scratch_dir,
        }
        env = dict(os.environ)
        env["PSI_SCRATCH"] = scratch_dir
        completed = subprocess.run(
            [sys.executable, "-c", _CHILD_RUNNER],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            cwd=scratch_dir,
            env=env,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(f"Psi4 SAPT0 failed (exit {completed.returncode}): {completed.stderr.strip()}")
    parsed = json.loads(completed.stdout.strip().splitlines()[-1])

    record: dict[str, object] = {
        "cache_key": key,
        "chemistry_hash": pair.chemistry_hash,
        "basis": basis,
        "psi4_version": parsed["psi4_version"],
        "units": "kcal/mol",
        "sapt_elst": parsed["sapt_elst"],
        "sapt_exch": parsed["sapt_exch"],
        "sapt_ind": parsed["sapt_ind"],
        "sapt_disp": parsed["sapt_disp"],
        "sapt_all": parsed["sapt_all"],
    }
    cache_folder.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record
