"""Run Phase 0 on MISATO frame 0. Coordinates in the frames are Angstrom.

Failures are counted as typing, bond order, or missing atoms. Affinity fields
are not read.
"""

from __future__ import annotations

import json
import warnings
from multiprocessing import get_context
from pathlib import Path
from queue import Empty

import numpy as np

from data.paths import MISATO, ROOT


def failure_reason(message: str) -> str:
    """Classify one preparation error. The label is not a physical unit."""
    text = message.lower()
    if "bond" in text:
        return "bond order"
    if "missing" in text or "atom" in text or "not found" in text:
        return "missing atoms"
    return "typing"


def _prepare_one(
    key: str,
    elements: list[str],
    names: list[str],
    residues: list[str],
    starts: list[int],
    coordinates: np.ndarray,
) -> None:
    """Prepare one frame. Coordinates are Angstrom. Raises on a preparation error."""
    warnings.filterwarnings("ignore", category=UserWarning)
    from core.prep import prepare
    from core.structure import Structure

    from data.loaders import misato_atoms

    atoms = misato_atoms(elements, names, residues, starts, coordinates)
    ligand_name = next((atom.resname for atom in atoms if atom.role == "ligand"), "LIG")
    structure = Structure(atoms=atoms, bonds=[], ligand_name=ligand_name, source=f"misato:{key}")
    prepare(structure, use_propka=False)


def _worker(tasks, results) -> None:  # type: ignore[no-untyped-def]
    """Prepare systems until a stop marker. Coordinates in each task are Angstrom."""
    while True:
        job = tasks.get()
        if job is None:
            return
        key, elements, names, residues, starts, coordinates = job
        try:
            _prepare_one(key, elements, names, residues, starts, coordinates)
            results.put((key, ""))
        except Exception as exc:
            results.put((key, str(exc)[:400]))


def _payload(group: object, key: str) -> tuple:
    """Copy one frame out of an open group. Coordinates are Angstrom."""
    import h5py

    if not isinstance(group, h5py.Group):
        raise TypeError("MISATO group is required")
    coordinates = np.asarray(group["trajectory_coordinates"][0], dtype=float)
    number_name = "atoms_number" if "atoms_number" in group else "atoms_element"
    elements = [str(item) for item in np.asarray(group[number_name]).reshape(-1)]
    type_name = "atoms_type" if "atoms_type" in group else number_name
    names = [str(item) for item in np.asarray(group[type_name]).reshape(-1)]
    if "atoms_residue" in group:
        residues = [str(item) for item in np.asarray(group["atoms_residue"]).reshape(-1)]
    else:
        residues = ["UNK"] * len(elements)
    if "molecules_begin_atom_index" in group:
        starts = [int(item) for item in np.asarray(group["molecules_begin_atom_index"]).reshape(-1)]
    else:
        starts = [0]
    return key, elements, names, residues, starts, coordinates


def main() -> None:
    """Score every system in MD.hdf5 and write runs/phase1/qc_frame0.json.

    One system that does not finish within 45 seconds is recorded and skipped.
    """
    import h5py

    source = MISATO / "MD.hdf5"
    destination = ROOT / "runs" / "phase1" / "qc_frame0.json"
    checkpoint = destination.with_name("qc_frame0.partial.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    failures: list[dict[str, str]] = []
    passed = 0
    done = 0
    if checkpoint.is_file():
        previous = json.loads(checkpoint.read_text(encoding="utf-8"))
        passed = int(previous["passed"])
        failures = list(previous["failures"])
        done = int(previous["done"])
    context = get_context("spawn")
    tasks = context.Queue()
    results = context.Queue()
    worker = _start_worker(context, tasks, results)
    with h5py.File(source, "r") as handle:
        keys = [key for key in handle if isinstance(handle[key], h5py.Group)]
        for index, key in enumerate(keys):
            if index < done:
                continue
            tasks.put(_payload(handle[key], key))
            try:
                finished, message = results.get(timeout=45)
            except Empty:
                worker.terminate()
                worker.join(5)
                failures.append({"id": key, "reason": "typing", "message": "preparation exceeded 45 seconds"})
                worker = _start_worker(context, tasks, results)
            else:
                if message:
                    failures.append({"id": finished, "reason": failure_reason(message), "message": message})
                else:
                    passed += 1
            done = index + 1
            if done % 100 == 0:
                _write_checkpoint(checkpoint, done, passed, failures)
                print(passed, len(failures), flush=True)
    tasks.put(None)
    worker.join(10)
    if worker.is_alive():
        worker.terminate()
    total = passed + len(failures)
    report = {
        "total": total,
        "passed": passed,
        "fraction": round(passed / total, 4) if total else 0.0,
        "failures": failures,
    }
    destination.write_text(json.dumps(report), encoding="utf-8")
    if checkpoint.is_file():
        checkpoint.unlink()
    print(destination, report["fraction"], flush=True)


def _start_worker(context, tasks, results):  # type: ignore[no-untyped-def]
    """Start one preparation process. The process has no physical units."""
    worker = context.Process(target=_worker, args=(tasks, results))
    worker.start()
    return worker


def _write_checkpoint(path: Path, done: int, passed: int, failures: list[dict[str, str]]) -> None:
    """Save progress. Counts are systems, not physical units."""
    path.write_text(json.dumps({"done": done, "passed": passed, "failures": failures}), encoding="utf-8")


if __name__ == "__main__":
    main()
