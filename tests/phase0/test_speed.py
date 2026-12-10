"""Speed of detection, excluding PROPKA. The limit is one second per complex."""

import time

import numpy as np
from core.structure import AtomRecord, Structure
from core.typing import type_structure
from rules.engine import detect


def _atom(index: int, coord: np.ndarray, role: str, element: str = "C") -> AtomRecord:
    """One carbon. The coordinate is Angstrom."""
    return AtomRecord(
        index=index,
        serial=index + 1,
        name="C",
        element=element,
        resname="LIG" if role == "ligand" else "ALA",
        chain_id="L" if role == "ligand" else "A",
        resseq=1 if role == "ligand" else 1 + index,
        icode="",
        coord=coord,
        occupancy=1.0,
        bfactor=0.0,
        altloc="",
        formal_charge=0,
        role=role,
    )


def test_detect_is_under_one_second() -> None:
    rng = np.random.default_rng(7)
    atoms = []
    for index in range(1500):
        atoms.append(_atom(index, rng.normal(scale=8.0, size=3), "protein"))
    for index in range(1500, 1530):
        atoms.append(_atom(index, rng.normal(scale=2.0, size=3), "ligand", "C"))
    structure = Structure(atoms=atoms, bonds=[], ligand_name="LIG", source="speed")
    typed = type_structure(structure)
    start = time.perf_counter()
    detect(typed, "candidates")
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, elapsed
