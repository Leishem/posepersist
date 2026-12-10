"""Recover residue names, PDB atom names, and chemical typing for MISATO systems.

MISATO's MD.hdf5 stores per-atom integer codes rather than names. Decoding them
restores the information the rest of the pipeline relies on: residue identity for
symmetry equivalence, PDB atom names for backbone detection, and AMBER atom types
for aromaticity, formal charge, and halogen identity.

Segmentation of a run of atoms into residues is done here, not taken from MISATO.
Every atom of one residue shares the same `atoms_residue` code, so each maximal
run of equal codes holds one or more consecutive residues of the same type. The
run is partitioned by dynamic programming over the atom counts that the name
table admits for that residue, which pins each residue's first atom to a backbone
N and so makes the partition essentially unique.

Units: no physical quantities are produced by this module. Coordinates are not
touched. Charges returned by `formal_charge_for_type` are in units of e.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from core.misato_codes import (
    ATOM_TYPE_CODES,
    ELEMENT_TYPE_CODES,
    MAX_RESIDUE_ATOMS,
    PDB_ATOM_NAMES,
    RESIDUE_CODES,
)

# AMBER/GAFF atom types that sit in an aromatic ring. Uppercase types are
# ff14SB protein types, lowercase are GAFF ligand types.
AROMATIC_TYPES: frozenset[str] = frozenset({
    "CA", "C*", "CB", "CC", "CN", "CR", "CW", "NA", "NB",
    "ca", "cc", "cd", "cp", "cq", "nb", "nc", "nd", "na", "cz",
})

# Types carrying a formal charge in the AMBER protein force field, in units of e.
# N2 is the arginine guanidinium nitrogen set, N3 an sp3 ammonium nitrogen
# (lysine side chain or a free N terminus), O2 a carboxylate oxygen.
FORMAL_CHARGE_TYPES: dict[str, float] = {
    "N2": 0.5, "N3": 1.0, "O2": -0.5, "n4": 1.0, "no": 0.0,
}

HALOGEN_ELEMENTS: frozenset[str] = frozenset({"F", "CL", "BR", "I"})

# Single-bond covalent radii in Angstrom (Cordero et al., Dalton Trans. 2008),
# used to decide ligand connectivity. MISATO ships no bond table.
COVALENT_RADII_A: dict[str, float] = {
    "H": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "P": 1.07,
    "S": 1.05,
    "CL": 1.02,
    "BR": 1.20,
    "I": 1.39,
}

# Largest number of bonds an element may accept while connectivity is built.
# Dimensionless counts.
MAX_BONDS: dict[str, int] = {
    "H": 1,
    "C": 4,
    "N": 4,
    "O": 2,
    "F": 1,
    "P": 5,
    "S": 6,
    "CL": 1,
    "BR": 1,
    "I": 1,
}

# Protein residues whose side chain carries a net formal charge at pH 7.
CHARGED_RESIDUES: dict[str, float] = {
    "ASP": -1.0, "GLU": -1.0, "LYS": 1.0, "ARG": 1.0,
}

_TYPE_TO_ELEMENT: dict[str, str] = {}
for _el, _codes in ELEMENT_TYPE_CODES.items():
    for _c in _codes:
        _name = ATOM_TYPE_CODES.get(_c)
        if _name is not None:
            _TYPE_TO_ELEMENT[_name] = _el


@dataclass(frozen=True)
class NamedAtoms:
    """Decoded per-atom identity for one MISATO system.

    resnames: residue name per atom, e.g. ASP or MOL.
    atom_names: PDB atom name per atom, e.g. OD1. Empty string when unresolved.
    residue_ids: zero-based residue serial per atom, counted over the system.
    amber_types: AMBER or GAFF atom type per atom, e.g. O2 or ca.
    elements: element symbol per atom, upper case.
    resolved: True when every protein atom received a name from the table.
    """

    resnames: list[str]
    atom_names: list[str]
    residue_ids: list[int]
    amber_types: list[str]
    elements: list[str]
    resolved: bool
    unresolved_atoms: int


def type_name(code: int) -> str:
    """AMBER atom type for an `atoms_type` code, or an empty string if unknown."""
    return ATOM_TYPE_CODES.get(int(code), "")


def element_for_type(code: int) -> str:
    """Element symbol for an `atoms_type` code, or an empty string if unknown."""
    return _TYPE_TO_ELEMENT.get(type_name(code), "")


def is_aromatic_type(code: int) -> bool:
    """True when the atom type belongs to an aromatic ring."""
    return type_name(code) in AROMATIC_TYPES


def is_halogen_type(code: int) -> bool:
    """True when the atom type is F, Cl, Br, or I."""
    return element_for_type(code) in HALOGEN_ELEMENTS


def formal_charge_for_type(code: int) -> float:
    """Formal charge in units of e for an atom type, 0.0 when uncharged."""
    return FORMAL_CHARGE_TYPES.get(type_name(code), 0.0)


def _segment_run(resname: str, types: list[str]) -> list[int] | None:
    """Partition one run of same-residue atoms into per-residue atom counts.

    types holds the AMBER type of each atom in the run, in file order. Returns the
    atom count of each residue in the run, or None when no partition matches the
    name table. Longer segments are tried first, so a chain-terminal residue,
    which carries extra atoms, is preferred over splitting it into two.
    """
    n = len(types)
    limit = MAX_RESIDUE_ATOMS.get(resname)
    if not limit:
        return None

    def fits(start: int, length: int) -> bool:
        for i in range(length):
            if (resname, i, types[start + i]) not in PDB_ATOM_NAMES:
                return False
        return True

    # best[j] is the segment length ending at j that leads to a full partition.
    reachable: list[bool] = [False] * (n + 1)
    choice: list[int] = [0] * (n + 1)
    reachable[0] = True
    for j in range(1, n + 1):
        for k in range(min(limit, j), 0, -1):
            if reachable[j - k] and fits(j - k, k):
                reachable[j] = True
                choice[j] = k
                break
    if not reachable[n]:
        return None
    out: list[int] = []
    j = n
    while j > 0:
        k = choice[j]
        out.append(k)
        j -= k
    out.reverse()
    return out


def decode_atoms(
    residue_codes: Sequence[int] | np.ndarray,
    type_codes: Sequence[int] | np.ndarray,
    ligand_start: int,
) -> NamedAtoms:
    """Decode MISATO per-atom integer codes into names and types.

    residue_codes: `atoms_residue` values, one per atom.
    type_codes: `atoms_type` values, one per atom.
    ligand_start: index of the first ligand atom, from the last entry of
        `molecules_begin_atom_index`. Atoms at or after it are the ligand.

    No coordinates are read, so no units are involved.
    """
    res = [int(v) for v in residue_codes]
    typ = [int(v) for v in type_codes]
    n = len(res)
    if len(typ) != n:
        raise ValueError(f"residue_codes has {n} entries, type_codes has {len(typ)}")
    if not 0 <= ligand_start <= n:
        raise ValueError(f"ligand_start {ligand_start} outside 0..{n}")

    resnames = [""] * n
    atom_names = [""] * n
    residue_ids = [-1] * n
    amber = [type_name(c) for c in typ]
    elements = [element_for_type(c) for c in typ]
    unresolved = 0
    next_res_id = 0

    # Protein part: segment each maximal run of equal residue code.
    pos = 0
    while pos < ligand_start:
        code = res[pos]
        end = pos
        while end < ligand_start and res[end] == code:
            end += 1
        rn = RESIDUE_CODES.get(code, "")
        counts = _segment_run(rn, amber[pos:end]) if rn else None
        if counts is None:
            for i in range(pos, end):
                resnames[i] = rn or "UNK"
                atom_names[i] = ""
                residue_ids[i] = next_res_id
                unresolved += 1
            next_res_id += 1
        else:
            start = pos
            for length in counts:
                for i in range(length):
                    idx = start + i
                    resnames[idx] = rn
                    atom_names[idx] = PDB_ATOM_NAMES[(rn, i, amber[idx])]
                    residue_ids[idx] = next_res_id
                start += length
                next_res_id += 1
        pos = end

    # Ligand part: one residue, names built from the element plus a running index.
    counters: dict[str, int] = {}
    for i in range(ligand_start, n):
        rn = RESIDUE_CODES.get(res[i], "MOL") or "MOL"
        resnames[i] = rn
        el = elements[i] or "X"
        counters[el] = counters.get(el, 0) + 1
        atom_names[i] = f"{el}{counters[el]}"
        residue_ids[i] = next_res_id
    if ligand_start < n:
        next_res_id += 1

    return NamedAtoms(
        resnames=resnames,
        atom_names=atom_names,
        residue_ids=residue_ids,
        amber_types=amber,
        elements=elements,
        resolved=unresolved == 0,
        unresolved_atoms=unresolved,
    )


def misato_bonds(
    coords: np.ndarray,
    elements: list[str],
    type_codes: list[int] | None = None,
    *,
    tolerance_a: float = 0.40,
) -> list[tuple[int, int, float]]:
    """Bond list for MISATO atoms, from covalent radii and AMBER atom types.

    coords has shape (n_atoms, 3) in Angstrom. elements holds the element symbol
    per atom. type_codes, when given, holds the `atoms_type` code per atom and
    is used to mark aromatic bonds. Pass the whole system, protein included:
    MISATO ships no bond table for any part of it.

    Hydrogens must be included when they are present. They are bonded to their
    parent at about 1.0 Angstrom, which is shorter than any heavy-heavy bond, so
    the shortest-first order below consumes a hydrogen's single valence before
    any longer contact can claim it. A close hydrogen bond therefore cannot be
    mistaken for a covalent one.

    Two atoms are bonded when their separation is at most the sum of their
    covalent radii plus tolerance_a Angstrom. Candidate pairs are accepted
    shortest first and only while both atoms still have a free valence, so the
    result cannot exceed a plausible valence and therefore always sanitizes.

    Returns (i, j, order) triples with indices into the supplied arrays. An order
    of 1.5 marks a bond between two aromatic ring atoms, 1.0 everything else.
    Bond order is dimensionless, not an energy.

    This replaces a combinatorial bond-order search. MISATO supplies force-field
    atom types, so hybridisation and aromaticity are known rather than guessed,
    and the cost is linear in the number of atoms instead of exponential.
    """
    from scipy.spatial import cKDTree

    pos = np.asarray(coords, dtype=float)
    n = len(elements)
    if n < 2 or pos.shape[0] != n:
        return []
    syms = [str(e).upper() for e in elements]
    radii = np.array([COVALENT_RADII_A.get(sym, 0.77) for sym in syms], dtype=float)
    max_radius = float(radii.max())

    tree = cKDTree(pos)
    pairs = tree.query_pairs(r=2.0 * max_radius + tolerance_a, output_type="ndarray")
    if len(pairs) == 0:
        return []
    d = np.linalg.norm(pos[pairs[:, 0]] - pos[pairs[:, 1]], axis=1)
    limit = radii[pairs[:, 0]] + radii[pairs[:, 1]] + tolerance_a
    keep = d <= limit
    pairs, d = pairs[keep], d[keep]
    order_by_distance = np.argsort(d)

    budget = [MAX_BONDS.get(sym, 4) for sym in syms]
    bonds: list[tuple[int, int, float]] = []
    for position in order_by_distance:
        i, j = int(pairs[position, 0]), int(pairs[position, 1])
        if budget[i] <= 0 or budget[j] <= 0:
            continue
        budget[i] -= 1
        budget[j] -= 1
        bonds.append((i, j, 1.0))

    if not type_codes:
        return bonds
    aromatic = {
        index
        for index, code in enumerate(type_codes)
        if index < n and is_aromatic_type(int(code))
    }
    if not aromatic:
        return bonds
    return [
        (i, j, 1.5 if (i in aromatic and j in aromatic) else order)
        for i, j, order in bonds
    ]


def misato_ligand_charges(
    elements: list[str],
    type_codes: list[int],
    bonds: list[tuple[int, int, float]],
) -> dict[int, int]:
    """Formal charges for a MISATO ligand, in units of e, keyed by local index.

    GAFF distinguishes the sp2 oxygen of a carboxylate or phosphate, type `o`,
    from a hydroxyl oxygen, type `oh`, so a charged group can be recognised from
    the atom types and the bond graph without guessing. Only groups that are
    charged at neutral pH are assigned:

    a carbon of type `c` carrying exactly two `o` oxygens is a carboxylate,
    phosphorus with two or more `o` oxygens is a phosphate, sulfur with three or
    more is a sulfonate, and nitrogen of type `n4` is a quaternary ammonium.

    The charge is placed on one oxygen of the group, which is what
    `core.typing._charge_centers` needs to form an anionic centre. Returning no
    entry for an atom means it is neutral.
    """
    n = len(elements)
    types = [type_name(int(c)) if index < len(type_codes) else "" for index, c in enumerate(type_codes)]
    neighbours: dict[int, list[int]] = {i: [] for i in range(n)}
    for i, j, _order in bonds:
        if 0 <= i < n and 0 <= j < n:
            neighbours[i].append(j)
            neighbours[j].append(i)

    charges: dict[int, int] = {}
    for index in range(n):
        if types[index] == "n4":
            charges[index] = 1
    for index in range(n):
        centre = types[index]
        oxygens = [j for j in neighbours[index] if types[j] == "o"]
        if centre == "c" and len(oxygens) == 2:
            charges[oxygens[0]] = -1
        elif centre in {"p5", "py"} and len(oxygens) >= 2:
            charges[oxygens[0]] = -1
        elif centre in {"s6", "s4"} and len(oxygens) >= 3:
            charges[oxygens[0]] = -1
    return charges
