"""Symmetric atom-partner equivalence for MD persistence labeling.

Distances are Angstrom. Symmetric swaps (carboxylate O1/O2, Arg NH1/NH2,
Phe/Tyr ring flips, Asn/Gln/His flips, and topological ligand symmetry) are
grouped so a flip is not counted as a broken contact.
"""

from __future__ import annotations

import numpy as np
from core.structure import AtomRecord, Structure
from rdkit import Chem

# Mapping: resname -> tuple of equivalent atom-name sets
PROTEIN_SYMMETRY_GROUPS: dict[str, tuple[frozenset[str], ...]] = {
    "ASP": (frozenset({"OD1", "OD2"}),),
    "GLU": (frozenset({"OE1", "OE2"}),),
    "ARG": (frozenset({"NH1", "NH2"}),),
    "PHE": (frozenset({"CD1", "CD2"}), frozenset({"CE1", "CE2"})),
    "TYR": (frozenset({"CD1", "CD2"}), frozenset({"CE1", "CE2"})),
    "ASN": (frozenset({"OD1", "ND2"}),),
    "GLN": (frozenset({"OE1", "NE2"}),),
    "HIS": (frozenset({"ND1", "CD2"}), frozenset({"CE1", "NE2"})),
    "HID": (frozenset({"ND1", "CD2"}), frozenset({"CE1", "NE2"})),
    "HIE": (frozenset({"ND1", "CD2"}), frozenset({"CE1", "NE2"})),
    "HIP": (frozenset({"ND1", "CD2"}), frozenset({"CE1", "NE2"})),
}


def equivalent_protein_indices(structure: Structure, atom_index: int) -> tuple[int, ...]:
    """Return sorted atom indices in the same residue symmetric to `atom_index`.

    No physical units. Falls back to `(atom_index,)` when no symmetry group
    applies.
    """
    by_idx: dict[int, AtomRecord] = {a.index: a for a in structure.atoms}
    target = by_idx.get(atom_index)
    if target is None:
        return (atom_index,)
    groups = PROTEIN_SYMMETRY_GROUPS.get(target.resname.upper())
    if not groups:
        return (atom_index,)
    target_name = target.name.strip().upper()
    matching_names: frozenset[str] | None = None
    for group in groups:
        if target_name in group:
            matching_names = group
            break
    if matching_names is None:
        return (atom_index,)
    rkey = target.residue_key()
    members = sorted(
        a.index
        for a in structure.atoms
        if a.residue_key() == rkey and a.name.strip().upper() in matching_names
    )
    return tuple(members) if members else (atom_index,)


def ligand_symmetry_groups(structure: Structure) -> dict[int, tuple[int, ...]]:
    """Return topological symmetry groups for ligand heavy atoms using RDKit canonical ranks.

    Returns `{struct_atom_index: tuple_of_equivalent_struct_indices}`. No units.
    """
    lig_heavy = [a for a in structure.atoms if a.role == "ligand" and a.element.upper() != "H"]
    if not lig_heavy:
        return {}
    idx_map = {a.index: i for i, a in enumerate(lig_heavy)}
    rw = Chem.RWMol()
    for a in lig_heavy:
        try:
            atom = Chem.Atom(a.element.capitalize())
        except Exception:
            atom = Chem.Atom(6)
        atom.SetFormalCharge(int(a.formal_charge))
        rw.AddAtom(atom)
    seen: set[tuple[int, int]] = set()
    for b in structure.bonds:
        if b.i in idx_map and b.j in idx_map:
            u, v = idx_map[b.i], idx_map[b.j]
            if u == v:
                continue
            pair = (min(u, v), max(u, v))
            if pair in seen:
                continue
            seen.add(pair)
            order = float(b.order)
            btype = (
                Chem.BondType.AROMATIC
                if abs(order - 1.5) < 0.2
                else Chem.BondType.DOUBLE
                if 1.8 <= order < 2.5
                else Chem.BondType.TRIPLE
                if order >= 2.5
                else Chem.BondType.SINGLE
            )
            rw.AddBond(u, v, btype)
    mol = rw.GetMol()

    # Without a usable bond graph, CanonicalRankAtoms degenerates to grouping by
    # element, which would treat every ligand oxygen as interchangeable and
    # inflate occupancy. Require a connected-graph minimum before trusting it,
    # and treat a failed sanitization as no symmetry rather than as ranks on a
    # half-built molecule: SanitizeMol with catchErrors=True returns a non-zero
    # code instead of raising, so the code has to be inspected.
    identity = {a.index: (a.index,) for a in lig_heavy}
    if len(lig_heavy) > 1 and len(seen) < len(lig_heavy) - 1:
        return identity
    try:
        problem = Chem.SanitizeMol(mol, catchErrors=True)
        if int(problem) != 0:
            return identity
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    except Exception:
        return identity

    by_rank: dict[int, list[int]] = {}
    for a, rank in zip(lig_heavy, ranks, strict=True):
        by_rank.setdefault(int(rank), []).append(a.index)
    element_by_index = {a.index: a.element.upper() for a in lig_heavy}
    result: dict[int, tuple[int, ...]] = {}
    for indices in by_rank.values():
        tup = tuple(sorted(indices))
        # A genuine topological class is one element only. Mixed elements mean
        # the ranks were not computed on a sanitized molecule.
        if len({element_by_index[i] for i in tup}) > 1:
            for idx in tup:
                result[idx] = (idx,)
            continue
        for idx in tup:
            result[idx] = tup
    return result


def min_symmetric_distance(
    frame_coords: np.ndarray,
    ligand_indices: tuple[int, ...] | list[int],
    protein_indices: tuple[int, ...] | list[int],
) -> float:
    """Return minimum pairwise distance (Angstrom) across symmetric atom equivalents.

    `frame_coords` has shape `(N_atoms, 3)` in Angstrom.
    """
    if not ligand_indices or not protein_indices:
        return float("inf")
    lig = frame_coords[np.asarray(ligand_indices, dtype=int)]
    prot = frame_coords[np.asarray(protein_indices, dtype=int)]
    diffs = lig[:, None, :] - prot[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    return float(np.min(dists))
