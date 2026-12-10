"""Add hydrogens, assign pH 7.4 charges, and keep pocket waters.

Coordinates are Angstrom. Formal charge is in elementary units.
PROPKA is optional and cached. The slow step is excluded from the speed gate.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial import cKDTree

from core.elements import (
    CHARGE_CENTER_ATOMS,
    CHARGED_AT_PH74,
    METALS,
    RESIDUE_FORMAL_CHARGE,
)
from core.geometry import distance
from core.structure import AtomRecord, BondRecord, Structure

_WATER_KEEP_A = 5.0
_POCKET_H_A = 10.0
_FRAGMENT_LIBRARY = None
_NAME_LIBRARY = None


def load_hydride_libraries() -> None:
    """Read the hydride fragment tables once. No physical units."""
    global _FRAGMENT_LIBRARY, _NAME_LIBRARY
    if _FRAGMENT_LIBRARY is not None and _NAME_LIBRARY is not None:
        return
    import hydride

    _FRAGMENT_LIBRARY = hydride.FragmentLibrary.standard_library()
    _NAME_LIBRARY = hydride.AtomNameLibrary.standard_library()
_PH74_STATES = {
    "ASP": "ASP",
    "GLU": "GLU",
    "LYS": "LYS",
    "ARG": "ARG",
    "HIS": "HIE",
}


def prepare(
    structure: Structure,
    *,
    ph: float = 7.4,
    use_propka: bool = True,
    cache_dir: str | Path | None = None,
) -> tuple[Structure, dict]:
    """Prepare a complex for contact detection.

    `ph` is the pH used for protonation. Coordinates stay in Angstrom.
    Hydrogens are added with hydride when that library can type the residue,
    and with RDKit otherwise. Only hydrogens are relaxed.
    """
    log: dict[str, Any] = {
        "ph": ph,
        "atoms_added": [],
        "states_chosen": [],
        "waters_kept": [],
        "waters_removed": 0,
        "warnings": list(structure.warnings),
        "hydrogen_method": [],
        "propka": {"used": False},
    }
    _connect_polymer(structure, log)
    if use_propka:
        _run_propka(structure, ph, cache_dir, log)
    _apply_standard_charges(structure, ph, log)
    before = len(structure.atoms)
    _add_hydrogens(structure, log)
    _bond_existing_hydrogens(structure)
    _drop_carbonyl_hydrogens(structure)
    removed = _drop_overlapping_hydrogens(structure, 1.5)
    if removed:
        log["warnings"].append(f"removed {removed} hydrogens that overlapped a nonbonded heavy atom within 1.5 Angstrom")
    added = len(structure.atoms) - before
    log["atoms_added"].append({"element": "H", "count": added})
    _filter_waters(structure, log)
    _compact(structure)
    structure.metadata["prep_log"] = log
    return structure, log


def write_prep_log(log: dict, path: str | Path) -> None:
    """Write prep_log.json. Distances recorded in the log are Angstrom."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(log, indent=2), encoding="utf-8")


def nonbonded_h_clashes(structure: Structure, cutoff: float = 1.5) -> list[tuple[int, int, float]]:
    """Return nonbonded hydrogen-heavy pairs closer than cutoff Angstrom."""
    bonded = {(bond.i, bond.j) for bond in structure.bonds}
    bonded |= {(bond.j, bond.i) for bond in structure.bonds}
    clashes = []
    hydrogens = [atom for atom in structure.atoms if atom.element == "H"]
    heavies = [atom for atom in structure.atoms if atom.element != "H"]
    for hydrogen in hydrogens:
        for heavy in heavies:
            if (hydrogen.index, heavy.index) in bonded:
                continue
            dist = distance(hydrogen.coord, heavy.coord)
            if dist < cutoff:
                clashes.append((hydrogen.index, heavy.index, dist))
    return clashes


def _apply_standard_charges(structure: Structure, ph: float, log: dict) -> None:
    """Set formal charges from the residue names chosen for this pH.

    PROPKA, when it ran, has already renamed residues and logged them.
    Coordinates are unchanged. Charge is in elementary units.
    """
    if abs(ph - 7.4) > 1e-6:
        log["warnings"].append(f"standard charges assume pH 7.4; requested pH is {ph}")
    seen: set[tuple] = set()
    already = {(row["chain_id"], row["resseq"], row.get("icode", "")) for row in log["states_chosen"]}
    for atom in structure.atoms:
        if atom.role != "protein":
            continue
        atom.formal_charge = 0
        key = atom.residue_key()
        logged = (atom.chain_id, atom.resseq, atom.icode.strip()) in already
        if not logged and atom.resname in _PH74_STATES and key not in seen:
            state = _PH74_STATES[atom.resname]
            seen.add(key)
            log["states_chosen"].append(
                {
                    "chain_id": atom.chain_id,
                    "resseq": atom.resseq,
                    "icode": atom.icode.strip(),
                    "resname": atom.resname,
                    "state": state,
                    "source": "standard_pH_7.4",
                    "charged": atom.resname in CHARGED_AT_PH74,
                }
            )
        if atom.resname in RESIDUE_FORMAL_CHARGE and atom.name.strip() in CHARGE_CENTER_ATOMS.get(atom.resname, ()):
            charge = RESIDUE_FORMAL_CHARGE[atom.resname]
            if atom.resname in {"LYS", "ARG", "HIP"} and atom.name.strip() in {"NZ", "CZ"}:
                atom.formal_charge = charge
            elif atom.resname == "HIP":
                atom.formal_charge = 1


def _connect_polymer(structure: Structure, log: dict) -> None:
    """Assign standard-residue bonds with RDKit templates. Bond order is dimensionless.

    Only the ligand pocket is bonded. Contacts are not decided on the rest of the chain.
    """
    protein = _pocket_protein(structure, _POCKET_H_A)
    if len(protein) < 2:
        return
    block = _pdb_block(protein)
    mol = Chem.MolFromPDBBlock(block, removeHs=False, sanitize=True)
    if mol is None:
        log["warnings"].append("RDKit could not bond the protein; side-chain bonds may be missing")
        return
    index_of = {(atom.chain_id, atom.resseq, atom.icode.strip(), atom.name.strip()): atom.index for atom in protein}
    existing = {(min(bond.i, bond.j), max(bond.i, bond.j)) for bond in structure.bonds}
    info_ok = 0
    for bond in mol.GetBonds():
        left = _pdb_key(mol.GetAtomWithIdx(bond.GetBeginAtomIdx()))
        right = _pdb_key(mol.GetAtomWithIdx(bond.GetEndAtomIdx()))
        if left is None or right is None:
            continue
        i = index_of.get(left)
        j = index_of.get(right)
        if i is None or j is None:
            continue
        info_ok += 1
        key = (min(i, j), max(i, j))
        if key not in existing:
            structure.bonds.append(BondRecord(i, j, float(bond.GetBondTypeAsDouble())))
            existing.add(key)
    if info_ok == 0:
        log["warnings"].append("protein bond assignment matched no atoms")


def _pdb_key(atom: Chem.Atom) -> tuple[str, int, str, str] | None:
    """Return the PDB identity of an RDKit atom. No physical units."""
    info = atom.GetPDBResidueInfo()
    if info is None:
        return None
    return (info.GetChainId().strip(), int(info.GetResidueNumber()), info.GetInsertionCode().strip(), info.GetName().strip())


def _already_protonated(structure: Structure, threshold: float = 0.5) -> bool:
    """Whether the protein already carries its hydrogens. A dimensionless ratio.

    An MD snapshot such as a MISATO frame arrives with every hydrogen present.
    Re-protonating it adds hydrogens that the force field never placed: an
    aromatic carbon that already carries its single hydrogen is given a second
    and a third, which is both chemically impossible and enough to turn a
    carbon into a false hydrogen-bond donor.

    The test is the ratio of protein hydrogens to protein heavy atoms. A fully
    protonated protein sits near 1.0 and an unprotonated crystal structure at
    0.0, so any threshold between the two separates them; 0.5 is the midpoint.
    """
    heavy = 0
    hydrogens = 0
    for atom in structure.atoms:
        if atom.role != "protein":
            continue
        if atom.element.upper() == "H":
            hydrogens += 1
        else:
            heavy += 1
    if heavy == 0:
        return False
    return hydrogens / heavy >= threshold


def _add_hydrogens(structure: Structure, log: dict) -> None:
    """Add hydrogens and relax only those atoms. Coordinates are Angstrom."""
    if _already_protonated(structure):
        log["hydrogen_method"].append("already protonated, none added")
        return
    added = _try_hydride(structure, log)
    if added:
        log["hydrogen_method"].append("hydride")
    else:
        count = _add_h_rdkit(structure, log)
        log["hydrogen_method"].append(f"rdkit:{count}")


def _try_hydride(structure: Structure, log: dict) -> bool:
    """Add pocket protein hydrogens with hydride. New coordinates are Angstrom.

    Only residues within 10 Angstrom of a ligand heavy atom are protonated.
    Contacts are decided inside that shell, so the rest of the chain is left as-is.
    """
    try:
        import biotite.structure as struc
        import hydride
    except Exception as exc:
        log["warnings"].append(f"hydride unavailable ({exc}); using RDKit hydrogens")
        return False
    protein = [atom for atom in structure.atoms if atom.role in {"protein", "water"} and atom.element != "H"]
    if not protein:
        return False
    array = struc.AtomArray(len(protein))
    array.coord = np.vstack([atom.coord for atom in protein])
    array.set_annotation("atom_name", np.array([atom.name.strip() for atom in protein], dtype="U6"))
    array.set_annotation("res_name", np.array([atom.resname for atom in protein], dtype="U6"))
    array.set_annotation("element", np.array([atom.element.upper() for atom in protein], dtype="U2"))
    array.set_annotation("chain_id", np.array([atom.chain_id or "A" for atom in protein], dtype="U4"))
    array.set_annotation("res_id", np.array([atom.resseq for atom in protein], dtype=int))
    try:
        array.bonds = _biotite_bonds(array, protein, structure)
        array.set_annotation("charge", np.array([atom.formal_charge for atom in protein], dtype=int))
        mask = _pocket_hydrogen_mask(structure, protein)
        if not bool(mask.any()):
            _add_h_rdkit(structure, log, roles={"ligand"})
            return True
        load_hydride_libraries()
        added, original_mask = hydride.add_hydrogen(
            array,
            mask=mask,
            fragment_library=_FRAGMENT_LIBRARY,
            name_library=_NAME_LIBRARY,
        )
        relaxed = hydride.relax_hydrogen(added, iterations=100)
        added.coord = np.asarray(relaxed, dtype=float)
        result = added
        hydrogen_parent = _hydride_hydrogen_parents(result, original_mask)
    except Exception as exc:
        log["warnings"].append(f"hydride failed ({exc}); using RDKit hydrogens")
        return False
    elements = [str(item).strip().upper() for item in result.element]
    coords = np.asarray(result.coord, dtype=float)
    names = [str(item).strip() for item in result.atom_name]
    resnames = [str(item).strip() for item in result.res_name]
    chains = [str(item).strip() for item in result.chain_id]
    resids = [int(item) for item in result.res_id]
    existing = {
        (atom.chain_id, atom.resseq, atom.name.strip())
        for atom in structure.atoms
    }
    next_serial = max((atom.serial for atom in structure.atoms), default=0) + 1
    for index, element in enumerate(elements):
        if element != "H":
            continue
        name = names[index] or "H"
        key = (chains[index], resids[index], name)
        if key in existing:
            continue
        parent_local = hydrogen_parent.get(index)
        parent: AtomRecord | None
        if parent_local is not None and 0 <= parent_local < len(protein):
            parent = protein[parent_local]
        else:
            parent = _nearest_heavy(coords[index], protein)
        structure.atoms.append(
            AtomRecord(
                index=len(structure.atoms),
                serial=next_serial,
                name=name[:4],
                element="H",
                resname=resnames[index],
                chain_id=chains[index],
                resseq=resids[index],
                icode=parent.icode if parent else "",
                coord=coords[index],
                occupancy=1.0,
                bfactor=0.0,
                altloc="",
                formal_charge=0,
                role=parent.role if parent else "protein",
            )
        )
        if parent is not None:
            structure.bonds.append(BondRecord(parent.index, len(structure.atoms) - 1, 1.0))
        next_serial += 1
        existing.add(key)
    _add_h_rdkit(structure, log, roles={"ligand"})
    return True


def _distances_to_ligand(structure: Structure, atoms: list[AtomRecord]) -> np.ndarray | None:
    """Return each atom's distance to the nearest ligand heavy atom, in Angstrom.

    None means the complex has no ligand, so every atom is in range.
    """
    ligand = [atom.coord for atom in structure.atoms if atom.role == "ligand" and atom.element != "H"]
    if not ligand or not atoms:
        return None
    return cKDTree(np.vstack(ligand)).query(np.vstack([atom.coord for atom in atoms]))[0]


def _pocket_protein(structure: Structure, radius: float) -> list[AtomRecord]:
    """Return pocket heavy atoms plus the flanking residues. `radius` is Angstrom.

    A residue is inside the pocket when any heavy atom is within `radius` of the
    ligand. The previous and next residue on that chain are included so the
    peptide bond at the edge still exists. With no ligand, the whole chain is returned.
    """
    protein = [atom for atom in structure.atoms if atom.role == "protein" and atom.element != "H"]
    distances = _distances_to_ligand(structure, protein)
    if distances is None:
        return protein
    near: set[tuple[str, int, str]] = set()
    for atom, dist in zip(protein, distances, strict=True):
        if float(dist) <= radius:
            near.add((atom.chain_id, atom.resseq, atom.icode.strip()))
    expanded = set(near)
    for chain_id, resseq, icode in near:
        expanded.add((chain_id, resseq - 1, icode))
        expanded.add((chain_id, resseq + 1, icode))
    return [atom for atom in protein if (atom.chain_id, atom.resseq, atom.icode.strip()) in expanded]


def _pocket_hydrogen_mask(structure: Structure, protein: list[AtomRecord]) -> np.ndarray:
    """Mark heavy atoms that should receive hydrogens. The cutoff is Angstrom.

    Waters are included. A protein residue is included when any of its heavy
    atoms is within 10 Angstrom of a ligand heavy atom. With no ligand, every
    heavy atom is included.
    """
    mask = np.zeros(len(protein), dtype=bool)
    distances = _distances_to_ligand(structure, protein)
    if distances is None:
        return np.ones(len(protein), dtype=bool)
    near: set[tuple] = set()
    for index, atom in enumerate(protein):
        if atom.role == "water":
            mask[index] = True
            continue
        if float(distances[index]) <= _POCKET_H_A:
            near.add(atom.residue_key())
    for index, atom in enumerate(protein):
        if atom.residue_key() in near:
            mask[index] = True
    return mask


def _biotite_bonds(array: Any, protein: list[AtomRecord], structure: Structure) -> Any:
    """Build a biotite bond list. Bond order is not an energy."""
    import biotite.structure as struc

    local = {atom.index: index for index, atom in enumerate(protein)}
    rows = []
    for bond in structure.bonds:
        if bond.i in local and bond.j in local:
            rows.append([local[bond.i], local[bond.j], int(struc.BondType.SINGLE)])
    if not rows:
        return struc.BondList(array.array_length())
    return struc.BondList(array.array_length(), np.array(rows, dtype=np.uint32))


def _hydride_hydrogen_parents(array: Any, original_mask: np.ndarray) -> dict[int, int]:
    """Map each new hydrogen array index to a protein-list parent index.

    The returned index selects the input heavy-atom list. It is not a distance.
    """
    parents: dict[int, int] = {}
    bonds = getattr(array, "bonds", None)
    if bonds is None:
        return parents
    original = np.asarray(original_mask, dtype=bool)
    protein_index_of = {int(position): protein_index for protein_index, position in enumerate(np.flatnonzero(original))}
    table = np.asarray(bonds.as_array())
    for left, right, _bond_type in table:
        i = int(left)
        j = int(right)
        i_original = i in protein_index_of
        j_original = j in protein_index_of
        if i_original == j_original:
            continue
        if i_original:
            parents[j] = protein_index_of[i]
        else:
            parents[i] = protein_index_of[j]
    return parents


def _bond_existing_hydrogens(structure: Structure) -> None:
    """Attach a hydrogen that already sits on its parent. Distance cutoff is Angstrom.

    Crystal structures sometimes include hydrogens without a bond record.
    A pair closer than 1.4 Angstrom inside one residue is that missing bond.
    """
    bonded: set[int] = set()
    for bond in structure.bonds:
        bonded.add(bond.i)
        bonded.add(bond.j)
    heavies: dict[tuple, list[AtomRecord]] = {}
    all_heavies = [atom for atom in structure.atoms if atom.element != "H" and atom.element not in METALS]
    for atom in all_heavies:
        heavies.setdefault(atom.residue_key(), []).append(atom)
    for atom in list(structure.atoms):
        if atom.element != "H" or atom.index in bonded:
            continue
        candidates = heavies.get(atom.residue_key(), [])
        parent = min(candidates, key=lambda other: float(distance(atom.coord, other.coord))) if candidates else None
        gap = float(distance(atom.coord, parent.coord)) if parent is not None else 99.0
        if parent is None or gap > 1.4:
            near = [other for other in all_heavies if float(distance(atom.coord, other.coord)) <= 1.2]
            if not near:
                continue
            parent = min(near, key=lambda other: float(distance(atom.coord, other.coord)))
        structure.bonds.append(BondRecord(atom.index, parent.index, 1.0))
        bonded.add(atom.index)


def _drop_carbonyl_hydrogens(structure: Structure) -> None:
    """Remove hydrogens bonded to a backbone carbonyl oxygen.

    That oxygen is atom name O. It is not a donor. Distances are unchanged.
    """
    carbonyl = {
        atom.index
        for atom in structure.atoms
        if atom.role == "protein" and atom.element == "O" and atom.name.strip() == "O"
    }
    if not carbonyl:
        return
    drop = {
        bond.j if bond.i in carbonyl else bond.i
        for bond in structure.bonds
        if (bond.i in carbonyl) ^ (bond.j in carbonyl)
    }
    hydrogens = {atom.index for atom in structure.atoms if atom.element == "H"}
    drop &= hydrogens
    if not drop:
        return
    structure.atoms = [atom for atom in structure.atoms if atom.index not in drop]
    structure.bonds = [bond for bond in structure.bonds if bond.i not in drop and bond.j not in drop]


def _drop_overlapping_hydrogens(structure: Structure, cutoff: float) -> int:
    """Remove hydrogens that sit inside a nonbonded heavy atom.

    `cutoff` is Angstrom. A bonded hydrogen is kept. The removed atom is not
    a physical contact; it is a placement failure.
    """
    bonded: dict[int, set[int]] = {}
    for bond in structure.bonds:
        bonded.setdefault(bond.i, set()).add(bond.j)
        bonded.setdefault(bond.j, set()).add(bond.i)
    heavies = [atom for atom in structure.atoms if atom.element != "H"]
    hydrogens = [atom for atom in structure.atoms if atom.element == "H"]
    drop: set[int] = set()
    if hydrogens and heavies:
        heavy_index = [atom.index for atom in heavies]
        tree = cKDTree(np.stack([atom.coord for atom in heavies]))
        hits = tree.query_ball_point(np.stack([atom.coord for atom in hydrogens]), cutoff)
        for atom, nearby in zip(hydrogens, hits, strict=True):
            partners = bonded.get(atom.index, set())
            if any(heavy_index[hit] not in partners for hit in nearby):
                drop.add(atom.index)
    if not drop:
        return 0
    structure.atoms = [atom for atom in structure.atoms if atom.index not in drop]
    structure.bonds = [bond for bond in structure.bonds if bond.i not in drop and bond.j not in drop]
    return len(drop)


def _nearest_heavy(coord: np.ndarray, atoms: list[AtomRecord]) -> AtomRecord | None:
    """Return the nearest heavy atom. Distance is Angstrom."""
    if not atoms:
        return None
    best = min(atoms, key=lambda atom: distance(coord, atom.coord))
    return best


def _add_h_rdkit(structure: Structure, log: dict, roles: set[str] | None = None) -> int:
    """Add and relax hydrogens with RDKit for the given roles. Coordinates are Angstrom."""
    roles = roles or {"ligand", "protein", "water"}
    selected = [atom for atom in structure.atoms if atom.role in roles and atom.element != "H"]
    if not selected:
        return 0
    selected_ids = {atom.index for atom in selected}
    has_bond = any(bond.i in selected_ids and bond.j in selected_ids for bond in structure.bonds)
    if not has_bond and len(selected) > 1:
        log["warnings"].append("skipped hydrogen addition for a component that has no bonds")
        return 0
    mol = _rdkit_from_atoms(structure, selected)
    if mol is None:
        log["warnings"].append("RDKit could not build a molecule for hydrogen addition")
        return 0
    try:
        mol_h = Chem.AddHs(mol, addCoords=True)
    except Exception as exc:
        log["warnings"].append(f"RDKit AddHs failed: {exc}")
        return 0
    _relax_h_only(mol_h)
    conf = mol_h.GetConformer()
    existing_h = {
        (atom.chain_id, atom.resseq, atom.name.strip())
        for atom in structure.atoms
        if atom.element == "H"
    }
    added = 0
    next_serial = max((atom.serial for atom in structure.atoms), default=0) + 1
    heavy_map = _heavy_map(mol_h, selected)
    for rd_atom in mol_h.GetAtoms():
        if rd_atom.GetAtomicNum() != 1:
            continue
        pos = conf.GetAtomPosition(rd_atom.GetIdx())
        parent_rd = next((nbr for nbr in rd_atom.GetNeighbors() if nbr.GetAtomicNum() != 1), None)
        parent = heavy_map.get(parent_rd.GetIdx()) if parent_rd is not None else None
        if parent is None:
            continue
        name = f"H{added + 1}"
        key = (parent.chain_id, parent.resseq, name)
        if key in existing_h:
            continue
        structure.atoms.append(
            AtomRecord(
                index=len(structure.atoms),
                serial=next_serial,
                name=name,
                element="H",
                resname=parent.resname,
                chain_id=parent.chain_id,
                resseq=parent.resseq,
                icode=parent.icode,
                coord=np.array([pos.x, pos.y, pos.z], dtype=float),
                occupancy=1.0,
                bfactor=0.0,
                altloc="",
                formal_charge=0,
                role=parent.role,
            )
        )
        structure.bonds.append(BondRecord(parent.index, len(structure.atoms) - 1, 1.0))
        next_serial += 1
        added += 1
        existing_h.add(key)
    return added


def _relax_h_only(mol: Chem.Mol) -> None:
    """MMFF-minimize hydrogens with heavy atoms fixed. Coordinates are Angstrom."""
    if mol.GetNumConformers() == 0:
        return
    try:
        ff = AllChem.MMFFGetMoleculeForceField(mol, AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94"))
        if ff is None:
            return
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() != 1:
                ff.AddFixedPoint(atom.GetIdx())
        ff.Minimize(maxIts=200)
    except Exception:
        return


def _rdkit_bond_type(order: float) -> Chem.BondType:
    """Translate a stored bond order into an RDKit type. Order is dimensionless."""
    if abs(order - 2.0) < 1e-6:
        return Chem.BondType.DOUBLE
    if abs(order - 3.0) < 1e-6:
        return Chem.BondType.TRIPLE
    if abs(order - 1.5) < 1e-6:
        return Chem.BondType.AROMATIC
    return Chem.BondType.SINGLE


def _rdkit_from_atoms(structure: Structure, atoms: list[AtomRecord]) -> Chem.Mol | None:
    """Build an RDKit mol. The conformer is Angstrom."""
    rw = Chem.RWMol()
    local = {}
    for atom in atoms:
        rd_atom = Chem.Atom((atom.element or "C").strip().capitalize())
        rd_atom.SetFormalCharge(int(atom.formal_charge))
        local[atom.index] = rw.AddAtom(rd_atom)
    for bond in structure.bonds:
        if bond.i in local and bond.j in local:
            rw.AddBond(local[bond.i], local[bond.j], _rdkit_bond_type(bond.order))
    mol = rw.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for atom in atoms:
        conf.SetAtomPosition(local[atom.index], tuple(float(v) for v in atom.coord))
    mol.AddConformer(conf, assignId=True)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return mol
    return mol


def _heavy_map(mol_h: Chem.Mol, atoms: list[AtomRecord]) -> dict[int, AtomRecord]:
    """Map RDKit heavy-atom indices back to records. No physical units."""
    heavies = [atom for atom in mol_h.GetAtoms() if atom.GetAtomicNum() != 1]
    mapping = {}
    for rd_atom, record in zip(heavies, atoms, strict=False):
        mapping[rd_atom.GetIdx()] = record
    return mapping


def _filter_waters(structure: Structure, log: dict) -> None:
    """Keep waters within 5 Angstrom of the ligand or a metal."""
    anchors = [
        atom.coord
        for atom in structure.atoms
        if atom.element != "H" and (atom.role == "ligand" or atom.role == "metal" or "metal" in atom.flags)
    ]
    if not anchors:
        return
    keep_keys: set[tuple] = set()
    removed = 0
    waters = [atom for atom in structure.atoms if atom.role == "water" and atom.element != "H"]
    for water in waters:
        nearest = min(distance(water.coord, anchor) for anchor in anchors)
        key = (water.chain_id, water.resseq, water.icode.strip())
        if nearest <= _WATER_KEEP_A:
            keep_keys.add(key)
            log["waters_kept"].append({"chain_id": water.chain_id, "resseq": water.resseq, "distance": round(nearest, 3)})
        else:
            removed += 1
    log["waters_removed"] = removed
    if not waters:
        return
    structure.atoms = [
        atom
        for atom in structure.atoms
        if atom.role != "water" or (atom.chain_id, atom.resseq, atom.icode.strip()) in keep_keys
    ]
    alive = {atom.index for atom in structure.atoms}
    structure.bonds = [bond for bond in structure.bonds if bond.i in alive and bond.j in alive]


def _run_propka(structure: Structure, ph: float, cache_dir: str | Path | None, log: dict) -> None:
    """Run pdb2pqr/PROPKA when the executable exists. Coordinates of heavy atoms stay put."""
    executable = shutil.which("pdb2pqr") or shutil.which("pdb2pqr30")
    if executable is None:
        log["warnings"].append("pdb2pqr/PROPKA not on PATH; standard pH 7.4 states were kept")
        log["propka"] = {"used": False, "reason": "not_installed"}
        return
    cache = Path(cache_dir) if cache_dir else Path("runs") / "phase0" / "propka_cache"
    cache.mkdir(parents=True, exist_ok=True)
    protein = [atom for atom in structure.atoms if atom.role == "protein" and atom.element != "H"]
    block = _pdb_block(protein)
    digest = hashlib.sha256(f"{ph:.2f}\n{block}".encode()).hexdigest()[:16]
    work = cache / digest
    work.mkdir(parents=True, exist_ok=True)
    inp = work / "input.pdb"
    out_pdb = work / "propka.pdb"
    out_pqr = work / "output.pqr"
    inp.write_text(block, encoding="utf-8")
    if not out_pdb.exists():
        command = [
            executable,
            "--ff",
            "AMBER",
            "--keep-chain",
            "--titration-state-method",
            "propka",
            "--with-ph",
            f"{ph}",
            "--pdb-output",
            str(out_pdb),
            str(inp),
            str(out_pqr),
        ]
        try:
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
        except OSError as exc:
            log["warnings"].append(f"PROPKA launch failed: {exc}")
            return
        if completed.returncode != 0 or not out_pdb.exists():
            log["warnings"].append("PROPKA failed; standard pH 7.4 states were kept")
            log["propka"] = {"used": False, "returncode": completed.returncode, "stderr": completed.stderr[-500:]}
            return
    _apply_propka_pdb(structure, out_pdb, log)
    log["propka"] = {"used": True, "cache": str(work), "ph": ph}


def _apply_propka_pdb(structure: Structure, path: Path, log: dict) -> None:
    """Copy protonation names from a pdb2pqr PDB. Heavy coordinates stay in Angstrom."""
    text = path.read_text(encoding="utf-8", errors="replace")
    names_by_residue: dict[tuple[str, int], set[str]] = {}
    resname_by_residue: dict[tuple[str, int], str] = {}
    for line in text.splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        atom_name = line[12:16].strip()
        resname = line[17:20].strip()
        chain_id = line[21].strip()
        try:
            resseq = int(line[22:26])
        except ValueError:
            continue
        key = (chain_id, resseq)
        resname_by_residue[key] = resname
        names_by_residue.setdefault(key, set()).add(atom_name)
    states = {
        key: _protonation_state(resname_by_residue[key], names_by_residue[key])
        for key in resname_by_residue
    }
    logged: set[tuple[str, int]] = set()
    chosen: list[dict[str, object]] = []
    titratable = set(_PH74_STATES) | {"HID", "HIE", "HIP", "ASH", "GLH", "LYN", "CYM"}
    for atom in structure.atoms:
        if atom.role != "protein":
            continue
        key = (atom.chain_id, atom.resseq)
        state = states.get(key)
        if not state or key in logged:
            continue
        logged.add(key)
        original = atom.resname
        if not _same_residue_family(original, state):
            log["warnings"].append(
                f"PROPKA state {state} ignored for {original} {atom.chain_id}:{atom.resseq}"
            )
            state = original
        if state != original:
            for other in structure.atoms:
                if other.role == "protein" and (other.chain_id, other.resseq) == key:
                    other.resname = state
        if original in titratable or state in titratable:
            chosen.append(
                {
                    "chain_id": atom.chain_id,
                    "resseq": atom.resseq,
                    "icode": atom.icode.strip(),
                    "resname": original,
                    "state": state,
                    "source": "propka",
                    "charged": state in CHARGED_AT_PH74 or state == "HIP",
                }
            )
    log["states_chosen"] = [
        row for row in log["states_chosen"] if (row["chain_id"], row["resseq"]) not in logged
    ]
    log["states_chosen"].extend(chosen)


def _protonation_state(resname: str, atom_names: set[str]) -> str:
    """Infer HID/HIE/HIP and neutral acids from hydrogen names. No physical units."""
    if resname in {"HIS", "HID", "HIE", "HIP"}:
        has_delta = "HD1" in atom_names
        has_epsilon = "HE2" in atom_names
        if has_delta and has_epsilon:
            return "HIP"
        if has_delta:
            return "HID"
        if has_epsilon:
            return "HIE"
        return resname
    if resname in {"ASP", "ASH"}:
        return "ASH" if "HD2" in atom_names else "ASP"
    if resname in {"GLU", "GLH"}:
        return "GLH" if "HE2" in atom_names else "GLU"
    if resname in {"LYS", "LYN"}:
        protons = sum(name in atom_names for name in ("HZ1", "HZ2", "HZ3"))
        return "LYN" if 0 < protons < 3 else "LYS"
    return resname


def _same_residue_family(original: str, state: str) -> bool:
    """Return True when state is a protonation form of original. No physical units."""
    families = (
        {"HIS", "HID", "HIE", "HIP"},
        {"ASP", "ASH"},
        {"GLU", "GLH"},
        {"LYS", "LYN"},
        {"CYS", "CYM", "CYX"},
        {"ARG"},
    )
    return any(original in family and state in family for family in families) or original == state


def format_pdb_atom_name(name: str) -> str:
    """Return a 4-character PDB atom name. No physical units.

    The element letter sits in column 14, so one- to three-character names
    have a leading space. Four-character names and names that start with a
    digit fill all four columns.
    """
    text = name.strip()
    if not text:
        return "    "
    if text[0].isdigit() or len(text) >= 4:
        return f"{text:<4}"[:4]
    return f" {text:<3}"[:4]


def _pdb_block(atoms: list[AtomRecord]) -> str:
    """Write ATOM records. Coordinates are Angstrom."""
    lines = []
    for atom in atoms:
        icode = (atom.icode or " ")[:1]
        chain = (atom.chain_id or " ")[:1]
        atom_name = format_pdb_atom_name(atom.name)
        lines.append(
            f"ATOM  {atom.serial:5d} {atom_name} {atom.resname:>3s} {chain}{atom.resseq:4d}{icode}   "
            f"{atom.coord[0]:8.3f}{atom.coord[1]:8.3f}{atom.coord[2]:8.3f}"
            f"{atom.occupancy:6.2f}{atom.bfactor:6.2f}          {atom.element:>2s}"
        )
    lines.append("END")
    return "\n".join(lines) + "\n"


def _compact(structure: Structure) -> None:
    """Renumber atoms and bonds after filtering. No physical units."""
    mapping = {atom.index: new_index for new_index, atom in enumerate(structure.atoms)}
    for atom in structure.atoms:
        atom.index = mapping[atom.index]
    rebuilt: list[BondRecord] = []
    seen: set[tuple[int, int]] = set()
    for bond in structure.bonds:
        if bond.i not in mapping or bond.j not in mapping:
            continue
        i = mapping[bond.i]
        j = mapping[bond.j]
        key = (min(i, j), max(i, j))
        if key in seen or i == j:
            continue
        seen.add(key)
        rebuilt.append(BondRecord(i, j, bond.order))
    structure.bonds = rebuilt
