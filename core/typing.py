"""SMARTS and residue-dictionary atom typing.

Distances are not computed here. Formal charge is in elementary units.
Ring centroids returned on RingFeature are Angstrom.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from rdkit import Chem

from core.elements import (
    CHARGE_CENTER_ATOMS,
    MAIN_CHAIN_FLAGS,
    METALS,
    RESIDUE_FORMAL_CHARGE,
    SIDE_CHAIN_FLAGS,
    element_key,
)
from core.geometry import plane_distance, ring_centroid, ring_normal
from core.structure import AtomRecord, ChargeCenter, RingFeature, Structure, TypedComplex

_PLANARITY_MAX_A = 0.15

_AMIDE = Chem.MolFromSmarts("[NX3][CX3](=[OX1])")

# Atom-name rings used when a residue graph is incomplete. Order is right-handed
# for the usual PDB naming sense; the normal is still flipped onto that order.
_NAMED_RINGS: dict[str, tuple[tuple[str, ...], ...]] = {
    "PHE": (("CG", "CD1", "CE1", "CZ", "CE2", "CD2"),),
    "TYR": (("CG", "CD1", "CE1", "CZ", "CE2", "CD2"),),
    "TRP": (
        ("CG", "CD1", "NE1", "CE2", "CD2"),
        ("CD2", "CE2", "CE3", "CZ3", "CH2", "CZ2"),
    ),
    "HIS": (("CG", "ND1", "CE1", "NE2", "CD2"),),
    "HID": (("CG", "ND1", "CE1", "NE2", "CD2"),),
    "HIE": (("CG", "ND1", "CE1", "NE2", "CD2"),),
    "HIP": (("CG", "ND1", "CE1", "NE2", "CD2"),),
}


def _mol_from_component(atoms: list[AtomRecord], bonds: list[tuple[int, int, float]]) -> Chem.Mol | None:
    """Build an RDKit mol. Coordinates on the conformer are Angstrom."""
    if not atoms:
        return None
    rw = Chem.RWMol()
    index_of: dict[int, int] = {}
    for atom in atoms:
        rd_atom = Chem.Atom((atom.element or "C").strip().capitalize())
        try:
            rd_atom.SetFormalCharge(int(atom.formal_charge))
        except Exception:
            rd_atom.SetFormalCharge(0)
        rd_atom.SetProp("iaml_index", str(atom.index))
        rd_index = rw.AddAtom(rd_atom)
        index_of[atom.index] = rd_index
    for i, j, order in bonds:
        if i not in index_of or j not in index_of or i == j:
            continue
        bond_type = {
            1.0: Chem.BondType.SINGLE,
            2.0: Chem.BondType.DOUBLE,
            3.0: Chem.BondType.TRIPLE,
            1.5: Chem.BondType.AROMATIC,
        }.get(float(order), Chem.BondType.SINGLE)
        if rw.GetBondBetweenAtoms(index_of[i], index_of[j]) is None:
            rw.AddBond(index_of[i], index_of[j], bond_type)
    mol = rw.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for atom in atoms:
        x, y, z = (float(v) for v in atom.coord)
        conf.SetAtomPosition(index_of[atom.index], (x, y, z))
    mol.AddConformer(conf, assignId=True)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        try:
            Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_FINDRADICALS)
        except Exception:
            return mol
    return mol


def _neighbor_map(structure: Structure) -> dict[int, list[int]]:
    """Return heavy-atom and hydrogen neighbor indices. No physical units."""
    neighbors: dict[int, list[int]] = {atom.index: [] for atom in structure.atoms}
    for bond in structure.bonds:
        if bond.i in neighbors and bond.j in neighbors and bond.i != bond.j:
            neighbors[bond.i].append(bond.j)
            neighbors[bond.j].append(bond.i)
    for key in neighbors:
        neighbors[key] = sorted(set(neighbors[key]))
    return neighbors


def _has_hydrogen(atom_index: int, atoms_by_index: dict[int, AtomRecord], neighbors: dict[int, list[int]]) -> bool:
    """Return True when the atom has a hydrogen neighbor. No physical units."""
    for other in neighbors.get(atom_index, []):
        if atoms_by_index[other].element == "H":
            return True
    return False


def _apply_dictionary(atom: AtomRecord) -> set[str]:
    """Return dictionary flags for a protein atom. No physical units."""
    flags: set[str] = set()
    if atom.name.strip() in MAIN_CHAIN_FLAGS and not (atom.resname == "PRO" and atom.name.strip() == "N"):
        flags |= set(MAIN_CHAIN_FLAGS[atom.name.strip()])
    table = SIDE_CHAIN_FLAGS.get(atom.resname, {})
    flags |= set(table.get(atom.name.strip(), frozenset()))
    if atom.resname in RESIDUE_FORMAL_CHARGE and atom.name.strip() in CHARGE_CENTER_ATOMS.get(atom.resname, ()):
        charge = RESIDUE_FORMAL_CHARGE[atom.resname]
        if charge > 0:
            flags.add("cation")
        elif charge < 0:
            flags.add("anion")
    return flags


def _apply_chemistry(
    atom: AtomRecord,
    atoms_by_index: dict[int, AtomRecord],
    neighbors: dict[int, list[int]],
) -> set[str]:
    """Return flags from element, charge, and neighbors. No physical units."""
    flags: set[str] = set()
    element = element_key(atom.element)
    if element in METALS or atom.role == "metal":
        flags.add("metal")
        return flags
    if element == "H":
        return flags
    neighbor_elems = [element_key(atoms_by_index[i].element) for i in neighbors.get(atom.index, [])]
    has_h = _has_hydrogen(atom.index, atoms_by_index, neighbors)
    if element in {"N", "O", "S"} and has_h:
        flags.add("hbd")
    if element in {"O", "S"} and atom.formal_charge <= 0:
        flags.add("hba")
    if element == "N" and atom.formal_charge <= 0 and not (has_h and atom.formal_charge > 0):
        degree = len(neighbors.get(atom.index, []))
        if atom.formal_charge < 0 or degree <= 3:
            if atom.formal_charge <= 0:
                flags.add("hba")
    if element in {"F", "CL", "BR", "I"} and "C" in neighbor_elems:
        flags.add("halogen")
    if atom.formal_charge > 0 and element not in METALS:
        flags.add("cation")
    if atom.formal_charge < 0:
        flags.add("anion")
    if element == "C":
        hetero = {"N", "O", "F"} & set(neighbor_elems)
        if not hetero and atom.formal_charge == 0:
            flags.add("hydrophobic")
        if has_h and ({"N", "O", "S", "F", "CL", "BR", "I"} & set(neighbor_elems)):
            flags.add("polarized_ch")
    if element in {"BR", "I"} or (element == "S" and not has_h and "C" in neighbor_elems):
        if atom.formal_charge == 0:
            flags.add("hydrophobic")
    return flags


def _rings_from_mol(
    mol: Chem.Mol | None,
    atoms: list[AtomRecord],
    role: str,
) -> list[RingFeature]:
    """Return aromatic and planar sp2 rings. Centroids are Angstrom."""
    if mol is None:
        return []
    index_lookup = {}
    for rd_atom in mol.GetAtoms():
        if rd_atom.HasProp("iaml_index"):
            index_lookup[rd_atom.GetIdx()] = int(rd_atom.GetProp("iaml_index"))
    by_index = {atom.index: atom for atom in atoms}
    seen: set[tuple[int, ...]] = set()
    rings: list[RingFeature] = []
    ring_info = mol.GetRingInfo()
    for ring in ring_info.AtomRings():
        if len(ring) < 5 or len(ring) > 6:
            continue
        indices = tuple(index_lookup[i] for i in ring if i in index_lookup)
        if len(indices) != len(ring):
            continue
        key = tuple(sorted(indices))
        if key in seen:
            continue
        seen.add(key)
        coords = np.vstack([by_index[i].coord for i in indices])
        try:
            normal = ring_normal(coords)
        except ValueError:
            continue
        centroid = ring_centroid(coords)
        deviations = [abs(plane_distance(by_index[i].coord, centroid, normal)) for i in indices]
        planar = max(deviations) <= _PLANARITY_MAX_A
        rd_indices = [i for i in ring if i in index_lookup]
        aromatic = all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in rd_indices)
        sp2 = all(mol.GetAtomWithIdx(i).GetHybridization() == Chem.HybridizationType.SP2 for i in rd_indices)
        if not planar:
            continue
        if aromatic:
            kind = "aromatic"
        elif sp2:
            kind = "pi"
        else:
            continue
        # Aromaticity and sp2 character are ring properties, but the feature
        # vector asks per atom whether it sits in such a ring, so the flag is
        # recorded on the members too. Without this `lig_aromatic` and
        # `prot_aromatic` are zero for every contact on every input.
        for ring_index in indices:
            atom_by_index = by_index.get(ring_index)
            if atom_by_index is not None:
                atom_by_index.flags.add(kind if kind == "pi" else "aromatic")
        rings.append(
            RingFeature(
                atom_indices=indices,
                centroid=centroid,
                normal=normal,
                aromatic=aromatic,
                planar=planar,
                role=role,
                kind=kind,
            )
        )
    return rings


def _amide_planes(mol: Chem.Mol | None, role: str) -> list[RingFeature]:
    """Return amide planes as ring-like features. Centroids are Angstrom."""
    if mol is None or _AMIDE is None:
        return []
    features: list[RingFeature] = []
    for match in mol.GetSubstructMatches(_AMIDE):
        indices = tuple(int(mol.GetAtomWithIdx(i).GetProp("iaml_index")) for i in match[:3] if mol.GetAtomWithIdx(i).HasProp("iaml_index"))
        if len(indices) != 3:
            continue
        # N, C, O from the SMARTS order.
        coords = np.vstack(
            [
                mol.GetConformer().GetAtomPosition(match[i])
                for i in range(3)
            ]
        )
        coords = np.asarray(coords, dtype=float)
        normal = ring_normal(coords)
        features.append(
            RingFeature(
                atom_indices=tuple(int(mol.GetAtomWithIdx(i).GetProp("iaml_index")) for i in match[:3]),
                centroid=ring_centroid(coords),
                normal=normal,
                aromatic=False,
                planar=True,
                role=role,
                kind="amide",
            )
        )
    return features


def _rings_from_names(structure: Structure) -> list[RingFeature]:
    """Build rings from standard residue atom names. Centroids are Angstrom."""
    grouped: dict[tuple[str, int, str, str], dict[str, AtomRecord]] = defaultdict(dict)
    for atom in structure.atoms:
        grouped[atom.residue_key()][atom.name.strip()] = atom
    rings: list[RingFeature] = []
    for residue_key, by_name in grouped.items():
        resname = residue_key[3]
        for names in _NAMED_RINGS.get(resname, ()):
            if not all(name in by_name for name in names):
                continue
            chosen = [by_name[name] for name in names]
            coords = np.vstack([atom.coord for atom in chosen])
            try:
                normal = ring_normal(coords)
            except ValueError:
                continue
            centroid = ring_centroid(coords)
            deviation = max(abs(plane_distance(atom.coord, centroid, normal)) for atom in chosen)
            if deviation > _PLANARITY_MAX_A:
                continue
            rings.append(
                RingFeature(
                    atom_indices=tuple(atom.index for atom in chosen),
                    centroid=centroid,
                    normal=normal,
                    aromatic=True,
                    planar=True,
                    role=chosen[0].role,
                    kind="aromatic",
                )
            )
            for atom in chosen:
                atom.flags.add("aromatic")
                if atom.element == "C":
                    atom.flags.add("hydrophobic")
    return rings


def _charge_centers(structure: Structure) -> list[ChargeCenter]:
    """Return one center per charged group. Coordinates are Angstrom."""
    centers: list[ChargeCenter] = []
    grouped: dict[tuple[str, int, str, str, str], list[AtomRecord]] = defaultdict(list)
    for atom in structure.atoms:
        if atom.role == "metal" or "metal" in atom.flags:
            continue
        if atom.resname in CHARGE_CENTER_ATOMS and atom.name.strip() in CHARGE_CENTER_ATOMS[atom.resname]:
            grouped[(atom.chain_id, atom.resseq, atom.icode.strip(), atom.resname, "residue")].append(atom)
        elif atom.formal_charge != 0 and atom.element != "H":
            grouped[(atom.chain_id, atom.resseq, atom.icode.strip(), atom.resname, f"atom{atom.index}")].append(
                atom
            )
    for _key, group in grouped.items():
        resname = group[0].resname
        if resname in RESIDUE_FORMAL_CHARGE:
            charge = RESIDUE_FORMAL_CHARGE[resname]
        else:
            charge = int(np.sign(sum(atom.formal_charge for atom in group)))
            if charge == 0:
                continue
        coord = np.mean(np.vstack([atom.coord for atom in group]), axis=0)
        residue_key = (group[0].chain_id, group[0].resseq, group[0].icode.strip(), group[0].resname)
        centers.append(
            ChargeCenter(
                atom_indices=tuple(atom.index for atom in group),
                coord=coord,
                charge=int(charge),
                role=group[0].role,
                residue_key=residue_key,
            )
        )
    return centers


def type_structure(structure: Structure) -> TypedComplex:
    """Assign interaction flags, rings, and charge centers.

    Coordinates are unchanged and stay in Angstrom.
    """
    neighbors = _neighbor_map(structure)
    by_index = {atom.index: atom for atom in structure.atoms}
    for atom in structure.atoms:
        flags = _apply_chemistry(atom, by_index, neighbors)
        if atom.role in {"protein", "ligand"}:
            flags |= _apply_dictionary(atom)
        if "metal" in flags:
            flags.discard("cation")
            flags.discard("hba")
            flags.discard("hbd")
        atom.flags = flags
    components: dict[str, list[AtomRecord]] = defaultdict(list)
    for atom in structure.atoms:
        if atom.role in {"ligand", "protein", "water"}:
            components[atom.role].append(atom)
    bond_tuples = [(bond.i, bond.j, bond.order) for bond in structure.bonds]
    rings: list[RingFeature] = []
    for role, atoms in components.items():
        heavy_atoms = [atom for atom in atoms if atom.element != "H"]
        mol = _mol_from_component(heavy_atoms, bond_tuples)
        if mol is not None:
            _mark_prolif_hydrophobic(mol, by_index)
        rings.extend(_rings_from_mol(mol, atoms, role))
        if role in {"ligand", "protein"}:
            rings.extend(_amide_planes(mol, role))
    rings.extend(_dedup_rings(_rings_from_names(structure), rings))
    centers = _charge_centers(structure)
    return TypedComplex(structure=structure, rings=rings, charge_centers=centers, neighbors=neighbors)


def _dedup_rings(extra: list[RingFeature], existing: list[RingFeature]) -> list[RingFeature]:
    """Drop name-based rings that repeat an RDKit ring. No physical units."""
    seen = {tuple(sorted(ring.atom_indices)) for ring in existing}
    unique: list[RingFeature] = []
    for ring in extra:
        key = tuple(sorted(ring.atom_indices))
        if key in seen:
            continue
        seen.add(key)
        unique.append(ring)
    return unique


def _mark_prolif_hydrophobic(mol: Chem.Mol, by_index: dict[int, AtomRecord]) -> None:
    """Match the ProLIF 2.2 hydrophobic carbon pattern. No physical units.

    Aromatic carbon is hydrophobic unless it is bonded to N, O, or F.
    Aliphatic carbon matches the lumped-hydrophobe connectivity: not a
    methyl, and a methylene only when it is outside a ring.
    """
    for rd_atom in mol.GetAtoms():
        if not rd_atom.HasProp("iaml_index"):
            continue
        atom = by_index[int(rd_atom.GetProp("iaml_index"))]
        atomic_number = rd_atom.GetAtomicNum()
        if atomic_number == 16 and rd_atom.GetIsAromatic() and rd_atom.GetFormalCharge() == 0:
            atom.flags.add("hydrophobic")
        if atomic_number != 6:
            continue
        atom.flags.discard("hydrophobic")
        bonded_to_polar = any(neighbor.GetAtomicNum() in (7, 8, 9) for neighbor in rd_atom.GetNeighbors())
        if rd_atom.GetFormalCharge() == 0 and not bonded_to_polar and _prolif_carbon(rd_atom):
            atom.flags.add("hydrophobic")
        if rd_atom.GetTotalNumHs() > 0:
            neighbor_z = {neighbor.GetAtomicNum() for neighbor in rd_atom.GetNeighbors()}
            if neighbor_z & {7, 8, 9, 16, 17, 35, 53}:
                atom.flags.add("polarized_ch")


def _prolif_carbon(rd_atom: Chem.Atom) -> bool:
    """Return whether this carbon is a ProLIF hydrophobe. No physical units."""
    if rd_atom.GetIsAromatic():
        return True
    explicit_h = sum(1 for neighbor in rd_atom.GetNeighbors() if neighbor.GetAtomicNum() == 1)
    hydrogen_count = explicit_h + int(rd_atom.GetNumImplicitHs())
    degree = rd_atom.GetDegree() + hydrogen_count
    in_ring = rd_atom.IsInRing()
    if degree == 2 and hydrogen_count == 0 and not in_ring:
        return True
    if degree == 3 and hydrogen_count == 1 and not in_ring:
        return True
    if degree == 4 and hydrogen_count == 2 and not in_ring:
        return True
    if degree == 3 and hydrogen_count == 0:
        return True
    if degree == 4 and hydrogen_count == 1:
        return True
    return degree == 4 and hydrogen_count == 0
