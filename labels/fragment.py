"""Deterministic H-capped fragment cutting for Phase 3 (Psi4) and Phase 4 (fusion).

Coordinates are Angstrom. Cut bonds are capped with hydrogen along the severed
bond vector at standard X-H distances. Rings and functional groups are kept whole.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from core.elements import CHARGE_CENTER_ATOMS, RESIDUE_FORMAL_CHARGE
from core.misato_naming import COVALENT_RADII_A, MAX_BONDS
from core.structure import AtomRecord, Structure
from rdkit import Chem
from scipy.spatial import cKDTree

# Standard X-H bond lengths in Angstrom used for hydrogen capping.
CAP_BOND_LENGTH_A: dict[str, float] = {
    "C": 1.09,
    "N": 1.01,
    "O": 0.96,
    "S": 1.34,
    "P": 1.42,
}

# Largest number of connections an element may carry in a valid fragment. These
# are generous: nitrogen is allowed 4 and oxygen 3 so that protonated forms pass,
# so anything above these is a genuine valence error such as a nitrogen with five
# hydrogens. Dimensionless counts.
MAX_CONNECTIONS: dict[str, int] = {
    "H": 1,
    "C": 4,
    "N": 4,
    "O": 3,
    "F": 1,
    "P": 5,
    "S": 6,
    "CL": 1,
    "BR": 1,
    "I": 1,
}


@dataclass(frozen=True)
class Fragment:
    """One H-capped monomer fragment. Coordinates are Angstrom."""

    elements: tuple[str, ...]
    coords: np.ndarray
    formal_charge: int
    smiles: str
    source_atom_indices: tuple[int, ...]
    valid: bool = True
    invalid_reason: str = ""
    n_caps: int = 0


@dataclass(frozen=True)
class FragmentPair:
    """Ligand fragment + protein residue fragment pair with deterministic chemistry hash.

    Coordinates are Angstrom.
    """

    ligand: Fragment
    protein: Fragment
    chemistry_hash: str

    @property
    def valid(self) -> bool:
        """True when both fragments are chemically well formed."""
        return bool(self.ligand.valid and self.protein.valid)

    @property
    def invalid_reason(self) -> str:
        """Why the pair was rejected, empty when it was not."""
        parts = []
        if not self.ligand.valid:
            parts.append(f"ligand: {self.ligand.invalid_reason}")
        if not self.protein.valid:
            parts.append(f"protein: {self.protein.invalid_reason}")
        return "; ".join(parts)


def _heavy_connectivity(
    heavy: list[AtomRecord],
    bonds: list[tuple[int, int, float]],
    by_struct: dict[int, AtomRecord],
) -> tuple[list[tuple[int, int, float]], dict[int, int]]:
    """Heavy-atom bonds for a fragment, plus the hydrogen count per heavy atom.

    Distances are Angstrom and bond orders are dimensionless.

    MISATO ships no bond table, so a protein residue arrives carrying only the
    hydrogen bonds that `core.prep` added. Copying every bond into the heavy
    graph therefore yields a graph with no heavy-heavy edge at all, and a
    fallback that fires only on a completely empty bond list never runs. When
    fewer heavy-heavy bonds are present than the fragment needs to be connected,
    connectivity is rebuilt from covalent radii.

    Each atom is given a bond budget of its element's maximum minus the
    hydrogens already on it, and candidate pairs are accepted shortest first
    while both budgets last. The total number of connections on an atom
    therefore cannot exceed its element's maximum, so a rebuilt fragment cannot
    report an impossible valence such as a five-connection aromatic carbon.
    """
    heavy_set = {a.index for a in heavy}
    h_count: dict[int, int] = {}
    for i, j, _order in bonds:
        for heavy_idx, h_idx in ((i, j), (j, i)):
            if heavy_idx not in heavy_set or h_idx not in by_struct:
                continue
            if by_struct[h_idx].element.upper() == "H":
                h_count[heavy_idx] = h_count.get(heavy_idx, 0) + 1

    heavy_heavy = [
        (i, j, o) for i, j, o in bonds if i in heavy_set and j in heavy_set
    ]
    if len(heavy) < 2 or len(heavy_heavy) >= len(heavy) - 1:
        return heavy_heavy, h_count

    coords = np.vstack([a.coord for a in heavy])
    syms = [a.element.upper() for a in heavy]
    radii = np.array([COVALENT_RADII_A.get(sym, 0.77) for sym in syms], dtype=float)
    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=2.0 * float(radii.max()) + 0.40, output_type="ndarray")
    if len(pairs) == 0:
        return heavy_heavy, h_count
    d = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
    keep = d <= radii[pairs[:, 0]] + radii[pairs[:, 1]] + 0.40
    pairs, d = pairs[keep], d[keep]

    budget = [
        max(0, MAX_BONDS.get(sym, 4) - h_count.get(heavy[k].index, 0))
        for k, sym in enumerate(syms)
    ]
    rebuilt: list[tuple[int, int, float]] = []
    for position in np.argsort(d):
        u, v = int(pairs[position, 0]), int(pairs[position, 1])
        if budget[u] <= 0 or budget[v] <= 0:
            continue
        budget[u] -= 1
        budget[v] -= 1
        rebuilt.append((heavy[u].index, heavy[v].index, 1.0))
    return rebuilt, h_count


def _build_submol(atoms: list[AtomRecord], bonds: list[tuple[int, int, float]]) -> tuple[Chem.Mol, dict[int, int]]:
    """Build an RDKit Mol for an atom list and internal bonds. No physical units."""
    idx_map = {a.index: i for i, a in enumerate(atoms)}
    rw = Chem.RWMol()
    for a in atoms:
        try:
            rd_atom = Chem.Atom(a.element.capitalize())
        except Exception:
            rd_atom = Chem.Atom(6)
        rd_atom.SetFormalCharge(int(a.formal_charge))
        rw.AddAtom(rd_atom)
    seen: set[tuple[int, int]] = set()
    for i, j, order in bonds:
        if i not in idx_map or j not in idx_map:
            continue
        u, v = idx_map[i], idx_map[j]
        if u == v:
            continue
        pair = (min(u, v), max(u, v))
        if pair in seen:
            continue
        seen.add(pair)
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
    try:
        Chem.SanitizeMol(mol, catchErrors=True)
    except Exception:
        pass
    return mol, idx_map


def _expand_keep_set(
    mol: Chem.Mol,
    seed_local_indices: set[int],
    max_hops: int = 2,
) -> set[int]:
    """Expand kept heavy atoms, preserving whole rings and double/triple-bonded groups."""
    keep = set(seed_local_indices)
    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()

    def close_rings_and_multiple_bonds(current: set[int]) -> set[int]:
        expanded = set(current)
        changed = True
        while changed:
            changed = False
            for ring in atom_rings:
                if any(r in expanded for r in ring):
                    for r in ring:
                        if r not in expanded:
                            expanded.add(r)
                            changed = True
            for idx in list(expanded):
                atom = mol.GetAtomWithIdx(idx)
                for bond in atom.GetBonds():
                    nb = bond.GetOtherAtomIdx(idx)
                    # Keep multiply bonded heteroatoms / conjugated functional groups intact
                    is_multi = bond.GetBondTypeAsDouble() > 1.2
                    nb_atom = mol.GetAtomWithIdx(nb)
                    is_hetero_conj = (
                        atom.GetSymbol() in {"N", "O", "S", "P"}
                        and nb_atom.GetSymbol() in {"C", "N", "O", "S", "P"}
                        and any(b2.GetBondTypeAsDouble() > 1.2 for b2 in nb_atom.GetBonds())
                    )
                    if is_multi or is_hetero_conj:
                        if nb not in expanded:
                            expanded.add(nb)
                            changed = True
        return expanded

    keep = close_rings_and_multiple_bonds(keep)
    for _ in range(max_hops):
        frontier = set(keep)
        for idx in list(keep):
            for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
                nidx = nb.GetIdx()
                # Do not cross two saturated C-C single bonds unnecessarily once a ring/group is already included
                bond = mol.GetBondBetweenAtoms(idx, nidx)
                if bond is not None and not bond.IsInRing() and bond.GetBondTypeAsDouble() == 1.0:
                    if nb.GetSymbol() == "C" and mol.GetAtomWithIdx(idx).GetSymbol() == "C" and len(keep) >= 6:
                        continue
                frontier.add(nidx)
        keep = close_rings_and_multiple_bonds(frontier)
    return keep


def _cut_and_cap(
    atoms: list[AtomRecord],
    bonds: list[tuple[int, int, float]],
    seed_struct_indices: set[int],
    *,
    max_hops: int = 2,
    allowed_struct_indices: set[int] | None = None,
) -> Fragment:
    """Cut a molecule around `seed_struct_indices` and cap severed bonds with H (Angstrom).

    `atoms` may include atoms beyond the intended fragment, such as the
    neighbouring residues of a protein cut. Pass `allowed_struct_indices` to say
    which atoms may enter the fragment; the rest serve only to mark bonds that
    were severed, so those bonds receive a capping hydrogen instead of silently
    leaving an atom short of its valence.
    """
    heavy = [a for a in atoms if a.element.upper() != "H"]
    if not heavy:
        heavy = list(atoms)
    by_struct = {a.index: a for a in atoms}
    heavy_bonds, _h_count = _heavy_connectivity(heavy, bonds, by_struct)

    mol, idx_map = _build_submol(heavy, heavy_bonds)

    # Map any seed H atom to its bonded heavy neighbor
    local_seeds: set[int] = set()
    for sidx in seed_struct_indices:
        if sidx in idx_map:
            local_seeds.add(idx_map[sidx])
        else:
            for i, j, _ in bonds:
                if i == sidx and j in idx_map:
                    local_seeds.add(idx_map[j])
                elif j == sidx and i in idx_map:
                    local_seeds.add(idx_map[i])
    if not local_seeds and heavy:
        local_seeds.add(0)

    keep_local = _expand_keep_set(mol, local_seeds, max_hops=max_hops)
    if allowed_struct_indices is not None:
        # Boundary atoms were supplied only so that severed bonds can be capped;
        # they must not themselves enter the fragment.
        keep_local = {k for k in keep_local if heavy[k].index in allowed_struct_indices}
        if not keep_local:
            keep_local = {k for k in local_seeds if heavy[k].index in allowed_struct_indices}
    kept_struct = [heavy[k].index for k in sorted(keep_local)]
    kept_set = set(kept_struct)

    # Include original hydrogens bonded to kept heavy atoms, once each, and
    # remember how many sit on each parent so valence can be checked.
    orig_h: list[AtomRecord] = []
    seen_h: set[int] = set()
    orig_h_by_parent: dict[int, int] = {}
    for i, j, _ in bonds:
        for heavy_idx, h_idx in ((i, j), (j, i)):
            if heavy_idx not in kept_set or h_idx not in by_struct:
                continue
            if by_struct[h_idx].element.upper() != "H" or h_idx in seen_h:
                continue
            seen_h.add(h_idx)
            orig_h.append(by_struct[h_idx])
            orig_h_by_parent[heavy_idx] = orig_h_by_parent.get(heavy_idx, 0) + 1

    # Cap severed heavy-heavy bonds with H along the bond vector
    cap_coords: list[np.ndarray] = []
    caps_by_inner: dict[int, int] = {}
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if (u in keep_local) == (v in keep_local):
            continue
        inner_local = u if u in keep_local else v
        inner = heavy[inner_local]
        outer = heavy[v] if u in keep_local else heavy[u]
        vec = outer.coord - inner.coord
        norm = float(np.linalg.norm(vec))
        direction = vec / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
        xh_len = CAP_BOND_LENGTH_A.get(inner.element.upper(), 1.09)
        cap_coords.append(inner.coord + xh_len * direction)
        caps_by_inner[inner_local] = caps_by_inner.get(inner_local, 0) + 1

    sorted_local = sorted(keep_local)
    kept_heavy_atoms = [heavy[k] for k in sorted_local]
    all_kept = kept_heavy_atoms + orig_h
    elements = [a.element.upper() for a in all_kept] + ["H"] * len(cap_coords)
    coord_list = [a.coord for a in all_kept] + cap_coords
    coords = np.vstack(coord_list) if coord_list else np.zeros((0, 3), dtype=float)
    charge = _fragment_formal_charge(kept_heavy_atoms)
    valid, reason = _check_valence(
        kept_heavy_atoms, sorted_local, mol, keep_local, orig_h_by_parent, caps_by_inner
    )

    # Canonical SMILES for the heavy-atom fragment + capping H
    frag_rw = Chem.RWMol()
    local_to_frag: dict[int, int] = {}
    for k in sorted(keep_local):
        a = heavy[k]
        ra = Chem.Atom(a.element.capitalize())
        ra.SetFormalCharge(int(a.formal_charge))
        local_to_frag[k] = frag_rw.AddAtom(ra)
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if u in local_to_frag and v in local_to_frag:
            frag_rw.AddBond(local_to_frag[u], local_to_frag[v], bond.GetBondType())
    frag_mol = frag_rw.GetMol()
    try:
        Chem.SanitizeMol(frag_mol, catchErrors=True)
        smiles = Chem.MolToSmiles(frag_mol, canonical=True)
    except Exception:
        smiles = ".".join(elements)

    return Fragment(
        elements=tuple(elements),
        coords=coords,
        formal_charge=charge,
        smiles=smiles,
        source_atom_indices=tuple(a.index for a in all_kept),
        valid=valid,
        invalid_reason=reason,
        n_caps=len(cap_coords),
    )


def _fragment_formal_charge(kept: list[AtomRecord]) -> int:
    """Net formal charge of a fragment in units of e.

    Atom-level formal charges cover the ligand, where the atom type carries the
    charge. A protein side chain carries its charge on a group rather than on one
    atom, so when a fragment contains the whole charge-bearing group of a charged
    residue, that residue's charge is used instead. Without this a cut aspartate
    would be handed to a QM program as a neutral carboxylate, which is not a real
    species.
    """
    charge = 0
    by_residue: dict[tuple[str, int, str, str], list[AtomRecord]] = {}
    for atom in kept:
        by_residue.setdefault(atom.residue_key(), []).append(atom)
    for key, atoms in by_residue.items():
        resname = key[3]
        centers = CHARGE_CENTER_ATOMS.get(resname)
        names = {a.name.strip().upper() for a in atoms}
        if centers and resname in RESIDUE_FORMAL_CHARGE and set(centers) <= names:
            charge += int(RESIDUE_FORMAL_CHARGE[resname])
            continue
        charge += sum(int(a.formal_charge) for a in atoms)
    return charge


def _check_valence(
    kept_heavy: list[AtomRecord],
    kept_local: list[int],
    mol: object,
    keep_local: set[int],
    orig_h_by_parent: dict[int, int],
    caps_by_inner: dict[int, int],
) -> tuple[bool, str]:
    """Reject a fragment whose atoms cannot carry the connections assigned to them.

    Counts, not distances. A fragment is rejected when an element exceeds
    `MAX_CONNECTIONS`, or when it is a single heavy atom with nothing attached,
    which is what a cut produces when the bond graph was missing.
    """
    if not kept_heavy:
        return False, "no heavy atoms kept"
    heavy_degree: dict[int, int] = {k: 0 for k in keep_local}
    for bond in mol.GetBonds():  # type: ignore[attr-defined]
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if u in keep_local and v in keep_local:
            heavy_degree[u] = heavy_degree.get(u, 0) + 1
            heavy_degree[v] = heavy_degree.get(v, 0) + 1
    for local, atom in zip(kept_local, kept_heavy, strict=True):
        degree = (
            heavy_degree.get(local, 0)
            + orig_h_by_parent.get(atom.index, 0)
            + caps_by_inner.get(local, 0)
        )
        limit = MAX_CONNECTIONS.get(atom.element.upper())
        if limit is not None and degree > limit:
            return False, (
                f"{atom.resname} {atom.name.strip()} ({atom.element}) has {degree} "
                f"connections, above the {limit} allowed"
            )
    if len(kept_heavy) == 1:
        only = kept_local[0]
        attached = orig_h_by_parent.get(kept_heavy[0].index, 0) + caps_by_inner.get(only, 0)
        if attached == 0:
            return False, (
                f"single uncapped {kept_heavy[0].element} atom, which means the bond "
                f"graph was missing when the cut was made"
            )
    return True, ""


def cut_contact_fragments(
    structure: Structure,
    contact: dict,
    *,
    max_hops: int = 2,
) -> FragmentPair:
    """Cut one contact into H-capped ligand and protein residue fragments.

    Coordinates are Angstrom. Uses the same cut rule for Phase 3 SAPT0 and
    Phase 4 complex scoring.
    """
    lig_atoms = [a for a in structure.atoms if a.role == "ligand"]
    lig_seeds = {int(a["index"]) for a in contact.get("ligand_atoms", [])}
    all_bonds = [(b.i, b.j, float(b.order)) for b in structure.bonds]
    lig_frag = _cut_and_cap(lig_atoms, all_bonds, lig_seeds, max_hops=max_hops)

    res = contact["residue_id"]
    res_atoms = [
        a
        for a in structure.atoms
        if a.chain_id == res["chain_id"] and a.resseq == int(res["resseq"]) and a.icode.strip() == str(res.get("icode", "")).strip()
    ]
    if not res_atoms:
        prot_ids = {int(a["index"]) for a in contact.get("protein_atoms", [])}
        res_atoms = [a for a in structure.atoms if a.index in prot_ids]
    prot_seeds = {int(a["index"]) for a in contact.get("protein_atoms", [])}

    # A residue is cut out of a chain, so its backbone N and C were bonded to the
    # neighbouring residues. Those partners have to be visible for the cut to be
    # capped; without them the fragment keeps an atom one bond short, which is
    # what produced uncapped backbone atoms on MISATO, where no protein bond
    # table ships with the coordinates.
    allowed = {a.index for a in res_atoms}
    res_heavy = [a for a in res_atoms if a.element.upper() != "H"]
    boundary: list[AtomRecord] = []
    if res_heavy:
        res_coords = np.vstack([a.coord for a in res_heavy])
        chain = res_atoms[0].chain_id
        try:
            seq = int(res_atoms[0].resseq)
        except (TypeError, ValueError):
            seq = None
        # Only a handful of atoms can be covalently bonded to a cut residue: the
        # backbone C and N of the sequence neighbours, and a disulfide partner's
        # SG. Testing those candidates keeps this cheap, rather than measuring
        # every atom in the system for every contact.
        candidates = [
            atom
            for atom in structure.atoms
            if atom.index not in allowed
            and atom.element.upper() != "H"
            and atom.chain_id == chain
            and (
                (seq is not None and abs(int(atom.resseq) - seq) == 1 and atom.name.strip().upper() in {"C", "N"})
                or atom.name.strip().upper() == "SG"
            )
        ]
        for atom in candidates:
            d = float(np.min(np.linalg.norm(res_coords - atom.coord, axis=1)))
            # 1.9 Angstrom covers a peptide C-N bond, 2.3 a disulfide S-S bond.
            limit = 2.3 if atom.name.strip().upper() == "SG" else 1.9
            if 0.4 <= d <= limit:
                boundary.append(atom)
    prot_frag = _cut_and_cap(
        res_atoms + boundary,
        all_bonds,
        prot_seeds,
        max_hops=max_hops,
        allowed_struct_indices=allowed,
    )

    payload = f"{lig_frag.smiles}|{lig_frag.formal_charge}||{prot_frag.smiles}|{prot_frag.formal_charge}"
    chem_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return FragmentPair(ligand=lig_frag, protein=prot_frag, chemistry_hash=chem_hash)
