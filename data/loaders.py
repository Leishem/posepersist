"""One read API for complexes, trajectories, and dimers.

Coordinates are Angstrom. SAPT components are kcal/mol. Negative dimer
energies are attractive, which is the DES sign. Affinity columns are removed
before a table is returned.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from core.io import read_complex, read_components
from core.misato_naming import (
    decode_atoms,
    formal_charge_for_type,
    is_aromatic_type,
    is_halogen_type,
    misato_bonds,
    misato_ligand_charges,
)
from core.prep import prepare
from core.structure import AtomRecord, BondRecord, Structure

from data.affinity import drop_affinity_columns, is_affinity_name
from data.paths import DES5M, DES370K, MISATO, PLINDER, POSEBUSTERS

_ELEMENT_BY_NUMBER = {
    1: "H",
    6: "C",
    7: "N",
    8: "O",
    9: "F",
    15: "P",
    16: "S",
    17: "CL",
    35: "BR",
    53: "I",
}


def get_complex(system_id: str, *, use_propka: bool = False) -> Structure:
    """Return one prepared complex. Coordinates are Angstrom.

    `system_id` is `misato:<pdb>`, `posebusters:<pdb>_<ligand>`, or
    `plinder:<system>`. Preparation does not call PROPKA unless asked.
    """
    kind, key = _split_id(system_id)
    if kind == "posebusters":
        structure = _posebusters_structure(key)
    elif kind == "misato":
        structure = _misato_structure(key, frame=0)
    elif kind == "plinder":
        structure = _plinder_structure(key)
    else:
        raise KeyError(system_id)
    prepared, _log = prepare(structure, use_propka=use_propka)
    return prepared


def get_trajectory(
    system_id: str,
    stride: int = 1,
    *,
    frame: int | None = None,
    path: Path | None = None,
) -> dict[str, object]:
    """Return MISATO frames and the atom table.

    `stride` counts frames. `frame` reads one frame instead. Coordinates are
    Angstrom, stored here as float32. Affinity datasets are not copied out.
    """
    if stride < 1:
        raise ValueError("stride counts frames and must be at least 1")
    kind, key = _split_id(system_id) if ":" in system_id else ("misato", system_id)
    if kind != "misato":
        raise KeyError(system_id)
    import h5py

    source = Path(path) if path is not None else MISATO / "MD.hdf5"
    with h5py.File(source, "r") as handle:
        group = handle[key.upper()]
        dataset = group["trajectory_coordinates"]
        if frame is None:
            coordinates = np.asarray(dataset[::stride], dtype=np.float32)
        else:
            coordinates = np.asarray(dataset[frame : frame + 1], dtype=np.float32)
        topology = {
            name: np.asarray(group[name][()])
            for name in group
            if name != "trajectory_coordinates" and not is_affinity_name(name)
        }
    return {"coordinates": coordinates, "topology": topology}


def get_dimer(dimer_id: str, *, dataset: str = "des370k") -> dict[str, object]:
    """Return one DES dimer geometry and its SAPT components.

    Coordinates are Angstrom. Component values are kcal/mol. The DES sign is
    kept: a negative component is attractive. `dimer_id` is the geom_id.
    """
    root, archive_name = (DES370K, "DES370K.zip") if dataset == "des370k" else (DES5M, "DESS5M.zip")
    archive = root / archive_name
    if not archive.is_file():
        raise FileNotFoundError(archive)
    with zipfile.ZipFile(archive) as handle:
        table_name = _csv_name(handle, dataset)
        frame = _read_dimer_row(handle, table_name, dimer_id)
    record = dimer_record(frame)
    record["dataset"] = dataset
    return record


def read_table(path: Path) -> pd.DataFrame:
    """Read a parquet or csv table with affinity columns removed."""
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    keep = drop_affinity_columns([str(column) for column in frame.columns])
    return frame.loc[:, keep]


def _split_id(system_id: str) -> tuple[str, str]:
    """Split `kind:key`. No physical units."""
    if ":" not in system_id:
        raise KeyError(system_id)
    kind, key = system_id.split(":", 1)
    return kind, key


def _posebusters_structure(key: str) -> Structure:
    """Read one benchmark complex. Coordinates are Angstrom."""
    folder = POSEBUSTERS / "cases" / key
    protein = folder / f"{key}_protein.pdb"
    ligand = folder / f"{key}_ligand.sdf"
    if not protein.is_file():
        _extract_posebusters_case(key, folder)
    ligand_name = key.split("_", 1)[1]
    return read_components(protein, ligand, ligand_name)


def _extract_posebusters_case(key: str, folder: Path) -> None:
    """Pull one case out of the Zenodo zip. Coordinates in the files are Angstrom."""
    from data.paths import RAW

    archive = RAW / "posebusters_paper_data.zip"
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        for suffix in ("protein.pdb", "ligand.sdf"):
            member = f"posebusters_benchmark_set/{key}/{key}_{suffix}"
            target = folder / f"{key}_{suffix}"
            target.write_bytes(handle.read(member))


def _add_misato_bonds(structure: Structure, type_codes: list[int]) -> None:
    """Attach the bond graph to a MISATO structure. Coordinates are Angstrom.

    Bond orders are dimensionless. MISATO ships no bond table for the protein or
    the ligand, and without one three things go wrong: `core.prep` sees aromatic
    carbons that appear to have spare valence and adds hydrogens that do not
    exist, an acceptor has no bonded neighbour so the hydrogen-bond angle at the
    acceptor cannot be evaluated, and a QM fragment cut has no connectivity to
    cut along. Connectivity therefore comes from covalent radii and aromaticity
    from the AMBER atom type, which is linear in the atom count. A combinatorial
    bond-order search is not used: it is unbounded in cost on a system this
    size, and it would guess chemistry the force-field types already state.
    """
    if len(structure.atoms) < 2:
        return
    coords = np.vstack([atom.coord for atom in structure.atoms])
    elements = [atom.element for atom in structure.atoms]
    codes = [type_codes[atom.index] for atom in structure.atoms]
    for i, j, order in misato_bonds(coords, elements, codes):
        structure.bonds.append(
            BondRecord(structure.atoms[i].index, structure.atoms[j].index, float(order))
        )

    # A charged ligand group is only recognisable once the bonds are known, and
    # `core.typing` needs the charge to build an ionic centre, without which a
    # salt bridge to the protein cannot be detected.
    ligand = [atom for atom in structure.atoms if atom.role == "ligand"]
    if len(ligand) < 2:
        return
    offset = ligand[0].index
    lig_elements = [atom.element for atom in ligand]
    lig_codes = [type_codes[atom.index] for atom in ligand]
    lig_bonds = [
        (bond.i - offset, bond.j - offset, bond.order)
        for bond in structure.bonds
        if bond.i >= offset and bond.j >= offset
    ]
    for position, charge in misato_ligand_charges(lig_elements, lig_codes, lig_bonds).items():
        ligand[position].formal_charge = int(charge)


def structure_from_misato_group(group: object, pdb_id: str, frame: int = 0) -> Structure:
    """Build one complex from an open MISATO group. Coordinates are Angstrom.

    `atoms_number` is the atomic number. `atoms_element` is a different code
    and is used only when `atoms_number` is absent. `frame` counts frames.
    """
    import h5py

    if not isinstance(group, h5py.Group):
        raise TypeError("MISATO group is required")
    coordinates = np.asarray(group["trajectory_coordinates"][frame], dtype=float)
    number_name = "atoms_number" if "atoms_number" in group else "atoms_element"
    elements = [_as_text(item) for item in np.asarray(group[number_name]).reshape(-1)]
    type_name = "atoms_type" if "atoms_type" in group else number_name
    names = [_as_text(item) for item in np.asarray(group[type_name]).reshape(-1)]
    if "atoms_residue" in group:
        residues = [_as_text(item) for item in np.asarray(group["atoms_residue"]).reshape(-1)]
    else:
        residues = ["UNK"] * len(elements)
    if "molecules_begin_atom_index" in group:
        starts = [int(item) for item in np.asarray(group["molecules_begin_atom_index"]).reshape(-1)]
    else:
        starts = [0]
    atoms = misato_atoms(elements, names, residues, starts, coordinates)
    ligand_name = next((atom.resname for atom in atoms if atom.role == "ligand"), "LIG")
    structure = Structure(atoms=atoms, bonds=[], ligand_name=ligand_name, source=f"misato:{pdb_id}")
    # MISATO ships no bond table. Ligand rings, ligand aromaticity, and the
    # topological symmetry classes all need one.
    _add_misato_bonds(structure, [_as_int(value) for value in names])
    return structure


def _misato_structure(pdb_id: str, frame: int) -> Structure:
    """Build a complex from one MISATO frame. Coordinates are Angstrom."""
    trajectory = get_trajectory(f"misato:{pdb_id}", frame=frame)
    coordinates = np.asarray(trajectory["coordinates"])
    if len(coordinates) != 1:
        raise IndexError(frame)
    topology = trajectory["topology"]
    if not isinstance(topology, dict):
        raise TypeError("MISATO topology is not a field map")
    number_field = topology["atoms_number"] if "atoms_number" in topology else topology["atoms_element"]
    elements = [_as_text(item) for item in np.asarray(number_field).reshape(-1)]
    names = [_as_text(item) for item in np.asarray(topology.get("atoms_type", elements)).reshape(-1)]
    residue_source = topology.get("atoms_residue", ["UNK"] * len(elements))
    residues = [_as_text(item) for item in np.asarray(residue_source).reshape(-1)]
    starts = [int(item) for item in np.asarray(topology.get("molecules_begin_atom_index", [0])).reshape(-1)]
    atoms = misato_atoms(elements, names, residues, starts, coordinates[0])
    ligand_name = next((atom.resname for atom in atoms if atom.role == "ligand"), "LIG")
    structure = Structure(atoms=atoms, bonds=[], ligand_name=ligand_name, source=f"misato:{pdb_id}")
    _add_misato_bonds(structure, [_as_int(value) for value in names])
    return structure


def _plinder_structure(system_id: str) -> Structure:
    """Read a PLINDER system from a cached PDB. Coordinates are Angstrom."""
    pdb_id = system_id.split("__", 1)[0].lower()
    path = PLINDER / "pdb" / f"{pdb_id}.pdb"
    if not path.is_file():
        from data.download.http_fetch import download

        path.parent.mkdir(parents=True, exist_ok=True)
        download(f"https://files.rcsb.org/download/{pdb_id}.pdb", path)
    ligand = system_id.split("__")[-1][:3]
    return read_complex(path, ligand)


def _atom_name(name: str, element: str) -> str:
    """Prefer a PDB-like name. No physical units."""
    cleaned = name.strip()
    if cleaned and cleaned[0].isalpha():
        return cleaned[:4]
    return _element_symbol(element)[:4]


def _element_symbol(value: str) -> str:
    """Return an element symbol. No physical units."""
    text = value.strip().upper()
    if text.isdigit():
        number = int(text)
        if number in _ELEMENT_BY_NUMBER:
            return _ELEMENT_BY_NUMBER[number]
        if 1 <= number <= 118:
            from rdkit.Chem import GetPeriodicTable

            return GetPeriodicTable().GetElementSymbol(number).upper()
        return "X"
    if text in _ELEMENT_BY_NUMBER.values():
        return text
    return text[:2] if text else "X"


def _as_text(value: object) -> str:
    """Decode an HDF5 scalar to text. No physical units."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _csv_name(handle: zipfile.ZipFile, dataset: str) -> str:
    """Find the energies CSV inside a DES archive. No physical units."""
    suffix = "DES370K.csv" if dataset == "des370k" else "DES5M.csv"
    matches = [name for name in handle.namelist() if name.endswith(suffix)]
    if not matches:
        raise FileNotFoundError(suffix)
    return matches[0]


def _read_dimer_row(handle: zipfile.ZipFile, table_name: str, dimer_id: str) -> pd.Series:
    """Return one CSV row. Energy columns in that row are kcal/mol."""
    with handle.open(table_name) as raw:
        frame = pd.read_csv(raw, chunksize=200_000)
        for chunk in frame:
            if "geom_id" in chunk.columns:
                mask = chunk["geom_id"].astype(str) == str(dimer_id)
            else:
                mask = chunk.astype(str).eq(str(dimer_id)).any(axis=1)
            if bool(mask.any()):
                return chunk.loc[mask].iloc[0]
    raise KeyError(dimer_id)


def dimer_record(frame: pd.Series) -> dict[str, object]:
    """Turn one DES row into monomers, coordinates, and SAPT components.

    Coordinates are Angstrom. SAPT values are kcal/mol and keep the published
    sign, so a negative value is attractive. Affinity columns are omitted.
    """
    kept = frame[drop_affinity_columns([str(column) for column in frame.index])]
    coords_a, coords_b = _split_xyz(kept)
    elements = str(kept["elements"]).split() if "elements" in kept.index else []
    n_a = int(coords_a.shape[0])
    energies = {
        str(column): float(kept[column])
        for column in kept.index
        if str(column).lower().startswith("sapt_") and _is_number(kept[column])
    }
    return {
        "id": _text(kept, ("geom_id",)),
        "system_id": _text(kept, ("system_id",)),
        "group_id": _text(kept, ("group_id",)),
        "monomer_a": _text(kept, ("smiles0", "molecule_a", "monomer_a", "mol_a", "name_a")),
        "monomer_b": _text(kept, ("smiles1", "molecule_b", "monomer_b", "mol_b", "name_b")),
        "charge_a": _optional_int(kept, "charge0"),
        "charge_b": _optional_int(kept, "charge1"),
        "coordinates_a": coords_a,
        "coordinates_b": coords_b,
        "elements_a": elements[:n_a],
        "elements_b": elements[n_a:],
        "sapt_kcal_mol": energies,
    }


def _as_int(value: object) -> int:
    """Read one MISATO integer code. No physical units."""
    text = _as_text(value).strip()
    if not text:
        raise ValueError("empty MISATO code")
    return int(float(text))


def misato_atoms(
    elements: list[str],
    names: list[str],
    residues: list[str],
    starts: list[int],
    coordinates: np.ndarray,
) -> list[AtomRecord]:
    """Build atom records for one MISATO frame.

    Coordinates are Angstrom. `elements` holds `atoms_number` values, which are
    atomic numbers. `names` holds `atoms_type` codes and `residues` holds
    `atoms_residue` codes. Both are integer codes, decoded through
    `core.misato_naming` into residue names, PDB atom names, and AMBER atom
    types, so that the name-driven chemistry tables in `core.elements` and
    `core.typing` apply to MISATO exactly as they do to a PDB entry.

    `starts` is `molecules_begin_atom_index`. The last start inside the atom
    list is the ligand start. Earlier starts are separate protein molecules and
    receive chain ids A, B, C, and so on.

    Protein formal charges are left at zero because `core.typing` assigns them
    per residue from `RESIDUE_FORMAL_CHARGE`. Ligand charges come from the GAFF
    atom type, which marks only quaternary nitrogen reliably, and are in units
    of e.
    """
    n_atoms = len(elements)
    if coordinates.shape[0] != n_atoms:
        raise ValueError("MISATO coordinates and atom table have different lengths")
    interior = [int(value) for value in starts if 0 <= int(value) < n_atoms]
    if not interior or interior[0] != 0:
        interior = [0, *[value for value in interior if value != 0]]
    if len(interior) == 1:
        ligand_start = n_atoms
        protein_starts = [0]
    else:
        ligand_start = interior[-1]
        protein_starts = interior[:-1]

    residue_codes = [_as_int(value) for value in residues]
    type_codes = [_as_int(value) for value in names]
    decoded = decode_atoms(residue_codes, type_codes, ligand_start)

    # Number residues from 1 within each chain, following file order.
    resseq_by_atom = [0] * n_atoms
    seen: dict[str, dict[int, int]] = {}
    for index in range(n_atoms):
        chain = "L" if index >= ligand_start else _protein_chain(index, protein_starts, ligand_start)
        per_chain = seen.setdefault(chain, {})
        rid = decoded.residue_ids[index]
        if rid not in per_chain:
            per_chain[rid] = len(per_chain) + 1
        resseq_by_atom[index] = per_chain[rid]

    atoms: list[AtomRecord] = []
    for index, element in enumerate(elements):
        role = "ligand" if index >= ligand_start else "protein"
        chain_id = "L" if role == "ligand" else _protein_chain(index, protein_starts, ligand_start)
        amber = decoded.amber_types[index]
        flags: set[str] = set()
        if amber:
            flags.add(f"amber:{amber}")
        if is_aromatic_type(type_codes[index]):
            flags.add("aromatic_type")
        if is_halogen_type(type_codes[index]):
            flags.add("halogen")
        charge = 0
        if role == "ligand":
            charge = int(round(formal_charge_for_type(type_codes[index])))
        atoms.append(
            AtomRecord(
                index=index,
                serial=index + 1,
                name=decoded.atom_names[index] or _element_symbol(element)[:4],
                element=_element_symbol(element),
                resname=decoded.resnames[index] or ("LIG" if role == "ligand" else "UNK"),
                chain_id=chain_id,
                resseq=resseq_by_atom[index],
                icode="",
                coord=np.asarray(coordinates[index], dtype=float),
                occupancy=1.0,
                bfactor=0.0,
                altloc="",
                formal_charge=charge,
                role=role,
                flags=flags,
            )
        )
    return atoms



def _text(frame: pd.Series, candidates: tuple[str, ...]) -> str:
    """Return the first present text column. No physical units."""
    folded = {str(column).lower(): column for column in frame.index}
    for name in candidates:
        column = folded.get(name)
        if column is not None:
            return str(frame[column])
    return ""


def _split_xyz(frame: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Split the DES `xyz` field into monomer A and monomer B.

    Values are Angstrom, ordered x, y, z. `natoms0` is the atom count of
    monomer A. A missing coordinate field returns two empty arrays.
    """
    if "xyz" not in frame.index:
        empty = np.zeros((0, 3), dtype=float)
        return empty, empty
    numbers = np.fromstring(str(frame["xyz"]).replace(",", " "), sep=" ")
    if numbers.size == 0 or numbers.size % 3 != 0:
        empty = np.zeros((0, 3), dtype=float)
        return empty, empty
    coords = numbers.reshape(-1, 3)
    n_a = int(frame["natoms0"]) if "natoms0" in frame.index and _is_number(frame["natoms0"]) else int(coords.shape[0])
    n_a = max(0, min(n_a, int(coords.shape[0])))
    return coords[:n_a], coords[n_a:]


def _optional_int(frame: pd.Series, column: str) -> int | None:
    """Return an elementary charge, or None when the column is absent."""
    if column not in frame.index or not _is_number(frame[column]):
        return None
    return int(frame[column])


def _protein_chain(index: int, protein_starts: list[int], ligand_start: int) -> str:
    """Return the chain id of one protein atom. The id is not a physical unit."""
    chain_index = 0
    for start_index, start in enumerate(protein_starts):
        end = protein_starts[start_index + 1] if start_index + 1 < len(protein_starts) else ligand_start
        if start <= index < end:
            chain_index = start_index
            break
    if chain_index < 26:
        return chr(ord("A") + chain_index)
    return f"P{chain_index}"


_RESIDUE_BY_COMPOSITION = {
    (2, 1, 1, 0): "GLY",
    (3, 1, 1, 0): "ALA",
    (3, 1, 2, 0): "SER",
    (3, 1, 1, 1): "CYS",
    (4, 1, 2, 0): "THR",
    (4, 2, 2, 0): "ASN",
    (4, 1, 3, 0): "ASP",
    (5, 1, 1, 1): "MET",
    (5, 2, 2, 0): "GLN",
    (5, 1, 3, 0): "GLU",
    (6, 2, 1, 0): "LYS",
    (6, 3, 1, 0): "HIS",
    (6, 4, 1, 0): "ARG",
    (9, 1, 1, 0): "PHE",
    (9, 1, 2, 0): "TYR",
    (11, 2, 1, 0): "TRP",
}
_HEAVY_BOND_A = 1.9


def _split_merged_residues(atoms: list[AtomRecord]) -> None:
    """Give each backbone carbonyl its own residue number.

    A repeated MISATO residue code can cover two identical amino acids.
    Carbonyl distances are Angstrom. Ligand atoms keep their residue number.
    """
    grouped: dict[tuple[str, int], list[AtomRecord]] = {}
    order: list[tuple[str, int]] = []
    for atom in atoms:
        if atom.role != "protein":
            continue
        key = (atom.chain_id, atom.resseq)
        if key not in grouped:
            order.append(key)
            grouped[key] = []
        grouped[key].append(atom)
    next_number: dict[str, int] = {}
    for key in order:
        chain = key[0]
        pieces = _pieces_by_carbonyl(grouped[key])
        if len(pieces) > 1 and not all(_piece_has_backbone(piece) for piece in pieces):
            pieces = [grouped[key]]
        for piece in pieces:
            next_number[chain] = next_number.get(chain, 0) + 1
            for atom in piece:
                atom.resseq = next_number[chain]


def _piece_has_backbone(atoms: list[AtomRecord]) -> bool:
    """Return whether a piece still has a backbone nitrogen and carbonyl oxygen.

    Counts are heavy atoms. A split that drops the backbone is rejected.
    """
    elements = {atom.element for atom in atoms if atom.element != "H"}
    heavy = sum(1 for atom in atoms if atom.element != "H")
    return "N" in elements and "O" in elements and 4 <= heavy <= 14


def _pieces_by_carbonyl(atoms: list[AtomRecord]) -> list[list[AtomRecord]]:
    """Split one atom run on backbone carbonyl carbons. Distances are Angstrom."""
    carbonyls = [atom for atom in atoms if atom.element == "C" and _is_backbone_carbonyl(atom, atoms)]
    if len(carbonyls) <= 1:
        return [atoms]
    pieces: dict[int, list[AtomRecord]] = {id(carbon): [] for carbon in carbonyls}
    for atom in atoms:
        nearest = min(carbonyls, key=lambda carbon: float(np.linalg.norm(atom.coord - carbon.coord)))
        pieces[id(nearest)].append(atom)
    return [pieces[id(carbon)] for carbon in carbonyls]


def _is_backbone_carbonyl(carbon: AtomRecord, atoms: list[AtomRecord]) -> bool:
    """Return whether a carbon is a backbone carbonyl. Distances are Angstrom.

    The backbone carbon has one double-bonded oxygen. The next residue nitrogen,
    when it is in this atom run, also has its own alpha carbon nearby. A
    side-chain amide nitrogen does not. A carboxylate carbon has two oxygens.
    """
    oxygens = []
    nitrogens = []
    carbons = 0
    for other in atoms:
        if other is carbon:
            continue
        distance = float(np.linalg.norm(carbon.coord - other.coord))
        if other.element == "O" and distance <= 1.32:
            oxygens.append(other)
        elif other.element == "N" and distance <= 1.5:
            nitrogens.append(other)
        elif other.element == "C" and distance <= 1.65:
            carbons += 1
    if len(oxygens) != 1 or carbons < 1:
        return False
    for nitrogen in nitrogens:
        other_carbon = False
        for candidate in atoms:
            if candidate is carbon or candidate.element != "C":
                continue
            if float(np.linalg.norm(nitrogen.coord - candidate.coord)) <= 1.6:
                other_carbon = True
                break
        if not other_carbon:
            return False
    return True


def _name_residues_from_composition(atoms: list[AtomRecord]) -> None:
    """Replace integer residue labels with standard amino-acid names.

    Counts are heavy atoms. Distances used to separate proline from valine,
    and leucine from isoleucine, are Angstrom. A ligand residue is left unchanged.
    """
    groups: dict[tuple[str, int], list[AtomRecord]] = {}
    for atom in atoms:
        if atom.role != "protein" or atom.resname != "UNK":
            continue
        groups.setdefault((atom.chain_id, atom.resseq), []).append(atom)
    for group in groups.values():
        name = _composition_name(group)
        if not name:
            continue
        for atom in group:
            atom.resname = name


def _composition_name(atoms: list[AtomRecord]) -> str:
    """Return a standard residue name, or an empty string when the count is unknown.

    The count key is carbon, nitrogen, oxygen, sulfur among heavy atoms.
    Neighbor distances are Angstrom.
    """
    heavy = [atom for atom in atoms if atom.element != "H"]
    if not heavy:
        return ""
    counts = {"C": 0, "N": 0, "O": 0, "S": 0}
    for atom in heavy:
        if atom.element in counts:
            counts[atom.element] += 1
    key = (counts["C"], counts["N"], counts["O"], counts["S"])
    if key == (5, 1, 1, 0):
        return "PRO" if _nitrogen_carbon_neighbors(heavy) >= 2 else "VAL"
    if key == (6, 1, 1, 0):
        return "ILE" if _branch_is_near_nitrogen(heavy) else "LEU"
    return _RESIDUE_BY_COMPOSITION.get(key, "")


def _nitrogen_carbon_neighbors(heavy: list[AtomRecord]) -> int:
    """Count carbons within a bond of the residue nitrogen. The cutoff is Angstrom."""
    nitrogen = next((atom for atom in heavy if atom.element == "N"), None)
    if nitrogen is None:
        return 0
    return sum(1 for atom in heavy if atom.element == "C" and _close(nitrogen, atom))


def _branch_is_near_nitrogen(heavy: list[AtomRecord]) -> bool:
    """Return whether a three-carbon branch sits next to the backbone nitrogen.

    Isoleucine branches at CB, close to the nitrogen. Leucine branches at CG.
    Distances are Angstrom.
    """
    nitrogen = next((atom for atom in heavy if atom.element == "N"), None)
    carbons = [atom for atom in heavy if atom.element == "C"]
    if nitrogen is None:
        return False
    branched = [atom for atom in carbons if sum(1 for other in carbons if other is not atom and _close(atom, other)) >= 3]
    if not branched:
        return False
    nearest = min(float(np.linalg.norm(atom.coord - nitrogen.coord)) for atom in branched)
    return nearest < 3.0


def _close(left: AtomRecord, right: AtomRecord) -> bool:
    """Return whether two heavy atoms are within a bond. The cutoff is Angstrom."""
    return float(np.linalg.norm(left.coord - right.coord)) <= _HEAVY_BOND_A


def _residue_fields(residue: str, role: str) -> tuple[str, int]:
    """Return a residue name and residue sequence number.

    The sequence number is the PDB resseq, dimensionless. An integer field is
    that resseq. Residue 0 is the small-molecule ligand in MISATO and becomes
    resseq 1 on chain L. A text field is a residue name. The name is not a unit.
    """
    text = residue.strip()
    if text.lstrip("-").isdigit():
        number = int(text)
        if role == "ligand":
            return "LIG", 1 if number == 0 else number
        return "UNK", number if number != 0 else 1
    if role == "ligand":
        return (text[:3] or "LIG"), 1
    return (text[:3] or "UNK"), 1


def _is_number(value: object) -> bool:
    """Return whether a cell is numeric. No physical units."""
    try:
        float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return True
