"""Read PDB, mmCIF, SDF, MOL2, and PDBQT complexes.

Coordinates are Angstrom. Occupancy and B-factors are copied from the file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from core.elements import METALS, STANDARD_AMINO_ACIDS, WATER_NAMES, element_key, normalize_element
from core.geometry import distance
from core.structure import AtomRecord, BondRecord, Structure

try:
    import gemmi
except ImportError:  # pragma: no cover - gemmi is a required dependency
    gemmi = None  # type: ignore[assignment]


class StructureReadError(ValueError):
    """Raised when a structure file cannot be interpreted. No physical units."""


def read_components(protein_path: str | Path, ligand_sdf: str | Path, ligand: str) -> Structure:
    """Read a protein PDB and a ligand SDF as one complex.

    The ligand conformer is Angstrom. Bond orders come from the SDF.
    Hydrogens in the SDF are removed so preparation can add them once.
    """
    protein = _read_pdb_like(
        Path(protein_path),
        ligand="",
        ligand_chain=None,
        ligand_resseq=None,
        model=1,
        pdbqt=False,
    )
    mol = Chem.MolFromMolFile(str(ligand_sdf), removeHs=True)
    if mol is None:
        raise StructureReadError(f"could not read ligand SDF: {ligand_sdf}")
    ligand_structure = _structure_from_rdkit(mol, ligand, Path(ligand_sdf), "ligand")
    offset = len(protein.atoms)
    for atom in ligand_structure.atoms:
        atom.index += offset
        atom.serial += offset
    for bond in ligand_structure.bonds:
        bond.i += offset
        bond.j += offset
    protein.atoms.extend(ligand_structure.atoms)
    protein.bonds.extend(ligand_structure.bonds)
    protein.ligand_name = ligand.upper()
    protein.source = str(protein_path)
    return protein


def read_complex(
    path: str | Path,
    ligand: str,
    *,
    ligand_chain: str | None = None,
    ligand_resseq: int | None = None,
    model: int = 1,
    ligand_smiles: str | None = None,
    ligand_sdf: str | Path | None = None,
    ccd_dir: str | Path | None = "data/ccd",
) -> Structure:
    """Read one complex and select a single ligand copy.

    Coordinates are Angstrom. `model` is 1-based. Altlocs keep the highest
    occupancy. PDBQT bond orders come from `ligand_smiles` or `ligand_sdf`.
    Other ligand-only PDB files use the Chemical Component Dictionary when
    `ccd_dir` contains `{resname}.sdf`, and otherwise a proximity bond order
    with a logged warning.
    """
    source = Path(path)
    if not source.is_file():
        raise StructureReadError(f"file not found: {source}")
    suffix = source.suffix.lower()
    if suffix in {".pdb", ".ent", ".pdbqt"}:
        structure = _read_pdb_like(
            source,
            ligand=ligand,
            ligand_chain=ligand_chain,
            ligand_resseq=ligand_resseq,
            model=model,
            pdbqt=suffix == ".pdbqt",
        )
    elif suffix in {".cif", ".mmcif"}:
        structure = _read_mmcif(
            source,
            ligand=ligand,
            ligand_chain=ligand_chain,
            ligand_resseq=ligand_resseq,
            model=model,
        )
    elif suffix in {".sdf", ".mol", ".sd"}:
        structure = _read_sdf_pair(source, ligand)
    elif suffix == ".mol2":
        structure = _read_mol2(source, ligand)
    else:
        raise StructureReadError(f"unsupported structure format: {suffix}")

    if ccd_dir and not ligand_smiles and not ligand_sdf:
        fetch_ccd_sdf(ligand, ccd_dir)
    template = _ligand_template(ligand, ligand_smiles, ligand_sdf, ccd_dir)
    if template is not None:
        _assign_ligand_bond_orders(structure, template)
    elif suffix == ".pdbqt":
        structure.warnings.append(
            "PDBQT has no bond orders. Pass --ligand-smiles or --ligand-sdf."
        )
    elif suffix in {".pdb", ".ent", ".cif", ".mmcif"}:
        _perceive_ligand_bonds(structure)
    return structure


def structure_from_records(
    atoms: list[AtomRecord],
    bonds: list[BondRecord],
    ligand_name: str,
    source: str = "memory",
    warnings: list[str] | None = None,
) -> Structure:
    """Wrap records already in Angstrom. No unit conversion is applied."""
    return Structure(
        atoms=atoms,
        bonds=bonds,
        ligand_name=ligand_name,
        source=source,
        warnings=list(warnings or []),
    )


def _read_pdb_like(
    path: Path,
    *,
    ligand: str,
    ligand_chain: str | None,
    ligand_resseq: int | None,
    model: int,
    pdbqt: bool,
) -> Structure:
    """Parse PDB or PDBQT text. Coordinates are Angstrom."""
    if gemmi is not None and not pdbqt:
        return _read_with_gemmi(path, ligand, ligand_chain, ligand_resseq, model, mmcif=False)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return _parse_pdb_lines(lines, path, ligand, ligand_chain, ligand_resseq, model, pdbqt)


def _read_mmcif(
    path: Path,
    *,
    ligand: str,
    ligand_chain: str | None,
    ligand_resseq: int | None,
    model: int,
) -> Structure:
    """Parse mmCIF with gemmi. Coordinates are Angstrom."""
    if gemmi is None:
        raise StructureReadError("gemmi is required to read mmCIF")
    return _read_with_gemmi(path, ligand, ligand_chain, ligand_resseq, model, mmcif=True)


def _read_with_gemmi(
    path: Path,
    ligand: str,
    ligand_chain: str | None,
    ligand_resseq: int | None,
    model: int,
    *,
    mmcif: bool,
) -> Structure:
    """Select one gemmi model. Coordinates are Angstrom."""
    try:
        doc = gemmi.read_structure(str(path))
    except Exception as exc:  # pragma: no cover - gemmi error text varies
        raise StructureReadError(str(exc)) from exc
    if len(doc) == 0:
        raise StructureReadError(f"no models in {path}")
    if model < 1 or model > len(doc):
        raise StructureReadError(f"model {model} is outside 1..{len(doc)}")
    warnings: list[str] = []
    if len(doc) > 1:
        warnings.append(f"file has {len(doc)} models; using model {model}")
    gemmi_model = doc[model - 1]
    raw: list[dict[str, Any]] = []
    for chain in gemmi_model:
        for residue in chain:
            icode = residue.seqid.icode.strip() if residue.seqid.icode else ""
            for atom in residue:
                element = normalize_element(atom.element.name if atom.element else _guess_element(atom.name))
                raw.append(
                    {
                        "name": atom.name.strip(),
                        "element": element,
                        "resname": residue.name.strip(),
                        "chain_id": chain.name.strip(),
                        "resseq": int(residue.seqid.num or 0),
                        "icode": icode,
                        "coord": np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float),
                        "occupancy": float(atom.occ),
                        "bfactor": float(atom.b_iso),
                        "altloc": (atom.altloc or " ").strip(),
                        "serial": int(atom.serial) if atom.serial else 0,
                    }
                )
    chosen, altloc_notes = _select_altlocs(raw)
    warnings.extend(altloc_notes)
    structure = _records_to_structure(chosen, path, ligand, ligand_chain, ligand_resseq, warnings)
    records = _deposit_from_gemmi(doc)
    if not mmcif:
        records.extend(_deposit_from_pdb_lines(path.read_text(encoding="utf-8", errors="replace").splitlines()))
    _store_deposit_covalent(structure, records)
    return structure


def _parse_pdb_lines(
    lines: list[str],
    path: Path,
    ligand: str,
    ligand_chain: str | None,
    ligand_resseq: int | None,
    model: int,
    pdbqt: bool,
) -> Structure:
    """Parse ATOM and HETATM records. Coordinates are Angstrom."""
    current = 1
    seen_models: set[int] = set()
    raw: list[dict[str, object]] = []
    for line in lines:
        if line.startswith("MODEL"):
            token = line[10:14].strip() or line[5:14].strip()
            current = int(token) if token.isdigit() else current
            seen_models.add(current)
            continue
        if line.startswith("ENDMDL"):
            continue
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        if seen_models and current != model:
            continue
        name = line[12:16].strip()
        altloc = line[16].strip()
        resname = line[17:20].strip()
        chain_id = line[21].strip()
        try:
            resseq = int(line[22:26])
        except ValueError:
            resseq = 0
        icode = line[26].strip()
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError as exc:
            raise StructureReadError(f"bad coordinates in {path}: {line[:60]}") from exc
        try:
            occupancy = float(line[54:60]) if line[54:60].strip() else 1.0
        except ValueError:
            occupancy = 1.0
        try:
            bfactor = float(line[60:66]) if len(line) >= 66 and line[60:66].strip() else 0.0
        except ValueError:
            bfactor = 0.0
        element = ""
        if len(line) >= 78 and not pdbqt:
            element = line[76:78].strip()
        if not element:
            element = _guess_element(name)
        serial_text = line[6:11].strip()
        serial = int(serial_text) if serial_text.isdigit() else len(raw) + 1
        raw.append(
            {
                "name": name,
                "element": normalize_element(element),
                "resname": resname,
                "chain_id": chain_id,
                "resseq": resseq,
                "icode": icode,
                "coord": np.array([x, y, z], dtype=float),
                "occupancy": occupancy,
                "bfactor": bfactor,
                "altloc": altloc,
                "serial": serial,
            }
        )
    if not raw:
        raise StructureReadError(f"no atoms read from {path}")
    chosen, notes = _select_altlocs(raw)
    warnings = list(notes)
    if len(seen_models) > 1:
        warnings.append(f"file has models {sorted(seen_models)}; using model {model}")
    structure = _records_to_structure(chosen, path, ligand, ligand_chain, ligand_resseq, warnings)
    _store_deposit_covalent(structure, _deposit_from_pdb_lines(lines))
    return structure


def _select_altlocs(raw: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Keep the highest-occupancy altloc. Coordinates stay in Angstrom."""
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in raw:
        key = (
            row["chain_id"],
            row["resseq"],
            row["icode"],
            row["name"],
            row["resname"],
        )
        groups.setdefault(key, []).append(row)
    chosen: list[dict[str, Any]] = []
    notes: list[str] = []
    for key, rows in groups.items():
        blanks = [row for row in rows if not str(row["altloc"]).strip()]
        alternates = [row for row in rows if str(row["altloc"]).strip()]
        if not alternates:
            chosen.extend(blanks or rows)
            continue
        alternates.sort(key=lambda row: (-float(row["occupancy"]), str(row["altloc"])))
        winner = alternates[0]
        if len({str(row["altloc"]) for row in alternates}) > 1:
            notes.append(
                "altloc {alt} occupancy {occ:.2f} kept for {chain}:{resseq}{icode}:{name}".format(
                    alt=winner["altloc"],
                    occ=float(winner["occupancy"]),
                    chain=key[0],
                    resseq=key[1],
                    icode=key[2],
                    name=key[3],
                )
            )
        chosen.append(winner)
        chosen.extend(blanks)
    chosen.sort(key=lambda row: int(row["serial"]))
    return chosen, notes


def _records_to_structure(
    rows: list[dict[str, Any]],
    path: Path,
    ligand: str,
    ligand_chain: str | None,
    ligand_resseq: int | None,
    warnings: list[str],
) -> Structure:
    """Assign protein, ligand, water, and metal roles. Coordinates are Angstrom."""
    ligand_copies = []
    for row in rows:
        if str(row["resname"]).upper() == ligand.upper() and str(row["resname"]).upper() not in WATER_NAMES:
            copy = (str(row["chain_id"]), int(row["resseq"]), str(row["icode"]))
            if copy not in ligand_copies:
                ligand_copies.append(copy)
    if not ligand_copies and ligand.upper() not in WATER_NAMES and ligand != "":
        raise StructureReadError(f"ligand {ligand} not found in {path}")
    selected = _pick_ligand_copy(ligand_copies, ligand_chain, ligand_resseq, warnings)
    atoms: list[AtomRecord] = []
    for index, row in enumerate(rows):
        resname = str(row["resname"]).upper()
        element = normalize_element(str(row["element"]))
        chain_id = str(row["chain_id"])
        resseq = int(row["resseq"])
        icode = str(row["icode"])
        copy = (chain_id, resseq, icode)
        if element_key(element) in METALS:
            role = "metal"
        elif resname in WATER_NAMES:
            role = "water"
        elif selected is not None and resname == ligand.upper() and copy == selected:
            role = "ligand"
        elif resname in STANDARD_AMINO_ACIDS or resname not in WATER_NAMES:
            if selected is not None and resname == ligand.upper() and copy != selected:
                role = "other"
            elif resname == ligand.upper() and selected is None:
                role = "ligand"
            else:
                role = "protein" if resname in STANDARD_AMINO_ACIDS or role_is_polymer(resname) else "other"
        else:
            role = "other"
        atoms.append(
            AtomRecord(
                index=index,
                serial=int(row["serial"]) or index + 1,
                name=str(row["name"]),
                element=element,
                resname=resname,
                chain_id=chain_id,
                resseq=resseq,
                icode=icode,
                coord=np.asarray(row["coord"], dtype=float),
                occupancy=float(row["occupancy"]),
                bfactor=float(row["bfactor"]),
                altloc=str(row["altloc"]),
                formal_charge=0,
                role=role,
            )
        )
    _reindex(atoms)
    return Structure(atoms=atoms, bonds=[], ligand_name=ligand.upper(), source=str(path), warnings=warnings)


def role_is_polymer(resname: str) -> bool:
    """Return True for standard residues. No physical units."""
    return resname.upper() in STANDARD_AMINO_ACIDS


def _pick_ligand_copy(
    copies: list[tuple[str, int, str]],
    ligand_chain: str | None,
    ligand_resseq: int | None,
    warnings: list[str],
) -> tuple[str, int, str] | None:
    """Choose one ligand residue. No physical units."""
    if not copies:
        return None
    if ligand_chain is not None or ligand_resseq is not None:
        for copy in copies:
            chain_ok = ligand_chain is None or copy[0] == ligand_chain
            seq_ok = ligand_resseq is None or copy[1] == ligand_resseq
            if chain_ok and seq_ok:
                return copy
        raise StructureReadError("requested ligand copy was not found")
    ordered = sorted(copies)
    if len(ordered) > 1:
        warnings.append(
            f"{len(ordered)} ligand copies found; using chain {ordered[0][0]} resseq {ordered[0][1]}"
        )
    return ordered[0]


def _read_sdf_pair(path: Path, ligand: str) -> Structure:
    """Read an SDF as the ligand. Coordinates are Angstrom."""
    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    mol = next((item for item in supplier if item is not None), None)
    if mol is None:
        raise StructureReadError(f"RDKit could not read {path}")
    return _structure_from_rdkit(mol, ligand, path, role="ligand")


def _read_mol2(path: Path, ligand: str) -> Structure:
    """Read a MOL2 file as the ligand. Coordinates are Angstrom."""
    mol = Chem.MolFromMol2File(str(path), removeHs=False)
    if mol is None:
        raise StructureReadError(f"RDKit could not read {path}")
    return _structure_from_rdkit(mol, ligand, path, role="ligand")


def _structure_from_rdkit(mol: Chem.Mol, ligand: str, path: Path, role: str) -> Structure:
    """Convert an RDKit mol. Conformers are Angstrom."""
    if mol.GetNumConformers() == 0:
        raise StructureReadError(f"no coordinates in {path}")
    conf = mol.GetConformer()
    atoms: list[AtomRecord] = []
    for rd_atom in mol.GetAtoms():
        pos = conf.GetAtomPosition(rd_atom.GetIdx())
        atoms.append(
            AtomRecord(
                index=rd_atom.GetIdx(),
                serial=rd_atom.GetIdx() + 1,
                name=rd_atom.GetSymbol(),
                element=normalize_element(rd_atom.GetSymbol()),
                resname=ligand.upper(),
                chain_id="L",
                resseq=1,
                icode="",
                coord=np.array([pos.x, pos.y, pos.z], dtype=float),
                occupancy=1.0,
                bfactor=0.0,
                altloc="",
                formal_charge=int(rd_atom.GetFormalCharge()),
                role=role,
            )
        )
    bonds = [
        BondRecord(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), float(bond.GetBondTypeAsDouble()))
        for bond in mol.GetBonds()
    ]
    return Structure(atoms=atoms, bonds=bonds, ligand_name=ligand.upper(), source=str(path))


def _ligand_template(
    ligand: str,
    smiles: str | None,
    sdf: str | Path | None,
    ccd_dir: str | Path | None,
) -> Chem.Mol | None:
    """Return a template mol without coordinates. No physical units."""
    if smiles:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise StructureReadError(f"could not parse ligand SMILES: {smiles}")
        return mol
    if sdf:
        supplier = Chem.SDMolSupplier(str(sdf), removeHs=False)
        mol = next((item for item in supplier if item is not None), None)
        if mol is None:
            raise StructureReadError(f"could not read ligand SDF: {sdf}")
        return mol
    if ccd_dir:
        candidate = Path(ccd_dir) / f"{ligand.upper()}.sdf"
        if candidate.is_file():
            mol = Chem.MolFromMolFile(str(candidate), removeHs=True)
            if mol is not None:
                return _without_hydrogens(mol)
    return None


def _close_pairs(atoms: list[AtomRecord], cutoff: float) -> list[tuple[int, int]]:
    """Return local indices of heavy atoms closer than cutoff Angstrom."""
    pairs = []
    for left in range(len(atoms)):
        for right in range(left + 1, len(atoms)):
            if distance(atoms[left].coord, atoms[right].coord) <= cutoff:
                pairs.append((left, right))
    return pairs


def _without_hydrogens(mol: Chem.Mol) -> Chem.Mol:
    """Drop atoms with atomic number 1. The result has no coordinates that matter."""
    editable = Chem.RWMol(mol)
    for index in range(editable.GetNumAtoms() - 1, -1, -1):
        if editable.GetAtomWithIdx(index).GetAtomicNum() == 1:
            editable.RemoveAtom(index)
    return editable.GetMol()


def _assign_ligand_bond_orders(structure: Structure, template: Chem.Mol) -> None:
    """Copy bond orders from a template onto ligand coordinates, in Angstrom."""
    ligand_atoms = [atom for atom in structure.atoms if atom.role == "ligand" and atom.element != "H"]
    if not ligand_atoms:
        structure.warnings.append("no heavy ligand atoms for bond-order assignment")
        return
    rw = Chem.RWMol()
    mapping: list[int] = []
    for atom in ligand_atoms:
        rd_atom = Chem.Atom((atom.element or "C").strip().capitalize())
        rd_atom.SetFormalCharge(int(atom.formal_charge))
        rw.AddAtom(rd_atom)
        mapping.append(atom.index)
    for left, right in _close_pairs(ligand_atoms, 2.15):
        rw.AddBond(left, right, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for rd_index, atom_index in enumerate(mapping):
        atom = structure.atoms[atom_index]
        conf.SetAtomPosition(rd_index, (float(atom.coord[0]), float(atom.coord[1]), float(atom.coord[2])))
    mol.AddConformer(conf, assignId=True)
    try:
        assigned = AllChem.AssignBondOrdersFromTemplate(_without_hydrogens(template), mol)
    except Exception as exc:
        structure.warnings.append(f"template bond-order assignment failed: {exc}")
        _perceive_ligand_bonds(structure)
        return
    try:
        Chem.SanitizeMol(assigned)
    except Exception as exc:
        structure.warnings.append(f"ligand sanitization failed after template assignment: {exc}")
    _replace_ligand_bonds(structure, assigned, mapping)


def _perceive_ligand_bonds(structure: Structure) -> None:
    """Perceive ligand bonds from distance. Coordinates are Angstrom."""
    ligand = [atom for atom in structure.atoms if atom.role == "ligand"]
    if len(ligand) < 2:
        return
    rw = Chem.RWMol()
    mapping: list[int] = []
    for atom in ligand:
        rw.AddAtom(Chem.Atom((atom.element or "C").strip().capitalize()))
        mapping.append(atom.index)
    mol = rw.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for rd_index, atom_index in enumerate(mapping):
        coord = structure.atoms[atom_index].coord
        conf.SetAtomPosition(rd_index, (float(coord[0]), float(coord[1]), float(coord[2])))
    mol.AddConformer(conf, assignId=True)
    try:
        from rdkit.Chem import rdDetermineBonds

        perceived = None
        last_error: Exception | None = None
        for charge in (0, 1, -1, 2, -2):
            trial = Chem.Mol(mol)
            try:
                rdDetermineBonds.DetermineBonds(trial, charge=charge)
                Chem.SanitizeMol(trial)
                perceived = trial
                break
            except Exception as exc:
                last_error = exc
        if perceived is None:
            raise RuntimeError(last_error)
    except Exception as exc:
        structure.warnings.append(f"ligand bond perception failed: {exc}")
        return
    structure.warnings.append(
        "ligand bond orders perceived from geometry because no CCD or reference structure was given"
    )
    _replace_ligand_bonds(structure, perceived, mapping)


def _replace_ligand_bonds(structure: Structure, mol: Chem.Mol, mapping: list[int]) -> None:
    """Store perceived ligand bonds. Bond order is dimensionless."""
    ligand_ids = set(mapping)
    structure.bonds = [bond for bond in structure.bonds if bond.i not in ligand_ids and bond.j not in ligand_ids]
    for rd_index, atom_index in enumerate(mapping):
        structure.atoms[atom_index].formal_charge = int(mol.GetAtomWithIdx(rd_index).GetFormalCharge())
    for bond in mol.GetBonds():
        i = mapping[bond.GetBeginAtomIdx()]
        j = mapping[bond.GetEndAtomIdx()]
        structure.bonds.append(BondRecord(i, j, float(bond.GetBondTypeAsDouble())))


def _guess_element(atom_name: str) -> str:
    """Guess an element symbol from a PDB atom name. No physical units."""
    letters = "".join(ch for ch in atom_name if ch.isalpha())
    if not letters:
        return "C"
    if len(letters) >= 2 and letters[0].isupper() and letters[1].islower():
        return letters[:2]
    two = letters[:2].upper()
    # CA, CB, CD, CE, CG, CZ, and CH are carbon names in amino acids, not calcium.
    if two in {"CL", "BR", "ZN", "MG", "FE", "NA", "MN", "CU", "CO", "NI", "HG", "MO"}:
        return two[0] + two[1].lower()
    return letters[0].upper()


def _download(url: str, target: Path) -> None:
    """Download one file, using certifi when it is installed. No physical units."""
    import ssl
    import urllib.request

    context = ssl.create_default_context()
    try:
        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        pass
    temporary = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url, context=context, timeout=120) as response, temporary.open("wb") as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
    temporary.replace(target)


def _atom_site(chain_id: str, resseq: int, icode: str, name: str, resname: str = "") -> dict[str, str | int]:
    """Return a residue-atom identity. No physical units."""
    return {
        "chain_id": chain_id.strip(),
        "resseq": int(resseq),
        "icode": icode.strip(),
        "name": name.strip(),
        "resname": resname.strip(),
    }


def _deposit_from_gemmi(doc: object) -> list[dict[str, object]]:
    """Read covalent connections from a gemmi structure. No physical units."""
    records: list[dict[str, object]] = []
    connections = getattr(doc, "connections", [])
    for conn in connections:
        kind = str(getattr(conn, "type", ""))
        if "Covale" not in kind and "covale" not in kind.lower():
            continue
        partner1 = conn.partner1
        partner2 = conn.partner2
        records.append(
            {
                "atom1": _atom_site(
                    str(partner1.chain_name),
                    int(partner1.res_id.seqid.num or 0),
                    str(partner1.res_id.seqid.icode or ""),
                    str(partner1.atom_name),
                    str(partner1.res_id.name),
                ),
                "atom2": _atom_site(
                    str(partner2.chain_name),
                    int(partner2.res_id.seqid.num or 0),
                    str(partner2.res_id.seqid.icode or ""),
                    str(partner2.atom_name),
                    str(partner2.res_id.name),
                ),
                "conn_type": "covale",
            }
        )
    return records


def _deposit_from_pdb_lines(lines: list[str]) -> list[dict[str, object]]:
    """Read LINK and CONECT records. No physical units."""
    records: list[dict[str, object]] = []
    serial_sites: dict[int, dict[str, str | int]] = {}
    for line in lines:
        if line.startswith("ATOM") or line.startswith("HETATM"):
            serial_text = line[6:11].strip()
            if not serial_text.isdigit():
                continue
            try:
                resseq = int(line[22:26])
            except ValueError:
                continue
            serial_sites[int(serial_text)] = _atom_site(
                line[21],
                resseq,
                line[26],
                line[12:16],
                line[17:20],
            )
            continue
        if line.startswith("LINK"):
            padded = line.ljust(57)
            try:
                resseq1 = int(padded[22:26])
                resseq2 = int(padded[52:56])
            except ValueError:
                continue
            line = padded
            records.append(
                {
                    "atom1": _atom_site(line[21], resseq1, line[26], line[12:16], line[17:20]),
                    "atom2": _atom_site(line[51], resseq2, line[56], line[42:46], line[47:50]),
                    "conn_type": "link",
                }
            )
            continue
        if line.startswith("CONECT"):
            serials: list[int] = []
            for start in range(6, 31, 5):
                token = line[start : start + 5].strip()
                if token.isdigit():
                    serials.append(int(token))
            if len(serials) < 2 or serials[0] not in serial_sites:
                continue
            origin = serial_sites[serials[0]]
            for serial in serials[1:]:
                partner = serial_sites.get(serial)
                if partner is None:
                    continue
                records.append({"atom1": origin, "atom2": partner, "conn_type": "conect"})
    return records


def _store_deposit_covalent(structure: Structure, records: list[dict[str, object]]) -> None:
    """Keep deposit covalent records on the structure. No physical units."""
    unique: list[dict[str, object]] = []
    seen: set[tuple[object, ...]] = set()
    for record in records:
        atom1 = record.get("atom1")
        atom2 = record.get("atom2")
        if not isinstance(atom1, dict) or not isinstance(atom2, dict):
            continue
        key = tuple(
            sorted(
                (
                    (atom1.get("chain_id"), atom1.get("resseq"), atom1.get("icode"), atom1.get("name")),
                    (atom2.get("chain_id"), atom2.get("resseq"), atom2.get("icode"), atom2.get("name")),
                )
            )
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(record)
    structure.metadata["deposit_covalent"] = unique


def _reindex(atoms: list[AtomRecord]) -> None:
    """Make atom.index contiguous. No physical units."""
    for index, atom in enumerate(atoms):
        atom.index = index


def fetch_ccd_sdf(resname: str, ccd_dir: str | Path) -> Path | None:
    """Download one CCD ideal SDF if it is not cached.

    The file is stored under ccd_dir. Coordinates in that SDF are Angstrom.
    Returns None when the network request fails.
    """
    destination = Path(ccd_dir)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"{resname.upper()}.sdf"
    if target.is_file() and target.stat().st_size > 0:
        return target
    url = f"https://files.rcsb.org/ligands/download/{resname.upper()}_ideal.sdf"
    try:
        _download(url, target)
    except Exception:
        if target.exists():
            target.unlink()
        return None
    return target
