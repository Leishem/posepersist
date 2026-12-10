"""I/O, altloc, and preparation checks. Coordinates are Angstrom."""

from pathlib import Path

from core.io import read_complex
from core.prep import format_pdb_atom_name, nonbonded_h_clashes, prepare
from core.typing import type_structure
from rules.engine import detect
from rules.schema import validate_report

_PDB = """\
ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  GLY A   1       1.450   0.000   0.000  1.00 20.00           C
ATOM      3  C   GLY A   1       2.000   1.200   0.000  1.00 20.00           C
ATOM      4  O   GLY A   1       1.400   2.200   0.000  1.00 20.00           O
ATOM      5  N  AGLY A   2       3.200   1.400   0.000  0.25 20.00           N
ATOM      6  N  BGLY A   2       3.200   1.400   0.200  0.75 20.00           N
ATOM      7  CA  GLY A   2       4.200   2.400   0.200  1.00 20.00           C
ATOM      8  C   GLY A   2       5.500   2.000   0.200  1.00 20.00           C
ATOM      9  O   GLY A   2       5.700   0.800   0.200  1.00 20.00           O
HETATM   10  O   HOH A   3       8.000   8.000   8.000  1.00 20.00           O
HETATM   11  O   LIG B   1      12.000   5.000   0.000  1.00 20.00           O
HETATM   12  C   LIG B   1      13.300   5.000   0.000  1.00 20.00           C
END
"""


def test_pdb_atom_names_are_four_characters() -> None:
    assert format_pdb_atom_name("CA") == " CA "
    assert format_pdb_atom_name("N") == " N  "
    assert format_pdb_atom_name("ND1") == " ND1"
    assert format_pdb_atom_name("1HG") == "1HG "
    assert all(len(format_pdb_atom_name(name)) == 4 for name in ("CA", "N", "ND1", "1HG"))


def test_altloc_keeps_highest_occupancy(tmp_path: Path) -> None:
    path = tmp_path / "alt.pdb"
    path.write_text(_PDB, encoding="utf-8")
    structure = read_complex(path, "LIG")
    notes = " ".join(structure.warnings)
    assert "altloc B" in notes
    nitrogens = [
        atom
        for atom in structure.atoms
        if atom.resseq == 2 and atom.name.strip() == "N" and atom.element == "N"
    ]
    assert len(nitrogens) == 1
    assert abs(float(nitrogens[0].coord[2]) - 0.2) < 1e-6
    assert any(atom.role == "ligand" for atom in structure.atoms)
    assert any(atom.role == "water" for atom in structure.atoms)


def test_insertion_code_round_trip(tmp_path: Path) -> None:
    text = _PDB.replace("GLY A   1", "GLY A   1A", 1)
    path = tmp_path / "ins.pdb"
    path.write_text(text, encoding="utf-8")
    structure = read_complex(path, "LIG")
    first = next(atom for atom in structure.atoms if atom.name.strip() == "N" and atom.resseq == 1)
    assert first.icode.strip() == "A"


def test_prep_adds_hydrogens_without_new_clashes(tmp_path: Path) -> None:
    path = tmp_path / "prep.pdb"
    path.write_text(_PDB, encoding="utf-8")
    structure = read_complex(path, "LIG")
    prepared, log = prepare(structure, use_propka=False)
    assert any(atom.element == "H" for atom in prepared.atoms)
    assert nonbonded_h_clashes(prepared, 1.5) == []
    charged = [row for row in log["states_chosen"] if row["resname"] in {"ASP", "GLU", "LYS", "ARG"}]
    assert charged == []
    typed = type_structure(prepared)
    report = detect(typed, "strict")
    assert validate_report(report) == []


def test_standard_his_state_is_logged(tmp_path: Path) -> None:
    text = """\
ATOM      1  N   HIS A   1       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  HIS A   1       1.450   0.000   0.000  1.00 20.00           C
ATOM      3  C   HIS A   1       2.000   1.400   0.000  1.00 20.00           C
ATOM      4  O   HIS A   1       1.200   2.300   0.000  1.00 20.00           O
ATOM      5  CB  HIS A   1       1.800  -1.000   1.000  1.00 20.00           C
ATOM      6  CG  HIS A   1       2.800  -2.000   0.500  1.00 20.00           C
ATOM      7  ND1 HIS A   1       3.900  -1.800  -0.200  1.00 20.00           N
ATOM      8  CD2 HIS A   1       3.100  -3.200   0.800  1.00 20.00           C
ATOM      9  CE1 HIS A   1       4.800  -2.800  -0.300  1.00 20.00           C
ATOM     10  NE2 HIS A   1       4.300  -3.700   0.300  1.00 20.00           N
HETATM   11  O   LIG B   1       8.000   0.000   0.000  1.00 20.00           O
END
"""
    path = tmp_path / "his.pdb"
    path.write_text(text, encoding="utf-8")
    structure = read_complex(path, "LIG")
    _prepared, log = prepare(structure, use_propka=False)
    his = [row for row in log["states_chosen"] if row["resname"] == "HIS"]
    assert his
    assert his[0]["state"] == "HIE"
    assert his[0]["source"] == "standard_pH_7.4"
