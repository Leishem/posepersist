"""Tests for 2D layout, colour-blind-safe style, and SVG/PNG/PyMOL/CSV exports."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
from core.io import read_complex
from core.prep import prepare
from core.structure import AtomRecord, BondRecord, Structure
from core.typing import type_structure
from rules.engine import detect
from viz.batch import batch_diagrams
from viz.export import to_csv, to_png, to_pymol, to_svg
from viz.layout2d import _select_contacts, build_layout, visible_contacts, without_stacked_crowd
from viz.style import CAVEAT_TEXT, check_palette_colorblind_safe, edge_style, in_contact_group, is_water_contact, shown_contact_type


def _sample_complex() -> tuple[Structure, dict]:
    """Build a small pyridine-like ligand surrounded by 4 residues. Coordinates are Angstrom."""
    atoms = [
        # Ligand: 6-membered ring + carboxylate
        AtomRecord(0, 1, "C1", "C", "LIG", "L", 1, "", np.array([0.0, 0.0, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(1, 2, "C2", "C", "LIG", "L", 1, "", np.array([1.39, 0.0, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(2, 3, "N1", "N", "LIG", "L", 1, "", np.array([2.08, 1.20, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(3, 4, "C3", "C", "LIG", "L", 1, "", np.array([1.39, 2.40, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(4, 5, "C4", "C", "LIG", "L", 1, "", np.array([0.0, 2.40, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(5, 6, "C5", "C", "LIG", "L", 1, "", np.array([-0.69, 1.20, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(6, 7, "C6", "C", "LIG", "L", 1, "", np.array([-2.19, 1.20, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        AtomRecord(7, 8, "O1", "O", "LIG", "L", 1, "", np.array([-2.80, 2.28, 0.0]), 1.0, 0.0, "", -1, "ligand"),
        AtomRecord(8, 9, "O2", "O", "LIG", "L", 1, "", np.array([-2.80, 0.12, 0.0]), 1.0, 0.0, "", 0, "ligand"),
        # Protein partners around the ring
        AtomRecord(9, 10, "NH1", "N", "ARG", "A", 42, "", np.array([-5.2, 2.5, 0.0]), 1.0, 0.0, "", 1, "protein"),
        AtomRecord(10, 11, "OG", "O", "SER", "A", 85, "", np.array([4.5, 1.4, 0.2]), 1.0, 0.0, "", 0, "protein"),
        AtomRecord(11, 12, "CG", "C", "PHE", "A", 110, "", np.array([1.2, -3.5, 0.0]), 1.0, 0.0, "", 0, "protein"),
        AtomRecord(12, 13, "CD1", "C", "LEU", "A", 140, "", np.array([1.4, 5.8, 0.0]), 1.0, 0.0, "", 0, "protein"),
    ]
    bonds = [
        BondRecord(0, 1, 1.5),
        BondRecord(1, 2, 1.5),
        BondRecord(2, 3, 1.5),
        BondRecord(3, 4, 1.5),
        BondRecord(4, 5, 1.5),
        BondRecord(5, 0, 1.5),
        BondRecord(5, 6, 1.0),
        BondRecord(6, 7, 1.0),
        BondRecord(6, 8, 2.0),
    ]
    structure = Structure(atoms=atoms, bonds=bonds, ligand_name="LIG", source="fixture.pdb")
    report = {
        "ligand": "LIG",
        "contacts": [
            {
                "contact_id": "c1",
                "type": "salt_bridge",
                "ligand_atoms": [{"index": 7, "serial": 8, "name": "O1", "element": "O"}],
                "protein_atoms": [{"index": 9, "serial": 10, "name": "NH1", "element": "N"}],
                "residue_id": {"chain_id": "A", "resseq": 42, "icode": "", "resname": "ARG"},
                "distance": 2.9,
                "preset_flags": {"strict": True, "plip_like": True, "ds_compat": True, "candidates": True},
                "tier": "strong",
                "persistence": 0.92,
                "uncertainty": 0.05,
                "sapt_kcal_mol": -18.4,
                "ood": False,
            },
            {
                "contact_id": "c2",
                "type": "hbond",
                "ligand_atoms": [{"index": 2, "serial": 3, "name": "N1", "element": "N"}],
                "protein_atoms": [{"index": 10, "serial": 11, "name": "OG", "element": "O"}],
                "residue_id": {"chain_id": "A", "resseq": 85, "icode": "", "resname": "SER"},
                "distance": 2.8,
                "preset_flags": {"strict": True, "plip_like": True, "ds_compat": True, "candidates": True},
                "tier": "moderate",
                "persistence": 0.65,
                "uncertainty": 0.12,
                "sapt_kcal_mol": -5.1,
                "ood": False,
            },
            {
                "contact_id": "c3",
                "type": "pi_pi_t_shaped",
                "ligand_atoms": [{"index": 0, "serial": 1, "name": "C1", "element": "C"}],
                "protein_atoms": [{"index": 11, "serial": 12, "name": "CG", "element": "C"}],
                "residue_id": {"chain_id": "A", "resseq": 110, "icode": "", "resname": "PHE"},
                "distance": 4.9,
                "preset_flags": {"strict": False, "plip_like": True, "ds_compat": True, "candidates": True},
                "tier": "weak",
                "persistence": 0.40,
                "uncertainty": 0.40,
                "ood": True,
            },
            {
                "contact_id": "c4",
                "type": "vdw",
                "ligand_atoms": [{"index": 3, "serial": 4, "name": "C3", "element": "C"}],
                "protein_atoms": [{"index": 12, "serial": 13, "name": "CD1", "element": "C"}],
                "residue_id": {"chain_id": "A", "resseq": 140, "icode": "", "resname": "LEU"},
                "distance": 3.8,
                "preset_flags": {"strict": False, "plip_like": False, "ds_compat": True, "candidates": True},
                "tier": "weak",
            },
        ],
        "warnings": [],
    }
    return structure, report


def test_palette_passes_colorblind_simulation() -> None:
    report = check_palette_colorblind_safe()
    assert report["ok"] is True


def test_edge_style_encodes_tier_persistence_and_ood() -> None:
    strong = edge_style({"type": "hbond", "tier": "strong", "persistence": 1.0, "ood": False, "distance": 2.7})
    weak = edge_style({"type": "hbond", "tier": "weak", "persistence": 0.0, "ood": True, "distance": 3.8})
    assert strong.width_pt > weak.width_pt
    assert strong.opacity > weak.opacity
    assert not strong.dashed
    assert weak.dashed


def test_layout_deterministic_collision_free_and_byte_identical_svg(tmp_path: Path) -> None:
    structure, report = _sample_complex()
    layout_a = build_layout(structure, report, seed=7)
    layout_b = build_layout(structure, report, seed=7)
    assert layout_a.collision_free
    assert len(layout_a.discs) == 3  # vdw excluded by default

    svg_a = to_svg(layout_a, tmp_path / "a.svg")
    svg_b = to_svg(layout_b, tmp_path / "b.svg")
    assert svg_a == svg_b
    assert CAVEAT_TEXT in svg_a
    assert "\u2014" not in svg_a

    # Toggle vdW & DS-compatible mode & crowded collapse
    layout_vdw = build_layout(structure, report, show_vdw=True, max_residues=2, seed=7)
    assert len(layout_vdw.discs) == 2
    assert layout_vdw.collapsed_weak_count == 2

    layout_ds = build_layout(structure, report, mode="ds_compat", seed=7)
    assert len(layout_ds.discs) == 3

    png_path = to_png(layout_a, tmp_path / "out.png", dpi=120)
    image = mpimg.imread(png_path)
    ink = np.any(image[:, :, :3] < 0.93, axis=2)
    rows, cols = np.nonzero(ink)
    assert rows.size > 0
    height, width = ink.shape
    assert rows.min() < 0.08 * height
    assert rows.max() > 0.90 * height
    assert cols.min() < 0.08 * width
    assert cols.max() > 0.90 * width
    pml_path = to_pymol(report, "fixture.pdb", tmp_path / "out.pml")
    csv_path = to_csv(report, tmp_path / "out.csv")
    assert png_path.stat().st_size > 10_000
    assert "distance c_0_salt_bridge" in pml_path.read_text(encoding="utf-8")
    with csv_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert rows[0]["distance_angstrom"] == "2.900"


def test_real_pdb20_3ptb_layout_and_exports(tmp_path: Path) -> None:
    pdb_path = Path("data/raw/pdb20/3ptb.pdb")
    sdf_path = Path("data/ccd/BEN.sdf")
    if not pdb_path.is_file() or not sdf_path.is_file():
        return
    structure = read_complex(pdb_path, "BEN", ligand_sdf=sdf_path)
    prepared, _ = prepare(structure, use_propka=False)
    typed = type_structure(prepared)
    report = detect(typed, "ds_compat")
    layout = build_layout(prepared, report, mode="ds_compat", seed=7)
    assert layout.collision_free
    assert len(layout.discs) >= 2
    svg = to_svg(layout, tmp_path / "3ptb.svg")
    assert "<svg" in svg


def test_batch_diagrams_on_pdb20_subset(tmp_path: Path) -> None:
    src_3ptb = Path("data/raw/pdb20/3ptb.pdb")
    src_1bcu = Path("data/raw/pdb20/1bcu.pdb")
    if not src_3ptb.is_file() or not src_1bcu.is_file():
        return
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    shutil.copy2(src_3ptb, in_dir / "3ptb.pdb")
    shutil.copy2(src_1bcu, in_dir / "1bcu.pdb")

    summary = batch_diagrams(in_dir, out_dir, preset="ds_compat", mode="ds_compat")
    assert summary["total_files"] == 2
    assert summary["processed_ok"] == 2
    assert summary["collision_free_count"] == 2
    assert (out_dir / "batch_summary.json").is_file()
    assert (out_dir / "3ptb.svg").is_file()
    assert (out_dir / "1bcu.pml").is_file()
    assert (out_dir / "1bcu.csv").is_file()


def test_diffuse_edges_deduplicated_and_staggered() -> None:
    structure, report = _sample_complex()
    # Add duplicate hydrophobic contacts from PHE A:110 to three ligand ring carbons
    extra = [
        {
            "contact_id": f"c_hyd_{i}",
            "type": "hydrophobic",
            "ligand_atoms": [{"index": i, "serial": i + 1, "name": f"C{i+1}", "element": "C"}],
            "protein_atoms": [{"index": 11, "serial": 12, "name": "CG", "element": "C"}],
            "residue_id": {"chain_id": "A", "resseq": 110, "icode": "", "resname": "PHE"},
            "distance": 3.7 + 0.1 * i,
            "preset_flags": {"strict": True, "plip_like": True, "ds_compat": True, "candidates": True},
            "tier": "moderate",
        }
        for i in (0, 1, 3)
    ]
    report2 = dict(report, contacts=list(report["contacts"]) + extra)
    layout = build_layout(structure, report2, mode="ml", seed=7)
    phe_hyd = [e for e in layout.edges if e.residue_key == "A:110:PHE" and e.contact_type == "hydrophobic"]
    phe_pi = [e for e in layout.edges if e.residue_key == "A:110:PHE" and e.contact_type == "pi_pi_t_shaped"]
    assert phe_hyd == []
    assert len(phe_pi) == 1


def test_pi_line_starts_at_ring_center_and_groups_filter() -> None:
    structure, report = _sample_complex()
    pi = {
        "contact_id": "pi1",
        "type": "pi_pi_parallel",
        "ligand_atoms": [{"index": i, "name": "C", "element": "C", "resname": "LIG"} for i in range(6)],
        "protein_atoms": [
            {"index": 11, "name": "CG", "element": "C", "resname": "PHE"},
            {"index": 12, "name": "CD1", "element": "C", "resname": "LEU"},
            {"index": 9, "name": "NH1", "element": "N", "resname": "ARG"},
        ],
        "residue_id": {"chain_id": "A", "resseq": 110, "icode": "", "resname": "PHE"},
        "distance": 3.6,
        "preset_flags": {"strict": True, "plip_like": True, "ds_compat": True, "candidates": True},
        "tier": "moderate",
    }
    water = {
        "contact_id": "w1",
        "type": "hbond",
        "ligand_atoms": [{"index": 2, "name": "N1", "element": "N", "resname": "LIG"}],
        "protein_atoms": [{"index": 10, "name": "O", "element": "O", "resname": "HOH"}],
        "residue_id": {"chain_id": "A", "resseq": 401, "icode": "", "resname": "HOH"},
        "distance": 2.7,
        "preset_flags": {"strict": True, "plip_like": True, "ds_compat": True, "candidates": True},
        "tier": "moderate",
    }
    hydrophobic = {
        "contact_id": "hyd1",
        "type": "hydrophobic",
        "ligand_atoms": [{"index": 0, "name": "C1", "element": "C", "resname": "LIG"}],
        "protein_atoms": [{"index": 12, "name": "CD1", "element": "C", "resname": "LEU"}],
        "residue_id": {"chain_id": "A", "resseq": 140, "icode": "", "resname": "LEU"},
        "distance": 3.8,
        "preset_flags": {"strict": True, "plip_like": True, "ds_compat": True, "candidates": True},
        "tier": "moderate",
    }
    contacts = [*report["contacts"], pi, water, hydrophobic]
    layout = build_layout(structure, dict(report, contacts=contacts), mode="ml", seed=7)
    pi_edges = [edge for edge in layout.edges if edge.contact_type == "pi_pi_parallel"]
    assert len(pi_edges) == 1
    assert pi_edges[0].anchor_xy is not None
    atom = next(item for item in layout.atoms if item.rdkit_index == pi_edges[0].ligand_rdkit_index)
    ax, ay = pi_edges[0].anchor_xy
    assert (ax - atom.x) ** 2 + (ay - atom.y) ** 2 > 0.04
    svg = to_svg(layout)
    assert "<circle " in svg

    conventional = _select_contacts(contacts, mode="ml", show_weak=True, show_vdw=False, contact_group="conventional", show_water=False)
    kinds = {item["type"] for item in conventional}
    assert "hydrophobic" not in kinds
    assert "pi_pi_parallel" in kinds
    assert all(not is_water_contact(item) for item in conventional)
    with_water = _select_contacts(contacts, mode="ml", show_weak=True, show_vdw=False, contact_group="conventional", show_water=True)
    assert any(item["contact_id"] == "w1" for item in with_water)
    assert in_contact_group("pi_sigma", "conventional")
    assert in_contact_group("covalent", "conventional")
    assert in_contact_group("pi_pi_parallel", "pi contacts")
    assert not in_contact_group("pi_alkyl", "conventional")
    assert not in_contact_group("pi_alkyl", "pi contacts")
    assert in_contact_group("pi_alkyl", "weak")
    assert not in_contact_group("ch_o", "conventional")
    assert not in_contact_group("vdw", "conventional")
    kept = without_stacked_crowd(
        [
            {"type": "pi_pi_parallel", "residue_id": {"chain_id": "A", "resseq": 86, "icode": "", "resname": "TRP"}},
            {"type": "hydrophobic", "residue_id": {"chain_id": "A", "resseq": 86, "icode": "", "resname": "TRP"}},
            {"type": "pi_sigma", "residue_id": {"chain_id": "A", "resseq": 86, "icode": "", "resname": "TRP"}},
            {"type": "hydrophobic", "residue_id": {"chain_id": "A", "resseq": 295, "icode": "", "resname": "PHE"}},
        ]
    )
    kept_pairs = {(item["type"], item["residue_id"]["resseq"]) for item in kept}
    assert ("pi_pi_parallel", 86) in kept_pairs
    assert ("hydrophobic", 86) not in kept_pairs
    assert ("pi_sigma", 86) not in kept_pairs
    assert ("hydrophobic", 295) in kept_pairs


def test_disc_radius_follows_drawn_lines() -> None:
    """A residue circle uses the lines on the diagram. Radius is Angstrom."""
    structure, report = _sample_complex()
    layout = build_layout(structure, report, mode="ml", seed=7)
    for disc in layout.discs:
        drawn = sum(1 for edge in layout.edges if edge.residue_key == disc.key)
        assert drawn >= 1
        assert disc.n_contacts == drawn
        assert abs(disc.radius - min(1.35, 0.72 + 0.10 * drawn)) < 1e-9


def _ring_atoms(start: int, count: int = 6) -> list[dict]:
    """Atom references for a ring side. No units."""
    return [{"index": start + offset} for offset in range(count)]


def test_one_ring_stack_and_optional_hydrophobic_pairs() -> None:
    """A renamed atom pair is not a second pi-pi line. Distances are Angstrom."""
    residue = {"chain_id": "A", "resseq": 86, "icode": "", "resname": "TRP"}
    other = {"chain_id": "A", "resseq": 286, "icode": "", "resname": "TRP"}
    stack = {
        "contact_id": "stack",
        "type": "pi_pi_parallel",
        "rule_type": "pi_pi_parallel",
        "residue_id": residue,
        "distance": 3.89,
        "tier": "strong",
        "ligand_atoms": _ring_atoms(0),
        "protein_atoms": _ring_atoms(10),
        "preset_flags": {"strict": True, "plip_like": True, "ds_compat": True, "candidates": True},
    }
    nearer = {
        "contact_id": "near",
        "type": "pi_pi_parallel",
        "rule_type": "pi_pi_parallel",
        "residue_id": residue,
        "distance": 3.40,
        "tier": "moderate",
        "ligand_atoms": _ring_atoms(20),
        "protein_atoms": _ring_atoms(30),
        "preset_flags": {"strict": True, "plip_like": True, "ds_compat": True, "candidates": True},
    }
    pair = {
        "contact_id": "pair",
        "type": "pi_pi_parallel",
        "rule_type": "hydrophobic",
        "residue_id": residue,
        "distance": 3.60,
        "tier": "strong",
        "ligand_atoms": [{"index": 1}],
        "protein_atoms": [{"index": 11}],
        "preset_flags": {"strict": True, "plip_like": True, "ds_compat": True, "candidates": True},
    }
    other_stack = {
        "contact_id": "other",
        "type": "pi_pi_parallel",
        "rule_type": "pi_pi_parallel",
        "residue_id": other,
        "distance": 3.82,
        "tier": "strong",
        "ligand_atoms": _ring_atoms(40),
        "protein_atoms": _ring_atoms(50),
        "preset_flags": {"strict": True, "plip_like": True, "ds_compat": True, "candidates": True},
    }
    contacts = [stack, nearer, pair, other_stack]
    hidden = visible_contacts(contacts, mode="ml", show_weak=True, show_vdw=False, show_hydrophobic=False)
    hidden_ids = {item["contact_id"] for item in hidden}
    assert hidden_ids == {"stack", "other"}
    assert all(shown_contact_type(item) == "pi_pi_parallel" for item in hidden)
    shown = visible_contacts(contacts, mode="ml", show_weak=True, show_vdw=False, show_hydrophobic=True)
    by_id = {item["contact_id"]: item for item in shown}
    assert set(by_id) == {"stack", "other", "pair"}
    assert shown_contact_type(by_id["pair"]) == "hydrophobic"
