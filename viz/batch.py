"""Batch diagram generation for a folder of protein-ligand complexes.

Coordinates are Angstrom. Supports SVG, 600 dpi PNG, PyMOL .pml, and CSV.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from core.elements import METALS, STANDARD_AMINO_ACIDS, WATER_NAMES
from core.io import read_complex
from core.prep import prepare
from core.typing import type_structure
from rules.engine import PRESETS, detect

from viz.export import to_csv, to_png, to_pymol, to_svg
from viz.layout2d import build_layout

_EXCLUDED_RESNAMES = STANDARD_AMINO_ACIDS | WATER_NAMES | METALS | {"SO4", "PO4", "GOL", "EDO", "DMS", "ACE", "NME"}
_SUPPORTED_SUFFIXES = {".pdb", ".ent", ".cif", ".mmcif"}


def infer_ligand_name(structure_path: Path) -> str | None:
    """Pick the largest non-solvent, non-protein HETATM residue name in a PDB/mmCIF.

    Returns None when no candidate ligand residue is found. No physical units.
    """
    counts: Counter[str] = Counter()
    suffix = structure_path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        import gemmi

        doc = gemmi.cif.read_file(str(structure_path))
        st = gemmi.make_structure_from_block(doc.sole_block())
        for chain in st[0]:
            for res in chain:
                name = res.name.strip().upper()
                if name and name not in _EXCLUDED_RESNAMES:
                    counts[name] += len(res)
    else:
        for line in structure_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("HETATM") and len(line) >= 20:
                name = line[17:20].strip().upper()
                if name and name not in _EXCLUDED_RESNAMES:
                    counts[name] += 1
    if not counts:
        return None
    return counts.most_common(1)[0][0]


def batch_diagrams(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    ligand: str | None = None,
    preset: str = "ds_compat",
    mode: str = "ds_compat",
    ccd_dir: str | Path | None = "data/ccd",
    use_propka: bool = False,
    show_weak: bool = True,
    show_vdw: bool = False,
    max_residues: int | None = 15,
    seed: int = 7,
    write_png: bool = False,
    write_pymol: bool = True,
    write_csv: bool = True,
    scorer: object | None = None,
) -> dict[str, object]:
    """Generate 2D/3D interaction diagrams for every complex in `input_dir`.

    Distances stay in Angstrom. Returns a summary dict with per-file metrics.
    """
    src_dir = Path(input_dir)
    dst_dir = Path(output_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in _SUPPORTED_SUFFIXES)

    records: list[dict[str, object]] = []
    for path in files:
        lig = ligand or infer_ligand_name(path)
        if not lig:
            records.append({"file": path.name, "status": "skipped", "reason": "no ligand detected"})
            continue
        try:
            structure = read_complex(path, lig, ccd_dir=ccd_dir)
            prepared, _ = prepare(structure, use_propka=use_propka)
            typed = type_structure(prepared)
            report = detect(typed, preset)
            if scorer is not None and callable(scorer):
                report = scorer(typed, report)
            layout = build_layout(
                prepared,
                report,
                mode=mode,
                show_weak=show_weak,
                show_vdw=show_vdw,
                max_residues=max_residues,
                seed=seed,
            )
            stem = path.stem
            svg_path = dst_dir / f"{stem}.svg"
            to_svg(layout, svg_path)
            outputs: dict[str, str] = {"svg": str(svg_path)}
            if write_png:
                outputs["png"] = str(to_png(layout, dst_dir / f"{stem}.png", dpi=600))
            if write_pymol:
                outputs["pml"] = str(to_pymol(report, path, dst_dir / f"{stem}.pml"))
            if write_csv:
                outputs["csv"] = str(to_csv(report, dst_dir / f"{stem}.csv"))
            records.append(
                {
                    "file": path.name,
                    "ligand": lig,
                    "status": "ok",
                    "n_discs": len(layout.discs),
                    "n_edges": len(layout.edges),
                    "crossings": layout.crossings,
                    "collision_free": layout.collision_free,
                    "outputs": outputs,
                }
            )
        except Exception as exc:
            records.append({"file": path.name, "ligand": lig, "status": "error", "reason": str(exc)})

    ok_rows = [r for r in records if r.get("status") == "ok"]
    summary: dict[str, object] = {
        "total_files": len(files),
        "processed_ok": len(ok_rows),
        "collision_free_count": sum(1 for r in ok_rows if r.get("collision_free")),
        "items": records,
    }
    (dst_dir / "batch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for batch diagram generation. No physical units."""
    parser = argparse.ArgumentParser(prog="iaml-batch-viz")
    parser.add_argument("input_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--ligand")
    parser.add_argument("--preset", default="ds_compat", choices=PRESETS)
    parser.add_argument("--mode", default="ds_compat", choices=("ml", "ds_compat"))
    parser.add_argument("--ccd-dir", default="data/ccd")
    parser.add_argument("--propka", action="store_true")
    parser.add_argument("--hide-weak", action="store_true")
    parser.add_argument("--show-vdw", action="store_true")
    parser.add_argument("--max-residues", type=int, default=15)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--png", action="store_true")
    parser.add_argument("--ml", action="store_true", help="score contacts with Phase 2/3 ML checkpoints when available")
    args = parser.parse_args(argv)

    ml_scorer = None
    if args.ml:
        from models.fusion.score_complex import MLScorer

        ml_scorer = MLScorer.try_default()

    summary = batch_diagrams(
        args.input_dir,
        args.output_dir,
        ligand=args.ligand,
        preset=args.preset,
        mode=args.mode,
        ccd_dir=args.ccd_dir,
        use_propka=args.propka,
        show_weak=not args.hide_weak,
        show_vdw=args.show_vdw,
        max_residues=args.max_residues,
        seed=args.seed,
        write_png=args.png,
        scorer=ml_scorer,
    )
    print(f"processed {summary['processed_ok']}/{summary['total_files']} (collision_free={summary['collision_free_count']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
