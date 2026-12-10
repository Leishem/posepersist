"""Command line for the Phase 0 detection and Phase 4 ML scoring engine.

Reported distances are Angstrom, angles are degrees, and energies are kcal/mol.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from core.io import read_complex
from core.prep import prepare, write_prep_log
from core.typing import type_structure
from rules.engine import PRESETS, detect
from rules.schema import validate_report


def _add_common_io_args(subparser: argparse.ArgumentParser, *, default_preset: str) -> None:
    """Attach shared structure-loading and preparation CLI flags."""
    subparser.add_argument("complex")
    subparser.add_argument("--ligand", required=True)
    subparser.add_argument("--preset", default=default_preset, choices=PRESETS)
    subparser.add_argument("--out", required=True)
    subparser.add_argument("--ph", type=float, default=7.4)
    subparser.add_argument("--ligand-smiles")
    subparser.add_argument("--ligand-sdf")
    subparser.add_argument("--ligand-chain")
    subparser.add_argument("--ligand-resseq", type=int)
    subparser.add_argument("--model", type=int, default=1)
    subparser.add_argument("--ccd-dir", default="data/ccd")
    subparser.add_argument("--no-propka", action="store_true")
    subparser.add_argument("--no-prep", action="store_true")
    subparser.add_argument("--prep-log")


def main(argv: list[str] | None = None) -> int:
    """Run the iaml command. No physical units."""
    parser = argparse.ArgumentParser(prog="iaml")
    sub = parser.add_subparsers(dest="command", required=True)
    detect_parser = sub.add_parser("detect", help="detect protein-ligand contacts")
    _add_common_io_args(detect_parser, default_preset="strict")

    score_parser = sub.add_parser("score", help="score contacts with the persistence model")
    _add_common_io_args(score_parser, default_preset="strict")
    score_parser.add_argument("--checkpoints", default="checkpoints/submission")
    score_parser.add_argument("--config")
    score_parser.add_argument("--svg")
    score_parser.add_argument("--png")
    score_parser.add_argument("--pml")
    score_parser.add_argument("--mode", default="ml", choices=("ml", "ds_compat"))

    args = parser.parse_args(argv)
    if args.command == "detect":
        return _detect(args)
    if args.command == "score":
        return _score(args)
    return 2


def _load_and_detect(args: argparse.Namespace) -> tuple[object, object, dict, dict]:
    """Read, prepare, type, and detect contacts for detect/score CLI subcommands."""
    structure = read_complex(
        args.complex,
        args.ligand,
        ligand_chain=args.ligand_chain,
        ligand_resseq=args.ligand_resseq,
        model=args.model,
        ligand_smiles=args.ligand_smiles,
        ligand_sdf=args.ligand_sdf,
        ccd_dir=args.ccd_dir,
    )
    prep_log: dict = {}
    if not args.no_prep:
        structure, prep_log = prepare(structure, ph=args.ph, use_propka=not args.no_propka)
    typed = type_structure(structure)
    report = detect(typed, args.preset)
    return structure, typed, report, prep_log


def _detect(args: argparse.Namespace) -> int:
    """Read, prepare, type, and write contacts. Distances are Angstrom."""
    _structure, _typed, report, prep_log = _load_and_detect(args)
    errors = validate_report(report)
    if errors:
        report["warnings"] = list(report["warnings"]) + [f"schema: {message}" for message in errors]
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log_path = Path(args.prep_log) if args.prep_log else destination.with_name("prep_log.json")
    if prep_log:
        write_prep_log(prep_log, log_path)
    _write_run(args, report)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    return 0


def _score(args: argparse.Namespace) -> int:
    """Score contacts with the persistence model and optional 2D/3D exports.

    Distances in the written report are Angstrom. The probability is dimensionless.
    """
    from models.fusion.fuse import validate_scored_report
    from models.fusion.score_complex import MLScorer

    structure, typed, report, prep_log = _load_and_detect(args)
    # The published checkpoint is the typed tree. An energy head in the same
    # directory is not loaded, matching the window the interface opens.
    scorer = MLScorer.from_checkpoints(
        args.checkpoints, config_path=args.config, persistence_only=True
    )
    if scorer.lgbm is None:
        print(f"phase2_lgbm.pkl was not found in {args.checkpoints}", file=sys.stderr)
        return 1
    scored = scorer(typed, report)
    errors = validate_scored_report(scored)
    if errors:
        scored["warnings"] = list(scored["warnings"]) + [f"schema: {message}" for message in errors]

    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(scored, indent=2), encoding="utf-8")
    log_path = Path(args.prep_log) if args.prep_log else destination.with_name("prep_log.json")
    if prep_log:
        write_prep_log(prep_log, log_path)

    if args.svg or args.png or args.pml:
        from viz.export import to_png, to_pymol, to_svg
        from viz.layout2d import build_layout

        # Same opening filters as the window: conventional contacts, no weak,
        # van der Waals, hydrophobic, or water lines.
        layout = build_layout(
            structure,
            scored,
            mode=args.mode,  # type: ignore[arg-type]
            show_weak=False,
            show_vdw=False,
            contact_group="conventional",
            show_water=False,
            show_hydrophobic=False,
        )
        if args.svg:
            to_svg(layout, args.svg)
        if args.png:
            to_png(layout, args.png, dpi=600)
        if args.pml:
            to_pymol(scored, args.complex, args.pml)

    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    return 0


def _write_run(args: argparse.Namespace, report: dict) -> None:
    """Append a run row. The contact count is dimensionless."""
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    folder = Path("runs") / "phase0" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "complex": args.complex,
        "ligand": args.ligand,
        "preset": args.preset,
        "ph": args.ph,
        "model": args.model,
        "no_propka": args.no_propka,
        "no_prep": args.no_prep,
        "git": _git_hash(),
    }
    (folder / "config.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    with (folder / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run_id", "input", "ligand", "preset", "n_contacts", "git"])
        writer.writeheader()
        writer.writerow(
            {
                "run_id": run_id,
                "input": args.complex,
                "ligand": args.ligand,
                "preset": args.preset,
                "n_contacts": len(report["contacts"]),
                "git": snapshot["git"],
            }
        )


def _git_hash() -> str:
    """Return the current git hash, or nogit. No physical units."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "nogit"
    if completed.returncode != 0:
        return "nogit"
    return completed.stdout.strip() or "nogit"


if __name__ == "__main__":
    raise SystemExit(main())
