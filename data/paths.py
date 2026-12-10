"""Locations for raw files, manifests, and frozen splits. No physical units."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFESTS = ROOT / "data" / "manifests"
SPLITS = ROOT / "data" / "splits"

MISATO = RAW / "misato"
PLINDER = RAW / "plinder" / "2024-06" / "v2"
POSEBUSTERS = RAW / "posebusters"
DES370K = RAW / "des370k"
DES5M = RAW / "des5m"
