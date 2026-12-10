"""Rule engine and threshold presets. Distances are Angstrom. Angles are degrees."""

from rules.engine import PRESETS, detect, load_presets

__all__ = ["PRESETS", "detect", "load_presets"]
