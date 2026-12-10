"""Drop affinity fields. No binding constant is kept, in any unit."""

from __future__ import annotations


def is_affinity_name(name: str) -> bool:
    """Return whether a column or HDF5 field is an affinity. No physical units."""
    folded = name.lower().replace("-", "_").replace(" ", "_")
    if folded == "electron_affinity" or folded.endswith("_electron_affinity"):
        return False
    tokens = set(folded.split("_"))
    if tokens & {"kd", "ki", "ic50", "pkd", "pki", "pic50", "affinity"}:
        return True
    return any(word in folded for word in ("affinity", "bindingdb", "chembl"))


def drop_affinity_columns(columns: list[str]) -> list[str]:
    """Return column names that are not affinities. No physical units."""
    return [name for name in columns if not is_affinity_name(name)]
