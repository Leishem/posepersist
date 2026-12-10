"""JSON schema check for contact reports. Distances in the report are Angstrom."""

from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator

_SCHEMA_PATH = Path(__file__).resolve().parent / "contact_report.schema.json"


def load_schema() -> dict:
    """Return the contact report schema. No physical units."""
    with _SCHEMA_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def validate_report(report: dict) -> list[str]:
    """Return schema errors. An empty list means the report is valid."""
    validator = Draft202012Validator(load_schema())
    return sorted(error.message for error in validator.iter_errors(report))
