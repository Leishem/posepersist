"""Preset nesting and schema. Distances are Angstrom."""

from rules.engine import detect, load_presets
from rules.schema import validate_report

from tests.phase0.builders import benzene_pair, lys_phe, salt_bridge, water_dimer


def test_yaml_cutoffs_nest() -> None:
    tables = load_presets()
    assert "candidates" in tables
    # candidates distance caps are at least the ds_compat caps.
    assert tables["candidates"]["hbond"]["dist_da_max"] >= tables["ds_compat"]["hbond"]["dist_da_max"]
    assert tables["candidates"]["pi_pi_t_shaped"]["dist_max"] == tables["ds_compat"]["pi_pi_t_shaped"]["dist_max"] + 0.5


def test_reports_match_the_schema() -> None:
    for typed in (water_dimer(), benzene_pair(3.8, 1.5), lys_phe(), salt_bridge()):
        report = detect(typed, "strict")
        assert validate_report(report) == []
        assert report["residue_summary"]
        for row in report["contacts"]:
            flags = row["preset_flags"]
            if flags["strict"]:
                assert flags["plip_like"] and flags["ds_compat"] and flags["candidates"]
