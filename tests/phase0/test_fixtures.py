"""Physical fixtures for the three presets. Distances are Angstrom."""

import pytest
from rules.engine import PRESETS, detect

from tests.phase0.builders import (
    bad_angle_hbond,
    benzene_pair,
    donor_donor,
    halogen_bond,
    lys_phe,
    metal_above_ring,
    salt_bridge,
    water_dimer,
)

NAMED = ["strict", "plip_like", "ds_compat"]


def _types(preset: str, typed) -> set[str]:
    """Return contact types. No physical units."""
    return {row["type"] for row in detect(typed, preset)["contacts"]}


@pytest.mark.parametrize("preset", NAMED)
def test_water_dimer_is_a_hydrogen_bond(preset: str) -> None:
    types = _types(preset, water_dimer())
    assert "hbond" in types
    assert "donor_donor" not in types


@pytest.mark.parametrize("preset", NAMED)
def test_parallel_and_t_benzene(preset: str) -> None:
    assert "pi_pi_parallel" in _types(preset, benzene_pair(3.8, 1.5))
    assert "pi_pi_t_shaped" in _types(preset, benzene_pair(5.0, t_shaped=True))


@pytest.mark.parametrize("preset", NAMED)
def test_cation_pi_salt_bridge_and_halogen(preset: str) -> None:
    assert "pi_cation" in _types(preset, lys_phe())
    assert "salt_bridge" in _types(preset, salt_bridge())
    assert "halogen" in _types(preset, halogen_bond())


@pytest.mark.parametrize("preset", NAMED)
def test_donor_donor_is_not_a_hydrogen_bond(preset: str) -> None:
    types = _types(preset, donor_donor())
    assert "donor_donor" in types
    assert "hbond" not in types


@pytest.mark.parametrize("preset", NAMED)
def test_negative_fixtures_have_no_false_interaction(preset: str) -> None:
    assert _types(preset, benzene_pair(7.0)) == set()
    assert "hbond" not in _types(preset, bad_angle_hbond())


def test_metal_is_not_a_pi_cation() -> None:
    for preset in NAMED:
        assert "pi_cation" not in _types(preset, metal_above_ring())


def test_preset_flags_nest_on_the_water_dimer() -> None:
    report = detect(water_dimer(), "candidates")
    hbonds = [row for row in report["contacts"] if row["type"] == "hbond"]
    assert hbonds
    for row in hbonds:
        flags = row["preset_flags"]
        if flags["strict"]:
            assert flags["plip_like"] and flags["ds_compat"] and flags["candidates"]
        if flags["plip_like"]:
            assert flags["ds_compat"] and flags["candidates"]


def test_candidates_is_known() -> None:
    assert "candidates" in PRESETS
