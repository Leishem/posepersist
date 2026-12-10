"""Tests for Phase 3 SAPT component-to-type mapping."""

from __future__ import annotations

from models.energy.typing import SAPTComponents, classify_sapt_contact


def test_phase3_fixture_type_agreement() -> None:
    # Water dimer: electrostatic-dominant + donor/acceptor -> hbond
    water = classify_sapt_contact(
        SAPTComponents(elst=-7.5, exch=4.2, ind=-1.4, disp=-1.1),
        ligand_flags={"hbd", "hba"},
        protein_flags={"hbd", "hba"},
    )
    assert water.contact_type == "hbond"
    assert water.tier == "strong"
    assert water.dominant_term == "elst"
    assert abs(water.components.total - (-5.8)) < 1e-9

    # Benzene dimer parallel vs T-shaped -> pi_pi_parallel / pi_pi_t_shaped
    benz_par = classify_sapt_contact(
        SAPTComponents(elst=-0.4, exch=2.1, ind=-0.3, disp=-3.9),
        ligand_flags={"aromatic", "pi"},
        protein_flags={"aromatic", "pi"},
        ring_angle_deg=10.0,
    )
    assert benz_par.contact_type == "pi_pi_parallel"
    assert benz_par.tier == "moderate"

    benz_t = classify_sapt_contact(
        SAPTComponents(elst=-1.1, exch=1.9, ind=-0.4, disp=-3.1),
        ligand_flags={"aromatic", "pi"},
        protein_flags={"aromatic", "pi"},
        ring_angle_deg=85.0,
    )
    assert benz_t.contact_type == "pi_pi_t_shaped"

    # Lys-Phe cation-pi
    lys_phe = classify_sapt_contact(
        SAPTComponents(elst=-6.2, exch=3.5, ind=-2.8, disp=-2.5),
        ligand_flags={"aromatic", "pi"},
        protein_flags={"cation"},
    )
    assert lys_phe.contact_type == "pi_cation"
    assert lys_phe.tier == "strong"

    # Methane dimer -> hydrophobic
    methane = classify_sapt_contact(
        SAPTComponents(elst=-0.05, exch=0.45, ind=-0.03, disp=-0.95),
        ligand_flags={"hydrophobic"},
        protein_flags={"hydrophobic"},
    )
    assert methane.contact_type == "hydrophobic"
    assert methane.tier == "weak"


def test_ionic_repulsive_and_negligible_classes() -> None:
    salt = classify_sapt_contact(
        SAPTComponents(elst=-95.0, exch=18.0, ind=-12.0, disp=-4.0),
        ligand_flags={"cation"},
        protein_flags={"anion"},
    )
    assert salt.contact_type == "salt_bridge"
    assert salt.tier == "strong"

    clash = classify_sapt_contact(
        SAPTComponents(elst=14.0, exch=2.0, ind=-0.5, disp=-0.5),
        ligand_flags={"cation"},
        protein_flags={"cation"},
    )
    assert clash.contact_type == "same_charge"
    assert clash.tier == "repulsive"

    weak_vdw = classify_sapt_contact(
        SAPTComponents(elst=-0.05, exch=0.10, ind=-0.02, disp=-0.20),
        ligand_flags={"hydrophobic"},
        protein_flags={"hydrophobic"},
    )
    assert weak_vdw.contact_type == "vdw"
    assert weak_vdw.tier == "negligible"
    assert weak_vdw.components.as_dict()["sapt_all"] < 0.0
