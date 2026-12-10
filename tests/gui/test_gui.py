"""Tests for PySide6 + PyVista GUI widget, dragging, and UI responsiveness."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from core.structure import AtomRecord, BondRecord, Structure
from gui.widget import InteractionAnalyzerWidget
from PySide6.QtCore import QEventLoop, QPointF, QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
from viz.style import CAVEAT_TEXT


def _app() -> QApplication:
    inst = QApplication.instance()
    return inst if isinstance(inst, QApplication) else QApplication([])


def _build_5000_atom_complex() -> Structure:
    """Create a 5,000-atom protein-ligand complex for non-blocking UI responsiveness tests."""
    atoms: list[AtomRecord] = []
    idx = 0
    # 4,990 protein atoms on a 3D grid well outside the pocket plus 12 near the ligand
    for r in range(1, 1670):
        base = np.array([15.0 + (r % 25) * 3.8, ((r // 25) % 25) * 3.8, (r // 625) * 4.5], dtype=float)
        if r <= 4:
            base = np.array([3.0 + r * 0.5, 0.0, 0.0], dtype=float)
        for aname, el, off in (("N", "N", [0.0, 0.0, 0.0]), ("CA", "C", [1.4, 0.0, 0.0]), ("O", "O", [2.1, 1.2, 0.0])):
            atoms.append(
                AtomRecord(
                    index=idx,
                    serial=idx + 1,
                    name=aname,
                    element=el,
                    resname="SER" if r <= 4 else "ALA",
                    chain_id="A",
                    resseq=r,
                    icode="",
                    coord=base + np.array(off),
                    occupancy=1.0,
                    bfactor=0.0,
                    altloc="",
                    formal_charge=0,
                    role="protein",
                )
            )
            idx += 1
            if idx >= 4990:
                break
        if idx >= 4990:
            break
    # 10 ligand heavy atoms
    bonds: list[BondRecord] = []
    lig_start = len(atoms)
    for k in range(10):
        atoms.append(
            AtomRecord(
                index=idx,
                serial=idx + 1,
                name="O1" if k == 0 else f"C{k}",
                element="O" if k == 0 else "C",
                resname="LIG",
                chain_id="L",
                resseq=1,
                icode="",
                coord=np.array([float(k) * 1.3, 0.0, 0.0]),
                occupancy=1.0,
                bfactor=0.0,
                altloc="",
                formal_charge=0,
                role="ligand",
            )
        )
        if k > 0:
            bonds.append(BondRecord(lig_start + k - 1, lig_start + k, 1.0))
        idx += 1
    return Structure(atoms=atoms, bonds=bonds, ligand_name="LIG", source="synthetic_5k.pdb")


def test_gui_disc_drag_table_and_detail_panel(tmp_path: Path) -> None:
    _app()
    win = InteractionAnalyzerWidget(off_screen_3d=True)
    structure = _build_5000_atom_complex()
    # Keep first 60 atoms + ligand for fast widget state check
    small = Structure(
        atoms=structure.atoms[:30] + structure.atoms[-10:],
        bonds=[BondRecord(30 + k, 30 + k + 1, 1.0) for k in range(9)],
        ligand_name="LIG",
        source="small.pdb",
    )
    for i, a in enumerate(small.atoms):
        a.index = i
        a.serial = i + 1
    small.bonds = [BondRecord(30 + k, 30 + k + 1, 1.0) for k in range(9)]

    report = {
        "source": "small.pdb",
        "ligand": "LIG",
        "contacts": [
            {
                "contact_id": "c1",
                "type": "hbond",
                "tier": "strong",
                "persistence": 0.88,
                "uncertainty": 0.06,
                "ood": False,
                "sapt_kcal_mol": {"sapt_elst": -6.0, "sapt_exch": 3.0, "sapt_ind": -1.1, "sapt_disp": -0.9, "sapt_all": -5.0},
                "damped_kcal_mol": -2.25,
                "ligand_atoms": [{"index": 30, "serial": 31, "name": "O1", "element": "O"}],
                "protein_atoms": [{"index": 0, "serial": 1, "name": "N", "element": "N"}],
                "residue_id": {"chain_id": "A", "resseq": 1, "icode": "", "resname": "SER"},
                "distance": 2.9,
                "preset_flags": {"strict": True, "plip_like": True, "ds_compat": True, "candidates": True},
            }
        ],
    }
    win.set_scored_data(small, report)
    assert win.table.rowCount() == 1
    assert "Hydrogen bond" in win.view3d.legend.text()
    assert win.ligand_box.isEnabled()
    assert win.view3d.distance_labels_cb.isChecked()
    assert any(key.startswith("dist:") for key in win.view3d._overlays)
    win.view3d.distance_labels_cb.setChecked(False)
    assert not any(key.startswith("dist:") for key in win.view3d._overlays)
    assert any(key.startswith("res:") for key in win.view3d._overlays)
    win.view3d.distance_labels_cb.setChecked(True)
    assert any(key.startswith("dist:") for key in win.view3d._overlays)
    label = next(graphic.text_item for graphic in win.canvas2d._edge_graphics)
    label.setPos(label._auto + QPointF(36.0, -72.0))
    assert win.canvas2d.distance_offsets_angstrom()[label.contact_id] == (1.0, 2.0)
    win.view3d.plotter.ren_win.SetSize(640, 480)
    win.view3d.plotter.render()
    dist_key = next(key for key in win.view3d._overlays if key.startswith("dist:"))
    _actor, anchor, _text = win.view3d._overlays[dist_key]
    win.view3d._label_offsets[dist_key] = (90.0, -30.0)
    image_path = tmp_path / "view3d.png"
    win.view3d.save_png(str(image_path), dpi=150)
    saved = QImage(str(image_path))
    scale = win.view3d._export_scale(150)
    assert saved.width() > 80 and saved.height() > 80
    shot_h = int(win.view3d.plotter.renderer.GetSize()[1]) * scale
    dragged = win.view3d._scaled_label_center(anchor, dist_key, scale, shot_h)
    assert dragged is not None
    untouched = win.view3d._scaled_label_center(anchor, "not-a-label", scale, shot_h)
    assert untouched is not None
    assert abs(dragged[0] - untouched[0]) > 40.0
    assert win.preset_combo.currentText() == "strict"
    assert win.group_combo.currentText() == "conventional"
    assert not win.show_weak_cb.isChecked()
    assert not win.show_vdw_cb.isChecked()
    assert not win.show_hydrophobic_cb.isChecked()
    assert not win.show_water_cb.isChecked()
    win.table.selectRow(0)
    detail = win.detail_box.toPlainText()
    assert "0.880" in detail
    assert "sapt_elst" not in detail
    assert "Tier" not in detail
    assert CAVEAT_TEXT in detail
    headers = [win.table.horizontalHeaderItem(col).text() for col in range(win.table.columnCount())]
    assert headers == ["Residue", "Type", "Dist (A)", "Persist"]

    # Simulate dragging the residue disc and saving positions
    disc_item = next(iter(win.canvas2d._disc_items.values()))
    disc_item.setPos(QPointF(180.0, -90.0))
    saved_file = win.canvas2d.save_disc_positions(tmp_path / "pos.json")
    assert saved_file.is_file()
    assert "A:1:SER" in win._saved_disc_positions
    win.close()


def test_saved_3d_picture_is_centered_above_a_footer() -> None:
    from gui.view3d import center_rgb_content

    image = np.full((120, 90, 3), 240, dtype=np.uint8)
    image[4:16, 6:22] = 10
    framed = center_rgb_content(image, (240, 240, 240), pad=6, footer=20)
    ink = np.nonzero(framed[:, :, 0] < 40)
    assert ink[0].size > 0
    body_center = (framed.shape[0] - 20) / 2.0
    assert abs(float(ink[0].mean()) - body_center) < 10.0
    assert np.all(framed[-20:, :, 0] == 255)


def test_gui_stays_responsive_during_5000_atom_scoring() -> None:
    app = _app()
    win = InteractionAnalyzerWidget(off_screen_3d=True)
    big = _build_5000_atom_complex()
    assert len(big.atoms) == 5000

    loop = QEventLoop()
    max_gap_ms = 0.0
    last_tick = time.perf_counter()

    def on_tick() -> None:
        nonlocal max_gap_ms, last_tick
        now = time.perf_counter()
        max_gap_ms = max(max_gap_ms, (now - last_tick) * 1000.0)
        last_tick = now

    timer = QTimer()
    timer.setInterval(15)
    timer.timeout.connect(on_tick)
    win.scoringCompleted.connect(loop.quit)

    t0 = time.perf_counter()
    win.score_async(structure=big, ligand="LIG")
    call_ms = (time.perf_counter() - t0) * 1000.0
    assert call_ms < 200.0  # UI call returns immediately

    timer.start()
    QTimer.singleShot(15000, loop.quit)
    loop.exec()
    timer.stop()
    app.processEvents()

    assert "Ready" in win.status_label.text()
    assert max_gap_ms < 200.0
    win.close()
