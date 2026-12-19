"""Drop-in PySide6 Interaction Analyzer widget with QThread scoring worker.

Distances are Angstrom, angles are degrees, energies are kcal/mol.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

from core.io import read_complex
from core.prep import prepare
from core.structure import Structure
from core.typing import type_structure
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from rules.engine import PRESETS, detect
from viz.export import to_csv, to_png, to_pymol, to_svg
from viz.layout2d import STACK_TYPES, DiagramLayout, _residue_key_str, build_layout, visible_contacts
from viz.style import (
    CAVEAT_TEXT,
    UNSCOREABLE_LABEL,
    UNSCOREABLE_TYPES,
    display_contacts,
    shown_contact_type,
    type_label,
)

from gui.canvas2d import InteractionCanvas2D
from gui.preferences import PreferencesPanel
from gui.view3d import InteractionView3D

_WATER_NAMES = frozenset({"HOH", "WAT", "DOD", "TIP", "SOL", "H2O"})
_STRUCTURE_FILTER = "Structures (*.pdb *.ent *.cif *.mmcif *.sdf *.mol *.mol2 *.pdbqt)"


def ligand_resnames(path: str | Path) -> list[str]:
    """Return HETATM residue names in file order, skipping water. No physical units."""
    source = Path(path)
    if source.suffix.lower() not in {".pdb", ".ent", ".pdbqt"}:
        return []
    names: list[str] = []
    for line in source.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("HETATM") or len(line) < 20:
            continue
        name = line[17:20].strip().upper()
        if name and name not in _WATER_NAMES and name not in names:
            names.append(name)
    return names


class ScoringWorker(QObject):
    """Background QThread worker running complex prep, contact detection, and 2D layout."""

    finished = Signal(object, object, object)  # (Structure, report, DiagramLayout)
    failed = Signal(str)

    def __init__(
        self,
        *,
        structure_path: str | Path | None = None,
        structure: Structure | None = None,
        ligand: str = "LIG",
        preset: str = "strict",
        mode: str = "ml",
        show_weak: bool = False,
        show_vdw: bool = False,
        use_propka: bool = False,
        ccd_dir: str | Path | None = "data/ccd",
        scorer: Callable[[object, dict], dict] | None = None,
        seed: int = 7,
        contact_group: str = "conventional",
        show_water: bool = False,
        show_hydrophobic: bool = False,
    ) -> None:
        super().__init__()
        self.structure_path = structure_path
        self.structure = structure
        self.ligand = ligand
        self.preset = preset
        self.mode = mode
        self.show_weak = show_weak
        self.show_vdw = show_vdw
        self.contact_group = contact_group
        self.show_water = show_water
        self.show_hydrophobic = show_hydrophobic
        self.use_propka = use_propka
        self.ccd_dir = ccd_dir
        self.scorer = scorer
        self.seed = seed

    def run(self) -> None:
        """Execute scoring pipeline off the GUI thread. Coordinates remain Angstrom."""
        try:
            if self.structure is not None:
                raw = self.structure
            elif self.structure_path is not None:
                raw = read_complex(self.structure_path, self.ligand, ccd_dir=self.ccd_dir)
            else:
                raise ValueError("either structure or structure_path is required")
            prepared, _ = prepare(raw, use_propka=self.use_propka)
            typed = type_structure(prepared)
            report = detect(typed, self.preset)
            if self.scorer is not None:
                report = self.scorer(typed, report)
            layout = build_layout(
                prepared,
                report,
                mode=self.mode,
                show_weak=self.show_weak,
                show_vdw=self.show_vdw,
                contact_group=self.contact_group,
                show_water=self.show_water,
                show_hydrophobic=self.show_hydrophobic,
                seed=self.seed,
            )
            self.finished.emit(prepared, report, layout)
        except Exception as exc:
            self.failed.emit(str(exc))


class InteractionAnalyzerWidget(QWidget):
    """PySide6 widget combining 2D diagram, 3D PyVista view, contact table, and detail panel."""

    scoringCompleted = Signal()

    def __init__(self, parent=None, *, off_screen_3d: bool = False, use_default_ml: bool = False) -> None:
        super().__init__(parent)
        self.setWindowTitle("Interaction ML Analyzer")
        self._structure: Structure | None = None
        self._structure_path: Path | None = None
        self._ligand: str = "LIG"
        self._report: dict | None = None
        self._layout: DiagramLayout | None = None
        self._saved_disc_positions: dict[str, tuple[float, float]] = {}
        self._worker_thread: QThread | None = None
        self._worker: ScoringWorker | None = None
        self._scorer: Callable[[object, dict], dict] | None = None
        if use_default_ml:
            from models.fusion.score_complex import MLScorer

            self._scorer = MLScorer.try_default(persistence_only=True)

        root = QVBoxLayout(self)

        # Controls bar
        bar = QHBoxLayout()
        open_btn = QPushButton("Open structure")
        open_btn.clicked.connect(self._open_structure)
        bar.addWidget(open_btn)
        bar.addWidget(QLabel("Ligand:"))
        self.ligand_box = QComboBox()
        self.ligand_box.setEditable(True)
        self.ligand_box.setFixedWidth(88)
        self.ligand_box.addItem(self._ligand)
        self.ligand_box.activated.connect(self._rescore_open_file)
        if self.ligand_box.lineEdit() is not None:
            self.ligand_box.lineEdit().returnPressed.connect(self._rescore_open_file)
        bar.addWidget(self.ligand_box)

        bar.addWidget(QLabel("Preset:"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(list(PRESETS))
        self.preset_combo.setCurrentText("strict")
        bar.addWidget(self.preset_combo)

        bar.addWidget(QLabel("View:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["ml", "ds_compat"])
        bar.addWidget(self.mode_combo)

        self.show_weak_cb = QCheckBox("Show weak")
        self.show_weak_cb.setChecked(False)
        bar.addWidget(self.show_weak_cb)

        self.show_vdw_cb = QCheckBox("Show vdW")
        self.show_vdw_cb.setChecked(False)
        bar.addWidget(self.show_vdw_cb)

        self.show_hydrophobic_cb = QCheckBox("Show hydrophobic")
        self.show_hydrophobic_cb.setChecked(False)
        self.show_hydrophobic_cb.setToolTip(
            "Also draw hydrophobic, alkyl, and pi-alkyl pairs. On a residue that already has a pi-pi stack, "
            "these are the atom pairs inside that stack. The 3D view keeps one line for them."
        )
        bar.addWidget(self.show_hydrophobic_cb)

        bar.addWidget(QLabel("Show:"))
        self.group_combo = QComboBox()
        self.group_combo.addItems(["all", "conventional", "hydrogen bonds", "pi contacts", "hydrophobic", "weak", "unfavorable"])
        self.group_combo.setCurrentText("conventional")
        self.group_combo.setToolTip(
            "Conventional keeps hydrogen bonds, salt bridges, halogen and metal contacts, and pi stacks. "
            "Pi-alkyl, hydrophobic contacts, van der Waals, and C-H...O are in weak. Clashes stay hidden."
        )
        bar.addWidget(self.group_combo)

        self.show_water_cb = QCheckBox("Show water")
        self.show_water_cb.setChecked(False)
        self.show_water_cb.setToolTip("Include water bridges and contacts to water molecules.")
        bar.addWidget(self.show_water_cb)

        self.prefs_button = QPushButton("Preferences")
        self.prefs_button.setCheckable(True)
        self.prefs_button.setToolTip("Font, color, line size, residue style, and background.")
        bar.addWidget(self.prefs_button)

        bar.addWidget(QLabel("Type:"))
        self.type_filter = QComboBox()
        self.type_filter.addItems(["all"])
        bar.addWidget(self.type_filter)

        self.status_label = QLabel("Idle")
        bar.addStretch(1)
        bar.addWidget(self.status_label)
        root.addLayout(bar)

        # Main splitter: 2D canvas | 3D view | Table + Details
        main_split = QSplitter(Qt.Orientation.Horizontal)
        self.canvas2d = InteractionCanvas2D()
        self.view3d = InteractionView3D(off_screen=off_screen_3d)
        main_split.addWidget(self.canvas2d)
        main_split.addWidget(self.view3d)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        self.preferences_panel = PreferencesPanel()
        self.preferences_panel.setVisible(False)
        right_layout.addWidget(self.preferences_panel, stretch=2)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Residue", "Type", "Dist (A)", "Persist"])
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        right_layout.addWidget(self.table, stretch=3)

        self.detail_box = QTextEdit()
        self.detail_box.setReadOnly(True)
        self.detail_box.setMinimumHeight(140)
        right_layout.addWidget(self.detail_box, stretch=2)

        export_bar = QHBoxLayout()
        for label, slot in (
            ("Save image", self._export_image),
            ("PyMOL", self._export_pml),
            ("CSV", self._export_csv),
            ("Save Layout", self._save_disc_layout),
        ):
            btn = QPushButton(label)
            btn.clicked.connect(slot)
            export_bar.addWidget(btn)
        right_layout.addLayout(export_bar)

        main_split.addWidget(right_panel)
        main_split.setSizes([460, 420, 380])
        root.addWidget(main_split, stretch=1)

        caveat = QLabel(CAVEAT_TEXT)
        caveat.setStyleSheet("color: #5B6670; font-size: 11px;")
        root.addWidget(caveat)

        # Wire interactions
        self.preset_combo.currentTextChanged.connect(self._re_run_if_loaded)
        self.mode_combo.currentTextChanged.connect(self._on_display_changed)
        self.show_weak_cb.toggled.connect(self._on_display_changed)
        self.show_vdw_cb.toggled.connect(self._on_display_changed)
        self.show_hydrophobic_cb.toggled.connect(self._on_display_changed)
        self.group_combo.currentTextChanged.connect(self._on_display_changed)
        self.show_water_cb.toggled.connect(self._on_display_changed)
        self.prefs_button.toggled.connect(self.preferences_panel.setVisible)
        self.preferences_panel.preferencesChanged.connect(self._on_preferences)
        self.view3d.distanceLabelsChanged.connect(self.preferences_panel.set_3d_distance_labels)
        self.type_filter.currentTextChanged.connect(self._populate_table)
        self.table.itemSelectionChanged.connect(self._on_table_selection)
        self.canvas2d.contactSelected.connect(self._select_contact_by_id)
        self.canvas2d.discMoved.connect(self._on_disc_moved)

    def score_async(
        self,
        *,
        structure_path: str | Path | None = None,
        structure: Structure | None = None,
        ligand: str = "LIG",
        scorer: Callable[[object, dict], dict] | None = None,
    ) -> None:
        """Start scoring in a QThread worker without blocking the UI thread."""
        if structure_path is not None:
            self._structure_path = Path(structure_path)
        self._ligand = ligand
        if scorer is not None:
            self._scorer = scorer
        active_scorer = self._scorer
        self._stop_worker()
        self.status_label.setText("Scoring...")

        thread = QThread(self)
        worker = ScoringWorker(
            structure_path=structure_path,
            structure=structure,
            ligand=ligand,
            preset=self.preset_combo.currentText(),
            mode=self.mode_combo.currentText(),
            show_weak=self.show_weak_cb.isChecked(),
            show_vdw=self.show_vdw_cb.isChecked(),
            contact_group=self.group_combo.currentText(),
            show_water=self.show_water_cb.isChecked(),
            show_hydrophobic=self.show_hydrophobic_cb.isChecked(),
            scorer=active_scorer,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_scoring_finished)
        worker.failed.connect(self._on_scoring_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        self._worker_thread = thread
        self._worker = worker
        thread.start()

    def set_scored_data(self, structure: Structure, report: dict) -> None:
        """Directly load a precomputed Structure and contact/scored report."""
        layout = build_layout(structure, report, **self._layout_kwargs())
        self._on_scoring_finished(structure, report, layout)

    def _on_scoring_finished(self, structure: Structure, report: dict, layout: DiagramLayout) -> None:
        """Update 2D canvas, 3D viewer, and table on worker completion."""
        self._structure = structure
        self._report = report
        self._layout = layout
        self.canvas2d.set_layout(layout, saved_positions=self._saved_disc_positions or None)
        self.view3d.set_complex(structure, report, self._visible_contacts(report))
        shown_pool = display_contacts(report)
        types = sorted({shown_contact_type(c) for c in shown_pool})
        self.type_filter.blockSignals(True)
        cur = self.type_filter.currentText()
        self.type_filter.clear()
        self.type_filter.addItems(["all", *types])
        if cur in types:
            self.type_filter.setCurrentText(cur)
        self.type_filter.blockSignals(False)
        self._populate_table()
        n_covalent = sum(1 for contact in shown_pool if shown_contact_type(contact) == "covalent")
        n_contacts = len(report.get("contacts", []))
        if n_covalent:
            self.status_label.setText(f"Ready ({n_contacts} contacts, {n_covalent} covalent)")
        else:
            self.status_label.setText(f"Ready ({n_contacts} contacts)")
        self.scoringCompleted.emit()

    def _on_scoring_failed(self, message: str) -> None:
        """Display worker error cleanly in status bar."""
        self.status_label.setText(f"Error: {message}")

    def _re_run_if_loaded(self) -> None:
        """Re-run scoring worker when preset changes."""
        if self._structure is not None:
            self.score_async(structure=self._structure, ligand=self._structure.ligand_name, scorer=self._scorer)
        elif self._structure_path is not None:
            self.score_async(structure_path=self._structure_path, ligand=self._ligand, scorer=self._scorer)

    def _layout_kwargs(self) -> dict:
        """Current 2D filter settings. Distances stay Angstrom inside the layout."""
        return {
            "mode": self.mode_combo.currentText(),
            "show_weak": self.show_weak_cb.isChecked(),
            "show_vdw": self.show_vdw_cb.isChecked(),
            "contact_group": self.group_combo.currentText(),
            "show_water": self.show_water_cb.isChecked(),
            "show_hydrophobic": self.show_hydrophobic_cb.isChecked(),
        }

    def _on_preferences(self, prefs: object) -> None:
        """Apply display settings to the 2D diagram and the 3D view."""
        self.canvas2d.apply_preferences(prefs)  # type: ignore[arg-type]
        self.view3d.apply_preferences(prefs)  # type: ignore[arg-type]

    def _on_display_changed(self, *_args: object) -> None:
        """Refresh the diagram, the 3D view, and the table after a display toggle."""
        self._rebuild_layout_only()
        self._populate_table()

    def _rebuild_layout_only(self) -> None:
        """Rebuild 2D layout immediately when view mode/toggles change."""
        if self._structure is None or self._report is None:
            return
        self._layout = build_layout(self._structure, self._report, **self._layout_kwargs())
        self.canvas2d.set_layout(self._layout, saved_positions=self._saved_disc_positions or None)
        self.view3d.set_complex(self._structure, self._report, self._visible_contacts(self._report))

    def _visible_contacts(self, report: dict) -> list[dict]:
        """Return contacts that match the current view toggles. No physical units."""
        options = self._layout_kwargs()
        return visible_contacts(display_contacts(report), **options)

    def _set_ligand_choices(self, names: list[str], preferred: str | None = None) -> None:
        """Fill the ligand box without starting a score. No physical units."""
        self.ligand_box.blockSignals(True)
        current = preferred or self.ligand_box.currentText().strip().upper()
        self.ligand_box.clear()
        items = names or ([current] if current else ["LIG"])
        self.ligand_box.addItems(items)
        if current in items:
            self.ligand_box.setCurrentText(current)
        self.ligand_box.blockSignals(False)

    def _open_structure(self) -> None:
        """Ask for a structure file and score the named ligand. Coordinates are Angstrom."""
        path, _ = QFileDialog.getOpenFileName(self, "Open structure", "", _STRUCTURE_FILTER)
        if not path:
            return
        names = ligand_resnames(path)
        typed = self.ligand_box.currentText().strip().upper()
        chosen = typed if typed and typed in names else (names[0] if names else typed or "LIG")
        self._set_ligand_choices(names or [chosen], chosen)
        self._structure_path = Path(path)
        self._ligand = chosen
        self.score_async(structure_path=path, ligand=chosen, scorer=self._scorer)

    def _rescore_open_file(self) -> None:
        """Score the already opened file with the ligand name in the box."""
        if self._structure_path is None:
            return
        ligand = self.ligand_box.currentText().strip().upper()
        if not ligand:
            return
        self._ligand = ligand
        self.score_async(structure_path=self._structure_path, ligand=ligand, scorer=self._scorer)

    def _populate_table(self) -> None:
        """Filter and fill the contact table."""
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        if self._report is None:
            self.table.setSortingEnabled(True)
            return
        type_req = self.type_filter.currentText()
        rows = []
        for c in self._visible_contacts(self._report):
            ctype = shown_contact_type(c)
            if type_req != "all" and ctype != type_req:
                continue
            rows.append(c)
        rows.sort(
            key=lambda c: (
                _residue_key_str(c["residue_id"]),
                0 if shown_contact_type(c) in STACK_TYPES else 1,
                shown_contact_type(c),
                float(c.get("distance", 99.0)),
            )
        )

        for c in rows:
            ctype = shown_contact_type(c)
            row = self.table.rowCount()
            self.table.insertRow(row)
            res = c["residue_id"]
            res_txt = f"{res['chain_id']}:{res['resseq']} {res['resname']}"
            pers = c.get("persistence")
            if ctype in UNSCOREABLE_TYPES:
                pers_txt = UNSCOREABLE_LABEL
            elif isinstance(pers, (int, float)):
                pers_txt = f"{float(pers):.2f}"
            else:
                pers_txt = "-"

            items = [
                QTableWidgetItem(res_txt),
                QTableWidgetItem(type_label(ctype)),
                QTableWidgetItem(f"{float(c.get('distance', 0.0)):.2f}"),
                QTableWidgetItem(pers_txt),
            ]
            items[0].setData(Qt.ItemDataRole.UserRole, str(c.get("contact_id", "")))
            for col, it in enumerate(items):
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, col, it)
        self.table.setSortingEnabled(True)

    def _on_table_selection(self) -> None:
        """Update detail panel and highlight edge on table row selection."""
        selected = self.table.selectedItems()
        if not selected or self._report is None:
            return
        row = selected[0].row()
        id_item = self.table.item(row, 0)
        if id_item is None:
            return
        cid = str(id_item.data(Qt.ItemDataRole.UserRole))
        self.canvas2d.highlight_contact(cid)
        contact = next((c for c in display_contacts(self._report) if str(c.get("contact_id", "")) == cid), None)
        if contact is not None:
            self._show_contact_detail(contact)

    def _select_contact_by_id(self, contact_id: str) -> None:
        """Sync table selection when user clicks a residue/contact on 2D canvas."""
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and str(item.data(Qt.ItemDataRole.UserRole)) == contact_id:
                self.table.selectRow(row)
                break

    def _on_disc_moved(self, key: str, x_a: float, y_a: float) -> None:
        """Remember dragged residue positions across mode/toggle updates."""
        self._saved_disc_positions[key] = (x_a, y_a)

    def _show_contact_detail(self, c: dict) -> None:
        """Show the geometric type, distance, and typed-tree persistence."""
        res = c["residue_id"]
        pers = c.get("persistence")
        drawn = shown_contact_type(c)
        if drawn in UNSCOREABLE_TYPES:
            pers_line = f"Persistence: {UNSCOREABLE_LABEL}"
        elif isinstance(pers, (int, float)):
            pers_line = f"Persistence (8 ns MD window from this pose): {float(pers):.3f}"
        else:
            pers_line = "Persistence: N/A"
        lines = [
            f"Contact: {c.get('contact_id', '')} | {type_label(drawn)}",
            f"Residue: {res['chain_id']}:{res['resseq']} {res['resname']} | Distance: {float(c.get('distance', 0.0)):.2f} A",
            pers_line,
            "",
            CAVEAT_TEXT,
        ]
        self.detail_box.setPlainText("\n".join(lines))

    def _export_image(self) -> None:
        """Ask for the view, format, and resolution, then write a centered figure."""
        if self._layout is None and self._structure is None:
            return
        dialog = _SaveImageDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        view, fmt, dpi = dialog.choices()
        suffix = {"png": ".png", "pdf": ".pdf", "svg": ".svg", "tiff": ".tif"}[fmt]
        path, selected = QFileDialog.getSaveFileName(
            self,
            "Save image",
            f"interaction{suffix}",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg);;TIFF (*.tif)",
        )
        if not path:
            return
        path = _apply_save_suffix(path, selected, suffix)
        offsets = self.canvas2d.distance_offsets_angstrom()
        stem = Path(path)
        if view in {"2d", "both"} and self._layout is not None:
            target = stem if view == "2d" else stem.with_name(f"{stem.stem}_2d{stem.suffix}")
            if target.suffix.lower() == ".svg":
                to_svg(self._layout, target, distance_offsets_a=offsets)
            else:
                to_png(self._layout, target, dpi=dpi, distance_offsets_a=offsets)
        if view in {"3d", "both"} and self._structure is not None:
            target = stem if view == "3d" else stem.with_name(f"{stem.stem}_3d{stem.suffix}")
            if target.suffix.lower() == ".svg":
                target = target.with_suffix(".png")
            self.view3d.save_png(str(target), dpi=dpi)

    def _export_pml(self) -> None:
        if self._report is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save PyMOL script", "contacts.pml", "PyMOL (*.pml)")
        if path:
            src = self._structure_path or Path(self._report.get("source", "complex.pdb"))
            to_pymol(self._report, src, path)

    def _export_csv(self) -> None:
        if self._report is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save CSV", "contacts.csv", "CSV Files (*.csv)")
        if path:
            to_csv(self._report, path)

    def _save_disc_layout(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save disc positions", "disc_positions.json", "JSON (*.json)")
        if path:
            self.canvas2d.save_disc_positions(path)
            Path(path).write_text(json.dumps(self.canvas2d.export_disc_positions(), indent=2), encoding="utf-8")

    def _stop_worker(self) -> None:
        if self._worker_thread is not None and self._worker_thread.isRunning():
            self._worker_thread.quit()
            self._worker_thread.wait(2000)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._stop_worker()
        self.view3d.close_plotter()
        super().closeEvent(event)


class _SaveImageDialog(QDialog):
    """Choose which picture to save, the file type, and the resolution. No physical units."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Save image")
        form = QFormLayout(self)
        self.view = QComboBox()
        self.view.addItems(["2D diagram", "3D view", "2D and 3D"])
        self.fmt = QComboBox()
        self.fmt.addItems(["PNG", "PDF", "SVG", "TIFF"])
        self.dpi = QComboBox()
        self.dpi.addItems(["150 dpi", "300 dpi", "600 dpi"])
        self.dpi.setCurrentIndex(2)
        form.addRow("View", self.view)
        form.addRow("Format", self.fmt)
        form.addRow("Resolution", self.dpi)
        hint = QLabel(
            "The drawing is centered. Interaction colors are listed along the bottom. "
            "SVG is the 2D diagram. A 3D view chosen as SVG is saved as PNG."
        )
        hint.setWordWrap(True)
        form.addRow(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def choices(self) -> tuple[str, str, int]:
        """Return `(view, format, dpi)`. `view` is 2d, 3d, or both."""
        view = ("2d", "3d", "both")[self.view.currentIndex()]
        return view, self.fmt.currentText().lower(), int(self.dpi.currentText().split()[0])


def _apply_save_suffix(path: str, selected_filter: str, default_suffix: str) -> str:
    """Use the filename suffix, or the filter the user picked in the save dialog."""
    chosen = Path(path)
    if chosen.suffix.lower() in {".png", ".pdf", ".svg", ".tif", ".tiff"}:
        return str(chosen)
    filter_text = selected_filter.lower()
    if "pdf" in filter_text:
        suffix = ".pdf"
    elif "svg" in filter_text:
        suffix = ".svg"
    elif "tif" in filter_text:
        suffix = ".tif"
    elif "png" in filter_text:
        suffix = ".png"
    else:
        suffix = default_suffix
    return str(chosen.with_suffix(suffix))


def main(argv: list[str] | None = None) -> int:
    """Launch standalone PySide6 GUI for one complex (distances in Angstrom)."""
    import argparse

    parser = argparse.ArgumentParser(prog="iaml-gui")
    parser.add_argument("complex", nargs="?")
    parser.add_argument("--ligand", default=None)
    parser.add_argument("--no-ml", action="store_true", help="disable default ML scoring checkpoints")
    parser.add_argument("--checkpoints", help="custom checkpoint directory")
    parser.add_argument("--config", help="custom fusion.yaml config path")
    args = parser.parse_args(argv)

    app = QApplication.instance() or QApplication(sys.argv)
    win = InteractionAnalyzerWidget(use_default_ml=False)
    win.resize(1320, 760)
    win.show()
    if sys.platform == "win32":
        import ctypes

        hwnd = int(win.winId())
        ctypes.windll.user32.ShowWindow(hwnd, 1)
        ctypes.windll.user32.SetForegroundWindow(hwnd)
    win.raise_()
    win.activateWindow()
    win.status_label.setText("Loading ML models...")
    app.processEvents()

    default_pdb = Path("data/raw/pdb20/3ptb.pdb")
    target = args.complex or (str(default_pdb) if default_pdb.is_file() else None)
    ligand = args.ligand or ("BEN" if args.complex is None else "LIG")
    win._set_ligand_choices([ligand], ligand)

    def _start_initial_score() -> None:
        if not args.no_ml:
            from models.fusion.score_complex import MLScorer

            # persistence_only on both branches, so a checkpoint directory
            # given on the command line cannot bring back a second head. The
            # displayed probability is the evaluated tree's and nothing else,
            # whichever directory it was loaded from.
            if args.checkpoints:
                win._scorer = MLScorer.from_checkpoints(
                    args.checkpoints, config_path=args.config, persistence_only=True
                )
            else:
                win._scorer = MLScorer.try_default(persistence_only=True)
        if target:
            win.score_async(structure_path=target, ligand=ligand)
        else:
            win.status_label.setText("Idle")

    from PySide6.QtCore import QTimer

    QTimer.singleShot(50, _start_initial_score)
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
