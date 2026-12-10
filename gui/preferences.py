"""Display preferences for the 2D diagram and the 3D pocket view.

Distances and radii are Angstrom. Font sizes are points.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


@dataclass
class DiagramPreferences:
    """User display settings. Radii are Angstrom. Font sizes are points."""

    background: str = "#FFFFFF"
    residue_font_pt: int = 8
    residue_color: str = "#1D232B"
    distance_font_pt: int = 8
    distance_color: str = "#333333"
    distance_decimals: int = 1
    show_distance_labels: bool = True
    show_3d_distance_labels: bool = True
    show_3d_residue_labels: bool = True
    label_3d_font_pt: int = 14
    label_3d_color: str = "#1A1A1A"
    line_scale_2d: float = 1.0
    line_radius_3d: float = 0.07
    equal_circles: bool = False
    ligand_style: str = "ball_and_stick"
    protein_style: str = "ball_and_stick"
    ligand_color_mode: str = "element"
    ligand_color: str = "#404040"
    protein_color_mode: str = "element"
    protein_color: str = "#5B7C99"
    stick_radius: float = 0.08
    ball_radius: float = 0.20
    cartoon_radius: float = 0.45
    full_protein: str = "off"
    show_hydrogens: bool = False
    show_legend: bool = True


class _ColorButton(QPushButton):
    """Small button that opens a color dialog. No physical units."""

    color_changed = Signal(str)

    def __init__(self, color: str, parent=None) -> None:
        super().__init__(parent)
        self._color = color
        self.setFixedSize(44, 22)
        self._paint()
        self.clicked.connect(self._pick)

    def color(self) -> str:
        """Current sRGB hex color."""
        return self._color

    def set_color(self, color: str) -> None:
        """Set the sRGB hex color and announce it. No physical units."""
        if color == self._color:
            return
        self._color = color
        self._paint()
        self.color_changed.emit(self._color)

    def _paint(self) -> None:
        self.setStyleSheet(f"background-color: {self._color}; border: 1px solid #66707A;")

    def _pick(self) -> None:
        chosen = QColorDialog.getColor(QColor(self._color), self, "Choose color")
        if not chosen.isValid():
            return
        self._color = chosen.name()
        self._paint()
        self.color_changed.emit(self._color)


def _spin_int(low: int, high: int, value: int) -> QSpinBox:
    box = QSpinBox()
    box.setRange(low, high)
    box.setValue(value)
    return box


def _spin_float(low: float, high: float, value: float, step: float) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setSingleStep(step)
    box.setDecimals(2)
    box.setValue(value)
    return box


def _combo(pairs: list[tuple[str, str]], current: str) -> QComboBox:
    box = QComboBox()
    for label, key in pairs:
        box.addItem(label, key)
    index = box.findData(current)
    if index >= 0:
        box.setCurrentIndex(index)
    return box


class PreferencesPanel(QScrollArea):
    """Scrollable display settings. Radii are Angstrom. Font sizes are points."""

    preferencesChanged = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setMinimumWidth(280)
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(8, 8, 8, 8)

        self._background = _ColorButton("#FFFFFF")
        self._residue_font = _spin_int(6, 28, 8)
        self._residue_color = _ColorButton("#1D232B")
        self._distance_font = _spin_int(6, 28, 8)
        self._distance_color = _ColorButton("#333333")
        self._decimals = _spin_int(1, 2, 1)
        self._show_distance = QCheckBox("Show 2D distance labels")
        self._show_distance.setChecked(True)
        self._line_2d = _spin_float(0.4, 3.0, 1.0, 0.1)
        self._equal = QCheckBox("Equal residue circles")
        self._equal.setToolTip("Draw every residue circle at the same size. The default size follows how many lines are drawn.")

        two_d = QGroupBox("2D diagram")
        form = QFormLayout(two_d)
        form.addRow("Background", self._background)
        form.addRow("Residue font", self._residue_font)
        form.addRow("Residue color", self._residue_color)
        form.addRow("Distance font", self._distance_font)
        form.addRow("Distance color", self._distance_color)
        form.addRow("Distance decimals", self._decimals)
        form.addRow(self._show_distance)
        form.addRow("Line width scale", self._line_2d)
        form.addRow(self._equal)
        layout.addWidget(two_d)

        self._ligand_style = _combo(
            [("Ball and stick", "ball_and_stick"), ("Sticks", "sticks"), ("Spheres", "spheres")],
            "ball_and_stick",
        )
        self._protein_style = _combo(
            [
                ("Ball and stick", "ball_and_stick"),
                ("Sticks", "sticks"),
                ("Spheres", "spheres"),
                ("Cartoon", "cartoon"),
            ],
            "ball_and_stick",
        )
        self._ligand_mode = _combo([("Element", "element"), ("Single color", "single")], "element")
        self._ligand_color = _ColorButton("#404040")
        self._protein_mode = _combo([("Element", "element"), ("Single color", "single")], "element")
        self._protein_color = _ColorButton("#5B7C99")
        self._stick = _spin_float(0.03, 0.30, 0.08, 0.01)
        self._ball = _spin_float(0.08, 0.70, 0.20, 0.02)
        self._cartoon = _spin_float(0.15, 1.20, 0.45, 0.05)
        self._full_protein = _combo(
            [
                ("Off", "off"),
                ("Cartoon", "cartoon"),
                ("Sticks", "sticks"),
                ("Ball and stick", "ball_and_stick"),
                ("Spheres", "spheres"),
                ("Surface", "surface"),
            ],
            "off",
        )
        self._full_protein.setToolTip(
            "Draw the whole protein. Interacting residues keep the Protein style. "
            "If that style is Cartoon, they are drawn as ball and stick so they stay visible."
        )
        self._line_3d = _spin_float(0.02, 0.25, 0.07, 0.01)
        self._hydrogens = QCheckBox("Show hydrogens")
        self._legend = QCheckBox("Show 3D legend")
        self._legend.setChecked(True)

        three = QGroupBox("3D representation")
        form3 = QFormLayout(three)
        form3.addRow("Ligand", self._ligand_style)
        form3.addRow("Protein", self._protein_style)
        form3.addRow("Ligand color", self._ligand_mode)
        form3.addRow("Ligand swatch", self._ligand_color)
        form3.addRow("Protein color", self._protein_mode)
        form3.addRow("Protein swatch", self._protein_color)
        form3.addRow("Stick radius (A)", self._stick)
        form3.addRow("Ball radius (A)", self._ball)
        form3.addRow("Cartoon radius (A)", self._cartoon)
        form3.addRow("Full protein", self._full_protein)
        form3.addRow("Contact radius (A)", self._line_3d)
        form3.addRow(self._hydrogens)
        form3.addRow(self._legend)
        layout.addWidget(three)

        self._show_res_3d = QCheckBox("Show residue names")
        self._show_res_3d.setChecked(True)
        self._show_dist_3d = QCheckBox("Show 3D distance labels")
        self._show_dist_3d.setChecked(True)
        self._font_3d = _spin_int(8, 32, 14)
        self._color_3d = _ColorButton("#1A1A1A")

        labels = QGroupBox("3D labels")
        form_l = QFormLayout(labels)
        form_l.addRow(self._show_res_3d)
        form_l.addRow(self._show_dist_3d)
        form_l.addRow("Font size", self._font_3d)
        form_l.addRow("Label color", self._color_3d)
        hint = QLabel(
            "Drag a 2D distance, or a 3D residue name or distance, to move it aside. "
            "3D labels follow the structure when you rotate and stay in front of the protein."
        )
        hint.setWordWrap(True)
        form_l.addRow(hint)
        layout.addWidget(labels)
        layout.addStretch(1)
        self.setWidget(root)
        self._wire()

    def value(self) -> DiagramPreferences:
        """Current settings. Radii are Angstrom. Font sizes are points."""
        return DiagramPreferences(
            background=self._background.color(),
            residue_font_pt=self._residue_font.value(),
            residue_color=self._residue_color.color(),
            distance_font_pt=self._distance_font.value(),
            distance_color=self._distance_color.color(),
            distance_decimals=self._decimals.value(),
            show_distance_labels=self._show_distance.isChecked(),
            show_3d_distance_labels=self._show_dist_3d.isChecked(),
            show_3d_residue_labels=self._show_res_3d.isChecked(),
            label_3d_font_pt=self._font_3d.value(),
            label_3d_color=self._color_3d.color(),
            line_scale_2d=float(self._line_2d.value()),
            line_radius_3d=float(self._line_3d.value()),
            equal_circles=self._equal.isChecked(),
            ligand_style=str(self._ligand_style.currentData()),
            protein_style=str(self._protein_style.currentData()),
            ligand_color_mode=str(self._ligand_mode.currentData()),
            ligand_color=self._ligand_color.color(),
            protein_color_mode=str(self._protein_mode.currentData()),
            protein_color=self._protein_color.color(),
            stick_radius=float(self._stick.value()),
            ball_radius=float(self._ball.value()),
            cartoon_radius=float(self._cartoon.value()),
            full_protein=str(self._full_protein.currentData()),
            show_hydrogens=self._hydrogens.isChecked(),
            show_legend=self._legend.isChecked(),
        )

    def _wire(self) -> None:
        widgets = (
            self._residue_font,
            self._distance_font,
            self._decimals,
            self._font_3d,
            self._line_2d,
            self._line_3d,
            self._stick,
            self._ball,
            self._cartoon,
            self._ligand_style,
            self._protein_style,
            self._full_protein,
            self._ligand_mode,
            self._protein_mode,
        )
        for widget in widgets:
            if hasattr(widget, "valueChanged"):
                widget.valueChanged.connect(self._emit)
            else:
                widget.currentIndexChanged.connect(self._emit)
        for box in (
            self._show_distance,
            self._equal,
            self._hydrogens,
            self._legend,
            self._show_res_3d,
            self._show_dist_3d,
        ):
            box.toggled.connect(self._emit)
        for button in (self._background, self._residue_color, self._distance_color, self._ligand_color, self._protein_color, self._color_3d):
            button.color_changed.connect(lambda _color: self._emit())

    def set_3d_distance_labels(self, show: bool) -> None:
        """Match the 3D view checkbox without redrawing. No units."""
        self._show_dist_3d.blockSignals(True)
        self._show_dist_3d.setChecked(show)
        self._show_dist_3d.blockSignals(False)

    def _emit(self, *_args: object) -> None:
        self.preferencesChanged.emit(self.value())
