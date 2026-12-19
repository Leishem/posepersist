"""Embedded PyVista 3D pocket and interaction viewer for the PySide6 widget.

Coordinates are Angstrom. Atom colours follow CPK element colours. Interaction
line colours are the contact-type palette in viz.style.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyvista as pv
import vtk
from core.elements import WATER_NAMES
from core.structure import AtomRecord, Structure
from PySide6.QtCore import QEvent, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget
from pyvistaqt import QtInteractor
from viz.style import CROWD_TYPES, RING_CENTER_TYPES, STACK_TYPES, TYPE_COLORS, display_contacts, edge_style, is_ring_ring_stack, shown_contact_type, type_label

from gui.preferences import DiagramPreferences

# CPK-like sRGB colours. Ligand carbon is darker so the ligand reads apart from the pocket.
_ELEMENT_COLORS: dict[str, str] = {
    "H": "#C5C8CE",
    "C": "#C4C4C4",
    "N": "#3050F8",
    "O": "#E02020",
    "S": "#E0D020",
    "P": "#FF8000",
    "F": "#70D000",
    "CL": "#1EC01E",
    "BR": "#A62929",
    "I": "#940094",
}
_LIGAND_CARBON = "#4A4A4A"


def _is_water_atom(atom: AtomRecord) -> bool:
    """Return whether an atom belongs to a water residue. No units."""
    return atom.role == "water" or atom.resname.upper() in WATER_NAMES


def _mean_coord(atoms: list[AtomRecord]) -> np.ndarray:
    """Mean coordinate of the given atoms, Angstrom."""
    return np.mean(np.vstack([np.asarray(atom.coord, dtype=float) for atom in atoms]), axis=0)


def _ring_centroid(atoms: list[AtomRecord]) -> np.ndarray | None:
    """Centroid of three or more heavy atoms, Angstrom. None when the side is not a ring."""
    heavy = [atom for atom in atoms if atom.element.upper() != "H"]
    if len(heavy) < 3:
        return None
    return _mean_coord(heavy)


def _partner_point(atoms: list[AtomRecord]) -> np.ndarray:
    """Visible heavy atom the line should meet. Coordinates are Angstrom.

    A listed hydrogen is not drawn, so the line ends on the heavy atom it is bonded to.
    """
    heavy = [atom for atom in atoms if atom.element.upper() != "H"]
    chosen = heavy[0] if heavy else atoms[0]
    return np.asarray(chosen.coord, dtype=float)


def _water_point(atoms: list[AtomRecord]) -> np.ndarray:
    """Water oxygen coordinate, Angstrom. Falls back to the first listed water atom."""
    oxygens = [atom for atom in atoms if atom.element.upper() == "O"]
    return np.asarray((oxygens or atoms)[0].coord, dtype=float)


def _residue_key(contact: dict) -> tuple[str, int, str, str]:
    """Return the protein residue key used to group lines. No units."""
    residue = contact.get("residue_id") or {}
    return (
        str(residue.get("chain_id", "")),
        int(residue.get("resseq", 0)),
        str(residue.get("icode", "")).strip(),
        str(residue.get("resname", "")),
    )


def _contact_end(atoms: list[AtomRecord]) -> tuple[np.ndarray, bool]:
    """Ring center when the side lists a ring, otherwise the drawn heavy atom. Angstrom."""
    centroid = _ring_centroid(atoms)
    if centroid is not None:
        return centroid, True
    return _partner_point(atoms), False


def _side_point(atoms: list[AtomRecord], *, prefer_ring: bool) -> tuple[np.ndarray, bool]:
    """Return the line endpoint and whether it is a ring center. Coordinates are Angstrom."""
    if prefer_ring:
        centroid = _ring_centroid(atoms)
        if centroid is not None:
            return centroid, True
        return _partner_point(atoms), False
    if all(_is_water_atom(atom) for atom in atoms):
        return _water_point(atoms), False
    heavy = [atom for atom in atoms if atom.element.upper() != "H"]
    use = heavy or atoms
    if len(use) == 1:
        return np.asarray(use[0].coord, dtype=float), False
    return _mean_coord(use), False


def _element_color(atom: AtomRecord) -> str:
    """Return the sRGB colour for one atom. No physical units."""
    element = atom.element.upper()
    if element == "C" and atom.role == "ligand":
        return _LIGAND_CARBON
    return _ELEMENT_COLORS.get(element, "#8A8A8A")


def _dashed_segments(start: np.ndarray, end: np.ndarray, *, pieces: int = 9) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split one segment into alternating drawn pieces. Coordinates are Angstrom."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for index in range(pieces):
        if index % 2 == 1:
            continue
        a = start + (end - start) * (index / pieces)
        b = start + (end - start) * ((index + 1) / pieces)
        out.append((a, b))
    if out:
        out[0] = (start, out[0][1])
        out[-1] = (out[-1][0], end)
    return out


@dataclass
class _ContactLine:
    """One 3D contact segment. Coordinates are Angstrom. Width is a screen hint."""

    start: np.ndarray
    end: np.ndarray
    colour: str
    dashed: bool
    width: float
    key: str
    distance_a: float


def _ca_traces(structure: Structure) -> list[np.ndarray]:
    """Return contiguous C-alpha traces for protein chains. Coordinates are Angstrom.

    A gap of more than one residue starts a new trace, so a missing segment is
    not drawn as a straight line across the protein.
    """
    seen: set[tuple[str, int, str]] = set()
    chains: dict[str, list[tuple[int, np.ndarray]]] = {}
    for atom in structure.atoms:
        if atom.role != "protein" or atom.name != "CA":
            continue
        key = (atom.chain_id, atom.resseq, atom.icode.strip())
        if key in seen:
            continue
        seen.add(key)
        chains.setdefault(atom.chain_id, []).append((atom.resseq, np.asarray(atom.coord, dtype=float)))
    traces: list[np.ndarray] = []
    for items in chains.values():
        items.sort(key=lambda item: item[0])
        segment: list[np.ndarray] = []
        previous: int | None = None
        for resseq, coord in items:
            if previous is not None and resseq - previous > 1 and len(segment) >= 2:
                traces.append(np.vstack(segment))
                segment = []
            elif previous is not None and resseq - previous > 1:
                segment = []
            segment.append(coord)
            previous = resseq
        if len(segment) >= 2:
            traces.append(np.vstack(segment))
    return traces


def _density_surface(coords: np.ndarray, spacing: float = 1.7) -> pv.PolyData | None:
    """Coarse density isosurface around atom centers. Coordinates and spacing are Angstrom."""
    pad = 4.5
    origin = coords.min(axis=0) - pad
    far = coords.max(axis=0) + pad
    dims = np.maximum(np.ceil((far - origin) / spacing).astype(int) + 1, 2)
    while int(np.prod(dims)) > 1_200_000:
        spacing *= 1.25
        dims = np.maximum(np.ceil((far - origin) / spacing).astype(int) + 1, 2)
    nx, ny, nz = (int(value) for value in dims)
    grid = np.zeros((nx, ny, nz), dtype=np.float32)
    sigma = 1.4
    radius = max(1, int(np.ceil(2.8 / spacing)))
    inv = 1.0 / (2.0 * sigma * sigma)
    for coord in coords:
        cx, cy, cz = (coord - origin) / spacing
        ix0, iy0, iz0 = int(cx), int(cy), int(cz)
        for dz in range(-radius, radius + 1):
            iz = iz0 + dz
            if iz < 0 or iz >= nz:
                continue
            for dy in range(-radius, radius + 1):
                iy = iy0 + dy
                if iy < 0 or iy >= ny:
                    continue
                for dx in range(-radius, radius + 1):
                    ix = ix0 + dx
                    if ix < 0 or ix >= nx:
                        continue
                    ddx = (ix + 0.5 - cx) * spacing
                    ddy = (iy + 0.5 - cy) * spacing
                    ddz = (iz + 0.5 - cz) * spacing
                    grid[ix, iy, iz] += np.exp(-(ddx * ddx + ddy * ddy + ddz * ddz) * inv)
    image = pv.ImageData(
        dimensions=(nx, ny, nz),
        spacing=(spacing, spacing, spacing),
        origin=(float(origin[0]), float(origin[1]), float(origin[2])),
    )
    image.point_data["density"] = grid.ravel(order="F")
    try:
        surface = image.contour([0.55])
    except Exception:
        return None
    if surface.n_points < 10:
        return None
    return surface


def _hex_rgb(color: str) -> tuple[float, float, float]:
    """Convert an sRGB hex color to 0-1 channels."""
    text = color.lstrip("#")
    return tuple(int(text[index : index + 2], 16) / 255.0 for index in (0, 2, 4))


def center_rgb_content(
    rgb: np.ndarray,
    background: tuple[int, int, int],
    *,
    pad: int,
    footer: int,
) -> np.ndarray:
    """Crop to the drawn structure, center it, and leave a blank footer. Pixels.

    `background` is sRGB 0-255. The footer is reserved for the interaction key.
    """
    image = np.asarray(rgb)[:, :, :3]
    bg = np.asarray(background, dtype=np.int16)
    diff = np.max(np.abs(image.astype(np.int16) - bg), axis=2)
    ys, xs = np.nonzero(diff > 18)
    height, width = image.shape[:2]
    if xs.size == 0:
        x0, y0, x1, y1 = 0, 0, width, height
    else:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = np.ascontiguousarray(image[y0:y1, x0:x1])
    crop_h, crop_w = crop.shape[:2]
    pad = max(0, int(pad))
    footer = max(0, int(footer))
    canvas = np.empty((crop_h + 2 * pad + footer, crop_w + 2 * pad, 3), dtype=np.uint8)
    canvas[:] = np.asarray(background, dtype=np.uint8)
    canvas[pad : pad + crop_h, pad : pad + crop_w] = crop
    if footer:
        canvas[-footer:, :] = 255
    return canvas


def _atom_draw_style(atom: AtomRecord, prefs: DiagramPreferences) -> str:
    """Return sticks, ball_and_stick, spheres, or cartoon for one atom. No units."""
    if atom.role == "ligand":
        return prefs.ligand_style
    if atom.role == "water":
        return "ball_and_stick"
    if prefs.full_protein != "off" and prefs.protein_style == "cartoon":
        return "ball_and_stick"
    return prefs.protein_style


def _atom_color(atom: AtomRecord, prefs: DiagramPreferences) -> str:
    """Return the sRGB colour used for one atom. No physical units."""
    if atom.role == "ligand" and prefs.ligand_color_mode == "single":
        return prefs.ligand_color
    if atom.role not in {"ligand", "water"} and prefs.protein_color_mode == "single":
        return prefs.protein_color
    return _element_color(atom)


class InteractionView3D(QWidget):
    """3D stick viewer for the ligand, contacting residues, and coloured interaction lines."""

    distanceLabelsChanged = Signal(bool)

    def __init__(self, parent=None, *, off_screen: bool = False) -> None:
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        label_bar = QHBoxLayout()
        self.distance_labels_cb = QCheckBox("Distance labels")
        self.distance_labels_cb.setChecked(True)
        self.distance_labels_cb.setToolTip("Show or hide the distance captions in the 3D view.")
        label_bar.addWidget(self.distance_labels_cb)
        label_bar.addStretch(1)
        self._layout.addLayout(label_bar)
        self.plotter = QtInteractor(self, off_screen=off_screen)
        self.plotter.set_background("#F7F7F5")
        self._layout.addWidget(self.plotter.interactor)
        self.legend = QLabel("Atoms: C grey (ligand carbon dark), N blue, O red, S yellow.")
        self.legend.setWordWrap(True)
        self.legend.setTextFormat(Qt.TextFormat.RichText)
        self.legend.setStyleSheet("color: #1A1A1A; font-size: 12px; padding: 4px;")
        self._layout.addWidget(self.legend)
        self._prefs = DiagramPreferences()
        self._structure: Structure | None = None
        self._report: dict | None = None
        self._shown: list[dict] | None = None
        self._label_offsets: dict[str, tuple[float, float]] = {}
        self._overlays: dict[str, tuple[vtk.vtkTextActor, np.ndarray, str]] = {}
        self._residue_label_specs: list[tuple[str, np.ndarray, str]] = []
        self._pair_lines: list[_ContactLine] = []
        self._drag_key: str | None = None
        self._drag_display: tuple[float, float] | None = None
        self._placing_labels = False
        self._capturing = False
        self._legend_rows: list[tuple[str, str]] = []
        self._tracked_camera: vtk.vtkCamera | None = None
        self._camera_observer: int | None = None
        self.plotter.interactor.installEventFilter(self)
        self.distance_labels_cb.toggled.connect(self._on_distance_labels_toggled)
        self._bind_view_events()

    def apply_preferences(self, prefs: DiagramPreferences) -> None:
        """Redraw with new display settings. Radii are Angstrom.

        Changing the full-protein style frames the new scene. Other changes keep the camera.
        """
        reset = prefs.full_protein != self._prefs.full_protein
        self.distance_labels_cb.blockSignals(True)
        self.distance_labels_cb.setChecked(prefs.show_3d_distance_labels)
        self.distance_labels_cb.blockSignals(False)
        self._prefs = prefs
        if self._structure is not None and self._report is not None:
            self.set_complex(self._structure, self._report, self._shown, reset_camera=reset)

    def set_complex(
        self,
        structure: Structure,
        report: dict,
        contacts: list[dict] | None = None,
        *,
        reset_camera: bool = True,
    ) -> None:
        """Draw sticks and interaction lines. Coordinates are Angstrom.

        `contacts` is the visible subset. When omitted, every contact in `report` is drawn.
        """
        self._structure = structure
        self._report = report
        shown = list(contacts) if contacts is not None else display_contacts(report)
        self._shown = shown
        camera = None if reset_camera else self.plotter.camera_position
        self._clear_labels()
        self.plotter.clear()
        self.plotter.set_background(self._prefs.background)
        by_idx: dict[int, AtomRecord] = {atom.index: atom for atom in structure.atoms}
        residue_keys, pair_lines, markers = self._contact_geometry(shown, by_idx)
        visible = self._visible_atoms(structure, residue_keys)
        if self._prefs.full_protein != "off":
            self._draw_full_protein(structure, by_idx)
        self._draw_sticks(structure, by_idx, visible)
        self._draw_interactions(pair_lines)
        self._draw_ring_centers(markers)
        residue_labels = self._residue_label_points(by_idx, visible, residue_keys)
        self._set_legend(shown)
        self._track_camera()
        if camera is None:
            self.plotter.reset_camera()
        else:
            self.plotter.camera_position = camera
        self._residue_label_specs = residue_labels
        self._pair_lines = pair_lines
        self._build_labels(residue_labels, pair_lines)
        self.plotter.render()

    def _on_distance_labels_toggled(self, checked: bool) -> None:
        """Show or hide 3D distance captions without moving the camera. Distances are Angstrom."""
        if checked == self._prefs.show_3d_distance_labels:
            return
        self._prefs = replace(self._prefs, show_3d_distance_labels=checked)
        self._clear_labels()
        self._build_labels(self._residue_label_specs, self._pair_lines)
        self.plotter.render()
        self.distanceLabelsChanged.emit(checked)

    def _contact_geometry(
        self,
        contacts: list[dict],
        by_idx: dict[int, AtomRecord],
    ) -> tuple[set[tuple[str, int, str, str]], list[_ContactLine], list[tuple[np.ndarray, str]]]:
        """Return residue keys, contact lines, and ring-center markers. Coordinates are Angstrom."""
        residue_keys: set[tuple[str, int, str, str]] = set()
        lines: list[_ContactLine] = []
        markers: list[tuple[np.ndarray, str]] = []
        crowd: dict[tuple[str, int, str, str], list[dict]] = {}
        for contact in contacts:
            ctype = shown_contact_type(contact)
            key = _residue_key(contact)
            if ctype in CROWD_TYPES:
                crowd.setdefault(key, []).append(contact)
                continue
            if ctype in STACK_TYPES and not is_ring_ring_stack(contact):
                continue
            self._append_contact_line(contact, by_idx, residue_keys, lines, markers)
        for key, group in crowd.items():
            self._append_crowd_line(key, group, by_idx, residue_keys, lines, markers)
        return residue_keys, lines, markers

    def _append_crowd_line(
        self,
        key: tuple[str, int, str, str],
        group: list[dict],
        by_idx: dict[int, AtomRecord],
        residue_keys: set[tuple[str, int, str, str]],
        lines: list[_ContactLine],
        markers: list[tuple[np.ndarray, str]],
    ) -> None:
        """Draw one line for a residue's hydrophobic atom pairs. Coordinates are Angstrom.

        The line meets the heavy atoms of the shortest pair. A side that lists a
        whole ring ends at that ring center instead.
        """
        representative = min(group, key=lambda contact: float(contact.get("distance", 99.0)))
        ligand_atoms = [by_idx[int(atom["index"])] for atom in representative.get("ligand_atoms", []) if int(atom["index"]) in by_idx]
        protein_atoms = [by_idx[int(atom["index"])] for atom in representative.get("protein_atoms", []) if int(atom["index"]) in by_idx]
        if not ligand_atoms or not protein_atoms:
            return
        for atom in protein_atoms:
            residue_keys.add(atom.residue_key())
        if key not in residue_keys:
            residue_keys.add(key)
        start, start_ring = _contact_end(ligand_atoms)
        end, end_ring = _contact_end(protein_atoms)
        style = edge_style(representative)
        ctype = shown_contact_type(representative)
        colour = TYPE_COLORS.get(ctype, style.color)
        width = 6.0 if ctype in STACK_TYPES else max(2.5, style.width_pt * 1.6)
        lines.append(
            _ContactLine(
                start,
                end,
                colour,
                style.dashed,
                width,
                str(representative.get("contact_id", "")) or f"crowd:{key}",
                float(representative.get("distance", 0.0)),
            )
        )
        if start_ring:
            markers.append((start, colour))
        if end_ring:
            markers.append((end, colour))

    def _append_contact_line(
        self,
        contact: dict,
        by_idx: dict[int, AtomRecord],
        residue_keys: set[tuple[str, int, str, str]],
        lines: list[_ContactLine],
        markers: list[tuple[np.ndarray, str]],
    ) -> None:
        """Draw one contact. Coordinates are Angstrom."""
        ligand_atoms = [by_idx[int(atom["index"])] for atom in contact.get("ligand_atoms", []) if int(atom["index"]) in by_idx]
        protein_atoms = [by_idx[int(atom["index"])] for atom in contact.get("protein_atoms", []) if int(atom["index"]) in by_idx]
        if not ligand_atoms or not protein_atoms:
            return
        for atom in protein_atoms:
            residue_keys.add(atom.residue_key())
        style = edge_style(contact)
        ctype = shown_contact_type(contact)
        colour = TYPE_COLORS.get(ctype, style.color)
        width = 6.0 if ctype in STACK_TYPES else max(2.5, style.width_pt * 1.6)
        if ctype == "water_bridge":
            waters = [atom for atom in protein_atoms if _is_water_atom(atom)]
            partners = [atom for atom in protein_atoms if atom not in waters]
            if waters:
                water_point = _water_point(waters)
                cid = str(contact.get("contact_id", "water"))
                distance_a = float(contact.get("distance", 0.0))
                lines.append(_ContactLine(_partner_point(ligand_atoms), water_point, colour, style.dashed, width, f"{cid}:a", distance_a))
                if partners:
                    lines.append(_ContactLine(water_point, _partner_point(partners), colour, style.dashed, width, f"{cid}:b", distance_a))
                return
        prefer_ring = ctype in RING_CENTER_TYPES
        start, start_ring = _side_point(ligand_atoms, prefer_ring=prefer_ring)
        end, end_ring = _side_point(protein_atoms, prefer_ring=prefer_ring)
        lines.append(
            _ContactLine(start, end, colour, style.dashed, width, str(contact.get("contact_id", "")) or "contact", float(contact.get("distance", 0.0)))
        )
        if start_ring:
            markers.append((start, colour))
        if end_ring:
            markers.append((end, colour))

    def _visible_atoms(self, structure: Structure, residue_keys: set[tuple[str, int, str, str]]) -> set[int]:
        """Return atom indices drawn as sticks. No physical units."""
        visible: set[int] = set()
        for atom in structure.atoms:
            element = atom.element.upper()
            if atom.role == "ligand" and element != "H":
                visible.add(atom.index)
            elif atom.role != "ligand" and atom.residue_key() in residue_keys and (element != "H" or atom.role == "water" or self._prefs.show_hydrogens):
                visible.add(atom.index)
            elif atom.role == "ligand" and element == "H" and self._prefs.show_hydrogens:
                visible.add(atom.index)
        return visible

    def _draw_sticks(self, structure: Structure, by_idx: dict[int, AtomRecord], visible: set[int]) -> None:
        """Draw the ligand and contacting residues. Coordinates and radii are Angstrom."""
        prefs = self._prefs
        for bond in structure.bonds:
            if bond.i not in visible or bond.j not in visible:
                continue
            left, right = by_idx[bond.i], by_idx[bond.j]
            if _atom_draw_style(left, prefs) in {"spheres", "cartoon"} or _atom_draw_style(right, prefs) in {"spheres", "cartoon"}:
                continue
            colour = "#5C616A"
            if prefs.ligand_color_mode == "single" and left.role == "ligand" and right.role == "ligand":
                colour = prefs.ligand_color
            elif prefs.protein_color_mode == "single" and left.role != "ligand" and right.role != "ligand":
                colour = prefs.protein_color
            tube = pv.Line(left.coord, right.coord).tube(radius=prefs.stick_radius, n_sides=12)
            self.plotter.add_mesh(tube, color=colour, smooth_shading=True, reset_camera=False)
        cartoon_groups: dict[tuple[str, int, str, str], list[AtomRecord]] = {}
        for index in visible:
            atom = by_idx[index]
            style = _atom_draw_style(atom, prefs)
            if style == "cartoon" and atom.name in {"N", "CA", "C"}:
                cartoon_groups.setdefault(atom.residue_key(), []).append(atom)
                continue
            if style == "cartoon":
                continue
            scale = 0.45 if style == "sticks" else 1.6 if style == "spheres" else 1.0
            radius = prefs.ball_radius * scale
            if atom.element.upper() == "H":
                radius *= 0.55
            sphere = pv.Sphere(radius=radius, center=atom.coord)
            self.plotter.add_mesh(sphere, color=_atom_color(atom, prefs), smooth_shading=True, reset_camera=False)
        order = {"N": 0, "CA": 1, "C": 2}
        ribbon = prefs.protein_color if prefs.protein_color_mode == "single" else "#5B7C99"
        for atoms in cartoon_groups.values():
            atoms.sort(key=lambda atom: order.get(atom.name, 9))
            points = [np.asarray(atom.coord, dtype=float) for atom in atoms]
            if len(points) >= 3:
                path = pv.Spline(np.vstack(points), n_points=24)
            elif len(points) == 2:
                path = pv.Line(points[0], points[1])
            else:
                sphere = pv.Sphere(radius=prefs.cartoon_radius, center=points[0])
                self.plotter.add_mesh(sphere, color=ribbon, smooth_shading=True, reset_camera=False)
                continue
            tube = path.tube(radius=prefs.cartoon_radius, n_sides=16)
            self.plotter.add_mesh(tube, color=ribbon, smooth_shading=True, reset_camera=False)

    def _draw_full_protein(self, structure: Structure, by_idx: dict[int, AtomRecord]) -> None:
        """Draw the whole protein in the selected style. Coordinates and radii are Angstrom."""
        mode = self._prefs.full_protein
        if mode == "cartoon":
            self._draw_protein_cartoon(structure)
        elif mode == "surface":
            self._draw_protein_surface(structure)
        elif mode in {"sticks", "ball_and_stick", "spheres"}:
            self._draw_protein_atoms(structure, by_idx, mode)

    def _draw_protein_cartoon(self, structure: Structure) -> None:
        """Draw one backbone tube per contiguous chain. Coordinates and the radius are Angstrom."""
        traces = _ca_traces(structure)
        ribbon = self._prefs.protein_color if self._prefs.protein_color_mode == "single" else "#7BA3C9"
        radius = self._prefs.cartoon_radius
        for trace in traces:
            if len(trace) >= 3:
                path = pv.Spline(trace, n_points=max(len(trace) * 4, 12))
            else:
                path = pv.Line(trace[0], trace[1])
            tube = path.tube(radius=radius, n_sides=16)
            self.plotter.add_mesh(tube, color=ribbon, smooth_shading=True, reset_camera=False)

    def _protein_context_atoms(self, structure: Structure) -> list[AtomRecord]:
        """Heavy protein atoms, plus hydrogens when that switch is on. No units."""
        atoms: list[AtomRecord] = []
        for atom in structure.atoms:
            if atom.role != "protein":
                continue
            if atom.element.upper() == "H" and not self._prefs.show_hydrogens:
                continue
            atoms.append(atom)
        return atoms

    def _draw_protein_atoms(self, structure: Structure, by_idx: dict[int, AtomRecord], mode: str) -> None:
        """Draw every protein atom as sticks, balls, or both. Radii are Angstrom."""
        atoms = self._protein_context_atoms(structure)
        if not atoms:
            return
        prefs = self._prefs
        if mode in {"sticks", "ball_and_stick"}:
            grouped: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
            wanted = {atom.index for atom in atoms}
            for bond in structure.bonds:
                if bond.i not in wanted or bond.j not in wanted:
                    continue
                left, right = by_idx[bond.i], by_idx[bond.j]
                colour = _atom_color(left, prefs)
                grouped.setdefault(colour, []).append((left.coord, right.coord))
            width = max(2.0, prefs.stick_radius * 40.0)
            for colour, segments in grouped.items():
                points = np.vstack([np.vstack(pair) for pair in segments])
                cells = np.hstack([np.array([2, index * 2, index * 2 + 1], dtype=np.int64) for index in range(len(segments))])
                mesh = pv.PolyData(points, lines=cells)
                self.plotter.add_mesh(mesh, color=colour, render_lines_as_tubes=True, line_width=width, reset_camera=False)
        if mode in {"ball_and_stick", "spheres"}:
            scale = 0.45 if mode == "ball_and_stick" else 1.35
            radius = max(0.12, prefs.ball_radius * scale)
            sphere = pv.Sphere(radius=radius, theta_resolution=10, phi_resolution=10)
            by_colour: dict[str, list[np.ndarray]] = {}
            for atom in atoms:
                by_colour.setdefault(_atom_color(atom, prefs), []).append(np.asarray(atom.coord, dtype=float))
            for colour, coords in by_colour.items():
                cloud = pv.PolyData(np.vstack(coords))
                glyphs = cloud.glyph(geom=sphere, scale=False, orient=False)
                self.plotter.add_mesh(glyphs, color=colour, smooth_shading=True, reset_camera=False)

    def _draw_protein_surface(self, structure: Structure) -> None:
        """Draw a coarse molecular surface around the protein. Coordinates are Angstrom."""
        atoms = [atom for atom in self._protein_context_atoms(structure) if atom.element.upper() != "H"]
        if len(atoms) < 8:
            return
        coords = np.vstack([np.asarray(atom.coord, dtype=float) for atom in atoms])
        surface = _density_surface(coords)
        if surface is None:
            return
        colour = self._prefs.protein_color if self._prefs.protein_color_mode == "single" else "#8FB4D6"
        self.plotter.add_mesh(surface, color=colour, opacity=0.42, smooth_shading=True, reset_camera=False)

    def _draw_ring_centers(self, markers: list[tuple[np.ndarray, str]]) -> None:
        """Draw a small sphere at each ring center. Coordinates are Angstrom."""
        for center, colour in markers:
            sphere = pv.Sphere(radius=0.42, center=np.asarray(center, dtype=float))
            self.plotter.add_mesh(sphere, color=colour, smooth_shading=True, reset_camera=False)

    def _draw_interactions(self, pair_lines: list[_ContactLine]) -> None:
        """Draw contact lines in the interaction colour. Coordinates are Angstrom."""
        for line in pair_lines:
            pieces = _dashed_segments(line.start, line.end) if line.dashed else [(line.start, line.end)]
            radius = self._prefs.line_radius_3d * (1.5 if line.width >= 6.0 else 1.0)
            for left, right in pieces:
                tube = pv.Line(np.asarray(left, dtype=float), np.asarray(right, dtype=float)).tube(radius=radius, n_sides=12)
                self.plotter.add_mesh(tube, color=line.colour, smooth_shading=True, reset_camera=False)

    def _residue_label_points(
        self,
        by_idx: dict[int, AtomRecord],
        visible: set[int],
        residue_keys: set[tuple[str, int, str, str]],
    ) -> list[tuple[str, np.ndarray, str]]:
        """Return residue-name anchors. Coordinates are Angstrom."""
        grouped: dict[tuple[str, int, str, str], list[np.ndarray]] = {}
        ligand_points = [by_idx[index].coord for index in visible if by_idx[index].role == "ligand"]
        ligand_center = np.mean(np.vstack(ligand_points), axis=0) if ligand_points else np.zeros(3)
        for index in visible:
            atom = by_idx[index]
            if atom.role == "ligand" or atom.residue_key() not in residue_keys:
                continue
            grouped.setdefault(atom.residue_key(), []).append(np.asarray(atom.coord, dtype=float))
        labels: list[tuple[str, np.ndarray, str]] = []
        for key, coords in grouped.items():
            centroid = np.mean(np.vstack(coords), axis=0)
            direction = centroid - ligand_center
            length = float(np.linalg.norm(direction))
            if length > 1e-6:
                centroid = centroid + direction / length * 2.6
            chain, resseq, _icode, resname = key
            labels.append((f"res:{chain}:{resseq}:{resname}", centroid, f"{resname} {chain}{resseq}"))
        return labels

    def _set_legend(self, contacts: list[dict]) -> None:
        """Write the interaction colour key for the contacts on screen. No units."""
        seen: list[str] = []
        swatches: list[str] = []
        legend_rows: list[list[str]] = []
        for contact in contacts:
            contact_type = shown_contact_type(contact)
            if not contact_type or contact_type in seen:
                continue
            seen.append(contact_type)
            colour = TYPE_COLORS.get(contact_type, "#666666")
            label = type_label(contact_type)
            swatches.append(f'<span style="color:{colour};">&#9632;</span> {label}')
            legend_rows.append([label, colour])
        if self._prefs.ligand_color_mode == "single":
            swatch = f'<span style="color:{self._prefs.ligand_color};">&#9632;</span>'
            atom_key = f"Atoms: ligand drawn in one colour {swatch}, protein C grey, N blue, O red, S yellow."
        else:
            atom_key = "Atoms: C grey (ligand carbon dark), N blue, O red, S yellow."
        dash_key = "Dashed line: uncertain prediction or an unfavorable contact. Solid line: a geometry contact."
        body = atom_key + "<br>" + dash_key
        if swatches:
            body += "<br>" + "&nbsp;&nbsp;".join(swatches)
        self._legend_rows = [(label, colour) for label, colour in legend_rows]
        self.legend.setText(body)
        self.legend.setVisible(self._prefs.show_legend)
        if self._prefs.show_legend and legend_rows:
            legend = self.plotter.add_legend(legend_rows, bcolor="white", face="rectangle", size=(0.2, 0.2))
            self._place_legend(legend, len(legend_rows))

    def _place_legend(self, legend: vtk.vtkLegendBoxActor, n_rows: int) -> None:
        """Keep the interaction key inside the 3D view. Positions are viewport fractions.

        A short key used to be shifted right by its own height, so one or two
        entries crossed the edge and sat under the side panel.

        VTK scales the key's text to fill the box it is given, and the box is
        measured in viewport fractions, so a fixed width made the lettering grow
        with the panel and crowd the molecule in a wide window. The width is
        therefore derived from the height and the panel's pixel aspect, which
        holds the box at a near-constant shape and the text at a readable size
        whatever the window does. No physical units.
        """
        size = getattr(self.plotter, "window_size", None) or (800, 600)
        panel_w, panel_h = float(size[0]) or 800.0, float(size[1]) or 600.0
        height = min(0.45, max(0.06, 0.030 * n_rows + 0.018))
        width = min(0.46, max(0.08, height * 2.9 * (panel_h / max(panel_w, 1.0))))
        legend.SetPosition(max(0.0, 1.0 - width - 0.02), max(0.0, 1.0 - height - 0.02))
        legend.SetPosition2(width, height)

    def _bind_view_events(self) -> None:
        """Follow the camera. Label dragging is a Qt event filter, because the plotter wrapper hides VTK clicks."""
        iren = getattr(self.plotter, "iren", None)
        raw = getattr(iren, "interactor", None) if iren is not None else None
        if raw is not None:
            style = raw.GetInteractorStyle()
            if style is not None:
                style.AddObserver("InteractionEvent", self._on_view_changed)
                style.AddObserver("EndInteractionEvent", self._on_view_changed)
        ren_win = self.plotter.ren_win
        if ren_win is not None:
            ren_win.AddObserver("WindowResizeEvent", self._on_view_changed)
        self._track_camera()

    def _track_camera(self) -> None:
        """Follow the active camera so labels move with the structure. No units."""
        camera = self.plotter.renderer.GetActiveCamera()
        if camera is None or camera is self._tracked_camera:
            return
        if self._tracked_camera is not None and self._camera_observer is not None:
            self._tracked_camera.RemoveObserver(self._camera_observer)
        self._tracked_camera = camera
        self._camera_observer = camera.AddObserver("ModifiedEvent", self._on_view_changed)

    def _build_labels(self, residue_labels: list[tuple[str, np.ndarray, str]], pair_lines: list[_ContactLine]) -> None:
        """Add residue names and distance labels anchored in the scene. Coordinates are Angstrom."""
        specs: list[tuple[str, np.ndarray, str]] = []
        if self._prefs.show_3d_residue_labels:
            specs.extend(residue_labels)
        if self._prefs.show_3d_distance_labels:
            decimals = self._prefs.distance_decimals
            for line in pair_lines:
                midpoint = 0.5 * (np.asarray(line.start, dtype=float) + np.asarray(line.end, dtype=float))
                specs.append((f"dist:{line.key}", midpoint, f"{line.distance_a:.{decimals}f} A"))
        for key, point, text in specs:
            self._add_overlay_label(key, np.asarray(point, dtype=float), text)
        self._place_overlay_labels()
        QTimer.singleShot(0, self._place_overlay_labels)
        QTimer.singleShot(200, self._place_overlay_labels)

    def _add_overlay_label(self, key: str, anchor: np.ndarray, text: str) -> None:
        """Add one screen label. `anchor` is Angstrom. The label is not depth-tested."""
        actor = vtk.vtkTextActor()
        actor.SetInput(text)
        actor.GetPositionCoordinate().SetCoordinateSystemToDisplay()
        prop = actor.GetTextProperty()
        prop.SetFontFamilyToArial()
        prop.SetFontSize(max(16, int(self._prefs.label_3d_font_pt)))
        prop.SetColor(*_hex_rgb(self._prefs.label_3d_color))
        prop.SetBold(True)
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        prop.SetBackgroundColor(1.0, 1.0, 1.0)
        prop.SetBackgroundOpacity(0.92)
        self.plotter.renderer.AddViewProp(actor)
        self._overlays[key] = (actor, np.asarray(anchor, dtype=float), text)

    def _viewport_ready(self) -> bool:
        """Return whether the 3D view has a real pixel size. No units."""
        width, height = self.plotter.renderer.GetSize()
        return int(width) > 1 and int(height) > 1

    def _project(self, point: np.ndarray) -> tuple[float, float] | None:
        """Project a world point to display pixels. World coordinates are Angstrom.

        None means the point is behind the camera. A zero-size view is not a miss.
        """
        renderer = self.plotter.renderer
        renderer.SetWorldPoint(float(point[0]), float(point[1]), float(point[2]), 1.0)
        renderer.WorldToDisplay()
        x_px, y_px, depth = renderer.GetDisplayPoint()
        if not np.isfinite(depth) or float(depth) < 0.0 or float(depth) > 1.0:
            return None
        return float(x_px), float(y_px)

    def _place_overlay_labels(self) -> None:
        """Keep every label on its anchor plus the drag offset, in front of the scene. Offsets are pixels."""
        if not self._viewport_ready():
            return
        for key, (actor, anchor, _text) in self._overlays.items():
            projected = self._project(anchor)
            if projected is None:
                actor.SetVisibility(False)
                continue
            offset_x, offset_y = self._label_offsets.get(key, (0.0, 16.0))
            actor.SetVisibility(True)
            actor.SetDisplayPosition(int(projected[0] + offset_x), int(projected[1] + offset_y))

    def _label_rect(self, actor: vtk.vtkTextActor, text: str) -> tuple[float, float, float, float]:
        """Return the label's display box as xmin, xmax, ymin, ymax. Pixels."""
        bbox = [0.0, 0.0, 0.0, 0.0]
        try:
            actor.GetBoundingBox(self.plotter.renderer, bbox)
        except Exception:
            bbox = [0.0, 0.0, 0.0, 0.0]
        xmin, xmax, ymin, ymax = (float(value) for value in bbox)
        if xmax - xmin >= 4.0 and ymax - ymin >= 4.0:
            cx, cy = actor.GetPosition()
            # This VTK build returns the text box around the anchor, not the screen.
            if not (xmin <= float(cx) <= xmax and ymin <= float(cy) <= ymax):
                xmin += float(cx)
                xmax += float(cx)
                ymin += float(cy)
                ymax += float(cy)
            return xmin - 6.0, xmax + 6.0, ymin - 6.0, ymax + 6.0
        font = max(16, int(self._prefs.label_3d_font_pt))
        width = max(36.0, len(text) * font * 0.62)
        height = font * 1.8
        cx, cy = actor.GetPosition()
        left = min(float(cx), float(cx) - width * 0.5)
        right = max(float(cx) + width, float(cx) + width * 0.5)
        bottom = min(float(cy), float(cy) - height * 0.5)
        top = max(float(cy) + height, float(cy) + height * 0.5)
        return left - 4.0, right + 4.0, bottom - 4.0, top + 4.0

    def _label_hit(self, x_px: float, y_px: float) -> str | None:
        """Return the label under a display-pixel click, or None. The last drawn label wins."""
        found: str | None = None
        for key, (actor, _anchor, text) in self._overlays.items():
            if not actor.GetVisibility():
                continue
            xmin, xmax, ymin, ymax = self._label_rect(actor, text)
            if xmin <= x_px <= xmax and ymin <= y_px <= ymax:
                found = key
        return found

    def _pointer_display(self, event: QEvent) -> tuple[float, float]:
        """Convert a Qt mouse event to VTK display pixels. Origin is the lower left."""
        widget = self.plotter.interactor
        scale = float(widget.devicePixelRatioF())
        pos = event.position()
        x_px = float(pos.x()) * scale
        y_px = (float(widget.height()) - float(pos.y()) - 1.0) * scale
        return x_px, y_px

    def _set_label_cursor(self, over_label: bool, *, grabbing: bool = False) -> None:
        """Show a hand when the pointer is on a draggable 3D label. No units."""
        widget = self.plotter.interactor
        if grabbing:
            widget.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif over_label:
            widget.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            widget.unsetCursor()

    def _drag_label_to(self, x_px: float, y_px: float) -> None:
        """Move the grabbed label by a screen-pixel delta. The anchor stays on the atom."""
        if self._drag_key is None or self._drag_display is None or self._drag_key not in self._overlays:
            return
        last_x, last_y = self._drag_display
        self._drag_display = (x_px, y_px)
        offset_x, offset_y = self._label_offsets.get(self._drag_key, (0.0, 16.0))
        self._label_offsets[self._drag_key] = (offset_x + x_px - last_x, offset_y + y_px - last_y)
        self._place_overlay_labels()
        self.plotter.render()

    def eventFilter(self, watched: object, event: QEvent) -> bool:  # noqa: N802
        """Drag a 3D label the way a 2D distance label drags. Other clicks still rotate the view."""
        if watched is not self.plotter.interactor:
            return super().eventFilter(watched, event)
        kind = event.type()
        if kind not in {QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease}:
            return False
        x_px, y_px = self._pointer_display(event)
        if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            key = self._label_hit(x_px, y_px)
            if key is None:
                self._set_label_cursor(False)
                return False
            self._drag_key = key
            self._drag_display = (x_px, y_px)
            self._set_label_cursor(True, grabbing=True)
            return True
        if kind == QEvent.Type.MouseMove and self._drag_key is not None:
            self._drag_label_to(x_px, y_px)
            return True
        if kind == QEvent.Type.MouseMove:
            self._set_label_cursor(self._label_hit(x_px, y_px) is not None)
            return False
        if kind == QEvent.Type.MouseButtonRelease and self._drag_key is not None:
            self._drag_key = None
            self._drag_display = None
            self._place_overlay_labels()
            self._set_label_cursor(self._label_hit(x_px, y_px) is not None)
            return True
        return False

    def _on_view_changed(self, _obj: object = None, event: str = "") -> None:
        """Keep overlay labels on their atoms while the camera or window changes.

        A drag offset stays in screen pixels, so a nudged label keeps that nudge
        and still follows its residue when the view rotates.
        """
        if self._capturing or self._drag_key is not None or self._placing_labels:
            return
        self._placing_labels = True
        try:
            self._place_overlay_labels()
            if event in {"EndInteractionEvent", "WindowResizeEvent"}:
                self.plotter.render()
        finally:
            self._placing_labels = False

    def _export_scale(self, dpi: int = 600) -> int:
        """Pixel multiplier for a saved 3D image. No units.

        150 dpi aims near 1600 pixels on the long side, 300 dpi near 2800,
        and 600 dpi near 4200. The multiplier stays between 2 and 6.
        """
        width, height = self.plotter.renderer.GetSize()
        long_side = max(int(width), int(height), 1)
        target = {150: 1600, 300: 2800, 600: 4200}.get(int(dpi), 2800)
        return min(6, max(2, (target - 1 + long_side) // long_side))

    def _scaled_label_center(self, anchor: np.ndarray, key: str, scale: int, image_height: int) -> tuple[float, float] | None:
        """Return one label center in a saved image. Image y grows downward. Offsets are screen pixels."""
        projected = self._project(anchor)
        if projected is None:
            return None
        offset_x, offset_y = self._label_offsets.get(key, (0.0, 16.0))
        x_px = (projected[0] + offset_x) * scale
        y_px = image_height - (projected[1] + offset_y) * scale
        return x_px, y_px

    def save_png(self, path: str, *, dpi: int = 600) -> None:
        """Write a high-resolution 3D view. Dragged labels keep their screen offset.

        Anchors are Angstrom. The structure is centered and the interaction key
        sits on a white band at the bottom. `dpi` selects the pixel size.
        """
        scale = self._export_scale(dpi)
        legend = getattr(self.plotter, "legend", None)
        legend_visible = bool(legend is not None and legend.GetVisibility())
        self._capturing = True
        try:
            for actor, _anchor, _text in self._overlays.values():
                actor.SetVisibility(False)
            if legend is not None:
                legend.SetVisibility(False)
            self.plotter.render()
            image = self.plotter.screenshot(scale=scale, return_img=True)
        finally:
            self._capturing = False
            if legend is not None and legend_visible:
                legend.SetVisibility(True)
            self._place_overlay_labels()
            self.plotter.render()
        if image is None or np.asarray(image).size == 0:
            raise RuntimeError("the 3D view did not produce an image")
        self._write_annotated_png(np.asarray(image), path, scale, dpi)

    def _write_annotated_png(self, image: np.ndarray, path: str, scale: int, dpi: int) -> None:
        """Center the structure, draw the key along the bottom, and write the file.

        Label offsets are screen pixels. Labels are painted before the crop so a
        dragged caption stays with its atom. `dpi` is stored on raster files.
        """
        rgb = np.ascontiguousarray(np.asarray(image)[:, :, :3], dtype=np.uint8)
        shot_h, shot_w = int(rgb.shape[0]), int(rgb.shape[1])
        labeled = QImage(rgb.data, shot_w, shot_h, int(rgb.strides[0]), QImage.Format.Format_RGB888).copy()
        painter = QPainter(labeled)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        self._paint_saved_labels(painter, scale, shot_h)
        painter.end()
        background = tuple(int(round(channel * 255.0)) for channel in _hex_rgb(self._prefs.background))
        show_key = bool(self._prefs.show_legend and self._legend_rows)
        key_rows = 0 if not show_key else max(1, (len(self._legend_rows) + 4) // 5)
        footer = 0 if key_rows == 0 else key_rows * max(36, 20 * scale) + 12 * scale
        framed = center_rgb_content(self._qimage_rgb(labeled), background, pad=max(16, 12 * scale), footer=footer)
        framed = np.ascontiguousarray(framed, dtype=np.uint8)
        height, width = int(framed.shape[0]), int(framed.shape[1])
        frame = QImage(framed.data, width, height, int(framed.strides[0]), QImage.Format.Format_RGB888).copy()
        if show_key:
            painter = QPainter(frame)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            self._paint_saved_legend(painter, width, height, scale, footer)
            painter.end()
        self._write_frame(frame, path, dpi)

    def _qimage_rgb(self, frame: QImage) -> np.ndarray:
        """Copy an image to an RGB array. Pixels, no physical units."""
        converted = frame.convertToFormat(QImage.Format.Format_RGB888)
        height, width = converted.height(), converted.width()
        raw = np.frombuffer(converted.constBits(), dtype=np.uint8).reshape(height, converted.bytesPerLine())
        return np.ascontiguousarray(raw[:, : width * 3].reshape(height, width, 3))

    def _write_frame(self, frame: QImage, path: str, dpi: int) -> None:
        """Write PNG, TIFF, or a one-page PDF. `dpi` is dots per inch."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        suffix = dest.suffix.lower()
        dots_per_meter = int(round(max(72, dpi) / 0.0254))
        frame.setDotsPerMeterX(dots_per_meter)
        frame.setDotsPerMeterY(dots_per_meter)
        if suffix in {".tif", ".tiff"}:
            if not frame.save(str(dest), "TIFF"):
                raise OSError(f"could not write {dest}")
            return
        if suffix == ".pdf":
            self._write_pdf(frame, dest, dpi)
            return
        if not frame.save(str(dest), "PNG"):
            raise OSError(f"could not write {dest}")

    def _write_pdf(self, frame: QImage, dest: Path, dpi: int) -> None:
        """Place the centered 3D picture on one PDF page. `dpi` sets the page size."""
        import matplotlib.pyplot as plt

        rgb = self._qimage_rgb(frame)
        width = frame.width()
        height = frame.height()
        fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
        axes = fig.add_axes((0, 0, 1, 1))
        axes.imshow(rgb)
        axes.axis("off")
        fig.savefig(dest, format="pdf")
        plt.close(fig)

    def _paint_saved_labels(self, painter: QPainter, scale: int, image_height: int) -> None:
        """Draw residue and distance captions at their dragged positions. Font size is pixels."""
        font = QFont("Arial")
        font.setBold(True)
        font.setPixelSize(max(16, int(self._prefs.label_3d_font_pt)) * scale)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        pad = 4.0 * scale
        for key, (_actor, anchor, text) in self._overlays.items():
            center = self._scaled_label_center(anchor, key, scale, image_height)
            if center is None:
                continue
            width = float(metrics.horizontalAdvance(text))
            text_h = float(metrics.height())
            rect = QRectF(center[0] - width * 0.5 - pad, center[1] - text_h * 0.5 - pad, width + 2.0 * pad, text_h + 2.0 * pad)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 255, 255, 235))
            painter.drawRoundedRect(rect, 3.0 * scale, 3.0 * scale)
            painter.setPen(QColor(self._prefs.label_3d_color))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_saved_legend(self, painter: QPainter, width: int, height: int, scale: int, footer: int) -> None:
        """Draw the interaction key as a centered row along the bottom. Positions are pixels."""
        font = QFont("Arial")
        font.setPixelSize(max(14, 12 * scale))
        painter.setFont(font)
        metrics = painter.fontMetrics()
        swatch = float(26 * scale)
        gap = float(16 * scale)
        items: list[tuple[str, str, float, float]] = []
        for label, colour in self._legend_rows:
            text_w = float(metrics.horizontalAdvance(label))
            items.append((label, colour, text_w, swatch + 8.0 * scale + text_w))
        max_w = float(width) - 24.0 * scale
        lines: list[list[tuple[str, str, float, float]]] = [[]]
        used = 0.0
        for item in items:
            item_w = item[3]
            extra = item_w if not lines[-1] else gap + item_w
            if lines[-1] and used + extra > max_w:
                lines.append([])
                used = 0.0
                extra = item_w
            lines[-1].append(item)
            used += extra
        row_h = float(footer) / max(len(lines), 1)
        for row_index, line in enumerate(lines):
            line_w = sum(item[3] for item in line) + gap * (len(line) - 1)
            x = (float(width) - line_w) / 2.0
            y = float(height - footer) + row_index * row_h
            for label, colour, text_w, item_w in line:
                mid_y = y + row_h * 0.5
                painter.setPen(QPen(QColor(colour), max(3.0, 2.4 * scale), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawLine(int(x), int(mid_y), int(x + swatch), int(mid_y))
                painter.setPen(QColor("#1A1A1A"))
                painter.drawText(QRectF(x + swatch + 8.0 * scale, y, text_w + 4.0, row_h), Qt.AlignmentFlag.AlignVCenter, label)
                x += item_w + gap

    def _clear_labels(self) -> None:
        """Remove overlay labels before the next draw. No units."""
        renderer = self.plotter.renderer
        for actor, _anchor, _text in self._overlays.values():
            renderer.RemoveViewProp(actor)
        self._overlays.clear()
        self._drag_key = None

    def close_plotter(self) -> None:
        """Release VTK/OpenGL resources cleanly on teardown."""
        self._clear_labels()
        self.plotter.close()
