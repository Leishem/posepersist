"""Interactive PySide6 2D diagram canvas with draggable residue discs.

2D layout coordinates are Angstrom; scene coordinates are scaled pixels.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)
from viz.layout2d import ContactEdge, DiagramLayout, LigandAtom2D, ResidueDisc

from gui.preferences import DiagramPreferences

_SCALE = 36.0  # pixels per Angstrom in scene space
_ELEMENT_COLORS = {
    "N": "#1F4E8C",
    "O": "#B2182B",
    "S": "#997000",
    "P": "#D95F02",
    "F": "#1B9E77",
    "CL": "#1B9E77",
    "BR": "#7F3B08",
    "I": "#542788",
}


def _to_scene(x_a: float, y_a: float) -> QPointF:
    """Convert 2D Angstrom coords to Qt scene pixels (y-up -> y-down)."""
    return QPointF(x_a * _SCALE, -y_a * _SCALE)


def _to_world(pos: QPointF) -> tuple[float, float]:
    """Convert Qt scene pixels back to 2D Angstrom coords."""
    return float(pos.x() / _SCALE), float(-pos.y() / _SCALE)


class DistanceLabelItem(QGraphicsSimpleTextItem):
    """Draggable distance label. The offset is in scene pixels."""

    def __init__(self, contact_id: str, canvas: InteractionCanvas2D) -> None:
        super().__init__()
        self.contact_id = contact_id
        self.canvas = canvas
        self.offset = QPointF(canvas._distance_offsets.get(contact_id, QPointF(0.0, 0.0)))
        self._auto = QPointF(0.0, 0.0)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setZValue(6.0)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def set_auto_pos(self, pos: QPointF) -> None:
        """Place the label at the line midpoint plus the user's drag offset."""
        self._auto = pos
        self.setPos(pos + self.offset)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        """Remember where the user left the label."""
        super().mouseReleaseEvent(event)
        self.offset = self.pos() - self._auto
        self.canvas._distance_offsets[self.contact_id] = QPointF(self.offset)


class _EdgeGraphic:
    """Bookkeeping for a contact line and its midpoint distance label."""

    def __init__(
        self,
        edge: ContactEdge,
        atom_pt: QPointF,
        line_item: QGraphicsLineItem,
        text_item: DistanceLabelItem,
        disc_radius_px: float,
    ) -> None:
        self.edge = edge
        self.atom_pt = atom_pt
        self.line_item = line_item
        self.text_item = text_item
        self.disc_radius_px = disc_radius_px

    def update_disc_center(self, disc_center: QPointF) -> None:
        """Recompute line end on disc perimeter and midpoint label."""
        dx = disc_center.x() - self.atom_pt.x()
        dy = disc_center.y() - self.atom_pt.y()
        length = math.hypot(dx, dy)
        if length > self.disc_radius_px + 2.0:
            ratio = (length - self.disc_radius_px) / length
            end_pt = QPointF(self.atom_pt.x() + dx * ratio, self.atom_pt.y() + dy * ratio)
        else:
            end_pt = disc_center
        self.line_item.setLine(self.atom_pt.x(), self.atom_pt.y(), end_pt.x(), end_pt.y())
        mx = 0.5 * (self.atom_pt.x() + end_pt.x())
        my = 0.5 * (self.atom_pt.y() + end_pt.y())
        vx = end_pt.x() - self.atom_pt.x()
        vy = end_pt.y() - self.atom_pt.y()
        length = math.hypot(vx, vy)
        if length > 1.0:
            mx += (-vy / length) * 14.0
            my += (vx / length) * 14.0
        rect = self.text_item.boundingRect()
        self.text_item.set_auto_pos(QPointF(mx - 0.5 * rect.width(), my - 0.5 * rect.height()))


class ResidueDiscItem(QGraphicsEllipseItem):
    """Draggable residue disc updating attached edges and saved coordinates (Angstrom)."""

    def __init__(
        self,
        disc: ResidueDisc,
        canvas: InteractionCanvas2D,
    ) -> None:
        prefs = canvas.preferences
        radius_a = 0.90 if prefs.equal_circles else disc.radius
        r_px = radius_a * _SCALE
        super().__init__(-r_px, -r_px, 2.0 * r_px, 2.0 * r_px)
        self.disc = disc
        self.canvas = canvas
        self.attached_edges: list[_EdgeGraphic] = []

        self.setPos(_to_scene(disc.x, disc.y))
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setZValue(5.0)

        fill = QColor("#FAFAFA" if disc.vdw_only else "#F3F5F8")
        if disc.vdw_only:
            fill.setAlphaF(0.75)
        stroke = QColor("#98A2AD" if disc.vdw_only else "#334155")
        self.setBrush(QBrush(fill))
        self.setPen(QPen(stroke, 1.8))

        self.label = QGraphicsSimpleTextItem(f"{disc.label} {disc.chain_id}", self)
        self.label.setFont(QFont("Arial", prefs.residue_font_pt, QFont.Weight.Bold))
        self.label.setBrush(QBrush(QColor(prefs.residue_color)))
        rect = self.label.boundingRect()
        self.label.setPos(-0.5 * rect.width(), -0.5 * rect.height())
        self.setToolTip(f"{disc.key} | {disc.n_contacts} line(s) | max tier: {disc.max_tier}")

    def set_draw_radius(self, radius_a: float) -> None:
        """Resize the circle. `radius_a` is Angstrom in the 2D frame."""
        r_px = radius_a * _SCALE
        self.setRect(-r_px, -r_px, 2.0 * r_px, 2.0 * r_px)
        for edge in self.attached_edges:
            edge.disc_radius_px = r_px
            edge.update_disc_center(self.pos())

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value: object) -> object:
        """Update layout Angstrom coordinates and attached edges when dragged."""
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged and isinstance(value, QPointF):
            wx, wy = _to_world(value)
            self.disc.x = wx
            self.disc.y = wy
            for eg in self.attached_edges:
                eg.update_disc_center(value)
            self.canvas.discMoved.emit(self.disc.key, wx, wy)
        return super().itemChange(change, value)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        """Notify selection of first edge on this residue when clicked."""
        if self.attached_edges:
            self.canvas.contactSelected.emit(self.attached_edges[0].edge.contact_id)
        super().mousePressEvent(event)


class InteractionCanvas2D(QGraphicsView):
    """Zoomable, pannable 2D interaction canvas with draggable residue discs."""

    discMoved = Signal(str, float, float)
    contactSelected = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setBackgroundBrush(QBrush(QColor("#FFFFFF")))
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.preferences = DiagramPreferences()
        self._distance_offsets: dict[str, QPointF] = {}
        self._layout: DiagramLayout | None = None
        self._disc_items: dict[str, ResidueDiscItem] = {}
        self._edge_items: dict[str, QGraphicsLineItem] = {}
        self._edge_graphics: list[_EdgeGraphic] = []
        self._bond_items: list[QGraphicsLineItem] = []

    def set_layout(self, layout: DiagramLayout, saved_positions: dict[str, tuple[float, float]] | None = None) -> None:
        """Render a `DiagramLayout`, optionally applying saved `(x, y)` disc positions (Angstrom)."""
        self._scene.clear()
        self._disc_items.clear()
        self._edge_items.clear()
        self._edge_graphics.clear()
        self._bond_items.clear()
        self._layout = layout
        self.setBackgroundBrush(QBrush(QColor(self.preferences.background)))

        if saved_positions:
            self.apply_disc_positions(saved_positions)

        atom_map: dict[int, LigandAtom2D] = {a.rdkit_index: a for a in layout.atoms}

        # Draw residue discs first so edges can attach
        for disc in layout.discs:
            item = ResidueDiscItem(disc, self)
            self._scene.addItem(item)
            self._disc_items[disc.key] = item

        # Draw edges
        for edge in layout.edges:
            atom = atom_map.get(edge.ligand_rdkit_index)
            disc_item = self._disc_items.get(edge.residue_key)
            if atom is None or disc_item is None:
                continue
            origin_x, origin_y = edge.ligand_xy(atom.x, atom.y)
            apt = _to_scene(origin_x, origin_y)
            color = QColor(edge.style.color)
            color.setAlphaF(edge.style.opacity)
            pen = QPen(color, max(1.2, edge.style.width_pt * 1.15 * self.preferences.line_scale_2d))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            if edge.style.dashed:
                pen.setStyle(Qt.PenStyle.DashLine)
            line = self._scene.addLine(apt.x(), apt.y(), disc_item.pos().x(), disc_item.pos().y(), pen)
            if edge.anchor_xy is not None:
                radius = max(12.0, (edge.anchor_radius or 0.55) * _SCALE)
                ring_pen = QPen(QColor("#334155"), 1.6)
                ring_pen.setStyle(Qt.PenStyle.DashLine)
                ring_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                marker = self._scene.addEllipse(
                    apt.x() - radius,
                    apt.y() - radius,
                    radius * 2.0,
                    radius * 2.0,
                    ring_pen,
                    QBrush(Qt.BrushStyle.NoBrush),
                )
                marker.setZValue(4.8)
                marker.setToolTip(f"{edge.style.label} ring center")
                line.setZValue(4.2)
            else:
                line.setZValue(1.0)
            line.setToolTip(edge.style.label)

            decimals = self.preferences.distance_decimals
            lbl = DistanceLabelItem(edge.contact_id, self)
            lbl.setText(f"{edge.distance_a:.{decimals}f} A")
            lbl.setFont(QFont("Arial", self.preferences.distance_font_pt))
            lbl.setBrush(QBrush(QColor(self.preferences.distance_color)))
            lbl.setVisible(self.preferences.show_distance_labels)
            self._scene.addItem(lbl)

            radius_a = 0.90 if self.preferences.equal_circles else disc_item.disc.radius
            eg = _EdgeGraphic(edge, apt, line, lbl, radius_a * _SCALE)
            eg.update_disc_center(disc_item.pos())
            disc_item.attached_edges.append(eg)
            self._edge_items[edge.contact_id] = line
            self._edge_graphics.append(eg)

        # Draw ligand bonds and heteroatoms
        bond_pen = QPen(QColor("#1D232B"), 2.2 * self.preferences.line_scale_2d)
        bond_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        for bond in layout.bonds:
            a = atom_map.get(bond.a_rdkit)
            b = atom_map.get(bond.b_rdkit)
            if a is None or b is None:
                continue
            p1, p2 = _to_scene(a.x, a.y), _to_scene(b.x, b.y)
            b_item = self._scene.addLine(p1.x(), p1.y(), p2.x(), p2.y(), bond_pen)
            b_item.setZValue(3.0)
            self._bond_items.append(b_item)

        for atom in layout.atoms:
            el = atom.element.upper()
            if el == "C" and atom.formal_charge == 0:
                continue
            pt = _to_scene(atom.x, atom.y)
            bg = self._scene.addEllipse(pt.x() - 9, pt.y() - 9, 18, 18, QPen(Qt.PenStyle.NoPen), QBrush(QColor("#FFFFFF")))
            bg.setZValue(3.5)
            txt = self._scene.addSimpleText(atom.element, QFont("Arial", max(8, self.preferences.residue_font_pt), QFont.Weight.Bold))
            txt.setBrush(QBrush(QColor(_ELEMENT_COLORS.get(el, "#1D232B"))))
            rect = txt.boundingRect()
            txt.setPos(pt.x() - 0.5 * rect.width(), pt.y() - 0.5 * rect.height())
            txt.setZValue(4.0)

        self.fitInView(self._scene.itemsBoundingRect().adjusted(-30, -30, 30, 30), Qt.AspectRatioMode.KeepAspectRatio)

    def apply_preferences(self, prefs: DiagramPreferences) -> None:
        """Restyle the current diagram without moving the camera. Font sizes are points."""
        self.preferences = prefs
        self.setBackgroundBrush(QBrush(QColor(prefs.background)))
        for item in self._disc_items.values():
            item.label.setFont(QFont("Arial", prefs.residue_font_pt, QFont.Weight.Bold))
            item.label.setBrush(QBrush(QColor(prefs.residue_color)))
            rect = item.label.boundingRect()
            item.label.setPos(-0.5 * rect.width(), -0.5 * rect.height())
            item.set_draw_radius(0.90 if prefs.equal_circles else item.disc.radius)
        for graphic in self._edge_graphics:
            pen = graphic.line_item.pen()
            pen.setWidthF(max(1.2, graphic.edge.style.width_pt * 1.15 * prefs.line_scale_2d))
            graphic.line_item.setPen(pen)
            label = graphic.text_item
            decimals = prefs.distance_decimals
            label.setText(f"{graphic.edge.distance_a:.{decimals}f} A")
            label.setFont(QFont("Arial", prefs.distance_font_pt))
            label.setBrush(QBrush(QColor(prefs.distance_color)))
            label.setVisible(prefs.show_distance_labels)
            graphic.update_disc_center(self._disc_items[graphic.edge.residue_key].pos())
        bond_pen = QPen(QColor("#1D232B"), 2.2 * prefs.line_scale_2d)
        bond_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        for bond in self._bond_items:
            bond.setPen(bond_pen)

    def highlight_contact(self, contact_id: str) -> None:
        """Emphasize a selected contact edge."""
        for cid, line in self._edge_items.items():
            pen = line.pen()
            base_w = pen.widthF()
            if cid == contact_id:
                pen.setWidthF(max(base_w, 4.5))
                line.setZValue(2.5)
            else:
                line.setZValue(1.0)
            line.setPen(pen)

    def apply_disc_positions(self, saved_positions: dict[str, tuple[float, float]]) -> None:
        """Apply saved `(x, y)` positions in Angstrom to matching residue discs."""
        if self._layout is None:
            return
        for disc in self._layout.discs:
            if disc.key in saved_positions:
                x, y = saved_positions[disc.key]
                disc.x = float(x)
                disc.y = float(y)
                if disc.key in self._disc_items:
                    self._disc_items[disc.key].setPos(_to_scene(disc.x, disc.y))

    def distance_offsets_angstrom(self) -> dict[str, tuple[float, float]]:
        """Return dragged distance-label offsets in the diagram frame. Angstrom, y up."""
        offsets: dict[str, tuple[float, float]] = {}
        for graphic in self._edge_graphics:
            item = graphic.text_item
            delta = item.pos() - item._auto
            offsets[item.contact_id] = (float(delta.x()) / _SCALE, -float(delta.y()) / _SCALE)
        return offsets

    def export_disc_positions(self) -> dict[str, list[float]]:
        """Return `{residue_key: [x_angstrom, y_angstrom]}` for all current discs."""
        if self._layout is None:
            return {}
        return {d.key: [round(d.x, 4), round(d.y, 4)] for d in self._layout.discs}

    def save_disc_positions(self, path: str | Path) -> Path:
        """Persist dragged disc positions (Angstrom) as JSON."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.export_disc_positions(), indent=2), encoding="utf-8")
        return dest

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        """Zoom smoothly with mouse wheel."""
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.scale(factor, factor)
