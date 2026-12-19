"""Deterministic SVG, 600 dpi PNG, PyMOL .pml, and CSV exports.

2D drawing coordinates are Angstrom. PyMOL distances are Angstrom.
"""

from __future__ import annotations

import csv
import html
import math
from collections.abc import Sequence
from pathlib import Path

import matplotlib
from matplotlib.patches import Circle

from viz.layout2d import DiagramLayout, LigandAtom2D
from viz.style import display_contacts, edge_style, type_label

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_ELEMENT_TEXT_COLORS: dict[str, str] = {
    "N": "#1F4E8C",
    "O": "#B2182B",
    "S": "#997000",
    "P": "#D95F02",
    "F": "#1B9E77",
    "CL": "#1B9E77",
    "BR": "#7F3B08",
    "I": "#542788",
}


def _disc_label_fit(label: str, radius_a: float, units_per_angstrom: float) -> tuple[float, float]:
    """Return `(draw_radius_angstrom, font_size)` so `label` sits inside the disc.

    `units_per_angstrom` is points per Angstrom for PNG, or pixels per Angstrom for SVG.
    Font size uses that same unit.
    """
    size = 8.0
    width = 0.58 * size * max(len(label), 1)
    height = size * 1.15
    needed = 0.58 * max(width, height)
    have = max(radius_a, 0.2) * units_per_angstrom
    draw = min(max(have, needed), max(have * 1.9, needed))
    if width > draw / 0.58:
        size *= (draw / 0.58) / width
    size = max(6.0, min(size, 11.0))
    return draw / units_per_angstrom, size


def _legend_entries(layout: DiagramLayout) -> list[tuple[str, str]]:
    """Return interaction captions in drawing order. Each item is `(label, sRGB hex)`."""
    entries: list[tuple[str, str]] = []
    seen: set[str] = set()
    for edge in layout.edges:
        if edge.contact_type in seen:
            continue
        seen.add(edge.contact_type)
        entries.append((type_label(edge.contact_type), edge.style.color))
    return entries


def _coord_transform(layout: DiagramLayout, width_px: int, height_px: int, *, header_h: float = 46.0, footer_h: float = 78.0):
    """Map 2D Angstrom coords to SVG pixels, centered above the bottom caption."""
    minx, miny, maxx, maxy = layout.bounds
    span_x = max(maxx - minx, 1e-3)
    span_y = max(maxy - miny, 1e-3)
    margin = 36.0
    draw_w = max(width_px - 2.0 * margin, 200.0)
    draw_h = max(height_px - header_h - footer_h, 200.0)
    scale = min(draw_w / span_x, draw_h / span_y)
    cx_world = 0.5 * (minx + maxx)
    cy_world = 0.5 * (miny + maxy)
    cx_px = width_px / 2.0
    cy_px = header_h + 0.5 * draw_h

    def pt(x: float, y: float) -> tuple[float, float]:
        px = cx_px + (x - cx_world) * scale
        py = cy_px - (y - cy_world) * scale
        return round(px, 2), round(py, 2)

    return pt, scale


def _place_label_along_segment(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    placed_centers: list[tuple[float, float]],
    *,
    min_dx: float,
    min_dy: float,
    normal_offset: float = 0.0,
    avoid_segments: Sequence[tuple[float, float, float, float]] = (),
    clearance: float = 0.0,
) -> tuple[float, float]:
    """Pick a collision-free label center beside segment `(x1, y1)->(x2, y2)`.

    `normal_offset` is in the same units as the coordinates. A non-zero value
    moves the label off the contact line so it does not sit on a ring bond.
    `avoid_segments` are drawn bonds the label must not land on, and
    `clearance` is how far from one it has to stay. Both are in the same units.
    """
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-9:
        nx, ny = 0.0, -1.0
    else:
        nx, ny = -dy / length, dx / length

    def is_free(cx: float, cy: float) -> bool:
        if any(abs(cx - px) < min_dx and abs(cy - py) < min_dy for px, py in placed_centers):
            return False
        return all(
            _point_segment_distance(cx, cy, ax, ay, bx, by) >= clearance
            for ax, ay, bx, by in avoid_segments
        )

    # Step out along the normal until the label clears both the other labels
    # and the drawn bonds, rather than accepting the first free slot on the line.
    scales = (1.0, 1.7, 2.5, 3.4) if normal_offset else (0.0,)
    sides = (1.0, -1.0) if normal_offset else (1.0,)
    for scale in scales:
        for side in sides:
            ox = side * scale * normal_offset * nx
            oy = side * scale * normal_offset * ny
            for t in (0.50, 0.36, 0.64, 0.28, 0.72, 0.43, 0.57):
                cx = x1 + t * dx + ox
                cy = y1 + t * dy + oy
                if is_free(cx, cy):
                    placed_centers.append((cx, cy))
                    return round(cx, 2), round(cy, 2)
    cx = 0.5 * (x1 + x2) + normal_offset * nx
    cy = 0.5 * (y1 + y2) + normal_offset * ny
    placed_centers.append((cx, cy))
    return round(cx, 2), round(cy, 2)


def _point_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    """Shortest distance from a point to a segment, in the coordinates given."""
    vx, vy = bx - ax, by - ay
    squared = vx * vx + vy * vy
    if squared < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / squared))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _shorten_to_disc(ax: float, ay: float, dx: float, dy: float, radius_px: float) -> tuple[float, float]:
    """Stop edge at the residue disc perimeter. Coordinates are SVG pixels."""
    vx, vy = dx - ax, dy - ay
    length = math.hypot(vx, vy)
    if length <= radius_px + 2.0:
        return dx, dy
    ratio = (length - radius_px) / length
    return round(ax + vx * ratio, 2), round(ay + vy * ratio, 2)


def _bond_lines_px(
    a: LigandAtom2D,
    b: LigandAtom2D,
    order: float,
    pt,
) -> list[tuple[tuple[float, float], tuple[float, float], bool]]:
    """Return pixel segments `(p1, p2, dashed)` for single/double/triple/aromatic bonds."""
    x1, y1 = pt(a.x, a.y)
    x2, y2 = pt(b.x, b.y)
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return []
    nx, ny = -dy / length, dx / length
    if abs(order - 1.5) < 0.2:
        off = 2.6
        return [
            ((x1, y1), (x2, y2), False),
            ((round(x1 + nx * off, 2), round(y1 + ny * off, 2)), (round(x2 + nx * off, 2), round(y2 + ny * off, 2)), True),
        ]
    if 1.8 <= order < 2.5:
        off = 2.2
        return [
            ((round(x1 + nx * off, 2), round(y1 + ny * off, 2)), (round(x2 + nx * off, 2), round(y2 + ny * off, 2)), False),
            ((round(x1 - nx * off, 2), round(y1 - ny * off, 2)), (round(x2 - nx * off, 2), round(y2 - ny * off, 2)), False),
        ]
    if order >= 2.5:
        off = 2.8
        return [
            ((x1, y1), (x2, y2), False),
            ((round(x1 + nx * off, 2), round(y1 + ny * off, 2)), (round(x2 + nx * off, 2), round(y2 + ny * off, 2)), False),
            ((round(x1 - nx * off, 2), round(y1 - ny * off, 2)), (round(x2 - nx * off, 2), round(y2 - ny * off, 2)), False),
        ]
    return [((x1, y1), (x2, y2), False)]


def to_svg(
    layout: DiagramLayout,
    path: str | Path | None = None,
    *,
    width_px: int = 1100,
    height_px: int | None = None,
    distance_offsets_a: dict[str, tuple[float, float]] | None = None,
) -> str:
    """Render a deterministic SVG diagram. Same layout + seed yields byte-identical output.

    World coordinates are Angstrom; canvas units are SVG pixels. The page is
    cropped to the diagram. `distance_offsets_a` is a dragged label shift in
    Angstrom, y up. Interaction colors sit in a row just under the drawing.
    """
    minx, miny, maxx, maxy = layout.bounds
    span_x = max(maxx - minx, 1e-3)
    span_y = max(maxy - miny, 1e-3)
    if height_px is None:
        draw_w = max(width_px - 72.0, 200.0)
        height_px = int(round(46.0 + draw_w * span_y / span_x + 72.0))
    pt, scale = _coord_transform(layout, width_px, height_px)
    atom_map = {a.rdkit_index: a for a in layout.atoms}
    disc_map = {d.key: d for d in layout.discs}
    # Ligand bonds in SVG pixels, so a distance label does not land on a ring.
    svg_bond_segments: list[tuple[float, float, float, float]] = []

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" viewBox="0 0 {width_px} {height_px}">',
        f'<rect x="0" y="0" width="{width_px}" height="{height_px}" fill="#FFFFFF"/>',
        '<style>'
        'text { font-family: Arial, Helvetica, sans-serif; }'
        '.title { font-size: 15px; font-weight: 700; fill: #1D232B; }'
        '.sub { font-size: 11px; fill: #5B6670; }'
        '.atom { font-size: 12px; font-weight: 700; text-anchor: middle; dominant-baseline: central; }'
        '.disc { font-size: 11px; font-weight: 700; fill: #1D232B; text-anchor: middle; dominant-baseline: central; }'
        '.dist { font-size: 9px; fill: #333333; text-anchor: middle; dominant-baseline: central; }'
        '.legend { font-size: 11px; fill: #1D232B; }'
        '.caveat { font-size: 10px; fill: #5B6670; }'
        '</style>',
    ]
    title_txt = html.escape(f"Ligand {layout.ligand_name} ({layout.mode.upper()} view)")
    lines.append(f'<text class="title" x="24" y="24">{title_txt}</text>')
    meta_txt = html.escape(
        f"Residues: {len(layout.discs)} | Edges: {len(layout.edges)} | Crossings: {layout.crossings}"
        + (f" | +{layout.collapsed_weak_count} weak contacts" if layout.collapsed_weak_count else "")
    )
    lines.append(f'<text class="sub" x="24" y="42">{meta_txt}</text>')

    # Contact edges (drawn beneath ligand atoms and discs)
    lines.append('<g id="edges">')
    placed_svg_labels: list[tuple[float, float]] = []
    for bond in layout.bonds:
        start = atom_map.get(bond.a_rdkit)
        end = atom_map.get(bond.b_rdkit)
        if start is not None and end is not None:
            svg_bond_segments.append((*pt(start.x, start.y), *pt(end.x, end.y)))
    for edge in sorted(layout.edges, key=lambda e: (e.residue_key, e.contact_type, e.contact_id)):
        atom = atom_map.get(edge.ligand_rdkit_index)
        disc = disc_map.get(edge.residue_key)
        if atom is None or disc is None:
            continue
        origin_x, origin_y = edge.ligand_xy(atom.x, atom.y)
        ax, ay = pt(origin_x, origin_y)
        dx, dy = pt(disc.x, disc.y)
        label = f"{disc.label} {disc.chain_id}"
        draw_r_a, _font_px = _disc_label_fit(label, disc.radius, scale)
        rad_px = draw_r_a * scale
        ex, ey = _shorten_to_disc(ax, ay, dx, dy, rad_px)
        dash_attr = ' stroke-dasharray="6,4"' if edge.style.dashed else ""
        lines.append(
            f'<line x1="{ax}" y1="{ay}" x2="{ex}" y2="{ey}" '
            f'stroke="{edge.style.color}" stroke-width="{edge.style.width_pt:.2f}" '
            f'stroke-opacity="{edge.style.opacity:.3f}" stroke-linecap="round"{dash_attr}>'
            f'<title>{html.escape(edge.style.label)}</title></line>'
        )
        mx, my = _place_label_along_segment(
            ax,
            ay,
            ex,
            ey,
            placed_svg_labels,
            min_dx=30.0,
            min_dy=15.0,
            normal_offset=14.0,
            avoid_segments=svg_bond_segments,
            clearance=16.0,
        )
        shift = (distance_offsets_a or {}).get(edge.contact_id)
        if shift is not None:
            mx = round(mx + float(shift[0]) * scale, 2)
            my = round(my - float(shift[1]) * scale, 2)
        lines.append(
            f'<rect x="{round(mx - 14, 2)}" y="{round(my - 7, 2)}" width="28" height="14" rx="3" fill="#FFFFFF" fill-opacity="0.82"/>'
        )
        lines.append(f'<text class="dist" x="{mx}" y="{my}">{edge.distance_a:.1f} A</text>')
    lines.append("</g>")

    # Ligand bonds & atoms
    lines.append('<g id="ligand">')
    for bond in layout.bonds:
        a = atom_map.get(bond.a_rdkit)
        b = atom_map.get(bond.b_rdkit)
        if a is None or b is None:
            continue
        for (x1, y1), (x2, y2), is_dashed in _bond_lines_px(a, b, bond.order, pt):
            dash_attr = ' stroke-dasharray="4,3"' if is_dashed else ""
            lines.append(
                f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#1D232B" stroke-width="2.0" stroke-linecap="round"{dash_attr}/>'
            )
    for atom in layout.atoms:
        el = atom.element.upper()
        if el == "C" and atom.formal_charge == 0:
            continue
        ax, ay = pt(atom.x, atom.y)
        color = _ELEMENT_TEXT_COLORS.get(el, "#1D232B")
        charge_str = ""
        if atom.formal_charge > 0:
            charge_str = f"+{atom.formal_charge}" if atom.formal_charge > 1 else "+"
        elif atom.formal_charge < 0:
            charge_str = f"{atom.formal_charge}" if atom.formal_charge < -1 else "-"
        label = html.escape(f"{atom.element}{charge_str}")
        lines.append(f'<circle cx="{ax}" cy="{ay}" r="9" fill="#FFFFFF"/>')
        lines.append(f'<text class="atom" x="{ax}" y="{ay}" fill="{color}">{label}</text>')
    lines.append("</g>")

    lines.append('<g id="ring-centers">')
    for edge in layout.edges:
        if edge.anchor_xy is None:
            continue
        atom = atom_map.get(edge.ligand_rdkit_index)
        disc = disc_map.get(edge.residue_key)
        if atom is None or disc is None:
            continue
        ax, ay = pt(*edge.anchor_xy)
        dx, dy = pt(disc.x, disc.y)
        draw_r_a, _font_px = _disc_label_fit(f"{disc.label} {disc.chain_id}", disc.radius, scale)
        ex, ey = _shorten_to_disc(ax, ay, dx, dy, draw_r_a * scale)
        dash_attr = ' stroke-dasharray="6,4"' if edge.style.dashed else ""
        lines.append(
            f'<line x1="{ax}" y1="{ay}" x2="{ex}" y2="{ey}" '
            f'stroke="{edge.style.color}" stroke-width="{edge.style.width_pt:.2f}" '
            f'stroke-opacity="{edge.style.opacity:.3f}" stroke-linecap="round"{dash_attr}/>'
        )
        ring_r = max(8.0, (edge.anchor_radius or 0.55) * scale)
        lines.append(
            f'<circle cx="{ax}" cy="{ay}" r="{ring_r:.1f}" fill="none" stroke="#334155" '
            f'stroke-width="1.4" stroke-dasharray="3,2">'
            f"<title>{html.escape(edge.style.label)} ring center</title></circle>"
        )
    lines.append("</g>")

    # Residue discs
    lines.append('<g id="residues">')
    for disc in sorted(layout.discs, key=lambda d: d.key):
        dx, dy = pt(disc.x, disc.y)
        label = f"{disc.label} {disc.chain_id}"
        draw_r_a, font_px = _disc_label_fit(label, disc.radius, scale)
        rad_px = round(draw_r_a * scale, 2)
        fill = "#F3F5F8" if not disc.vdw_only else "#FAFAFA"
        stroke = "#98A2AD" if disc.vdw_only else "#334155"
        opacity = "0.70" if disc.vdw_only else "1.0"
        lines.append(
            f'<circle cx="{dx}" cy="{dy}" r="{rad_px}" fill="{fill}" fill-opacity="{opacity}" '
            f'stroke="{stroke}" stroke-width="1.6"/>'
        )
        lines.append(
            f'<text class="disc" x="{dx}" y="{dy}" font-size="{font_px:.1f}" '
            f'text-anchor="middle" dominant-baseline="central">{html.escape(label)}</text>'
        )
    lines.append("</g>")

    # Interaction colors along the bottom, in the order they were drawn.
    entries = _legend_entries(layout)
    lines.append('<g id="legend">')
    legend_y = height_px - 34
    widths = [36 + 7 * len(label) for label, _color in entries]
    gap = 22
    total = sum(widths) + gap * max(len(widths) - 1, 0)
    cursor = round((width_px - total) / 2, 2)
    for (label, color), item_w in zip(entries, widths, strict=True):
        lines.append(
            f'<line x1="{cursor}" y1="{legend_y - 4}" x2="{cursor + 22}" y2="{legend_y - 4}" '
            f'stroke="{color}" stroke-width="4" stroke-linecap="round"/>'
        )
        lines.append(f'<text class="legend" x="{cursor + 28}" y="{legend_y}">{html.escape(label)}</text>')
        cursor += item_w + gap
    lines.append("</g>")

    lines.append(f'<text class="caveat" x="24" y="{height_px - 16}">{html.escape(layout.caveat)}</text>')
    lines.append("</svg>\n")
    svg = "\n".join(lines)
    if path is not None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(svg, encoding="utf-8")
    return svg


def to_png(
    layout: DiagramLayout,
    path: str | Path,
    *,
    dpi: int = 600,
    figsize: tuple[float, float] = (10.0, 7.5),
    distance_offsets_a: dict[str, tuple[float, float]] | None = None,
) -> Path:
    """Render a publication-grade 600 dpi PNG diagram via Matplotlib.

    Drawing coordinates are Angstrom. `distance_offsets_a` moves a distance
    label by the amount the user dragged it, in Angstrom, with y up.
    Returns output file path.
    """
    minx, miny, maxx, maxy = layout.bounds
    span_x = max(maxx - minx, 1.0)
    span_y = max(maxy - miny, 1.0)
    diagram_w = max(5.0, float(figsize[0]) - 0.6)
    diagram_h = max(3.2, min(8.0, diagram_w * span_y / span_x))
    points_per_a = (diagram_w * 72.0) / span_x
    disc_draw: dict[str, tuple[float, float]] = {}
    for disc in layout.discs:
        label = f"{disc.label} {disc.chain_id}"
        disc_draw[disc.key] = _disc_label_fit(label, disc.radius, points_per_a)
    entries = _legend_entries(layout)
    legend_rows = 1 if entries else 0
    if entries:
        widths = [0.055 + 0.012 * len(label) for label, _color in entries]
        used = 0.0
        for width in widths:
            extra = width if used <= 0.0 else 0.018 + width
            if used > 0.0 and used + extra > 0.98:
                legend_rows += 1
                used = width
            else:
                used += extra
    legend_in = 0.38 * legend_rows
    title_in = 0.34
    caveat_in = 0.26
    gap_in = 0.08
    fig_w = diagram_w + 0.45
    fig_h = title_in + diagram_h + gap_in + legend_in + caveat_in
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_facecolor("#FFFFFF")
    left = 0.5 * (fig_w - diagram_w) / fig_w
    ax_w = diagram_w / fig_w
    bottom = (caveat_in + legend_in + gap_in) / fig_h
    ax = fig.add_axes((left, bottom, ax_w, diagram_h / fig_h))
    ax.set_facecolor("#FFFFFF")

    atom_map = {a.rdkit_index: a for a in layout.atoms}
    disc_map = {d.key: d for d in layout.discs}

    # Edges
    placed_png_labels: list[tuple[float, float]] = []
    # Bonds the distance labels must not land on. An aromatic ring is drawn as
    # a tight loop of these, so a label placed only to miss other labels can
    # still sit squarely on a ring.
    bond_segments: list[tuple[float, float, float, float]] = []
    for bond in layout.bonds:
        start = atom_map.get(bond.a_rdkit)
        end = atom_map.get(bond.b_rdkit)
        if start is not None and end is not None:
            bond_segments.append((start.x, start.y, end.x, end.y))
    for edge in layout.edges:
        atom = atom_map.get(edge.ligand_rdkit_index)
        disc = disc_map.get(edge.residue_key)
        if atom is None or disc is None:
            continue
        origin_x, origin_y = edge.ligand_xy(atom.x, atom.y)
        ls = "--" if edge.style.dashed else "-"
        on_top = edge.anchor_xy is not None
        ax.plot(
            [origin_x, disc.x],
            [origin_y, disc.y],
            color=edge.style.color,
            linewidth=edge.style.width_pt,
            alpha=edge.style.opacity,
            linestyle=ls,
            zorder=5 if on_top else 1,
        )
        if on_top:
            ring = Circle(
                (origin_x, origin_y),
                edge.anchor_radius or 0.55,
                fill=False,
                linestyle=(0, (2.0, 1.6)),
                edgecolor="#334155",
                linewidth=1.15,
                zorder=6,
            )
            ax.add_patch(ring)
        draw_r_a = disc_draw.get(disc.key, (disc.radius, 8.0))[0]
        vx, vy = disc.x - origin_x, disc.y - origin_y
        elen = math.hypot(vx, vy)
        if elen > draw_r_a + 0.1:
            ex = origin_x + vx * ((elen - draw_r_a) / elen)
            ey = origin_y + vy * ((elen - draw_r_a) / elen)
        else:
            ex, ey = disc.x, disc.y
        mx, my = _place_label_along_segment(
            origin_x,
            origin_y,
            ex,
            ey,
            placed_png_labels,
            min_dx=0.75,
            min_dy=0.45,
            normal_offset=0.32,
            avoid_segments=bond_segments,
            clearance=0.42,
        )
        shift = (distance_offsets_a or {}).get(edge.contact_id)
        if shift is not None:
            mx += float(shift[0])
            my += float(shift[1])
        ax.text(
            mx,
            my,
            f"{edge.distance_a:.1f} A",
            fontsize=6.5,
            ha="center",
            va="center",
            color="#333333",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.8},
            zorder=2,
        )

    # Ligand bonds & heteroatoms
    for bond in layout.bonds:
        a = atom_map.get(bond.a_rdkit)
        b = atom_map.get(bond.b_rdkit)
        if a is None or b is None:
            continue
        ax.plot([a.x, b.x], [a.y, b.y], color="#1D232B", linewidth=1.8, zorder=3)
    for atom in layout.atoms:
        el = atom.element.upper()
        if el == "C" and atom.formal_charge == 0:
            continue
        ax.text(
            atom.x,
            atom.y,
            atom.element,
            fontsize=8.5,
            fontweight="bold",
            color=_ELEMENT_TEXT_COLORS.get(el, "#1D232B"),
            ha="center",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
            zorder=4,
        )

    # Residue discs. The name is centered on the baseline so it stays inside the circle.
    content_x = [atom.x for atom in layout.atoms]
    content_y = [atom.y for atom in layout.atoms]
    for disc in layout.discs:
        label = f"{disc.label} {disc.chain_id}"
        draw_r_a, font_pt = disc_draw.get(disc.key, (disc.radius, 8.0))
        fc = "#FAFAFA" if disc.vdw_only else "#F3F5F8"
        ec = "#98A2AD" if disc.vdw_only else "#334155"
        alpha = 0.7 if disc.vdw_only else 1.0
        patch = Circle((disc.x, disc.y), draw_r_a, facecolor=fc, edgecolor=ec, linewidth=1.3, alpha=alpha, zorder=5)
        ax.add_patch(patch)
        ax.text(
            disc.x,
            disc.y,
            label,
            fontsize=font_pt,
            fontweight="bold",
            ha="center",
            va="center_baseline",
            color="#1D232B",
            zorder=6,
            clip_on=False,
        )
        content_x.extend((disc.x - draw_r_a, disc.x + draw_r_a))
        content_y.extend((disc.y - draw_r_a, disc.y + draw_r_a))

    pad = 0.55
    if content_x and content_y:
        ax.set_xlim(min(content_x) - pad, max(content_x) + pad)
        ax.set_ylim(min(content_y) - pad, max(content_y) + pad)
    else:
        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.axis("off")
    title = f"Ligand {layout.ligand_name} ({layout.mode.upper()} view)"
    fig.text(0.5, 1.0 - 0.5 * title_in / fig_h, title, ha="center", va="center", fontsize=12, fontweight="bold")
    if entries:
        _draw_bottom_legend(fig, entries, (left, caveat_in / fig_h, ax_w, legend_in / fig_h))
    fig.text(0.5, 0.5 * caveat_in / fig_h, layout.caveat, fontsize=6.5, color="#5B6670", ha="center", va="center")

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    suffix = dest.suffix.lower()
    image_format = {".pdf": "pdf", ".tif": "tiff", ".tiff": "tiff", ".svg": "svg"}.get(suffix, "png")
    fig.savefig(dest, dpi=dpi, format=image_format, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    return dest


def _draw_bottom_legend(fig: plt.Figure, entries: list[tuple[str, str]], rect: tuple[float, float, float, float]) -> None:
    """Draw interaction colors in a centered row just under the diagram. No physical units."""
    if not entries:
        return
    axes = fig.add_axes(rect)
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1)
    axes.axis("off")
    widths = [0.055 + 0.012 * len(label) for label, _color in entries]
    gap = 0.018
    rows: list[list[tuple[tuple[str, str], float]]] = [[]]
    used = 0.0
    for entry, width in zip(entries, widths, strict=True):
        extra = width if not rows[-1] else gap + width
        if rows[-1] and used + extra > 0.98:
            rows.append([])
            used = 0.0
            extra = width
        rows[-1].append((entry, width))
        used += extra
    for row_index, row in enumerate(rows):
        row_w = sum(width for _entry, width in row) + gap * (len(row) - 1)
        x = 0.5 - row_w / 2.0
        y = 0.72 if len(rows) == 1 else 0.78 - row_index * 0.48
        for (label, color), width in row:
            axes.plot([x, x + 0.028], [y, y], color=color, lw=3.2, solid_capstyle="round")
            axes.text(x + 0.034, y, label, va="center", ha="left", fontsize=8, color="#1A1A1A")
            x += width + gap


def to_pymol(report: dict, structure_path: str | Path, path: str | Path) -> Path:
    """Write a PyMOL .pml script drawing the scored 3D contacts (distances in Angstrom)."""
    src = Path(structure_path).as_posix()
    lig = str(report.get("ligand", "LIG"))
    lines = [
        "reinitialize",
        f"load {src}, complex",
        "hide everything, all",
        "show cartoon, polymer.protein",
        "color gray85, polymer.protein",
        f"select ligand_sel, resn {lig}",
        "show sticks, ligand_sel",
        "util.cbag ligand_sel",
    ]
    res_selectors: list[str] = []
    for idx, contact in enumerate(display_contacts(report)):
        ctype = str(contact.get("type", "vdw"))
        style = edge_style(contact)
        rgb = style.color.lstrip("#")
        r, g, b = (int(rgb[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
        color_name = f"iaml_{ctype}"
        lines.append(f"set_color {color_name}, [{r:.3f}, {g:.3f}, {b:.3f}]")
        latom = contact["ligand_atoms"][0]
        patom = contact["protein_atoms"][0]
        res = contact["residue_id"]
        res_sel = f"(chain {res['chain_id']} and resi {res['resseq']})"
        res_selectors.append(res_sel)
        sel_l = f"complex and resn {lig} and name {latom['name']}"
        sel_p = f"complex and {res_sel} and name {patom['name']}"
        obj = f"c_{idx}_{ctype}"
        lines.append(f"distance {obj}, ({sel_l}), ({sel_p})")
        lines.append(f"color {color_name}, {obj}")
    if res_selectors:
        joined = " or ".join(sorted(set(res_selectors)))
        lines.append(f"select pocket_res, {joined}")
        lines.append("show sticks, pocket_res")
        lines.append("util.cbaw pocket_res")
    lines.extend(["hide labels, c_*", "zoom ligand_sel, 6"])
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def to_csv(report: dict, path: str | Path) -> Path:
    """Write a supplementary CSV table of contacts (distances in Angstrom, energy in kcal/mol)."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "contact_id",
        "type",
        "chain_id",
        "resseq",
        "resname",
        "ligand_atoms",
        "protein_atoms",
        "distance_angstrom",
        "tier",
        "persistence",
        "uncertainty",
        "sapt_kcal_mol",
        "ood",
        "strict",
        "plip_like",
        "ds_compat",
    ]
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for c in display_contacts(report):
            res = c["residue_id"]
            flags = c.get("preset_flags", {})
            sapt = c.get("sapt_kcal_mol")
            sapt_val = sapt.get("sapt_all", "") if isinstance(sapt, dict) else (sapt if sapt is not None else "")
            persistence = "Unvalidated" if str(c.get("type", "")) == "covalent" else c.get("persistence", "")
            writer.writerow(
                {
                    "contact_id": c.get("contact_id", ""),
                    "type": c.get("type", ""),
                    "chain_id": res.get("chain_id", ""),
                    "resseq": res.get("resseq", ""),
                    "resname": res.get("resname", ""),
                    "ligand_atoms": ";".join(str(a["name"]) for a in c.get("ligand_atoms", [])),
                    "protein_atoms": ";".join(str(a["name"]) for a in c.get("protein_atoms", [])),
                    "distance_angstrom": f"{float(c.get('distance', 0.0)):.3f}",
                    "tier": edge_style(c).tier,
                    "persistence": persistence,
                    "uncertainty": c.get("uncertainty", ""),
                    "sapt_kcal_mol": sapt_val,
                    "ood": bool(c.get("ood", False)),
                    "strict": bool(flags.get("strict", False)),
                    "plip_like": bool(flags.get("plip_like", False)),
                    "ds_compat": bool(flags.get("ds_compat", False)),
                }
            )
    return dest
