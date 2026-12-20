"""Deterministic SVG renderer for generic overlay primitives.

Serves as the reference renderer and CI snapshot target. Pure stdlib — no
matplotlib or external image libraries required.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

from primordial_void.visualization.overlay import Box, Marker, Polyline, Primitive
from primordial_void.visualization.styles import get_role_style


def render_svg(
    primitives: list[Primitive],
    *,
    grid_size: int = 8,
    walls: frozenset[tuple[int, int]] = frozenset(),
    cell_px: int = 56,
    padding_px: int = 32,
    title: str | None = None,
) -> str:
    """Render overlay primitives onto a clean dark-mode SVG canvas."""
    board_px = grid_size * cell_px
    width = board_px + padding_px * 2
    height = board_px + padding_px * 2 + (24 if title else 0)
    top_offset = padding_px + (24 if title else 0)

    def to_xy(x: float, y: float) -> tuple[float, float]:
        return (
            padding_px + (x + 0.5) * cell_px,
            top_offset + (y + 0.5) * cell_px,
        )

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#121418"/>',
    ]
    if title:
        lines.append(
            f'<text x="{width / 2:.1f}" y="22" fill="#E6EDF3" font-family="monospace" '
            f'font-size="14" text-anchor="middle">{escape(title)}</text>'
        )

    # Grid backdrop
    for r in range(grid_size):
        for c in range(grid_size):
            x = padding_px + c * cell_px
            y = top_offset + r * cell_px
            fill = "#2D333B" if (r, c) in walls else "#1C2128"
            lines.append(
                f'<rect x="{x}" y="{y}" width="{cell_px}" height="{cell_px}" '
                f'fill="{fill}" stroke="#30363D" stroke-width="1"/>'
            )

    # Boxes first (zones & violation hitboxes)
    for prim in primitives:
        if not isinstance(prim, Box):
            continue
        style = get_role_style(prim.role)
        x1 = padding_px + (prim.min.x + 0.5) * cell_px
        y1 = top_offset + (prim.min.y + 0.5) * cell_px
        w = max(4.0, (prim.max.x - prim.min.x) * cell_px)
        h = max(4.0, (prim.max.y - prim.min.y) * cell_px)
        fill_attr = style.color if style.filled else "none"
        fill_op = f"{style.opacity:.2f}" if style.filled else "0"
        lines.append(
            f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'fill="{fill_attr}" fill-opacity="{fill_op}" stroke="{style.color}" '
            f'stroke-width="{style.stroke_width:.1f}" data-role="{escape(prim.role)}"/>'
        )
        if prim.label:
            lines.append(
                f'<text x="{x1 + w / 2:.1f}" y="{max(14.0, y1 - 4):.1f}" fill="{style.color}" '
                f'font-family="monospace" font-size="10" text-anchor="middle">'
                f"{escape(prim.label)}</text>"
            )

    # Polylines next
    for prim in primitives:
        if not isinstance(prim, Polyline) or len(prim.points) < 2:
            continue
        style = get_role_style(prim.role)
        pts_attr = " ".join(
            f"{px:.1f},{py:.1f}" for px, py in (to_xy(p.x, p.y) for p in prim.points)
        )
        lines.append(
            f'<polyline points="{pts_attr}" fill="none" stroke="{style.color}" '
            f'stroke-width="{style.stroke_width:.1f}" stroke-opacity="{style.opacity:.2f}" '
            f'stroke-linecap="round" stroke-linejoin="round" data-role="{escape(prim.role)}"/>'
        )

    # Markers on top
    for prim in primitives:
        if not isinstance(prim, Marker):
            continue
        style = get_role_style(prim.role)
        cx, cy = to_xy(prim.pos.x, prim.pos.y)
        lines.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="8" fill="{style.color}" '
            f'stroke="#121418" stroke-width="2" data-role="{escape(prim.role)}"/>'
        )
        if prim.label:
            lines.append(
                f'<text x="{cx:.1f}" y="{cy + 20:.1f}" fill="{style.color}" '
                f'font-family="monospace" font-size="10" text-anchor="middle">'
                f"{escape(prim.label)}</text>"
            )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


class SvgOverlayRenderer:
    """`OverlayRenderer` writing deterministic SVG files to an output directory."""

    def __init__(
        self,
        output_dir: Path,
        *,
        grid_size: int = 8,
        walls: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        self.output_dir = Path(output_dir)
        self.grid_size = grid_size
        self.walls = walls
        self._written: dict[str, Path] = {}

    def show(self, overlay: list[Primitive], session: str) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.output_dir / f"{session}.svg"
        svg = render_svg(
            overlay,
            grid_size=self.grid_size,
            walls=self.walls,
            title=f"Primordial Void — {session}",
        )
        out_path.write_text(svg, encoding="utf-8")
        self._written[session] = out_path
        return out_path

    def clear(self, session: str) -> None:
        path = self._written.pop(session, self.output_dir / f"{session}.svg")
        if path.exists():
            path.unlink()
