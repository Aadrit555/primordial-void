"""Pure overlay primitive data model, simplification, and `build_overlay`.

Oracles and verification NEVER read overlay state. Overlays are evidence
presentation only.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from primordial_void.core.events import Trace, Vec3
from primordial_void.core.findings import Finding


class Polyline(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["polyline"] = "polyline"
    points: list[Vec3]
    role: str
    label: str | None = None
    t_range: tuple[int, int] | None = None


class Box(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["box"] = "box"
    min: Vec3
    max: Vec3
    role: str
    label: str | None = None


class Marker(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["marker"] = "marker"
    pos: Vec3
    role: str
    label: str | None = None


Primitive = Polyline | Box | Marker


class OverlayRenderer(Protocol):
    def show(self, overlay: list[Primitive], session: str) -> None: ...
    def clear(self, session: str) -> None: ...


class OverlayBuildResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    primitives: list[Primitive] = Field(default_factory=list)
    simplified: bool = False
    original_count: int = 0
    note: str = ""


def _point_to_segment_dist(p: Vec3, a: Vec3, b: Vec3) -> float:
    dx, dy, dz = b.x - a.x, b.y - a.y, b.z - a.z
    len_sq = dx * dx + dy * dy + dz * dz
    if len_sq == 0.0:
        return math.sqrt((p.x - a.x) ** 2 + (p.y - a.y) ** 2 + (p.z - a.z) ** 2)
    t = max(0.0, min(1.0, ((p.x - a.x) * dx + (p.y - a.y) * dy + (p.z - a.z) * dz) / len_sq))
    px, py, pz = a.x + t * dx, a.y + t * dy, a.z + t * dz
    return math.sqrt((p.x - px) ** 2 + (p.y - py) ** 2 + (p.z - pz) ** 2)


def merge_collinear(points: list[Vec3], tol: float = 1e-6) -> list[Vec3]:
    """Remove redundant intermediate points lying on the same straight segment."""
    if len(points) <= 2:
        return list(points)
    out = [points[0]]
    for i in range(1, len(points) - 1):
        if _point_to_segment_dist(points[i], out[-1], points[i + 1]) > tol:
            out.append(points[i])
    out.append(points[-1])
    return out


def rdp_simplify(points: list[Vec3], epsilon: float = 0.15) -> list[Vec3]:
    """Ramer-Douglas-Peucker simplification for 3D polylines."""
    if len(points) <= 2:
        return list(points)
    first, last = points[0], points[-1]
    max_dist = -1.0
    split_idx = 0
    for i in range(1, len(points) - 1):
        dist = _point_to_segment_dist(points[i], first, last)
        if dist > max_dist:
            max_dist = dist
            split_idx = i
    if max_dist > epsilon:
        left = rdp_simplify(points[: split_idx + 1], epsilon)
        right = rdp_simplify(points[split_idx:], epsilon)
        return left[:-1] + right
    return [first, last]


def _extract_positions(trace: Trace) -> list[tuple[int, Vec3]]:
    """Extract ordered `(t, pos)` positions from a trace's events and observations."""
    points: list[tuple[int, Vec3]] = []
    if trace.steps and trace.steps[0].observation.pos is not None:
        points.append((0, trace.steps[0].observation.pos))
    for step in trace.steps:
        pos: Vec3 | None = None
        for ev in step.events:
            if ev.pos is not None:
                pos = ev.pos
                break
        if pos is None:
            pos = step.observation.pos
        if pos is not None:
            if not points or points[-1][1] != pos:
                points.append((step.t, pos))
    return points


def _to_vec3(raw: Any) -> Vec3 | None:
    if isinstance(raw, Vec3):
        return raw
    if isinstance(raw, dict) and {"x", "y"} <= raw.keys():
        return Vec3(x=float(raw["x"]), y=float(raw["y"]), z=float(raw.get("z", 0.0)))
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        z = float(raw[2]) if len(raw) >= 3 else 0.0
        return Vec3(x=float(raw[0]), y=float(raw[1]), z=z)
    return None


def build_overlay(
    finding: Finding,
    trace: Trace,
    scenario: dict[str, Any] | None = None,
    reference_trace: Trace | None = None,
    max_primitives: int = 500,
) -> list[Primitive]:
    """Pure function converting a finding and trace into renderer-agnostic primitives."""
    result = build_overlay_with_stats(
        finding=finding,
        trace=trace,
        scenario=scenario,
        reference_trace=reference_trace,
        max_primitives=max_primitives,
    )
    return result.primitives


def build_overlay_with_stats(
    finding: Finding,
    trace: Trace,
    scenario: dict[str, Any] | None = None,
    reference_trace: Trace | None = None,
    max_primitives: int = 500,
) -> OverlayBuildResult:
    """Build overlay primitives and report whether simplification occurred."""
    primitives: list[Primitive] = []
    scenario = scenario or {}

    # 1. Declared forbidden zones from scenario metadata
    for zone in scenario.get("forbidden_zones", []):
        zmin = _to_vec3(zone.get("min"))
        zmax = _to_vec3(zone.get("max"))
        if zmin is not None and zmax is not None:
            primitives.append(
                Box(min=zmin, max=zmax, role="forbidden_zone", label=zone.get("label"))
            )

    # 2. Reference path (if supplied)
    if reference_trace is not None:
        ref_pts = [p for _, p in _extract_positions(reference_trace)]
        if len(ref_pts) >= 2:
            primitives.append(
                Polyline(points=ref_pts, role="reference_path", label="reference")
            )

    # 3. Main agent path
    timed_pts = _extract_positions(trace)
    agent_pts = [p for _, p in timed_pts]
    if agent_pts:
        primitives.append(Marker(pos=agent_pts[0], role="start", label="start"))
        if len(agent_pts) >= 2:
            primitives.append(
                Polyline(
                    points=agent_pts,
                    role="agent_path",
                    label=finding.id,
                    t_range=(timed_pts[0][0], timed_pts[-1][0]),
                )
            )
            primitives.append(Marker(pos=agent_pts[-1], role="goal", label="end"))

    # 4. Replay paths (for visual comparison)
    for idx, rtrace in enumerate(finding.replay.replay_traces):
        rpts = [p for _, p in _extract_positions(rtrace)]
        if len(rpts) >= 2:
            primitives.append(
                Polyline(points=rpts, role="replay_path", label=f"replay-{idx + 1}")
            )

    # 5. Violation segments, hitboxes, and optional look vectors
    step_pos_map: dict[int, Vec3] = {}
    for step in trace.steps:
        for ev in step.events:
            if ev.pos is not None:
                step_pos_map[step.t] = ev.pos
                break

    for viol in finding.constraint_violations:
        vpos = viol.pos
        if vpos is None and viol.step is not None:
            vpos = step_pos_map.get(viol.step)

        if vpos is not None:
            # Draw segment entering violation point when available
            if viol.step is not None and (viol.step - 1) in step_pos_map:
                prev_pos = step_pos_map[viol.step - 1]
                primitives.append(
                    Polyline(
                        points=[prev_pos, vpos],
                        role="violation_segment",
                        label=viol.constraint_id,
                        t_range=(max(0, viol.step - 1), viol.step),
                    )
                )

            # Use stored entity/block AABB from event evidence if present; else 1x1x1 box
            aabb_min = _to_vec3(viol.evidence.get("aabb_min"))
            aabb_max = _to_vec3(viol.evidence.get("aabb_max"))
            if aabb_min is None or aabb_max is None:
                aabb_min = Vec3(x=vpos.x - 0.5, y=vpos.y - 0.5, z=vpos.z)
                aabb_max = Vec3(x=vpos.x + 0.5, y=vpos.y + 0.5, z=vpos.z + 1.0)
            primitives.append(
                Box(min=aabb_min, max=aabb_max, role="violation_box", label=viol.constraint_id)
            )

            # Optional look vector recorded at event time
            look_dir = _to_vec3(viol.evidence.get("look_dir"))
            if look_dir is not None:
                eye = Vec3(x=vpos.x, y=vpos.y + 1.62, z=vpos.z)
                end = Vec3(
                    x=eye.x + look_dir.x * 2.0,
                    y=eye.y + look_dir.y * 2.0,
                    z=eye.z + look_dir.z * 2.0,
                )
                primitives.append(Polyline(points=[eye, end], role="look_vector", label="look"))

    original_count = len(primitives)
    simplified = False
    note = ""

    # Simplify polylines if total primitive count exceeds cap or polylines are very dense
    total_points = sum(len(p.points) for p in primitives if isinstance(p, Polyline))
    if original_count > max_primitives or total_points > max_primitives * 4:
        simplified = True
        new_prims: list[Primitive] = []
        for prim in primitives:
            if isinstance(prim, Polyline) and len(prim.points) > 2:
                pts = merge_collinear(prim.points)
                pts = rdp_simplify(pts, epsilon=0.15)
                new_prims.append(prim.model_copy(update={"points": pts}))
            else:
                new_prims.append(prim)
        if len(new_prims) > max_primitives:
            new_prims = new_prims[:max_primitives]
        primitives = new_prims
        note = (
            f"Simplified overlay from {original_count} primitives "
            f"(total points {total_points}) to satisfy cap {max_primitives}."
        )

    return OverlayBuildResult(
        primitives=primitives,
        simplified=simplified,
        original_count=original_count,
        note=note,
    )
