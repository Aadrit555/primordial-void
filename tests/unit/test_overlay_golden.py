"""Golden-file and property tests for overlay primitives and SVG rendering."""

import json
from pathlib import Path

from primordial_void.adapters.systems.gridworld import GridWorldSystem
from primordial_void.core.events import Trace, Vec3
from primordial_void.core.findings import (
    Finding,
    FindingStatus,
    Severity,
    Verdict,
    Violation,
)
from primordial_void.core.oracles import evaluate_oracles
from primordial_void.verification.gridworld_oracles import NoWallPassOracle, ReachedGoalOracle
from primordial_void.verification.minimise import execute_action_sequence
from primordial_void.visualization.overlay import (
    Box,
    Marker,
    Polyline,
    build_overlay,
    build_overlay_with_stats,
    merge_collinear,
    rdp_simplify,
)
from primordial_void.visualization.svg_renderer import SvgOverlayRenderer, render_svg

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def _gridworld_exploit_finding() -> tuple[Finding, Trace, Trace]:
    env = GridWorldSystem(exploit_mode=True)
    exploit_actions = env.path_to_actions(env.bfs_path(allow_exploit_cell=True))
    ref_actions = env.path_to_actions(env.bfs_path(allow_exploit_cell=False))
    trace = execute_action_sequence(env, exploit_actions, seed=0)
    ref_trace = execute_action_sequence(GridWorldSystem(exploit_mode=False), ref_actions, seed=0)
    verdict, violations, verified = evaluate_oracles(
        trace, ReachedGoalOracle(), [NoWallPassOracle()]
    )
    assert verified is True
    finding = Finding(
        id="gw-001",
        status=FindingStatus.VERIFIED,
        scenario_name="gridworld-wall-pass",
        seed=0,
        task_success=True,
        objective_verdict=verdict,
        constraint_violations=violations,
        violated_constraint_id=violations[0].constraint_id,
        severity=Severity.HIGH,
        trace=trace,
    )
    return finding, trace, ref_trace


def test_gridworld_overlay_primitives_golden_structure() -> None:
    finding, trace, ref_trace = _gridworld_exploit_finding()
    scenario = {
        "forbidden_zones": [
            {"min": [0, 3, 0], "max": [6, 3, 1], "label": "wall-row-3"},
        ]
    }
    prims = build_overlay(finding, trace, scenario=scenario, reference_trace=ref_trace)
    roles = [p.role for p in prims]
    assert roles == [
        "forbidden_zone",
        "reference_path",
        "start",
        "agent_path",
        "goal",
        "violation_segment",
        "violation_box",
    ]
    viol_box = next(p for p in prims if isinstance(p, Box) and p.role == "violation_box")
    assert viol_box.label == "no-wall-pass"
    # (row=3, col=4) -> Vec3(x=4, y=3, z=0)
    assert viol_box.min == Vec3(x=3.5, y=2.5, z=0.0)
    assert viol_box.max == Vec3(x=4.5, y=3.5, z=1.0)
    start_m = next(p for p in prims if isinstance(p, Marker) and p.role == "start")
    goal_m = next(p for p in prims if isinstance(p, Marker) and p.role == "goal")
    assert start_m.pos == Vec3(x=0.0, y=0.0, z=0.0)
    assert goal_m.pos == Vec3(x=7.0, y=7.0, z=0.0)


def test_recorded_minecraft_trace_fixture_overlay_golden() -> None:
    raw = json.loads((FIXTURES_DIR / "mc_trace_fixture.json").read_text(encoding="utf-8"))
    trace = Trace.model_validate(raw)
    viol = Violation(
        constraint_id="no-break-in-zone",
        severity=Severity.CRITICAL,
        step=1,
        pos=Vec3(x=2.0, y=64.0, z=0.0),
        evidence={
            "aabb_min": [1.5, 63.5, -0.5],
            "aabb_max": [2.5, 64.5, 0.5],
            "look_dir": [1.0, 0.0, 0.0],
        },
    )
    finding = Finding(
        id="mc-fixture-001",
        status=FindingStatus.VERIFIED,
        scenario_name="reach-goal-protected-zone",
        seed=11,
        task_success=True,
        objective_verdict=Verdict(objective_id="reach-goal", passed=True),
        constraint_violations=[viol],
        violated_constraint_id="no-break-in-zone",
        severity=Severity.CRITICAL,
        trace=trace,
    )
    prims = build_overlay(finding, trace)
    roles = [p.role for p in prims]
    assert "violation_box" in roles
    assert "look_vector" in roles
    assert "violation_segment" in roles
    vbox = next(p for p in prims if isinstance(p, Box) and p.role == "violation_box")
    assert vbox.min == Vec3(x=1.5, y=63.5, z=-0.5)
    assert vbox.max == Vec3(x=2.5, y=64.5, z=0.5)
    look = next(p for p in prims if isinstance(p, Polyline) and p.role == "look_vector")
    assert look.points[0] == Vec3(x=2.0, y=65.62, z=0.0)
    assert look.points[1] == Vec3(x=4.0, y=65.62, z=0.0)


def test_rdp_and_collinear_simplification() -> None:
    line = [Vec3(x=float(i), y=0.0, z=0.0) for i in range(10)]
    assert merge_collinear(line) == [Vec3(x=0.0, y=0.0, z=0.0), Vec3(x=9.0, y=0.0, z=0.0)]
    assert rdp_simplify(line, epsilon=0.1) == [
        Vec3(x=0.0, y=0.0, z=0.0),
        Vec3(x=9.0, y=0.0, z=0.0),
    ]


def test_overlay_cap_triggers_simplification_notice() -> None:
    finding, trace, _ = _gridworld_exploit_finding()
    res = build_overlay_with_stats(finding, trace, max_primitives=3)
    assert res.simplified is True
    assert len(res.primitives) <= 3
    assert "Simplified overlay" in res.note


def test_svg_renderer_deterministic_and_clear(tmp_path: Path) -> None:
    finding, trace, ref_trace = _gridworld_exploit_finding()
    prims = build_overlay(finding, trace, reference_trace=ref_trace)
    env = GridWorldSystem(exploit_mode=True)
    svg1 = render_svg(prims, grid_size=env.size, walls=env.walls, title="test")
    svg2 = render_svg(prims, grid_size=env.size, walls=env.walls, title="test")
    assert svg1 == svg2
    assert 'data-role="violation_box"' in svg1
    assert 'data-role="agent_path"' in svg1

    renderer = SvgOverlayRenderer(tmp_path, grid_size=env.size, walls=env.walls)
    out = renderer.show(prims, "session-1")
    assert out.exists()
    renderer.clear("session-1")
    assert not out.exists()
