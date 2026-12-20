"""Unit tests for Minecraft display-entity line_transform math and palette."""

import math

import pytest

from primordial_void.adapters.systems.minecraft.line_math import (
    ROLE_PALETTE,
    box_edges,
    line_transform,
    transform_unit_cube_corners,
)
from primordial_void.core.events import Vec3


def _dist(a: Vec3, b: Vec3) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


@pytest.mark.parametrize(
    ("p1", "p2"),
    [
        (Vec3(x=0, y=64, z=0), Vec3(x=0, y=64, z=5)),  # +Z
        (Vec3(x=0, y=64, z=0), Vec3(x=0, y=64, z=-5)),  # -Z (anti-parallel)
        (Vec3(x=1, y=64, z=2), Vec3(x=1, y=70, z=2)),  # +Y parallel
        (Vec3(x=1, y=70, z=2), Vec3(x=1, y=64, z=2)),  # -Y parallel
        (Vec3(x=0, y=64, z=0), Vec3(x=4, y=64, z=0)),  # +X
        (Vec3(x=1, y=64, z=2), Vec3(x=5, y=69, z=-3)),  # 3D diagonal
    ],
)
def test_line_transform_corners_bracket_segment(p1: Vec3, p2: Vec3) -> None:
    thickness = 0.08
    tf = line_transform(p1, p2, thickness=thickness)
    assert tf.degenerate is False
    corners = transform_unit_cube_corners(tf)
    assert len(corners) == 8

    # First 4 corners? Better: corners with cz=0 bracket p1; corners with cz=1 bracket p2.
    start_corners = [corners[i] for i in (0, 2, 4, 6)]
    end_corners = [corners[i] for i in (1, 3, 5, 7)]

    avg_start = Vec3(
        x=sum(c.x for c in start_corners) / 4.0,
        y=sum(c.y for c in start_corners) / 4.0,
        z=sum(c.z for c in start_corners) / 4.0,
    )
    avg_end = Vec3(
        x=sum(c.x for c in end_corners) / 4.0,
        y=sum(c.y for c in end_corners) / 4.0,
        z=sum(c.z for c in end_corners) / 4.0,
    )
    assert _dist(avg_start, p1) < 1e-5
    assert _dist(avg_end, p2) < 1e-5

    # Every corner must lie within expected half-diagonal radius of its endpoint
    half_diag = math.sqrt(2.0) * (thickness * 0.5)
    for c in start_corners:
        assert abs(_dist(c, p1) - half_diag) < 1e-5
    for c in end_corners:
        assert abs(_dist(c, p2) - half_diag) < 1e-5


def test_line_transform_degenerate_zero_length() -> None:
    p = Vec3(x=3, y=64, z=-2)
    tf = line_transform(p, p, thickness=0.1)
    assert tf.degenerate is True
    corners = transform_unit_cube_corners(tf)
    avg = Vec3(
        x=sum(c.x for c in corners) / 8.0,
        y=sum(c.y for c in corners) / 8.0,
        z=sum(c.z for c in corners) / 8.0,
    )
    assert _dist(avg, p) < 1e-5


def test_box_edges_and_palette_coverage() -> None:
    edges = box_edges(Vec3(x=0, y=63, z=0), Vec3(x=2, y=66, z=3))
    assert len(edges) == 12
    expected_roles = {
        "agent_path",
        "reference_path",
        "violation_segment",
        "violation_box",
        "forbidden_zone",
        "look_vector",
        "replay_path",
        "start",
        "goal",
    }
    assert expected_roles <= set(ROLE_PALETTE.keys())
