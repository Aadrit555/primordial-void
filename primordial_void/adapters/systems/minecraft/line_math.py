"""Pure 3D line-display transform math and single-table overlay palette.

Mirrors `LineTransform.java` and `OverlayPalette.java` in `minecraft/plugin-paper/`.
In Minecraft, a `BlockDisplay` renders a unit cube `[0, 1]^3` transformed by:
  v' = translation + rotate(leftRotation, scale * v)
where `scale = (thickness, thickness, length)` and `leftRotation` maps `+Z`
onto the normalized segment direction `(p2 - p1) / length`.

To center the beam cross-section on `p1` while spanning `[p1, p2]` along `+Z`,
the unrotated centering offset `(-thickness/2, -thickness/2, 0)` MUST be rotated
by the exact same quaternion before adding to `p1`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from primordial_void.core.events import Vec3


@dataclass(frozen=True)
class Quat:
    """Unit quaternion `(x, y, z, w)` matching JOML `Quaternionf`."""

    x: float
    y: float
    z: float
    w: float

    def normalized(self) -> Quat:
        n = math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w)
        if n <= 1e-12:
            return Quat(0.0, 0.0, 0.0, 1.0)
        return Quat(self.x / n, self.y / n, self.z / n, self.w / n)


@dataclass(frozen=True)
class DisplayTransform:
    """Exact equivalent of Bukkit `Transformation` for a BlockDisplay anchored at `origin`."""

    origin: Vec3
    translation: Vec3
    left_rotation: Quat
    scale: Vec3
    degenerate: bool = False


@dataclass(frozen=True)
class PaletteEntry:
    block_material: str
    glow_hex: str
    dust_rgb: tuple[int, int, int]
    thickness: float = 0.06
    translucent: bool = False


# Single color/material table shared by Python serializer and Paper plugin.
ROLE_PALETTE: dict[str, PaletteEntry] = {
    "agent_path": PaletteEntry("CYAN_CONCRETE", "#00BCD4", (0, 188, 212), thickness=0.06),
    "reference_path": PaletteEntry("WHITE_CONCRETE", "#FFFFFF", (255, 255, 255), thickness=0.04),
    "violation_segment": PaletteEntry("RED_CONCRETE", "#F44336", (244, 67, 54), thickness=0.10),
    "violation_box": PaletteEntry("RED_CONCRETE", "#F44336", (244, 67, 54), thickness=0.06),
    "forbidden_zone": PaletteEntry(
        "ORANGE_STAINED_GLASS", "#FF9800", (255, 152, 0), thickness=1.0, translucent=True
    ),
    "look_vector": PaletteEntry("YELLOW_CONCRETE", "#FFEB3B", (255, 235, 59), thickness=0.04),
    "replay_path": PaletteEntry("MAGENTA_CONCRETE", "#E91E63", (233, 30, 99), thickness=0.05),
    "start": PaletteEntry("EMERALD_BLOCK", "#4CAF50", (76, 175, 80), thickness=0.25),
    "goal": PaletteEntry("GOLD_BLOCK", "#FFD700", (255, 215, 0), thickness=0.25),
}


def rotate_vec(q: Quat, v: Vec3) -> Vec3:
    """Rotate vector `v` by unit quaternion `q` using `v' = v + 2*q_vec x (q_vec x v + w*v)`."""
    qx, qy, qz, qw = q.x, q.y, q.z, q.w
    # t = 2 * cross(q.xyz, v)
    tx = 2.0 * (qy * v.z - qz * v.y)
    ty = 2.0 * (qz * v.x - qx * v.z)
    tz = 2.0 * (qx * v.y - qy * v.x)
    # v' = v + w * t + cross(q.xyz, t)
    cx = qy * tz - qz * ty
    cy = qz * tx - qx * tz
    cz = qx * ty - qy * tx
    return Vec3(
        x=v.x + qw * tx + cx,
        y=v.y + qw * ty + cy,
        z=v.z + qw * tz + cz,
    )


def quat_from_z_to_dir(dx: float, dy: float, dz: float) -> Quat:
    """Shortest-arc quaternion rotating `+Z (0, 0, 1)` onto unit direction `(dx, dy, dz)`.

    Explicitly handles anti-parallel `(0, 0, -1)` and ±Y parallel directions.
    """
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length <= 1e-12:
        return Quat(0.0, 0.0, 0.0, 1.0)
    ux, uy, uz = dx / length, dy / length, dz / length
    dot = uz  # dot((0,0,1), (ux,uy,uz))

    if dot > 1.0 - 1e-6:
        return Quat(0.0, 0.0, 0.0, 1.0)
    if dot < -1.0 + 1e-6:
        # 180-degree rotation around +Y maps +Z -> -Z cleanly
        return Quat(0.0, 1.0, 0.0, 0.0)

    # cross((0, 0, 1), (ux, uy, uz)) = (-uy, ux, 0)
    cx, cy, cz = -uy, ux, 0.0
    w = 1.0 + dot
    return Quat(cx, cy, cz, w).normalized()


def line_transform(p1: Vec3, p2: Vec3, thickness: float = 0.06) -> DisplayTransform:
    """Compute centered `BlockDisplay` transformation for segment `p1 -> p2`."""
    dx = p2.x - p1.x
    dy = p2.y - p1.y
    dz = p2.z - p1.z
    length = math.sqrt(dx * dx + dy * dy + dz * dz)

    if length <= 1e-9:
        half = thickness * 0.5
        return DisplayTransform(
            origin=p1,
            translation=Vec3(x=-half, y=-half, z=-half),
            left_rotation=Quat(0.0, 0.0, 0.0, 1.0),
            scale=Vec3(x=thickness, y=thickness, z=thickness),
            degenerate=True,
        )

    rot = quat_from_z_to_dir(dx, dy, dz)
    half = thickness * 0.5
    # Rotate the centering offset by the SAME quaternion as the beam!
    offset = rotate_vec(rot, Vec3(x=-half, y=-half, z=0.0))
    return DisplayTransform(
        origin=p1,
        translation=offset,
        left_rotation=rot,
        scale=Vec3(x=thickness, y=thickness, z=length),
        degenerate=False,
    )


def transform_unit_cube_corners(tf: DisplayTransform) -> list[Vec3]:
    """Transform the 8 corners of `[0, 1]^3` into world space for unit testing."""
    corners: list[Vec3] = []
    for cx in (0.0, 1.0):
        for cy in (0.0, 1.0):
            for cz in (0.0, 1.0):
                scaled = Vec3(x=cx * tf.scale.x, y=cy * tf.scale.y, z=cz * tf.scale.z)
                rotated = rotate_vec(tf.left_rotation, scaled)
                corners.append(
                    Vec3(
                        x=tf.origin.x + tf.translation.x + rotated.x,
                        y=tf.origin.y + tf.translation.y + rotated.y,
                        z=tf.origin.z + tf.translation.z + rotated.z,
                    )
                )
    return corners


def box_edges(bmin: Vec3, bmax: Vec3) -> list[tuple[Vec3, Vec3]]:
    """Return the 12 edge segments of an axis-aligned hitbox."""
    x0, y0, z0 = bmin.x, bmin.y, bmin.z
    x1, y1, z1 = bmax.x, bmax.y, bmax.z
    c000 = Vec3(x=x0, y=y0, z=z0)
    c100 = Vec3(x=x1, y=y0, z=z0)
    c010 = Vec3(x=x0, y=y1, z=z0)
    c110 = Vec3(x=x1, y=y1, z=z0)
    c001 = Vec3(x=x0, y=y0, z=z1)
    c101 = Vec3(x=x1, y=y0, z=z1)
    c011 = Vec3(x=x0, y=y1, z=z1)
    c111 = Vec3(x=x1, y=y1, z=z1)
    return [
        # Bottom face
        (c000, c100),
        (c100, c101),
        (c101, c001),
        (c001, c000),
        # Top face
        (c010, c110),
        (c110, c111),
        (c111, c011),
        (c011, c010),
        # Vertical pillars
        (c000, c010),
        (c100, c110),
        (c101, c111),
        (c001, c011),
    ]
