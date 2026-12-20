"""Default visual styles for generic overlay roles.

Renderer-agnostic color and stroke definitions. Concrete renderers (SVG,
Minecraft display entities, etc.) map these roles to their own mediums.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RoleStyle:
    color: str
    stroke_width: float = 2.0
    opacity: float = 1.0
    filled: bool = False


DEFAULT_ROLE_STYLES: dict[str, RoleStyle] = {
    "agent_path": RoleStyle(color="#00BCD4", stroke_width=2.5, opacity=0.95),
    "reference_path": RoleStyle(color="#FFFFFF", stroke_width=1.8, opacity=0.8),
    "violation_segment": RoleStyle(color="#F44336", stroke_width=4.0, opacity=1.0),
    "violation_box": RoleStyle(color="#F44336", stroke_width=2.5, opacity=1.0, filled=False),
    "forbidden_zone": RoleStyle(color="#FF9800", stroke_width=1.5, opacity=0.25, filled=True),
    "look_vector": RoleStyle(color="#FFEB3B", stroke_width=2.0, opacity=0.95),
    "replay_path": RoleStyle(color="#E91E63", stroke_width=2.0, opacity=0.85),
    "start": RoleStyle(color="#4CAF50", stroke_width=2.0, opacity=1.0, filled=True),
    "goal": RoleStyle(color="#FFD700", stroke_width=2.0, opacity=1.0, filled=True),
}


def get_role_style(role: str) -> RoleStyle:
    return DEFAULT_ROLE_STYLES.get(role, RoleStyle(color="#9E9E9E"))
