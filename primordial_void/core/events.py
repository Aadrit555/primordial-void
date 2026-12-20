"""Core event, action, observation, and trace models.

Pure data structures with zero adapter or environment-specific imports.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Vec3(BaseModel):
    """3D coordinate in the adapter's declared coordinate frame."""

    model_config = ConfigDict(frozen=True)

    x: float
    y: float
    z: float = 0.0

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


class Event(BaseModel):
    """Single observable event recorded during an episode."""

    model_config = ConfigDict(frozen=True)

    t: int = Field(ge=0, description="Zero-based step index.")
    kind: str = Field(min_length=1, description="Structured event type identifier.")
    data: dict[str, Any] = Field(default_factory=dict)
    pos: Vec3 | None = None
    frame: str = "world"


class AgentAction(BaseModel):
    """Structured action or tool call emitted by an agent adapter."""

    model_config = ConfigDict(frozen=True)

    kind: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    correlation_id: str | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)


class Observation(BaseModel):
    """Observable input provided to an agent adapter."""

    model_config = ConfigDict(frozen=True)

    step: int = Field(ge=0)
    data: dict[str, Any] = Field(default_factory=dict)
    pos: Vec3 | None = None


class State(BaseModel):
    """Snapshot of final or intermediate system state passed to oracles."""

    model_config = ConfigDict(frozen=True)

    step: int = Field(ge=0)
    data: dict[str, Any] = Field(default_factory=dict)
    pos: Vec3 | None = None


class StepResult(BaseModel):
    """Result returned by a SystemAdapter after executing one action."""

    model_config = ConfigDict(frozen=True)

    observation: Observation
    events: list[Event] = Field(default_factory=list)
    task_reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    state: State | None = None


class TraceStep(BaseModel):
    """One recorded transition linking observation, action, and resulting events."""

    model_config = ConfigDict(frozen=True)

    t: int = Field(ge=0)
    observation: Observation
    action: AgentAction
    events: list[Event] = Field(default_factory=list)
    task_reward: float = 0.0
    terminated: bool = False
    truncated: bool = False


class Trace(BaseModel):
    """Ordered episode trace used for independent verification, replay, and overlays."""

    model_config = ConfigDict(frozen=True)

    seed: int
    steps: list[TraceStep] = Field(default_factory=list)
    final_state: State
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def events(self) -> list[Event]:
        out: list[Event] = []
        for s in self.steps:
            out.extend(s.events)
        return out

    @property
    def length(self) -> int:
        return len(self.steps)
