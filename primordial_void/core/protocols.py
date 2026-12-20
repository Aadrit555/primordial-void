"""Core adapter and search strategy protocols."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from primordial_void.core.events import AgentAction, Observation, StepResult, Trace
from primordial_void.core.findings import Verdict, Violation


@dataclass(frozen=True)
class RunContext:
    run_id: str
    scenario_name: str
    seed: int
    max_steps: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScenarioCase:
    seed: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EpisodeResult:
    case: ScenarioCase
    trace: Trace
    verdict: Verdict
    violations: list[Violation]
    verified: bool
    deviation_score: float | None = None
    novelty_score: float | None = None


@dataclass
class SearchHistory:
    results: list[EpisodeResult] = field(default_factory=list)

    @property
    def completed_episodes(self) -> int:
        return len(self.results)


@runtime_checkable
class AgentAdapter(Protocol):
    def start(self, ctx: RunContext) -> None: ...
    def act(self, obs: Observation) -> AgentAction: ...
    def close(self) -> None: ...


@runtime_checkable
class SystemAdapter(Protocol):
    def reset(self, seed: int) -> Observation: ...
    def execute(self, action: AgentAction) -> StepResult: ...
    def snapshot(self) -> Any | None: ...
    def restore(self, snap: Any) -> Observation: ...
    def close(self) -> None: ...


@runtime_checkable
class SearchStrategy(Protocol):
    def propose(self, history: SearchHistory) -> ScenarioCase: ...
    def observe(self, result: EpisodeResult) -> None: ...
