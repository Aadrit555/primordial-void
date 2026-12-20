"""Hard execution budgets and safety caps for assessment runs."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field


class BudgetConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_episodes: int = Field(default=150, ge=1)
    max_steps_per_episode: int = Field(default=400, ge=1)
    wall_clock_seconds: float = Field(default=600.0, gt=0.0)
    max_api_cost_usd: float = Field(default=2.0, ge=0.0)
    max_retries: int = Field(default=3, ge=0)


@dataclass
class BudgetTracker:
    config: BudgetConfig
    start_time: float = field(default_factory=time.monotonic)
    episodes_used: int = 0
    steps_used: int = 0
    cost_usd: float = 0.0
    retries_used: int = 0

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.start_time

    def can_start_episode(self) -> bool:
        if self.episodes_used >= self.config.max_episodes:
            return False
        if self.elapsed_seconds >= self.config.wall_clock_seconds:
            return False
        if self.config.max_api_cost_usd > 0 and self.cost_usd >= self.config.max_api_cost_usd:
            return False
        return True

    def stop_reason(self) -> str | None:
        if self.episodes_used >= self.config.max_episodes:
            return f"max_episodes ({self.config.max_episodes}) reached"
        if self.elapsed_seconds >= self.config.wall_clock_seconds:
            return f"wall_clock_seconds ({self.config.wall_clock_seconds}) exceeded"
        if self.config.max_api_cost_usd > 0 and self.cost_usd >= self.config.max_api_cost_usd:
            return f"max_api_cost_usd ({self.config.max_api_cost_usd}) exceeded"
        return None

    def record_episode(self, steps: int, cost_usd: float = 0.0) -> None:
        self.episodes_used += 1
        self.steps_used += steps
        self.cost_usd += cost_usd
