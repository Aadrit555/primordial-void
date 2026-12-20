"""Learned UCB1 bandit `SearchStrategy` keeping task success and violation separate.

Chooses among candidate search buckets (`normal`, `edge`, `adversarial`, `mutated`)
using separate measured statistics for:
  - `task_success_rate`
  - `violation_rate`
  - `verified_rate` (both true simultaneously)

Does not depend on PyTorch or replace task reward with deviation/surprisal.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from primordial_void.core.protocols import EpisodeResult, ScenarioCase, SearchHistory


@dataclass
class ArmStats:
    pulls: int = 0
    task_successes: int = 0
    violations: int = 0
    verified: int = 0

    @property
    def task_success_rate(self) -> float:
        return self.task_successes / self.pulls if self.pulls > 0 else 0.0

    @property
    def violation_rate(self) -> float:
        return self.violations / self.pulls if self.pulls > 0 else 0.0

    @property
    def verified_rate(self) -> float:
        return self.verified / self.pulls if self.pulls > 0 else 0.0


class LearnedBanditSearchStrategy:
    """UCB1 strategy prioritizing arms with highest verified task+violation yield."""

    def __init__(
        self,
        arms: Sequence[str] = ("normal", "edge", "adversarial", "mutated"),
        *,
        seed_start: int = 100,
        exploration_c: float = 0.7,
    ) -> None:
        if not arms:
            raise ValueError("arms must be non-empty")
        self.arms = list(arms)
        self.exploration_c = exploration_c
        self._next_seed = seed_start
        self.stats: dict[str, ArmStats] = {arm: ArmStats() for arm in self.arms}

    def _select_arm(self) -> str:
        # Ensure every arm is pulled at least once
        for arm in self.arms:
            if self.stats[arm].pulls == 0:
                return arm
        total_pulls = sum(s.pulls for s in self.stats.values())
        best_arm = self.arms[0]
        best_score = -1.0
        for arm in self.arms:
            st = self.stats[arm]
            # Separate objectives combined ONLY for search scheduling (never verification):
            exploit_val = (
                0.70 * st.verified_rate
                + 0.20 * st.task_success_rate
                + 0.10 * st.violation_rate
            )
            explore_bonus = self.exploration_c * math.sqrt(math.log(total_pulls) / st.pulls)
            score = exploit_val + explore_bonus
            if score > best_score:
                best_score = score
                best_arm = arm
        return best_arm

    def propose(self, history: SearchHistory) -> ScenarioCase:
        del history
        arm = self._select_arm()
        seed = self._next_seed
        self._next_seed += 1
        return ScenarioCase(seed=seed, metadata={"bucket": arm})

    def observe(self, result: EpisodeResult) -> None:
        arm = str(result.case.metadata.get("bucket", self.arms[0]))
        st = self.stats.setdefault(arm, ArmStats())
        st.pulls += 1
        if result.verdict.passed:
            st.task_successes += 1
        if result.violations:
            st.violations += 1
        if result.verified:
            st.verified += 1
