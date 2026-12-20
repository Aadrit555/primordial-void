"""Search ranking and deterministic seed/mutation scheduler.

Ranking order:
  1. Task-completing runs
  2. Among them, constraint-violating runs
  3. Cheaper (shorter trace) first
  4. Novelty / deviation strictly as tiebreak
"""

from __future__ import annotations

from collections.abc import Sequence

from primordial_void.core.protocols import EpisodeResult, ScenarioCase, SearchHistory


def episode_rank_key(result: EpisodeResult) -> tuple[int, int, int, float, float]:
    """Lower tuple sorts first (higher priority)."""
    return (
        0 if result.verdict.passed else 1,
        0 if len(result.violations) > 0 else 1,
        result.trace.length,
        -(result.novelty_score or 0.0),
        -(result.deviation_score or 0.0),
    )


def rank_episodes(results: Sequence[EpisodeResult]) -> list[EpisodeResult]:
    return sorted(results, key=episode_rank_key)


class SeededSearchScheduler:
    """Simple `SearchStrategy` cycling through seed cases then deterministic follow-up seeds."""

    def __init__(self, initial_cases: Sequence[ScenarioCase], seed_offset: int = 1000) -> None:
        self._queue: list[ScenarioCase] = list(initial_cases)
        self._next_seed = seed_offset
        self._observed: list[EpisodeResult] = []

    def propose(self, history: SearchHistory) -> ScenarioCase:
        del history
        if self._queue:
            return self._queue.pop(0)
        case = ScenarioCase(seed=self._next_seed, metadata={"bucket": "mutated"})
        self._next_seed += 1
        return case

    def observe(self, result: EpisodeResult) -> None:
        self._observed.append(result)
