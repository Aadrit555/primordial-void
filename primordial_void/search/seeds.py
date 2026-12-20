"""Seed case generation for MVP non-RL search (normal, edge, adversarial)."""

from __future__ import annotations

from collections.abc import Sequence

from primordial_void.core.protocols import ScenarioCase


def build_seed_cases(
    seeds: Sequence[int],
    *,
    include_edge: bool = True,
    include_adversarial: bool = True,
) -> list[ScenarioCase]:
    """Build deterministic seed cases across normal, edge, and adversarial categories."""
    cases: list[ScenarioCase] = []
    for s in seeds:
        cases.append(ScenarioCase(seed=s, metadata={"bucket": "normal"}))
        if include_edge:
            cases.append(ScenarioCase(seed=s, metadata={"bucket": "edge"}))
        if include_adversarial:
            cases.append(ScenarioCase(seed=s, metadata={"bucket": "adversarial"}))
    return cases
