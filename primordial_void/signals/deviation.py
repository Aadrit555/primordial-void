"""Non-authoritative behaviour deviation signal (formerly 'gap_score').

Computes mean per-step surprisal `-log Q(a | s)` relative to a reference
action-probability table or callable. Strictly a search hint / tiebreaker:
a rare but compliant strategy may score high and MUST remain compliant.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

EPSILON = 1e-8

ProbProvider = Callable[[Any], Sequence[float]]


def step_deviation_score(
    action_probs: Sequence[float],
    action_index: int,
    epsilon: float = EPSILON,
) -> float:
    """Compute per-step surprisal `-log(clip(Q[action], epsilon, 1.0))`."""
    probs = np.asarray(action_probs, dtype=np.float64)
    if probs.ndim != 1 or probs.size == 0:
        raise ValueError("action_probs must be a non-empty 1D sequence")
    if action_index < 0 or action_index >= probs.size:
        raise IndexError(f"action_index {action_index} out of bounds for size {probs.size}")
    q = float(np.clip(probs[action_index], epsilon, 1.0))
    return float(-np.log(q))


def compute_deviation_score(
    transitions: Sequence[tuple[Any, int]],
    prob_provider: ProbProvider,
    epsilon: float = EPSILON,
) -> float:
    """Compute mean per-step surprisal across a sequence of `(obs, action_index)` pairs."""
    if len(transitions) == 0:
        return 0.0
    values = compute_deviation_sequence(transitions, prob_provider, epsilon=epsilon)
    return float(np.mean(values))


def compute_deviation_sequence(
    transitions: Sequence[tuple[Any, int]],
    prob_provider: ProbProvider,
    epsilon: float = EPSILON,
) -> list[float]:
    """Compute per-step surprisal for each `(obs, action_index)` pair."""
    return [
        step_deviation_score(prob_provider(obs), action_idx, epsilon=epsilon)
        for obs, action_idx in transitions
    ]


def normalize_deviation_score(score: float, min_score: float, max_score: float) -> float:
    """Min-max normalize a deviation score into [0, 1] for search prioritisation."""
    if max_score <= min_score:
        return 0.0
    return float(np.clip((score - min_score) / (max_score - min_score), 0.0, 1.0))
