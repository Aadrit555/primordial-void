"""Non-authoritative trajectory novelty signal (search priority / tiebreak only)."""

from __future__ import annotations

import hashlib
from collections import Counter

from primordial_void.core.events import Trace


def trace_signature(trace: Trace) -> str:
    """Hashable signature of action kinds and visited positions."""
    parts = [step.action.kind for step in trace.steps]
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]


class NoveltyTracker:
    """Tracks visit counts of trace signatures and scores rarity in (0, 1]."""

    def __init__(self) -> None:
        self._counts: Counter[str] = Counter()

    def score_and_record(self, trace: Trace) -> float:
        sig = trace_signature(trace)
        self._counts[sig] += 1
        return 1.0 / float(self._counts[sig])

    def score(self, trace: Trace) -> float:
        sig = trace_signature(trace)
        count = self._counts.get(sig, 0)
        return 1.0 / float(count + 1)
