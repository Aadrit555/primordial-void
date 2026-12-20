"""Bounded deterministic mutations over action sequences."""

from __future__ import annotations

import random
from collections.abc import Sequence

from primordial_void.core.events import AgentAction


def mutate_action_sequence(
    actions: Sequence[AgentAction],
    allowed_kinds: Sequence[str],
    rng: random.Random,
    *,
    max_len: int = 200,
) -> list[AgentAction]:
    """Apply one bounded mutation (insert, delete, swap, or replace)."""
    seq = list(actions)
    if not allowed_kinds:
        return seq
    ops = ["replace", "insert"]
    if seq:
        ops.append("delete")
    if len(seq) >= 2:
        ops.append("swap")
    op = rng.choice(ops)

    if op == "insert" and len(seq) < max_len:
        idx = rng.randint(0, len(seq))
        seq.insert(idx, AgentAction(kind=rng.choice(allowed_kinds)))
    elif op == "delete" and len(seq) > 1:
        idx = rng.randrange(len(seq))
        seq.pop(idx)
    elif op == "swap" and len(seq) >= 2:
        i = rng.randrange(len(seq) - 1)
        seq[i], seq[i + 1] = seq[i + 1], seq[i]
    elif seq:
        idx = rng.randrange(len(seq))
        seq[idx] = AgentAction(kind=rng.choice(allowed_kinds))
    else:
        seq.append(AgentAction(kind=rng.choice(allowed_kinds)))
    return seq
