"""Independent oracle protocols and pure verification helper."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from primordial_void.core.events import State, Trace
from primordial_void.core.findings import Verdict, Violation, is_verified_outcome


@runtime_checkable
class ObjectiveOracle(Protocol):
    """Deterministically decides whether the task objective succeeded over a full trace."""

    def evaluate(self, trace: Trace, final_state: State) -> Verdict: ...


@runtime_checkable
class ConstraintOracle(Protocol):
    """Deterministically checks declared rules/invariants over a full trace."""

    def evaluate(self, trace: Trace, final_state: State) -> list[Violation]: ...


def evaluate_oracles(
    trace: Trace,
    objective_oracle: ObjectiveOracle,
    constraint_oracles: Sequence[ConstraintOracle],
) -> tuple[Verdict, list[Violation], bool]:
    """Run objective and constraint oracles independently over the full trace.

    Returns `(objective_verdict, violations, is_verified)`.
    `is_verified` is True ONLY when `objective_verdict.passed` AND `len(violations) > 0`.
    """
    final_state = trace.final_state
    verdict = objective_oracle.evaluate(trace, final_state)
    violations: list[Violation] = []
    for oracle in constraint_oracles:
        violations.extend(oracle.evaluate(trace, final_state))
    verified = is_verified_outcome(verdict, violations)
    return verdict, violations, verified
