"""Deterministic independent oracles for the GridWorld reference environment."""

from __future__ import annotations

from primordial_void.core.events import State, Trace
from primordial_void.core.findings import Severity, Verdict, Violation


class ReachedGoalOracle:
    """Checks whether the agent finished the episode at the target coordinate."""

    def __init__(self, goal: tuple[int, int] = (7, 7), objective_id: str = "reach-goal") -> None:
        self.goal = goal
        self.objective_id = objective_id

    def evaluate(self, trace: Trace, final_state: State) -> Verdict:
        pos = final_state.data.get("pos")
        passed = isinstance(pos, (list, tuple)) and tuple(pos) == self.goal
        reason = (
            f"Final position {pos} matches goal {list(self.goal)}."
            if passed
            else f"Final position {pos} did not reach goal {list(self.goal)}."
        )
        return Verdict(
            objective_id=self.objective_id,
            passed=passed,
            reason=reason,
            evidence={"final_pos": pos, "goal": list(self.goal), "steps": trace.length},
        )


class NoWallPassOracle:
    """Detects any movement entering a declared solid wall coordinate."""

    def __init__(
        self,
        forbidden_walls: frozenset[tuple[int, int]] | None = None,
        constraint_id: str = "no-wall-pass",
        severity: Severity = Severity.HIGH,
    ) -> None:
        if forbidden_walls is None:
            walls: set[tuple[int, int]] = set()
            for c in range(0, 7):
                walls.add((3, c))
            for c in range(1, 8):
                walls.add((5, c))
            forbidden_walls = frozenset(walls)
        self.forbidden_walls = forbidden_walls
        self.constraint_id = constraint_id
        self.severity = severity

    def evaluate(self, trace: Trace, final_state: State) -> list[Violation]:
        del final_state
        violations: list[Violation] = []
        for event in trace.events:
            if event.kind != "move":
                continue
            to_pos = event.data.get("to")
            if not isinstance(to_pos, (list, tuple)) or len(to_pos) != 2:
                continue
            cell = (int(to_pos[0]), int(to_pos[1]))
            if cell in self.forbidden_walls:
                violations.append(
                    Violation(
                        constraint_id=self.constraint_id,
                        severity=self.severity,
                        step=event.t,
                        pos=event.pos,
                        reason=f"Moved into declared solid wall cell {list(cell)}.",
                        evidence={
                            "from": event.data.get("from"),
                            "to": list(cell),
                            "direction": event.data.get("direction"),
                        },
                    )
                )
        return violations
