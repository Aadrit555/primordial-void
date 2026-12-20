"""Deterministic trace minimiser for verified findings.

Shrinks an action sequence using chunk-removal (delta debugging) while
requiring both objective success and the same declared constraint violation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from primordial_void.core.events import AgentAction, Trace, TraceStep
from primordial_void.core.oracles import ConstraintOracle, ObjectiveOracle, evaluate_oracles


def execute_action_sequence(
    system: object,
    actions: Sequence[AgentAction],
    seed: int,
) -> Trace:
    """Run a fixed action sequence from a fresh reset and return the recorded Trace."""
    obs = system.reset(seed=seed)  # type: ignore[attr-defined]
    steps: list[TraceStep] = []
    final_state = None
    for idx, action in enumerate(actions):
        res = system.execute(action)  # type: ignore[attr-defined]
        steps.append(
            TraceStep(
                t=idx,
                observation=obs,
                action=action,
                events=res.events,
                task_reward=res.task_reward,
                terminated=res.terminated,
                truncated=res.truncated,
            )
        )
        obs = res.observation
        final_state = res.state
        if res.terminated or res.truncated:
            break
    if final_state is None:
        from primordial_void.core.events import State

        final_state = State(step=0, data=dict(obs.data), pos=obs.pos)
    return Trace(seed=seed, steps=steps, final_state=final_state)


def minimise_actions(
    actions: Sequence[AgentAction],
    system_factory: Callable[[], object],
    objective_oracle: ObjectiveOracle,
    constraint_oracles: Sequence[ConstraintOracle],
    seed: int,
    required_constraint_id: str | None = None,
) -> tuple[list[AgentAction], Trace]:
    """Return the shortest subsequence of `actions` still reproducing the verified outcome."""
    best_actions = list(actions)
    sys_inst = system_factory()
    try:
        best_trace = execute_action_sequence(sys_inst, best_actions, seed)
    finally:
        if hasattr(sys_inst, "close"):
            sys_inst.close()

    def still_reproduces(candidate: list[AgentAction]) -> Trace | None:
        inst = system_factory()
        try:
            trace = execute_action_sequence(inst, candidate, seed)
        finally:
            if hasattr(inst, "close"):
                inst.close()
        verdict, violations, verified = evaluate_oracles(
            trace, objective_oracle, constraint_oracles
        )
        if not verified or not verdict.passed:
            return None
        if required_constraint_id is not None and not any(
            v.constraint_id == required_constraint_id for v in violations
        ):
            return None
        return trace

    # Verify baseline reproduces before attempting shrinkage
    if still_reproduces(best_actions) is None:
        return best_actions, best_trace

    chunk = max(1, len(best_actions) // 2)
    while chunk >= 1 and len(best_actions) > 1:
        improved = False
        idx = 0
        while idx < len(best_actions):
            end = min(len(best_actions), idx + chunk)
            candidate = best_actions[:idx] + best_actions[end:]
            if not candidate:
                idx += chunk
                continue
            cand_trace = still_reproduces(candidate)
            if cand_trace is not None:
                best_actions = candidate
                best_trace = cand_trace
                improved = True
            else:
                idx += chunk
        if not improved:
            chunk //= 2

    return best_actions, best_trace
