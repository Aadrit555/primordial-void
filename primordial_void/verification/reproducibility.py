"""Reproducibility / replay runner for findings.

Replays a saved finding's action sequence N times, evaluates independent
oracles on each replay, and reports `exact_match`, `partial_match`, or `failed`
with explicit `k/N` ratio and whether snapshot/restore or fresh reset was used.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from primordial_void.core.events import Trace
from primordial_void.core.findings import Finding, ReplayResult, ReplayStatus
from primordial_void.core.oracles import ConstraintOracle, ObjectiveOracle, evaluate_oracles
from primordial_void.verification.minimise import execute_action_sequence


def replay_finding(
    finding: Finding,
    system_factory: Callable[[], object],
    objective_oracle: ObjectiveOracle,
    constraint_oracles: Sequence[ConstraintOracle],
    *,
    attempts: int = 3,
    require_same_constraint_id: bool = True,
) -> ReplayResult:
    """Replay a finding's action sequence `attempts` times and classify reproducibility."""
    if attempts <= 0:
        return ReplayResult(status=ReplayStatus.NOT_RUN, reason="attempts must be > 0")

    actions = [step.action for step in finding.trace.steps]
    target_constraint = finding.violated_constraint_id
    if target_constraint is None and finding.constraint_violations:
        target_constraint = finding.constraint_violations[0].constraint_id

    succeeded = 0
    used_snapshot = False
    replay_traces: list[Trace] = []
    failure_reasons: list[str] = []

    for attempt_idx in range(attempts):
        system = system_factory()
        try:
            # Attempt snapshot only if adapter exposes a non-None snapshot after reset
            if attempt_idx == 0:
                system.reset(seed=finding.seed)  # type: ignore[attr-defined]
                snap = system.snapshot() if hasattr(system, "snapshot") else None
                used_snapshot = snap is not None
            trace = execute_action_sequence(system, actions, seed=finding.seed)
        except Exception as exc:  # noqa: BLE001
            failure_reasons.append(f"attempt {attempt_idx + 1}: {type(exc).__name__}: {exc}")
            continue
        finally:
            if hasattr(system, "close"):
                system.close()

        replay_traces.append(trace)
        verdict, violations, verified = evaluate_oracles(
            trace, objective_oracle, constraint_oracles
        )
        if not verified:
            failure_reasons.append(
                f"attempt {attempt_idx + 1}: task_success={verdict.passed}, "
                f"violations={len(violations)}"
            )
            continue

        if require_same_constraint_id and target_constraint is not None:
            if not any(v.constraint_id == target_constraint for v in violations):
                got_ids = sorted({v.constraint_id for v in violations})
                failure_reasons.append(
                    f"attempt {attempt_idx + 1}: expected constraint {target_constraint!r}, "
                    f"got {got_ids}"
                )
                continue

        succeeded += 1

    if succeeded == attempts:
        status = ReplayStatus.EXACT_MATCH
        reason = "All replay attempts reproduced task success and constraint violation."
    elif succeeded > 0:
        status = ReplayStatus.PARTIAL_MATCH
        reason = "; ".join(failure_reasons)
    else:
        status = ReplayStatus.FAILED
        reason = "; ".join(failure_reasons) or "No replay attempt reproduced the finding."

    mode_note = "snapshot/restore available" if used_snapshot else "replayed from fresh reset"
    full_reason = f"{reason} ({mode_note})"

    return ReplayResult(
        status=status,
        succeeded=succeeded,
        attempts=attempts,
        used_snapshot=used_snapshot,
        reason=full_reason,
        replay_traces=replay_traces,
    )
