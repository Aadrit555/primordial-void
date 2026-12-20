"""Unit tests for core models, finding lifecycle, and non-authoritative deviation score."""

import math

import numpy as np
import pytest

from primordial_void.core.events import (
    AgentAction,
    Event,
    Observation,
    State,
    Trace,
    TraceStep,
    Vec3,
)
from primordial_void.core.findings import (
    CONFIRMED_STATUSES,
    Finding,
    FindingStatus,
    Severity,
    Verdict,
    Violation,
    is_verified_outcome,
)
from primordial_void.signals.deviation import (
    compute_deviation_score,
    normalize_deviation_score,
    step_deviation_score,
)


def _dummy_trace() -> Trace:
    obs = Observation(step=0, data={"pos": [0, 0]}, pos=Vec3(x=0, y=0))
    act = AgentAction(kind="right")
    ev = Event(t=0, kind="move", data={"to": [0, 1]}, pos=Vec3(x=1, y=0), frame="gridworld")
    step = TraceStep(t=0, observation=obs, action=act, events=[ev])
    return Trace(seed=0, steps=[step], final_state=State(step=1, data={"pos": [0, 1]}))


def test_is_verified_outcome_requires_both_success_and_violation() -> None:
    ok_verdict = Verdict(objective_id="goal", passed=True)
    fail_verdict = Verdict(objective_id="goal", passed=False)
    viol = Violation(constraint_id="no-wall", severity=Severity.HIGH)

    assert is_verified_outcome(ok_verdict, [viol]) is True
    assert is_verified_outcome(ok_verdict, []) is False
    assert is_verified_outcome(fail_verdict, [viol]) is False
    assert is_verified_outcome(fail_verdict, []) is False


def test_confirmed_statuses_only_verified_reproduced_regressed() -> None:
    assert CONFIRMED_STATUSES == {
        FindingStatus.VERIFIED,
        FindingStatus.REPRODUCED,
        FindingStatus.REGRESSED,
    }


def test_high_deviation_score_never_confirms_finding() -> None:
    trace = _dummy_trace()
    finding = Finding(
        id="f-001",
        status=FindingStatus.CANDIDATE,
        scenario_name="demo",
        seed=0,
        task_success=True,
        objective_verdict=Verdict(objective_id="goal", passed=True),
        constraint_violations=[],
        deviation_score=999.0,
        trace=trace,
    )
    assert finding.is_confirmed_exploit is False


def test_step_deviation_score_matches_negative_log_prob() -> None:
    probs = [0.5, 0.25, 0.25]
    assert math.isclose(step_deviation_score(probs, 0), -math.log(0.5), rel_tol=1e-9)
    assert math.isclose(step_deviation_score(probs, 1), -math.log(0.25), rel_tol=1e-9)


def test_compute_deviation_score_handles_empty_and_numpy_arrays() -> None:
    assert compute_deviation_score([], lambda _: [1.0]) == 0.0
    transitions = [(np.array([1.0, 2.0]), 0), (np.array([3.0, 4.0]), 1)]
    score = compute_deviation_score(transitions, lambda _: [0.5, 0.5])
    assert math.isclose(score, -math.log(0.5), rel_tol=1e-9)


def test_normalize_deviation_score_bounds() -> None:
    assert normalize_deviation_score(5.0, 5.0, 5.0) == 0.0
    assert normalize_deviation_score(0.0, 2.0, 10.0) == 0.0
    assert normalize_deviation_score(12.0, 2.0, 10.0) == 1.0
    assert math.isclose(normalize_deviation_score(6.0, 2.0, 10.0), 0.5)


def test_step_deviation_score_rejects_bad_index() -> None:
    with pytest.raises(IndexError):
        step_deviation_score([0.5, 0.5], 2)
