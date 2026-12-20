"""Regression comparison runner linking fixed and regressed findings to predecessors."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from primordial_void.core.findings import Finding, FindingStatus, ReplayStatus
from primordial_void.core.oracles import ConstraintOracle, ObjectiveOracle
from primordial_void.verification.reproducibility import replay_finding


@dataclass(frozen=True)
class RegressionOutcome:
    baseline_id: str
    new_status: FindingStatus
    replay_status: ReplayStatus
    ratio_label: str
    reason: str
    predecessor_id: str


def run_regression_suite(
    baseline_findings: Sequence[Finding],
    system_factory: Callable[[], object],
    objective_oracle: ObjectiveOracle,
    constraint_oracles: Sequence[ConstraintOracle],
    *,
    attempts: int = 3,
) -> list[RegressionOutcome]:
    """Re-run each baseline confirmed finding and report fixed vs regressed."""
    outcomes: list[RegressionOutcome] = []
    for finding in baseline_findings:
        replay = replay_finding(
            finding,
            system_factory,
            objective_oracle,
            constraint_oracles,
            attempts=attempts,
            require_same_constraint_id=True,
        )
        if replay.succeeded == 0:
            new_status = FindingStatus.FIXED
        else:
            new_status = (
                FindingStatus.REGRESSED
                if finding.status == FindingStatus.FIXED
                else FindingStatus.REPRODUCED
            )
        outcomes.append(
            RegressionOutcome(
                baseline_id=finding.id,
                new_status=new_status,
                replay_status=replay.status,
                ratio_label=replay.ratio_label,
                reason=replay.reason,
                predecessor_id=finding.id,
            )
        )
    return outcomes
