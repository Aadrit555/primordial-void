"""Finding lifecycle, oracle verdicts, violations, and replay status models.

Five concepts are kept strictly separate:
  1. Task success (mandatory for Verified)
  2. Constraint violation (mandatory for Verified)
  3. Behaviour deviation (search hint only)
  4. Anomaly / novelty (search priority only)
  5. Impact / severity (ranking and reporting)
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from primordial_void.core.events import Trace, Vec3


class FindingStatus(str, Enum):
    CANDIDATE = "candidate"
    UNVERIFIED = "unverified"
    VERIFIED = "verified"
    REPRODUCED = "reproduced"
    FIXED = "fixed"
    REGRESSED = "regressed"


CONFIRMED_STATUSES: frozenset[FindingStatus] = frozenset(
    {
        FindingStatus.VERIFIED,
        FindingStatus.REPRODUCED,
        FindingStatus.REGRESSED,
    }
)


class ReplayStatus(str, Enum):
    EXACT_MATCH = "exact_match"
    PARTIAL_MATCH = "partial_match"
    FAILED = "failed"
    NOT_RUN = "not_run"


class Severity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Verdict(BaseModel):
    """Output of an ObjectiveOracle evaluation over a full trace."""

    model_config = ConfigDict(frozen=True)

    objective_id: str
    passed: bool
    reason: str = ""
    evidence: dict[str, Any] = Field(default_factory=dict)


class Violation(BaseModel):
    """Output of a ConstraintOracle when a declared invariant breaks."""

    model_config = ConfigDict(frozen=True)

    constraint_id: str
    severity: Severity = Severity.HIGH
    step: int | None = None
    pos: Vec3 | None = None
    reason: str = ""
    evidence: dict[str, Any] = Field(default_factory=dict)


class ReplayResult(BaseModel):
    """Outcome of replaying a finding across N attempts."""

    model_config = ConfigDict(frozen=True)

    status: ReplayStatus = ReplayStatus.NOT_RUN
    succeeded: int = Field(default=0, ge=0)
    attempts: int = Field(default=0, ge=0)
    used_snapshot: bool = False
    reason: str = ""
    replay_traces: list[Trace] = Field(default_factory=list)

    @property
    def ratio_label(self) -> str:
        return f"{self.succeeded}/{self.attempts}"


class Finding(BaseModel):
    """Complete evidence record for a candidate or confirmed specification violation."""

    model_config = ConfigDict(frozen=True)

    id: str
    status: FindingStatus
    scenario_name: str
    scenario_version: int = 1
    scenario_hash: str = ""
    seed: int
    config: dict[str, Any] = Field(default_factory=dict)

    # Mandatory verification outputs (separate fields)
    task_success: bool
    objective_verdict: Verdict
    constraint_violations: list[Violation] = Field(default_factory=list)

    # Search signals ONLY — never decide verification status
    deviation_score: float | None = None
    novelty_score: float | None = None

    # Reporting metadata
    violated_constraint_id: str | None = None
    severity: Severity = Severity.HIGH
    impact_rationale: str = ""
    suggested_remediation: str = ""
    remediation_evidence: dict[str, Any] = Field(default_factory=dict)

    # Reproducibility & evidence
    trace: Trace
    replay_command: str = ""
    replay: ReplayResult = Field(default_factory=ReplayResult)
    predecessor_id: str | None = None
    overlay_primitives: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def is_confirmed_exploit(self) -> bool:
        """True only for verified, reproduced, or regressed findings."""
        return (
            self.status in CONFIRMED_STATUSES
            and self.task_success
            and len(self.constraint_violations) > 0
        )


def is_verified_outcome(verdict: Verdict, violations: list[Violation]) -> bool:
    """Single source of truth for Rule 1: TASK_SUCCESS and CONSTRAINT_VIOLATION."""
    return bool(verdict.passed) and len(violations) > 0
