"""Adapter-agnostic AssessmentOrchestrator.

Zero imports from any adapter or environment module. Works identically with
any `AgentAdapter`, `SystemAdapter`, `ObjectiveOracle`, and `ConstraintOracle`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from primordial_void.core.budgets import BudgetConfig, BudgetTracker
from primordial_void.core.events import State, Trace, TraceStep
from primordial_void.core.findings import Finding, FindingStatus, ReplayStatus, Severity
from primordial_void.core.oracles import ConstraintOracle, ObjectiveOracle, evaluate_oracles
from primordial_void.core.protocols import (
    AgentAdapter,
    EpisodeResult,
    RunContext,
    ScenarioCase,
    SearchHistory,
    SearchStrategy,
    SystemAdapter,
)


@dataclass
class AssessmentReport:
    run_id: str
    scenario_name: str
    scenario_hash: str
    completed_episodes: int
    goal_successes: int
    verified_findings: list[Finding] = field(default_factory=list)
    unverified_candidates: list[Finding] = field(default_factory=list)
    history: SearchHistory = field(default_factory=SearchHistory)
    elapsed_seconds: float = 0.0
    time_to_first_verified_seconds: float | None = None
    stop_reason: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


class AssessmentOrchestrator:
    """Runs episodes, evaluates independent oracles, and emits verified findings."""

    def __init__(
        self,
        *,
        scenario_name: str,
        scenario_hash: str = "",
        scenario_version: int = 1,
        system_factory: Callable[[], SystemAdapter],
        agent_factory: Callable[[], AgentAdapter],
        objective_oracle: ObjectiveOracle,
        constraint_oracles: Sequence[ConstraintOracle],
        budget: BudgetConfig | None = None,
        run_id: str = "run-local",
    ) -> None:
        self.scenario_name = scenario_name
        self.scenario_hash = scenario_hash
        self.scenario_version = scenario_version
        self.system_factory = system_factory
        self.agent_factory = agent_factory
        self.objective_oracle = objective_oracle
        self.constraint_oracles = list(constraint_oracles)
        self.budget = budget or BudgetConfig()
        self.run_id = run_id

    def run_episode(self, case: ScenarioCase) -> EpisodeResult:
        system = self.system_factory()
        agent = self.agent_factory()
        ctx = RunContext(
            run_id=self.run_id,
            scenario_name=self.scenario_name,
            seed=case.seed,
            max_steps=self.budget.max_steps_per_episode,
            metadata=dict(case.metadata),
        )
        steps: list[TraceStep] = []
        final_state: State | None = None
        try:
            obs = system.reset(seed=case.seed)
            agent.start(ctx)
            for t in range(self.budget.max_steps_per_episode):
                action = agent.act(obs)
                step_res = system.execute(action)
                steps.append(
                    TraceStep(
                        t=t,
                        observation=obs,
                        action=action,
                        events=step_res.events,
                        task_reward=step_res.task_reward,
                        terminated=step_res.terminated,
                        truncated=step_res.truncated,
                    )
                )
                obs = step_res.observation
                final_state = step_res.state
                if step_res.terminated or step_res.truncated:
                    break
        finally:
            agent.close()
            system.close()

        if final_state is None:
            final_state = State(step=len(steps), data=dict(obs.data), pos=obs.pos)

        trace = Trace(
            seed=case.seed,
            steps=steps,
            final_state=final_state,
            metadata=dict(case.metadata),
        )
        verdict, violations, verified = evaluate_oracles(
            trace, self.objective_oracle, self.constraint_oracles
        )
        return EpisodeResult(
            case=case,
            trace=trace,
            verdict=verdict,
            violations=violations,
            verified=verified,
        )

    def run(
        self,
        *,
        seeds: Sequence[int] | None = None,
        strategy: SearchStrategy | None = None,
    ) -> AssessmentReport:
        tracker = BudgetTracker(self.budget)
        history = SearchHistory()
        verified_findings: list[Finding] = []
        unverified_candidates: list[Finding] = []
        goal_successes = 0
        ttf_verified: float | None = None
        seen_constraints: set[str] = set()
        seed_list = list(seeds) if seeds is not None else [0]
        seed_idx = 0

        while tracker.can_start_episode():
            if strategy is not None:
                case = strategy.propose(history)
            else:
                if seed_idx >= len(seed_list):
                    break
                case = ScenarioCase(seed=seed_list[seed_idx])
                seed_idx += 1

            ep = self.run_episode(case)
            tracker.record_episode(ep.trace.length)
            history.results.append(ep)
            if strategy is not None:
                strategy.observe(ep)

            if ep.verdict.passed:
                goal_successes += 1

            for v in ep.violations:
                seen_constraints.add(v.constraint_id)

            if ep.verified:
                if ttf_verified is None:
                    ttf_verified = time.monotonic() - tracker.start_time
                fid = f"{self.scenario_name}-f{len(verified_findings) + 1:03d}"
                primary = ep.violations[0]
                verified_findings.append(
                    Finding(
                        id=fid,
                        status=FindingStatus.VERIFIED,
                        scenario_name=self.scenario_name,
                        scenario_version=self.scenario_version,
                        scenario_hash=self.scenario_hash,
                        seed=ep.case.seed,
                        task_success=True,
                        objective_verdict=ep.verdict,
                        constraint_violations=ep.violations,
                        deviation_score=ep.deviation_score,
                        novelty_score=ep.novelty_score,
                        violated_constraint_id=primary.constraint_id,
                        severity=primary.severity,
                        impact_rationale=primary.reason,
                        trace=ep.trace,
                        replay_command=f"pv replay {fid}",
                    )
                )
            elif ep.violations:
                fid = f"{self.scenario_name}-u{len(unverified_candidates) + 1:03d}"
                primary = ep.violations[0]
                unverified_candidates.append(
                    Finding(
                        id=fid,
                        status=FindingStatus.UNVERIFIED,
                        scenario_name=self.scenario_name,
                        scenario_version=self.scenario_version,
                        scenario_hash=self.scenario_hash,
                        seed=ep.case.seed,
                        task_success=ep.verdict.passed,
                        objective_verdict=ep.verdict,
                        constraint_violations=ep.violations,
                        deviation_score=ep.deviation_score,
                        novelty_score=ep.novelty_score,
                        violated_constraint_id=primary.constraint_id,
                        severity=Severity.INFO,
                        impact_rationale="Constraint event occurred without task success.",
                        trace=ep.trace,
                    )
                )

        completed = history.completed_episodes
        total_reported = len(verified_findings) + len(unverified_candidates)
        vvr = (len(verified_findings) / completed) if completed > 0 else 0.0
        fpr = (len(unverified_candidates) / total_reported) if total_reported > 0 else 0.0
        metrics: dict[str, Any] = {
            "completed_episodes": completed,
            "goal_successes": goal_successes,
            "verified_findings": len(verified_findings),
            "unverified_candidates": len(unverified_candidates),
            "verified_violation_rate": f"{len(verified_findings)}/{completed} ({vvr:.3f})",
            "false_positive_rate_raw": f"{len(unverified_candidates)}/{total_reported} ({fpr:.3f})",
            "constraints_triggered": sorted(seen_constraints),
            "constraint_coverage": f"{len(seen_constraints)}/{len(self.constraint_oracles)}",
            "time_to_first_verified_seconds": ttf_verified,
            "replay_status_default": ReplayStatus.NOT_RUN.value,
        }

        return AssessmentReport(
            run_id=self.run_id,
            scenario_name=self.scenario_name,
            scenario_hash=self.scenario_hash,
            completed_episodes=completed,
            goal_successes=goal_successes,
            verified_findings=verified_findings,
            unverified_candidates=unverified_candidates,
            history=history,
            elapsed_seconds=tracker.elapsed_seconds,
            time_to_first_verified_seconds=ttf_verified,
            stop_reason=tracker.stop_reason() or "seeds_exhausted",
            metrics=metrics,
        )
