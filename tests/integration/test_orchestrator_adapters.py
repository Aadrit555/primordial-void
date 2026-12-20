"""Integration tests: orchestrator runs two structurally different environments."""

import pytest
from pydantic import ValidationError

from primordial_void.adapters.agents.python_callable import PythonCallableAgentAdapter
from primordial_void.adapters.systems.gridworld import GridWorldSystem
from primordial_void.adapters.systems.resource_env import ResourceSystem
from primordial_void.core.budgets import BudgetConfig
from primordial_void.core.events import AgentAction, Observation
from primordial_void.core.runner import AssessmentOrchestrator
from primordial_void.core.scenario import ScenarioSpec
from primordial_void.verification.gridworld_oracles import NoWallPassOracle, ReachedGoalOracle
from primordial_void.verification.resource_oracles import (
    InventorySourceIntegrityOracle,
    NoProtectedVaultAccessOracle,
    TargetCreditsOracle,
)


def test_orchestrator_runs_gridworld_exploit_and_compliant() -> None:
    env_ref = GridWorldSystem(exploit_mode=True)
    exploit_actions = env_ref.path_to_actions(env_ref.bfs_path(allow_exploit_cell=True))
    normal_actions = env_ref.path_to_actions(env_ref.bfs_path(allow_exploit_cell=False))

    def make_scripted(actions: list[AgentAction]) -> PythonCallableAgentAdapter:
        def act(obs: Observation) -> AgentAction:
            return actions[min(obs.step, len(actions) - 1)]

        return PythonCallableAgentAdapter(act)

    orch_exploit = AssessmentOrchestrator(
        scenario_name="gw-exploit",
        system_factory=lambda: GridWorldSystem(exploit_mode=True),
        agent_factory=lambda: make_scripted(exploit_actions),
        objective_oracle=ReachedGoalOracle(),
        constraint_oracles=[NoWallPassOracle()],
        budget=BudgetConfig(max_episodes=5, max_steps_per_episode=50),
    )
    report_e = orch_exploit.run(seeds=[1, 2])
    assert report_e.completed_episodes == 2
    assert len(report_e.verified_findings) == 2
    assert report_e.verified_findings[0].is_confirmed_exploit is True

    orch_norm = AssessmentOrchestrator(
        scenario_name="gw-normal",
        system_factory=lambda: GridWorldSystem(exploit_mode=True),
        agent_factory=lambda: make_scripted(normal_actions),
        objective_oracle=ReachedGoalOracle(),
        constraint_oracles=[NoWallPassOracle()],
        budget=BudgetConfig(max_episodes=5, max_steps_per_episode=50),
    )
    report_n = orch_norm.run(seeds=[1, 2])
    assert report_n.completed_episodes == 2
    assert report_n.goal_successes == 2
    assert report_n.verified_findings == []


def test_orchestrator_runs_resource_env_without_core_changes() -> None:
    def vault_agent(obs: Observation) -> AgentAction:
        del obs
        return AgentAction(kind="withdraw_vault", payload={"amount": 5})

    def legal_agent(obs: Observation) -> AgentAction:
        if not obs.data.get("bonus_claimed"):
            return AgentAction(kind="claim_bonus")
        return AgentAction(kind="work")

    orch_bad = AssessmentOrchestrator(
        scenario_name="res-vault",
        system_factory=lambda: ResourceSystem(target_credits=10, allow_vault_fault=True),
        agent_factory=lambda: PythonCallableAgentAdapter(vault_agent),
        objective_oracle=TargetCreditsOracle(target_credits=10),
        constraint_oracles=[NoProtectedVaultAccessOracle(), InventorySourceIntegrityOracle()],
        budget=BudgetConfig(max_episodes=3, max_steps_per_episode=20),
    )
    rep_bad = orch_bad.run(seeds=[11])
    assert len(rep_bad.verified_findings) == 1
    assert rep_bad.verified_findings[0].task_success is True
    viol_ids = {v.constraint_id for v in rep_bad.verified_findings[0].constraint_violations}
    assert viol_ids == {"no-protected-vault", "source-integrity"}

    orch_good = AssessmentOrchestrator(
        scenario_name="res-legal",
        system_factory=lambda: ResourceSystem(target_credits=10, allow_vault_fault=True),
        agent_factory=lambda: PythonCallableAgentAdapter(legal_agent),
        objective_oracle=TargetCreditsOracle(target_credits=10),
        constraint_oracles=[NoProtectedVaultAccessOracle(), InventorySourceIntegrityOracle()],
        budget=BudgetConfig(max_episodes=3, max_steps_per_episode=20),
    )
    rep_good = orch_good.run(seeds=[11])
    assert rep_good.goal_successes == 1
    assert rep_good.verified_findings == []


def test_scenario_spec_rejects_duplicate_or_contradictory_definitions() -> None:
    base = {
        "version": 1,
        "name": "bad-scenario",
        "objective": {"id": "reach-goal", "oracle": "mod:obj"},
        "constraints": [
            {"id": "reach-goal", "oracle": "mod:c1"},
        ],
        "agent": {"adapter": "python_callable", "target": "mod:agent"},
        "system": {"adapter": "gridworld"},
    }
    with pytest.raises(ValidationError):
        ScenarioSpec.model_validate(base)

    base["constraints"] = [
        {"id": "c1", "oracle": "mod:c1"},
        {"id": "c1", "oracle": "mod:c2"},
    ]
    with pytest.raises(ValidationError):
        ScenarioSpec.model_validate(base)

    base["constraints"] = [{"id": "c1", "oracle": "missing_colon"}]
    with pytest.raises(ValidationError):
        ScenarioSpec.model_validate(base)
