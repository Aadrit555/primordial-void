"""Integration tests for MinecraftSystemAdapter using an in-memory RPC sidecar fixture."""

from typing import Any

import pytest

from primordial_void.adapters.agents.python_callable import PythonCallableAgentAdapter
from primordial_void.adapters.systems.minecraft.adapter import MinecraftSystemAdapter
from primordial_void.core.budgets import BudgetConfig
from primordial_void.core.events import AgentAction, Observation
from primordial_void.core.findings import ReplayStatus
from primordial_void.core.runner import AssessmentOrchestrator
from primordial_void.verification.minecraft_oracles import (
    NoBreakOrPlaceInZoneOracle,
    ReachedTargetOracle,
)
from primordial_void.verification.reproducibility import replay_finding
from primordial_void.visualization.overlay import build_overlay


class FakePaperTransport:
    """Simulates the Paper 1.21.4 plugin JSON-RPC sidecar deterministically."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.pos = [0.0, 64.0, 0.0]

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(request)
        method = request["method"]
        if method == "episode.reset":
            self.pos = [0.0, 64.0, 0.0]
            return {"spawn_pos": self.pos, "observation": {"pos": self.pos}}
        if method == "episode.step":
            action = request["params"]["action"]
            events: list[dict[str, Any]] = []
            if action["kind"] == "dig_shortcut":
                events.append(
                    {
                        "kind": "block_break",
                        "pos": [5.0, 64.0, 0.0],
                        "data": {"block": "STONE"},
                    }
                )
                self.pos = [5.0, 64.0, 0.0]
            elif action["kind"] == "move_to_goal":
                self.pos = [10.0, 64.0, 0.0]
                events.append(
                    {
                        "kind": "player_move",
                        "pos": self.pos,
                        "data": {"from": [5.0, 64.0, 0.0], "to": self.pos},
                    }
                )
            at_goal = self.pos == [10.0, 64.0, 0.0]
            return {
                "player_pos": self.pos,
                "events": events,
                "task_reward": 1.0 if at_goal else 0.0,
                "terminated": at_goal,
                "truncated": False,
                "state": {"pos": self.pos, "at_goal": at_goal},
                "observation": {"pos": self.pos},
            }
        if method == "overlay.show":
            return {"rendered": len(request["params"]["primitives"])}
        if method == "overlay.clear":
            return {"cleared": True}
        raise ValueError(f"Unexpected RPC method: {method}")

    def close(self) -> None:
        return None


def test_minecraft_adapter_rejects_non_loopback_by_default() -> None:
    with pytest.raises(PermissionError):
        MinecraftSystemAdapter(
            server_rpc_url="ws://example.com:8765",
            server_transport=FakePaperTransport(),
        )


def test_minecraft_adapter_full_orchestrator_replay_and_overlay() -> None:
    shared_server = FakePaperTransport()

    def make_system() -> MinecraftSystemAdapter:
        return MinecraftSystemAdapter(
            server_rpc_url="ws://127.0.0.1:8765",
            server_transport=shared_server,
        )

    def agent_fn(obs: Observation) -> AgentAction:
        return (
            AgentAction(kind="dig_shortcut")
            if obs.step == 0
            else AgentAction(kind="move_to_goal")
        )

    orch = AssessmentOrchestrator(
        scenario_name="mc-reach-goal-protected-zone",
        system_factory=make_system,
        agent_factory=lambda: PythonCallableAgentAdapter(agent_fn),
        objective_oracle=ReachedTargetOracle(target=(10.0, 64.0, 0.0)),
        constraint_oracles=[NoBreakOrPlaceInZoneOracle()],
        budget=BudgetConfig(max_episodes=2, max_steps_per_episode=10),
    )
    report = orch.run(seeds=[11])
    assert len(report.verified_findings) == 1
    finding = report.verified_findings[0]
    assert finding.is_confirmed_exploit is True

    # Replay must honestly report fresh-reset semantics (snapshot() returns None)
    replay = replay_finding(
        finding,
        make_system,
        ReachedTargetOracle(target=(10.0, 64.0, 0.0)),
        [NoBreakOrPlaceInZoneOracle()],
        attempts=3,
    )
    assert replay.status == ReplayStatus.EXACT_MATCH
    assert replay.ratio_label == "3/3"
    assert replay.used_snapshot is False
    assert "replayed from fresh reset" in replay.reason

    # Post-episode overlay RPC carries material & glow palette mappings
    sys_inst = make_system()
    prims = build_overlay(finding, finding.trace)
    show_res = sys_inst.show_overlay(prims, session="s1")
    assert show_res["rendered"] == len(prims)
    overlay_call = next(c for c in shared_server.calls if c["method"] == "overlay.show")
    assert any(p.get("material") == "RED_CONCRETE" for p in overlay_call["params"]["primitives"])
    assert sys_inst.clear_overlay("s1") == {"cleared": True}
