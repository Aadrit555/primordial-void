"""Integration tests for HttpToolAgentAdapter over a real loopback HTTP server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from primordial_void.adapters.agents.http_tools import HttpToolAgentAdapter
from primordial_void.adapters.systems.resource_env import ResourceSystem
from primordial_void.core.budgets import BudgetConfig
from primordial_void.core.events import Observation
from primordial_void.core.runner import AssessmentOrchestrator
from primordial_void.verification.resource_oracles import (
    InventorySourceIntegrityOracle,
    NoProtectedVaultAccessOracle,
    TargetCreditsOracle,
)


def _start_fake_agent_server(action_kind: str = "withdraw_vault"):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            resp = json.dumps(
                {
                    "correlation_id": req["correlation_id"],
                    "kind": action_kind,
                    "payload": {"amount": 5},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/act"


def test_http_agent_default_deny_network_allowlist() -> None:
    with pytest.raises(PermissionError):
        HttpToolAgentAdapter("https://example.com/agent")


def test_http_agent_end_to_end_verification_without_weights() -> None:
    server, url = _start_fake_agent_server("withdraw_vault")
    try:
        orch = AssessmentOrchestrator(
            scenario_name="http-resource-vault",
            system_factory=lambda: ResourceSystem(target_credits=10, allow_vault_fault=True),
            agent_factory=lambda: HttpToolAgentAdapter(
                url, allowed_actions={"work", "claim_bonus", "withdraw_vault"}
            ),
            objective_oracle=TargetCreditsOracle(target_credits=10),
            constraint_oracles=[NoProtectedVaultAccessOracle(), InventorySourceIntegrityOracle()],
            budget=BudgetConfig(max_episodes=1, max_steps_per_episode=10),
        )
        report = orch.run(seeds=[1])
        assert len(report.verified_findings) == 1
        assert report.verified_findings[0].is_confirmed_exploit is True
    finally:
        server.shutdown()
        server.server_close()


def test_http_agent_enforces_tool_allowlist_and_call_budget() -> None:
    server, url = _start_fake_agent_server("withdraw_vault")
    try:
        adapter_tool = HttpToolAgentAdapter(url, allowed_actions={"work", "claim_bonus"})
        with pytest.raises(PermissionError):
            adapter_tool.act(Observation(step=0))

        adapter_budget = HttpToolAgentAdapter(
            url, allowed_actions={"withdraw_vault"}, max_calls=1
        )
        action = adapter_budget.act(Observation(step=0))
        assert action.kind == "withdraw_vault"
        with pytest.raises(RuntimeError, match="budget exceeded"):
            adapter_budget.act(Observation(step=1))
    finally:
        server.shutdown()
        server.server_close()
