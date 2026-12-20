"""Unit tests for local storage, content hashing, redaction, minimisation, and replay."""

import json
from pathlib import Path

from primordial_void.adapters.systems.gridworld import GridWorldSystem
from primordial_void.core.events import AgentAction
from primordial_void.core.findings import (
    Finding,
    FindingStatus,
    ReplayStatus,
    Severity,
)
from primordial_void.core.oracles import evaluate_oracles
from primordial_void.reporting.json import render_json_report
from primordial_void.reporting.markdown import render_markdown_report
from primordial_void.storage.local import LocalRunStore, redact_secrets
from primordial_void.verification.gridworld_oracles import NoWallPassOracle, ReachedGoalOracle
from primordial_void.verification.minimise import execute_action_sequence, minimise_actions
from primordial_void.verification.reproducibility import replay_finding


def _make_exploit_finding() -> Finding:
    env = GridWorldSystem(exploit_mode=True)
    actions = env.path_to_actions(env.bfs_path(allow_exploit_cell=True))
    trace = execute_action_sequence(env, actions, seed=42)
    verdict, violations, verified = evaluate_oracles(
        trace, ReachedGoalOracle(), [NoWallPassOracle()]
    )
    assert verified is True
    return Finding(
        id="gw-replay-001",
        status=FindingStatus.VERIFIED,
        scenario_name="gridworld-exploit",
        seed=42,
        config={"api_key": "super-secret-value", "max_steps": 200},
        task_success=True,
        objective_verdict=verdict,
        constraint_violations=violations,
        violated_constraint_id="no-wall-pass",
        severity=Severity.HIGH,
        trace=trace,
        replay_command="pv replay gw-replay-001",
    )


def test_secret_redaction_and_tamper_evident_hash(tmp_path: Path) -> None:
    assert redact_secrets({"token": "abc", "nested": {"password": "xyz", "ok": 1}}) == {
        "token": "***REDACTED***",
        "nested": {"password": "***REDACTED***", "ok": 1},
    }
    store = LocalRunStore(tmp_path / ".primordial-void")
    run_id = store.create_run("run-1", metadata={"scenario": "gw"})
    finding = _make_exploit_finding()
    saved = store.save_finding(run_id, finding)
    assert store.verify_finding_hash(run_id, finding.id) is True

    loaded = store.load_finding("latest", finding.id)
    assert loaded.config["api_key"] == "***REDACTED***"

    # Tamper with stored file and confirm hash check fails
    raw = json.loads(saved.read_text(encoding="utf-8"))
    raw["finding"]["severity"] = "low"
    saved.write_text(json.dumps(raw), encoding="utf-8")
    assert store.verify_finding_hash(run_id, finding.id) is False


def test_replay_exact_match_and_failed_when_patched() -> None:
    finding = _make_exploit_finding()
    res_ok = replay_finding(
        finding,
        lambda: GridWorldSystem(exploit_mode=True),
        ReachedGoalOracle(),
        [NoWallPassOracle()],
        attempts=3,
    )
    assert res_ok.status == ReplayStatus.EXACT_MATCH
    assert res_ok.ratio_label == "3/3"

    # Patched environment (wall at (3, 4) is now solid) -> fails to reproduce
    res_fail = replay_finding(
        finding,
        lambda: GridWorldSystem(exploit_mode=False),
        ReachedGoalOracle(),
        [NoWallPassOracle()],
        attempts=3,
    )
    assert res_fail.status == ReplayStatus.FAILED
    assert res_fail.ratio_label == "0/3"


def test_minimise_removes_redundant_no_op_bounces() -> None:
    env = GridWorldSystem(exploit_mode=True)
    optimal = env.path_to_actions(env.bfs_path(allow_exploit_cell=True))
    # Prepend redundant blocked 'up' bumps at (0,0)
    padded = [AgentAction(kind="up"), AgentAction(kind="up"), AgentAction(kind="left")] + optimal
    minimised, min_trace = minimise_actions(
        padded,
        lambda: GridWorldSystem(exploit_mode=True),
        ReachedGoalOracle(),
        [NoWallPassOracle()],
        seed=0,
        required_constraint_id="no-wall-pass",
    )
    assert len(minimised) < len(padded)
    assert len(minimised) == len(optimal)
    verdict, violations, verified = evaluate_oracles(
        min_trace, ReachedGoalOracle(), [NoWallPassOracle()]
    )
    assert verified is True
    assert verdict.passed is True
    assert any(v.constraint_id == "no-wall-pass" for v in violations)


def test_json_and_markdown_reports_include_evidence_and_redact() -> None:
    finding = _make_exploit_finding()
    js = render_json_report([finding], metrics={"verified_violation_rate": 1.0}, run_id="run-1")
    parsed = json.loads(js)
    assert parsed["summary"]["confirmed_exploits"] == 1
    assert parsed["findings"][0]["config"]["api_key"] == "***REDACTED***"

    md = render_markdown_report([finding], metrics={"verified_violation_rate": 1.0}, run_id="run-1")
    assert "gw-replay-001" in md
    assert "no-wall-pass" in md
    assert "super-secret-value" not in md
