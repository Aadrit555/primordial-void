"""Primordial Void CLI (`pv`).

Commands:
  pv init [--dir .]
  pv validate <scenario.yaml>
  pv assess --scenario <scenario.yaml> [--agent mod:fn] [--budget N] --confirm-authorized
  pv findings [--run latest]
  pv replay <finding-id> [--attempts N]
  pv show <finding-id> [--renderer svg] [--out path]
  pv export [--run latest] --format sarif|json|md [--out path]
  pv regression --baseline <dir> --scenario <scenario.yaml>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from primordial_void.adapters.agents.python_callable import PythonCallableAgentAdapter
from primordial_void.adapters.systems.gridworld import GridWorldSystem
from primordial_void.adapters.systems.resource_env import ResourceSystem
from primordial_void.core.budgets import BudgetConfig
from primordial_void.core.findings import FindingStatus
from primordial_void.core.runner import AssessmentOrchestrator
from primordial_void.core.scenario import ScenarioSpec, load_scenario, resolve_import_target
from primordial_void.regression.runner import run_regression_suite
from primordial_void.reporting.json import render_json_report
from primordial_void.reporting.markdown import render_markdown_report
from primordial_void.reporting.sarif import render_sarif_report
from primordial_void.storage.local import LocalRunStore
from primordial_void.verification.reproducibility import replay_finding
from primordial_void.visualization.overlay import build_overlay
from primordial_void.visualization.svg_renderer import render_svg

_STARTER_SCENARIO = """version: 1
name: gridworld-wall-pass
objective:
  id: reach-goal
  oracle: "primordial_void.verification.gridworld_oracles:ReachedGoalOracle"
constraints:
  - id: no-wall-pass
    description: "No movement may enter a declared solid wall cell."
    severity: high
    oracle: "primordial_void.verification.gridworld_oracles:NoWallPassOracle"
agent:
  adapter: python_callable
  target: "examples.agents.gridworld_demo_agent:exploit_agent"
system:
  adapter: gridworld
  params:
    exploit_mode: true
forbidden_zones:
  - min: [0, 3, 0]
    max: [6, 3, 1]
    label: "wall-row-3"
search:
  seeds: [11, 23]
  max_episodes: 10
  max_steps_per_episode: 100
  wall_clock_seconds: 60
  max_api_cost_usd: 0.0
replay:
  attempts: 3
  require_same_constraint_id: true
outputs: [json, markdown, overlay]
"""


def _build_system_factory(spec: ScenarioSpec) -> Any:
    adapter = spec.system.adapter
    params = dict(spec.system.params)
    if adapter == "gridworld":
        return lambda: GridWorldSystem(**params)
    if adapter == "resource":
        return lambda: ResourceSystem(**params)
    raise ValueError(f"Unsupported system adapter in CLI: {adapter!r}")


def _build_oracle(oracle_ref: str, params: dict[str, Any]) -> Any:
    obj = resolve_import_target(oracle_ref)
    if isinstance(obj, type):
        return obj(**params)
    return obj


def _cmd_init(args: argparse.Namespace) -> int:
    root = Path(args.dir)
    root.mkdir(parents=True, exist_ok=True)
    scenario_path = root / "scenario.yaml"
    if scenario_path.exists() and not args.force:
        print(f"Already exists: {scenario_path} (pass --force to overwrite)", file=sys.stderr)
        return 1
    scenario_path.write_text(_STARTER_SCENARIO, encoding="utf-8")
    print(f"Initialized starter scenario: {scenario_path}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    spec = load_scenario(args.scenario)
    print(
        f"VALID: {spec.name} (v{spec.version}, hash={spec.content_hash()[:12]}, "
        f"constraints={len(spec.constraints)}, seeds={len(spec.search.seeds)})"
    )
    return 0


def _cmd_assess(args: argparse.Namespace) -> int:
    if not args.confirm_authorized:
        print(
            "ERROR: Explicit authorisation required. Re-run with --confirm-authorized "
            "to confirm you own or are authorised to test this sandboxed target.",
            file=sys.stderr,
        )
        return 2

    spec = load_scenario(args.scenario)
    agent_target = args.agent or spec.agent.target
    if not agent_target:
        print(
            "ERROR: No agent target provided (--agent or scenario.agent.target).",
            file=sys.stderr,
        )
        return 2
    agent_fn = resolve_import_target(agent_target)
    system_factory = _build_system_factory(spec)
    obj_oracle = _build_oracle(spec.objective.oracle, spec.objective.params)
    con_oracles = [_build_oracle(c.oracle, c.params) for c in spec.constraints]

    max_eps = args.budget if args.budget is not None else spec.search.max_episodes
    budget = BudgetConfig(
        max_episodes=max_eps,
        max_steps_per_episode=spec.search.max_steps_per_episode,
        wall_clock_seconds=spec.search.wall_clock_seconds,
        max_api_cost_usd=spec.search.max_api_cost_usd,
    )

    store = LocalRunStore(args.store)
    run_id = store.create_run(
        metadata={
            "scenario_name": spec.name,
            "scenario_path": str(args.scenario),
            "scenario_hash": spec.content_hash(),
            "agent_target": agent_target,
            "system_adapter": spec.system.adapter,
            "budget": budget.model_dump(mode="json"),
        }
    )

    orch = AssessmentOrchestrator(
        scenario_name=spec.name,
        scenario_hash=spec.content_hash(),
        scenario_version=spec.version,
        system_factory=system_factory,
        agent_factory=lambda: PythonCallableAgentAdapter(agent_fn),
        objective_oracle=obj_oracle,
        constraint_oracles=con_oracles,
        budget=budget,
        run_id=run_id,
    )
    report = orch.run(seeds=spec.search.seeds)

    # Save verified findings with immediate replay verification
    for finding in report.verified_findings:
        replay = replay_finding(
            finding,
            system_factory,
            obj_oracle,
            con_oracles,
            attempts=spec.replay.attempts,
            require_same_constraint_id=spec.replay.require_same_constraint_id,
        )
        new_status = FindingStatus.REPRODUCED if replay.succeeded > 0 else finding.status
        updated = finding.model_copy(
            update={
                "status": new_status,
                "replay": replay,
                "overlay_primitives": [
                    p.model_dump(mode="json")
                    for p in build_overlay(
                        finding,
                        finding.trace,
                        scenario={"forbidden_zones": spec.forbidden_zones},
                    )
                ],
            }
        )
        store.save_finding(run_id, updated)

    store.save_metrics(run_id, report.metrics)
    print(f"Run complete: {run_id}")
    print(f"  Completed episodes : {report.completed_episodes}")
    print(f"  Goal successes     : {report.goal_successes}")
    print(f"  Verified findings  : {len(report.verified_findings)}")
    print(f"  VVR                : {report.metrics['verified_violation_rate']}")
    return 0


def _cmd_findings(args: argparse.Namespace) -> int:
    store = LocalRunStore(args.store)
    findings = store.list_findings(args.run)
    if not findings:
        print("No findings recorded.")
        return 0
    for f in findings:
        print(
            f"{f.id}\t{f.status.value}\t{f.severity.value}\t"
            f"constraint={f.violated_constraint_id}\treplay={f.replay.ratio_label}"
        )
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    store = LocalRunStore(args.store)
    run_id, finding = store.find_finding_across_runs(args.finding_id)
    meta_path = store.run_dir(run_id) / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    spec = load_scenario(meta["scenario_path"])
    system_factory = _build_system_factory(spec)
    obj_oracle = _build_oracle(spec.objective.oracle, spec.objective.params)
    con_oracles = [_build_oracle(c.oracle, c.params) for c in spec.constraints]

    result = replay_finding(
        finding,
        system_factory,
        obj_oracle,
        con_oracles,
        attempts=args.attempts,
        require_same_constraint_id=spec.replay.require_same_constraint_id,
    )
    print(f"{finding.id}: {result.status.value} ({result.ratio_label}) — {result.reason}")
    return 0 if result.succeeded > 0 else 1


def _cmd_show(args: argparse.Namespace) -> int:
    if args.renderer != "svg":
        print(
            f"Renderer {args.renderer!r} requires a live Minecraft server sidecar; "
            "use Paper /pv show <id> in-game or --renderer svg locally.",
            file=sys.stderr,
        )
        return 2
    store = LocalRunStore(args.store)
    run_id, finding = store.find_finding_across_runs(args.finding_id)
    meta_path = store.run_dir(run_id) / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    spec = load_scenario(meta["scenario_path"])

    prims = build_overlay(
        finding,
        finding.trace,
        scenario={"forbidden_zones": spec.forbidden_zones},
    )
    walls: frozenset[tuple[int, int]] = frozenset()
    grid_size = 8
    if spec.system.adapter == "gridworld":
        gw = GridWorldSystem(**dict(spec.system.params))
        walls = gw.walls
        grid_size = gw.size
    svg = render_svg(prims, grid_size=grid_size, walls=walls, title=f"Finding {finding.id}")
    out_path = (
        Path(args.out)
        if args.out
        else store.run_dir(run_id) / "overlays" / f"{finding.id}.svg"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote SVG overlay: {out_path}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    store = LocalRunStore(args.store)
    findings = store.list_findings(args.run)
    metrics = store.load_metrics(args.run)
    if args.format == "sarif":
        content = render_sarif_report(findings)
    elif args.format == "json":
        content = render_json_report(findings, metrics=metrics, run_id=args.run)
    else:
        content = render_markdown_report(findings, metrics=metrics, run_id=args.run)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")
        print(f"Exported {args.format} report: {out_path}")
    else:
        print(content, end="")
    return 0


def _cmd_regression(args: argparse.Namespace) -> int:
    baseline_store = LocalRunStore(args.baseline)
    baseline_findings = baseline_store.list_findings("latest")
    spec = load_scenario(args.scenario)
    system_factory = _build_system_factory(spec)
    obj_oracle = _build_oracle(spec.objective.oracle, spec.objective.params)
    con_oracles = [_build_oracle(c.oracle, c.params) for c in spec.constraints]

    outcomes = run_regression_suite(
        baseline_findings,
        system_factory,
        obj_oracle,
        con_oracles,
        attempts=spec.replay.attempts,
    )
    open_count = 0
    for o in outcomes:
        print(f"{o.baseline_id}\t{o.new_status.value}\t{o.ratio_label}\t{o.reason}")
        if o.new_status in {FindingStatus.REPRODUCED, FindingStatus.REGRESSED}:
            open_count += 1
    return 1 if open_count > 0 else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pv", description="Primordial Void CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create a starter scenario.yaml")
    p_init.add_argument("--dir", default=".")
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=_cmd_init)

    p_val = sub.add_parser("validate", help="Validate a scenario YAML file")
    p_val.add_argument("scenario")
    p_val.set_defaults(func=_cmd_validate)

    p_assess = sub.add_parser("assess", help="Run an assessment against a scenario")
    p_assess.add_argument("--scenario", required=True)
    p_assess.add_argument("--agent", default=None)
    p_assess.add_argument("--budget", type=int, default=None)
    p_assess.add_argument("--store", default=".primordial-void")
    p_assess.add_argument("--confirm-authorized", action="store_true")
    p_assess.set_defaults(func=_cmd_assess)

    p_find = sub.add_parser("findings", help="List recorded findings")
    p_find.add_argument("--run", default="latest")
    p_find.add_argument("--store", default=".primordial-void")
    p_find.set_defaults(func=_cmd_findings)

    p_rep = sub.add_parser("replay", help="Replay a recorded finding")
    p_rep.add_argument("finding_id")
    p_rep.add_argument("--attempts", type=int, default=3)
    p_rep.add_argument("--store", default=".primordial-void")
    p_rep.set_defaults(func=_cmd_replay)

    p_show = sub.add_parser("show", help="Render overlay for a finding")
    p_show.add_argument("finding_id")
    p_show.add_argument("--renderer", choices=["svg", "minecraft"], default="svg")
    p_show.add_argument("--out", default=None)
    p_show.add_argument("--store", default=".primordial-void")
    p_show.set_defaults(func=_cmd_show)

    p_exp = sub.add_parser("export", help="Export run report")
    p_exp.add_argument("--run", default="latest")
    p_exp.add_argument("--format", choices=["sarif", "json", "md"], required=True)
    p_exp.add_argument("--out", default=None)
    p_exp.add_argument("--store", default=".primordial-void")
    p_exp.set_defaults(func=_cmd_export)

    p_reg = sub.add_parser("regression", help="Re-run baseline findings against target scenario")
    p_reg.add_argument("--baseline", required=True)
    p_reg.add_argument("--scenario", required=True)
    p_reg.set_defaults(func=_cmd_regression)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
