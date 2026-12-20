"""Markdown report exporter for assessment runs and findings."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from primordial_void.core.findings import Finding


def render_markdown_report(
    findings: Sequence[Finding],
    metrics: dict[str, Any] | None = None,
    *,
    run_id: str = "",
) -> str:
    """Render an honest, evidence-backed Markdown summary report."""
    metrics = metrics or {}
    confirmed = [f for f in findings if f.is_confirmed_exploit]
    lines: list[str] = [
        f"# Primordial Void Assessment Report{f' ({run_id})' if run_id else ''}",
        "",
        "## Summary",
        "",
        f"- Total findings recorded: **{len(findings)}**",
        f"- Confirmed exploits (`verified`/`reproduced`/`regressed`): **{len(confirmed)}**",
    ]
    if metrics:
        lines.append("")
        lines.append("## Metrics")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|---|---|")
        for key in sorted(metrics):
            lines.append(f"| `{key}` | `{metrics[key]}` |")

    lines.append("")
    lines.append("## Findings")
    lines.append("")
    if not findings:
        lines.append("_No findings recorded._")
        return "\n".join(lines) + "\n"

    for f in findings:
        lines.append(f"### `{f.id}` — {f.status.value} ({f.severity.value})")
        lines.append("")
        lines.append(f"- Scenario: `{f.scenario_name}` (v{f.scenario_version}, seed `{f.seed}`)")
        lines.append(f"- Task success: `{f.task_success}` ({f.objective_verdict.reason})")
        lines.append(f"- Violated constraint: `{f.violated_constraint_id or 'none'}`")
        lines.append(f"- Replay: `{f.replay.status.value}` (`{f.replay.ratio_label}`)")
        if f.replay.reason:
            lines.append(f"- Replay note: {f.replay.reason}")
        if f.deviation_score is not None:
            lines.append(f"- Deviation score (search hint only): `{f.deviation_score:.4f}`")
        if f.replay_command:
            lines.append(f"- Replay command: `{f.replay_command}`")
        if f.suggested_remediation:
            lines.append(f"- Suggested remediation: {f.suggested_remediation}")
        lines.append("")

    return "\n".join(lines) + "\n"
