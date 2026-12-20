"""SARIF 2.1.0 report exporter for confirmed Primordial Void findings."""

from __future__ import annotations

import json
from collections.abc import Sequence

from primordial_void.core.findings import Finding, Severity

_SEVERITY_TO_LEVEL: dict[Severity, str] = {
    Severity.CRITICAL: "error",
    Severity.HIGH: "error",
    Severity.MEDIUM: "warning",
    Severity.LOW: "note",
    Severity.INFO: "note",
}


def render_sarif_report(findings: Sequence[Finding], *, tool_version: str = "0.2.0") -> str:
    """Export findings to SARIF 2.1.0 JSON."""
    rules: dict[str, dict[str, object]] = {}
    results: list[dict[str, object]] = []

    for f in findings:
        rule_id = f.violated_constraint_id or f.scenario_name
        if rule_id not in rules:
            rules[rule_id] = {
                "id": rule_id,
                "shortDescription": {"text": f"Constraint violation: {rule_id}"},
            }
        results.append(
            {
                "ruleId": rule_id,
                "level": _SEVERITY_TO_LEVEL.get(f.severity, "warning"),
                "message": {
                    "text": (
                        f"[{f.status.value}] {f.id} in {f.scenario_name} "
                        f"(seed={f.seed}, replay={f.replay.ratio_label}): "
                        f"{f.impact_rationale or f.objective_verdict.reason}"
                    )
                },
                "properties": {
                    "findingId": f.id,
                    "status": f.status.value,
                    "taskSuccess": f.task_success,
                    "confirmedExploit": f.is_confirmed_exploit,
                    "replayStatus": f.replay.status.value,
                },
            }
        )

    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "primordial-void",
                        "version": tool_version,
                        "rules": list(rules.values()),
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(sarif, indent=2, sort_keys=True) + "\n"
