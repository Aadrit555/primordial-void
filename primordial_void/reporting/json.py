"""JSON report exporter for assessment runs and findings."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from primordial_void.core.findings import Finding
from primordial_void.storage.local import redact_secrets


def render_json_report(
    findings: Sequence[Finding],
    metrics: dict[str, Any] | None = None,
    *,
    run_id: str = "",
) -> str:
    """Serialize findings and metrics into a deterministic redacted JSON report."""
    payload = redact_secrets(
        {
            "schema_version": 1,
            "run_id": run_id,
            "metrics": metrics or {},
            "summary": {
                "total_findings": len(findings),
                "confirmed_exploits": sum(1 for f in findings if f.is_confirmed_exploit),
            },
            "findings": [f.model_dump(mode="json") for f in findings],
        }
    )
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
