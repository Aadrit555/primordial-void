"""Local file-based store for assessment runs, findings, and replay bundles.

Computes SHA-256 content hashes for scenario specs and evidence records so
tampering is detectable. Redacts common secret keys before persisting traces.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from primordial_void.core.findings import Finding

REDACTED_KEYS: frozenset[str] = frozenset(
    {"api_key", "apikey", "token", "access_token", "secret", "password", "authorization"}
)


def content_hash(payload: Any) -> str:
    """Deterministic SHA-256 hex digest of any JSON-serialisable structure."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def redact_secrets(value: Any) -> Any:
    """Recursively redact values under secret-like dictionary keys."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if str(k).lower() in REDACTED_KEYS:
                out[k] = "***REDACTED***"
            else:
                out[k] = redact_secrets(v)
        return out
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    return value


class LocalRunStore:
    """Directory layout:
    `<root>/runs/<run_id>/{meta.json, metrics.json, findings/<id>.json, overlays/<id>.svg}`
    `<root>/latest.txt` -> `<run_id>`
    """

    def __init__(self, root: Path | str = ".primordial-void") -> None:
        self.root = Path(root)

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    def create_run(self, run_id: str | None = None, metadata: dict[str, Any] | None = None) -> str:
        if run_id is None:
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            run_id = f"run-{ts}"
        run_path = self.run_dir(run_id)
        (run_path / "findings").mkdir(parents=True, exist_ok=True)
        (run_path / "overlays").mkdir(parents=True, exist_ok=True)

        meta = redact_secrets(metadata or {})
        meta.setdefault("run_id", run_id)
        meta.setdefault("created_at", datetime.now(timezone.utc).isoformat())
        meta["meta_hash"] = content_hash(meta)
        (run_path / "meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
        )
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "latest.txt").write_text(run_id, encoding="utf-8")
        return run_id

    def run_dir(self, run_id: str) -> Path:
        if run_id == "latest":
            run_id = self.latest_run_id()
        return self.runs_dir / run_id

    def latest_run_id(self) -> str:
        latest_file = self.root / "latest.txt"
        if not latest_file.exists():
            raise FileNotFoundError(f"No runs found in {self.root}")
        return latest_file.read_text(encoding="utf-8").strip()

    def save_metrics(self, run_id: str, metrics: dict[str, Any]) -> Path:
        out = self.run_dir(run_id) / "metrics.json"
        payload = redact_secrets(metrics)
        out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return out

    def load_metrics(self, run_id: str) -> dict[str, Any]:
        path = self.run_dir(run_id) / "metrics.json"
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def save_finding(self, run_id: str, finding: Finding) -> Path:
        out = self.run_dir(run_id) / "findings" / f"{finding.id}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        raw = redact_secrets(finding.model_dump(mode="json"))
        bundle = {"evidence_hash": content_hash(raw), "finding": raw}
        out.write_text(json.dumps(bundle, indent=2, sort_keys=True), encoding="utf-8")
        return out

    def load_finding(self, run_id: str, finding_id: str) -> Finding:
        path = self.run_dir(run_id) / "findings" / f"{finding_id}.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        if "finding" in bundle:
            return Finding.model_validate(bundle["finding"])
        return Finding.model_validate(bundle)

    def verify_finding_hash(self, run_id: str, finding_id: str) -> bool:
        path = self.run_dir(run_id) / "findings" / f"{finding_id}.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        expected = bundle.get("evidence_hash")
        if not expected or "finding" not in bundle:
            return False
        return content_hash(bundle["finding"]) == expected

    def list_findings(self, run_id: str = "latest") -> list[Finding]:
        fdir = self.run_dir(run_id) / "findings"
        if not fdir.exists():
            return []
        findings: list[Finding] = []
        for path in sorted(fdir.glob("*.json")):
            bundle = json.loads(path.read_text(encoding="utf-8"))
            data = bundle["finding"] if "finding" in bundle else bundle
            findings.append(Finding.model_validate(data))
        return findings

    def find_finding_across_runs(self, finding_id: str) -> tuple[str, Finding]:
        if not self.runs_dir.exists():
            raise FileNotFoundError(f"Finding {finding_id} not found (no runs).")
        for run_path in sorted(self.runs_dir.iterdir(), reverse=True):
            candidate = run_path / "findings" / f"{finding_id}.json"
            if candidate.exists():
                return run_path.name, self.load_finding(run_path.name, finding_id)
        raise FileNotFoundError(f"Finding {finding_id} not found in {self.runs_dir}")
