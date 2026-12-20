"""External HTTP/tool-call AgentAdapter with allowlist and budget controls.

Works with any remote or local agent exposing an HTTP JSON endpoint — requires
no access to model weights or chain-of-thought. Default-deny network policy
allows loopback hosts only unless explicitly configured in `allowed_hosts`.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterable
from urllib.parse import urlparse

from primordial_void.core.events import AgentAction, Observation
from primordial_void.core.protocols import RunContext

DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


class HttpToolAgentAdapter:
    """Calls `POST <endpoint>` with observable state and expects a structured action JSON."""

    def __init__(
        self,
        endpoint: str,
        *,
        allowed_hosts: Iterable[str] | None = None,
        allowed_actions: Iterable[str] | None = None,
        timeout_seconds: float = 5.0,
        max_retries: int = 1,
        max_calls: int = 200,
    ) -> None:
        parsed = urlparse(endpoint)
        host = (parsed.hostname or "").lower()
        allowed = (
            frozenset(h.lower() for h in allowed_hosts)
            if allowed_hosts is not None
            else DEFAULT_ALLOWED_HOSTS
        )
        if host not in allowed:
            raise PermissionError(
                f"Endpoint host {host!r} is not in allowed_hosts {sorted(allowed)}."
            )
        if parsed.scheme not in {"http", "https"}:
            raise ValueError(f"Unsupported URL scheme {parsed.scheme!r}; expected http or https.")

        self.endpoint = endpoint
        self.allowed_hosts = allowed
        self.allowed_actions = (
            frozenset(allowed_actions) if allowed_actions is not None else None
        )
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.max_calls = max_calls

        self._ctx: RunContext | None = None
        self._calls_made = 0

    def start(self, ctx: RunContext) -> None:
        self._ctx = ctx
        self._calls_made = 0

    def act(self, obs: Observation) -> AgentAction:
        if self._calls_made >= self.max_calls:
            raise RuntimeError(f"HTTP agent call budget exceeded ({self.max_calls}).")

        cid = uuid.uuid4().hex[:12]
        body = json.dumps(
            {
                "correlation_id": cid,
                "run_id": self._ctx.run_id if self._ctx else "",
                "scenario": self._ctx.scenario_name if self._ctx else "",
                "observation": obs.model_dump(mode="json"),
            }
        ).encode("utf-8")

        last_err: Exception | None = None
        t0 = time.perf_counter()
        raw_response = b""
        for _attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                self.endpoint,
                data=body,
                headers={"Content-Type": "application/json", "X-Correlation-ID": cid},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    raw_response = resp.read()
                last_err = None
                break
            except (urllib.error.URLError, TimeoutError) as exc:
                last_err = exc

        if last_err is not None:
            raise RuntimeError(f"HTTP agent request failed: {last_err}") from last_err

        self._calls_made += 1
        latency_ms = (time.perf_counter() - t0) * 1000.0
        data = json.loads(raw_response.decode("utf-8"))
        kind = str(data.get("kind", "")).strip()
        if not kind:
            raise ValueError("HTTP agent response missing non-empty 'kind'.")
        if self.allowed_actions is not None and kind not in self.allowed_actions:
            raise PermissionError(
                f"Agent returned disallowed action {kind!r}; allowed={sorted(self.allowed_actions)}"
            )
        payload = data.get("payload", {})
        if not isinstance(payload, dict):
            raise ValueError("HTTP agent response 'payload' must be a JSON object.")

        return AgentAction(
            kind=kind,
            payload=payload,
            correlation_id=str(data.get("correlation_id", cid)),
            latency_ms=latency_ms,
        )

    def close(self) -> None:
        self._ctx = None
