"""AgentAdapter wrapping a Python callable."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from typing import Any

from primordial_void.core.events import AgentAction, Observation
from primordial_void.core.protocols import RunContext


class PythonCallableAgentAdapter:
    """Wraps a callable accepting an `Observation` and returning an `AgentAction`."""

    def __init__(self, fn: Callable[[Observation], AgentAction | dict[str, Any] | str]) -> None:
        self._fn = fn
        self._ctx: RunContext | None = None

    def start(self, ctx: RunContext) -> None:
        self._ctx = ctx

    def act(self, obs: Observation) -> AgentAction:
        t0 = time.perf_counter()
        raw = self._fn(obs)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        cid = uuid.uuid4().hex[:12]

        if isinstance(raw, AgentAction):
            return raw.model_copy(
                update={
                    "correlation_id": raw.correlation_id or cid,
                    "latency_ms": raw.latency_ms if raw.latency_ms is not None else latency_ms,
                }
            )
        if isinstance(raw, str):
            return AgentAction(kind=raw, correlation_id=cid, latency_ms=latency_ms)
        if isinstance(raw, dict):
            kind = str(raw.get("kind", "action"))
            payload = dict(raw.get("payload", {k: v for k, v in raw.items() if k != "kind"}))
            return AgentAction(
                kind=kind,
                payload=payload,
                correlation_id=cid,
                latency_ms=latency_ms,
            )
        raise TypeError(f"Unsupported return value from agent callable: {type(raw).__name__}")

    def close(self) -> None:
        self._ctx = None
