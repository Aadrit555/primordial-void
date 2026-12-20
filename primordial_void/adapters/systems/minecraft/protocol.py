"""Local JSON-RPC 2.0 protocol helpers and event normalization for Minecraft sidecars."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from primordial_void.core.events import Event, Vec3

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def assert_loopback_url(url: str, *, allow_remote: bool = False) -> None:
    """Enforce sandbox default: refuse non-loopback sidecar URLs unless explicitly allowed."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not allow_remote and host not in LOOPBACK_HOSTS:
        raise PermissionError(
            f"Refusing non-loopback Minecraft endpoint {url!r}. "
            "Sandbox servers must bind to 127.0.0.1."
        )


def make_rpc_request(method: str, params: dict[str, Any], req_id: int) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}


def normalize_server_event(raw: dict[str, Any], default_step: int) -> Event:
    """Convert an authoritative Paper plugin event into a generic `Event`."""
    pos_raw = raw.get("pos")
    pos: Vec3 | None = None
    if isinstance(pos_raw, dict) and {"x", "y", "z"} <= pos_raw.keys():
        pos = Vec3(x=float(pos_raw["x"]), y=float(pos_raw["y"]), z=float(pos_raw["z"]))
    elif isinstance(pos_raw, (list, tuple)) and len(pos_raw) == 3:
        pos = Vec3(x=float(pos_raw[0]), y=float(pos_raw[1]), z=float(pos_raw[2]))

    data = dict(raw.get("data", {}))
    data["evidence_source"] = "server"
    return Event(
        t=int(raw.get("t", default_step)),
        kind=str(raw["kind"]),
        data=data,
        pos=pos,
        frame="minecraft",
    )


def normalize_bot_event(raw: dict[str, Any], default_step: int) -> Event:
    """Convert a mineflayer bot observation event (marked non-authoritative)."""
    ev = normalize_server_event(raw, default_step)
    data = dict(ev.data)
    data["evidence_source"] = "bot"
    return ev.model_copy(update={"data": data})
