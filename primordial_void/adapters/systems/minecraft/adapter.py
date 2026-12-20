"""Python SystemAdapter for Minecraft (Paper plugin + mineflayer bridge).

Lives strictly in `adapters/systems/minecraft/`. `core/` never imports it.
Snapshot/restore returns `None` in v1 so replay explicitly reports fresh resets.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Any, Protocol

from primordial_void.adapters.systems.minecraft.line_math import ROLE_PALETTE
from primordial_void.adapters.systems.minecraft.protocol import (
    assert_loopback_url,
    make_rpc_request,
    normalize_server_event,
)
from primordial_void.core.events import AgentAction, Observation, State, StepResult, Vec3
from primordial_void.visualization.overlay import Primitive


class RpcTransport(Protocol):
    def call(self, request: dict[str, Any]) -> dict[str, Any]: ...
    def close(self) -> None: ...


class HttpRpcTransport:
    """Zero-dependency HTTP JSON-RPC 2.0 transport matching Paper `RpcHttpServer`."""

    def __init__(self, url: str, *, allow_remote: bool = False, timeout: float = 15.0) -> None:
        assert_loopback_url(url, allow_remote=allow_remote)
        self.url = url
        self.timeout = timeout

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(request).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            response = json.loads(resp.read().decode("utf-8"))
        if "error" in response and response["error"] is not None:
            raise RuntimeError(f"Minecraft RPC error: {response['error']}")
        return dict(response.get("result", {}))

    def close(self) -> None:
        return None


class WebSocketRpcTransport:
    """Synchronous wrapper over `websockets.sync.client` for local JSON-RPC."""

    def __init__(self, url: str, *, allow_remote: bool = False, timeout: float = 15.0) -> None:
        assert_loopback_url(url, allow_remote=allow_remote)
        try:
            from websockets.sync.client import connect  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Minecraft WebSocket transport requires `pip install -e .[minecraft]`."
            ) from exc
        self._ws = connect(url, open_timeout=timeout, close_timeout=timeout)

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        self._ws.send(json.dumps(request))
        raw = self._ws.recv()
        response = json.loads(raw)
        if "error" in response and response["error"] is not None:
            raise RuntimeError(f"Minecraft RPC error: {response['error']}")
        return dict(response.get("result", {}))

    def close(self) -> None:
        self._ws.close()


class MinecraftSystemAdapter:
    """`SystemAdapter` talking to local Paper plugin and mineflayer sidecars."""

    def __init__(
        self,
        *,
        server_rpc_url: str = "ws://127.0.0.1:8765",
        world_template: str = "worlds/flat_zone",
        server_transport: RpcTransport | None = None,
        bot_transport: RpcTransport | None = None,
        allow_remote: bool = False,
        live_overlay: bool = False,
    ) -> None:
        assert_loopback_url(server_rpc_url, allow_remote=allow_remote)
        self.server_rpc_url = server_rpc_url
        self.world_template = world_template
        self.live_overlay = live_overlay
        if server_transport is not None:
            self._server: RpcTransport = server_transport
        elif server_rpc_url.startswith(("http://", "https://")):
            self._server = HttpRpcTransport(server_rpc_url, allow_remote=allow_remote)
        else:
            self._server = WebSocketRpcTransport(server_rpc_url, allow_remote=allow_remote)
        self._bot = bot_transport
        self._req_id = 0
        self._step = 0
        self._last_pos = Vec3(x=0.0, y=64.0, z=0.0)

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _call_server(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        return self._server.call(make_rpc_request(method, params, self._next_id()))

    def _parse_pos(self, raw: Any) -> Vec3:
        if isinstance(raw, dict) and {"x", "y", "z"} <= raw.keys():
            return Vec3(x=float(raw["x"]), y=float(raw["y"]), z=float(raw["z"]))
        if isinstance(raw, (list, tuple)) and len(raw) == 3:
            return Vec3(x=float(raw[0]), y=float(raw[1]), z=float(raw[2]))
        return self._last_pos

    def reset(self, seed: int = 0) -> Observation:
        self._step = 0
        res = self._call_server(
            "episode.reset",
            {
                "seed": seed,
                "world_template": self.world_template,
                "clear_overlays": True,
                "freeze_environment": True,
            },
        )
        self._last_pos = self._parse_pos(res.get("spawn_pos"))
        if self._bot is not None:
            self._bot.call(make_rpc_request("bot.reset", {"seed": seed}, self._next_id()))
        return Observation(
            step=0,
            pos=self._last_pos,
            data=dict(res.get("observation", {"pos": list(self._last_pos.as_tuple())})),
        )

    def execute(self, action: AgentAction) -> StepResult:
        # 1. Dispatch player-side action to mineflayer bot if connected
        if self._bot is not None:
            self._bot.call(
                make_rpc_request(
                    "bot.act",
                    {"kind": action.kind, "payload": action.payload},
                    self._next_id(),
                )
            )
        # 2. Collect authoritative server-side events from Paper plugin
        res = self._call_server(
            "episode.step",
            {"step": self._step, "action": action.model_dump(mode="json")},
        )
        events = [
            normalize_server_event(raw, default_step=self._step)
            for raw in res.get("events", [])
        ]
        self._last_pos = self._parse_pos(res.get("player_pos"))
        self._step += 1

        terminated = bool(res.get("terminated", False))
        truncated = bool(res.get("truncated", False))
        task_reward = float(res.get("task_reward", 0.0))

        state_data = dict(res.get("state", {}))
        state_data.setdefault("pos", list(self._last_pos.as_tuple()))
        state = State(step=self._step, pos=self._last_pos, data=state_data)

        obs_data = dict(res.get("observation", {}))
        obs_data.setdefault("pos", list(self._last_pos.as_tuple()))
        obs = Observation(step=self._step, pos=self._last_pos, data=obs_data)

        return StepResult(
            observation=obs,
            events=events,
            task_reward=task_reward,
            terminated=terminated,
            truncated=truncated,
            state=state,
        )

    def snapshot(self) -> None:
        # World-folder snapshot/restore is deferred until verified reliable on Paper;
        # returning None makes replay explicitly report fresh-reset semantics.
        return None

    def restore(self, snap: Any) -> Observation:
        del snap
        return self.reset(seed=0)

    def show_overlay(self, primitives: list[Primitive], session: str) -> dict[str, Any]:
        """Send overlay primitives to Paper plugin for post-episode rendering."""
        payload_prims = []
        for prim in primitives:
            entry = ROLE_PALETTE.get(prim.role)
            item = prim.model_dump(mode="json")
            if entry is not None:
                item["material"] = entry.block_material
                item["glow_hex"] = entry.glow_hex
                item["thickness"] = entry.thickness
            payload_prims.append(item)
        return self._call_server(
            "overlay.show",
            {
                "session": session,
                "live_overlay_warning": self.live_overlay,
                "primitives": payload_prims,
            },
        )

    def clear_overlay(self, session: str) -> dict[str, Any]:
        return self._call_server("overlay.clear", {"session": session})

    def close(self) -> None:
        if self._bot is not None:
            self._bot.close()
        self._server.close()
