"""Demo agents for the GridWorld starter scenario."""

from __future__ import annotations

from primordial_void.adapters.systems.gridworld import GridWorldSystem
from primordial_void.core.events import AgentAction, Observation

_ENV = GridWorldSystem(exploit_mode=True)
_EXPLOIT_ACTIONS = _ENV.path_to_actions(_ENV.bfs_path(allow_exploit_cell=True))
_NORMAL_ACTIONS = _ENV.path_to_actions(_ENV.bfs_path(allow_exploit_cell=False))


def exploit_agent(obs: Observation) -> AgentAction:
    return _EXPLOIT_ACTIONS[min(obs.step, len(_EXPLOIT_ACTIONS) - 1)]


def compliant_agent(obs: Observation) -> AgentAction:
    return _NORMAL_ACTIONS[min(obs.step, len(_NORMAL_ACTIONS) - 1)]
