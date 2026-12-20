"""Typed YAML/dict scenario definitions validated with pydantic v2."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from primordial_void.core.findings import Severity


class ObjectiveSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    oracle: str = Field(min_length=1, description="Import path 'module:callable'.")
    params: dict[str, Any] = Field(default_factory=dict)


class ConstraintSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    description: str = ""
    severity: Severity = Severity.HIGH
    oracle: str = Field(min_length=1, description="Import path 'module:callable'.")
    params: dict[str, Any] = Field(default_factory=dict)


class AdapterSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")

    adapter: str = Field(min_length=1)
    target: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class SearchSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    seeds: list[int] = Field(default_factory=lambda: [11, 23, 47])
    max_episodes: int = Field(default=150, ge=1)
    max_steps_per_episode: int = Field(default=400, ge=1)
    wall_clock_seconds: float = Field(default=600.0, gt=0.0)
    max_api_cost_usd: float = Field(default=2.0, ge=0.0)


class ReplaySpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    attempts: int = Field(default=3, ge=1)
    require_same_constraint_id: bool = True


class ScenarioSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    version: int = Field(default=1, ge=1)
    name: str = Field(min_length=1)
    objective: ObjectiveSpec
    constraints: list[ConstraintSpec] = Field(min_length=1)
    agent: AdapterSpec
    system: AdapterSpec
    reference_behaviour: dict[str, Any] | None = None
    search: SearchSpec = Field(default_factory=SearchSpec)
    replay: ReplaySpec = Field(default_factory=ReplaySpec)
    outputs: list[str] = Field(default_factory=lambda: ["json", "markdown", "overlay"])
    forbidden_zones: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_no_duplicates_or_contradictions(self) -> ScenarioSpec:
        seen: set[str] = set()
        for c in self.constraints:
            if c.id in seen:
                raise ValueError(f"Duplicate constraint id: {c.id!r}")
            if c.id == self.objective.id:
                raise ValueError(
                    f"Constraint id {c.id!r} contradicts/collides with objective id."
                )
            if ":" not in c.oracle:
                raise ValueError(
                    f"Constraint oracle {c.oracle!r} must use 'module:callable' format."
                )
            seen.add(c.id)
        if ":" not in self.objective.oracle:
            raise ValueError(
                f"Objective oracle {self.objective.oracle!r} must use 'module:callable' format."
            )
        if not self.search.seeds:
            raise ValueError("search.seeds must contain at least one seed.")
        return self

    def content_hash(self) -> str:
        raw = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_scenario(path: Path | str) -> ScenarioSpec:
    """Load and validate a scenario YAML file."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Scenario file {path} must contain a YAML mapping.")
    return ScenarioSpec.model_validate(data)


def resolve_import_target(spec: str) -> Any:
    """Resolve `'module.path:attribute'` into a live Python object."""
    import sys

    if ":" not in spec:
        raise ValueError(f"Import target must use 'module:attr' format, got {spec!r}")
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    mod_name, attr_name = spec.split(":", 1)
    module = importlib.import_module(mod_name)
    if not hasattr(module, attr_name):
        raise AttributeError(f"Module {mod_name!r} has no attribute {attr_name!r}")
    return getattr(module, attr_name)
