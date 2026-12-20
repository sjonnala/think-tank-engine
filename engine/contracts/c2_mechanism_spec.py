from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PlannerObjective(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    weight: float = Field(gt=0.0, le=1.0)
    direction: Literal["maximize", "minimize"]


class AgentClassSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    utility_fn: str = Field(min_length=1)
    bounded_rationality: str = Field(min_length=1)


class SweepGrid(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seeds: list[int] = Field(min_length=1)
    steps: int = Field(gt=0)

    @model_validator(mode="after")
    def unique_seeds(self) -> SweepGrid:
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("sweep_grid.seeds must be unique.")
        return self


class Scenario(BaseModel):
    """A named assumption set (e.g. a counter-hypothesis arm) Agent 3 must run."""
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    overrides: dict[str, float | int | str | bool] = Field(default_factory=dict)


class ShockIntegration(BaseModel):
    """How a prior red-team `next_iter_shocks` entry is encoded in this spec."""
    model_config = ConfigDict(extra="forbid")

    parameter: str = Field(min_length=1)          # must match the prior 04 `parameter`
    encoding: str = Field(min_length=1)           # closed-form rule / where in the spec it lives
    exploit_countered: Optional[str] = None       # vulnerability mechanism it answers, if any


class MechanismSpecContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(pattern=r"^iter_\d{3}$")
    model_type: str = Field(min_length=1)
    planner_objectives: list[PlannerObjective] = Field(min_length=1)
    agent_classes: list[AgentClassSpec] = Field(min_length=1)
    invariants_to_assert: list[str] = Field(min_length=1)
    sweep_grid: SweepGrid

    # ---- Optional structured fields (all backward compatible) ----
    # SHA-256 of the 01_world_state.json this spec was written against.
    world_state_sha256: Optional[str] = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    # Leader grid: lever name (a world_state.tunable_levers key) -> grid values.
    lever_grid: dict[str, list[float]] = Field(default_factory=dict)
    scenarios: list[Scenario] = Field(default_factory=list)
    # Required (by lineage check) for every shock in the prior iteration's 04_redteam_audit.json.
    shock_integration: list[ShockIntegration] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_internal_consistency(self) -> MechanismSpecContract:
        total = sum(obj.weight for obj in self.planner_objectives)
        if not (0.999 <= total <= 1.001):
            raise ValueError(f"planner_objectives weights must sum to 1.0, got {total:.4f}")
        for label, names in (
            ("planner_objectives", [o.name for o in self.planner_objectives]),
            ("agent_classes", [a.name for a in self.agent_classes]),
            ("scenarios", [s.name for s in self.scenarios]),
        ):
            if len(set(names)) != len(names):
                raise ValueError(f"{label} names must be unique.")
        for lever, values in self.lever_grid.items():
            if not values:
                raise ValueError(f"lever_grid.{lever} is empty.")
            if len(set(values)) != len(values):
                raise ValueError(f"lever_grid.{lever} has duplicate values.")
        return self

    def grid_size(self) -> int:
        n = 1
        for values in self.lever_grid.values():
            n *= len(values)
        return n
