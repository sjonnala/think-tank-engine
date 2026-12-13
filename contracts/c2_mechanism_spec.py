from __future__ import annotations
from typing import Literal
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


class MechanismSpecContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(pattern=r"^iter_\d{3}$")
    model_type: str = Field(min_length=1)
    planner_objectives: list[PlannerObjective] = Field(min_length=1)
    agent_classes: list[AgentClassSpec] = Field(min_length=1)
    invariants_to_assert: list[str] = Field(min_length=1)
    sweep_grid: SweepGrid

    @model_validator(mode="after")
    def check_objective_weights(self) -> MechanismSpecContract:
        total = sum(obj.weight for obj in self.planner_objectives)
        if not (0.999 <= total <= 1.001):
            raise ValueError(f"planner_objectives weights must sum to 1.0, got {total:.4f}")
        return self
