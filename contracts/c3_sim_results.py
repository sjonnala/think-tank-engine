from __future__ import annotations
from typing import Union
from pydantic import BaseModel, ConfigDict, Field


class PolicyCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_id: str = Field(min_length=1)
    levers: dict[str, Union[float, int, bool]] = Field(min_length=1)
    metrics: dict[str, float] = Field(min_length=1)


class SimResultsContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(pattern=r"^iter_\d{3}$")
    invariants_passed: bool
    convergence_step_median: float = Field(ge=0)
    pareto_frontier: list[PolicyCandidate] = Field(min_length=1)
    anomalies: list[str] = Field(default_factory=list)
