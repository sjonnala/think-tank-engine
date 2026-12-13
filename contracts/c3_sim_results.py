from __future__ import annotations
from typing import Optional, Union
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PolicyCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_id: str = Field(min_length=1)
    levers: dict[str, Union[float, int, bool]] = Field(min_length=1)
    # Median across seeds (the headline value for each planner objective).
    metrics: dict[str, float] = Field(min_length=1)
    # Optional tail: p90 across seeds for the same metric keys (skewed outcomes).
    metrics_p90: dict[str, float] = Field(default_factory=dict)
    scenario: Optional[str] = None

    @model_validator(mode="after")
    def p90_keys_subset(self) -> PolicyCandidate:
        extra = set(self.metrics_p90) - set(self.metrics)
        if extra:
            raise ValueError(f"{self.policy_id}: metrics_p90 has keys not in metrics: {sorted(extra)}")
        return self


class SimResultsContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(pattern=r"^iter_\d{3}$")
    invariants_passed: bool
    convergence_step_median: float = Field(ge=0)
    pareto_frontier: list[PolicyCandidate] = Field(min_length=1)
    anomalies: list[str] = Field(default_factory=list)

    # ---- Optional provenance (backward compatible) ----
    spec_sha256: Optional[str] = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    seeds_run: list[int] = Field(default_factory=list)
    n_runs: Optional[int] = Field(default=None, gt=0)
    code_ref: Optional[str] = None  # git commit / script path that produced the results

    @model_validator(mode="after")
    def consistency(self) -> SimResultsContract:
        ids = [p.policy_id for p in self.pareto_frontier]
        if len(set(ids)) != len(ids):
            raise ValueError("pareto_frontier policy_id values must be unique.")
        if not self.invariants_passed and not self.anomalies:
            raise ValueError("invariants_passed is false but no anomalies are recorded.")
        return self
