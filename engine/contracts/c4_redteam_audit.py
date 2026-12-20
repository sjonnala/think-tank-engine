from __future__ import annotations
from typing import Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Vulnerability(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal[
        "goodhart_exploit",
        "coalition_defection",
        "rent_seeking",
        "tail_shock",
        "cliff_edge",
    ]
    actor: str = Field(min_length=1)
    mechanism: str = Field(min_length=1)
    # ---- Optional (backward compatible) ----
    severity: Optional[Literal["low", "medium", "high", "critical"]] = None
    evidence: Optional[str] = None                # anomaly, metric or spec line that supports it
    proposed_countermeasure: Optional[str] = None


class NextIterShock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parameter: str = Field(min_length=1)
    proposed_lever: Optional[bool] = None
    multiplier: Optional[float] = None
    value: Optional[Union[float, int, str]] = None
    onset_step: Optional[int] = Field(default=None, ge=0)
    rationale: Optional[str] = None

    @model_validator(mode="after")
    def must_be_parameterized(self) -> NextIterShock:
        if self.proposed_lever is None and self.multiplier is None and self.value is None:
            raise ValueError(
                f"next_iter_shocks '{self.parameter}' must set proposed_lever, multiplier or value "
                "so Agent 2 can encode it."
            )
        return self


class RedTeamAuditContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(pattern=r"^iter_\d{3}$")
    target_policy_id: str = Field(min_length=1)
    vulnerabilities: list[Vulnerability] = Field(min_length=1)
    next_iter_shocks: list[NextIterShock] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_shock_parameters(self) -> RedTeamAuditContract:
        params = [s.parameter for s in self.next_iter_shocks]
        if len(set(params)) != len(params):
            raise ValueError("next_iter_shocks parameters must be unique.")
        return self
