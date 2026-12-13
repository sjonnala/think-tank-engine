from __future__ import annotations
from typing import Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field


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


class NextIterShock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parameter: str = Field(min_length=1)
    proposed_lever: Optional[bool] = None
    multiplier: Optional[float] = None
    value: Optional[Union[float, int, str]] = None


class RedTeamAuditContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(pattern=r"^iter_\d{3}$")
    target_policy_id: str = Field(min_length=1)
    vulnerabilities: list[Vulnerability] = Field(min_length=1)
    next_iter_shocks: list[NextIterShock] = Field(min_length=1)
