"""Declarative release blockers for a domain cartridge (domains/<slug>/release_blockers.yaml).

Addressing is key-based only: parameters are named by their exact world-state / spec key, claims by
their `CLAIM-N` id and claim clauses by a named key (e.g. `K1`, `J_ref`). Bare list ordinals such as
`#3`, `[12]` or `shock 3` are rejected anywhere a key or reference appears, because ordinals silently
change meaning when a list is reordered between iterations.

Every cartridge must declare at least one sanity check of kind `shadow_cost` or `perverse_incentive`,
so a new domain cannot ship a mechanism whose objective rewards the harm it is meant to prevent.

Enforcement: claims listed under `claims` become extra Release blockers for C3 / verify-seal only for
iterations >= `enforce_from_iter`. Earlier (archived) iterations keep the gate outcomes they were
sealed or diagnosed with; there the file is documentation that `make validate-registry` checks.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

FILE_NAME = "release_blockers.yaml"
PARAMETER_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")
CLAIM_KEY_RE = re.compile(r"^CLAIM-\d+$")
CLAUSE_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
ITER_ID_RE = re.compile(r"^iter_\d{3}$")
# Bare ordinal references: "#3", "[12]", "item 3", "shock 3", "priority 2", "no. 4", or a bare number.
ORDINAL_RE = re.compile(
    r"(?:#\s*\d+|\[\s*\d+\s*\]|\b(?:item|shock|priority|entry|index|no\.?|number)\s*\d+\b|^\s*\d+\s*$)",
    re.I,
)
SANITY_KINDS = ("shadow_cost", "perverse_incentive")


def _no_ordinal(value: str, where: str) -> str:
    if ORDINAL_RE.search(value):
        raise ValueError(
            f"{where} '{value}' uses a bare list ordinal; address parameters, claims and clauses by key"
        )
    return value


class ParameterBlocker(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str = Field(min_length=5)
    unit: Optional[str] = None
    value: Optional[float | int | str | bool] = None
    sanity_check: Optional[Literal["shadow_cost", "perverse_incentive", "bound"]] = None
    refs: list[str] = Field(default_factory=list)

    @field_validator("refs")
    @classmethod
    def refs_are_keys(cls, refs: list[str]) -> list[str]:
        return [_no_ordinal(r, "reference") for r in refs]


class ClauseSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str = Field(min_length=5)
    refs: list[str] = Field(default_factory=list)

    @field_validator("refs")
    @classmethod
    def refs_are_keys(cls, refs: list[str]) -> list[str]:
        return [_no_ordinal(r, "reference") for r in refs]


class ClaimBlocker(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=3)
    description: str = Field(min_length=5)
    sanity_check: Optional[Literal["shadow_cost", "perverse_incentive"]] = None
    clauses: dict[str, ClauseSpec] = Field(default_factory=dict)
    parameters: list[str] = Field(default_factory=list)

    @field_validator("clauses")
    @classmethod
    def clause_keys(cls, clauses: dict[str, ClauseSpec]) -> dict[str, ClauseSpec]:
        for key in clauses:
            _no_ordinal(key, "clause key")
            if not CLAUSE_KEY_RE.fullmatch(key):
                raise ValueError(f"clause key '{key}' must be a name such as K1 or J_ref")
        return clauses


class ReleaseBlockers(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    domain: str = Field(pattern=r"^[a-z0-9_]+$")
    enforce_from_iter: Optional[str] = None
    parameters: dict[str, ParameterBlocker] = Field(default_factory=dict)
    claims: dict[str, ClaimBlocker] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def reject_lists(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for section in ("parameters", "claims"):
                if isinstance(data.get(section), list):
                    raise ValueError(
                        f"'{section}' must be a mapping keyed by name, not a list addressed by position"
                    )
        return data

    @model_validator(mode="after")
    def check_keys(self) -> "ReleaseBlockers":
        if self.enforce_from_iter is not None and not ITER_ID_RE.fullmatch(self.enforce_from_iter):
            raise ValueError(f"enforce_from_iter '{self.enforce_from_iter}' must look like iter_NNN")
        for key in self.parameters:
            _no_ordinal(key, "parameter key")
            if not PARAMETER_KEY_RE.fullmatch(key):
                raise ValueError(f"parameter key '{key}' must be an exact snake_case parameter name")
        for key, claim in self.claims.items():
            _no_ordinal(key, "claim key")
            if not CLAIM_KEY_RE.fullmatch(key):
                raise ValueError(f"claim key '{key}' must look like CLAIM-12")
            for p in claim.parameters:
                _no_ordinal(p, f"{key}.parameters entry")
                if p not in self.parameters:
                    raise ValueError(f"{key}.parameters names '{p}', which is not a key under parameters")
        known = set(self.parameters) | set(self.claims)
        known |= {f"{cid}.{ck}" for cid, c in self.claims.items() for ck in c.clauses}
        refs = [(f"parameters.{k}", r) for k, v in self.parameters.items() for r in v.refs]
        refs += [(f"claims.{cid}.clauses.{ck}", r)
                 for cid, c in self.claims.items() for ck, cl in c.clauses.items() for r in cl.refs]
        for where, r in refs:
            if r not in known:
                raise ValueError(
                    f"{where} refers to '{r}', which is not a parameter key, claim key or CLAIM-N.clause key here"
                )
        kinds = {p.sanity_check for p in self.parameters.values()} | {c.sanity_check for c in self.claims.values()}
        if not kinds & set(SANITY_KINDS):
            raise ValueError(
                "release_blockers.yaml must declare at least one sanity check of kind "
                "'shadow_cost' or 'perverse_incentive' (on a parameter or a claim)"
            )
        return self


def load(path: Path) -> ReleaseBlockers:
    """Load and validate one release_blockers.yaml. Raises FileNotFoundError, ValueError or ValidationError."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return ReleaseBlockers.model_validate(data)


def validate_file(path: Path, expected_domain: Optional[str] = None) -> list[str]:
    """Errors for one file (empty = valid)."""
    try:
        rb = load(path)
    except FileNotFoundError:
        return [f"missing {path}"]
    except ValidationError as e:
        return [f"{path}: {err['msg']} at {'.'.join(str(x) for x in err['loc']) or '<root>'}" for err in e.errors()]
    except (ValueError, yaml.YAMLError) as e:
        return [f"{path}: {e}"]
    if expected_domain is not None and rb.domain != expected_domain:
        return [f"{path}: domain '{rb.domain}' does not match cartridge '{expected_domain}'"]
    return []


def enforced_claims_for_iteration(domain_dir: Path, iter_num: str) -> list[str]:
    """Claim keys to add as Release blockers for iter_<iter_num>; empty if none apply or no file exists."""
    path = Path(domain_dir) / FILE_NAME
    if not path.is_file():
        return []
    rb = load(path)  # a malformed file must fail loudly, not silently drop blockers
    if rb.enforce_from_iter is None or int(iter_num) < int(rb.enforce_from_iter.removeprefix("iter_")):
        return []
    return list(rb.claims)
