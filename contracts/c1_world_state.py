from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


class SourceMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    source_type: Literal[
        "empirical_primary",    # e.g., Fed DFA, BLS, Census, SEC filings
        "empirical_secondary",  # e.g., peer-reviewed meta-analysis
        "projection",           # e.g., TAM forecasts, analyst estimates
        "advocacy_or_media",    # e.g., press releases, trade groups, news
    ]
    incentive_bias: Literal[
        "low_neutral",
        "commercial_stake",
        "political_advocacy",
        "media_engagement",
    ]
    cui_bono_note: str = Field(min_length=5)


class DistributionMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min: float
    max: float
    mean: Optional[float] = None
    median: Optional[float] = None
    p90: Optional[float] = None
    distribution: Optional[str] = None
    unit: Optional[str] = None
    source_id: str = Field(min_length=1)
    is_skewed_domain: bool = False

    @model_validator(mode="after")
    def check_bounds_and_skewness(self) -> DistributionMetric:
        if self.min > self.max:
            raise ValueError(f"min ({self.min}) cannot exceed max ({self.max})")
        if self.is_skewed_domain and self.mean is not None:
            if self.median is None or self.p90 is None:
                raise ValueError(
                    "Skewed-domain metrics with a 'mean' MUST also provide 'median' and 'p90' "
                    "to prevent power-law distortion."
                )
        return self


class WorldStateContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(pattern=r"^iter_\d{3}$")
    domain: str = Field(min_length=1)
    epistemic_status: Literal["raw", "audited"] = "raw"
    sources: list[SourceMetadata] = Field(min_length=1)
    hard_invariants: dict[str, DistributionMetric] = Field(min_length=1)
    uncertain_priors: dict[str, DistributionMetric] = Field(default_factory=dict)
    tunable_levers: dict[str, DistributionMetric] = Field(min_length=1)
    counter_hypotheses: list[str] = Field(min_length=1)
    # Optional audit trail written by the epistemic-auditor (demotions, re-tagging, caveats).
    audit_notes: list[str] = Field(default_factory=list)
    dataset_path: str = Field(pattern=r"^runs/iter_\d{3}/01_dataset\.parquet$")
    checksum_sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")

    @model_validator(mode="after")
    def enforce_epistemic_hygiene(self) -> WorldStateContract:
        source_map = {s.source_id: s for s in self.sources}
        if len(source_map) != len(self.sources):
            raise ValueError("Duplicate source_id found in sources.")

        all_buckets = [
            ("hard_invariants", self.hard_invariants),
            ("uncertain_priors", self.uncertain_priors),
            ("tunable_levers", self.tunable_levers),
        ]

        for bucket_name, metrics in all_buckets:
            for key, metric in metrics.items():
                if metric.source_id not in source_map:
                    raise ValueError(
                        f"{bucket_name}.{key} references unknown source_id '{metric.source_id}'"
                    )

        # Strict purity gate on hard_invariants
        for key, metric in self.hard_invariants.items():
            src = source_map[metric.source_id]
            if src.source_type in ("projection", "advocacy_or_media"):
                raise ValueError(
                    f"hard_invariants.{key} cannot use '{src.source_type}' source "
                    f"('{src.source_id}'). Move it to uncertain_priors."
                )
            if self.epistemic_status == "audited" and src.incentive_bias != "low_neutral":
                raise ValueError(
                    f"Audited hard_invariants.{key} cannot rely on biased source "
                    f"('{src.source_id}': {src.incentive_bias}). Demote to uncertain_priors."
                )

        if self.epistemic_status == "audited" and len(self.counter_hypotheses) < 2:
            raise ValueError("An audited world state needs at least 2 steelman counter_hypotheses.")

        # A key may live in exactly one bucket; a lever cannot also be an invariant.
        seen: dict[str, str] = {}
        for bucket_name, metrics in all_buckets:
            for key in metrics:
                if key in seen:
                    raise ValueError(f"'{key}' appears in both {seen[key]} and {bucket_name}.")
                seen[key] = bucket_name

        return self
