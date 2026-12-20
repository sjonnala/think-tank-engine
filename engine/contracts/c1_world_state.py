from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator

# Source types that may never back a hard invariant. Model outputs (remote-sensing
# foundation models, CV inference) are estimates, not measurements.
HARD_INVARIANT_BARRED_SOURCE_TYPES = (
    "projection",
    "advocacy_or_media",
    "remote_sensing_foundation",
    "cv_inference",
)
# An audited world state may not rely on a detector below this holdout precision.
MIN_AUDITED_CV_PRECISION = 0.70

# Artifact paths recorded inside 01_world_state.json. Canonical form names the domain cartridge
# (domains/<slug>/runs/iter_NNN/...); the legacy form (runs/iter_NNN/...) is what iter_001-008 recorded
# before the engine/domains split and is resolved to the cartridge in memory (engine/gates/paths.py),
# never rewritten. Both are anchored, so absolute paths, '..' segments and malformed slugs fail.
SLUG_PATTERN = r"^[a-z0-9_]+$"
DATASET_PATH_PATTERN = (
    r"^(?:domains/[a-z0-9_]+/runs/iter_\d{3}/01_dataset\.parquet"
    r"|runs/iter_\d{3}/01_dataset\.parquet)$"
)
SPATIAL_LAYER_PATH_PATTERN = (
    r"^(?:domains/[a-z0-9_]+/runs/iter_\d{3}/01_spatial_state\.geoparquet"
    r"|runs/iter_\d{3}/01_spatial_state\.geoparquet)$"
)


class SourceMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    source_type: Literal[
        "empirical_primary",    # e.g., Fed DFA, BLS, Census, SEC filings
        "empirical_secondary",  # e.g., peer-reviewed meta-analysis
        "projection",           # e.g., TAM forecasts, analyst estimates
        "advocacy_or_media",    # e.g., press releases, trade groups, news
        "remote_sensing_foundation",  # e.g., Prithvi-derived spatial layers (model output)
        "cv_inference",         # e.g., SAM 3 / detector counts calibrated on a holdout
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


class ConfidenceInterval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lower: float
    upper: float
    level: float = Field(default=0.95, gt=0.0, lt=1.0)
    method: Optional[str] = None

    @model_validator(mode="after")
    def check_order(self) -> ConfidenceInterval:
        if self.lower > self.upper:
            raise ValueError(f"CI lower ({self.lower}) cannot exceed upper ({self.upper})")
        return self

    def contains(self, value: float) -> bool:
        return self.lower - 1e-9 <= value <= self.upper + 1e-9


class SpatialLayerSpec(BaseModel):
    """Pointer to an H3-indexed GeoParquet layer that sits next to 01_dataset.parquet."""

    model_config = ConfigDict(extra="forbid")

    geoparquet_path: str = Field(pattern=SPATIAL_LAYER_PATH_PATTERN)
    checksum_sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    h3_resolution: int = Field(ge=0, le=15)
    h3_index_column: str = Field(min_length=1)
    crs: str = Field(default="EPSG:4326", min_length=1)
    hex_count: int = Field(ge=1)
    coverage_area_km2: float = Field(gt=0.0)
    # Data columns besides the H3 index and the geometry.
    layer_columns: list[str] = Field(default_factory=list)
    source_id: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_columns(self) -> SpatialLayerSpec:
        if len(set(self.layer_columns)) != len(self.layer_columns):
            raise ValueError("layer_columns must be unique.")
        if self.h3_index_column in self.layer_columns:
            raise ValueError("layer_columns must not repeat h3_index_column.")
        return self


class CVAssetInventory(BaseModel):
    """Aggregated, calibrated asset counts from a vision model. Never raw imagery."""

    model_config = ConfigDict(extra="forbid")

    asset_class: str = Field(min_length=1)
    detection_model: str = Field(min_length=1)
    imagery_vintage: str = Field(pattern=r"^\d{4}(-\d{2}(-\d{2})?)?$")
    spatial_aggregation: Literal["h3_hex", "region_total"]
    h3_resolution: Optional[int] = Field(default=None, ge=0, le=15)
    estimated_count: float = Field(ge=0.0)
    count_ci: ConfidenceInterval
    estimated_usable_capacity: Optional[float] = Field(default=None, ge=0.0)
    capacity_unit: Optional[str] = None
    capacity_ci: Optional[ConfidenceInterval] = None
    validation_precision: float = Field(ge=0.0, le=1.0)
    validation_recall: float = Field(ge=0.0, le=1.0)
    source_id: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_estimates(self) -> CVAssetInventory:
        if not self.count_ci.contains(self.estimated_count):
            raise ValueError(
                f"{self.asset_class}: estimated_count {self.estimated_count} lies outside count_ci "
                f"[{self.count_ci.lower}, {self.count_ci.upper}]"
            )
        capacity = (self.estimated_usable_capacity, self.capacity_unit, self.capacity_ci)
        if any(v is not None for v in capacity) and not all(v is not None for v in capacity):
            raise ValueError(
                f"{self.asset_class}: estimated_usable_capacity, capacity_unit and capacity_ci "
                "must be given together."
            )
        if self.capacity_ci is not None and not self.capacity_ci.contains(self.estimated_usable_capacity):
            raise ValueError(
                f"{self.asset_class}: estimated_usable_capacity {self.estimated_usable_capacity} lies outside "
                f"capacity_ci [{self.capacity_ci.lower}, {self.capacity_ci.upper}]"
            )
        if self.spatial_aggregation == "h3_hex" and self.h3_resolution is None:
            raise ValueError(f"{self.asset_class}: h3_hex aggregation needs h3_resolution.")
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
    dataset_path: str = Field(pattern=DATASET_PATH_PATTERN)
    checksum_sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    # Optional spatial + computer-vision layer (absent in iter_001-007; additive only).
    spatial_layer: Optional[SpatialLayerSpec] = None
    cv_asset_inventories: list[CVAssetInventory] = Field(default_factory=list)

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
            if src.source_type in HARD_INVARIANT_BARRED_SOURCE_TYPES:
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

        # Optional spatial / CV layer.
        if self.spatial_layer is not None and self.spatial_layer.source_id not in source_map:
            raise ValueError(f"spatial_layer references unknown source_id '{self.spatial_layer.source_id}'")
        for i, inv in enumerate(self.cv_asset_inventories):
            label = f"cv_asset_inventories[{i}] ({inv.asset_class})"
            if inv.source_id not in source_map:
                raise ValueError(f"{label} references unknown source_id '{inv.source_id}'")
            if inv.spatial_aggregation == "h3_hex":
                if self.spatial_layer is None:
                    raise ValueError(f"{label} uses h3_hex aggregation but the world state has no spatial_layer.")
                if inv.h3_resolution != self.spatial_layer.h3_resolution:
                    raise ValueError(
                        f"{label} h3_resolution {inv.h3_resolution} does not match spatial_layer "
                        f"h3_resolution {self.spatial_layer.h3_resolution}."
                    )
            if self.epistemic_status == "audited" and inv.validation_precision < MIN_AUDITED_CV_PRECISION:
                raise ValueError(
                    f"Audited {label} has validation_precision {inv.validation_precision} "
                    f"< {MIN_AUDITED_CV_PRECISION}. Re-validate the detector or drop the inventory."
                )

        return self
