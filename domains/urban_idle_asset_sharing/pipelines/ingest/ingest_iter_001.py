"""Agent 1 ingest for urban_idle_asset_sharing iter_001.

Writes, under domains/urban_idle_asset_sharing/runs/iter_001/:
  * 01_spatial_state.geoparquet  H3 res-8 Seattle grid (engine.geo.h3_grid_builder) + a mock
                                  Prithvi-style irradiance column + calibrated mock SAM 3 per-hex
                                  counts for commercial flat roofs and surface parking lots
                                  (engine.vision.asset_extractor.extract_mock_calibrated with
                                  cartridge-specific MockAssetProfile entries; no model weights).
  * 01_dataset.parquet           per-hex synthetic tabular layer: feeder (H3 res-7 parent), renter
                                  multi-family households, registered retail / cold-storage daytime
                                  load, baseline evening peak and feeder thermal rating.
  * 01_world_state.json          raw C1 world state (epistemic_status "raw"; Gate 1.5 audits it).

Everything numeric here is a seeded synthetic stand-in. Hard-invariant ranges are broad engineering
ranges entered without fetching the cited documents in this run: verify before reuse.

Usage:
    python domains/urban_idle_asset_sharing/pipelines/ingest/ingest_iter_001.py [--root .] [--iter 001]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Optional

import h3
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.contracts.c1_world_state import WorldStateContract  # noqa: E402
from engine.gates import lineage, paths  # noqa: E402
from engine.geo.h3_grid_builder import SEATTLE_BBOX, build_grid_frame, h3_column, write_layer  # noqa: E402
from engine.vision.asset_extractor import MockAssetProfile, count_column, extract_mock_calibrated  # noqa: E402

DOMAIN = "urban_idle_asset_sharing"
RES = 8
FEEDER_RES = 7
GRID_SEED = 11
CV_SEED = 23
DATA_SEED = 31
LAYER_SOURCE_ID = "spatial_layer_h3"
CV_SOURCE_ID = "cv_mock_calibrated"
DOWNTOWN = (47.6062, -122.3321)
IRRADIANCE_COLUMN = "prithvi_irradiance_kwh_per_kw_day"
FEEDER_COLUMN = f"feeder_h3_res{FEEDER_RES}"

# Cartridge-specific mock SAM 3 profiles (engine defaults cover residential buildings and generic solar).
URBAN_PROFILES: tuple[MockAssetProfile, ...] = (
    # Commercial / warehouse flat roofs; capacity = gross PV-ready kW_dc before fire setbacks.
    MockAssetProfile("commercial_flat_roof", 3.0, 0.9, 0.84, 0.5, 110.0, "kW_dc"),
    # Church / school / commercial surface parking lots; capacity in parking spaces (canopy footprint).
    MockAssetProfile("surface_parking_lot", 2.5, 1.1, 0.88, 0.4, 85.0, "parking_spaces"),
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_spatial_frame(seed_grid: int = GRID_SEED, seed_cv: int = CV_SEED):
    """H3 grid + mock irradiance + calibrated mock CV counts. Returns (gdf, ExtractionResult)."""
    gdf = build_grid_frame(SEATTLE_BBOX, RES, seed_grid)
    cells = gdf[h3_column(RES)].tolist()
    lat = gdf["centroid_lat"].to_numpy()
    lon = gdf["centroid_lon"].to_numpy()
    # Mock Prithvi-style irradiance field (kWh per kW_dc per day, annual mean): smooth north-south gradient
    # plus a seeded hex-level canopy/shading term. remote_sensing_foundation output, never a measurement.
    rng = np.random.default_rng([seed_grid, 101])
    base = 3.05 + 0.6 * (SEATTLE_BBOX[2] - lat) / (SEATTLE_BBOX[2] - SEATTLE_BBOX[0]) * 0.25
    gdf[IRRADIANCE_COLUMN] = np.round(base * np.exp(rng.normal(0.0, 0.04, len(cells))), 4)
    gdf[FEEDER_COLUMN] = [h3.cell_to_parent(c, FEEDER_RES) for c in cells]
    result = extract_mock_calibrated(
        cells, gdf["area_km2"].to_numpy(), gdf["cv_holdout"].to_numpy(),
        res=RES, seed=seed_cv, model="sam3", source_id=CV_SOURCE_ID, aggregation="h3_hex",
        profiles=URBAN_PROFILES,
    )
    for col, values in result.hex_columns.items():
        gdf[col] = values
    del lon
    return gdf, result


def build_dataset(gdf, seed: int = DATA_SEED) -> pd.DataFrame:
    """Per-hex synthetic tabular layer (renter MF households, registered retail load, feeder peak and rating)."""
    rng = np.random.default_rng(seed)
    lat = gdf["centroid_lat"].to_numpy()
    lon = gdf["centroid_lon"].to_numpy()
    km_lat = 111.0
    km_lon = 111.0 * np.cos(np.radians(DOWNTOWN[0]))
    dist = np.hypot((lat - DOWNTOWN[0]) * km_lat, (lon - DOWNTOWN[1]) * km_lon)
    dens = np.exp(-dist / 4.0)
    n = len(gdf)
    renter_mf_households = np.round(rng.gamma(1.5, 160.0, n) * (0.4 + 1.6 * dens)).astype(np.int64)
    retail_day_kwh = np.round(rng.gamma(1.2, 220.0, n) * (0.5 + dens), 2)
    # Whole-hex coincident evening peak: all households (renters ~55% of households) + 10% of retail daytime kWh.
    all_households = renter_mf_households / 0.55
    peak_kw = np.round(all_households * rng.uniform(0.9, 1.2, n) + retail_day_kwh / 10.0, 2)
    feeders = gdf[FEEDER_COLUMN].to_numpy()
    uniq = sorted(set(feeders))
    frng = np.random.default_rng([seed, 7])
    # Feeder-section thermal rating (kW) drawn inside the hard-invariant range [3000, 9000].
    rating = {f: float(np.round(frng.uniform(3000.0, 6500.0), 1)) for f in uniq}
    df = pd.DataFrame({
        h3_column(RES): gdf[h3_column(RES)].to_numpy(),
        FEEDER_COLUMN: feeders,
        "renter_mf_households": renter_mf_households,
        "retail_cold_storage_day_kwh": retail_day_kwh,
        "baseline_evening_peak_kw": peak_kw,
        "feeder_thermal_rating_kw": [rating[f] for f in feeders],
        "dist_to_downtown_km": np.round(dist, 4),
    })
    return df.sort_values(h3_column(RES), kind="stable").reset_index(drop=True)


def sources() -> list[dict]:
    return [
        {"source_id": "scl_feeder_ratings", "publisher": "Seattle City Light distribution planning (feeder-section thermal ratings)",
         "source_type": "empirical_primary", "incentive_bias": "low_neutral",
         "cui_bono_note": "Public utility engineering data; no sale at stake. Broad range entered without fetching the document in this run: verify before reuse."},
        {"source_id": "wa_interconnection_insurance", "publisher": "Washington UTC small-generator interconnection rules and insurer rate filings",
         "source_type": "empirical_primary", "incentive_bias": "low_neutral",
         "cui_bono_note": "Regulatory floors on liability coverage and deductibles. Broad range, not fetched in this run: verify before reuse."},
        {"source_id": "seattle_fire_code_setbacks", "publisher": "Seattle Fire Code / SDCI rooftop PV access-pathway setbacks",
         "source_type": "empirical_primary", "incentive_bias": "low_neutral",
         "cui_bono_note": "Code requirement; reduces usable roof area. Range not fetched in this run: verify before reuse."},
        {"source_id": "nrel_atb_storage", "publisher": "NREL Annual Technology Baseline, utility and commercial battery storage",
         "source_type": "empirical_secondary", "incentive_bias": "low_neutral",
         "cui_bono_note": "Federal lab technology baseline. Range not fetched in this run: verify before reuse."},
        {"source_id": "synthetic_feeder_generator", "publisher": "This repo: seeded synthetic per-hex load, tariff and behaviour generator",
         "source_type": "projection", "incentive_bias": "low_neutral",
         "cui_bono_note": "Synthetic stand-in written for this cartridge; plausible magnitudes only, never evidence about Seattle."},
        {"source_id": "policy_design_space", "publisher": "This cartridge's policy design space (normative lever ranges)",
         "source_type": "projection", "incentive_bias": "low_neutral",
         "cui_bono_note": "Design ranges chosen by the modeler; not facts about the world."},
        {"source_id": "sharing_economy_tam_deck", "publisher": "Sharing-economy and community-solar pitch-deck TAM forecasts",
         "source_type": "projection", "incentive_bias": "commercial_stake",
         "cui_bono_note": "Founders and investors benefit if a large addressable market is believed. Context only."},
        {"source_id": LAYER_SOURCE_ID, "publisher": "H3 res-8 grid + Prithvi-style irradiance layer (mock_calibrated)",
         "source_type": "remote_sensing_foundation", "incentive_bias": "low_neutral",
         "cui_bono_note": "Computed in this repo from the H3 grid. Synthetic mock output: no real imagery, not evidence about the world."},
        {"source_id": CV_SOURCE_ID, "publisher": "SAM 3 asset extractor (mock_calibrated, holdout-calibrated, no weights)",
         "source_type": "cv_inference", "incentive_bias": "low_neutral",
         "cui_bono_note": "Detector counts calibrated on held-out hexes. Synthetic mock output: not evidence about the world."},
    ]


def dist(mn, mx, *, source_id, unit=None, median=None, mean=None, p90=None, skewed=False, distribution=None) -> dict:
    d = {"min": mn, "max": mx, "source_id": source_id}
    for k, v in (("unit", unit), ("median", median), ("mean", mean), ("p90", p90), ("distribution", distribution)):
        if v is not None:
            d[k] = v
    if skewed:
        d["is_skewed_domain"] = True
    return d


def world_state(iter_num: str, ds_rel: str, ds_sha: str, layer, inventories, df: pd.DataFrame, gdf) -> dict:
    hh = df["renter_mf_households"].to_numpy(float)
    rl = df["retail_cold_storage_day_kwh"].to_numpy(float)
    irr = gdf[IRRADIANCE_COLUMN].to_numpy(float)
    q = lambda a, p: round(float(np.quantile(a, p)), 3)  # noqa: E731
    return {
        "run_id": f"iter_{iter_num}",
        "domain": "Urban idle-asset sharing coalitions: Seattle feeder-hex microgrids (commercial roofs, retail loads, parking-lot batteries, renter multi-family)",
        "epistemic_status": "raw",
        "sources": sources(),
        "hard_invariants": {
            "feeder_section_thermal_rating_kw": dist(3000.0, 9000.0, source_id="scl_feeder_ratings", unit="kW",
                                                     distribution="per-feeder value in 01_dataset.parquet feeder_thermal_rating_kw"),
            "reverse_flow_hosting_fraction_of_rating": dist(0.15, 0.30, source_id="scl_feeder_ratings", unit="share"),
            "liability_deductible_per_claim_usd": dist(5000.0, 10000.0, source_id="wa_interconnection_insurance", unit="usd"),
            "liability_coverage_floor_per_occurrence_usd": dist(1000000.0, 2000000.0, source_id="wa_interconnection_insurance", unit="usd"),
            "zoning_usable_roof_fraction": dist(0.65, 0.80, source_id="seattle_fire_code_setbacks", unit="share"),
            "battery_round_trip_efficiency": dist(0.85, 0.90, source_id="nrel_atb_storage", unit="share"),
        },
        "uncertain_priors": {
            "retail_day_energy_price_usd_per_kwh": dist(0.09, 0.13, source_id="synthetic_feeder_generator", unit="usd_per_kwh"),
            "residential_evening_price_usd_per_kwh": dist(0.12, 0.16, source_id="synthetic_feeder_generator", unit="usd_per_kwh"),
            "export_credit_usd_per_kwh": dist(0.03, 0.07, source_id="synthetic_feeder_generator", unit="usd_per_kwh"),
            "aggregator_admin_fee_usd_per_member_day": dist(1.0, 2.0, source_id="synthetic_feeder_generator", unit="usd_per_member_day"),
            "wheeling_fee_usd_per_shared_kwh": dist(0.01, 0.02, source_id="synthetic_feeder_generator", unit="usd_per_kwh"),
            "liability_premium_usd_per_kwh_storage_day": dist(0.002, 0.006, source_id="synthetic_feeder_generator", unit="usd_per_kwh_day"),
            "liability_claim_rate_per_mwh_storage_year": dist(0.02, 0.10, source_id="synthetic_feeder_generator", unit="claims_per_mwh_year"),
            "liability_claim_severity_median_usd": dist(3000.0, 9000.0, source_id="synthetic_feeder_generator", unit="usd",
                                                         distribution="lognormal sigma 1.0; pool pays up to the deductible"),
            "battery_kwh_per_parking_space": dist(2.0, 5.0, source_id="synthetic_feeder_generator", unit="kWh_per_space"),
            "roof_owner_registration_share": dist(0.30, 0.60, source_id="synthetic_feeder_generator", unit="share"),
            "lot_host_registration_share": dist(0.20, 0.50, source_id="synthetic_feeder_generator", unit="share"),
            "mf_evening_kwh_per_household": dist(3.0, 5.0, source_id="synthetic_feeder_generator", unit="kWh_per_household_evening"),
            "generation_weather_noise_sd": dist(0.10, 0.20, source_id="synthetic_feeder_generator", unit="lognormal_sd_monthly"),
            "load_noise_sd": dist(0.05, 0.10, source_id="synthetic_feeder_generator", unit="lognormal_sd_monthly"),
            "renter_mf_households_per_hex": dist(float(hh.min()), float(hh.max()), source_id="synthetic_feeder_generator",
                                                 unit="households", median=q(hh, 0.5), mean=round(float(hh.mean()), 3),
                                                 p90=q(hh, 0.9), skewed=True),
            "retail_cold_storage_day_kwh_per_hex": dist(float(rl.min()), float(rl.max()), source_id="synthetic_feeder_generator",
                                                        unit="kWh_per_day", median=q(rl, 0.5), mean=round(float(rl.mean()), 3),
                                                        p90=q(rl, 0.9), skewed=True),
            IRRADIANCE_COLUMN: dist(float(irr.min()), float(irr.max()), source_id=LAYER_SOURCE_ID, unit="kWh_per_kW_day",
                                    median=q(irr, 0.5)),
            "community_microgrid_tam_usd_bn": dist(5.0, 60.0, source_id="sharing_economy_tam_deck", unit="usd_bn",
                                                   distribution="pitch-deck range; context only, not used by the sim"),
        },
        "tunable_levers": {
            "coalition_inclusion_floor": dist(0.0, 0.5, source_id="policy_design_space", unit="share"),
            "peak_coincidence_penalty_weight": dist(0.0, 1.0, source_id="policy_design_space", unit="dimensionless"),
            "municipal_waiver_usd_per_parcel_day": dist(0.0, 5.0, source_id="policy_design_space", unit="usd_per_parcel_day"),
            "reserve_ruin_target": dist(0.01, 0.10, source_id="policy_design_space", unit="probability"),
        },
        "counter_hypotheses": [
            "Split incentives: renters do not control meters or landlord contracts, so multi-family blocks cannot enrol at the modeled rate and the coalition collapses to commercial members.",
            "Liability and insurance friction: lot hosts (churches, schools) refuse bidirectional EV canopies because a single uninsured claim above the deductible threatens the host's own balance sheet.",
            "Interconnection queue and hosting-capacity limits on constrained feeders delay or cap shared batteries, so the evening peak relief assumed here never materializes.",
            "CV over-count: obstructed or structurally unsuitable flat roofs inflate SAM 3 capacity, so payouts promised on point estimates drain the reserve.",
        ],
        "audit_notes": [],
        "dataset_path": ds_rel,
        "checksum_sha256": ds_sha,
        "spatial_layer": layer.model_dump(),
        "cv_asset_inventories": [inv.model_dump(exclude_none=True) for inv in inventories],
    }


def ingest(root: Path, iter_num: str = "001") -> lineage.StageResult:
    root = Path(root)
    d = lineage.iter_dir(root, iter_num, DOMAIN)
    if lineage.is_sealed(root, iter_num, DOMAIN):
        raise RuntimeError(f"iter_{iter_num} is sealed")
    d.mkdir(parents=True, exist_ok=True)
    gdf, result = build_spatial_frame()
    layer = write_layer(gdf, root, iter_num, RES, LAYER_SOURCE_ID, DOMAIN)
    df = build_dataset(gdf)
    ds_rel = paths.canonical_artifact_path(iter_num, lineage.DATASET_NAME, DOMAIN)
    ds_path = root / ds_rel
    df.to_parquet(ds_path, index=False)
    ws = world_state(iter_num, ds_rel, _sha256(ds_path), layer, result.inventories, df, gdf)
    WorldStateContract.model_validate(ws)
    (d / lineage.STAGES["c1"][0]).write_text(json.dumps(ws, indent=2) + "\n", encoding="utf-8")
    return lineage.validate_stage(root, "c1", iter_num, domain=DOMAIN)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--iter", dest="iter_num", default="001")
    args = ap.parse_args(argv)
    r = ingest(args.root, args.iter_num.removeprefix("iter_"))
    print(("[PASS]" if r.passed else "[FAIL]") + f" C1 (raw) iter_{args.iter_num}")
    for e in r.errors:
        print("  -", e)
    return 0 if r.passed else 1


if __name__ == "__main__":
    sys.exit(main())
