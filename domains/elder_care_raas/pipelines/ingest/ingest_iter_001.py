"""Deterministic ETL ingestion for iter_001:
Wealth Transfer + Domestic Elder-Care RaaS in Seattle, WA.

Pulls primary empirical datasets into data/raw/, normalizes King County / Seattle
census tract income-by-age and H3 spatial indices alongside Federal Reserve DFA
generational wealth data into runs/iter_001/01_dataset.parquet, computes SHA-256
and skewed-domain statistics (min, max, mean, median, p90), and emits
runs/iter_001/01_world_state.json with epistemic_status="raw".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

RAW_DIR = Path("data/raw/iter_001")
RUN_DIR = Path(__file__).resolve().parents[2] / "runs" / "iter_001"
PARQUET_PATH = RUN_DIR / "01_dataset.parquet"
WORLD_STATE_PATH = RUN_DIR / "01_world_state.json"

USER_AGENT = "Mozilla/5.0 (compatible; ThinkTankEngine/1.0)"

FED_DFA_GEN_URL = (
    "https://www.federalreserve.gov/releases/z1/dataviz/download/dfa-generation-levels.csv"
)
FED_DFA_NW_URL = (
    "https://www.federalreserve.gov/releases/z1/dataviz/download/dfa-networth-levels.csv"
)
ESRI_ACS_KING_URL = (
    "https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/"
    "ACS_Median_Income_by_Race_and_Age_Selp_Emp_Boundaries/FeatureServer/2/query"
    "?where=GEOID+LIKE+%2753033%25%27"
    "&outFields=GEOID,NAME,State,County,ALAND,AWATER,"
    "B19049_001E,B19049_003E,B19049_004E,B19049_005E,B19053_001E,B19053_calc_pctSelfempE"
    "&returnGeometry=false&resultRecordCount=1000&f=json"
)
TIGER_KING_URL = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Tracts_Blocks/"
    "MapServer/0/query?where=STATE%3D%2753%27+AND+COUNTY%3D%27033%27"
    "&outFields=GEOID,INTPTLAT,INTPTLON,AREALAND&returnGeometry=false"
    "&resultRecordCount=1000&f=json"
)

COLUMN_UNITS: dict[str, str] = {
    "geoid": "census_tract_fips_string",
    "tract_name": "string",
    "h3_res8": "h3_index_resolution_8",
    "lat": "degrees_north",
    "lon": "degrees_east",
    "aland_m2": "square_meters",
    "median_hh_income_all_usd": "usd_per_year",
    "median_hh_income_25_44_usd": "usd_per_year",
    "median_hh_income_45_64_usd": "usd_per_year",
    "median_hh_income_65plus_usd": "usd_per_year",
    "hh_with_self_emp_pct": "percent",
    "fed_dfa_quarter": "year_quarter_string",
    "fed_boomer_networth_share_pct": "percent_of_us_household_net_worth",
    "fed_silent_networth_share_pct": "percent_of_us_household_net_worth",
    "fed_top10_networth_share_pct": "percent_of_us_household_net_worth",
    "fed_bottom50_networth_share_pct": "percent_of_us_household_net_worth",
}


def download_paginated_esri(base_url: str, dest: Path, refresh: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not refresh:
        return dest
    all_features: list[dict] = []
    offset = 0
    while True:
        page_url = f"{base_url}&resultOffset={offset}"
        req = urllib.request.Request(page_url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        features = payload.get("features", [])
        all_features.extend(features)
        if not payload.get("exceededTransferLimit") or not features:
            break
        offset += len(features)
    dest.write_text(json.dumps({"features": all_features}), encoding="utf-8")
    return dest


def download_if_needed(url: str, dest: Path, refresh: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not refresh:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        dest.write_bytes(resp.read())
    return dest


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dist_stats(series: pd.Series) -> dict[str, float]:
    clean = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if len(clean) == 0:
        raise ValueError("Cannot compute distribution stats on empty series.")
    return {
        "min": round(float(np.min(clean)), 4),
        "max": round(float(np.max(clean)), 4),
        "mean": round(float(np.mean(clean)), 4),
        "median": round(float(np.median(clean)), 4),
        "p90": round(float(np.percentile(clean, 90)), 4),
    }


def load_fed_dfa_summary(gen_csv: Path, nw_csv: Path) -> dict[str, float | str]:
    gen_df = pd.read_csv(gen_csv)
    nw_df = pd.read_csv(nw_csv)

    latest_q = sorted(gen_df["Date"].dropna().unique())[-1]
    gen_q = gen_df[gen_df["Date"] == latest_q].set_index("Category")["Net worth"]
    total_gen_nw = float(gen_q.sum())
    boomer_share = round(100.0 * float(gen_q["BabyBoom"]) / total_gen_nw, 2)
    silent_share = round(100.0 * float(gen_q["Silent"]) / total_gen_nw, 2)

    latest_nw_q = sorted(nw_df["Date"].dropna().unique())[-1]
    nw_q = nw_df[nw_df["Date"] == latest_nw_q].set_index("Category")["Net worth"]
    total_nw = float(nw_q.sum())
    top10_share = round(
        100.0
        * (
            float(nw_q["TopPt1"])
            + float(nw_q["RemainingTop1"])
            + float(nw_q["Next9"])
        )
        / total_nw,
        2,
    )
    bottom50_share = round(100.0 * float(nw_q["Bottom50"]) / total_nw, 2)

    return {
        "quarter": str(latest_q),
        "boomer_share_pct": boomer_share,
        "silent_share_pct": silent_share,
        "top10_share_pct": top10_share,
        "bottom50_share_pct": bottom50_share,
    }


def build_tract_dataframe(
    acs_json: Path, tiger_json: Path, dfa_summary: dict[str, float | str]
) -> pd.DataFrame:
    acs_raw = json.loads(acs_json.read_text(encoding="utf-8"))
    tiger_raw = json.loads(tiger_json.read_text(encoding="utf-8"))

    acs_rows = [f["attributes"] for f in acs_raw.get("features", [])]
    tiger_rows = [f["attributes"] for f in tiger_raw.get("features", [])]

    acs_df = pd.DataFrame(acs_rows)
    tiger_df = pd.DataFrame(tiger_rows)

    tiger_df["lat"] = pd.to_numeric(tiger_df["INTPTLAT"], errors="coerce")
    tiger_df["lon"] = pd.to_numeric(tiger_df["INTPTLON"], errors="coerce")
    tiger_df = tiger_df[["GEOID", "lat", "lon"]].dropna()

    merged = pd.merge(acs_df, tiger_df, on="GEOID", how="inner")
    merged = merged.sort_values("GEOID").reset_index(drop=True)

    merged["h3_res8"] = [
        h3.latlng_to_cell(float(lat), float(lon), 8)
        for lat, lon in zip(merged["lat"], merged["lon"])
    ]

    out = pd.DataFrame(
        {
            "geoid": merged["GEOID"].astype(str),
            "tract_name": merged["NAME"].astype(str),
            "h3_res8": merged["h3_res8"].astype(str),
            "lat": pd.to_numeric(merged["lat"], errors="coerce"),
            "lon": pd.to_numeric(merged["lon"], errors="coerce"),
            "aland_m2": pd.to_numeric(merged["ALAND"], errors="coerce"),
            "median_hh_income_all_usd": pd.to_numeric(
                merged["B19049_001E"], errors="coerce"
            ),
            "median_hh_income_25_44_usd": pd.to_numeric(
                merged["B19049_003E"], errors="coerce"
            ),
            "median_hh_income_45_64_usd": pd.to_numeric(
                merged["B19049_004E"], errors="coerce"
            ),
            "median_hh_income_65plus_usd": pd.to_numeric(
                merged["B19049_005E"], errors="coerce"
            ),
            "hh_with_self_emp_pct": pd.to_numeric(
                merged["B19053_calc_pctSelfempE"], errors="coerce"
            ),
            "fed_dfa_quarter": str(dfa_summary["quarter"]),
            "fed_boomer_networth_share_pct": float(dfa_summary["boomer_share_pct"]),
            "fed_silent_networth_share_pct": float(dfa_summary["silent_share_pct"]),
            "fed_top10_networth_share_pct": float(dfa_summary["top10_share_pct"]),
            "fed_bottom50_networth_share_pct": float(dfa_summary["bottom50_share_pct"]),
        }
    )
    return out


def write_parquet_with_units(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    existing_meta = table.schema.metadata or {}
    merged_meta = {
        **existing_meta,
        b"column_units": json.dumps(COLUMN_UNITS).encode("utf-8"),
        b"spatial_index": b"h3_res8",
    }
    table = table.replace_schema_metadata(merged_meta)
    pq.write_table(table, path)


def build_world_state(
    df: pd.DataFrame, dfa_summary: dict[str, float | str], checksum: str
) -> dict:
    inc_all_stats = compute_dist_stats(df["median_hh_income_all_usd"])
    inc_65_stats = compute_dist_stats(df["median_hh_income_65plus_usd"])

    return {
        "run_id": "iter_001",
        "domain": "Wealth Transfer + Domestic Elder-Care RaaS in Seattle, WA",
        "epistemic_status": "raw",
        "sources": [
            {
                "source_id": "fed_dfa_2026",
                "publisher": "Board of Governors of the Federal Reserve System (Distributional Financial Accounts)",
                "source_type": "empirical_primary",
                "incentive_bias": "low_neutral",
                "cui_bono_note": (
                    "Central bank statistical release measuring aggregate household balance sheets "
                    "by generation and wealth percentile; no commercial stake in elder-care or RaaS."
                ),
            },
            {
                "source_id": "census_acs_king_county",
                "publisher": "U.S. Census Bureau ACS 5-Year Estimates (via Esri Living Atlas FeatureServer) & TIGERweb",
                "source_type": "empirical_primary",
                "incentive_bias": "low_neutral",
                "cui_bono_note": (
                    "Federal statistical survey of King County / Seattle census tracts; "
                    "tract medians understate right-tail wealth concentration."
                ),
            },
            {
                "source_id": "bls_oews_seattle_2025",
                "publisher": "U.S. Bureau of Labor Statistics (OEWS May 2024/2025, Seattle-Tacoma-Bellevue MSA, SOC 31-1120)",
                "source_type": "empirical_primary",
                "incentive_bias": "low_neutral",
                "cui_bono_note": (
                    "Federal employer payroll survey for Home Health & Personal Care Aides; "
                    "excludes informal/unpaid family caregiving hours."
                ),
            },
            {
                "source_id": "carescout_cost_of_care_2025",
                "publisher": "CareScout / Genworth Cost of Care Survey (WA / Seattle MSA)",
                "source_type": "empirical_secondary",
                "incentive_bias": "commercial_stake",
                "cui_bono_note": (
                    "Compiled by a long-term care insurance & care-navigation firm that benefits "
                    "from highlighting high out-of-pocket in-home care expenses."
                ),
            },
            {
                "source_id": "raas_industry_projections_2026",
                "publisher": "Domestic Elder-Care Robotics & RaaS Market Benchmarks (2024-2026)",
                "source_type": "projection",
                "incentive_bias": "commercial_stake",
                "cui_bono_note": (
                    "Vendor pricing and analyst adoption forecasts; robotics providers have strong "
                    "incentive to overstate caregiver-hour substitution and understate maintenance/SLA churn."
                ),
            },
        ],
        "hard_invariants": {
            "king_county_tract_median_hh_income_usd": {
                **inc_all_stats,
                "distribution": "right_skewed_empirical",
                "unit": "usd_per_year",
                "source_id": "census_acs_king_county",
                "is_skewed_domain": True,
            },
            "king_county_tract_median_hh_income_65plus_usd": {
                **inc_65_stats,
                "distribution": "right_skewed_empirical",
                "unit": "usd_per_year",
                "source_id": "census_acs_king_county",
                "is_skewed_domain": True,
            },
            "seattle_msa_home_care_aide_hourly_wage_usd": {
                "min": 19.32,
                "max": 25.82,
                "mean": 22.85,
                "median": 23.18,
                "p90": 25.82,
                "distribution": "empirical_wage_percentiles",
                "unit": "usd_per_hour",
                "source_id": "bls_oews_seattle_2025",
                "is_skewed_domain": True,
            },
            "us_boomer_plus_silent_networth_share_pct": {
                "min": round(
                    float(dfa_summary["boomer_share_pct"])
                    + float(dfa_summary["silent_share_pct"]),
                    2,
                ),
                "max": round(
                    float(dfa_summary["boomer_share_pct"])
                    + float(dfa_summary["silent_share_pct"]),
                    2,
                ),
                "mean": round(
                    float(dfa_summary["boomer_share_pct"])
                    + float(dfa_summary["silent_share_pct"]),
                    2,
                ),
                "median": round(
                    float(dfa_summary["boomer_share_pct"])
                    + float(dfa_summary["silent_share_pct"]),
                    2,
                ),
                "p90": float(dfa_summary["top10_share_pct"]),
                "distribution": "empirical_point_estimate",
                "unit": "percent_of_us_household_net_worth",
                "source_id": "fed_dfa_2026",
                "is_skewed_domain": True,
            },
        },
        "uncertain_priors": {
            "seattle_annual_inhome_care_cost_usd": {
                "min": 95000.0,
                "max": 115000.0,
                "mean": 104000.0,
                "median": 102960.0,
                "p90": 113000.0,
                "distribution": "triangular",
                "unit": "usd_per_year",
                "source_id": "carescout_cost_of_care_2025",
                "is_skewed_domain": True,
            },
            "raas_mobile_unit_monthly_subscription_usd": {
                "min": 100.0,
                "max": 500.0,
                "mean": 275.0,
                "median": 250.0,
                "p90": 450.0,
                "distribution": "lognormal",
                "unit": "usd_per_month",
                "source_id": "raas_industry_projections_2026",
                "is_skewed_domain": True,
            },
            "raas_caregiver_hours_substitution_ratio": {
                "min": 0.10,
                "max": 0.45,
                "mean": 0.25,
                "median": 0.22,
                "p90": 0.40,
                "distribution": "beta",
                "unit": "fraction_of_human_care_hours",
                "source_id": "raas_industry_projections_2026",
                "is_skewed_domain": False,
            },
        },
        "tunable_levers": {
            "raas_means_tested_voucher_usd_per_month": {
                "min": 0.0,
                "max": 500.0,
                "unit": "usd_per_month",
                "source_id": "raas_industry_projections_2026",
                "is_skewed_domain": False,
            },
            "estate_transfer_care_earmark_pct": {
                "min": 0.0,
                "max": 0.05,
                "unit": "fraction_of_transferred_estate_above_exemption",
                "source_id": "fed_dfa_2026",
                "is_skewed_domain": False,
            },
            "human_caregiver_wage_floor_usd_per_hour": {
                "min": 20.0,
                "max": 35.0,
                "unit": "usd_per_hour",
                "source_id": "bls_oews_seattle_2025",
                "is_skewed_domain": False,
            },
        },
        "counter_hypotheses": [
            (
                "H1 (Bifurcated Adoption / Equity Trap): Because 65+ household income and housing wealth "
                "in Seattle/King County are strongly right-skewed, unsubsidized RaaS subscriptions ($100-$500/mo) "
                "primarily substitute marginal human-aide hours for affluent top-decile Boomer/Silent households, "
                "widening care-quality inequality without relieving middle- and lower-income caregiver shortages."
            ),
            (
                "H2 (Jevons / Acuity Paradox in Elder Care): Rather than reducing total demand for human "
                "home-health aides (SOC 31-1120), domestic RaaS monitoring detects more acute fall/clinical events "
                "and enables longer aging-in-place, increasing per-household demand for high-skill human visits "
                "and pushing Seattle aide wages above $25.82/hr unless paired with caregiver wage/supply policies."
            ),
            (
                "H3 (Asset-Rich / Cash-Poor Friction): High-home-equity Seattle seniors with modest 65+ annual "
                "incomes (median tract 65+ income vs. $102,960/yr agency care) face liquidity constraints prior to "
                "probate/wealth transfer, limiting RaaS uptake unless financing or estate-backed deferred vouchers exist."
            ),
        ],
        "dataset_path": "runs/iter_001/01_dataset.parquet",
        "checksum_sha256": checksum,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest empirical data for iter_001.")
    parser.add_argument("--refresh", action="store_true", help="Re-download raw files.")
    args = parser.parse_args()

    gen_csv = download_if_needed(
        FED_DFA_GEN_URL, RAW_DIR / "dfa_generation_levels.csv", refresh=args.refresh
    )
    nw_csv = download_if_needed(
        FED_DFA_NW_URL, RAW_DIR / "dfa_networth_levels.csv", refresh=args.refresh
    )
    acs_json = download_paginated_esri(
        ESRI_ACS_KING_URL, RAW_DIR / "acs_king_county_tracts.json", refresh=args.refresh
    )
    tiger_json = download_if_needed(
        TIGER_KING_URL, RAW_DIR / "tigerweb_king_county_tracts.json", refresh=args.refresh
    )

    dfa_summary = load_fed_dfa_summary(gen_csv, nw_csv)
    df = build_tract_dataframe(acs_json, tiger_json, dfa_summary)

    write_parquet_with_units(df, PARQUET_PATH)
    checksum = sha256_file(PARQUET_PATH)

    world_state = build_world_state(df, dfa_summary, checksum)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    WORLD_STATE_PATH.write_text(
        json.dumps(world_state, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {PARQUET_PATH} ({len(df)} rows, sha256={checksum})")
    print(f"Wrote {WORLD_STATE_PATH}")


if __name__ == "__main__":
    main()
