"""Deterministic ETL ingestion for iter_002 (extends iter_001; ingest_iter_001.py is kept unchanged).

Why a new ingest: the iter_001 red-team audit (runs/iter_001/04_redteam_audit.json) proposes two new
planner levers (`r_mcd_index`, `formal_hour_credit_usd`) and attacks three calibration anchors
(the Medicaid agency rate prior A31 = [33, 40], the gray-market share of paid hours, and aides'
outside option). A new lever needs a bounded `tunable_levers` entry, hence a new world state.

Inputs
- runs/iter_001/01_dataset.parquet and runs/iter_001/01_world_state.json (sealed, READ-ONLY): the
  tract table and the audited iter_001 epistemic state are carried forward unchanged.
- HARVEST below: primary figures read on 2026-12-13 from the public pages listed per source.
  The ETL runtime's network proxy refuses these hosts (dshs.wa.gov, bls.gov, seattle.gov,
  ncbi.nlm.nih.gov, seiu775.org), so the values were read with a browser / page fetch and are
  recorded here with URL, access date and the exact table cell they come from. Re-verify by opening
  each URL; nothing here is estimated or interpolated.

Outputs
- runs/iter_002/01_dataset.parquet: the 494-row iter_001 tract table plus constant columns for each
  harvested figure (units in the `column_units` schema metadata, provenance in `harvest_provenance`).
- runs/iter_002/01_world_state.json with epistemic_status "raw" (Gate 1.5 must audit it).
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
PREV_DIR = REPO / "runs" / "iter_001"
RUN_DIR = REPO / "runs" / "iter_002"
PARQUET_PATH = RUN_DIR / "01_dataset.parquet"
WORLD_STATE_PATH = RUN_DIR / "01_world_state.json"
ACCESS_DATE = "2026-12-13"

# --------------------------------------------------------------------------------------------- harvest
# Each entry: column -> (value, unit, source_id, provenance note).
HARVEST: dict[str, tuple[float, str, str, str]] = {
    # WA DSHS ALTSA "All HCS Rates" (current rates as of 2026-07-01), in-home personal care T1019.
    "wa_hca_personal_care_rate_usd_per_hour": (
        45.24, "usd_per_hour", "wa_dshs_hcs_rates_2026",
        "Home Care Agency T1019 (HQ,U2,U3,U4,U6) = $11.31 per 1/4 hour; x4 = $45.24/h",
    ),
    "wa_ip_cde_personal_care_rate_usd_per_hour": (
        39.64, "usd_per_hour", "wa_dshs_hcs_rates_2026",
        "Individual Provider via Consumer Directed Employer (253Z00CDEL) T1019 = $9.91 per 1/4 hour; x4 = $39.64/h",
    ),
    # BLS OEWS May 2025, Seattle-Tacoma-Bellevue MSA (area 0042660), cross-industry.
    "oews2025_hhpca_31_1120_employment": (
        54670.0, "jobs", "bls_oews_seattle_may2025",
        "Home Health and Personal Care Aides (31-1120): employment 54,670 (RSE 1.9%)",
    ),
    "oews2025_hhpca_31_1120_mean_usd_per_hour": (
        23.80, "usd_per_hour", "bls_oews_seattle_may2025",
        "31-1120 hourly mean wage $23.80 (wage RSE 0.6%)",
    ),
    "oews2025_hhpca_31_1120_median_usd_per_hour": (
        23.18, "usd_per_hour", "bls_oews_seattle_may2025",
        "31-1120 hourly median wage $23.18",
    ),
    "oews2025_fast_food_35_3023_median_usd_per_hour": (
        18.82, "usd_per_hour", "bls_oews_seattle_may2025",
        "Fast Food and Counter Workers (35-3023) hourly median $18.82 (mean $20.32, employment 49,190)",
    ),
    "oews2025_cashiers_41_2011_median_usd_per_hour": (
        21.26, "usd_per_hour", "bls_oews_seattle_may2025",
        "Cashiers (41-2011) hourly median $21.26 (mean $21.50, employment 30,470)",
    ),
    "oews2025_nursing_assistants_31_1131_median_usd_per_hour": (
        25.00, "usd_per_hour", "bls_oews_seattle_may2025",
        "Nursing Assistants (31-1131) hourly median $25.00 (mean $26.55, employment 16,530)",
    ),
    # City of Seattle Office of Labor Standards memo dated 2025-09-30.
    "seattle_min_wage_2026_usd_per_hour": (
        21.30, "usd_per_hour", "seattle_ols_min_wage_2026",
        "Seattle minimum wage effective 2026-01-01 = $21.30 (CPI-W indexed, +2.61%)",
    ),
    # SEIU 775 page summarising the 2025-2027 CDWA tentative agreement (individual-provider wage scale).
    "wa_ip_base_wage_2026_01_usd_per_hour": (
        22.63, "usd_per_hour", "seiu775_cdwa_ta_2025_2027",
        "IP base step (0-2,000 career care hours) effective 2026-01-01 = $22.63",
    ),
    "wa_ip_base_wage_2026_07_usd_per_hour": (
        23.54, "usd_per_hour", "seiu775_cdwa_ta_2025_2027",
        "IP base step effective 2026-07-01 = $23.54",
    ),
    "wa_ip_top_step_wage_2027_01_usd_per_hour": (
        27.44, "usd_per_hour", "seiu775_cdwa_ta_2025_2027",
        "IP top step (40,001+ hours) effective 2027-01-01 = $27.44",
    ),
    # Kim (2021), Innovation in Aging, doi:10.1093/geroni/igab049; ACS 2014-2018, n = 43,287 PCAs.
    "pca_household_employee_share": (
        0.0937, "fraction_of_pca_workers", "kim_2021_pca_nonagency_acs",
        "Household employees 9.37% of home- and community-based PCAs (all states, weighted)",
    ),
    "pca_independent_contractor_share": (
        0.1250, "fraction_of_pca_workers", "kim_2021_pca_nonagency_acs",
        "Independent contractors 12.50% (all states); 'other' states 13.70%",
    ),
    "pca_nonagency_share_other_states": (
        0.2399, "fraction_of_pca_workers", "kim_2021_pca_nonagency_acs",
        "States other than CA/NY/TX: household employees 10.29% + independent contractors 13.70%",
    ),
}

SOURCE_URLS = {
    "wa_dshs_hcs_rates_2026": "https://www.dshs.wa.gov/sites/default/files/ALTSA/msd/documents/All_HCS_Rates.pdf",
    "bls_oews_seattle_may2025": "https://data.bls.gov/oes/#/area/0042660/2025",
    "seattle_ols_min_wage_2026": "https://www.seattle.gov/documents/Departments/LaborStandards/Memo_2026_Seattle_MW_Increase.pdf",
    "seiu775_cdwa_ta_2025_2027": "https://seiu775.org/cdwata2025/",
    "kim_2021_pca_nonagency_acs": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8719739/",
}

NEW_SOURCES = [
    {
        "source_id": "wa_dshs_hcs_rates_2026",
        "publisher": "Washington State DSHS, Aging and Long-Term Support Administration (All HCS Rates, current as of 2026-07-01)",
        "source_type": "empirical_primary",
        "incentive_bias": "low_neutral",
        "cui_bono_note": (
            "Administrative rate schedule published by the Medicaid payer; it records what the state actually "
            f"pays, not a forecast. The payer has a fiscal stake in low rates, but a published schedule is a fact, "
            f"not a claim. URL {SOURCE_URLS['wa_dshs_hcs_rates_2026']} accessed {ACCESS_DATE}."
        ),
    },
    {
        "source_id": "bls_oews_seattle_may2025",
        "publisher": "U.S. Bureau of Labor Statistics, OEWS May 2025, Seattle-Tacoma-Bellevue MSA (area 0042660)",
        "source_type": "empirical_primary",
        "incentive_bias": "low_neutral",
        "cui_bono_note": (
            "Federal employer payroll survey; no stake in the outcome. Excludes self-employed, household-hired and "
            f"unpaid family caregivers. URL {SOURCE_URLS['bls_oews_seattle_may2025']} accessed {ACCESS_DATE}."
        ),
    },
    {
        "source_id": "seattle_ols_min_wage_2026",
        "publisher": "City of Seattle Office of Labor Standards (memo dated 2025-09-30)",
        "source_type": "empirical_primary",
        "incentive_bias": "low_neutral",
        "cui_bono_note": (
            "Statutory wage floor set by CPI-W indexation; a legal fact, not an estimate. Applies within Seattle "
            f"city limits only. URL {SOURCE_URLS['seattle_ols_min_wage_2026']} accessed {ACCESS_DATE}."
        ),
    },
    {
        "source_id": "seiu775_cdwa_ta_2025_2027",
        "publisher": "SEIU 775 (union) summary of the 2025-2027 Consumer Direct Care Network Washington tentative agreement",
        "source_type": "empirical_secondary",
        "incentive_bias": "political_advocacy",
        "cui_bono_note": (
            "The union that negotiated the contract publishes the wage table; it benefits from members and "
            "legislators believing wages rose. The figures are contract terms, but this is a tentative-agreement "
            f"summary, not the ratified CBA. URL {SOURCE_URLS['seiu775_cdwa_ta_2025_2027']} accessed {ACCESS_DATE}."
        ),
    },
    {
        "source_id": "kim_2021_pca_nonagency_acs",
        "publisher": "Kim, J.J. (2021), Innovation in Aging, doi:10.1093/geroni/igab049 (ACS 2014-2018 microdata)",
        "source_type": "empirical_secondary",
        "incentive_bias": "low_neutral",
        "cui_bono_note": (
            "Peer-reviewed academic estimate from federal survey microdata; no commercial stake. National, a "
            "share of WORKERS not of paid HOURS, 2014-2018 vintage, and the author notes ACS likely undercounts "
            f"household employees. URL {SOURCE_URLS['kim_2021_pca_nonagency_acs']} accessed {ACCESS_DATE}."
        ),
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_dataset() -> pd.DataFrame:
    df = pd.read_parquet(PREV_DIR / "01_dataset.parquet")
    for col, (value, _unit, _src, _note) in HARVEST.items():
        df[col] = float(value)
    return df


def write_parquet(df: pd.DataFrame) -> None:
    prev_meta = pq.read_schema(PREV_DIR / "01_dataset.parquet").metadata or {}
    units = json.loads(prev_meta.get(b"column_units", b"{}").decode("utf-8"))
    units.update({col: unit for col, (_v, unit, _s, _n) in HARVEST.items()})
    provenance = {
        col: {"source_id": src, "url": SOURCE_URLS[src], "accessed": ACCESS_DATE, "note": note}
        for col, (_v, _u, src, note) in HARVEST.items()
    }
    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = {
        **(table.schema.metadata or {}),
        b"column_units": json.dumps(units).encode("utf-8"),
        b"spatial_index": b"h3_res8",
        b"harvest_provenance": json.dumps(provenance).encode("utf-8"),
        b"carried_from": b"runs/iter_001/01_dataset.parquet",
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.replace_schema_metadata(meta), PARQUET_PATH)


def h(col: str) -> float:
    return HARVEST[col][0]


def build_world_state(checksum: str) -> dict:
    prev = json.loads((PREV_DIR / "01_world_state.json").read_text(encoding="utf-8"))
    ws = copy.deepcopy(prev)
    ws["run_id"] = "iter_002"
    ws["epistemic_status"] = "raw"
    ws["sources"] = prev["sources"] + NEW_SOURCES

    ws["hard_invariants"].update({
        "wa_medicaid_home_care_agency_rate_usd_per_hour": {
            "min": h("wa_hca_personal_care_rate_usd_per_hour"),
            "max": h("wa_hca_personal_care_rate_usd_per_hour"),
            "distribution": "administrative_point_value_effective_2026_07_01",
            "unit": "usd_per_hour",
            "source_id": "wa_dshs_hcs_rates_2026",
            "is_skewed_domain": False,
        },
        "wa_medicaid_individual_provider_cde_rate_usd_per_hour": {
            "min": h("wa_ip_cde_personal_care_rate_usd_per_hour"),
            "max": h("wa_ip_cde_personal_care_rate_usd_per_hour"),
            "distribution": "administrative_point_value_effective_2026_07_01",
            "unit": "usd_per_hour",
            "source_id": "wa_dshs_hcs_rates_2026",
            "is_skewed_domain": False,
        },
        "seattle_msa_home_care_aide_wage_oews_may2025_usd": {
            "min": h("oews2025_hhpca_31_1120_median_usd_per_hour"),
            "max": h("oews2025_hhpca_31_1120_mean_usd_per_hour"),
            "mean": h("oews2025_hhpca_31_1120_mean_usd_per_hour"),
            "median": h("oews2025_hhpca_31_1120_median_usd_per_hour"),
            "distribution": "published_mean_and_median_only_percentiles_not_harvested",
            "unit": "usd_per_hour",
            "source_id": "bls_oews_seattle_may2025",
            "is_skewed_domain": False,
        },
        "seattle_msa_competing_low_wage_occupation_median_usd_per_hour": {
            "min": h("oews2025_fast_food_35_3023_median_usd_per_hour"),
            "max": h("oews2025_nursing_assistants_31_1131_median_usd_per_hour"),
            "median": h("oews2025_cashiers_41_2011_median_usd_per_hour"),
            "distribution": "occupation_medians_35-3023_41-2011_31-1131",
            "unit": "usd_per_hour",
            "source_id": "bls_oews_seattle_may2025",
            "is_skewed_domain": False,
        },
        "seattle_minimum_wage_2026_usd_per_hour": {
            "min": h("seattle_min_wage_2026_usd_per_hour"),
            "max": h("seattle_min_wage_2026_usd_per_hour"),
            "distribution": "statutory_point_value_effective_2026_01_01",
            "unit": "usd_per_hour",
            "source_id": "seattle_ols_min_wage_2026",
            "is_skewed_domain": False,
        },
    })

    ws["uncertain_priors"].update({
        "wa_individual_provider_hourly_wage_usd": {
            "min": h("wa_ip_base_wage_2026_01_usd_per_hour"),
            "max": h("wa_ip_top_step_wage_2027_01_usd_per_hour"),
            "median": h("wa_ip_base_wage_2026_07_usd_per_hour"),
            "distribution": "contract_wage_steps_base_2026_01_to_top_2027_01",
            "unit": "usd_per_hour",
            "source_id": "seiu775_cdwa_ta_2025_2027",
            "is_skewed_domain": False,
        },
        "personal_care_aide_nonagency_worker_share": {
            "min": round(h("pca_household_employee_share") + h("pca_independent_contractor_share"), 4),
            "max": h("pca_nonagency_share_other_states"),
            "distribution": "acs_2014_2018_weighted_point_estimates_likely_undercount",
            "unit": "fraction_of_pca_workers",
            "source_id": "kim_2021_pca_nonagency_acs",
            "is_skewed_domain": False,
        },
    })

    ws["tunable_levers"].update({
        "r_mcd_index": {
            "min": 0.0,
            "max": 1.0,
            "distribution": "binary_indicator",
            "unit": "indicator_0_1_medicaid_rate_indexed_to_formal_cost",
            "source_id": "wa_dshs_hcs_rates_2026",
            "is_skewed_domain": False,
        },
        "formal_hour_credit_usd": {
            "min": 0.0,
            "max": 8.0,
            "distribution": "continuous_policy_range",
            "unit": "usd_per_delivered_agency_or_medicaid_hour",
            "source_id": "wa_dshs_hcs_rates_2026",
            "is_skewed_domain": False,
        },
    })

    ws["counter_hypotheses"] = prev["counter_hypotheses"] + [
        "CH4 (Gray-market share is a model artefact): iter_001 put 97% of paid hours in an unregulated gray sector, "
        "but ACS microdata put household employees plus independent contractors at about 22-24% of personal care "
        "aides nationally (Kim 2021), and Washington pays most Medicaid in-home care through a unionised "
        "individual-provider employer at a published rate. If the true non-agency share of paid hours is under "
        "40%, the iter_001 finding that the wage floor is inert is an artefact of the gray-wage peg, not a property "
        "of the policy. Falsified if a King County measure of paid home-care hours (e.g. a household survey or "
        "payroll-tax match) shows at least 60% of paid hours outside agencies and the CDE.",
        "CH5 (The Medicaid access cliff is a calibration artefact): iter_001 sampled the Medicaid agency base rate "
        "from [33, 40] USD/h, but DSHS pays home care agencies $45.24/h (T1019, rates as of 2026-07-01). At that "
        "rate agencies whose unit cost is near (1+benefits)*23.18 + overhead (~39 USD/h) accept Medicaid clients, "
        "so near-zero acceptance should not occur without a rate cut. Falsified if, at the published rate, King "
        "County agencies still report waitlisting most authorised Medicaid hours (e.g. DSHS unserved-hours data).",
    ]

    notes = list(prev.get("audit_notes", []))
    notes.append(
        "Agent 1 (iter_002): iter_001 audited buckets carried forward unchanged; new figures harvested on "
        f"{ACCESS_DATE} by browser/page fetch because the ETL proxy blocks these hosts; each figure's table cell is "
        "recorded in the parquet 'harvest_provenance' metadata. OEWS May 2025 percentiles (p10/p90) were not harvested."
    )
    ws["audit_notes"] = notes
    ws["dataset_path"] = "runs/iter_002/01_dataset.parquet"
    ws["checksum_sha256"] = checksum
    return ws


def main() -> None:
    if (RUN_DIR / "MANIFEST.sha256").exists():
        raise SystemExit("runs/iter_002 is sealed; refusing to overwrite.")
    df = build_dataset()
    write_parquet(df)
    checksum = sha256_file(PARQUET_PATH)
    ws = build_world_state(checksum)
    WORLD_STATE_PATH.write_text(json.dumps(ws, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {PARQUET_PATH.relative_to(REPO)} ({len(df)} rows, {df.shape[1]} cols, sha256={checksum})")
    print(f"Wrote {WORLD_STATE_PATH.relative_to(REPO)} (epistemic_status=raw)")


if __name__ == "__main__":
    main()
