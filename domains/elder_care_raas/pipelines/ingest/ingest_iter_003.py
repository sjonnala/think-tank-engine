"""Deterministic ETL ingestion for iter_003 (extends iter_002; ingest_iter_001.py and ingest_iter_002.py are kept unchanged).

Why a new ingest: the iter_002 red-team audit (runs/iter_002/04_redteam_audit.json) proposes two new planner
levers (`voucher_payment_lag_months`, `voucher_price_reference_cap`) and three shocks that need anchors the
iter_002 world state lacks: an aide separation hazard (`aide_monthly_attrition_hazard`), agency cost-report
padding (`agency_reported_overhead_padding`) and an aide-supply ratio (`aide_supply_need_ratio`). A new lever
needs a bounded `tunable_levers` entry, hence a new world state.

Inputs
- runs/iter_002/01_dataset.parquet and runs/iter_002/01_world_state.json (sealed, READ-ONLY): carried forward.
- HARVEST below: figures read on 2026-12-14 from the public pages listed per source. The ETL runtime's proxy
  refuses these hosts (and the Census data API needs a registered key), so the values were read with a page
  fetch and are recorded here with URL, access date and the exact cell they come from. Re-verify by opening
  each URL; nothing here is estimated or interpolated except the two ratios marked "derived".

Not harvested (stated so the auditor and modeler do not assume otherwise)
- Census QWI turnover for NAICS 6216 / 6241 in King County: the bulk files are 100s of MB and the API needs a
  key; left for a later iteration. The JOLTS figure below is the national health-care-and-social-assistance
  SECTOR rate, a proxy that includes hospitals and so is likely below home-care turnover.
- A King County aide headcount per care-needing household: no source found; `aide_supply_need_ratio` stays a
  modelling assumption (see audit note). The OEWS MSA headcount (54,670) is already in the iter_002 parquet.
- No primary source measures how much agencies pad Medicaid cost reports. The CMS PERM rate below measures
  improper payments in general (mostly documentation errors), not padding; it is context, not a calibration.

Outputs
- runs/iter_003/01_dataset.parquet: the iter_002 table plus constant columns for each harvested figure.
- runs/iter_003/01_world_state.json with epistemic_status "raw" (Gate 1.5 must audit it).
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
PREV_DIR = REPO / "runs" / "iter_002"
RUN_DIR = REPO / "runs" / "iter_003"
PARQUET_PATH = RUN_DIR / "01_dataset.parquet"
WORLD_STATE_PATH = RUN_DIR / "01_world_state.json"
ACCESS_DATE = "2026-12-14"

# --------------------------------------------------------------------------------------------- harvest
# Each entry: column -> (value, unit, source_id, provenance note).
HARVEST: dict[str, tuple[float, str, str, str]] = {
    # BLS JOLTS via FRED, series JTS6200TSR (seasonally adjusted), monthly observations shown on the series page.
    "jolts_hcsa_total_sep_rate_2026_05": (0.027, "fraction_of_employment_per_month", "bls_jolts_hcsa_fred",
                                          "JTS6200TSR May 2026 = 2.7"),
    "jolts_hcsa_total_sep_rate_2026_06": (0.028, "fraction_of_employment_per_month", "bls_jolts_hcsa_fred",
                                          "JTS6200TSR Jun 2026 = 2.8"),
    "jolts_hcsa_total_sep_rate_2026_07": (0.029, "fraction_of_employment_per_month", "bls_jolts_hcsa_fred",
                                          "JTS6200TSR Jul 2026 = 2.9"),
    "jolts_hcsa_total_sep_rate_2026_08": (0.030, "fraction_of_employment_per_month", "bls_jolts_hcsa_fred",
                                          "JTS6200TSR Aug 2026 = 3.0"),
    "jolts_hcsa_total_sep_rate_2026_09": (0.028, "fraction_of_employment_per_month", "bls_jolts_hcsa_fred",
                                          "JTS6200TSR Sep 2026 = 2.8"),
    # WA ESD / BLS projections for SOC 31-1120 (WTB slide deck, slides 19, 23-24).
    "wa_hhpca_31_1120_employment_2024": (100220.0, "jobs", "wa_esd_wtb_healthcare_2025",
                                         "Home Health and Personal Care Aides employment 2024 = 100,220"),
    "wa_hhpca_31_1120_annual_openings_2023_2028": (31699.0, "openings_per_year", "wa_esd_wtb_healthcare_2025",
                                                   "Projected average annual total openings 2023-2028 = 31,699 "
                                                   "(of which growth 1,350)"),
    "wa_hhpca_31_1120_replacement_openings_ratio": (
        round((31699.0 - 1350.0) / 100220.0, 4), "fraction_of_employment_per_year", "wa_esd_wtb_healthcare_2025",
        "derived: (31,699 - 1,350 growth openings) / 100,220 = occupational separations (exits + transfers) per job "
        "per year; excludes job-to-job moves within the occupation, so it is a lower bound on employer turnover",
    ),
    # Trade press report of the HCHCS 2026-2027 Home Care Salary & Benefits Report.
    "hchcs_2026_home_care_aide_annual_turnover": (0.3411, "fraction_of_headcount_per_year", "hchcs_home_care_2026",
                                                  "national average home care aide turnover 34.11%, ~1,853 respondents"),
    # CMS PERM, reporting year 2025 Medicaid improper payment rates (rolling RY2023-RY2025 cycles).
    "cms_perm_ry2025_medicaid_overall": (0.0612, "fraction_of_payments", "cms_perm_ry2025",
                                         "Medicaid overall improper payment rate RY2025 = 6.12%"),
    "cms_perm_ry2025_medicaid_ffs": (0.0460, "fraction_of_payments", "cms_perm_ry2025",
                                     "Medicaid fee-for-service component RY2025 = 4.60%"),
}

SOURCE_URLS = {
    "bls_jolts_hcsa_fred": "https://fred.stlouisfed.org/series/JTS6200TSR",
    "wa_esd_wtb_healthcare_2025": "https://wtb.wa.gov/wp-content/uploads/2025/09/The-Heartbeat-of-Washington-Health-care-Industry-Trends-and-Workforce-Insights.pdf",
    "hchcs_home_care_2026": "https://homehealthcarenews.com/2026/11/home-care-aide-turnover-hits-34-amid-modest-pay-bumps-smaller-bonuses/",
    "cms_perm_ry2025": "https://www.cms.gov/files/document/2025-perm-medicaid-improper-payment-rates.pdf",
}

NEW_SOURCES = [
    {
        "source_id": "bls_jolts_hcsa_fred",
        "publisher": "U.S. Bureau of Labor Statistics, Job Openings and Labor Turnover Survey, total separations rate, "
                     "health care and social assistance (series JTS6200TSR, read on FRED)",
        "source_type": "empirical_primary",
        "incentive_bias": "low_neutral",
        "cui_bono_note": (
            "Federal establishment survey; no stake. National SECTOR rate (hospitals, nursing homes, ambulatory and "
            "social assistance together), not home-care aides in King County, so it is a proxy and likely a lower "
            "bound for home care. Seasonally adjusted May-Sep 2026 values read from the FRED series page (FRED's "
            f"cached copy dated 2026-11-30). URL {SOURCE_URLS['bls_jolts_hcsa_fred']} accessed {ACCESS_DATE}."
        ),
    },
    {
        "source_id": "wa_esd_wtb_healthcare_2025",
        "publisher": "Washington Workforce Training and Education Coordinating Board, 'The Heartbeat of Washington' "
                     "(Sep 2025), citing WA ESD/LMIR and BLS employment projections",
        "source_type": "projection",
        "incentive_bias": "low_neutral",
        "cui_bono_note": (
            "State workforce agency deck. The 2024 employment count is an OEWS estimate; the openings are BLS-method "
            "PROJECTIONS (labour-force exits + occupational transfers + growth), so the openings ratio is a modelled "
            "separation rate, not a measured turnover rate, and excludes moves between agencies. The board has a mild "
            "programme interest in showing workforce need. "
            f"URL {SOURCE_URLS['wa_esd_wtb_healthcare_2025']} accessed {ACCESS_DATE}."
        ),
    },
    {
        "source_id": "hchcs_home_care_2026",
        "publisher": "Home Health Care News (trade press) reporting the Hospital & Healthcare Compensation Services "
                     "2026-2027 Home Care Salary & Benefits Report, supported by the National Alliance for Care at "
                     "Home, LeadingAge and VNAA",
        "source_type": "advocacy_or_media",
        "incentive_bias": "political_advocacy",
        "cui_bono_note": (
            "Compensation survey of member agencies, sold commercially and supported by provider trade associations "
            "that lobby for higher Medicaid rates and so gain from high reported turnover. Self-selected respondents "
            "(~1,853), national, turnover not defined in the article. Read via trade press, not the report itself. "
            f"URL {SOURCE_URLS['hchcs_home_care_2026']} accessed {ACCESS_DATE}."
        ),
    },
    {
        "source_id": "cms_perm_ry2025",
        "publisher": "Centers for Medicare & Medicaid Services, Payment Error Rate Measurement (PERM), reporting year "
                     "2025 Medicaid improper payment rates",
        "source_type": "empirical_primary",
        "incentive_bias": "low_neutral",
        "cui_bono_note": (
            "Federal statistical audit of sampled claims; the payer has an interest in a low rate but the method is "
            "published. National, all Medicaid services, rolling over three cycles that include the 2023-2025 "
            "unwinding; most errors are documentation or eligibility errors, not fraud or cost padding. "
            f"URL {SOURCE_URLS['cms_perm_ry2025']} accessed {ACCESS_DATE}."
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
    provenance = json.loads(prev_meta.get(b"harvest_provenance", b"{}").decode("utf-8"))
    provenance.update({
        col: {"source_id": src, "url": SOURCE_URLS[src], "accessed": ACCESS_DATE, "note": note}
        for col, (_v, _u, src, note) in HARVEST.items()
    })
    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = {
        **(table.schema.metadata or {}),
        b"column_units": json.dumps(units).encode("utf-8"),
        b"spatial_index": b"h3_res8",
        b"harvest_provenance": json.dumps(provenance).encode("utf-8"),
        b"carried_from": b"runs/iter_002/01_dataset.parquet",
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.replace_schema_metadata(meta), PARQUET_PATH)


def h(col: str) -> float:
    return HARVEST[col][0]


def build_world_state(checksum: str) -> dict:
    prev = json.loads((PREV_DIR / "01_world_state.json").read_text(encoding="utf-8"))
    ws = copy.deepcopy(prev)
    ws["run_id"] = "iter_003"
    ws["epistemic_status"] = "raw"
    ws["sources"] = prev["sources"] + NEW_SOURCES

    jolts = sorted(h(f"jolts_hcsa_total_sep_rate_2026_{m:02d}") for m in (5, 6, 7, 8, 9))
    ws["hard_invariants"].update({
        "us_health_care_social_assistance_total_separations_rate_monthly": {
            "min": jolts[0],
            "max": jolts[-1],
            "median": jolts[2],
            "distribution": "jolts_sa_monthly_observations_may_sep_2026_sector_level",
            "unit": "fraction_of_employment_per_month",
            "source_id": "bls_jolts_hcsa_fred",
            "is_skewed_domain": False,
        },
        "us_medicaid_improper_payment_rate_ry2025": {
            "min": h("cms_perm_ry2025_medicaid_ffs"),
            "max": h("cms_perm_ry2025_medicaid_overall"),
            "median": h("cms_perm_ry2025_medicaid_overall"),
            "distribution": "perm_rolling_rate_ffs_component_and_overall_not_a_padding_measure",
            "unit": "fraction_of_payments",
            "source_id": "cms_perm_ry2025",
            "is_skewed_domain": False,
        },
    })

    ws["uncertain_priors"].update({
        "wa_home_care_aide_occupational_separations_rate_annual": {
            "min": h("wa_hhpca_31_1120_replacement_openings_ratio"),
            "max": h("wa_hhpca_31_1120_replacement_openings_ratio"),
            "distribution": "bls_method_projection_2023_2028_exits_plus_transfers_lower_bound_on_turnover",
            "unit": "fraction_of_employment_per_year",
            "source_id": "wa_esd_wtb_healthcare_2025",
            "is_skewed_domain": False,
        },
        "home_care_aide_annual_turnover_rate_industry_survey": {
            "min": h("hchcs_2026_home_care_aide_annual_turnover"),
            "max": h("hchcs_2026_home_care_aide_annual_turnover"),
            "distribution": "trade_association_survey_point_value_definition_unstated",
            "unit": "fraction_of_headcount_per_year",
            "source_id": "hchcs_home_care_2026",
            "is_skewed_domain": False,
        },
    })

    ws["tunable_levers"].update({
        "voucher_payment_lag_months": {
            "min": 0.0,
            "max": 2.0,
            "distribution": "integer_policy_range",
            "unit": "months_a_unit_must_be_verified_active_before_voucher_payment",
            "source_id": "raas_industry_projections_2026",
            "is_skewed_domain": False,
        },
        "voucher_price_reference_cap": {
            "min": 1.0,
            "max": 2.0,
            "distribution": "continuous_policy_range_2_means_effectively_uncapped",
            "unit": "ratio_of_voucher_eligible_price_to_pre_commitment_t23_price",
            "source_id": "raas_industry_projections_2026",
            "is_skewed_domain": False,
        },
    })

    ws["counter_hypotheses"] = prev["counter_hypotheses"] + [
        "CH7 (Churn, not headcount, caps formal supply): Formal home-care capacity is limited less by how many aides "
        "an agency can hire at a given wage than by how fast they leave. National sector separations run about 2.8% "
        "a month (JOLTS, health care and social assistance), provider surveys report about 34% annual aide turnover, "
        "and Washington projects about 30% of 31-1120 jobs to open each year from exits and transfers alone. With "
        "that churn, wage floors and per-hour credits raise formal hours mainly through retention, and a policy that "
        "lifts wages without changing turnover will show far smaller supply gains than a static headcount model "
        "predicts. Falsified if, in King County agency payroll or QWI data, aide separation rates do not fall when "
        "agency wages rise relative to the competing low-wage occupations (e.g. no change after the 2026 IP wage "
        "steps), or if annual aide separations are below 15%.",
    ]

    notes = list(prev.get("audit_notes", []))
    notes.append(
        f"Agent 1 (iter_003): iter_002 audited buckets carried forward unchanged; new figures harvested on {ACCESS_DATE} "
        "by page fetch (the ETL proxy blocks these hosts and the Census QWI API needs a key). New levers: "
        "voucher_payment_lag_months [0, 2] and voucher_price_reference_cap [1, 2] (red-team iter_002 shocks). Not in "
        "the world state, by design: agency cost-report padding (no primary measure exists; PERM is context only) and "
        "the aide-supply-to-need ratio (no King County headcount per care-needing household found); both stay "
        "modelling assumptions for Agent 2's register, not data."
    )
    ws["audit_notes"] = notes
    ws["dataset_path"] = "runs/iter_003/01_dataset.parquet"
    ws["checksum_sha256"] = checksum
    return ws


def main() -> None:
    if (RUN_DIR / "MANIFEST.sha256").exists():
        raise SystemExit("runs/iter_003 is sealed; refusing to overwrite.")
    df = build_dataset()
    write_parquet(df)
    checksum = sha256_file(PARQUET_PATH)
    ws = build_world_state(checksum)
    WORLD_STATE_PATH.write_text(json.dumps(ws, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {PARQUET_PATH.relative_to(REPO)} ({len(df)} rows, {df.shape[1]} cols, sha256={checksum})")
    print(f"Wrote {WORLD_STATE_PATH.relative_to(REPO)} (epistemic_status=raw)")


if __name__ == "__main__":
    main()
