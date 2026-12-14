"""Deterministic ETL ingestion for iter_005 (extends iter_004; ingest_iter_001..004.py are kept unchanged).

Why a new ingest: the iter_004 red-team audit (runs/iter_004/04_redteam_audit.json) proposes two new planner levers
(`care_fund_launch_reserve_months`, `formal_hour_credit_scope`) and shocks whose new variables need anchors the iter_004
world state lacks: a state cut to authorized Medicaid in-home hours (`medicaid_authorized_hours_multiplier`), billing for
personal care hours that were not delivered (`formal_hour_credit_billing_inflation_share`) and the public share of a wage
spillover into nursing facilities (`outside_wage_spillover_public_cost_share`). A new lever needs a bounded
`tunable_levers` entry, hence a new world state.

Inputs
- runs/iter_004/01_dataset.parquet and runs/iter_004/01_world_state.json (sealed, READ-ONLY): carried forward.
- HARVEST below: figures read on 2026-12-14 from the public documents listed per source (page fetch). Each entry
  records the exact figure and where it sits.

Not harvested (stated so the auditor and modeler do not assume otherwise)
- A wage elasticity of family members' conversion into paid IPs (`ip_family_conversion_wage_elasticity`): no study
  found; it stays a modelling assumption.
- A Washington-specific Medicaid share of nursing-facility residents or revenue: only national KFF figures were read.
- A measured rate of billed-but-not-delivered private-pay home care hours: the OIG figures below are Medicaid PCS
  claims from 2006-07 with no service record, a proxy for the shock, not its value.
- The red-team's gift-propensity, collusion, post-death accounting and FA-quantile shocks use existing variables and
  need no new data.

Outputs
- runs/iter_005/01_dataset.parquet: the iter_004 table plus constant columns for each harvested figure.
- runs/iter_005/01_world_state.json with epistemic_status "raw" (Gate 1.5 must audit it).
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
PREV_DIR = REPO / "runs" / "iter_004"
RUN_DIR = REPO / "runs" / "iter_005"
PARQUET_PATH = RUN_DIR / "01_dataset.parquet"
WORLD_STATE_PATH = RUN_DIR / "01_world_state.json"
ACCESS_DATE = "2026-12-14"

# --------------------------------------------------------------------------------------------- harvest
# Each entry: column -> (value, unit, source_id, provenance note).
HARVEST: dict[str, tuple[float, str, str, str]] = {
    # Washington State Register WSR 11-17-133 (DSHS emergency rule, filed 2011-08-24, effective 2011-08-25).
    "wa_wsr_11_17_133_avg_hour_reduction": (0.10, "fraction_of_authorized_hours", "wa_wsr_11_17_133",
                                            "'An average of ten percent acuity-based reduction is made to personal "
                                            "care service hours for adult clients receiving in-home personal care "
                                            "under Medicaid programs'"),
    "wa_wsr_11_17_133_min_hour_reduction": (0.06, "fraction_of_authorized_hours", "wa_wsr_11_17_133",
                                            "per-client reduction ranges from six percent by acuity group"),
    "wa_wsr_11_17_133_max_hour_reduction": (0.18, "fraction_of_authorized_hours", "wa_wsr_11_17_133",
                                            "to eighteen percent by acuity group"),
    # HHS OIG OEI-07-08-00430 'Inappropriate claims for Medicaid personal care services' (2010-12-13), summary page.
    "oig_oei_07_08_00430_no_service_record_claim_share": (0.02, "fraction_of_paid_pcs_claims", "oig_oei_07_08_00430",
                                                          "2% of claims (552,578), about $63 million, paid although "
                                                          "respondents had no record of providing the services "
                                                          "(Sep 2006 - Aug 2007, national sample)"),
    "oig_oei_07_08_00430_inappropriate_claim_share": (0.18, "fraction_of_paid_pcs_claims", "oig_oei_07_08_00430",
                                                      "18% of paid PCS claims (about $724 million) inappropriate "
                                                      "because attendant qualifications were undocumented"),
    # KFF '5 key facts about nursing facilities and Medicaid' (2025-05-28), citing KFF State Health Facts and NHE.
    "kff_2024_nf_residents_medicaid_primary_share": (0.60, "fraction_of_nursing_facility_residents", "kff_nf_2025",
                                                     "'over 60%' of 1.2 million nursing facility residents had "
                                                     "Medicaid as primary payer, July 2024 (a lower bound)"),
    "kff_2023_medicaid_share_institutional_ltc_spending": (0.44, "fraction_of_spending", "kff_nf_2025",
                                                           "Medicaid paid 44% of the $147 billion US institutional "
                                                           "LTC spending in 2023 (NHE; includes ICFs and CCRCs)"),
    # Washington DSHS news release on WA Cares (2023-06-27).
    "wa_cares_contribution_months_before_benefits": (36.0, "months", "wa_dshs_wa_cares_2023",
                                                     "'Workers begin contributing to WA Cares on July 1, 2023, and "
                                                     "benefits will become available July 1, 2026'"),
    "wa_cares_premium_rate_of_wages": (0.0058, "fraction_of_wages", "wa_cares_fund_how_it_works",
                                       "'contribute 0.58% of your paycheck to the fund'"),
}

SOURCE_URLS = {
    "wa_wsr_11_17_133": "https://lawfilesext.leg.wa.gov/Law/WSR/2011/17/11-17-133.htm",
    "oig_oei_07_08_00430": "https://oig.hhs.gov/reports/all/2010/inappropriate-claims-for-medicaid-personal-care-services",
    "kff_nf_2025": "https://www.kff.org/medicaid/5-key-facts-about-nursing-facilities-and-medicaid/",
    "wa_dshs_wa_cares_2023": "https://dshs.wa.gov/node/35212",
    "wa_cares_fund_how_it_works": "https://wacaresfund.wa.gov/node/26",
}

NEW_SOURCES = [
    {
        "source_id": "wa_wsr_11_17_133",
        "publisher": "Washington State Register WSR 11-17-133, DSHS emergency rule reducing in-home personal care hours "
                     "(filed 24 Aug 2011, effective 25 Aug 2011)",
        "source_type": "empirical_primary",
        "incentive_bias": "low_neutral",
        "cui_bono_note": (
            "The rule text itself, so the cut is a recorded fact rather than a claim. DSHS adopted it to meet the "
            "2011-13 operating budget (2ESHB 1087); the agency had a fiscal motive for the cut but none for misstating "
            "its size. It sets authorized base hours by acuity group; it says nothing about delivered hours or about "
            "the litigation that followed (M.R. v. Dreyfus). Statewide, 2011. "
            f"URL {SOURCE_URLS['wa_wsr_11_17_133']} accessed {ACCESS_DATE}."
        ),
    },
    {
        "source_id": "oig_oei_07_08_00430",
        "publisher": "U.S. HHS Office of Inspector General, OEI-07-08-00430 'Inappropriate claims for Medicaid personal "
                     "care services' (13 Dec 2010), report summary page",
        "source_type": "empirical_primary",
        "incentive_bias": "low_neutral",
        "cui_bono_note": (
            "Federal inspector general sampling paid Medicaid PCS claims, Sep 2006 - Aug 2007, nationally. The 2% "
            "'no record of providing services' share is the closest measured analogue to billed-but-not-delivered "
            "hours, but it covers Medicaid claims before electronic visit verification, not privately paid hours "
            "under a tax credit. An inspector general looks for problems, so the sample frame may lean toward risk. "
            f"URL {SOURCE_URLS['oig_oei_07_08_00430']} accessed {ACCESS_DATE}."
        ),
    },
    {
        "source_id": "kff_nf_2025",
        "publisher": "KFF, '5 key facts about nursing facilities and Medicaid' (28 May 2025), citing KFF State Health "
                     "Facts (2024) and CMS National Health Expenditure Accounts (2023)",
        "source_type": "empirical_secondary",
        "incentive_bias": "low_neutral",
        "cui_bono_note": (
            "Nonprofit health-policy research organization summarizing CMS data; it has no stake in nursing facility "
            "rates, though its briefs often focus on Medicaid's role. 'Over 60%' is a resident (head-count) share and a "
            "lower bound; the 44% is a spending share for all institutional LTC, including ICFs and CCRCs. National, "
            "not Washington or King County. "
            f"URL {SOURCE_URLS['kff_nf_2025']} accessed {ACCESS_DATE}."
        ),
    },
    {
        "source_id": "wa_dshs_wa_cares_2023",
        "publisher": "Washington DSHS news release 'WA Cares July 1 launch will mark critical milestone' (27 Jun 2023)",
        "source_type": "empirical_primary",
        "incentive_bias": "political_advocacy",
        "cui_bono_note": (
            "The agency that runs the program announcing its own launch, so its framing is promotional. Only the "
            "statutory dates are used (contributions from 1 Jul 2023, benefits from 1 Jul 2026), which are law, not "
            "claims. It is a precedent for a state care fund building 36 months of reserves before paying benefits; "
            "it gives no reserve balance. "
            f"URL {SOURCE_URLS['wa_dshs_wa_cares_2023']} accessed {ACCESS_DATE}."
        ),
    },
    {
        "source_id": "wa_cares_fund_how_it_works",
        "publisher": "WA Cares Fund (Washington DSHS / ESD / HCA), 'How the fund works' web page",
        "source_type": "empirical_primary",
        "incentive_bias": "political_advocacy",
        "cui_bono_note": (
            "Program's own explainer, promotional in tone. The 0.58% premium rate and the $36,500 benefit are set in "
            "statute and are used only as context for the reserve lever. "
            f"URL {SOURCE_URLS['wa_cares_fund_how_it_works']} accessed {ACCESS_DATE}."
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
        b"carried_from": b"runs/iter_004/01_dataset.parquet",
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.replace_schema_metadata(meta), PARQUET_PATH)


def h(col: str) -> float:
    return HARVEST[col][0]


def build_world_state(checksum: str) -> dict:
    prev = json.loads((PREV_DIR / "01_world_state.json").read_text(encoding="utf-8"))
    ws = copy.deepcopy(prev)
    ws["run_id"] = "iter_005"
    ws["epistemic_status"] = "raw"
    ws["sources"] = prev["sources"] + NEW_SOURCES

    ws["hard_invariants"].update({
        "wa_2011_in_home_personal_care_average_hour_reduction": {
            "min": h("wa_wsr_11_17_133_avg_hour_reduction"),
            "max": h("wa_wsr_11_17_133_avg_hour_reduction"),
            "median": h("wa_wsr_11_17_133_avg_hour_reduction"),
            "distribution": "rule_text_statewide_average_acuity_based_cut_2011",
            "unit": "fraction_of_authorized_hours",
            "source_id": "wa_wsr_11_17_133",
            "is_skewed_domain": False,
        },
    })

    ws["uncertain_priors"].update({
        "wa_2011_in_home_personal_care_hour_reduction_by_acuity": {
            "min": h("wa_wsr_11_17_133_min_hour_reduction"),
            "max": h("wa_wsr_11_17_133_max_hour_reduction"),
            "median": h("wa_wsr_11_17_133_avg_hour_reduction"),
            "distribution": "range_of_per_client_cuts_across_acuity_groups_average_0_10",
            "unit": "fraction_of_authorized_hours",
            "source_id": "wa_wsr_11_17_133",
            "is_skewed_domain": False,
        },
        "pcs_paid_claims_without_service_record_share": {
            "min": h("oig_oei_07_08_00430_no_service_record_claim_share"),
            "max": h("oig_oei_07_08_00430_no_service_record_claim_share"),
            "distribution": "point_value_national_medicaid_pcs_2006_2007_pre_evv_proxy_for_billed_not_delivered_hours",
            "unit": "fraction_of_paid_pcs_claims",
            "source_id": "oig_oei_07_08_00430",
            "is_skewed_domain": False,
        },
        "pcs_paid_claims_inappropriate_share_undocumented_qualifications": {
            "min": h("oig_oei_07_08_00430_inappropriate_claim_share"),
            "max": h("oig_oei_07_08_00430_inappropriate_claim_share"),
            "distribution": "point_value_national_2006_2007_documentation_failure_not_phantom_hours",
            "unit": "fraction_of_paid_pcs_claims",
            "source_id": "oig_oei_07_08_00430",
            "is_skewed_domain": False,
        },
        "medicaid_public_share_of_nursing_facility_wage_costs": {
            "min": h("kff_2023_medicaid_share_institutional_ltc_spending"),
            "max": h("kff_2024_nf_residents_medicaid_primary_share"),
            "distribution": "range_spending_share_2023_to_resident_share_2024_national_lower_bounds_differ_in_basis",
            "unit": "fraction",
            "source_id": "kff_nf_2025",
            "is_skewed_domain": False,
        },
        "state_care_fund_prefunding_months_precedent": {
            "min": h("wa_cares_contribution_months_before_benefits"),
            "max": h("wa_cares_contribution_months_before_benefits"),
            "distribution": "point_value_wa_cares_statutory_contribution_period_before_benefits",
            "unit": "months",
            "source_id": "wa_dshs_wa_cares_2023",
            "is_skewed_domain": False,
        },
    })

    ws["tunable_levers"].update({
        "care_fund_launch_reserve_months": {
            "min": 0.0,
            "max": h("wa_cares_contribution_months_before_benefits"),
            "distribution": "integer_months_the_care_fund_collects_the_earmark_before_paying_any_item_upper_bound_wa_cares_precedent",
            "unit": "months",
            "source_id": "wa_dshs_wa_cares_2023",
            "is_skewed_domain": False,
        },
        "formal_hour_credit_scope": {
            "min": 0.0,
            "max": 1.0,
            "distribution": "binary_policy_switch_0_all_formal_hours_1_medicaid_and_ip_hours_only",
            "unit": "indicator",
            "source_id": "wa_dshs_hcs_rates_2026",
            "is_skewed_domain": False,
        },
    })

    ws["counter_hypotheses"] = prev["counter_hypotheses"] + [
        "CH11 (Access ratios hide authorization cuts): A state under budget pressure cuts authorized in-home hours "
        "rather than rates or eligibility; Washington did this in 2011 (an average 10% acuity-based cut, 6-18% by group, "
        "WSR 11-17-133). Any access metric with authorized hours in its denominator then stays flat or rises while "
        "delivered care falls, so a policy that looks access-neutral can hide a fall in care. Falsified if, after an "
        "authorization cut, delivered hours per client fall by less than one third of the cut (clients make up hours "
        "elsewhere) or unmet-need measures from assessments do not rise.",
    ]

    notes = list(prev.get("audit_notes", []))
    notes.append(
        f"Agent 1 (iter_005): iter_004 audited buckets carried forward unchanged; new figures harvested on {ACCESS_DATE} "
        "by page fetch. New levers: care_fund_launch_reserve_months [0, 36] (red-team iter_004 shock 3; the upper bound is "
        "WA Cares' 36-month contribution period before benefits) and formal_hour_credit_scope [0, 1] (shock 10). Anchors "
        "added for shocks: the 2011 WA authorized-hour cut (shock 2), Medicaid PCS claims without a service record "
        "(OIG 2010, a proxy for shock 7) and Medicaid's share of nursing facility residents and institutional LTC spending "
        "(KFF, national, shock 12). Not in the world state: a wage elasticity of family IP conversion (shock 8; no data)."
    )
    ws["audit_notes"] = notes
    ws["dataset_path"] = "runs/iter_005/01_dataset.parquet"
    ws["checksum_sha256"] = checksum
    return ws


def main() -> None:
    if (RUN_DIR / "MANIFEST.sha256").exists():
        raise SystemExit("runs/iter_005 is sealed; refusing to overwrite.")
    df = build_dataset()
    write_parquet(df)
    checksum = sha256_file(PARQUET_PATH)
    ws = build_world_state(checksum)
    WORLD_STATE_PATH.write_text(json.dumps(ws, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {PARQUET_PATH.relative_to(REPO)} ({len(df)} rows, {df.shape[1]} cols, sha256={checksum})")
    print(f"Wrote {WORLD_STATE_PATH.relative_to(REPO)} (epistemic_status=raw)")


if __name__ == "__main__":
    main()
