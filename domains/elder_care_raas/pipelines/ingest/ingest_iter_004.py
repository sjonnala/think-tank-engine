"""Deterministic ETL ingestion for iter_004 (extends iter_003; ingest_iter_001..003.py are kept unchanged).

Why a new ingest: the iter_003 red-team audit (runs/iter_003/04_redteam_audit.json) proposes one new planner lever
(`voucher_vendor_screening_ban`) and shocks that need anchors the iter_003 world state lacks: how much of a voucher
or overpayment clawback is actually recovered (`voucher_clawback_collection_rate`), how many Washington individual
providers (IPs) are family members (`ip_family_conversion_share`), how Medicaid in-home clients split between IPs and
agencies (`ip_medicaid_hour_share_max`), and how far a wage floor spills over to nearby wages
(`outside_wage_floor_spillover_elasticity`). A new lever needs a bounded `tunable_levers` entry, hence a new world state.

Inputs
- runs/iter_003/01_dataset.parquet and runs/iter_003/01_world_state.json (sealed, READ-ONLY): carried forward.
- HARVEST below: figures read on 2026-12-14 from the public documents listed per source (page fetch; the ETL
  runtime's proxy refuses several of these hosts). Each entry records the exact figure and where it sits.

Not harvested (stated so the auditor and modeler do not assume otherwise)
- The IP vs agency split of Medicaid in-home HOURS (only a client share was found) and any King County split: DSHS
  ALTSA's provider-type maps (April 2024 claims) are images without readable counts.
- A recovery rate for clawbacks from a dissolved or re-formed vendor: no source measures it. GAO-14-25 measures state
  recovery of audit-identified Medicaid overpayments from providers that still exist, an UPPER bound for the shock.
- IP-employer throughput or outage data, aide certification lags and an entry-response elasticity: none found;
  `ip_channel_capacity_multiplier` and `aide_entry_relative_pay_basis` stay modelling assumptions.
- Wage response of competing employers to a SECTORAL floor: no study found. Cengiz et al. measure spillovers of
  economy-wide minimum wages up the low-wage distribution, which is a proxy, not the shock's elasticity.

Outputs
- runs/iter_004/01_dataset.parquet: the iter_003 table plus constant columns for each harvested figure.
- runs/iter_004/01_world_state.json with epistemic_status "raw" (Gate 1.5 must audit it).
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
PREV_DIR = REPO / "runs" / "iter_003"
RUN_DIR = REPO / "runs" / "iter_004"
PARQUET_PATH = RUN_DIR / "01_dataset.parquet"
WORLD_STATE_PATH = RUN_DIR / "01_world_state.json"
ACCESS_DATE = "2026-12-14"

# --------------------------------------------------------------------------------------------- harvest
# Each entry: column -> (value, unit, source_id, provenance note).
HARVEST: dict[str, tuple[float, str, str, str]] = {
    # WA State Auditor, performance audit on I-1163 family exemptions (2019-02-21), pp. 10 and 15, Exhibits 1-2.
    "wa_sao_2019_ip_total": (41000.0, "individual_providers", "wa_sao_2019_i1163_family_exemptions",
                             "Exhibit 1 (p. 10): about 41,000 individual providers (DSHS data)"),
    "wa_sao_2019_ip_family_exempt": (24000.0, "individual_providers", "wa_sao_2019_i1163_family_exemptions",
                                     "Exhibit 2 (p. 15): 24,000 IPs exempt from training due to family relationship "
                                     "(parents and adult children only)"),
    "wa_sao_2019_ip_family_exempt_share": (
        round(24000.0 / 41000.0, 4), "fraction_of_individual_providers", "wa_sao_2019_i1163_family_exemptions",
        "derived: 24,000 / 41,000; the report text says 'almost 60 percent'. Family exemption covers only parents "
        "and adult children, so the share of IPs related to their client is at least this",
    ),
    # WA State Auditor, performance audit 'Evaluating success restoring quality home care' (2026-07-06), p. 9 and p. 20.
    "wa_sao_2026_ltc_clients_ip_share": (0.53, "fraction_of_medicaid_ltc_clients", "wa_sao_2026_i1163_quality",
                                         "p. 9: 'about half (53%) of clients eligible for Medicaid long-term care are "
                                         "cared for by individual providers' (no period or denominator stated)"),
    "wa_sao_2026_in_home_personal_care_clients_fy2024": (78000.0, "clients", "wa_sao_2026_i1163_quality",
                                                         "p. 20: about 78,000 Medicaid clients received in-home "
                                                         "personal care in FY 2024"),
    # GAO-14-25 (Medicaid: CMS should ensure that states clearly report overpayments), product page summary.
    "gao_14_25_overpayments_identified_musd": (20.4, "million_usd", "gao_14_25",
                                               "federal audits initially identified about $20.4 million (19 states, "
                                               "June 2007 - Feb 2012)"),
    "gao_14_25_overpayments_net_musd": (13.3, "million_usd", "gao_14_25", "net overpayments $13.3 million"),
    "gao_14_25_overpayments_recovered_musd": (9.8, "million_usd", "gao_14_25", "states recovered $9.8 million"),
    "gao_14_25_recovery_share_of_net": (round(9.8 / 13.3, 4), "fraction", "gao_14_25",
                                        "derived: 9.8 / 13.3 (the remaining $3.5 million was still being recovered)"),
    "gao_14_25_recovery_share_of_identified": (round(9.8 / 20.4, 4), "fraction", "gao_14_25",
                                               "derived: 9.8 / 20.4"),
    # Cengiz, Dube, Lindner and Zipperer (2019), QJE 134(3), author copy at UCL Discovery, pp. 2, 15 and 22.
    "cdlz_2019_spillover_share_of_wage_increase": (0.397, "fraction_of_total_wage_effect", "cengiz_et_al_2019",
                                                   "p. 22: ripple effect = 39.7% (s.e. 11.9%) of the total wage "
                                                   "effect"),
    "cdlz_2019_spillover_share_se": (0.119, "fraction", "cengiz_et_al_2019", "p. 22: standard error 11.9%"),
    "cdlz_2019_spillover_reach_usd": (3.0, "usd_per_hour_above_new_minimum", "cengiz_et_al_2019",
                                      "p. 2: spillovers extend up to $3 above the minimum wage"),
    "cdlz_2019_affected_wage_increase": (0.068, "fraction", "cengiz_et_al_2019",
                                         "pp. 2, 15: average wage of affected workers rose ~6.8% (s.e. 1.0%); 4.1% "
                                         "without spillovers"),
}

SOURCE_URLS = {
    "wa_sao_2019_i1163_family_exemptions": "https://www.sao.wa.gov/sites/default/files/audit_reports/PA_I-1163-Extending_Family_Exemptions_ar1023358.pdf",
    "wa_sao_2026_i1163_quality": "https://sao.wa.gov/sites/default/files/audit_reports/PA_Evaluating_Success_Restoring-Quality-Home-Care_I-1163_ar-1040119.pdf",
    "gao_14_25": "https://www.gao.gov/products/GAO-14-25",
    "cengiz_et_al_2019": "https://discovery-pp.ucl.ac.uk/10072209/1/CDLZ_qje.pdf",
}

NEW_SOURCES = [
    {
        "source_id": "wa_sao_2019_i1163_family_exemptions",
        "publisher": "Office of the Washington State Auditor, performance audit 'Extending family exemptions' under "
                     "I-1163 (report 1023358, 21 Feb 2019), citing DSHS provider data",
        "source_type": "empirical_primary",
        "incentive_bias": "low_neutral",
        "cui_bono_note": (
            "Independent state auditor counting DSHS administrative records; no stake in the share. Data are from about "
            "2018, statewide, and count IPs exempt from training because they are a parent or adult child of the "
            "client, so the related-to-client share is a lower bound (spouses are not IPs; siblings, friends and other "
            "relatives are not exempt). It counts providers, not hours. "
            f"URL {SOURCE_URLS['wa_sao_2019_i1163_family_exemptions']} accessed {ACCESS_DATE}."
        ),
    },
    {
        "source_id": "wa_sao_2026_i1163_quality",
        "publisher": "Office of the Washington State Auditor, performance audit 'Evaluating success restoring quality "
                     "home care' (I-1163; report 1040119, 6 Jul 2026)",
        "source_type": "empirical_primary",
        "incentive_bias": "low_neutral",
        "cui_bono_note": (
            "Independent state auditor. The 53% IP share is stated without a period, source or denominator; the "
            "sentence that follows lists agency, assisted living and adult family home providers, so the denominator "
            "may include facility clients and the in-home IP share would then be higher. It is a client share, not an "
            "hour share. The 78,000 FY 2024 in-home personal care clients come from the audit's own data work. "
            f"URL {SOURCE_URLS['wa_sao_2026_i1163_quality']} accessed {ACCESS_DATE}."
        ),
    },
    {
        "source_id": "gao_14_25",
        "publisher": "U.S. Government Accountability Office, GAO-14-25 'Medicaid: CMS should ensure that states clearly "
                     "report overpayments' (product page summary)",
        "source_type": "empirical_primary",
        "incentive_bias": "low_neutral",
        "cui_bono_note": (
            "Congressional audit agency reviewing 19 states' recovery of overpayments that federal audits identified "
            "(June 2007 - Feb 2012). These are going-concern providers with no incentive to dissolve, so the recovery "
            "share is an upper bound for a fraudulent vendor that exits or re-forms. Small dollar base; national; "
            "not fraud-specific. Publication date not shown on the product page. "
            f"URL {SOURCE_URLS['gao_14_25']} accessed {ACCESS_DATE}."
        ),
    },
    {
        "source_id": "cengiz_et_al_2019",
        "publisher": "Cengiz, Dube, Lindner and Zipperer, 'The effect of minimum wages on low-wage jobs', Quarterly "
                     "Journal of Economics 134(3), 2019 (author copy, UCL Discovery)",
        "source_type": "empirical_secondary",
        "incentive_bias": "low_neutral",
        "cui_bono_note": (
            "Peer-reviewed study of 138 US state minimum-wage increases using a bunching estimator. It measures how far "
            "wage gains ripple up the LOW-WAGE distribution after an economy-wide minimum wage rise; it does not measure "
            "how competing employers respond to a floor that covers one sector (home care), which is the red-team "
            "shock. Authors are associated with work finding small employment effects, a known position in the "
            "minimum-wage debate. "
            f"URL {SOURCE_URLS['cengiz_et_al_2019']} accessed {ACCESS_DATE}."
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
        b"carried_from": b"runs/iter_003/01_dataset.parquet",
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.replace_schema_metadata(meta), PARQUET_PATH)


def h(col: str) -> float:
    return HARVEST[col][0]


def h(col: str) -> float:
    return HARVEST[col][0]


def build_world_state(checksum: str) -> dict:
    prev = json.loads((PREV_DIR / "01_world_state.json").read_text(encoding="utf-8"))
    ws = copy.deepcopy(prev)
    ws["run_id"] = "iter_004"
    ws["epistemic_status"] = "raw"
    ws["sources"] = prev["sources"] + NEW_SOURCES

    ws["hard_invariants"].update({
        "wa_medicaid_in_home_personal_care_clients_fy2024": {
            "min": h("wa_sao_2026_in_home_personal_care_clients_fy2024"),
            "max": h("wa_sao_2026_in_home_personal_care_clients_fy2024"),
            "median": h("wa_sao_2026_in_home_personal_care_clients_fy2024"),
            "distribution": "state_audit_count_statewide_fy2024_approximate",
            "unit": "clients",
            "source_id": "wa_sao_2026_i1163_quality",
            "is_skewed_domain": False,
        },
    })

    se = h("cdlz_2019_spillover_share_se")
    sp = h("cdlz_2019_spillover_share_of_wage_increase")
    ws["uncertain_priors"].update({
        "wa_ip_family_member_share_lower_bound": {
            "min": h("wa_sao_2019_ip_family_exempt_share"),
            "max": h("wa_sao_2019_ip_family_exempt_share"),
            "distribution": "point_value_2019_statewide_parent_or_adult_child_exemptions_lower_bound_on_family_share",
            "unit": "fraction_of_individual_providers",
            "source_id": "wa_sao_2019_i1163_family_exemptions",
            "is_skewed_domain": False,
        },
        "wa_medicaid_ltc_client_share_served_by_individual_providers": {
            "min": h("wa_sao_2026_ltc_clients_ip_share"),
            "max": h("wa_sao_2026_ltc_clients_ip_share"),
            "distribution": "point_value_statewide_denominator_unstated_may_include_facility_clients",
            "unit": "fraction_of_medicaid_ltc_clients",
            "source_id": "wa_sao_2026_i1163_quality",
            "is_skewed_domain": False,
        },
        "medicaid_overpayment_recovery_share_going_concern_providers": {
            "min": h("gao_14_25_recovery_share_of_identified"),
            "max": h("gao_14_25_recovery_share_of_net"),
            "distribution": "range_recovered_over_identified_to_recovered_over_net_upper_bound_for_exiting_vendors",
            "unit": "fraction_of_overpayment_dollars",
            "source_id": "gao_14_25",
            "is_skewed_domain": False,
        },
        "minimum_wage_spillover_share_of_wage_effect": {
            "min": round(sp - 1.645 * se, 4),
            "max": round(sp + 1.645 * se, 4),
            "median": sp,
            "distribution": "normal_90pct_interval_from_point_estimate_and_se_economy_wide_minimum_wage_proxy",
            "unit": "fraction_of_total_wage_effect",
            "source_id": "cengiz_et_al_2019",
            "is_skewed_domain": False,
        },
        "minimum_wage_spillover_reach_usd_per_hour": {
            "min": 0.0,
            "max": h("cdlz_2019_spillover_reach_usd"),
            "distribution": "spillovers_extend_up_to_this_many_dollars_above_the_new_minimum",
            "unit": "usd_per_hour_above_new_minimum",
            "source_id": "cengiz_et_al_2019",
            "is_skewed_domain": False,
        },
    })

    ws["tunable_levers"].update({
        "voucher_vendor_screening_ban": {
            "min": 0.0,
            "max": 1.0,
            "distribution": "binary_policy_switch_1_means_vendor_must_accept_every_eligible_subscriber_and_addons_count_in_cap",
            "unit": "indicator",
            "source_id": "raas_industry_projections_2026",
            "is_skewed_domain": False,
        },
    })

    ws["counter_hypotheses"] = prev["counter_hypotheses"] + [
        "CH9 (Paid IP hours formalize family care more than they add care): In Washington at least ~59% of individual "
        "providers were a parent or adult child of their client in 2018 (State Auditor, 24,000 of 41,000), and about "
        "half of Medicaid long-term-care clients are served by IPs. Policies that raise IP pay or Medicaid IP hours will "
        "therefore partly pay for hours that relatives already gave unpaid, so measured paid hours rise far more than "
        "total care received, and unmet need falls less than a model that treats every paid IP hour as new care "
        "predicts. Falsified if, in DSHS CARE assessment data, clients whose relative becomes their paid IP show a rise "
        "in total (paid plus informal) care hours close to the rise in paid hours, or if the family share of new IP "
        "hours after a wage increase is below 20%.",
    ]

    notes = list(prev.get("audit_notes", []))
    notes.append(
        f"Agent 1 (iter_004): iter_003 audited buckets carried forward unchanged; new figures harvested on {ACCESS_DATE} "
        "by page fetch. New lever: voucher_vendor_screening_ban [0, 1] (red-team iter_003 shock 12). Anchors added for "
        "red-team shocks: IP family share (lower bound, 2018 data), IP share of Medicaid LTC clients (client share, "
        "denominator unstated), overpayment recovery (GAO-14-25, an upper bound for an exiting vendor) and minimum-wage "
        "spillovers (economy-wide proxy for a sectoral floor). Not in the world state, by design: IP-channel outage "
        "capacity, aide certification lag and entry response (no data found); they stay modelling assumptions."
    )
    ws["audit_notes"] = notes
    ws["dataset_path"] = "runs/iter_004/01_dataset.parquet"
    ws["checksum_sha256"] = checksum
    return ws


def main() -> None:
    if (RUN_DIR / "MANIFEST.sha256").exists():
        raise SystemExit("runs/iter_004 is sealed; refusing to overwrite.")
    df = build_dataset()
    write_parquet(df)
    checksum = sha256_file(PARQUET_PATH)
    ws = build_world_state(checksum)
    WORLD_STATE_PATH.write_text(json.dumps(ws, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {PARQUET_PATH.relative_to(REPO)} ({len(df)} rows, {df.shape[1]} cols, sha256={checksum})")
    print(f"Wrote {WORLD_STATE_PATH.relative_to(REPO)} (epistemic_status=raw)")


if __name__ == "__main__":
    main()
