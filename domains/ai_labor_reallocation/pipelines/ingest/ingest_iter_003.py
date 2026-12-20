"""Agent 1 ingest for ai_labor_reallocation iter_003 (raw C1).

Starts from the iter_002 audited world state and carries forward the Gate 1.5 findings about sources
(incentive tags, bucket placements, skewness flags), because those are findings about the sources rather than
about iter_002. Adds what the iter_002 red team (runs/iter_002/04_redteam_audit.json, next_iter_shocks) proposed,
so the iter_003 mechanism spec can reference each item by exact key:

  * new tunable levers (proposed_lever: true): clawback_vesting_rule, net_additionality_quota_counting_rule,
    net_additionality_baseline_demand_index, idle_fund_levy_rebate_rule, corporate_group_debit_scope, plus the
    paired lever the red team named for strategic_poacher_firm_share (a pre-promotion training-compensation fee
    paid by a poacher to the origin training firm), keyed poach_training_compensation_share. Rule-valued levers
    are encoded as numeric codes because C2 lever grids are numeric: 0 = the iter_002 rule, 1 = the proposed rule.
  * new uncertain priors: pool_exit_to_adjacent_occupation_rate_monthly (occupational-mobility literature, CPS/SIPP)
    and the partial scarring share charged on pool exiters; strategic_poacher_firm_share (red-team stress).

The occupational-mobility figures were read from the publishers' pages in this session (see citations); the
monthly hazard is a derived range, not a published monthly series, and every row keeps verify_before_reuse = True.
The status is reset to "raw": the iter_003 epistemic audit (Gate 1.5) decides again.

Usage: .venv/bin/python domains/ai_labor_reallocation/pipelines/ingest/ingest_iter_003.py
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DOMAIN = "ai_labor_reallocation"
ITER = "003"
REPO = Path(__file__).resolve().parents[4]
RUN_DIR = REPO / "domains" / DOMAIN / "runs" / f"iter_{ITER}"
PREV_DIR = REPO / "domains" / DOMAIN / "runs" / "iter_002"
DATASET_REL = f"domains/{DOMAIN}/runs/iter_{ITER}/01_dataset.parquet"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ingest_iter_002 as prev  # noqa: E402

NEW_SOURCES = [
    dict(source_id="occupational_mobility_cps_sipp",
         publisher="Peer-reviewed occupational-mobility research on U.S. CPS and SIPP microdata "
                   "(Carrillo-Tudela and Visschers, 'Unemployment and Endogenous Reallocation over the Business "
                   "Cycle', IZA DP 13307 / Econometrica 2023; Kambourov and Manovskii; Moscarini and Thomsson)",
         source_type="empirical_secondary", incentive_bias="low_neutral",
         cui_bono_note="Academic labor economists using federal household-survey microdata; no product or "
                       "policy stake. Published figures are shares of re-employments that change occupation, "
                       "not a monthly exit hazard for software-trained juniors, so the hazard is derived."),
    dict(source_id="redteam_stress_assumptions_iter_002",
         publisher="iter_002 adversarial red team (04_redteam_audit.json next_iter_shocks)",
         source_type="projection", incentive_bias="low_neutral",
         cui_bono_note="Stress-test magnitudes chosen to break the mechanism; assumptions, not measurements."),
]

NEW_METRICS = [
    # ---- new tunable levers (iter_002 red team, proposed_lever: true). Codes: 0 = iter_002 rule, 1 = proposed rule.
    dict(key="clawback_vesting_rule", bucket="tunable_levers", source_id="policy_design_space",
         unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = fixed_months (repay credits only if tenure < clawback_retention_months, the iter_002 rule); "
                  "1 = until_promotion_or_clawback_retention_months_whichever_later (repay for any firm-initiated "
                  "termination before promotion or before clawback_retention_months, whichever is later)."),
    dict(key="net_additionality_quota_counting_rule", bucket="tunable_levers", source_id="policy_design_space",
         unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = every uncredited hire counts toward the trailing baseline window (iter_002); "
                  "1 = within_bandwidth_lambda_weighted (only uncredited hires within senior bandwidth count, each "
                  "weighted by its firm's experience-accrual rate)."),
    dict(key="net_additionality_baseline_demand_index", bucket="tunable_levers", source_id="policy_design_space",
         unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = statutory baseline not indexed to demand (iter_002); 1 = delta_t_indexed (baseline scaled by "
                  "the current sector demand shift)."),
    dict(key="idle_fund_levy_rebate_rule", bucket="tunable_levers", source_id="policy_design_space",
         unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = levy always collected (iter_002); 1 = suspend_levy_when_window_credit_outlay_zero."),
    dict(key="corporate_group_debit_scope", bucket="tunable_levers", source_id="policy_design_space",
         unit="firms_per_group", stats=dict(min=1.0, max=2.0),
         citation="Scope of the same-employer rehire block and the termination debit: 1 = per firm (iter_002); "
                  "2 = per corporate group of two affiliated firms."),
    dict(key="poach_training_compensation_share", bucket="tunable_levers", source_id="policy_design_space",
         unit="share_of_origin_training_cost", stats=dict(min=0.0, max=1.0),
         citation="Training-compensation fee paid by a poaching firm to the origin training firm for a junior "
                  "poached before promotion, as a share of the origin's training cost for that worker (paired lever "
                  "for strategic_poacher_firm_share; cf. training-cost repayment and transfer-fee rules)."),
    # ---- self-reallocation counter-hypothesis (measured literature, derived hazard)
    dict(key="pool_exit_to_adjacent_occupation_rate_monthly", bucket="uncertain_priors",
         source_id="occupational_mobility_cps_sipp", unit="share_of_pool_per_month",
         stats=dict(min=0.01, max=0.05, median=0.02),
         citation="Derived, verify before reuse. Carrillo-Tudela and Visschers (IZA DP 13307, SIPP) report that "
                  "44.4% of workers with at least one month of unemployment change major occupation at re-employment "
                  "(53.7% after nine or more months; coding-error corrected). With a pool re-employment hazard in "
                  "the 0.03-0.10 per month range for displaced entry-level workers, the outside-occupation exit "
                  "hazard is roughly 0.01-0.05 per month; the iter_002 red team's 0.02 sits near the low end. No "
                  "published monthly series for software-trained juniors exists; the FRBSF Economic Letter 2014-09 "
                  "(CPS) reports occupation change only as a share of hires."),
    dict(key="pool_exit_partial_scarring_share", bucket="uncertain_priors",
         source_id="redteam_stress_assumptions_iter_002", unit="share_of_shadow_cost",
         stats=dict(min=0.25, max=0.75, median=0.5),
         citation="Share of the per-month scarring shadow cost still charged on a pool member who exits to an "
                  "adjacent occupation (lost occupation-specific human capital; Kambourov and Manovskii find "
                  "sizable returns to occupational tenure). An assumption range, not a measurement."),
    # ---- red-team stress parameters
    dict(key="strategic_poacher_firm_share", bucket="uncertain_priors",
         source_id="redteam_stress_assumptions_iter_002", unit="share_of_firms", stats=dict(min=0.0, max=0.2),
         citation="Share of firms that hire no entrants and poach trained apprentices at the fee-free boundary."),
]


def build_world_state(checksum: str) -> dict:
    audited = json.loads((PREV_DIR / "01_world_state.json").read_text(encoding="utf-8"))
    ws = copy.deepcopy(audited)
    ws["run_id"] = f"iter_{ITER}"
    ws["epistemic_status"] = "raw"
    ws["dataset_path"] = DATASET_REL
    ws["checksum_sha256"] = checksum
    ws["sources"] = ws["sources"] + NEW_SOURCES
    for m in NEW_METRICS:
        entry = dict(m["stats"])
        entry.update(unit=m["unit"], source_id=m["source_id"], is_skewed_domain=False)
        ws[m["bucket"]][m["key"]] = entry
    carried = [n if n.startswith("[carried") else f"[carried from iter_002 audit] {n}"
               for n in audited.get("audit_notes", [])]
    ws["audit_notes"] = carried + [
        "[iter_003 ingest] Added the iter_002 red-team levers clawback_vesting_rule, "
        "net_additionality_quota_counting_rule, net_additionality_baseline_demand_index, idle_fund_levy_rebate_rule, "
        "corporate_group_debit_scope (rule codes: 0 = iter_002 rule) and the paired poach_training_compensation_share.",
        "[iter_003 ingest] Added pool_exit_to_adjacent_occupation_rate_monthly (source occupational_mobility_cps_sipp, "
        "derived monthly hazard from published re-employment occupation-change shares) and "
        "pool_exit_partial_scarring_share, strategic_poacher_firm_share under redteam_stress_assumptions_iter_002.",
        "[iter_003 ingest] GAP: no published monthly occupational exit hazard for software-trained unemployed juniors; "
        "the [0.01, 0.05] range is derived (re-employment hazard x occupation-change share) and needs Gate 1.5 review.",
    ]
    return ws


def build_rows() -> list[dict]:
    rows = prev.build_rows()
    for m in NEW_METRICS:
        for stat, value in m["stats"].items():
            rows.append(dict(metric_key=m["key"], bucket=m["bucket"], source_id=m["source_id"], stat=stat,
                             value=float(value), unit=m["unit"], is_skewed_domain=False,
                             citation=m["citation"], verify_before_reuse=True))
    return rows


def main() -> int:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if (RUN_DIR / "MANIFEST.sha256").exists():
        print(f"[FAIL] iter_{ITER} is sealed; ingest refuses to overwrite.")
        return 1
    path = RUN_DIR / "01_dataset.parquet"
    pq.write_table(pa.Table.from_pylist(build_rows()), path, compression="zstd", use_dictionary=False,
                   write_statistics=False)
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    ws = build_world_state(checksum)
    (RUN_DIR / "01_world_state.json").write_text(json.dumps(ws, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {DATASET_REL} (sha256 {checksum}) and 01_world_state.json (raw)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
