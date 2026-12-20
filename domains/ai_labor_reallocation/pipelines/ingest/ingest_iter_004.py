"""Agent 1 ingest for ai_labor_reallocation iter_004 (raw C1).

Starts from the iter_003 audited world state and carries forward the Gate 1.5 findings about sources (incentive
tags, bucket placements, bound changes, skewness flags), because those are findings about the sources rather than
about iter_003. Adds what the iter_003 red team (runs/iter_003/04_redteam_audit.json, next_iter_shocks) proposed,
so the iter_004 mechanism spec can reference each item by exact key:

  * new tunable levers (proposed_lever: true): termination_debit_settlement_rule, train_or_pay_levy_rule (with its
    two tunable parameters train_or_pay_surcharge_months and train_or_pay_target_share),
    countercyclical_credit_outlay_cap_rule, and the countermeasure lever for affiliate_poach_rotation_rule. Rule-
    valued levers are numeric codes because C2 lever grids are numeric: 0 = the iter_003 rule, 1 = the proposed rule.
  * new uncertain priors: junior_hiring_strike_coalition_share (red-team stress) and
    over_bandwidth_dilution_shadow_cost_multiplier (a planner valuation, like the shadow cost itself).
  * pool_exit_to_adjacent_occupation_rate_monthly: lower sensitivity bound 0.01 -> 0.005 as the owner's iter_004
    brief states ([0.005, 0.12]); median 0.02 and the Gate 1.5 max 0.12 are kept. It stays a derived empirical
    prior (CPS U-to-E flows x SIPP occupation-change share), not a published monthly series.

No new measured series is added. Every new row keeps verify_before_reuse = True; the train-or-pay precedents (UK
Apprenticeship Levy, French taxe d'apprentissage and its contribution supplementaire a l'apprentissage) are cited
from recollection without network access and must be checked before reuse. The status is reset to "raw": the
iter_004 epistemic audit (Gate 1.5) decides again.

Usage: .venv/bin/python domains/ai_labor_reallocation/pipelines/ingest/ingest_iter_004.py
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
ITER = "004"
REPO = Path(__file__).resolve().parents[4]
RUN_DIR = REPO / "domains" / DOMAIN / "runs" / f"iter_{ITER}"
PREV_DIR = REPO / "domains" / DOMAIN / "runs" / "iter_003"
DATASET_REL = f"domains/{DOMAIN}/runs/iter_{ITER}/01_dataset.parquet"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ingest_iter_003 as prev  # noqa: E402

NEW_SOURCES = [
    dict(source_id="training_levy_precedents",
         publisher="Public training-levy schemes: UK Apprenticeship Levy (0.5% of pay bills above GBP 3m, with "
                   "unspent levy funds expiring), France taxe d'apprentissage and contribution supplementaire a "
                   "l'apprentissage (CSA, a surcharge on firms of 250+ staff below an apprentice-share threshold)",
         source_type="empirical_secondary", incentive_bias="low_neutral",
         cui_bono_note="Statutory designs of public schemes, cited from recollection without network access; they "
                       "show that conditional levy surcharges exist, not what surcharge deters a hiring strike in "
                       "this market. Verify rates and thresholds before reuse."),
    dict(source_id="redteam_stress_assumptions_iter_003",
         publisher="iter_003 adversarial red team (04_redteam_audit.json next_iter_shocks)",
         source_type="projection", incentive_bias="low_neutral",
         cui_bono_note="Stress-test magnitudes chosen to break the mechanism; assumptions, not measurements."),
]

NEW_METRICS = [
    # ---- new tunable levers (iter_003 red team). Codes: 0 = iter_003 rule, 1 = proposed rule.
    dict(key="termination_debit_settlement_rule", bucket="tunable_levers", source_id="policy_design_space",
         unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = debit counter (iter_003: each debit forfeits the next otherwise-credited hire and enters the "
                  "firm's credit belief and credited-seat count); 1 = cash_settlement (each debit is settled at "
                  "once as a cash charge to the training fund, at least the credit share times the junior wage per "
                  "credit month received or an involuntary-termination-scaled separation fee, and never enters the "
                  "posting belief or the credited-seat count)."),
    dict(key="train_or_pay_levy_rule", bucket="tunable_levers", source_id="training_levy_precedents",
         unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = no hiring condition on the levy (iter_003); 1 = surcharge_on_trailing_in_bandwidth_junior_"
                  "hiring_shortfall (a firm whose trailing 12-month in-bandwidth junior hires fall below a target "
                  "share of its replacement flow pays an earmarked surcharge per missing hire). Precedent: UK levy "
                  "and French CSA (verify before reuse)."),
    dict(key="train_or_pay_surcharge_months", bucket="tunable_levers", source_id="policy_design_space",
         unit="junior_wage_months_per_missing_hire", stats=dict(min=0.0, max=36.0),
         citation="Surcharge per missing in-bandwidth junior hire, in months of the entry-level junior wage. The "
                  "design intent (iter_003 red team) is a surcharge above the short-horizon margin a firm saves by "
                  "not training; no measured counterpart exists (the French CSA is a payroll percentage)."),
    dict(key="train_or_pay_target_share", bucket="tunable_levers", source_id="policy_design_space",
         unit="share_of_replacement_hiring_flow", stats=dict(min=0.0, max=1.0),
         citation="Target as a share of the firm's demand-indexed replacement hiring flow (junior target stock "
                  "times separation plus promotion hazards), capped by spare in-bandwidth seats."),
    dict(key="countercyclical_credit_outlay_cap_rule", bucket="tunable_levers", source_id="policy_design_space",
         unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = credits paid at the statutory share in every month (iter_003); 1 = scale_credit_share_by_"
                  "trailing_revenue_plus_balance_over_outlay (monthly credits times min(1, (trailing 12-month levy "
                  "revenue + max(0, fund balance)) / trailing 12-month outlay))."),
    dict(key="affiliate_poach_rotation_rule", bucket="tunable_levers", source_id="policy_design_space",
         unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = a poach between affiliated firms is an ordinary poach (iter_003: origin fee to the origin "
                  "firm, no debit); 1 = group_internal_transfer (an intra-group poach is a termination plus rehire: "
                  "the termination settlement applies and the origin training-compensation fee goes to the fund)."),
    # ---- new red-team stress prior and planner valuation
    dict(key="junior_hiring_strike_coalition_share", bucket="uncertain_priors",
         source_id="redteam_stress_assumptions_iter_003", unit="share_of_firms", stats=dict(min=0.0, max=0.5),
         citation="Share of firms (largest by senior headcount) that post no junior vacancies from onset_step 6; "
                  "0.5 is the red team's adverse point value, not a measured share."),
    dict(key="over_bandwidth_dilution_shadow_cost_multiplier", bucket="uncertain_priors",
         source_id="redteam_stress_assumptions_iter_003", unit="multiple_of_dilution_charge",
         stats=dict(min=1.0, max=2.0),
         citation="Planner valuation: multiple of the scarring shadow cost charged per unmentored (1 - lambda) "
                  "junior-month. 1.0 is the iter_003 charge, 2.0 the red team's stress valuation; not a "
                  "measurement."),
]

POOL_EXIT_KEY = "pool_exit_to_adjacent_occupation_rate_monthly"
POOL_EXIT_MIN = 0.005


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
    ws["uncertain_priors"][POOL_EXIT_KEY]["min"] = POOL_EXIT_MIN
    carried = [n if n.startswith("[carried") else f"[carried from iter_003 audit] {n}"
               for n in audited.get("audit_notes", [])]
    ws["audit_notes"] = carried + [
        "[iter_004 ingest] Added the iter_003 red-team levers termination_debit_settlement_rule, "
        "train_or_pay_levy_rule (with train_or_pay_surcharge_months and train_or_pay_target_share), "
        "countercyclical_credit_outlay_cap_rule and affiliate_poach_rotation_rule (rule codes: 0 = iter_003 rule).",
        "[iter_004 ingest] Added junior_hiring_strike_coalition_share and "
        "over_bandwidth_dilution_shadow_cost_multiplier under redteam_stress_assumptions_iter_003 (assumptions and a "
        "planner valuation, not measurements).",
        "[iter_004 ingest] pool_exit_to_adjacent_occupation_rate_monthly: min 0.01 -> 0.005 per the owner's iter_004 "
        "brief ([0.005, 0.12] sensitivity bounds); median 0.02 and the Gate 1.5 max 0.12 kept. Still a DERIVED "
        "empirical prior (BLS CPS U-to-E flows x SIPP occupation-change share), not a published monthly series.",
        "[iter_004 ingest] GAP: the train-or-pay precedents are cited from recollection (no network access in the "
        "build environment); no measured surcharge that deters a junior hiring strike exists.",
    ]
    return ws


def build_rows() -> list[dict]:
    rows = prev.build_rows()
    for m in NEW_METRICS:
        for stat, value in m["stats"].items():
            rows.append(dict(metric_key=m["key"], bucket=m["bucket"], source_id=m["source_id"], stat=stat,
                             value=float(value), unit=m["unit"], is_skewed_domain=False,
                             citation=m["citation"], verify_before_reuse=True))
    rows.append(dict(metric_key=POOL_EXIT_KEY, bucket="uncertain_priors", source_id="occupational_mobility_cps_sipp",
                     stat="min_iter_004", value=POOL_EXIT_MIN, unit="share_of_pool_per_month", is_skewed_domain=False,
                     citation="iter_004 sensitivity lower bound from the owner's brief; derived prior (CPS U-to-E x "
                              "SIPP occupation-change share); see the iter_003 audit notes.",
                     verify_before_reuse=True))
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
