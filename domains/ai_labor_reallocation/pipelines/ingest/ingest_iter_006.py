"""Agent 1 ingest for ai_labor_reallocation iter_006 (raw C1).

Starts from the iter_005 audited world state and carries its Gate 1.5 findings about sources forward. Adds what the
iter_005 red team (runs/iter_005/04_redteam_audit.json, 16 next_iter_shocks) and the owner's iter_006 brief (four
approved decisions) need as world-state keys, so the iter_006 mechanism spec can cite each by exact key:

  * new tunable rule levers (proposed_lever: true in the red-team audit). Rule-valued levers are numeric codes because
    C2 lever grids are numeric: 0 = the iter_005 rule, 1 = the proposed rule.
      train_or_pay_surcharge_burden_cap_exemption_rule, train_or_pay_waiver_minimum_posting_rule,
      intra_pair_reallocation_spell_carryover_rule, intra_pair_reallocation_forfeit_month_bar_rule.
  * new tunable parameters the brief fixes or sweeps: net_additionality_baseline_demand_index_floor ([0, 1]; 0 = full
    demand indexation as in iter_004), training_fund_contingent_deficit_allowance_musd ([0, 5]) and
    termination_settlement_rehire_window_months ([12, 24]; 12 = the iter_005 same-pair rule).
  * train_or_pay_target_share's upper bound is widened from 1.0 to 1.6 (owner's iter_006 option 1: monthly target
    min(A_f,t, share x b*_f,t)).
  * the red team evaluates posting_rule_probation_failure_hazard_annual at 0.3 in demand-bound arms, above the iter_005
    prior range [0.05, 0.2]; the prior's upper bound is widened to 0.3 (an assumption, still no measured series).

Keys of the red-team audit that are gate, behaviour or scenario constructions (token_posting_variant_rule,
pure_flood_over_bandwidth_component_variant_rule, over_bandwidth_flood_coalition_gate_rule, claim2_resolution_seeds,
tau_star_stress_arm_set, coalition_strike_arm_set, countercyclical_floor_paired_reporting_rule) and the value change of
the existing lever train_or_pay_target_share are encoded in 02_mechanism_spec.yaml, not here.

No new measured series is added. Every new row keeps verify_before_reuse = True. The status is reset to "raw": the
iter_006 epistemic audit (Gate 1.5) decides again.

Usage: .venv/bin/python domains/ai_labor_reallocation/pipelines/ingest/ingest_iter_006.py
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
ITER = "006"
REPO = Path(__file__).resolve().parents[4]
RUN_DIR = REPO / "domains" / DOMAIN / "runs" / f"iter_{ITER}"
PREV_DIR = REPO / "domains" / DOMAIN / "runs" / "iter_005"
DATASET_REL = f"domains/{DOMAIN}/runs/iter_{ITER}/01_dataset.parquet"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ingest_iter_005 as prev  # noqa: E402

HAZARD_KEY = "posting_rule_probation_failure_hazard_annual"
HAZARD_MAX = 0.3
TSH_KEY = "train_or_pay_target_share"
TSH_MAX = 1.6

NEW_SOURCES = [
    dict(source_id="redteam_stress_assumptions_iter_005",
         publisher="iter_005 adversarial red team (04_redteam_audit.json next_iter_shocks) and the owner's iter_006 "
                   "brief",
         source_type="projection", incentive_bias="low_neutral",
         cui_bono_note="Stress-test magnitudes, gate constructions and planner choices made to break or bound the "
                       "mechanism; assumptions, not measurements."),
]

NEW_METRICS = [
    # ---- new tunable rule levers (iter_005 red team, proposed_lever true). Codes: 0 = iter_005 rule, 1 = proposed.
    dict(key="train_or_pay_surcharge_burden_cap_exemption_rule", bucket="tunable_levers",
         source_id="training_levy_precedents", unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = total_levy_burden_share_cap trims the train-or-pay surcharge so that levy plus surcharge stays "
                  "within the cap (iter_005 R-59); 1 = the cap applies to the base payroll levy only and the "
                  "non-compliance surcharge is never trimmed."),
    dict(key="train_or_pay_waiver_minimum_posting_rule", bucket="tunable_levers",
         source_id="training_levy_precedents", unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = a month with unfilled market postings is waived from the train-or-pay target whatever the "
                  "posting count (iter_005 R-58); 1 = the unfilled-posting waiver needs at least ceil(b*_f,t) "
                  "vacancies posted that month (the empty-pool branch is unchanged)."),
    dict(key="intra_pair_reallocation_spell_carryover_rule", bucket="tunable_levers", source_id="policy_design_space",
         unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = an intra-pair compliant reallocation resets the junior's credit spell (tenure, credit months, "
                  "credits received; iter_005 R-57); 1 = the spell moves with the junior, so the receiving partner "
                  "inherits the full clawback, settlement and poach-fee liability."),
    dict(key="intra_pair_reallocation_forfeit_month_bar_rule", bucket="tunable_levers",
         source_id="policy_design_space", unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = no bar (iter_005); 1 = a junior hired in a credit-forfeit month (posting above the remaining "
                  "review bandwidth) cannot be moved by intra-pair reallocation for 12 months, and the over-bandwidth "
                  "junior-month charge is priced on the post-hire mentoring ratio."),
    # ---- new tunable parameters
    dict(key="net_additionality_baseline_demand_index_floor", bucket="tunable_levers",
         source_id="policy_design_space", unit="share_of_baseline_demand", stats=dict(min=0.0, max=1.0),
         citation="Floor of the demand index applied to the net-additionality quota when "
                  "net_additionality_baseline_demand_index = 1: X_t = max(Delta_t, floor). 0 reproduces full demand "
                  "indexation (iter_004); the red team's evaluated point is 0.3. Design parameter, no measured "
                  "counterpart."),
    dict(key="training_fund_contingent_deficit_allowance_musd", bucket="tunable_levers",
         source_id="training_levy_precedents", unit="musd", stats=dict(min=0.0, max=5.0),
         citation="Bounded borrowing facility of the training fund usable only in a declared severe macro-demand "
                  "collapse state (Delta_t < 0.5); the drawn amount is repaid at the horizon from general revenue and "
                  "priced at the marginal cost of public funds. 0 = no facility (iter_005). Design parameter."),
    dict(key="termination_settlement_rehire_window_months", bucket="tunable_levers",
         source_id="policy_design_space", unit="months", stats=dict(min=12.0, max=24.0),
         citation="Window after an exempt termination (termination_settlement_scope_rule 1) inside which a rehire "
                  "settles the exit in cash. 12 = the iter_005 rule (same-pair rehire within 12 months, marker cleared "
                  "at any hire); 24 = the red team's value (the clawback window), settled on a same-pair rehire or on "
                  "ANY later credited hire inside the window, the marker surviving uncredited hires."),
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
    ts = ws["tunable_levers"][TSH_KEY]
    old_tsh = ts["max"]
    ts["max"] = TSH_MAX
    hz = ws["uncertain_priors"][HAZARD_KEY]
    old_max = hz["max"]
    hz["max"] = HAZARD_MAX
    carried = []
    for n in audited.get("audit_notes", []):
        if n.startswith("[carried"):
            carried.append(n)
        elif n.startswith("[iter_005"):
            carried.append(f"[carried from iter_005 audit] {n}")
        else:
            carried.append(n)
    ws["audit_notes"] = carried + [
        "[iter_006 ingest] Added the iter_005 red-team rule levers train_or_pay_surcharge_burden_cap_exemption_rule, "
        "train_or_pay_waiver_minimum_posting_rule, intra_pair_reallocation_spell_carryover_rule and "
        "intra_pair_reallocation_forfeit_month_bar_rule (codes: 0 = iter_005 rule, 1 = proposed rule).",
        "[iter_006 ingest] Added tunable parameters net_additionality_baseline_demand_index_floor [0, 1], "
        "training_fund_contingent_deficit_allowance_musd [0, 5] and termination_settlement_rehire_window_months "
        "[12, 24] (design parameters, no measured counterparts).",
        f"[iter_006 ingest] Widened the upper bound of {HAZARD_KEY} from {old_max} to {HAZARD_MAX} because the red "
        "team evaluates 0.3 in demand-bound arms; the median 0.1 is unchanged and the prior stays an assumption under "
        "redteam_stress_assumptions_iter_004.",
        f"[iter_006 ingest] Widened the upper bound of {TSH_KEY} from {old_tsh} to {TSH_MAX} at the owner's iter_006 "
        "decision (option 1): the monthly train-or-pay target is min(A_f,t, share x b*_f,t), so a share above 1 "
        "targets more than the replacement flow without ever surcharging a firm for refusing over-bandwidth hires. "
        "A design range, no measured counterpart.",
        "[iter_006 ingest] NOT WORLD-STATE KEYS: token_posting_variant_rule, "
        "pure_flood_over_bandwidth_component_variant_rule, over_bandwidth_flood_coalition_gate_rule, "
        "claim2_resolution_seeds, tau_star_stress_arm_set, coalition_strike_arm_set and "
        "countercyclical_floor_paired_reporting_rule are gate, scenario or reporting constructions for "
        "02_mechanism_spec.yaml; train_or_pay_target_share is an existing lever whose value (1.0 on the uncapped "
        "replacement flow) the spec sets.",
        "[iter_006 ingest] GAP: no measured cost of public borrowing for a training fund beyond the carried "
        "marginal cost of public funds; no measured posting-withholding behaviour under a train-or-pay surcharge. "
        "Both stay assumptions.",
    ]
    return ws


def build_rows() -> list[dict]:
    rows = prev.build_rows()
    for r in rows:
        if r["metric_key"] == TSH_KEY and r["stat"] == "max":
            r["value"] = float(TSH_MAX)
            r["citation"] = (r["citation"] + " iter_006: upper bound widened to 1.6 at the owner's decision (target "
                             "min(A_f,t, share x b*_f,t)); a design range.")
        if r["metric_key"] == HAZARD_KEY and r["stat"] == "max":
            r["value"] = float(HAZARD_MAX)
            r["citation"] = (r["citation"] + " iter_006: upper bound widened to 0.3 (the red team's demand-bound arm "
                             "point); still an assumption.")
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
