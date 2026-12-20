"""Agent 1 ingest for ai_labor_reallocation iter_005 (raw C1).

Starts from the iter_004 audited world state and carries its Gate 1.5 findings about sources forward. Adds what the
iter_004 red team (runs/iter_004/04_redteam_audit.json, next_iter_shocks) and the owner's iter_005 brief need as
world-state keys, so the iter_005 mechanism spec can cite each by exact key:

  * new tunable levers (proposed_lever: true in the red-team audit). Rule-valued levers are numeric codes because C2
    lever grids are numeric: 0 = the iter_004 rule, 1 = the proposed rule.
      over_bandwidth_junior_month_charge_rule, over_bandwidth_posting_credit_forfeit_rule,
      intra_pair_compliant_reallocation_rule, train_or_pay_pool_availability_waiver_rule,
      termination_settlement_scope_rule.
  * new tunable parameters the brief sweeps or fixes: settlement_charge_floor_usd ([34800, 69600]; iter_004 used the
    hard-coded ITS x SC = 69,600 USD), total_levy_burden_share_cap ([0, 0.03]; never above the training_levy_rate
    bound) and countercyclical_credit_scale_floor ([0, 1]).
  * new uncertain priors (red-team stress assumptions and planner valuations, not measurements):
      junior_hiring_strike_intensity, over_bandwidth_flood_coalition_share, levy_headroom_share,
      posting_rule_probation_failure_hazard_annual (the hazard the forward-looking posting rule prices).

Keys of the red-team audit that are gate or scenario constructions (pure_flood_firm_payoff_variant_rule,
posting_rule_prices_settlement_and_surcharge, tau_star_stress_arm_set, vendor_replacement_stress_passthrough_arm,
train_or_pay_surcharge_months as a reference value, early_career_ai_exposed_employment_change as a timed multiplier)
are encoded in 02_mechanism_spec.yaml, not here; the hard invariant's measured bounds are unchanged.

No new measured series is added. Every new row keeps verify_before_reuse = True. The status is reset to "raw": the
iter_005 epistemic audit (Gate 1.5) decides again.

Usage: .venv/bin/python domains/ai_labor_reallocation/pipelines/ingest/ingest_iter_005.py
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
ITER = "005"
REPO = Path(__file__).resolve().parents[4]
RUN_DIR = REPO / "domains" / DOMAIN / "runs" / f"iter_{ITER}"
PREV_DIR = REPO / "domains" / DOMAIN / "runs" / "iter_004"
DATASET_REL = f"domains/{DOMAIN}/runs/iter_{ITER}/01_dataset.parquet"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ingest_iter_004 as prev  # noqa: E402

NEW_SOURCES = [
    dict(source_id="redteam_stress_assumptions_iter_004",
         publisher="iter_004 adversarial red team (04_redteam_audit.json next_iter_shocks) and the owner's iter_005 "
                   "brief",
         source_type="projection", incentive_bias="low_neutral",
         cui_bono_note="Stress-test magnitudes and planner targets chosen to break or bound the mechanism; "
                       "assumptions, not measurements."),
]

NEW_METRICS = [
    # ---- new tunable rule levers (iter_004 red team, proposed_lever true). Codes: 0 = iter_004 rule, 1 = proposed.
    dict(key="over_bandwidth_junior_month_charge_rule", bucket="tunable_levers", source_id="policy_design_space",
         unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = no charge (iter_004: the over-bandwidth dilution cost sits only in the planner objective); "
                  "1 = each junior-month at a firm whose junior stock exceeds floor(span_eff x seniors) is charged "
                  "over_bandwidth_dilution_shadow_cost_multiplier x the scarring shadow cost x (1 - lambda_f,t), "
                  "paid to the training fund (a Pigouvian price on unmentored junior-months)."),
    dict(key="over_bandwidth_posting_credit_forfeit_rule", bucket="tunable_levers", source_id="policy_design_space",
         unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = no forfeit (iter_004); 1 = a month in which a firm posts more vacancies than its remaining "
                  "review bandwidth (floor(span_eff x seniors) - juniors) forfeits the wage credit on every hire "
                  "it makes that month."),
    dict(key="intra_pair_compliant_reallocation_rule", bucket="tunable_levers", source_id="policy_design_space",
         unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = compliant firms never move juniors inside a corporate pair (iter_004); 1 = a compliant "
                  "corporate pair may move a junior whose credit spell has ended, or any non-credit-paying junior "
                  "of an over-bandwidth firm, to the affiliated partner with spare mentoring bandwidth at zero "
                  "charge (no settlement, clawback or fee)."),
    dict(key="train_or_pay_pool_availability_waiver_rule", bucket="tunable_levers",
         source_id="training_levy_precedents", unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = surcharge accrues in every month of the trailing window (iter_004); 1 = no surcharge "
                  "accrues for a month in which the pool at the market's open held no eligible unmatched seeker or "
                  "the firm's market postings went unfilled."),
    dict(key="termination_settlement_scope_rule", bucket="tunable_levers", source_id="policy_design_space",
         unit="rule_code", stats=dict(min=0.0, max=1.0),
         citation="0 = every firm-initiated junior termination and every intra-group poach of a credited junior "
                  "is cash-settled (iter_004); 1 = only firm-initiated terminations of credited juniors inside "
                  "the clawback window are settled; uncredited juniors, documented probation separations and "
                  "exogenous quits to an affiliate are exempt."),
    # ---- new tunable parameters
    dict(key="settlement_charge_floor_usd", bucket="tunable_levers", source_id="policy_design_space",
         unit="usd_per_settled_termination", stats=dict(min=34800.0, max=69600.0),
         citation="Floor of the cash settlement charge per settled termination. iter_004 hard-coded the "
                  "involuntary-termination scarring months (6) x the shadow cost (11,600 USD) = 69,600 USD; the "
                  "red team's sensitivity point is ITS_check (3) x 11,600 = 34,800 USD. Design parameter, no "
                  "measured counterpart."),
    dict(key="total_levy_burden_share_cap", bucket="tunable_levers", source_id="training_levy_precedents",
         unit="share_of_levy_base", stats=dict(min=0.0, max=0.03),
         citation="Per-firm cap on levy plus train-or-pay surcharge as a share of that firm's levy base in each "
                  "month; the upper bound equals the training_levy_rate bound 0.03, so the combined burden can "
                  "never exceed the statutory levy range."),
    dict(key="countercyclical_credit_scale_floor", bucket="tunable_levers", source_id="policy_design_space",
         unit="share_of_statutory_credit", stats=dict(min=0.0, max=1.0),
         citation="Floor on the countercyclical credit scale kappa_t applied to new hires only (credits already "
                  "committed are grandfathered at the scale of their hire month); 0 reproduces the uncapped "
                  "iter_004 scale."),
    # ---- new red-team stress priors and planner targets
    dict(key="junior_hiring_strike_intensity", bucket="uncertain_priors",
         source_id="redteam_stress_assumptions_iter_004", unit="share_of_compliant_vacancies_withheld",
         stats=dict(min=0.0, max=1.0),
         citation="Share of the compliant vacancy count a striking coalition withholds from onset_step 6 (1.0 = "
                  "the iter_004 all-or-nothing strike; 0.5 is the red team's partial-strike point)."),
    dict(key="over_bandwidth_flood_coalition_share", bucket="uncertain_priors",
         source_id="redteam_stress_assumptions_iter_004", unit="share_of_firms", stats=dict(min=0.0, max=0.25),
         citation="Share of firms (smallest by senior headcount) that flood over bandwidth simultaneously from "
                  "onset_step 0; 0.25 (the five smallest of 20) is the red team's adverse point."),
    dict(key="levy_headroom_share", bucket="uncertain_priors", source_id="redteam_stress_assumptions_iter_004",
         unit="share_of_levy_rate_bound", stats=dict(min=0.9, max=1.0, median=0.9),
         citation="Planner requirement: a recommendable policy's solvent levy tau* may use at most this share of "
                  "the training_levy_rate bound (0.9 x 0.03 = 0.027), leaving headroom for a fiscal shock. A "
                  "planner target, not a measurement."),
    dict(key="posting_rule_probation_failure_hazard_annual", bucket="uncertain_priors",
         source_id="redteam_stress_assumptions_iter_004", unit="share_per_year", stats=dict(min=0.05, max=0.2,
                                                                                            median=0.1),
         citation="Annual hazard that a new junior fails probation, used only by the forward-looking posting rule "
                  "to price the expected settlement charge (the red team's example 0.1 per year). No measured "
                  "software-specific probation-failure rate is in the sources."),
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
    carried = []
    for n in audited.get("audit_notes", []):
        if n.startswith("[carried"):
            carried.append(n)
        elif n.startswith("[iter_004"):
            carried.append(f"[carried from iter_004 audit] {n}")
        else:
            carried.append(n)
    ws["audit_notes"] = carried + [
        "[iter_005 ingest] Added the iter_004 red-team rule levers over_bandwidth_junior_month_charge_rule, "
        "over_bandwidth_posting_credit_forfeit_rule, intra_pair_compliant_reallocation_rule, "
        "train_or_pay_pool_availability_waiver_rule and termination_settlement_scope_rule (codes: 0 = iter_004 "
        "rule, 1 = proposed rule).",
        "[iter_005 ingest] Added tunable parameters settlement_charge_floor_usd [34800, 69600], "
        "total_levy_burden_share_cap [0, 0.03] and countercyclical_credit_scale_floor [0, 1] (design parameters, "
        "no measured counterparts).",
        "[iter_005 ingest] Added junior_hiring_strike_intensity, over_bandwidth_flood_coalition_share, "
        "levy_headroom_share and posting_rule_probation_failure_hazard_annual under "
        "redteam_stress_assumptions_iter_004 (assumptions and planner targets, not measurements).",
        "[iter_005 ingest] NOT WORLD-STATE KEYS: pure_flood_firm_payoff_variant_rule, "
        "posting_rule_prices_settlement_and_surcharge, tau_star_stress_arm_set and "
        "vendor_replacement_stress_passthrough_arm are gate, behaviour and scenario constructions for "
        "02_mechanism_spec.yaml. The early_career_ai_exposed_employment_change x3.0 from t = 12 shock is a timed "
        "stress arm; the hard invariant's measured bounds are unchanged.",
        "[iter_005 ingest] GAP: no measured probation-failure hazard for junior software hires and no measured "
        "dilution cost per unmentored junior-month; both stay assumptions.",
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
