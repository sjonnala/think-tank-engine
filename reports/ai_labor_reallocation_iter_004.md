# ai_labor_reallocation iter_004: unsealed diagnostic (CLAIM-2 fails the dual gate)

Cartridge `domains/ai_labor_reallocation/`, branch `duet/ai-labor-iter-004` from `origin/main` at `757e195`.
iter_004 is **not sealed**. `make validate-all DOMAIN=ai_labor_reallocation ITER=004 STRICT=1` and
`make seal DOMAIN=ai_labor_reallocation ITER=004` both stop on one Release blocker, `CLAIM-2`. No claim was weakened,
no epsilon was added, no audit note acknowledges anything, and no byte of `iter_001`..`iter_003`, `engine/`, the
`Makefile` or `release_blockers.yaml` changed. Figures are 64-seed values from the committed
`runs/iter_004/03_sim_results.json` unless stated.

## Gate outcome

| Gate | iter_004 |
|---|---|
| C1 audited (Gate 1.5, fresh subagent) | PASS (no bound moved by the audit; pool exit [0.005, 0.12], documented as a derived prior) |
| C2 (formal-modeler subagent) | PASS: all 10 iter_003 `next_iter_shocks` integrated by exact key |
| C3 `CLAIM-1` stability | PASS: 0 blocking-pair markets of 4,204,560; generic DA equals the fast path on 959 of 959 audit markets |
| C3 `CLAIM-2` churn mill (dual gate) | **FAIL**: raw clause passes (max median 0.0000), placebo p90 1.2766 MUSD > 0, planner_J +0.0905 MUSD > 0 |
| C3 `CLAIM-3` pipeline, J CI, strike | PASS (central at s_pt 0 and 0.5, strategic_poacher, coalition strike unprofitable) |
| C4 (fresh-context red team) | PASS: 0 critical, 3 high (all probe-backed), 6 medium, 2 low |
| Non-claim invariants | all 13 `[CODE ...]` checks PASS |
| v1 Domain Maturity Rule | not met (STRICT seal fails; one probe-backed high finding breaks CLAIM-2) |
| Sweep | 70,225 runs of 60 months, 13.6 min wall on 4 workers |

Recommended policy `x_rec = s50_k1_c24_v00_b12_l12_r1111_g2_p05_x1111_m24_h50`, labelled **RELEASE BLOCKED**: credit
share 0.5, cap 1, clawback 24, lifetime cap 12 months, every iter_003 rule on, and every iter_004 rule on (cash
settlement, train-or-pay at 24 surcharge months and target share 0.5, countercyclical cap, affiliate poach rule),
`training_levy_rate` tau* = 0.030 (the upper bound). It was chosen by `recommendation_fallback_rule`: all 15
deduplicated Feas_pre members were screened and none passed, so x_rec is the member with the smallest screen
violation (1.40 MUSD). Median J 262.16 MUSD vs 115.49 for SQ.

## CLAIM-2: raw and placebo side by side

| Statistic (x_rec, 20 ranks x 64 seeds, 21 payoff variants, s_pt 0.5) | Value | Clause |
|---|---|---|
| Raw: max over (rank, variant) of median dPayoff | 0.0000 MUSD | PASS (zero margin) |
| Placebo-differenced: max over ranks of p90 of max over variants | 1.2766 MUSD (rank 16) | **FAIL** |
| iter_003 tail statistic (raw p90 of max over variants), for continuity | 1.2084 MUSD | reported |
| Bystander noise floor (same statistic on a non-deviating firm) | 0.9473 MUSD | reported |
| planner_J: max median dJ over non-flood variants, ITS 6 / ITS 3 | +0.0905 / +0.0905 MUSD (APR PC, rank 8) | **FAIL** |
| planner_J: churn increment J(FT) - J(FL), ITS 6 / ITS 3 | 0.0000 / 0.0000 | PASS |
| planner_J: pure over-bandwidth flood median dJ | 0.0000 | PASS |
| Same at dilution multiplier 1.0 | identical verdicts (not conditional on 2.0) | reported |

What fails and why:

1. **The over-bandwidth flood is now privately profitable.** The firm terminal value the brief asked for (retained
   t = 60 mid/senior stock in Pi_f) makes extra juniors worth hiring even above mentoring bandwidth, because they
   still promote before t = 60. The compliant posting rule stays myopic, so a firm that floods gains in the tail.
   Flood+termination at late triggers (FT 23/24/25/PP) rarely fires a termination, so it equals the pure flood and
   carries the 1.27 MUSD placebo p90. The red team confirmed it as a probe-backed high finding: ranks 14 to 19 gain
   +0.06 to +0.30 MUSD at the median from a pure flood, while J falls.
2. **Termination tails stay above zero but under the noise floor.** Per-variant placebo p90: ROT PC 0.198, LAU 0.071,
   APR PC 0.068, FT PC 0.043, T PC 0.026 MUSD, all well below the 0.95 MUSD floor that a non-deviating firm shows.
   Zero tolerance still counts them.
3. **Affiliate poach rotation raises J slightly.** APR PC at rank 8 has median dJ +0.09 MUSD. The red team found the
   pair loses 2.3 MUSD doing it, and the J gain survives with the cap and the rotation rule off, so it reflects the
   compliant baseline misallocating juniors inside a pair rather than an exploit. It still fails planner_J as written.

What now works (all 64-seed numbers for x_rec):

- **Cash settlement.** Every termination in every deviation was settled exactly once (e.g. T PC: 24,986 terminations,
  24,986 clawbacks, 24,986 cash settlements). debit_gift dPayoff max -0.118 MUSD under settlement vs max +0.780 under
  the iter_003 counter (screen subset).
- **Raw medians.** No (rank, variant) pair has a positive median; T PC -0.685, ROT PC -0.533, APR PC -0.668,
  LAU -0.600, PZ -1.549, DG -0.133 MUSD (max over ranks).
- **Strike deterrence.** Unilateral post_zero median -3.59 MUSD (p90 -1.26) with train-or-pay vs -0.93 (p90 +1.20)
  without. Coalition strike of the 10 largest firms: aggregate dPayoff median -74.3 MUSD at s_pt 0 and -51.7 at
  s_pt 0.5; no striker rank gains at the median. The red team found strikes of 2 to 20 firms unprofitable.
- **Affiliate poach rule.** APR PC group dPayoff median -1.45 (p90 -0.29) under the rule vs -0.48 (p90 +0.18) without.

## CLAIM-3 (PASS)

| Arm | median MS60/MS0 | 90% empirical paired CI of J(x_rec) - J(SQ), MUSD |
|---|---|---|
| central, s_pt 0 | 1.1740 | [108.013, 189.065] |
| central, s_pt 0.5 | 1.1747 | [108.717, 189.404] |
| strategic_poacher | 1.1747 | [113.234, 216.745] |
| coalition strike, both striking, s_pt 0 / 0.5 (reported) | 1.0480 / 0.9627 | [113.013, 233.882] / [91.555, 203.025] |

Sensitivity (reported): pool exit 0.12 with scarring 0.25 [61.99, 112.63]; SC_low [86.10, 153.14]; SC_high
[141.00, 242.19]; J at dilution multiplier 1.0 [108.02, 189.20].

## Solvency (tau* = 0.030, triple-stress bisection)

| Arm | 64-seed p10 FundBalance, MUSD |
|---|---|
| central | 3.575 |
| central-with-erosion | 0.539 |
| adversarial_stress | 1.844 |
| ai_capability_jump | 2.074 (0.339 without the countercyclical cap) |
| demand_tail_t36 (reported) | 0.994 (-0.356 without the cap) |
| vendor_replacement_stress (reported, not in Feas_pre) | -2.866 (-10.108 without the cap) |

x_rec is solvent only at the legal maximum levy, and in the covered arms partly because the cap scales credits down
(minimum scale 0.80 in ai_capability_jump, 0.62 in vendor stress). Levy plus surcharge is 3.18% of the levy base
(central median), above the 3% levy bound; the 24-month surcharge is out of precedent (Gate 1.5 line about 6 months).

## How each of the 10 iter_003 shocks was handled (all INTEGRATED, by exact key)

| Shock | iter_004 encoding | Result |
|---|---|---|
| `termination_debit_settlement_rule` | lever {0, 1}; code 1 charges max(s w_J db, ITS SC) cash per termination, no debit in q or ncr; debit_gift placebo in B.11 | debit_gift never pays; raw termination medians <= 0 |
| `train_or_pay_levy_rule` | lever {0, 1} with `train_or_pay_surcharge_months` {6, 12, 24, 36} and `train_or_pay_target_share` {0.25, 0.5, 0.75}; target capped by spare in-bandwidth seats | post_zero unprofitable; compliant firms pay 1.17 MUSD per run |
| `junior_hiring_strike_coalition_share` | coalition arm (top 10 by S_f0, onset 6) at s_pt 0 and 0.5; strike gate in CLAIM-3 | strike unprofitable (aggregate and per striker) |
| `junior_wage_productivity_passthrough_share` | CLAIM-3 central at s_pt 0 and 0.5; frontier at both; B.11 at 0.5; firm TV in Pi_f | CLAIM-3 passes at both |
| `churn_placebo_correction_rule` | owner's dual gate, no epsilon; placebo subtracts the bystander median once | raw PASS, placebo FAIL |
| `over_bandwidth_dilution_shadow_cost_multiplier` | J at 2.0, sensitivity 1.0; planner_J on non-flood variants, FT-FL increment, flood gate | increment and flood gate PASS; APR dJ FAIL |
| `fund_solvency_stress_scenario` | tau* bisection on min of three p10s; 64-seed p10 >= 0 in all three in Feas_pre | x_rec at tau* = 0.03 |
| `countercyclical_credit_outlay_cap_rule` | lever {0, 1}; kappa = min(1, (trailing revenue + balance) / trailing outlay) | lifts p10 in every stress arm; vendor stress still negative |
| `affiliate_poach_rotation_rule` | lever {0, 1}; intra-group poach = termination + rehire, origin fee to the fund; APR in B.11 | APR unprofitable under the rule |
| `recommendation_fallback_rule` | every deduplicated Feas_pre member screened; smallest violation, RELEASE BLOCKED | 15 screened, 0 passed |

## Red team (04_redteam_audit.json), critical and high

- High, probe-backed, breaks CLAIM-2: over-bandwidth flood by small firms (above).
- High, probe-backed, no gated claim: vendor_replacement_stress at s_pt 0.5 leaves x_rec's median pipeline at 1.0013
  (45% of seeds below 1.0), 0.982 with levy-base erosion. That arm is outside the CLAIM-3 arm set.
- High, probe-backed, no claim: no levy headroom (tau* at the 0.03 bound).
- 17 proposed iter_005 shocks, including `over_bandwidth_junior_month_charge_rule`, `pure_flood_firm_payoff_variant_rule`,
  `posting_rule_prices_settlement_and_surcharge`, `train_or_pay_pool_availability_waiver_rule`,
  `total_levy_burden_share_cap` and `vendor_replacement_stress_passthrough_arm`.

## Process notes and open decisions

- Agent 3 prototyped the rules before the C2 spec (to measure the train-or-pay surcharge the brief asks to calibrate
  "above the saved margin"); the formal-modeler subagent then wrote the spec against the prototype, raised ten
  objections (O-1..O-10), and the code was changed to the stricter option on each before the sweep (placebo
  subtracts the bystander median once, per-striker strike gate, a 6-month surcharge arm). B.17 of the spec records them.
- A junior continuation term in the firm terminal value was tried and dropped: it valued diluted juniors as liabilities
  and made a strike pay. The brief names mid/senior stock only.
- One edit falls outside the brief's path list: `tests/test_ai_labor_iter_003.py` asserted `latest_iter == "iter_003"`,
  which cannot hold once the registry advances; it now asserts `>= "iter_003"`. Nothing else in that file changed.
- Decision for the owner: the flood result is a consequence of adding terminal value without changing the myopic
  posting rule. The next step is either an over-bandwidth charge or credit forfeit (red-team shocks), or a posting rule
  that prices terminal value, settlement and surcharge.
- Figures transcribed in `pipelines/ingest` keep verify-before-reuse flags; the train-or-pay precedents were cited from
  recollection without network access.

Files: `domains/ai_labor_reallocation/pipelines/ingest/ingest_iter_004.py`,
`domains/ai_labor_reallocation/pipelines/sim/sim_iter_004.py`, `domains/ai_labor_reallocation/runs/iter_004/` (01-04),
`domains/ai_labor_reallocation/README.md` (maturity rule), `tests/test_ai_labor_iter_004.py`, the latest_iter
assertions in `tests/test_cartridge_ai_labor.py` and `tests/test_ai_labor_iter_003.py`, and the
`ai_labor_reallocation` entry in `registry.yaml`.
