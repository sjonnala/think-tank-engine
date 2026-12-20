# ai_labor_reallocation iter_003: unsealed diagnostic (CLAIM-2 still fails)

Cartridge `domains/ai_labor_reallocation/`, branch `duet/ai-labor-iter-003` from `origin/main` at `1549f61`.
iter_003 is **not sealed**. `make validate-all DOMAIN=ai_labor_reallocation ITER=003 STRICT=1` and
`make seal DOMAIN=ai_labor_reallocation ITER=003` both stop on one Release blocker, `CLAIM-2`. No claim was weakened,
no audit note acknowledges anything, and no byte of `iter_001`, `iter_002`, `engine/`, the `Makefile` or
`release_blockers.yaml` changed. All figures are 64-seed values from the committed
`runs/iter_003/03_sim_results.json` unless stated.

## Gate outcome

| Gate | iter_003 |
|---|---|
| C1 audited (Gate 1.5, fresh subagent) | PASS |
| C2 (formal-modeler subagent) | PASS: all 11 iter_002 `next_iter_shocks` integrated by exact key |
| C3 `CLAIM-1` stability | PASS: 0 blocking-pair markets of 2,321,040; generic DA equals the fast path on 959 of 959 audit markets |
| C3 `CLAIM-2` churn mill | **FAIL**: max over 20 ranks of p90 best-variant dPayoff = +1.696 MUSD (all 20 ranks > 0); max median dJ = +4.518 MUSD at ITS 6, +4.751 at ITS 3 |
| C3 `CLAIM-3` pipeline and J CI | PASS in central and in `strategic_poacher` (details below) |
| C4 (fresh-context red team) | PASS |
| Non-claim invariants | all 13 `[CODE ...]` checks PASS (`invariants_passed: true`) |
| Sealed | no |
| Sweep | 38,833 runs of 60 months, 7.4 min wall on 4 workers (bound 43,628; guard projected 7.2 min) |

Recommended policy `x_rec = s35_k1_c24_v00_b12_l06_r1111_g2_p05`: credit share 0.35, cap 1, clawback 24 months,
no voucher, 12-month quota window, 6-month lifetime cap, every new rule on (promotion-vested clawback, in-bandwidth
lambda-weighted quota, demand-indexed baseline, idle-levy suspension, affiliate-pair enforcement, origin fee 0.5),
`training_levy_rate` tau* = 0.015938. It was chosen by the fallback rule: none of the four screened Feas_pre members
passed the churn screen, so x_rec is the first Feas_pre member in J order (median J 263.95 MUSD vs 115.49 for SQ).

## CLAIM-3 (PASS)

| Arm | median MS60/MS0 | 90% empirical paired CI of J(x_rec) - J(SQ), MUSD |
|---|---|---|
| central (pool exit 0.02/month, partial scarring 0.5) | 1.1733 | [110.496, 191.537] |
| strategic_poacher (share 0.2, origin fee 0.5) | 1.1707 | [112.308, 222.287] |

Exit sensitivity (reported, not gated): no exit [131.2, 222.3]; exit 0.02 with scarring 0.25 [100.3, 175.8];
exit 0.12 with scarring 0.25 (`pool_exit_high`, audit worst case) [65.2, 114.2]. SC bounds: [89.5, 155.9] at
SC_low, [143.5, 244.7] at SC_high. Avoided scarring is 0.84 of the median J gain.

## The exact blocker: CLAIM-2

The promotion-vested clawback works as written: at `tau_term = clawback_retention_months = 24` every terminated
credited junior repaid its credits (117 of 117 in the screen subset, vs 0 of 126 under the iter_002 fixed-month
rule) and added one debit per credit month. The boundary exploit iter_002 found is closed. CLAIM-2 still fails for
three reasons, each confirmed by a separate run:

1. **The scaled debit is a hiring freeze, not a penalty.** Debits switch the firm's vacancy belief to the uncredited
   rule, so it posts fewer seats. Under the 60-month firm payoff (no terminal value) with wage pass-through 0.5,
   marginal junior hires lose money, so hiring less raises payoff. In 16 seeds at rank 0, a post-credit termination
   (`T PC`) cut the deviant's credited hires from 24 to 7 and total hires from 121.5 to 105 (medians) and raised its
   payoff by a median +0.31 MUSD after repaying about 0.10 MUSD of credits. Affiliate rotation (`ROT PC`) does the same
   at group scope, and is the best variant at every one of the 20 ranks (p90 up to +1.58 MUSD). The red team showed
   that 36 debits with no termination at all raise the largest firm's payoff (p90 +1.00 MUSD).
2. **planner_J fails on flooding, not churn.** The worst median dJ (+4.52 MUSD) is a flood+termination variant; the
   pure over-bandwidth flood raises J at 15 of 20 ranks and is privately profitable at p90 for 16 of 20 ranks
   (`[BR-CHECK]`). Termination on top of a flood lowers J (median -1.48 to -0.21 MUSD, `[CHURN-INCREMENT]`).
3. **A measurement noise floor.** The red team found that firms that never deviate show a p90 payoff change of
   +0.44 to +0.46 MUSD in the same runs (spillovers through the shared market). x_rec's statistic is well above it,
   so this does not rescue x_rec, but no credited policy can pass `firm_payoff <= 0` as the test is built.

## How each of the 11 iter_002 shocks was handled (all INTEGRATED)

| Shock (exact key) | iter_003 encoding | Result |
|---|---|---|
| `clawback_vesting_rule` | lever {0, 1}; code 1 repays any pre-promotion termination, debits = credit months; triggers PC, E, c-1, c, c+1, PP | boundary exploit closed (117/117 repaid); debits create the freeze above |
| `churn_mill_deviant_firm_rule` | 16 termination-bearing variants (termination-only, flood+termination, rotation, launder) at all 20 ranks x 64 seeds; compliant firms best-respond within bandwidth; pure flood in `[BR-CHECK]` | CLAIM-2 FAIL; BR-check positive at 16/20 ranks |
| `net_additionality_quota_counting_rule` | code 1: in-bandwidth uncredited hires weighted by lambda, counted next month | 0 over-bandwidth hires counted for x_rec |
| `net_additionality_baseline_demand_index` | code 1: baseline x Delta_t | `demand_tail_t36`: 597 credited hires, J - J(SQ) median +154.9 MUSD |
| `idle_fund_levy_rebate_rule` | code 1: no levy in a month whose trailing 12-month outlay is zero | never triggered for x_rec in any arm |
| `fund_solvency_stress_scenario` | tau* bisected on min(p10 central-with-erosion, p10 adversarial_stress); Feas needs adversarial 64-seed p10 >= 0 | x_rec adversarial p10 >= 0 (test recomputes it) |
| `early_career_ai_exposed_employment_change` | arm `demand_tail_t36`: Delta_t = 1 + 3.0*dE from t = 36 | fund p10 +1.098 MUSD; CI [123.2, 210.7] |
| `strategic_poacher_firm_share` | arm with 4 poacher firms poaching trained juniors by net value; origin fee lever {0, 0.5, 1} | CLAIM-3 passes with poachers; fee does not change poach counts (316 / 324 / 316) |
| `corporate_group_debit_scope` | lever {1, 2}; E4 and debits per affiliate pair; rotation and launder deviations | group scope blocks re-crediting (0 side-hire credits vs 4,371 per-firm in launder) |
| `mid_level_apprentice_reclassification_share` | relabel requests go through the live S9 `credit_decision`; placeholder removed; mutation self-test | 0 credits on all requests (all fail E1); self-test counts 263-316 credits |
| `pool_exit_to_adjacent_occupation_rate_monthly` | CPS/SIPP-sourced prior (Gate 1.5 widened max to 0.12); 0.02 in central with partial scarring 0.5 | CLAIM-3 survives; see exit sensitivity above |

## Red team top findings (04_redteam_audit.json)

- Critical: stopping junior hiring is privately profitable under every policy tried; if the 10 largest firms stop
  from month 6, the x_rec CI becomes [-46.3, 14.5] MUSD and both CLAIM-3 clauses fail.
- High: the termination debit pays the firm (above); the CLAIM-2 noise floor; planner_J driven by flooding; the
  demand-indexed quota leaves x_rec's fund at p10 -2.595 MUSD in `vendor_replacement_stress` and +0.255 in
  `ai_capability_jump`, arms the bisection does not use.
- Medium: the fallback picked the screened policy with the worst churn numbers on a 0.39 MUSD J lead; the origin fee
  does not deter poaching and poaching carries no debit or rehire block.
- Proposed iter_004 shocks: `junior_hiring_strike_coalition_share`, `junior_wage_productivity_passthrough_share`,
  `train_or_pay_levy_rule`, `termination_debit_settlement_rule` (cash charge, kept out of the posting belief),
  `churn_placebo_correction_rule`, `over_bandwidth_dilution_shadow_cost_multiplier`, `fund_solvency_stress_scenario`,
  `countercyclical_credit_outlay_cap_rule`, `affiliate_poach_rotation_rule`, `recommendation_fallback_rule`.

## Notes and open decisions

- The brief names `engine.mechanisms.matching.DeferredAcceptanceMarket`; that class does not exist. The engine defines
  only the `MatchingMechanism` protocol, so the sim reuses the iter_002 `AILaborDeferredAcceptance` class and checks it
  against the protocol.
- `churn_placebo_correction_rule` (differencing against non-deviating firms) would change how the CLAIM-2 statistic is
  computed. It needs your decision before iter_004, since it could read as weakening a Release blocker.
- The occupational-exit prior is derived (SIPP occupation-change share x BLS CPS U-to-E flows), not a published
  monthly series for software juniors; verify before reuse.

Files: `domains/ai_labor_reallocation/pipelines/ingest/ingest_iter_003.py`,
`domains/ai_labor_reallocation/pipelines/sim/sim_iter_003.py`, `domains/ai_labor_reallocation/runs/iter_003/`
(01-04), `tests/test_ai_labor_iter_003.py`, one assertion in `tests/test_cartridge_ai_labor.py` (latest_iter), and
the `ai_labor_reallocation` entry in `registry.yaml`.
