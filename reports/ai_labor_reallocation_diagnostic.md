# ai_labor_reallocation: diagnostic summary (iter_001 and iter_002 unsealed)

Cartridge `domains/ai_labor_reallocation/` (archetype `matching`), branch `duet/cartridge-ai-labor`.
Neither iteration is sealed. Both stop honestly on one Release blocker each; no claim is acknowledged, overridden
or weakened. All figures below are 64-seed medians from the committed `03_sim_results.json` files unless stated.
Source figures in the world states were transcribed without network access and are flagged verify-before-reuse.

## Gate outcome

| Gate | iter_001 | iter_002 |
|---|---|---|
| C1 audited | PASS | PASS |
| C2 | PASS | PASS (15 prior shocks: 14 INTEGRATED, 1 DEFERRED) |
| C3 `CLAIM-1` stability | PASS (0 of 208,800 markets) | PASS (0 of 998,400 markets) |
| C3 `CLAIM-2` churn mill | PASS, vacuous (x_rec paid no credit) | **FAIL** (p90 gain +0.364 MUSD, median dJ +0.011) |
| C3 `CLAIM-3` pipeline + J CI | **FAIL** (feasible set empty) | PASS (MS60/MS0 1.169; CI [129.4, 218.4] MUSD) |
| C4 | PASS | PASS |
| Sealed | no (`iter_001_AUDIT_NOTE.md`) | no (`iter_002_AUDIT_NOTE.md`) |
| Sweep | 3,512 runs, 0.5 min, 4 workers | 16,844 runs, 2.6 min, 4 workers |

## iter_001: why CLAIM-3 failed

Every credited policy needed more than the 3% `training_levy_rate` cap to stay solvent, so the feasible set was
empty and the fallback (voucher only) lost to the status quo on J. The red team showed CLAIM-2 only passed because
the fallback paid no credit, and that a median-size firm profits from churning under the 50% credit.

## iter_002: how the iter_001 shocks were handled

| iter_001 shock (exact key) | iter_002 |
|---|---|
| `churn_mill_deviant_firm_rule` | INTEGRATED: every firm rank, all 64 seeds, p90 statistic, flood on/off |
| `over_bandwidth_credit_share` | INTEGRATED: lever fixed at 0.0; review cost on every junior |
| `net_additionality_baseline_months` | INTEGRATED: headcount-indexed quota, grid {0, 12, 24} |
| `per_worker_lifetime_credit_months` | INTEGRATED: portable ledger, grid {6, 12} |
| `mid_level_apprentice_reclassification_share` | INTEGRATED: eligibility rules E1-E4; relabel requests in `adversarial_stress` |
| `early_career_ai_exposed_employment_change` | INTEGRATED: x2.0 from t = 24 in `ai_capability_jump` |
| `senior_review_hours_per_junior_month` | INTEGRATED: x1.5 from t = 24, joint 80-hour review cap |
| `voucher_credential_inflation_share` | INTEGRATED: credential weight 0; 0.5 credential-only in stress arm |
| `training_levy_base_erosion_share` | INTEGRATED: 25% erosion from t = 12 inside the tau* bisection |
| `fund_solvency_quantile` | INTEGRATED: tau* bisected on the p10 of 16 pilot seeds |
| `training_levy_rate` | DEFERRED: Gate 1.5 kept the [0, 0.03] bound (above any real precedent) |
| `junior_wage_productivity_passthrough_share` | INTEGRATED: 0.5 in every CLAIM-2 run |
| `trained_junior_poaching_rate_annual` | INTEGRATED: 0.35 from t = 12 in stress arm, plus a poacher fee |
| `quantal_response_scale_zeta` | INTEGRATED: x2.0 in stress arm |
| `involuntary_termination_scarring_months` | INTEGRATED: 6 junior-months per firing in J; claim also at 3 |

Result: 24 of 33 non-status-quo policies became stress-solvent inside the 3% cap (10 remain TAU-INFEASIBLE).
The recommended policy `s35_k1_c24_v00_b12_l12` (35% credit, 24-month clawback, 12-month additionality window,
12-month lifetime cap) has tau* = 0.0234, additionality 1.22, outlay 9.65 MUSD, unmatched junior-months 15 vs
13,773 under the status quo.

## iter_002: why CLAIM-2 fails

Two separate causes, confirmed by a read-only re-run (`flood = 0` vs `flood = 1` variants for x_rec, 20 ranks x 64 seeds):

1. **A real churn exploit at the vesting boundary.** The clawback applies while `tenure < clawback_retention_months`,
   so firing a credited apprentice at exactly tenure 24 repays nothing. Without any flooding, the best termination-only
   variant still gains at p90 = +0.091 MUSD (rank 0; 25% of seeds gain), driven by `tau_term` 24 (+0.058) and 12 (+0.032).
2. **A measurement interaction with flooding.** Adding the flood (posting up to the mentorship cap) lifts the p90 gain to
   +0.364 MUSD and makes median dJ positive (+0.011). The flood-only diagnostic shows extra hiring itself pays at p90
   (+0.13 to +0.30 MUSD) and can raise J: the compliant quantal-response hiring rule is neither the firm's best response
   nor planner-optimal, so the claim partly measures that gap rather than churn.

The planner_J clause passes for every termination-only variant (max median dJ 0.0000); it fails only with flooding.

## Main risks

- **CLAIM-2 is open**: fix the vesting boundary (`clawback_vesting_rule`) and separate pure-flood from churn in the
  claim against a best-responding baseline (`churn_mill_deviant_firm_rule`), as the iter_002 red team proposes. Do not
  relax the p90 or every-firm test.
- **87% of the J gain is avoided scarring** (145.3 of 167.4 MUSD) and pool members never leave for adjacent jobs, so the
  policy case leans on the 11,600 USD shadow cost (`objective_displaced_cohort_scarring_shadow_cost_usd`); the CI stays
  positive at the low bound 8,928.5 ([103.5, 176.3] MUSD).
- **Demand collapse**: under `vendor_replacement_stress` the additionality quota pays no credits while 11.6 MUSD of levy
  sits idle; J is 2.3 MUSD below the status quo.
- **Stress solvency**: under `adversarial_stress` the recommended policy's fund p10 is -0.46 MUSD.
- **Data**: no entry-to-senior ratio series or measured junior wage distribution was ingested; senior-pipeline results
  depend on practitioner estimates (`eng_practice_estimates`).
- **Code gap found by the red team**: the relabel-request credit check counts zero by construction (requests never reach
  the eligibility code), so it does not test anything; the voucher completion rule never lowers experience already above
  the cap (a documented reading of the spec).

## Next step

Open iter_003 (`make next-iter DOMAIN=ai_labor_reallocation FORCE=1`) and integrate the 11 iter_002 shocks by exact key.
