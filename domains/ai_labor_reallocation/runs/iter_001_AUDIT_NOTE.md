---
iteration: iter_001
status: unsealed_diagnostic_claim3_and_levy_solvency
acknowledged_claims: []
---

# iter_001 unsealed diagnostic note (ai_labor_reallocation)

`domains/ai_labor_reallocation/runs/iter_001/` is intentionally **unsealed** and has no `MANIFEST.sha256`.
No claim is acknowledged or overridden here (`acknowledged_claims: []`), and no gate was weakened.

## Gate outcome

- C1 (audited) PASS, C2 PASS, C4 PASS.
- C3 FAIL on one Release blocker:
  - `CLAIM-1` (clause `all_seed_periods`): PASS, 0 blocking-pair markets of 208,800; generic DA equals the fast path on 957 of 957 non-trivial audit markets.
  - `CLAIM-2` (clauses `firm_payoff`, `planner_J`): PASS, but only because the recommended policy pays no credit.
  - `CLAIM-3` (clauses `pipeline_t60`, `J_ci`): **FAIL**. Every credited policy is `TAU-INFEASIBLE` at the `training_levy_rate` bracket cap 0.03, so the feasible set is empty and the fallback recommendation `s00_k1_c00_v12` (voucher only) leaves the t = 60 pipeline at 0.909 and loses on J (90% empirical paired CI [-15.463, -2.775] MUSD).

## Why iter_002 is opened with FORCE=1

The fresh-context red team (`04_redteam_audit.json`) found that the blocker is structural, not a code bug:
the levy bracket and median-only solvency rule (`training_levy_rate`, `fund_solvency_quantile`), the missing
net-additionality baseline (`net_additionality_baseline_months`), and a CLAIM-2 test that only checks the
largest firm (`churn_mill_deviant_firm_rule`, `over_bandwidth_credit_share`). Its 15 `next_iter_shocks`
are addressed by exact parameter key in iter_002's `shock_integration`.
