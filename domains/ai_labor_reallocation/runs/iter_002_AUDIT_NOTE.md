---
iteration: iter_002
status: unsealed_diagnostic_claim2_churn_and_flood
acknowledged_claims: []
---

# iter_002 unsealed diagnostic note (ai_labor_reallocation)

`domains/ai_labor_reallocation/runs/iter_002/` is intentionally **unsealed** and has no `MANIFEST.sha256`.
`make validate-all DOMAIN=ai_labor_reallocation ITER=002 STRICT=1` and `make seal ... ITER=002` refuse because the
Release blocker `CLAIM-2` fails. No claim is acknowledged or overridden (`acknowledged_claims: []`); no gate was
weakened and no artifact in `runs/iter_002/` was edited after its stage produced it.

- `CLAIM-1` (`all_seed_periods`): PASS, 0 blocking-pair markets of 998,400; generic DA equals the fast path on 959 of 959 non-trivial audit markets.
- `CLAIM-2` (`firm_payoff`, `planner_J`): **FAIL** for the recommended policy `s35_k1_c24_v00_b12_l12`: max over the 20 firm size ranks of the p90 best-variant churn payoff gain = +0.3644 MUSD (rank 8); max median dJ = +0.0111 MUSD at ITS 6 and +0.0604 at ITS 3.
- `CLAIM-3` (`pipeline_t60`, `J_ci`): PASS, median MS60/MS0 = 1.1687; 90% empirical paired CI of J(x_rec) - J(SQ) = [129.377, 218.429] MUSD.

Full write-up: `reports/ai_labor_reallocation_diagnostic.md`. The iter_002 red team (`04_redteam_audit.json`)
names the fixes for iter_003 by exact key (`clawback_vesting_rule`, `churn_mill_deviant_firm_rule`, ...).
