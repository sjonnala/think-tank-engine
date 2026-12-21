# ai_labor_reallocation iter_005: unsealed diagnostic (CLAIM-2 fails the three-clause gate)

Cartridge `domains/ai_labor_reallocation/`, branch `duet/ai-labor-iter-005` from `origin/main` at `6f2c4ed`
(baseline confirmed: `make validate-registry` PASS, `396 passed`). iter_005 is **not sealed**:
`make validate-all DOMAIN=ai_labor_reallocation ITER=005 STRICT=1` stops on one Release blocker, `CLAIM-2`, so
`make seal` was not run. No claim was weakened, no epsilon was added, no audit note acknowledges anything, and no byte
of `iter_001`..`iter_004`, `engine/`, the `Makefile`, `release_blockers.yaml` or any other domain changed. Figures are
64-seed values from the committed `runs/iter_005/03_sim_results.json` unless stated.

## Gate outcome

| Gate | iter_005 |
|---|---|
| C1 audited (Gate 1.5, fresh subagent) | PASS: 12 new keys, nothing demoted, 4 new counter-hypotheses, 23 audit notes |
| C2 (formal-modeler subagent) | PASS: all 17 iter_004 `next_iter_shocks` integrated by exact key (R-54..R-70) |
| C3 `CLAIM-1` stability | PASS: 0 blocking-pair markets of 3,464,400; generic DA equals the fast path on 959 of 959 audit markets |
| C3 `CLAIM-2` churn mill (three clauses + planner_J) | **FAIL**: clause 1 +0.0126, clause 2 +0.0063, clause 3 +1.0320 MUSD, planner_J +0.2432 MUSD |
| C3 `CLAIM-3` pipeline, J CI, strike gate | PASS (central s_pt 0 and 0.5, strategic_poacher, three strike configurations) |
| C4 (fresh-context red team) | PASS: 0 critical, 5 high (all probe-backed), 6 medium, 4 low; 16 next_iter_shocks |
| Non-claim invariants | all 15 `[CODE ...]` checks PASS |
| v1 Domain Maturity Rule | **not met** (STRICT seal fails; probe-backed high findings explain the CLAIM-2 failure) |
| 16-seed pilot | run first (29,329 runs, 7.3 min): CLAIM-2 already failed, CLAIM-1/3 passed, tau* 0.0253 |
| Sweep | 57,889 runs of 60 months, 15.0 min wall on 4 workers (budget 25 min) |

Recommended policy `x_rec = s35_k1_c24_v00_b12_l12_r1101_g2_p10_x1111_m06_h75_y11110_f70_q30_z08`, labelled
**RELEASE BLOCKED**: credit share 0.35, lifetime cap 12, clawback 24, train-or-pay 6 months at target share 0.75,
poach compensation 1.0, quota not demand-indexed, every iter_005 rule on except `termination_settlement_scope_rule`
(0), settlement floor 69,600, burden cap 0.03, kappa floor 0.8, tau* = 0.025313 (within the 0.027 headroom). It was
chosen by `recommendation_fallback_rule`: the first 6 of 7 Feas_pre members in J order were screened and none passed,
and this one had the smallest screen violation (0.80 MUSD). Median J 263.10 MUSD; CI vs SQ [108.96, 189.53] MUSD.

## CLAIM-2 (x_rec, 20 ranks x 64 seeds, 22 variants incl. FL, s_pt 0.5)

| Clause | Value | Verdict |
|---|---|---|
| (1) raw max median dPayoff; firing-majority medians >= 0 | +0.0126 MUSD (rank 16 FL/FT late triggers); 64 cells | **FAIL** |
| (2) max placebo-differenced mean | +0.0063 MUSD (rank 13 T 12) | **FAIL** |
| (3) max over ranks of p90(max_v) minus null p90 | +1.0320 MUSD (rank 2: 1.679 vs 0.647; tail variant PZ) | **FAIL** |
| planner_J non-flood median dJ (ITS 6 / 3) | +0.2432 / +0.2432 MUSD (rank 2 PZ) | **FAIL** |
| planner_J churn increment / pure flood dJ | 0.0000 / 0.0000 | PASS |

Root causes (red team, probe-backed, `runs/iter_005/04_redteam_audit.json`):

1. **Train-or-pay is nearly inert under the burden cap (high).** With tau* = 0.0253, the 0.03 per-firm cap leaves
   room for only about 10% of the surcharge, so the largest firms gain from posting zero in 28-45% of seeds (p90 up
   to +2.0 MUSD). This drives clause 3 and the PZ tail. Without the cap the tail falls below the null floor.
2. **The in-bandwidth "flood" is a gate artifact (medium).** Every positive median is the FL variant filling legal
   room inside bandwidth (no charge, no forfeit) at +0.007 to +0.013 MUSD, with negative means.
3. **planner_J rises when a large firm posts zero (medium).** Other firms absorb every junior and allocation improves
   (+0.24 MUSD); no subsidy is cycled. It still fails the clause as written.
4. **Clause 2 is noise (low).** The +0.0063 mean has a 90% interval of [-0.016, +0.033].

## What the iter_005 rules did

- **Over-bandwidth charge and forfeit (R-54, R-55):** the pure flood is unprofitable at the median wherever it posts
  above bandwidth (screen ranks: median -0.23 MUSD with both rules vs -0.02 with neither).
- **Settlement scope (R-60):** exempting uncredited juniors reopened the launder channel in exploration; the
  same-pair rehire settlement and the exempt-termination debit close it (LAU median -7.5 MUSD). x_rec ended up with
  the scope rule off.
- **Intra-pair reallocation (R-57):** removes the iter_004 APR PC planner_J artifact (APR now -0.60 MUSD raw, dJ <= 0),
  but the red team found it also makes the clawback-window churn triggers fire almost never (a structural pass, not
  deterrence), absorbs poach-fee recoveries (~1.75 MUSD per run) and shields the flood coalition.
- **Forward-looking posting (R-62):** almost no change in central (J 263.10 vs 263.17 myopic).
- **Solvency (R-63, R-65, R-68):** tau* 0.0253 with all five stress arms solvent at p10 (lowest 0.125 MUSD,
  demand_tail_t36 with erosion). The kappa floor binds in 10-31 of 64 seeds per arm (not visible in medians).
- **Strikes (R-66):** the full top-10 strike stays unprofitable; partial strikes are slightly profitable in some
  cells (+0.03 to +0.07 MUSD per striker) but keep the pipeline at 1.17 with CI > 0, so the gate holds.
- **Stress arms:** vendor_replacement_stress with pass-through collapses the pipeline (median 0.75, 98% of seeds below
  1.0) because the quota is no longer demand-indexed; ai_capability_jump_early with erosion is insolvent at p10
  (-0.68 MUSD) and is outside the tau* arm set.

## v1 Domain Maturity

Not met. Part 1 fails (STRICT validate-all stops on CLAIM-2). Part 2 also fails: five probe-backed high findings,
one of which (the burden cap making train-or-pay inert) breaks CLAIM-2 clause 3.

## Decisions for the owner (iter_006)

1. Whether the 0.03 burden cap should exempt the train-or-pay surcharge (or the levy target should sit lower), since
   the cap is what lets large firms stop training.
2. Whether the in-bandwidth flood and the PZ allocation effect belong in the CLAIM-2 gate as written, or whether FL
   should be split into its over-bandwidth component (the red team's `pure_flood_over_bandwidth_component_variant_rule`).
3. Whether to keep R-57 intra-pair reallocation, carry the credit spell across the transfer, or bar it in forfeit months.
4. How to keep vendor-stress credits flowing without the insolvency that demand indexing caused.

## Reproduce

```
.venv/bin/python domains/ai_labor_reallocation/pipelines/ingest/ingest_iter_005.py
.venv/bin/python domains/ai_labor_reallocation/pipelines/sim/sim_iter_005.py --pilot --workers 4   # 16-seed pilot
.venv/bin/python domains/ai_labor_reallocation/pipelines/sim/sim_iter_005.py --workers 4           # about 15 min
make validate-all DOMAIN=ai_labor_reallocation ITER=005 STRICT=1   # exits 2 on CLAIM-2
```

Process note: the iter_005 design went through a 16-seed exploration before the spec was written; the spec records the
pilot-driven choices (R-60 anti-laundering, the T PR variant, the R-57 receiver condition, the R-68 lever tuning) as
[PILOT], and the formal modeler's objections are in its B.17.
