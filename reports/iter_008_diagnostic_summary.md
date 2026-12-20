# iter_008 diagnostic summary: why iter_008 is unsealed

Written 2026-12-20 on branch `duet/iter-008` (from `main` c4dc58d, the PR #3 merge commit). `runs/iter_008/` is **unsealed**:
`make seal ITER=008` refuses with one release-blocker failure, CLAIM-12. Nothing was relaxed, dropped or overridden: every K1
threshold, K1s, K4, K8 (K8a, K8b, K8c) and the claim gates were applied as written. K1s and K8c stayed feasibility gates. There
is no `runs/iter_008_AUDIT_NOTE.md`.

## 1. Gate results

| Command | Result |
|---|---|
| `make next-iter` | refused (iter_007 is unsealed by design); iter_008 was opened with `make next-iter FORCE=1` |
| `make validate-c1 ITER=008` / `validate-c1-audited` | PASS (world state carried from iter_007 plus the new lever `suspension_rate_gap_credit`; auditor PASS, no demotions, CH15 added) |
| `make validate-c2 ITER=008` | PASS (23 members, run bound 9,049) |
| `make validate-c3 ITER=008` | **FAIL**: CLAIM-12 (release blocker) |
| `make validate-c4 ITER=008` | PASS (red-team audit, fresh context) |
| `make test` / `pytest -q tests` | 125 passed (7 new iter_008 sim tests) |
| `make seal ITER=008` | **refused**: CLAIM-12 |

Simulation: 8,153 runs (the D.10 expected count, formula match), 2,719 s (45 min) on 4 workers, within the approved 15,000 runs
and 2 h. Benchmark 0.338 s/run (projection 58.6 min, under the 105-min stop); the runtime guard peaked at 49.9 min projected.
`invariants_passed: true`; every [CODE] check passed, including the new paired post-death, rate-gap and iter_007 regression
checks (SQ and H1 aggregates equal iter_007's to the printed digit, and all 14 bisection warm starts reproduced iter_007's
P(tau*) exactly, so every member stopped after one evaluation).

## 2. What changed in iter_008 (red-team iter_007 priorities 1-4; 5-10 deferred)

1. **O2 as a ratio to SQ** (`objective_o2_normalization = ratio_to_sq`): J = 0.40 O1/O1_SQ + 0.20 O2/O2_SQ + 0.20 O3/O3_SQ +
   0.20 O4/O4_SQ, so J(SQ) = 1.00.
2. **Family-care charge** (`objective_informal_replacement_opportunity_cost_usd_per_hour = 23.18`): informal, gray and private
   agency hours above each household's month-23 level are charged at 23.18 USD/h (family-IP hours net of their wage).
3. **Rate-gap credit** (`suspension_contingent_rate_gap_credit`, lever `suspension_rate_gap_credit`): the red team's formula is
   always zero as written (Gate 1.5 found this), so the spec pays the gap against a reference rate the cut and suspension do not
   move: r_ref = uncut base rate (I_idx = 0) or max(uncut base, shadow index) (I_idx = 1), capped at 0.30 x base, from the fund.
4. **Paired death charge** (`objective_post_death_charge_rule = paired_sc_central_same_seed_counterfactual`): a death is charged
   what the same household books in its own SC_CENTRAL run (same seed); the matched cohort is the fallback. In the pairable runs
   99.06% of post-death months were paired-dead, 0.94% paired-alive and 0.005% fell back.

## 3. Why it is still unsealed

**CLAIM-12 fails on two members, one seed each.** Claim-level CLAIM-12 requires every one of the 23 members to pass. Members
passing: 21/23, violations 2 over 23 x 10 checks (iter_007: 0/16 passing, 83 violations). The two failures are both cf2
members on seed 106: F30_I1_cf2_sc1_k1 (J_ref difference -0.0008) and F30_I0_cf2_sc1_k1 (-0.0060). Both members already fail
K1, K1s, K4 and K8, and neither is in Feas(0.90). Under the iter_007 objective the same check gives 117 violations (0/23
passing), so the O2 ratio and the family-hours charge together fixed almost all of CLAIM-12. At (p_u, p_r) = (0, 23.18) it has
0 violations; dropping the family charge (p_r = 0) at p_u = 45.24 gives 4.

**Everything else that blocks the seal passes:**
- CLAIM-38 PASS: K1 clause and J clause 23/23 in both SC_AUTH_CUT and SC_AUTH_CUT95 (iter_007: J clause 9/16).
- CLAIM-47 PASS: Feas(0.90) = {F30_I1_cf6_sc1_k1_rg1, F30_I1_cf7_sc1_k1_rg1}; x_rec(0.90) = F30_I1_cf6_sc1_k1_rg1 (tau*
  0.0128162), paired J(x_rec) - J(SQ) = -0.0292, 90% CI [-0.0351, -0.0214] -> IMPROVEMENT.
- CLAIM-48 (reporting, not a seal gate) PASS: the rate-gap credit raises access and agency-only access for all 7 RG1 members.

## 4. Comparison set (SC_CENTRAL, 49 seeds, medians; J is minimized, SQ = 1.0000)

| Policy | J (rg 0 = rg 1 in SC_CENTRAL) | J_007 | K1s rg 0 -> rg 1 | K8c rg 0 -> rg 1 | Failing gates rg 0 / rg 1 |
|---|---|---|---|---|---|
| SQ F20_I0_cf0_sc0_k0 | 1.0000 | 0.8000 | 0.6944 -> 0.6991 | 0.1084 -> 0.2314 | K1, K1s, K4, K8 / same |
| F30_I1_cf4_sc1_k1 (Rm 0) | 0.9745 | 0.8545 | 0.7962 -> 0.9369 | 0.4008 -> 0.8128 | K1s, K4, K8 / K4 |
| F30_I1_cf5_sc1_k1 | 0.9706 | 0.8401 | 0.8177 -> 0.9584 | 0.5155 -> 0.8262 | K1s, K4, K8 / K4 |
| F30_I1_cf6_sc1_k1 | 0.9708 | 0.8003 | 0.8600 -> 0.9607 | 0.6209 -> 0.8658 | K1s, K8 / **none** |
| F30_I1_cf7_sc1_k1 | 0.9689 | 0.8432 | 0.8812 -> 0.9629 | 0.6708 -> 0.8700 | K1s, K8 / **none** |
| x_rec F30_I0_cf8_sc1_k1 | 0.9784 | 0.8716 | 0.8726 -> 0.9417 | 0.6547 -> 0.7988 | K1s, K4, K8 / K4 |

The credit changes nothing in SC_CENTRAL (it pays only while the rate is cut or the index suspended), so J, G12 and G38 are the
twin's. In SC_IDX_SUSPEND_CUT it lowers J for every I1 member (cf6: -0.0092 [-0.0136, -0.0030]). For indexed (I1) members a plain
cut pays almost no gap, because their index rate already sits above the cut base rate. CLAIM-12 and CLAIM-38 counts for the rg 1
members equal their twins' (0 violations for every member of the table).

**Informational only** (K1s and K8c remain gates): if K1s and K8c were reported stress results, I1 cf4, cf5 and cf8 (with and
without the credit) would still fail K4, and I1 cf6 and cf7 without the credit would pass.

## 5. Choices, ambiguities and defects, reported rather than patched

1. **FORCE=1** to open iter_008 on top of the unsealed iter_007 (the only way to start it).
2. **CLAIM-12 scope**: the release blocker covers all 23 members, including members that are already infeasible. The spec allows
   no tolerance and no exclusion, so the iteration stays unsealed even though both feasible members pass G12 (margins +0.0034 and
   +0.0063). Changing that scope is the owner's decision (red team priority 3).
3. **Pair caches**: the spec says caches are written only by SC_CENTRAL result runs (at most 304). The code also wrote them for
   the tau = 0 Tier A0 runs of the 14 bisected members (528 files, 0.45 GB peak). Those extra files were never read and were
   deleted after the sweep; no result depends on them, but the [CODE paired post-death] check did not test this clause.
4. **Reporting bug**: the two pareto_frontier rows (both RG1 members) show `K3_P_all_seeds = 1e9`; the code only computed that
   value for bisected members. The red team recomputed 1.3545 and 1.3006. The K3 gate itself used the right value (the twin's).
5. **Spec correction carried out**: the red team's rate-gap formula pays zero as written; the spec's corrected formula (D.5) was
   implemented, not the literal one.
6. **Tooling**: one unapproved package (pyflakes) was installed for a lint check by mistake and uninstalled straight away; ruff,
   already present, did the check. No result depends on it.

## 6. What would make iter_009 sealable (red team's top three)

1. `feasibility_seed_set_rule`: require a member to pass on the 49 calibrated seeds and on all 64, with a K4 margin of at least 2
   seeds. On all 64 seeds Feas(0.90) is empty, and x_rec passes K4 by one seed (40/49 vs the 0.80 floor).
2. `medicaid_payer_cut_depth_endogenous_to_backfill`: let the payer choose the cut depth (1.0, 0.9, 0.8, 0.7) and suspension
   onset at t = 36, knowing the fund backfills the gap (CH15); with the credit, a cut plus suspension now leaves access unchanged
   while, by the red team's probe, the payer still saves about 4% of its base outlay.
3. `claim12_release_blocker_scope`: an owner decision to drop the dominated, gate-failing cf2 members from the CLAIM-12 scope, or
   keep the all-member scope and stay unsealed (no tolerance added).

Also flagged: the credit's fund cost is not sized (x_rec's p25 FA falls to 0.66-0.79 in the activating scenarios, below K3's
1.0, and no gate checks it). The six iter_007 deferrals that still apply are kept as priorities 7 and 9-13.
