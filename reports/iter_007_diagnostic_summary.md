# iter_007 diagnostic summary: why iter_007 is unsealed

Written 2026-12-14 on branch `duet/iter-007` (from `main` 8ce0e19). `runs/iter_007/` is **unsealed**: `make seal ITER=007`
refuses with the three release-blocker failures below. Nothing was relaxed, dropped or overridden to get past them: all K1
thresholds, K1s, K4, K8 and the claim gates were applied as written. There is no `runs/iter_007_AUDIT_NOTE.md`.

## 1. Gate results

| Command | Result |
|---|---|
| `make next-iter` | refused (iter_006 is unsealed by design); iter_007 was opened with `make next-iter FORCE=1` |
| `make validate-c1 ITER=007` / `validate-c1-audited` | PASS (world state carried from iter_006; auditor PASS, no demotions, counter-hypothesis CH14 added) |
| `make validate-c2 ITER=007` | PASS (16 policies, run bound 13,926) |
| `make validate-c3 ITER=007` | **FAIL** (exit non-zero): release blockers CLAIM-12, CLAIM-38 and CLAIM-47 FAIL |
| `make validate-c4 ITER=007` | PASS (red-team audit, fresh context) |
| `make test` / `pytest -q tests` | 118 passed (10 new iter_007 sim tests) |
| `make seal ITER=007` | **refused**: the same three errors |

Simulation: 7,654 runs (formula match: 6230 + 48x1 + 32x15 + 64x14), 2,671 s (44.5 min) on 4 workers, within the approved
15,000 runs and 2 h. `invariants_passed: true`; 0 failed [CODE] checks, including the new objective-accounting and credit-cap
checks and the bitwise SQ regression against iter_006. The benchmark-first rule stopped two sweep starts (0.429 and 0.445 s/run
projected 114 and 119 min, over the 105-min stop); the same unchanged code measured 0.32 to 0.45 s/run in 11 trials on this
machine, and the third start measured 0.390 s/run (104.0 min) and ran. The 115-min runtime guard stayed on and never came
close (projected 84 min at its last check).

## 2. What changed in iter_007

1. **Objective J** (red-team iter_006 priorities 1 and 2): unmet care hours are charged at the replacement shadow price
   `objective_unmet_need_shadow_price_usd_per_hour = 45.24` (so cut hours are no longer savings), and deaths carry forward
   `objective_post_death_charge_rule = matched_survivor_cohort_forward_mean` (98.9% of 7.2 million cohort deaths matched at the
   finest level; no fallback used).
2. **Authorization stress** (priority 3): `medicaid_authorized_hours_multiplier = 0.95` from step 60 (new scenario
   SC_AUTH_CUT95), alongside iter_006's 0.85 cut (SC_AUTH_CUT). CLAIM-38 must pass in both.
3. **The five sim_iter_006 ambiguities**: interior tau bisection to p25 FA = 1.25 (band check [1.15, 1.40]); tiered sd0 floors
   (K8a, K8b >= 0.80, K8c >= 0.75); a hard 8.00 USD/h cap on the paid credit; CLAIM-45(a) on the absolute disparity; E-RNG
   decoupling kept and a launch reserve Rm = 2 member (F30_I1_cf4_sc1_k1_rm2) added beside Rm = 0.

## 3. The infeasibility boundary

Decision at theta = 0.90 (and at 0.85, 0.875, 0.925): **NO FEASIBLE POLICY**. CLAIM-47 (feasible policy exists) fails.
Three gates are failed by every one of the 16 members, so no single fix opens the set:

| Gate | Members failing | Closest member and margin |
|---|---|---|
| G12 (CLAIM-12, no perverse mortality under SC_PANDEMIC) | 16/16, 83 violations of 160 checks | F30_I0_cf7: 3 of 10 seeds violate; SQ itself violates in 4/10 |
| K1s (access >= 0.90 in SC_IDX_SUSPEND_CUT) | 16/16 | F30_I1_cf8: -0.016; F30_I1_cf7: -0.019 |
| K8 (K8c: agency-only access_sd0 >= 0.75 in SC_IDX_SUSPEND_CUT) | 16/16 | F30_I1_cf7: K8c -0.079 (K8a and K8b pass for I1 cf4 to cf8) |
| K4 (O1_alive coverage gain) | 14/16 | F30_I1_cf6 and cf7 pass |
| G38 (CLAIM-38, both cut scenarios) | 10/16 | the K1 clause passes 16/16 in both; the J clause passes 9/16 in each |
| K1(0.90) | 6/16 | I1 cf4 to cf8 and I0 cf5 to cf8 pass |

Fewest failing gates: F30_I1_cf6 and F30_I1_cf7 (3 each: K1s, K8, G12).

**Why CLAIM-12 still fails after the J fix** (red-team root cause, reproduced by re-running seeds 106, 108 and 111 in memory):
the post-death charge is about right for the people who die (1.05 to 1.2 times their actual unmet hours). The failure comes
from the survivors. A pandemic durably shrinks the formal care workforce, public outlay falls 13 to 25% while survivors fall
only 5%, and the survivors' lost paid hours are replaced by family hours that O2 counts as free. Matched survivor cohorts come
from that post-shock world, so they inherit the lower outlay. On top of that, O2 is now about 1,300 USD/hh-month (the shadow
term) but J still divides its change by 50, so O2 noise swamps the other three objectives. The shadow price helps a little
(53 violations at p = 0 rise to 83 at 45.24, but the iter_006 objective gives 97); CLAIM-12 fails at every price tested.

**Why the CLAIM-38 J clause fails for 7 members per scenario:** with p = 45.24 equal to the agency base rate, a cut hour that
goes unmet is nearly O2-neutral (for H1 in SC_AUTH_CUT, public outlay -0.192 and shadow +0.192). The clause then rests on
about +0.008 of J, so pass or fail is close to a coin flip per member, and the failing sets differ between the 0.85 and 0.95
cuts. Under the iter_006 objective the J clause passes 0/16; the fix moved it to 9/16, not 16/16.

**Why K1s and K8c cannot pass:** they are tested in the rate cut plus index suspension. No R7 lever restores the agency
margin there; the 8 USD/h cap binds first (52% of F30_I1_cf8's credited hours sit at the cap).

## 4. Corrected J and O1 to O4 for the comparison set (SC_CENTRAL, 49 seeds, medians; J is minimized)

| Policy | J (p90) | O1 | O2 (O2_pub) | O3 | O4 | access | access_sd0 | Gates failed at 0.90 |
|---|---|---|---|---|---|---|---|---|
| Status quo F20_I0_cf0_sc0_k0 | 0.8000 (0.8000) | 0.8106 | 1310.27 (160.34) | 0.8511 | 15.31 | 0.7301 | 0.1658 | K1, K1s, K4, K8, G12 |
| F30_I1_cf4_sc1_k1, Rm = 0 (H1) | 0.8545 (1.0489) | 0.7787 | 1315.40 (258.95) | 0.8313 | 14.55 | 0.9311 | 0.7598 | K1s, K4, K8, G12 |
| F30_I1_cf4_sc1_k1, Rm = 2 | 0.7934 (1.0667) | 0.7796 | 1322.62 (262.58) | 0.8281 | 14.56 | 0.9247 | 0.7686 | K1s, K4, K8, G12, G38 |
| F30_I1_cf5_sc1_k1 | 0.8401 (1.0497) | 0.7744 | 1304.25 (269.49) | 0.8278 | 14.84 | 0.9345 | 0.7899 | K1s, K4, K8, G12 |
| x_rec F30_I0_cf8_sc1_k1 (H2) | 0.8716 (1.0489) | 0.7783 | 1335.80 (280.16) | 0.8300 | 14.69 | 0.9343 | 0.7851 | K1s, K4, K8, G12, G38 |

Paired medians against SQ with 90% CI: H1 +0.0545 [-0.019, 0.083]; Rm = 2 -0.0066 [-0.039, 0.082]; cf5 +0.0401 [-0.053, 0.080];
x_rec +0.0716 [0.002, 0.137] (the only one significantly worse than SQ). H1 vs x_rec: -0.0532 [-0.071, -0.043], so H1 still
beats x_rec, as in iter_006 (-0.068). Under the corrected J no comparison member is significantly better than SQ in
SC_CENTRAL; H1's advantage is access (0.93 vs 0.73 for SQ), which J weighs less than the outlay it costs.

## 5. Interior tau bisection

Every bisected member (14 of 14) landed inside the interior band [1.15, 1.40] on its first evaluation, so n_eval = 1 for all
(CLAIM-24 PASS). H1: tau* 0.00993, p25 FA 1.2552 (bootstrap 90% CI [1.096, 1.446]; all 64 seeds 1.278), K3 margin 0.245, no
[FA-NONMONOTONE] flag. In iter_006 H1 sat at 1.0077, 1.4% from the edge. cf5: tau* 0.01108, p25 FA 1.326. x_rec: tau* 0.01372,
p25 FA 1.273. Lowest in band: F30_I1_cf8 at 1.152. The Rm = 2 member reuses H1's tau and has p25 FA 1.400 (K3 PASS, margin 0.10).

## 6. Launch reserve: Rm = 0 vs Rm = 2 (SC_NO_BACKSTOP, 10 seeds)

Rm = 2 sets Res = 114,236 USD (2 x mean monthly fund outlay of H1). It lifts the median minimum pro-rating over months 24 to
60 from 0 to 1 and cuts the months with pr < 1, but min pr_t is still 0 in 5 of 10 seeds, so CLAIM-44 fails (it needed > 0 in
a majority). The reserve is sized on mean outlay while the shortfall comes in the launch months. It also costs J: paired
J(Rm = 2) - J(Rm = 0) is +0.082 [0.031, 0.115] in SC_NO_BACKSTOP and +0.017 [-0.012, 0.046] in SC_CENTRAL. Access is nearly the
same (0.843 vs 0.841 in months 24 to 59).

## 7. Credit cap and CLAIM-45/46

No run paid more than 8.00 USD/h (iter_006's x_rec reached 9.552). The cap binds for cf7 and cf8 (x_rec: 49% of credited hours
at the cap). CLAIM-45 PASS: with the absolute disparity, the credit narrows the gap for all three pairs (H1 0.365 vs twin 0.380).
CLAIM-46 PASS: credit outlay ratios 0.99 to 1.00.

## 8. Choices and ambiguities, reported rather than patched

1. **FORCE=1** to open iter_007 on top of the unsealed iter_006 (the only way to start it).
2. **Benchmark restarts**: two starts stopped at the benchmark rule; the third passed at 104.0 min (section 1). Machine
   load, not code, explains the spread; the 2-hour cap was never at risk.
3. **Post-death charge called "conservative"** (spec A127): the red team's probes contradict it for survivors (section 3).
4. **Text error**: the [IMPL] [F01] line in `03_sim_results.json` writes the unmet-need formula as after the authorization
   multiplier; the code computes it before, as spec C.3 requires. Only the text is wrong; the results are not affected.
5. **G12 is a release gate no lever can move** in this model: SQ fails it too.
6. **Implementer questions** (literal reading implemented; full text in `03_sim_results.json`): break-even tolerance; the C24
   month-23 row; CLAIM-45 absolute gap; iter_006 regression aggregates; [CODE] checks per member; [INVALID-INVARIANTS] means
   CLAIM-47 FAIL.

## 9. What would make iter_008 sealable (red team's top three)

1. `objective_o2_normalization = "ratio_to_sq"`: score O2 as a ratio to SQ, like O1, O3 and O4, so it stops swamping J. A rough
   re-score drops CLAIM-12 violations from 83 to about 13.
2. `objective_informal_replacement_opportunity_cost_usd_per_hour = 23.18`: charge the paid-to-family care shift behind both
   CLAIM-12 and CLAIM-38.
3. `suspension_contingent_rate_gap_credit` (new lever): pay the rate gap while the index is suspended or rates are cut, so K1s
   and K8c can be met; otherwise the project owner could restate K1s and K8c as reported stress claims rather than gates.

The three shocks deferred from iter_006 are kept as red-team priorities 7 to 9.
