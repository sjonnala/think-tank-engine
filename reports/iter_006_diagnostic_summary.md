# iter_006 diagnostic summary: why iter_006 is unsealed

Written 2026-12-14 on branch `duet/iter-006` (from `main` 2f8438e). `runs/iter_006/` is **unsealed**: `make seal ITER=006`
refuses with the two release-blocker failures below, and nothing was relaxed, dropped or overridden to get past them.
There is no `runs/iter_006_AUDIT_NOTE.md`, so no claim is acknowledged.

## 1. Gate results

| Command | Result |
|---|---|
| `make validate-c1 ITER=006` / `validate-c1-audited` | PASS |
| `make validate-c2 ITER=006` | PASS |
| `make validate-c3 ITER=006` (claim gates on; iter_006 is unsealed, so no audit-note override applies) | **FAIL** (exit 2): CLAIM-12 and CLAIM-38, both "Release blocker", FAIL |
| `make validate-c4 ITER=006` | PASS |
| `make test` / `pytest -q tests` | 108 passed |
| `make seal ITER=006` | **refused** (exit 2): same two errors |

Simulation: 10,710 runs (formula match), 3,488 s on 4 workers, `invariants_passed: true`, 0 failed [CODE] checks.

## 2. The infeasibility boundary

No member of the 15-policy set R6 passes every gate at any K1 threshold (0.85, 0.875, 0.90, 0.925). Decision: **NO FEASIBLE
POLICY**. Four gates are failed by every member, so no single fix opens the set:

| Gate | Members failing | Closest member and margin |
|---|---|---|
| G12 (CLAIM-12, no perverse mortality under SC_PANDEMIC) | 15/15, 91 violations | F30_I1_cf6: 3 of 10 seeds violate |
| G38 (CLAIM-38 J clause: J_ref(SC_AUTH_CUT) >= J_ref(SC_CENTRAL) in a strict majority of seeds) | 15/15, J clause met in 0/10 seeds for every member | none; median J_ref falls 0.11 to 0.16 under the cut |
| K1s (access >= 0.90 in SC_IDX_SUSPEND_CUT) | 15/15 | F30_I1_cf8: -0.0115 |
| K8 (agency-only access_sd0 >= 0.80 in SC_MCD_CUT, SC_MCD_CUT20 and SC_IDX_SUSPEND_CUT) | 15/15 | F30_I1_cf7: K8c -0.112 (K8a and K8b pass for I1 cf5 to cf8) |
| K4 (O1_alive coverage gain) | 14/15 | only F30_I1_cf8 passes |
| K1(0.90) | 6/15 | I1 cf4 to cf8 and I0 cf5 to cf8 pass |

The member with the fewest failing gates is F30_I1_cf8_sc1_k1 (4: K1s, K8, G12, G38). The CLAIM-38 K1 clause passes for 15/15
members; only its J clause fails.

**Why the two blockers cannot pass in this iteration.** Both failures come from the objective J, which iter_006 did not change
because the remedies were deferred by the iteration's scope: red-team iter_005 shock 3 (`medicaid_authorized_hours_multiplier`),
shock 4 (`objective_unmet_need_shadow_price_usd_per_hour`) and shock 12 (`objective_post_death_charge_rule`). Under the current J,
cutting authorized hours removes outlay that J counts as savings, and excess deaths remove future outlay and adverse events.
So the boundary is structural: no lever setting in this model can make a cut or a pandemic raise J. The spec (B.8) predicted this
outcome before the sweep.

## 3. K1 threshold sweep (shock 1)

| K1 threshold | Feasible set | Pareto frontier of feasible policies | Members passing K1 alone | K1-only shadow price lambda0 = J(best K1-passing member) - J(SQ) |
|---|---|---|---|---|
| 0.850 | empty | empty | 11/15 | 0.2725 (about USD 68/hh-month), via F30_I0_cf4 |
| 0.875 | empty | empty | 11/15 | 0.2725 (USD 68), via F30_I0_cf4 |
| 0.900 | empty | empty | 9/15 | 0.2906 (USD 73), via F30_I0_cf5 |
| 0.925 | empty | empty | 7/15 | 0.3557 (USD 89), via F30_I1_cf4 |

The full shadow price lambda_K1 (J with every gate vs every gate but K1) is undefined at every threshold, because the set is empty
even without K1. Marginal price per access point (mu0): 0 from 0.85 to 0.875, 0.0073 J (USD 1.81) from 0.875 to 0.90, and
0.0260 J (USD 6.51) from 0.90 to 0.925. iter_005 reported 0.4081 at 0.90, after relaxing K4 and K1s; that figure is not comparable.
The `pareto_frontier` in `03_sim_results.json` lists the all-member non-dominated set plus H1 and H2, each flagged as not feasible.

## 4. Earmark bisection at the K3 boundary (shock 2)

tau is now found by bisection on the tier-B p25 of realized FA (64 seeds) to the lower edge of the K3 band 1.0 <= p25 FA <= 1.5,
stopping at p25 FA <= 1.02 or a bracket ratio <= 1.02, at most 8 evaluations.

| Member | tau* | p25 FA at tau* | Evaluations | iter_005 grid |
|---|---|---|---|---|
| F30_I1_cf4_sc1 (H1) | 0.00770 | 1.0077 | 7 | p25 FA 0.906 at 0.01, 1.529 at 0.015 |
| F30_I1_cf5_sc1 | 0.00939 | 1.0032 | 7 | |
| F30_I0_cf8_sc1 (H2) | 0.01126 | 1.0106 | 4 | |

All 14 members with tau* > 0 land in the band (CLAIM-24 PASS). The H1 trace is not monotone (p25 FA 1.048 at tau 0.00803, 1.100
at 0.00781), so its K3 pass is a knife edge: a 1.4% lower tau fails.

## 5. Head-to-head: bisected F30_I1_cf4_sc1 (H1) vs x_rec F30_I0_cf8_sc1 (H2)

J is minimized. Paired on the same seeds.

| | H1 F30_I1_cf4 | H2 F30_I0_cf8 |
|---|---|---|
| J median / p90 (SC_CENTRAL, 49 seeds) | 1.1557 / 1.3397 | 1.2063 / 1.4225 |
| Paired J(H1) - J(H2) | -0.068, CI [-0.081, -0.055]; H1 lower in 90% of seeds | |
| O1 / O2 / O3 / O4 medians | 0.7816 / 258.66 / 0.8317 / 13.97 | 0.7788 / 276.97 / 0.8236 / 13.95 |
| K1 access (SC_CENTRAL) | 0.9279 | 0.9489 |
| access in SC_MCD_CUT / SC_MCD_CUT20 | 0.929 / 0.929 | 0.869 / 0.775 |
| access_sd0 in SC_MCD_CUT / SC_MCD_CUT20 | 0.789 / 0.789 | 0.614 / 0.296 |
| access_sd0 SC_CENTRAL | 0.7643 | 0.8058 |
| Credit outlay, USD/hh-month | 15.24 | 31.02 |
| Gates failed | K1s, K4, K8, G12, G38 | K1s, K4, K8, G12, G38 |

Across 25 scenarios, H1 has the lower median J in 24 and the paired CI excludes zero in 22. It loses in SC_MCD_CUT20
(+0.086, CI [0.005, 0.200]); SC_MCD_CUT (-0.013) and SC_MCD_CUT_SIG20 (-0.051) are ties (CI crosses 0). H1's index keeps
access flat under base-rate cuts, while H2's agency-only access_sd0 falls to 0.30 under the 20% cut. Both are worse
than SQ on J (SQ 0.80), and neither is in the top 25% of any scenario's ranking. The red team also notes that F30_I1_cf2 matches
or beats H1 on all four objective medians; H1 is on the reported frontier only as the head-to-head label.

## 6. Case-cost credit (shock 5, k = 1)

The effect is small. Against k = 0 twins in SC_CENTRAL, access_sd0 rises 0.0038 for H1 and 0 for M05 and H2. Credit outlay is
unchanged (ratio 1.0005). The reason, found by the modeler: iter_005's acceptance test already used the case-cost threshold
u*(1 + z_h), and k = 1 adds at most +-1.6 USD/h against roughly 40 USD/h of case cost. All results are conditional on the
unsourced case-cost spread A105 (sig_acc in [0, 0.20]); in SC_MCD_CUT_SIG20 H1's access_sd0 is 0.659.

## 7. Choices and ambiguities, reported rather than patched

1. **Shock numbering.** The user's "Shock #3" is entry 5 of `runs/iter_005/04_redteam_audit.json` next_iter_shocks. Entries 3, 4
   and 6 to 13 are listed in `shock_integration` as deferred and are not integrated. Entries 3, 4 and 12 are the CLAIM-38 and
   CLAIM-12 remedies.
2. **K3 boundary.** "Evaluated right at their K3 <= 1.5 boundary" was read as the lower edge of the band (p25 FA = 1.0, the
   smallest adequate tau). The 1.5 edge was not run.
3. **sd0 floor scope.** "Under M_rcut cuts" was read as all three cut scenarios (K8a/b/c). Under the red team's narrower reading
   (SC_MCD_CUT only), I1 cf5 to cf8 pass K8; the set is still empty because of K1s, G12 and G38.
4. **Credit cap.** The 8 USD/h maximum caps the base credit; the paid credit c_f(1 + z_h) reaches 9.55 USD/h for H2 (46% of its
   credited agency hours are paid above 8).
5. **Launch reserve** fixed at 0 (iter_005 showed Rm > 0 only delayed outlay). The red team flags launch insolvency without the
   backstop as a consequence.
6. **Implementer questions** (literal reading implemented, full text in `03_sim_results.json`):
   (a) agency profit includes the k-scaled credit, so k also changes agency choices, while spec B.12 says k changes only outlay;
   (b) "most seeds" = strict majority applied to CLAIM-38 only, other claims keep 75%;
   (c) claims with no exercising run for a member are FAIL, not N/A;
   (d) CLAIM-45(a) is tested on the signed decile gap, which makes a k = 1 improvement read as a failure; the absolute gap
   narrows (0.377 vs 0.383 for H1). This likely contradicts the claim's intent.

## 8. What would make iter_007 sealable

Integrate red-team shocks 1 to 3 of `runs/iter_006/04_redteam_audit.json` (unmet-need shadow price, post-death cohort charge,
the 0.95 authorization cut), which change J so cuts and deaths cannot lower it. Even then, K1s and K8c fail for every member by
0.01 to 0.13, so the index-suspension stress also needs a policy response (e.g. a reserve or a rate floor) before any member can
pass every gate.
