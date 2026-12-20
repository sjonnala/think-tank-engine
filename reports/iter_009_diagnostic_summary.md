# iter_009 diagnostic summary: why iter_009 is unsealed

Written 2026-12-20 on branch `duet/elder-care-iter-009` (from `main` e929905, the PR #6 merge commit), for the Duet brief
"elder_care_raas iter_009 (Post-Refactor Cartridge Run)". `domains/elder_care_raas/runs/iter_009/` is **unsealed**: `make seal
DOMAIN=elder_care_raas ITER=009` refuses with one release-blocker failure, CLAIM-47 (no feasible policy). Nothing was relaxed,
dropped or overridden: K1-K8, the new K3s gate, the K4 seed count with its 2-seed margin, G12 and G38 were applied as written on
both seed sets. There is no `iter_009_AUDIT_NOTE.md`.

## 1. Gate results

| Command | Result |
|---|---|
| `make validate-registry`, `pytest -q` on e929905 | PASS, 258 passed |
| `make next-iter DOMAIN=elder_care_raas FORCE=1` | iter_009 opened (iter_008 is unsealed by design) |
| `make validate-c1-audited ITER=009` | PASS (iter_008 world state carried; 2 new levers; Gate 1.5 notes 78-92, CH16, CH17; no demotions) |
| `make validate-c2 ITER=009` | PASS (29 members, run bound 10,989) |
| `make validate-c3 ITER=009` | **FAIL**: CLAIM-47 (release blocker) |
| `make validate-c4 ITER=009` | PASS (red-team audit, fresh context) |
| `make test` | 267 passed (9 new iter_009 tests) |
| `make seal ITER=009` | **refused**: CLAIM-47 |

Simulation: 9,853 runs (the E.13 formula, exact match), 3,830 s (64 min) on 4 workers, within 15,000 runs and 2 h. Benchmark
0.460 s/run (projection 96.9 min: above the 75-min Phase A pause line, below the 105-min benchmark stop, so the sweep continued; see
section 5); the runtime guard peaked at 78.3 min projected. `invariants_passed: true`; every [CODE] check passed, including the
iter_008 regression (SQ, M06 and M20 aggregates equal iter_008's to the printed digit; all 12 tau* evaluations reproduced iter_008's
P(tau*) exactly), the RG-REUSE9 runs V10-V13 (bitwise), the pair-cache writer rule (272 files, all SC_CENTRAL result runs) and the
frontier-fields rule (no 1e9, inf or NaN).

## 2. What changed (Satish's brief, by exact red-team key)

1. **claim12_release_blocker_scope**: R9 = R8 minus F30_I1_cf2 (M03) and F30_I0_cf2 (M10). CLAIM-12 kept strict (float64, zero
   tolerance, all 29 members). **CLAIM-12 PASS 29/29, 0 violations; CLAIM-38 PASS 29/29 in both cut scenarios.**
2. **rate_gap_credit_contingent_liability_sizing**: gate **K3s** (p25 FA >= 1.0 in each of 12 activating scenarios, both seed sets)
   and a contingency surcharge s (lever `rate_gap_contingency_surcharge_pct`, collected only while the credit pays, ring-fenced,
   tau + s <= 0.05) sized by `engine/solvers/bisection.interior_point`. Funded variants RV9 (M24-M31) all **pass K3s**
   (s* 0.0089-0.0195); the unfunded iter_008 anchors M17-M23 all fail it (worst p25 FA 0.60, M20 in a 30% cut).
3. **medicaid_payer_cut_depth_endogenous_to_backfill**: the payer is a follower solved by enumerating the 12-option menu
   {1.0, 0.9, 0.8, 0.7} x {none, 36, 60}, with exact break-even penalties (no sourced lambda); MoE lever
   `rate_gap_credit_maintenance_of_effort` caps the credit's cut part at 0.50 of the payer's per-hour saving.
4. **feasibility_seed_set_rule**: Feas needs every gate on A (49 calibrated / calibrated scenario seeds) and B (64 / all 16); K4 is a
   seed count needing ceil(0.80 n) + 2 (42/49, 54/64) with a `paired_ci` bootstrap reported.
5. **medicaid_base_rate_cut_depth_with_index_suspension**: 0.7 and 0.6 cuts with suspension at 36 (cut-depth cliff lines).
   `rate_gap_shadow_index_cost_report_padding` DEFERRED (either fix breaks iter_008 parity) but measured: RGpad/RG <= 0.031.
6. **iter_008 defects fixed**: frontier `K3_P_all_seeds`/`K3_interior_band` come from the base's accepted Tier B result (no 1e9);
   pair caches are written only by SC_CENTRAL result runs, checked in [CODE paired post-death].
`medicaid_rate_index_suspension_onset_step` is INTEGRATED through the onset-36 menu options. The other six iter_008 keys
(need-based access floor, credit ramp-in, bandit reward basis, case-mix upcoding, additionality, vendor hold-up) are DEFERRED in
`shock_integration`, with the padding key above (13 keys, each INTEGRATED or DEFERRED).

## 3. Why it is still unsealed: K4 on both seed sets

Feas(0.90) is empty because **K4 fails for all 29 members** (spec E.9(a) pre-registered this). K4 reads only SC_CENTRAL runs, which
no iter_009 lever changes, so the funded and MoE variants inherit their twins' counts:

| Member | A (need 42/49) | B (need 54/64) | Other failing gates |
|---|---|---|---|
| F30_I1_cf7 (M07) | 41/49 | 51/64 | K1s, K8 (rg 0) |
| F30_I1_cf6 (M06) | 40/49 | 50/64 | K1s, K8 (rg 0) |
| F30_I1_cf7_rg1_F (M26, s* 0.0105) | 41/49 | 51/64 | none besides K4 |
| F30_I1_cf6_rg1_F (M24, s* 0.0131) | 40/49 | 50/64 | K8 on B |

Members failing each gate (A / B, of 29): K1 5/7, K1s 16/16, K3s 7/5, K4 29/29, K8 18/21; K2, K3, K5-K7, G12, G38, CODE 0.
CLAIM-47 FAIL is the only seal blocker; CLAIM-12 and CLAIM-38 PASS.

## 4. What the new mechanisms showed (reporting claims, outside the seal)

- **CLAIM-48 PASS**: the credit (funded or not) never lowers access or agency-only access versus the twin under the exogenous cut.
- **CLAIM-49 FAIL (supports CH15)**: with the funded credit the payer's best response does not get milder, and at the BR the
  access/FA floors are not all met. 32/36 pairs sit at the 0.7 menu floor (menu-truncated; no evidence about deeper cuts).
- **CLAIM-50 FAIL**: clauses (i) and (ii) hold (MoE never deepens the payer's cut and makes it milder in at least one pair), but
  clause (iii) fails: at the MoE best response Medicaid access is more than 0.005 below the no-credit best response in some pairs
  (the red team: MoE meets its own 0.50 transfer ratio yet leaves the cut at 0.7, so households, not the payer, bear it).
- For I_idx = 1 members the index supplement (a fund item) backfills a base cut almost one for one at rg = 0 too (TR_idx 0.99), so
  the payer's cut costs it no access whatever rg and moe are. The red team ranks this channel first (section 6).
- Cut-depth cliff (suspension at 36): rg 0 twins fall below K1s and K8c already at 0.9; funded moe-0 variants hold to 0.7 and
  break at 0.6 (the 0.30*rbu cap binds); MoE variants break at 0.8-0.9.

## 5. Choices, deviations and defects, reported rather than patched

1. **FORCE=1** opened iter_009 on top of the unsealed iter_008 (the only way to start it), as in iter_008.
2. **Benchmark projection above 75 min**: the spec projected 71.6 min at iter_008's 0.34 s/run; this machine measured 0.460 s/run
   on the benchmark (96.9 min at the 10,989 bound). The brief's 75-min line governs the Phase A spec check (passed at 71.6) and the
   benchmark stop is 105 min, so the sweep ran; the actual sweep took 64 min and 9,853 runs.
3. **Analysis regenerated from the checkpoint**: after the sweep, three analysis-only fixes (RATE GAP lines for RV9 over every
   executed activating scenario with J_ref where SQ has no run; the top-25% rank rule floor(0.25 n) of S-H11; a runtime-guard
   correction for resumed processes) were committed and `03_sim_results.json` was rewritten from the sweep checkpoint with
   `--resume` (no model change; `code_ref` sim_iter_009.py@c706384). The [RUNS] line therefore shows the runs as served from the
   checkpoint and the guard projections of that process; the sweep's own guard peak was 78.3 min.
4. **test_paths.py**: the iter_009 world state records the canonical `domains/elder_care_raas/runs/iter_009/...` dataset path;
   `test_committed_world_states_keep_legacy_paths_and_bytes` now expects the legacy form for iter_001-008 only.
5. **Defect (diagnostic only, found by the red team)**: `dw_avoid` and `dw_exit` (sim_iter_009.py, the avoidance and exit
   deadweight diagnostics) use tau instead of the combined levy tau + s_t; revenue and the exit hazard use the combined levy, so only
   the `dw_phm` diagnostic understates the surcharge's cost. No gate or claim reads it. Left as is (fixing it needs a re-run).
6. Smoke-only edge (never reached in the full run): an RV9 member whose surcharge bisection stays at s = 0 would coincide with its
   RG1 sibling; the code dedupes such runs and counts them out of the formula.
7. **Tooling**: installed only what requirements.txt lists into `.venv` in the cloud workspace; nothing else.

## 6. What would make iter_010 sealable (red team, `04_redteam_audit.json`)

1. `human_caregiver_wage_floor_usd_per_hour` = 35: probe (tau held at tau*) puts F35_I1_cf8 at K4 44/49 and 58/64 and F35_I1_cf7 at
   42/49 and 55/64, but p25 FA over 64 seeds falls to about 0.81-0.84, so tau must be re-bisected and K1s, K8 and K3 re-checked.
2. `medicaid_index_supplement_cut_backfill_rule`: stop the index supplement from backfilling a base cut one for one (critical rent-
   seeking path; K3s currently certifies it as funded).
3. `medicaid_base_rate_cut_menu_floor` (0.6, 0.5 and hour cuts on the menu), 4. `estate_avoidance_correlated_with_episode`,
5. `rate_gap_contingent_liability_gate_scope`, 6. MoE as a billed cost share, 7. `claim12_replacement_price_sensitivity`,
8. `initial_aide_supply_scale_sns` stress on K4; the seven DEFERRED iter_008 keys stay open.
