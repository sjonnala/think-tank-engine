# iter_010 closure summary: elder_care_raas stays unsealed

Written 2026-12-20 on branch `duet/elder-care-iter-010` (from `main` 1549f61), for Satish's Duet brief "elder_care_raas
iter_010: full 64-seed sealed_strict closure". **iter_010 is unsealed.** `make validate-all DOMAIN=elder_care_raas ITER=010
STRICT=1` fails at C3 on one release blocker, CLAIM-47 (no feasible policy), so `make seal` was not run. Nothing was relaxed,
dropped or overridden: every gate (K1-K8, K3s, TRP, G12, G38) was applied as written on both seed sets, and there is no
`iter_010_AUDIT_NOTE.md`.

**v1 closure verdict: not met.** Condition (1) fails (no strict seal) and condition (2) fails (one critical and one high
red-team finding with a probe-backed gate break). **iter_011 trigger: not fired.** No deferred shock flips a hard gate or a
release blocker in the red team's probes, so the stopping rule does not call for an iter_011 on those grounds; the blocker below
already fails without any shock and needs a design change, which is the owner's decision.

## 1. Gate results

| Command | Result |
|---|---|
| `make validate-registry`, `pytest -q` on 1549f61 | PASS, 331 passed |
| `make next-iter DOMAIN=elder_care_raas FORCE=1` | iter_010 opened (iter_009 unsealed by design) |
| `make validate-c1-audited ITER=010` | PASS (iter_009 dataset carried byte-for-byte; Gate 1.5 notes 93-105, CH18, CH19) |
| `make validate-c2 ITER=010` | PASS (11 members T01-T11, 43 scenarios, run bound 7,603) |
| `make validate-c3 ITER=010` | **FAIL**: CLAIM-47 (release blocker) |
| `make validate-c4 ITER=010` | PASS (fresh-context red team, 8 findings, 9 next_iter_shocks) |
| `tests/test_sim_iter_010.py` | 9 passed |
| `make validate-all ITER=010 STRICT=1` | **FAIL** at C3 (CLAIM-47) |
| `make seal` / `make verify-seal STRICT=1` | not run (a gate fails) |

Simulation: **5,491 runs** (F.12 formula 3379 + 64 x 5 + 320 x 6, exact match; bound 7,603; cap 12,000) in **3,041 s (51 min)**
on 4 workers, seeds 101..164. The benchmark-first projection was 81.4 min (above the 75-min line), so the sweep paused; Satish
approved running the full plan with nothing dropped (17:38 UTC). `invariants_passed: true`; every [CODE] check passed, including
the iter_009 regression (T01 aggregates and T02 equal iter_009 to the printed digit) and bitwise reuse checks V1-V3.

## 2. Release blockers and the K3s / Feas result

| Gate | Result |
|---|---|
| **CLAIM-12** (no perverse mortality, strict float64) | **PASS** 11/11 members, 0 violations over 11 x 10 checks |
| **CLAIM-38** (no Goodhart on authorization) | **PASS** 11/11 in SC_AUTH_CUT and SC_AUTH_CUT95 |
| **CLAIM-47** (feasible policy exists) | **FAIL**: Feas(0.90) = 0/11 on set A and on set B |
| CLAIM-24 (earmark sizing) | PASS 4/4 (T02, T03 reproduce iter_009 P 1.3068 and 1.1515; T06 tau* 0.0221418 P 1.3024; T07 tau* 0.0235513 P 1.3217) |
| CLAIM-48 (credit restores access under an exogenous cut) | PASS 6/6 |
| CLAIM-49 / CLAIM-50 (payer response; reporting claims) | FAIL / FAIL |

Members failing each gate (set A / set B, of 11): K1 1/1, K1s 5/5, K3s 10/6, K4 5/5, K8 5/5, TRP 3/3; every other gate 0/0.

- **K4 is closed by F = 35.** T06 (F35_I1_cf7) 42/49 and 55/64, T07 (F35_I1_cf8) 45/49 and 58/64, against 42 and 54 needed. The
  F30 anchors still fail (T02 41/49, 51/64). K4 companions (decide nothing): on O1 T06 25/49, 33/64; in SC_SNS06 59/64.
- **The rate-gap credit closes K1s and K8** (T08-T11 pass both; the rg = 0 members T06, T07 fail them).
- **TRP**: the moe = 1 members hold TR_pay at 0.500 (T05, T09, T11 pass); moe = 0 members leave the full backfill on the fund
  (TR_pay 1.000: T04, T08, T10 fail). I01 closed the index-backfill channel: TR_idx = 0 in every cut option.
- **K3s is the blocker.** Every member in scope fails it on set A, binding in SC_AVOID_CUT30 (or SC_MCD_CUT for the F30 anchors).
  The closest member, **T09 (F35_I1_cf7, funded, MoE)**, fails only K3s: min p25 FA 0.701 (A), 0.751 (B), need 1.0.

## 3. Why K3s fails (the blocker)

In SC_AVOID_CUT30 (30% rate cut from t = 36, estate avoidance eps 0.9 and domicile exit 0.002 from t = 36), T09's general estate
levy loses most of its base: p25 FA_E 0.554. The ring-fence pays the rate gap almost in full (U 13.883 of RG 13.906 USD per
household-month), so the shortfall is in the general account, not the cut backfill. The surcharge cannot close it: Tier S put
every funded member at s_max = LEVY_CAP - tau* ([K3s-UNFUNDED], [SURCH-CAP]); T09's shadow curve peaks at Qsh 0.7233 (s 0.00253),
past the levy's revenue maximum at the joint cap tau + s <= 0.05/1.8. With F = 35 the earmark tau* (0.022-0.024) already uses
most of the cap, which leaves little surcharge room. Prefunding (reserve accumulation before the episode) was considered in the
design and not adopted in iter_010.

## 4. Red-team audit (04_redteam_audit.json, fresh context, target T09)

| # | Severity | Gate break (probe-backed) | Finding |
|---|---|---|---|
| 1 | critical | **yes: K3s / CLAIM-47** | Episode-correlated avoidance erodes the levy base; the surcharge is past its revenue peak |
| 2 | high | no | Payer BR at low lambda' is a 50% cut with suspension (access 0.6975); K1s/K8 are measured only at the 10% cut |
| 3 | high | **yes: TRP** | TRP holds by identity: at 90% clawback collection TR_pay 0.55 (fails); at 0% 1.00 |
| 4 | medium | no | K4 set A at exactly 42/42, zero slack (v2 backlog) |
| 5 | medium | no | Case-mix upcoding (deferred key) at 0.5 and 1.0: no gate flips (v2 backlog) |
| 6 | low | no | Vendor hold-up 1.5x (deferred key): no gate flips (v2 backlog) |
| 7 | medium | no | Need-based floor (deferred key): access 0.9426 while ADL-weighted unmet need falls only to 0.7699 (v2 backlog) |
| 8 | low | no | Credit additionality and bandit reward basis (deferred keys), not probed (v2 backlog) |

Red-team probes: 612 runs, zero [CODE] failures; the probe copy matched sim_iter_010 bitwise at default settings and reproduced
T09's K4, P(tau*), K1s, K8, TRP and K3s.

## 5. Every iter_009 shock key

INTEGRATED (8): `human_caregiver_wage_floor_usd_per_hour` (F = 35), `medicaid_index_supplement_cut_backfill_rule` (I01),
`medicaid_base_rate_cut_menu_floor` (menu to 0.5), `estate_avoidance_correlated_with_episode` (I06),
`rate_gap_contingent_liability_gate_scope` (K3s on I_idx = 1 or rg = 1), `rate_gap_credit_maintenance_of_effort` (payer-facing
0.50 clawback), `claim12_replacement_price_sensitivity` (zero-run diagnostic: 0 violations at p_r 18.544 and on the whole grid),
`initial_aide_supply_scale_sns` (K4 companions and Tier N).

DEFERRED (7): `rate_gap_shadow_index_cost_report_padding`, `access_gate_need_based_floor`, `care_fund_credit_ramp_in_months`,
`agency_bandit_reward_basis`, `agency_case_mix_upcoding_share`, `formal_hour_credit_additionality_rule`,
`raas_vendor_holdup_price_multiplier`. The red team probed upcoding and vendor hold-up on T09; neither flips a gate.

## 6. v1 closure evaluation (rule in `domains/elder_care_raas/README.md`)

1. `make verify-seal ... STRICT=1` passes: **no** (CLAIM-47 fails; not sealed).
2. Zero critical/high findings with a probe-backed break of a release blocker or hard gate on the recommended policy: **no**
   (Feas is empty, so there is no recommended policy; on the target T09, finding 1 breaks K3s / CLAIM-47 and finding 3 breaks TRP
   under partial clawback collection).

Result: **v1 closure not met; iter_010 is the latest unsealed diagnostic.** The iter_011 trigger in the rule (a deferred shock
flipping a gate) did not fire. A further iteration would be a design change aimed at K3s under episode-correlated avoidance (for
example an anti-avoidance look-back on the estate levy, prefunding, or a credit step-down during episodes, as the red team's
next_iter_shocks propose) plus a TRP check on partial clawback collection. Whether to run it is Satish's decision.

v2 backlog (medium/low): findings 4-8.
