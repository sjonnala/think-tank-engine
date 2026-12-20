# urban_idle_asset_sharing iter_004: unsealed diagnostic

**Status:** unsealed. `make validate-all DOMAIN=urban_idle_asset_sharing ITER=004 STRICT=1` passes C1, C2 and C4 and fails C3. Two Release blockers fail on the target policy:

- **CLAIM-1, `K_sybil`:** an owner who re-registers a parcel's supply and load (PV, battery, load) on separate verified meters gains up to 27.9 USD/day, in 1,843 of 7,153 coalition games. Proportional 3-way splits gain nothing (max 1.1e-13). Every other CLAIM-1 clause passes, including the new `K_merge` and pairwise `K_withhold`.
- **CLAIM-2, `K_core` over all registered parcels:** the payout is in the parcel core in a mean of 0.767 of feeder games. The worst seed is 0.430, against 0.95 in every seed. `K_enclave` also fails: 117 of 7,744 renter-free enclaves are profitable (max excess 15.8 USD/day).

CLAIM-3 passes. No clause was weakened. `release_blockers.yaml` is unchanged and there is no audit note. iter_002 stays the last sealed iteration (`sealed_strict`).

All data are seeded synthetic stand-ins. Nothing here is evidence about Seattle. Verify before reuse.

## What changed (spec `02_mechanism_spec.yaml`, D1 to D10)

| Change | iter_003 finding it answers |
|---|---|
| D1: Owen / Aumann-Shapley dual-price allocation. Each parcel is paid its resources at the analytic LP dual prices of the grand coalition, plus its standalone credit a_i, minus the XoL premium per battery kWh and a gain-share of the flat fee: x_i = y . r_i + a_i - rho b_i - phi_i F. | The iter_003 normaliser v(N)/sum m moved with each parcel's own report (K_withhold) and underpaid complementary triples (K_core). |
| D2: verified binary enrollment (whole meter or opt out to v({i})), myopic opt-out with re-entry. | Partial capacity reports. |
| D3: VCG marginal-damage settlement. Any set of under-delivering parcels pays Delta = V(expected) - V(metered); compliant members are held whole. | Unilateral and same-class joint withholding. |
| D4: monthly seasonal smoothing from a float of 1.5 x the largest calibrated advance. | Winter-month IR exits. |
| D5 and D6: an XoL premium (loading 1.0) charged per battery kWh, an uncapped installer-concentration draw up to 1.0 in the 256 tau* calibration paths, a refundable member bond R_0 = tau* x X_f, and a 15%/yr liquidity cost on the bond, float and holdback in the IR rule and in J. | Installer cap assumed to bind; unpriced XoL; unfunded R_0. |
| D7 to D9: tenant on-bill renter credit, a peak credit against a fixed no-tariff baseline capped at the avoided upgrade cost, interval PV-charge matching with residual misattribution, 30% tenant sub-meters with a binding household cap, meter capex in J. | Inframarginal renter credit, degraded peak baseline, hard-coded zero leakage. |
| D10: solvent at median and p90 in four arms, then Pareto, then minimum J; ties on the paired CI go to the lowest public and ratepayer transfer. | Solvency gate did not discriminate. |

All 12 iter_003 `next_iter_shocks` are integrated by exact key (`shock_integration` in the spec), with 24 monthly steps.

Agent 3 amended the spec twice after red-team passes, both written into the spec's `model_type`:

1. After the first red team: the premium became a per-kWh charge, re-entry was added, and CLAIM-2 is measured over all registered parcels (opted-out ones at their standalone value). The first run had measured `K_core` and `K_enclave` over enrolled parcels only, which made its CLAIM-2 PASS dishonest.
2. After the second red team: `K_sybil` also tests resource-mix splits. The payout rule did not change.

## Results (64 seeds x 15 policies, 121 feeders, 24 months)

**Run:** 22.1 min wall time on 4 workers (policy sweep 15.0 min). 64 seeds x 15 policies x 6 arms plus the status quo, then 10 stress arms and the claim audits on the target. tau* uses 256 calibration paths x 24 months per policy and seed.

**Selection:** 12 of 15 policies stay solvent at median and p90 in every solvency arm.

**Target:** `P4_pk0.5_rc0_ob1_hb0.1_rt0.05_xl1` (peak weight 0.5, no renter credit, holdback 0.1). Two policies tie on the paired CI; the lower public transfer wins.

**Central arm (medians):**

- J: 1445.5 USD/feeder-day. 90% paired CI of J minus the status quo: [-164.3, -28.5].
- Net social surplus: 20.3 USD/feeder-day. Renter exclusion: 0.969.
- Battery hosts enrolled: 0.24 of registered lots. With the XoL loading at 0 it would be 0.92 (`SC_XOL_UNLOADED`, a sensitivity).
- tau*: 1.905 x the planned retained exposure at q = 1.0. All 64 seeds feasible.
- In J: XoL premium 2.44, meter capex 3.36, capital carrying cost 3.71, peak credit 12.92 USD/feeder-day. Bond refunded at maturity: 4,862 USD/feeder.

### CLAIM-1: FAIL (`K_sybil`)

| Clause | Result |
|---|---|
| `K_eff` | PASS, max error 2.3e-13 |
| `K_sym`, `K_dummy` | PASS, exactly 0 |
| `K_ir` (class, parcel, liquidity-adjusted at 15%/yr) | PASS, 0 violations |
| `K_sybil`, proportional 3-way splits | max gain 1.1e-13 USD/day |
| `K_sybil`, resource-mix splits | **max gain 27.9 USD/day in 1,843 games (FAIL)** |
| `K_merge` (same-class pairs, W1+P1 common owner) | PASS, max 2.3e-13 over 26,594 pair-games |
| `K_withhold` (unilateral, a from 0.5 to 0.99) | PASS, max gain 0 |
| `K_withhold_pair` (same-class pairs) | PASS, max gain 0 over 23,467 pair-games |

Why `K_sybil` fails: y . r_i is linear, but the standalone credit a_i depends on the parcel's own standalone flows. A PV-only meter exports everything it would have self-consumed, so a_i rises. In the red team's probe the gain was largest where the reverse-flow peak credit is positive (seed 1002: 81 of 115 roof games). A premise-level baseline would remove it (v2 backlog).

### CLAIM-2: FAIL (`K_core`, `K_enclave`)

- `K_core` over all registered parcels, opted-out ones at standalone (12,837 opted-out parcel-seeds): mean 0.767, worst seed 0.430, max excess 90.6 USD/day.
- `K_enclave`: 117 of 7,744 profitable renter-free enclaves, max excess 15.8 USD/day.
- `K_waiver`: 0 of 7,744. It passes only because the target pays no renter credit.
- The re-entry dynamics stop at a fixed point except on 2,451 feeder-seeds, where a refused opted-out parcel still has a positive shadow gain.
- Diagnostics: 1,804 blocking sub-coalitions at the month-13 renewal; ex-post core on the realized year-1 game mean 0.702, min 0.355.

Why: lot batteries are substitutes. When the second battery enrolls, the battery dual price y_B collapses, so it cannot pay the XoL premium and exits. A coalition that recruits that opted-out battery then blocks. No allocation tried in iter_003 or iter_004 keeps the parcel core at 0.95 together with split and merge proofness.

### CLAIM-3: PASS

Feeder liability-account insolvency, median (p90), target 0.05:

| Arm | Median (p90) |
|---|---|
| `SC_CV_LOWER` | 0.000 (0.000) |
| `SC_CV_OBSTRUCTION` | 0.000 (0.000) |
| `SC_LIABILITY_TAIL` (cluster correlation 1.0 from step 4) | 0.024 (0.0496) |
| `SC_CREDIT_SUSPENSION` | 0.000 (0.000) |

J_paired 90% CI upper bounds: central -28.5, CV lower bound -29.0. The tail p90 sits just under the target.

## Stress arms (target, medians)

- **`SC_JOINT_WITHHOLD`, `SC_LOT_SOC_RESERVE`:** deviators never gain and compliant members never change. Deviators' debt beyond their escrow is reported, not charged (median 629 and 484 USD/feeder).
- **`SC_RENEWAL_DEFECTION`:** 1,804 blocking sub-coalitions at renewal over all seeds; insolvency 0.000.
- **`SC_WINTER_EXIT`:** with smoothing, 0 compliant parcel-months below standalone. Without it, 1,757 winter parcel-months per seed would exit.
- **`SC_GRID_CHARGING`:** leakage 1.63 USD/feeder-day un-metered, 0.09 with interval matching and residual misattribution.
- **`SC_PARCEL_MERGE`:** same-class merges change payouts by at most 2.3e-13.
- **`SC_METER_INFLATION`, `SC_LANDLORD_CONSENT`, `SC_HOSTING_FLOOR`:** no leakage at the target (no renter credit); renter exclusion 0.968; hosting-floor gain 72.4 USD/feeder-day.

## Red team (second fresh-context pass, `04_redteam_audit.json`)

C4 passes. 1 critical, 4 high, 3 medium, 1 low.

1. **Critical, resource-mix sybil:** confirmed above. It turns the earlier CLAIM-1 PASS into a FAIL.
2. **High, lot hosts have no outside option:** v({P}) is 0, so `K_ir` and the private-use part of `K_withhold` are measured against nothing. Against own-load grid arbitrage, 50 of 494 lot-host games on 8 seeds are paid less. This is contested, not a counted failure: the spec defines standalone without grid charging.
3. **High, peak credit buys little:** on 4 of 6 seeds served kWh does not change with the tariff off; on seed 1002 it pays 53.5 USD/feeder-day for 0.32 kWh less overload. No CLAIM verdict changes.
4. **High, XoL under-collected:** 0.34 to 3.50 USD/feeder-day of expected city payout is not charged, and is missing from central J.
5. **High, the tail shock raises severity only:** tripling claim frequency from step 4 gives insolvency median 0.076, p90 0.107. `K_solvent` passes as specified but is fragile.

Medium and low: deviator debt beyond escrow is uncharged; the VCG baseline has zero error; realized IR is not re-checked at renewal; `K_waiver` and the renter-credit arms are vacuous at a zero-credit target.

New `next_iter_shocks`: `generation_load_meter_split_share`, `same_class_parcel_resource_mix_dispersion`, `lot_host_private_soc_value_usd_per_kwh_day`, `peak_credit_no_tariff_dispatch_baseline`, `peak_coincidence_penalty_weight`, `xol_premium_feeder_cluster_component_share`, `liability_cluster_claim_frequency_multiplier`, `vcg_availability_baseline_error_sd`, `vcg_uncovered_shortfall_charged_to_account_share`, `realized_ir_renewal_exit_share`.

## What it means

iter_003 and iter_004 used two different rules and both fail parcel `K_core` while keeping the incentive clauses. In iter_004 the cause is structural (substitute batteries plus a per-kWh premium), not a tuning gap. By the v1 maturity stopping rule in the domain README, iter_002 remains the v1 release and the conflict goes to the v2 backlog as an owner decision.

## Reproduce

```
python domains/urban_idle_asset_sharing/pipelines/ingest/ingest_iter_004.py
python domains/urban_idle_asset_sharing/pipelines/sim/sim_iter_004.py --workers 4
make validate-all DOMAIN=urban_idle_asset_sharing ITER=004 STRICT=1
```

Code: `pipelines/sim/dual_price_game.py` (game, analytic LP dual, Owen payouts, opt-out with re-entry) and `pipelines/sim/sim_iter_004.py` (settlement, liability, stress arms, audits, selection). Tests: `tests/test_urban_idle_assets_iter_004.py`.
