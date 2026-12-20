# urban_idle_asset_sharing iter_003: unsealed diagnostic

**Status:** unsealed. `make validate-all DOMAIN=urban_idle_asset_sharing ITER=003 STRICT=1` passes C1 and C2 and fails C3. C4 passes on its own.

C3 fails on two Release blockers:

- **CLAIM-1, `K_withhold`:** a parcel gains by withholding capacity, by up to 0.21 USD/day in 6 of 7,330 coalition games.
- **CLAIM-2, `K_core` at the registered-parcel level:** the payout is in the parcel core in a mean of 0.633 of feeder games. The minimum over seeds is 0.314, below the 0.95 threshold.

CLAIM-3 passes. No claim was weakened, `release_blockers.yaml` is unchanged, and there is no audit note. iter_002 stays the last sealed iteration (`sealed_strict`).

All data are seeded synthetic stand-ins. Nothing here is evidence about Seattle. Verify before reuse.

## What changed (spec `02_mechanism_spec.yaml`, D1 to D9)

| Change | iter_002 finding it answers |
|---|---|
| D1: registered parcels are the contracting units. The payout is marginal-proportional: x_i = m_i v(N) / sum m, with m_i = v(N) - v(N - i). The pure-dual Owen anchoring (theta) is removed. | Parcel core 0.557 with pure Owen payouts in 52% of games. Within-class withholding. |
| D2: ex-post metered settlement with `metered_payout_holdback_share` = 0.25, released after 3 months. A liability account starts at R_0 = tau* x the planned retained exposure. tau* is bisected on 256 calibration paths that include obstruction-aware CV draws and the installer-cluster shock. | `SC_CV_OBSTRUCTION` insolvency was 0.931. |
| D3: the pool retains losses up to the deductible. A city-backed excess-of-loss layer covers installer-cluster losses above it, booked in J. `installer_feeder_share_cap` = 0.35. | `SC_LIABILITY_TAIL` insolvency was 0.776. The nonprofit-host channel had been deferred. |
| D4: charge-source metering. The peak credit is booked in J as a ratepayer transfer. | Grid-charging arbitrage. The peak credit did not show up in J. |
| D5: the renter credit is paid in arrears and kept out of the reserve base. | Mid-year credit suspension. |
| D6: tenant sub-meters, with a per-household cap as fallback. | Renter-meter load inflation. |
| D7 and D8: J now prices insolvency at its social cost (unmet obligations + host residual + member-exit disruption). Target selection is lexicographic: solvency first, then minimum J. | J used `shortfall / 365`. Selection was by J alone. |

All six iter_002 `next_iter_shocks` are integrated by exact key (`shock_integration` in the spec):
`parcel_subcoalition_defection_share`, `cv_roof_obstruction_false_positive_share`, `liability_vendor_cluster_claim_correlation`, `battery_grid_charging_share`, `renter_credit_appropriation_share` and `renter_meter_load_inflation_multiplier`.

## Results (64 seeds x 9 policies, 121 feeders, 12 months)

**Run:** 10.5 min wall time on 4 workers. 3,392 runs. 9 of 9 policies pass the solvency arms.

**Target:** `P3_pk0.5_rc0.05_rt0.05_hb0.25_ic0.35`.

**Central arm:**

- J: 1316.9 USD/feeder-day.
- 90% paired CI of J minus the status quo: [-318.4, -139.0].
- Net social surplus: 40.7 USD/feeder-day.
- Renter exclusion: 0.877.
- tau*: 1.37 x the retained exposure.
- Opening escrow: 0.35 of planned annual gain (median).

### CLAIM-1: FAIL (K_withhold)

- `K_eff`, `K_sym`, `K_dummy` and `K_ir` pass.
- `K_sybil` passes exactly. Each of the 8 parcels was split 3 ways in turn. The largest owner gain was 2.8e-13 USD/day, and no game gained more than 1e-6.
- `K_withhold` fails: up to 0.21 USD/day in 6 of 7,330 games.
  - Root cause: the marginal of the withholding parcel falls, but so do its complements' marginals. That shrinks sum m faster than v(N), so the scale factor v(N) / sum m rises.
  - The spec's split-proofness proof is sound. The withholding argument covered only m_i, not the normaliser. The red team confirmed this.

### CLAIM-2: FAIL (parcel K_core)

- `K_enclave` passes: 0 profitable renter-free enclaves out of 7,330.
- `K_waiver` passes.
- `K_core` at the parcel level fails:
  - Mean 0.633, minimum over seeds 0.314. Largest parcel excess 27.57 USD/day.
  - The parcel core is never empty: the least-core value is above 1e-7 in a share of 0.0000 of games.
  - The class-pool aggregate is in the class core in 0.9999 of games.
- The blocking coalitions are small roof + battery + renter triples that the uniform scale-down underpays.

### CLAIM-3: PASS

Median insolvency of the feeder liability account (p90 in brackets), against a target of 0.05:

| Arm | Median (p90) |
|---|---|
| `SC_CV_LOWER` | 0.000 (0.000) |
| `SC_CV_OBSTRUCTION` | 0.000 (0.000) |
| `SC_LIABILITY_TAIL` | 0.043 (0.061) |
| `SC_CREDIT_SUSPENSION` | 0.000 (0.006) |

- J_paired, 90% CI upper bounds: central -139.0, CV lower bound -140.7.
- The p90 in `SC_LIABILITY_TAIL` (0.061) is above 0.05. It is a diagnostic, not part of the gate.

### Why the gates conflict

The `[DESIGN-CHECK]` arm ran the brief's suggested rule on 2 seeds: the L2 projection of parcel Shapley onto the parcel core.

- It puts every game in the parcel core (share 1.000).
- But it pays a 3-way split up to 7.19 USD/day, in 202 of 234 games.
- And it pays withholding up to 6.99 USD/day, in 13 games.

Prototypes on seed 1001 found the same conflict. They projected the class-pool split and the marginal rule itself onto the parcel core: split and withholding gains remained.

The parcel core is often thin, and pays scarce resources at near-competitive prices. That is what makes splitting and withholding profitable under any rule tried. No rule tried passes parcel `K_core`, `K_sybil` and `K_withhold` together. iter_003 keeps `K_sybil` exact and reports the core honestly.

## Stress arms (target policy, medians)

- **`SC_PARCEL_DEFECTION`:** 43 feeders have a blocking parcel sub-coalition. Only 2 still gain after forfeiting the unreleased holdback, and 1 defects. Insolvency 0.000.
- **`SC_GRID_CHARGING`:** 473.7 grid-charged kWh/feeder-day are attempted. Credit leakage is 22.35 USD/feeder-day without metering and 0 with charge-source metering. J is 1338.5 without metering and 1316.9 with it. The peak-credit transfer in J is 6.39 USD/feeder-day.
- **`SC_CREDIT_SUSPENSION`:** members' payouts fall by 12.91 USD/feeder-day, ex post. The reserve is not drawn (insolvency 0.000).
- **`SC_METER_INFLATION`:** leakage is 5.94 USD/feeder-day unmitigated and under the household cap (the cap never binds), and 0 with sub-meters.
- **`SC_LIABILITY_TAIL`:** the excess-of-loss layer costs the city 19.20 USD/feeder-day. In the unhedged counterfactual, hosts carry 7,400 USD/feeder and lot hosts would withdraw on 0.444 of coalition feeders.
- **`SC_HOSTING_FLOOR` (announced):** 918.1 kWh/feeder-day delivered, 33.8 curtailed, 9.1 exported. Gain over standalone is 109.41 USD/feeder-day.
- **`SC_LANDLORD_CONSENT`:** renter exclusion 0.882, insolvency 0.000.

## Red team (fresh context, `04_redteam_audit.json`)

There are 11 vulnerabilities, 2 of them critical:

1. **Same-class merge or cartel (critical):** one owner of both parcels of a class gains from merging. A same-class pair also gains by withholding jointly. The current audits test only one parcel at a time.
2. **Installer cap (critical):** reserve solvency assumes the 35% cap holds. In the red team's probes, at a 60 to 100% single-installer share either insolvency approaches 1.0 or the city's layer cost rises to about 118 USD/feeder-day.

The rest:

- No premium is charged for the excess-of-loss layer, and it is left out of central J.
- Nobody is named to fund the opening escrow, and the holdback's cost to members is unpriced.
- About 70% of the renter credit is inframarginal, and renters receive only 6 to 19% of it.
- The peak credit is booked against a degraded baseline.
- The solvency gate passes all 9 policies, so the lexicographic step does not discriminate. The p90 is above target.
- Metering leakage is hard-coded to 0, and the household cap never binds.
- Winter-month IR exits and free-riding after enrolment are not simulated.

There are 12 `next_iter_shocks`:

`common_owner_parcel_merge_share`, `same_class_joint_withholding_factor`, `liability_vendor_cluster_claim_correlation`, `city_xol_premium_loading`, `member_liquidity_discount_rate_annual`, `metered_payout_holdback_share`, `lot_host_operational_soc_reserve_multiplier`, `annual_renewal_parcel_defection_share`, `winter_monthly_ir_exit_share`, `renter_credit_tenant_onbill_share`, `peak_credit_counterfactual_baseline`, `tenant_submeter_coverage_share`.

## What would unblock iter_004

- **Owner decision:** whether `CLAIM-2.K_core` at the parcel level and the `K_sybil` / `K_withhold` incentive clauses can be required together in this game. The design check says they conflict under every rule tried.
- **Possible routes:**
  - A payout rule that is provably monotone in own capacity, for example a fixed per-unit price schedule set ex ante, plus a parcel-core repair funded by the holdback covenant.
  - A binding multi-year pool covenant with K_core measured on the covenant game, reporting the bare parcel core alongside it.
- **Either way:** add joint (same-class) withholding and merge audits.

## Reproduce

```
python domains/urban_idle_asset_sharing/pipelines/ingest/ingest_iter_003.py
python domains/urban_idle_asset_sharing/pipelines/sim/sim_iter_003.py --workers 4
make validate-all DOMAIN=urban_idle_asset_sharing ITER=003 STRICT=1
```

Code: `pipelines/sim/sim_iter_003.py` and `pipelines/sim/core_projection.py` (exact Goldfarb-Idnani L2 core projection, used by the design check). Tests: `tests/test_urban_idle_assets_iter_003.py`. The domain README was not updated: the brief limited edits to new iter_003 files.
