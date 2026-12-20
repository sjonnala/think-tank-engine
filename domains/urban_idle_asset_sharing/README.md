# Urban Idle-Asset Sharing cartridge (`urban_idle_asset_sharing`, archetype `shapley`)

Seattle feeder-hex cooperative coalitions that share idle urban assets: commercial flat-roof PV, retail and
cold-storage daytime load, church / school parking-lot community batteries with EV canopies, and renter
multi-family evening load. It is the first cartridge that runs the whole engine stack end to end:
`engine.geo.h3_grid_builder` (H3 res-8 GeoParquet, 715 hexes grouped into 121 res-7 feeder sections),
`engine.vision.asset_extractor` (mock-calibrated SAM 3 inventories with cartridge-specific profiles, no
weights), `engine.mechanisms.ShapleyAllocation`, `engine.solvers.bisect`, `paired_ci` and `pareto_frontier`.

All data are seeded synthetic stand-ins; hard-invariant ranges were not fetched from their documents in
this run. Verify before reuse. Nothing here is evidence about Seattle.

| iter | mechanism | gates | outcome |
|---|---|---|---|
| iter_001 | parcel-level Shapley, per-member fee, per-parcel threshold waiver, point-estimate planning | C1, C2, C4 pass; C3 fails | unsealed diagnostic: CLAIM-1, CLAIM-2, CLAIM-3 fail (see reports/urban_idle_asset_sharing_diagnostic.md) |
| iter_002 | class pools, class Shapley anchored to the Owen core allocation, flat fee, per-kWh renter credit, lower-CI planning with a Wilson-margin tau* | all strict gates pass | **sealed (strict); the v1 release** |
| iter_003 | registered-parcel contracting, marginal-proportional payout, ex-post metered settlement with holdback, city excess-of-loss layer, charge-source metering, 12 months | C1, C2, C4 pass; C3 fails | unsealed diagnostic: CLAIM-1 `K_withhold` (0.21 USD/day in 6 of 7,330 games) and CLAIM-2 parcel `K_core` (worst seed 0.314) fail; CLAIM-3 passes (reports/urban_idle_asset_sharing_iter_003.md) |
| iter_004 | Owen / Aumann-Shapley dual-price parcel allocation, verified binary enrollment with opt-out and re-entry, VCG marginal-damage settlement, seasonal smoothing, priced XoL per battery kWh, uncapped installer draw, refundable bond R_0, tenant on-bill credit, 24 months | C1, C2, C4 pass; C3 fails | unsealed diagnostic: CLAIM-1 `K_sybil` (resource-mix splits) and CLAIM-2 `K_core` over all registered parcels (mean 0.767, worst seed 0.430) and `K_enclave` fail; `K_merge`, unilateral and pairwise `K_withhold` and CLAIM-3 pass (reports/urban_idle_asset_sharing_iter_004.md) |

Code: `pipelines/ingest/ingest_iter_00N.py`, `pipelines/sim/coalition_game.py` (shared game, iter_001 and iter_002
rules), `pipelines/sim/sim_iter_00N.py`, `pipelines/sim/core_projection.py` (iter_003 design check) and
`pipelines/sim/dual_price_game.py` (iter_004 analytic LP dual and Owen payouts). Reproduce iter_002:
`python domains/urban_idle_asset_sharing/pipelines/sim/sim_iter_002.py --workers 4` (about 5 minutes on 4 cores);
iter_003 about 11 minutes, iter_004 about 23. Tests: `tests/test_cartridge_urban_idle_assets.py` and
`tests/test_urban_idle_assets_iter_00N.py`.

## v1 maturity stopping rule

v1 of this cartridge closes when either holds:

1. an iteration seals strict with every CLAIM-1, CLAIM-2 and CLAIM-3 clause passing honestly, with no change to
   `release_blockers.yaml`; or
2. two consecutive iterations, under different mechanisms, fail the same Release blocker for a structural reason
   that a design check or a fresh red team reproduces, while every failure is reported honestly.

Under rule 2 the last sealed iteration is the v1 release and the conflicting clause goes to the v2 backlog as an
owner decision. iter_003 and iter_004 meet rule 2 for CLAIM-2 parcel `K_core` (parcel core at 0.95 in every seed
together with split, merge and withholding proofness), so **v1 is closed at iter_002 (`sealed_strict`)**, pending the
owner's confirmation. New v1 iterations should only fix a defect in iter_002 itself.

## v2 backlog

- **Owner decision on CLAIM-2:** measure the core on a binding multi-year covenant game or at the class level, or
  accept parcel-level core failures where lot batteries are substitutes (a second battery collapses the battery
  dual price, and the opted-out battery then joins a blocking coalition). Every rule tried so far fails parcel
  `K_core` with the incentive clauses kept.
- **Premise-level standalone baseline:** compute the standalone credit a_i and v({i}) on the service address's (or
  beneficial owner's) combined flows, so splitting PV from load on separate meters gains nothing
  (`generation_load_meter_split_share`, `same_class_parcel_resource_mix_dispersion`).
- **Battery outside option:** give lot hosts a priced standalone value (own-load grid arbitrage plus a private
  state-of-charge value key) and test `K_ir` and the `K_withhold` private-use check against it.
- **Peak credit:** pay only for metered feeder-head overload avoided against the coalition's own no-tariff dispatch,
  never for curtailment; put `peak_coincidence_penalty_weight` = 0 on the grid.
- **XoL pricing:** a per-feeder cluster component plus a per-kWh ordinary component, with the unfunded city payout in
  central J; draw claim frequency (not only severity) in the installer-cluster event and test `K_solvent` out of
  sample; move the hard-coded event probability into the world state.
- **Settlement realism:** baseline error in the VCG expected availability, deviator debt beyond escrow charged to the
  account, and the opt-out and re-entry rerun on realized year-1 payoffs at the month-13 renewal.
- **Renters:** a renter-served floor in the D10 selection, so a target with no renter credit cannot pass the renter
  clauses vacuously.

All data are seeded synthetic stand-ins; nothing here is evidence about Seattle. Verify before reuse.
