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
| iter_002 | class pools, class Shapley anchored to the Owen core allocation, flat fee, per-kWh renter credit, lower-CI planning with a Wilson-margin tau* | all strict gates pass | sealed (strict) |

Code: `pipelines/ingest/ingest_iter_00N.py`, `pipelines/sim/coalition_game.py` (shared game, both rules),
`pipelines/sim/sim_iter_00N.py`. Reproduce: `python domains/urban_idle_asset_sharing/pipelines/sim/sim_iter_002.py --workers 4`
(about 5 minutes on 4 cores; iter_001 about 7). Tests: `tests/test_cartridge_urban_idle_assets.py`.

Known open fragilities (iter_002 stress arms and red team, for iter_003): reserve insolvency 0.93 when 25% of
detected roof capacity is obstructed and 0.78 under a 4x liability tail; payout is in the parcel-level core in
only 56% of feeder games (the class-pool core holds in all of them); the payout is pure Owen (theta = 1) in
about half of the games; renter credit capture by landlords and grid-charging are not modelled.
