# urban_idle_asset_sharing: diagnostic report (iter_001 unsealed, iter_002 sealed)

All inputs are seeded synthetic stand-ins and mock (no-weights) SAM 3 / Prithvi output; hard-invariant ranges were not fetched from their documents in this run. Verify before reuse. Nothing here is evidence about Seattle.

## Why iter_001 stays unsealed

iter_001 passes C1 (audited), C2 and C4, and fails C3 on all three release blockers from `domains/urban_idle_asset_sharing/release_blockers.yaml` (enforced from iter_001). It is kept as an immutable diagnostic and iter_002 was opened with `make next-iter FORCE=1`.

Target policy (lowest median J on the Pareto frontier): `P_fl0.1_pk1_wv2.5_rt0.05`; median J 1347.6 USD/feeder-day vs status quo, 90% paired CI of J - J_SQ [-330.9, -79.9].

Claim verdicts copied from `runs/iter_001/03_sim_results.json`:

- [CLAIM-1] FAIL: target P_fl0.1_pk1_wv2.5_rt0.05 over 64 seeds x 121 feeders (6756 coalition games). K_eff max|sum phi - v(N)| = 3.41e-13 (PASS); K_sym max twin gap = 0.00e+00 (PASS); K_dummy max|phi(zero-asset registrant)| = 0.00e+00 (PASS); K_ir class-level violations 0 of 27024 class checks (PASS); K_sybil 3-way split of the larger roof parcel: max owner gain 3.0878 USD/day, gain > 1e-6 in 373 of 6756 games (FAIL).
- [CLAIM-2] FAIL: target P_fl0.1_pk1_wv2.5_rt0.05. K_enclave profitable renter-stranding enclaves 1074 of 6683 enclave games, max enclave excess 45.5631 USD/day (FAIL); K_waiver enclaves receiving a positive waiver 0 of 6683 (PASS); K_core payout in core in mean 0.1757, min over seeds 0.0413 of feeder games (threshold 0.95), max excess 80.8827 USD/day (FAIL).
- [CLAIM-3] FAIL: target P_fl0.1_pk1_wv2.5_rt0.05. K_solvent median feeder-reserve insolvency rate with true capacity at the SAM 3 capacity_ci lower bound = 0.2670 vs reserve_ruin_target 0.05 (p90 over seeds 0.4093; central median 0.0770) (FAIL); J_paired 90% paired CI of J(policy) - J(status quo) over 64 seeds: central [-330.926, -79.945], CV lower bound [-313.555, -74.944] USD/feeder-day (PASS).

Root causes (confirmed by the iter_001 red team, `runs/iter_001/04_redteam_audit.json`):

- **CLAIM-1.K_sybil**: the per-parcel waiver pays each registered parcel, so splitting one roof into 3 registrations earns two extra waivers net of admin fees.
- **CLAIM-2.K_enclave / K_core**: parcel-level Shapley with per-member fees credits renter blocks with more than their marginal contribution in many feeders, so roof + cold-storage + lot-battery owners gain by dropping renters; the per-member fee and a threshold waiver also leave the parcel core empty in a large share of games.
- **CLAIM-3.K_solvent**: payouts and tau* were planned on SAM 3 point estimates and tau* calibration paths had no CV error, so true capacity at the capacity_ci lower bound drains the reserve (insolvency far above the 0.05 target).

## What iter_002 changed (each shock integrated by key in `runs/iter_002/02_mechanism_spec.yaml`)

- Asset-class pools paid pro rata inside each class (exactly split- and merge-proof).
- Exact class-level Shapley blended toward the Owen dual-price allocation by the smallest theta that puts the payout in the class-pool core (vectorized interior-midpoint bisection).
- One flat coalition fee; a linear renter-service credit per kWh delivered to renter evening load instead of the per-parcel threshold waiver (a threshold waiver left the class core empty in 20-30% of feeders in design checks).
- Payouts, reserve and tau* planned on the SAM 3 capacity_ci lower bound; tau* is the smallest rate whose one-sided 95% Wilson upper bound of calibrated insolvency is within the target (engine.solvers.bisect).

## iter_002 result (sealed, strict)

Target `P2_pk1_rc0.05_rt0.05`; median J 1287.1, 90% paired CI of J - J_SQ [-379.5, -165.6]; tau* median 0.119.

- [CLAIM-1] PASS: target P2_pk1_rc0.05_rt0.05 over 64 seeds x 121 feeders (7468 coalition games; payouts = class-pool Shapley anchored to the class core, pro rata inside each class). K_eff max|sum payouts - v(N)| = 1.71e-13 (PASS); K_sym max twin gap = 0.00e+00 (PASS); K_dummy max|payout of zero-asset registrant| = 0.00e+00 (PASS); K_ir class-level violations 0 of 29872 class checks (PASS); K_sybil 3-way split of the larger roof parcel: max owner gain 1.33e-07 USD/day, gain > 1e-6 in 0 of 7468 games; every W and P parcel split 3 ways at once: max |owner payout change| 2.90e-07 USD/day (PASS).
- [CLAIM-2] PASS: target P2_pk1_rc0.05_rt0.05. K_enclave profitable renter-free class-pool enclaves 0 of 7468 enclave games, max enclave excess 1.00e-09 USD/day (PASS); K_waiver renter-free enclaves receiving a positive renter-service credit 0 of 7468 (PASS); K_core payout in the class-pool core in mean 1.0000, min over seeds 1.0000 of feeder games (threshold 0.95), max class-level excess 1.00e-09 USD/day (PASS). Parcel-level diagnostic: payout in the parcel core in mean 0.5566 of feeder games (max parcel excess 52.16 USD/day); median anchoring theta 1.000, theta = 1 (pure Owen) in mean 0.521 of games.
- [CLAIM-3] PASS: target P2_pk1_rc0.05_rt0.05. K_solvent median feeder-reserve insolvency rate with true capacity at the SAM 3 capacity_ci lower bound = 0.0426 vs reserve_ruin_target 0.05 (p90 over seeds 0.0739; central median 0.0256) (PASS); J_paired 90% paired CI of J(policy) - J(status quo) over 64 seeds: central [-379.525, -165.566], CV lower bound [-346.681, -150.567] USD/feeder-day (PASS).

Stress arms (diagnostics, not release blockers):

- [STRESS SC_CV_OBSTRUCTION] (diagnostic, not a release blocker) median J 1367.98, 90% paired CI of J - J(status quo in the same arm) [-192.43, -110.49]; reserve insolvency median 0.9313 (p90 0.9828); renter exclusion 0.9031; net social surplus 26.99 USD/feeder-day; defecting feeders median 0.
- [STRESS SC_LIABILITY_TAIL] (diagnostic, not a release blocker) median J 1316.89, 90% paired CI of J - J(status quo in the same arm) [-351.98, -126.05]; reserve insolvency median 0.7759 (p90 0.9654); renter exclusion 0.8616; net social surplus 39.89 USD/feeder-day; defecting feeders median 0.
- [STRESS SC_HOSTING_FLOOR] (diagnostic, not a release blocker) median J 1256.03, 90% paired CI of J - J(status quo in the same arm) [-548.79, -220.82]; reserve insolvency median 0.0174 (p90 0.0508); renter exclusion 0.8616; net social surplus 85.89 USD/feeder-day; defecting feeders median 0.
- [STRESS SC_LANDLORD_CONSENT] (diagnostic, not a release blocker) median J 1301.05, 90% paired CI of J - J(status quo in the same arm) [-327.28, -161.19]; reserve insolvency median 0.0256 (p90 0.0573); renter exclusion 0.8679; net social surplus 52.86 USD/feeder-day; defecting feeders median 0.
- [STRESS SC_ENCLAVE_DEFECTION] (diagnostic, not a release blocker) median J 1287.10, 90% paired CI of J - J(status quo in the same arm) [-379.53, -165.57]; reserve insolvency median 0.0256 (p90 0.0518); renter exclusion 0.8616; net social surplus 54.57 USD/feeder-day; defecting feeders median 0.

## Modeling choices to review

- CLAIM-2.K_core is evaluated among the payout rule's contracting units: parcels in iter_001, class pools in iter_002. The release_blockers.yaml clause text says so. The parcel-level core holds in only about 56% of iter_002 feeder games; the iter_002 red team rates partial-class defection critical.
- The payout is pure Owen (theta = 1) in about half of iter_002 games, so in those feeders it is a dual-price allocation rather than the Shapley value.
- J charges reserve insolvency only as shortfall / 365, so arms with very high insolvency still beat the status quo on J.

## Open shocks for iter_003 (from `runs/iter_002/04_redteam_audit.json`)

- `parcel_subcoalition_defection_share`: value 0.5, onset_step 6
- `battery_grid_charging_share`: value 0.5
- `liability_vendor_cluster_claim_correlation`: value 0.6, onset_step 4
- `cv_roof_obstruction_false_positive_share`: value 0.25, multiplier 0.75
- `renter_credit_appropriation_share`: value 0.0, onset_step 6
- `renter_meter_load_inflation_multiplier`: multiplier 1.3, proposed_lever False

Vulnerabilities logged: iter_001 10, iter_002 11.
