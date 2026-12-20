"""Agent 1 ingest for urban_idle_asset_sharing iter_004.

Re-runs the iter_001 generators (same seeds, so the H3 GeoParquet and the per-hex dataset carry the same
content) into runs/iter_004/, and writes a raw 01_world_state.json that starts from the audited iter_003 world
state (its source tags, demotions, widened ranges, counter-hypotheses and audit trail carry over), with:
  * the iter_003 red-team shocks (04_redteam_audit.json next_iter_shocks, by exact key) that are not already
    priors or levers, added as uncertain priors tagged as adversarial stress envelopes, not measurements:
    common_owner_parcel_merge_share, same_class_joint_withholding_factor, member_liquidity_discount_rate_annual,
    lot_host_operational_soc_reserve_multiplier, annual_renewal_parcel_defection_share,
    winter_monthly_ir_exit_share and tenant_submeter_coverage_share
    (liability_vendor_cluster_claim_correlation is already a prior with max 1.0, and metered_payout_holdback_share
    is already a lever);
  * the red team's three proposed levers: city_xol_premium_loading, renter_credit_tenant_onbill_share and
    peak_credit_counterfactual_baseline;
  * five design-cost and market-structure placeholders the owner brief needs (avoided feeder upgrade cost, meter
    and sub-meter capex, charge-source misattribution share, installer cap-breach probability), tagged as
    projections with broad ranges that were not fetched from any document.
Gate 1.5 re-audits it.

Usage:
    python domains/urban_idle_asset_sharing/pipelines/ingest/ingest_iter_004.py [--root .]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from domains.urban_idle_asset_sharing.pipelines.ingest import ingest_iter_001 as i1  # noqa: E402
from engine.contracts.c1_world_state import WorldStateContract  # noqa: E402
from engine.gates import lineage, paths  # noqa: E402
from engine.geo.h3_grid_builder import write_layer  # noqa: E402

ITER = "004"
PREV = "003"
RT_SOURCE = "redteam_iter_003"
DESIGN_SOURCE = "iter_004_design_placeholders"

SHOCK_PRIORS = {
    "common_owner_parcel_merge_share": {
        "min": 0.0, "max": 1.0, "unit": "share_of_coalition_feeders_where_one_beneficial_owner_holds_two_parcels_of_a_class",
        "distribution": "adversarial stress envelope, not a sampling distribution: 0.5 = red-team stress value (run per class W, R, P, M and the cross-class W+P pair); no empirical anchor"},
    "same_class_joint_withholding_factor": {
        "min": 0.5, "max": 1.0, "unit": "share_of_verified_availability_delivered_jointly_by_both_same_class_parcels",
        "distribution": "adversarial stress envelope: 0.7 = red-team stress value (audited over {0.5, 0.7, 0.9}); no empirical anchor"},
    "member_liquidity_discount_rate_annual": {
        "min": 0.05, "max": 0.25, "unit": "per_year",
        "distribution": "adversarial stress envelope: 0.15 = red-team value for liquidity-constrained nonprofit hosts and small roof owners; no empirical anchor"},
    "lot_host_operational_soc_reserve_multiplier": {
        "min": 0.5, "max": 1.0, "unit": "share_of_verified_battery_kwh_made_available_to_the_coalition",
        "distribution": "adversarial stress envelope: 0.7 = red-team value from onset step 4 (hosts keep 30% state of charge for own backup or demand-charge use); no empirical anchor"},
    "annual_renewal_parcel_defection_share": {
        "min": 0.0, "max": 1.0, "unit": "share_of_blocking_parcel_subcoalitions_exiting_at_the_annual_renewal",
        "distribution": "adversarial stress envelope: 1.0 = red-team value at onset step 13 (first renewal, all holdbacks released); no empirical anchor"},
    "winter_monthly_ir_exit_share": {
        "min": 0.0, "max": 1.0, "unit": "share_of_parcels_paid_below_monthly_standalone_value_that_exit_until_march",
        "distribution": "adversarial stress envelope: 1.0 = red-team value from onset step 11 (November) through February; no empirical anchor"},
    "tenant_submeter_coverage_share": {
        "min": 0.1, "max": 1.0, "unit": "share_of_renter_multifamily_households_behind_a_tenant_sub_meter",
        "distribution": "adversarial stress envelope: 0.3 = red-team value; the rest fall back to a per-household seasonal kWh cap; no empirical anchor"},
}

NEW_LEVERS = {
    "city_xol_premium_loading": {"min": 0.0, "max": 2.0, "unit": "multiple_of_expected_city_excess_of_loss_payout_charged_as_premium",
                                 "source_id": "policy_design_space"},
    "renter_credit_tenant_onbill_share": {"min": 0.0, "max": 1.0, "unit": "share_of_renter_credit_paid_on_bill_to_tenant_households",
                                          "source_id": "policy_design_space"},
    "peak_credit_counterfactual_baseline": {"min": 0.0, "max": 1.0, "unit": "share_of_the_standalone_no_tariff_baseline_netted_from_the_peak_credit",
                                            "source_id": "policy_design_space"},
}

DESIGN_PRIORS = {
    "avoided_feeder_upgrade_cost_usd_per_kw_year": {
        "min": 40.0, "max": 120.0, "unit": "usd_per_kw_of_evening_peak_relief_per_year",
        "distribution": "broad engineering placeholder for distribution-deferral value; not fetched; verify before reuse"},
    "revenue_grade_meter_capex_usd_per_parcel": {
        "min": 1500.0, "max": 4000.0, "unit": "usd_installed_per_enrolled_parcel",
        "distribution": "broad placeholder for a revenue-grade interval meter plus commissioning; not fetched; verify before reuse"},
    "tenant_submeter_capex_usd_per_household": {
        "min": 150.0, "max": 450.0, "unit": "usd_installed_per_sub_metered_household",
        "distribution": "broad placeholder; not fetched; verify before reuse"},
    "charge_source_misattribution_share": {
        "min": 0.0, "max": 0.1, "unit": "share_of_grid_charged_kwh_credited_as_pv_after_interval_matching",
        "distribution": "broad placeholder for meter and interval-matching error; not fetched; verify before reuse"},
    "installer_cap_breach_probability": {
        "min": 0.1, "max": 0.5, "unit": "probability_that_one_installer_supplies_all_of_a_program_cohort",
        "distribution": "broad placeholder for single-vendor procurement / cap breach; DATA GAP on the Seattle installer count; not fetched; verify before reuse"},
}


def ingest(root: Path) -> lineage.StageResult:
    root = Path(root)
    d = lineage.iter_dir(root, ITER, i1.DOMAIN)
    if lineage.is_sealed(root, ITER, i1.DOMAIN):
        raise RuntimeError("iter_004 is sealed")
    d.mkdir(parents=True, exist_ok=True)
    gdf, result = i1.build_spatial_frame()
    layer = write_layer(gdf, root, ITER, i1.RES, i1.LAYER_SOURCE_ID, i1.DOMAIN)
    df = i1.build_dataset(gdf)
    ds_rel = paths.canonical_artifact_path(ITER, lineage.DATASET_NAME, i1.DOMAIN)
    df.to_parquet(root / ds_rel, index=False)

    prev = json.loads((lineage.iter_dir(root, PREV, i1.DOMAIN) / "01_world_state.json").read_text())
    ws = copy.deepcopy(prev)
    ws["run_id"] = f"iter_{ITER}"
    ws["epistemic_status"] = "raw"
    ws["dataset_path"] = ds_rel
    ws["checksum_sha256"] = i1._sha256(root / ds_rel)
    ws["spatial_layer"] = layer.model_dump()
    ws["cv_asset_inventories"] = [inv.model_dump(exclude_none=True) for inv in result.inventories]
    have = {s["source_id"] for s in ws["sources"]}
    if RT_SOURCE not in have:
        ws["sources"].append({
            "source_id": RT_SOURCE, "publisher": "This repo: iter_003 adversarial red-team audit (04_redteam_audit.json)",
            "source_type": "projection", "incentive_bias": "low_neutral",
            "cui_bono_note": "Adversarial stress ranges chosen to break the iter_003 mechanism; not measurements of Seattle."})
    if DESIGN_SOURCE not in have:
        ws["sources"].append({
            "source_id": DESIGN_SOURCE, "publisher": "This repo: iter_004 design-cost and market-structure placeholders (owner brief)",
            "source_type": "projection", "incentive_bias": "low_neutral",
            "cui_bono_note": "Placeholder engineering ranges set by the modelling team, not fetched from any document; nobody profits, but they are guesses."})
    for key, prior in SHOCK_PRIORS.items():
        ws["uncertain_priors"][key] = {**prior, "source_id": RT_SOURCE}
    for key, prior in DESIGN_PRIORS.items():
        ws["uncertain_priors"][key] = {**prior, "source_id": DESIGN_SOURCE}
    ws["tunable_levers"].update(NEW_LEVERS)
    ws["audit_notes"] = [n if "carried over" in n else f"[iter_003 audit, carried over] {n}"
                         for n in prev.get("audit_notes", [])]
    WorldStateContract.model_validate(ws)
    (d / "01_world_state.json").write_text(json.dumps(ws, indent=2) + "\n", encoding="utf-8")
    return lineage.validate_stage(root, "c1", ITER, domain=i1.DOMAIN)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    args = ap.parse_args(argv)
    r = ingest(args.root)
    print(("[PASS]" if r.passed else "[FAIL]") + f" C1 (raw) iter_{ITER}")
    for e in r.errors:
        print("  -", e)
    return 0 if r.passed else 1


if __name__ == "__main__":
    sys.exit(main())
