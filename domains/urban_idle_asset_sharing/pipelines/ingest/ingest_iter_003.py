"""Agent 1 ingest for urban_idle_asset_sharing iter_003.

Re-runs the iter_001 generators (same seeds, so the H3 GeoParquet and the per-hex dataset carry the same
content) into runs/iter_003/, and writes a raw 01_world_state.json that starts from the audited iter_002
world state (its source re-tags, demotions, widened ranges, counter-hypotheses and audit trail carry over),
with:
  * five uncertain priors proposed by the iter_002 red team (04_redteam_audit.json next_iter_shocks, by exact
    key), tagged as adversarial stress envelopes, not measurements: parcel_subcoalition_defection_share,
    battery_grid_charging_share, liability_vendor_cluster_claim_correlation, renter_credit_appropriation_share
    and renter_meter_load_inflation_multiplier (cv_roof_obstruction_false_positive_share already exists);
  * two new tunable levers: metered_payout_holdback_share (ex-post metered settlement, proposed by the red
    team) and installer_feeder_share_cap (cap on one installer's share of a feeder's enrolled battery kWh).
Gate 1.5 re-audits it.

Usage:
    python domains/urban_idle_asset_sharing/pipelines/ingest/ingest_iter_003.py [--root .]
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

ITER = "003"
PREV = "002"
RT_SOURCE = "redteam_iter_002"

NEW_PRIORS = {
    "parcel_subcoalition_defection_share": {
        "min": 0.0, "max": 0.5, "unit": "share_of_coalition_feeders_with_a_blocking_parcel_subcoalition",
        "distribution": "adversarial stress envelope, not a sampling distribution: 0.5 = red-team stress value (onset step 6); no empirical anchor"},
    "battery_grid_charging_share": {
        "min": 0.0, "max": 0.5, "unit": "share_of_battery_kwh_cycled_a_second_time_from_the_grid",
        "distribution": "adversarial stress envelope: 0.5 = red-team stress value for un-metered AC-coupled batteries; no empirical anchor"},
    "liability_vendor_cluster_claim_correlation": {
        "min": 0.0, "max": 0.6, "unit": "share_of_city_lot_battery_kwh_from_one_installer",
        "distribution": "adversarial stress envelope: 0.6 = red-team value (one installer supplies 60% of lot-battery kWh; a common defect from step 4); no empirical anchor"},
    "renter_credit_appropriation_share": {
        "min": 0.0, "max": 1.0, "unit": "share_of_budgeted_renter_credit_actually_paid",
        "distribution": "adversarial stress envelope: 1.0 = full appropriation, 0.0 = mid-year suspension from step 6 (red-team value)"},
    "renter_meter_load_inflation_multiplier": {
        "min": 1.0, "max": 1.3, "unit": "measured_renter_meter_evening_kwh_over_true_tenant_kwh",
        "distribution": "adversarial stress envelope: 1.3 = red-team value (common-area, garage EV and laundry circuits moved onto the renter meter); no empirical anchor"},
}

NEW_LEVERS = {
    "metered_payout_holdback_share": {"min": 0.0, "max": 0.5, "unit": "share_of_metered_monthly_gain_held_back_3_months",
                                      "source_id": "policy_design_space"},
    "installer_feeder_share_cap": {"min": 0.2, "max": 1.0, "unit": "max_share_of_feeder_enrolled_battery_kwh_per_installer",
                                   "source_id": "policy_design_space"},
}


def ingest(root: Path) -> lineage.StageResult:
    root = Path(root)
    d = lineage.iter_dir(root, ITER, i1.DOMAIN)
    if lineage.is_sealed(root, ITER, i1.DOMAIN):
        raise RuntimeError("iter_003 is sealed")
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
    if RT_SOURCE not in {s["source_id"] for s in ws["sources"]}:
        ws["sources"].append({
            "source_id": RT_SOURCE, "publisher": "This repo: iter_002 adversarial red-team audit (04_redteam_audit.json)",
            "source_type": "projection", "incentive_bias": "low_neutral",
            "cui_bono_note": "Adversarial stress ranges chosen to break the mechanism; not measurements of Seattle."})
    for key, prior in NEW_PRIORS.items():
        ws["uncertain_priors"][key] = {**prior, "source_id": RT_SOURCE}
    ws["tunable_levers"].update(NEW_LEVERS)
    ws["audit_notes"] = [n if n.startswith("[iter_00") and "carried over" in n else f"[iter_002 audit, carried over] {n}"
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
