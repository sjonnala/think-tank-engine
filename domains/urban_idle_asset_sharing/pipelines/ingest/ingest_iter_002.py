"""Agent 1 ingest for urban_idle_asset_sharing iter_002.

Re-runs the iter_001 generators (same seeds, so the H3 GeoParquet and the per-hex dataset carry the same
content) into runs/iter_002/, and writes a raw 01_world_state.json that starts from the audited iter_001
world state (its source re-tags, demotions, widened ranges, counter-hypotheses and audit trail carry over),
with:
  * the iter_002 lever set: the per-parcel waiver is replaced by a linear credit per kWh delivered to renter
    evening load (municipal_waiver_usd_per_renter_kwh); the threshold coalition_inclusion_floor is retired;
  * two uncertain priors proposed by the iter_001 red team (CV roof-obstruction false-positive share and
    landlord enrolment consent share), tagged as adversarial stress ranges, not measurements.
Gate 1.5 re-audits it.

Usage:
    python domains/urban_idle_asset_sharing/pipelines/ingest/ingest_iter_002.py [--root .]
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

ITER = "002"
PREV = "001"


def ingest(root: Path) -> lineage.StageResult:
    root = Path(root)
    d = lineage.iter_dir(root, ITER, i1.DOMAIN)
    if lineage.is_sealed(root, ITER, i1.DOMAIN):
        raise RuntimeError("iter_002 is sealed")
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
    if "redteam_iter_001" not in have:
        ws["sources"].append({
            "source_id": "redteam_iter_001", "publisher": "This repo: iter_001 adversarial red-team audit (04_redteam_audit.json)",
            "source_type": "projection", "incentive_bias": "low_neutral",
            "cui_bono_note": "Adversarial stress ranges chosen to break the mechanism; not measurements of Seattle."})
    ws["uncertain_priors"]["cv_roof_obstruction_false_positive_share"] = {
        "min": 0.0, "max": 0.25, "unit": "share_of_point_estimate_roof_capacity", "source_id": "redteam_iter_001",
        "distribution": "uniform; obstructed or structurally unusable roofs counted by SAM 3 as usable (below the capacity_ci lower bound)"}
    ws["uncertain_priors"]["mf_landlord_enrolment_consent_share"] = {
        "min": 0.4, "max": 1.0, "unit": "share_of_renter_evening_load", "source_id": "redteam_iter_001",
        "distribution": "stress value 0.4; renter blocks enrol only with landlord consent"}
    ws["tunable_levers"] = {
        "peak_coincidence_penalty_weight": {"min": 0.0, "max": 1.0, "unit": "dimensionless", "source_id": "policy_design_space"},
        "municipal_waiver_usd_per_renter_kwh": {"min": 0.0, "max": 0.15, "unit": "usd_per_kwh_delivered_to_renter_evening_load",
                                                "source_id": "policy_design_space"},
        "reserve_ruin_target": {"min": 0.01, "max": 0.10, "unit": "probability", "source_id": "policy_design_space"},
    }
    ws["audit_notes"] = [f"[iter_001 audit, carried over] {n}" for n in prev.get("audit_notes", [])]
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
