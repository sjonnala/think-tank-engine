"""Add the optional H3 spatial layer + CV asset inventories to a raw world state.

Steps:
1. Refuse unless the target iteration is open (no MANIFEST.sha256) and its
   01_world_state.json is still epistemic_status "raw" (the auditor owns audited files).
2. Build the deterministic H3 grid (default: City of Seattle bbox, resolution 8).
3. Run the asset extractor (default --mode mock_calibrated) and add its per-hex
   calibrated counts as GeoParquet columns.
4. Write domains/<slug>/runs/iter_XXX/01_spatial_state.geoparquet and hash it.
5. Add the two sources (remote_sensing_foundation for the layer, cv_inference for the
   inventories) if missing, set spatial_layer and cv_asset_inventories, keep status raw.
6. Run the C1 gate (schema + dataset checksum + spatial layer checksum).

Usage:
    python engine/geo/ingest_spatial_cv.py --iter 009 [--domain elder_care_raas] [--root .] [--mode mock_calibrated]
        [--model sam3] [--seed 7] [--res 8] [--bbox min_lat,min_lon,max_lat,max_lon]
        [--aggregation h3_hex|region_total] [--weights /local/path]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.contracts.c1_world_state import WorldStateContract  # noqa: E402
from engine.gates import lineage, paths  # noqa: E402
from engine.gates.paths import DEFAULT_DOMAIN  # noqa: E402
from engine.geo.h3_grid_builder import (  # noqa: E402
    DEFAULT_SEED,
    SEATTLE_BBOX,
    _parse_bbox,
    build_grid_frame,
    h3_column,
    write_layer,
)
from engine.vision.asset_extractor import (  # noqa: E402
    ADAPTERS,
    MissingDependencyError,
    WeightsUnavailableError,
    extract_mock_calibrated,
)

LAYER_SOURCE_ID = "spatial_layer_h3"
CV_SOURCE_ID = "cv_mock_calibrated"


def _sources(mode: str, model: str) -> list[dict]:
    synthetic = mode == "mock_calibrated"
    note_tail = (
        " Synthetic mock_calibrated output: no real imagery, not evidence about the world."
        if synthetic
        else " Model output on local imagery; treat as an estimate."
    )
    return [
        {
            "source_id": LAYER_SOURCE_ID,
            "publisher": f"H3 grid + {model} per-hex layer ({mode})",
            "source_type": "remote_sensing_foundation",
            "incentive_bias": "low_neutral",
            "cui_bono_note": "Computed in this repo from the H3 grid and a vision model." + note_tail,
        },
        {
            "source_id": CV_SOURCE_ID,
            "publisher": f"{model} asset extractor ({mode})",
            "source_type": "cv_inference",
            "incentive_bias": "low_neutral",
            "cui_bono_note": "Detector counts calibrated on held-out hexes." + note_tail,
        },
    ]


class IngestRefused(RuntimeError):
    pass


def ingest(
    root: Path,
    iter_num: str,
    *,
    mode: str = "mock_calibrated",
    model: str = "sam3",
    seed: int = DEFAULT_SEED,
    res: int = 8,
    bbox=SEATTLE_BBOX,
    aggregation: str = "h3_hex",
    weights: Optional[Path] = None,
    domain: str = DEFAULT_DOMAIN,
) -> lineage.StageResult:
    root = Path(root)
    d = lineage.iter_dir(root, iter_num, domain)
    ws_path = d / lineage.STAGES["c1"][0]
    if lineage.is_sealed(root, iter_num, domain):
        raise IngestRefused(f"iter_{iter_num} is sealed; start a new iteration instead.")
    if not ws_path.exists():
        raise IngestRefused(f"Missing {ws_path.relative_to(root)}; run the main ingest (Agent 1) first.")
    raw = json.loads(ws_path.read_text(encoding="utf-8"))
    if raw.get("epistemic_status") != "raw":
        raise IngestRefused(
            f"{ws_path.relative_to(root)} is '{raw.get('epistemic_status')}'; only raw world states may be extended."
        )

    gdf = build_grid_frame(bbox, res, seed)
    if mode == "mock_calibrated":
        result = extract_mock_calibrated(
            gdf[h3_column(res)].tolist(), gdf["area_km2"].to_numpy(), gdf["cv_holdout"].to_numpy(),
            res=res, seed=seed, model=model, source_id=CV_SOURCE_ID, aggregation=aggregation,
        )
    else:
        adapter = ADAPTERS[model](weights)
        adapter.load()  # raises WeightsUnavailableError / MissingDependencyError
        raise NotImplementedError(f"{model} inference is not wired in yet; use --mode mock_calibrated.")
    for col, values in result.hex_columns.items():
        gdf[col] = values

    layer = write_layer(gdf, root, iter_num, res, LAYER_SOURCE_ID, domain)

    have = {s["source_id"] for s in raw.get("sources", [])}
    raw.setdefault("sources", []).extend(s for s in _sources(mode, model) if s["source_id"] not in have)
    raw["spatial_layer"] = layer.model_dump()
    raw["cv_asset_inventories"] = [inv.model_dump(exclude_none=True) for inv in result.inventories]
    WorldStateContract.model_validate(raw)  # fail before writing if the contract rejects it
    ws_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    return lineage.validate_stage(root, "c1", iter_num, domain=domain)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--iter", dest="iter_num", required=True)
    ap.add_argument("--mode", choices=("mock_calibrated", "model"), default="mock_calibrated")
    ap.add_argument("--model", choices=sorted(ADAPTERS), default="sam3")
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--res", type=int, default=8)
    ap.add_argument("--bbox", type=_parse_bbox, default=SEATTLE_BBOX)
    ap.add_argument("--aggregation", choices=("h3_hex", "region_total"), default="h3_hex")
    ap.add_argument("--domain", default=DEFAULT_DOMAIN, help="cartridge slug (default elder_care_raas)")
    args = ap.parse_args(argv)
    iter_num = args.iter_num.removeprefix("iter_")
    if not (iter_num.isdigit() and len(iter_num) == 3):
        ap.error("--iter must be a 3-digit number like 009")
    try:
        paths.check_slug(args.domain)
        r = ingest(args.root, iter_num, mode=args.mode, model=args.model, seed=args.seed, res=args.res,
                   bbox=args.bbox, aggregation=args.aggregation, weights=args.weights, domain=args.domain)
    except (IngestRefused, WeightsUnavailableError, MissingDependencyError, NotImplementedError,
            paths.DomainError) as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    ws_rel = paths.canonical_artifact_path(iter_num, lineage.STAGES["c1"][0], args.domain)
    if r.passed:
        print(f"[PASS] C1 (raw) with spatial layer: {ws_rel}")
        return 0
    print(f"[FAIL] C1 {ws_rel}")
    for e in r.errors:
        print(f"  - {e}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
