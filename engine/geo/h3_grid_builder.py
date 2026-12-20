"""Deterministic H3 grid builder for the optional spatial layer.

Builds every H3 cell whose centre falls inside a lat/lon bounding box (default: the
City of Seattle, resolution 8), writes domains/<slug>/runs/iter_XXX/01_spatial_state.geoparquet
under the given repository root, and returns a SpatialLayerSpec with its SHA-256.

The cell set is fully determined by the bbox and resolution. The seed only drives the
`cv_holdout` column (the hexes held out to measure detector precision/recall), drawn
from np.random.default_rng(seed) over the sorted cell list, so the same arguments give
the same rows every time.

Usage:
    python engine/geo/h3_grid_builder.py --root /tmp/scratch --iter 009 [--domain elder_care_raas] [--res 8] [--seed 7]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import geopandas as gpd
import h3
import numpy as np
import pyarrow.parquet as pq
from shapely.geometry import Polygon

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.contracts.c1_world_state import SpatialLayerSpec  # noqa: E402
from engine.gates.paths import DEFAULT_DOMAIN, canonical_artifact_path  # noqa: E402

LAYER_NAME = "01_spatial_state.geoparquet"
H3_COLUMN_TEMPLATE = "h3_res{res}"
CRS = "EPSG:4326"
# (min_lat, min_lon, max_lat, max_lon): bounding box of the City of Seattle limits.
SEATTLE_BBOX: tuple[float, float, float, float] = (47.4955, -122.4596, 47.7341, -122.2244)
HOLDOUT_FRACTION = 0.2
DEFAULT_SEED = 7


def h3_column(res: int) -> str:
    return H3_COLUMN_TEMPLATE.format(res=res)


def build_cells(bbox: Sequence[float] = SEATTLE_BBOX, res: int = 8) -> list[str]:
    """All H3 cells at `res` whose centre lies inside `bbox`, sorted."""
    min_lat, min_lon, max_lat, max_lon = bbox
    if not (min_lat < max_lat and min_lon < max_lon):
        raise ValueError(f"bbox must be (min_lat, min_lon, max_lat, max_lon), got {tuple(bbox)}")
    if not 0 <= res <= 15:
        raise ValueError(f"H3 resolution must be 0-15, got {res}")
    ring = [(min_lat, min_lon), (min_lat, max_lon), (max_lat, max_lon), (max_lat, min_lon)]
    cells = sorted(h3.geo_to_cells(h3.LatLngPoly(ring), res))
    if not cells:
        raise ValueError(f"No H3 cells at resolution {res} have their centre inside {tuple(bbox)}")
    return cells


def build_grid_frame(
    bbox: Sequence[float] = SEATTLE_BBOX, res: int = 8, seed: int = DEFAULT_SEED
) -> gpd.GeoDataFrame:
    """One row per hex: index, centroid, area, seeded holdout flag and polygon geometry."""
    cells = build_cells(bbox, res)
    rng = np.random.default_rng(seed)
    holdout = rng.random(len(cells)) < HOLDOUT_FRACTION
    centroids = [h3.cell_to_latlng(c) for c in cells]
    return gpd.GeoDataFrame(
        {
            h3_column(res): cells,
            "centroid_lat": [lat for lat, _ in centroids],
            "centroid_lon": [lon for _, lon in centroids],
            "area_km2": [h3.cell_area(c, unit="km^2") for c in cells],
            "cv_holdout": holdout,
        },
        geometry=[Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)]) for c in cells],
        crs=CRS,
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def logical_content_sha256(path: Path, sort_column: Optional[str] = None) -> str:
    """Hash of the schema (names + Arrow types) and the rows sorted by `sort_column`.

    Independent of Parquet encoding, compression and writer metadata, so it stays the
    same across a pyarrow/geopandas bump that changes the file bytes but not the data.
    """
    table = pq.read_table(path)
    table = table.replace_schema_metadata(None)
    if sort_column is None:
        sort_column = next((n for n in table.column_names if n.startswith("h3_res")), table.column_names[0])
    table = table.sort_by(sort_column)
    h = hashlib.sha256()
    h.update(json.dumps([[f.name, str(f.type)] for f in table.schema]).encode())
    for name in table.column_names:
        h.update(name.encode())
        for value in table.column(name).to_pylist():
            if isinstance(value, bytes):
                h.update(b"b" + value)
            elif isinstance(value, float):
                h.update(b"f" + value.hex().encode())
            else:
                h.update(b"v" + json.dumps(value).encode())
    return h.hexdigest()


def write_layer(
    gdf: gpd.GeoDataFrame,
    root: Path,
    iter_num: str,
    res: int,
    source_id: str,
    domain: str = DEFAULT_DOMAIN,
) -> SpatialLayerSpec:
    """Write `gdf` to domains/<domain>/runs/iter_XXX/01_spatial_state.geoparquet under `root` and describe it."""
    index_col = h3_column(res)
    if index_col not in gdf.columns:
        raise ValueError(f"GeoDataFrame has no '{index_col}' column")
    gdf = gdf.sort_values(index_col, kind="stable").reset_index(drop=True)
    rel = canonical_artifact_path(iter_num, LAYER_NAME, domain)
    path = Path(root) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(path, index=False)
    layer_columns = [c for c in gdf.columns if c not in (index_col, gdf.geometry.name)]
    return SpatialLayerSpec(
        geoparquet_path=rel,
        checksum_sha256=sha256_file(path),
        h3_resolution=res,
        h3_index_column=index_col,
        crs=CRS,
        hex_count=len(gdf),
        coverage_area_km2=round(float(gdf["area_km2"].sum()), 6),
        layer_columns=layer_columns,
        source_id=source_id,
    )


def build_spatial_layer(
    root: Path,
    iter_num: str,
    bbox: Sequence[float] = SEATTLE_BBOX,
    res: int = 8,
    seed: int = DEFAULT_SEED,
    source_id: str = "h3_grid",
    domain: str = DEFAULT_DOMAIN,
) -> SpatialLayerSpec:
    """Grid only (no vision columns): build, write and describe."""
    return write_layer(build_grid_frame(bbox, res, seed), root, iter_num, res, source_id, domain)


def _parse_bbox(text: str) -> tuple[float, float, float, float]:
    parts = [float(x) for x in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("bbox is min_lat,min_lon,max_lat,max_lon")
    return parts[0], parts[1], parts[2], parts[3]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, required=True, help="repository root (or a scratch dir) to write under")
    ap.add_argument("--iter", dest="iter_num", required=True, help="3-digit iteration, e.g. 009")
    ap.add_argument("--bbox", type=_parse_bbox, default=SEATTLE_BBOX)
    ap.add_argument("--res", type=int, default=8)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--source-id", default="h3_grid")
    ap.add_argument("--domain", default=DEFAULT_DOMAIN, help="cartridge slug (default elder_care_raas)")
    args = ap.parse_args(argv)
    iter_num = args.iter_num.removeprefix("iter_")
    if not (iter_num.isdigit() and len(iter_num) == 3):
        ap.error("--iter must be a 3-digit number like 009")
    spec = build_spatial_layer(args.root, iter_num, args.bbox, args.res, args.seed, args.source_id, args.domain)
    print(spec.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
