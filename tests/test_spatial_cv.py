"""Optional spatial (H3 GeoParquet) + computer-vision layer: contract rules, C1 file checks,
pipelines (in a tmp dir only) and a read-only regression over the committed iterations."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import time

import pytest
from pydantic import ValidationError

import lineage
from c1_world_state import MIN_AUDITED_CV_PRECISION, WorldStateContract
from conftest import RUNS, ROOT, runs_dir, world_state, write_iteration

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SHA_A = "a" * 64


def spatial_sources() -> list[dict]:
    return [
        {"source_id": "rs_layer", "publisher": "Prithvi layer", "source_type": "remote_sensing_foundation",
         "incentive_bias": "low_neutral", "cui_bono_note": "Model output computed in repo."},
        {"source_id": "cv_det", "publisher": "SAM 3 counts", "source_type": "cv_inference",
         "incentive_bias": "low_neutral", "cui_bono_note": "Calibrated detector counts."},
    ]


def layer(iter_id: str = "iter_001", res: int = 8, checksum: str = SHA_A) -> dict:
    return {
        "geoparquet_path": f"runs/{iter_id}/01_spatial_state.geoparquet",
        "checksum_sha256": checksum,
        "h3_resolution": res,
        "h3_index_column": f"h3_res{res}",
        "crs": "EPSG:4326",
        "hex_count": 3,
        "coverage_area_km2": 2.2,
        "layer_columns": ["area_km2", "cv_rooftop_solar_array_count"],
        "source_id": "rs_layer",
    }


def inventory(**kw) -> dict:
    inv = {
        "asset_class": "rooftop_solar_array",
        "detection_model": "mock_calibrated[sam3]",
        "imagery_vintage": "2025",
        "spatial_aggregation": "h3_hex",
        "h3_resolution": 8,
        "estimated_count": 120.0,
        "count_ci": {"lower": 100.0, "upper": 140.0, "level": 0.95},
        "estimated_usable_capacity": 780.0,
        "capacity_unit": "kW_dc",
        "capacity_ci": {"lower": 650.0, "upper": 910.0},
        "validation_precision": 0.9,
        "validation_recall": 0.8,
        "source_id": "cv_det",
    }
    inv.update(kw)
    return inv


def spatial_world_state(status: str = "audited", iter_id: str = "iter_001") -> dict:
    ws = world_state(iter_id, status=status)
    ws["sources"] += spatial_sources()
    ws["spatial_layer"] = layer(iter_id)
    ws["cv_asset_inventories"] = [inventory()]
    return ws


# --------------------------------------------------------------------------- contract rules
def test_valid_spatial_payload():
    m = WorldStateContract.model_validate(spatial_world_state())
    assert m.spatial_layer.h3_resolution == 8
    assert m.cv_asset_inventories[0].count_ci.level == 0.95


def test_fields_are_optional():
    m = WorldStateContract.model_validate(world_state())
    assert m.spatial_layer is None and m.cv_asset_inventories == []


@pytest.mark.parametrize("mutate,msg", [
    (lambda i: i.update(estimated_count=200.0), "outside count_ci"),
    (lambda i: i.update(estimated_usable_capacity=1000.0), "outside capacity_ci"),
    (lambda i: i.update(count_ci={"lower": 150.0, "upper": 100.0}), "cannot exceed upper"),
    (lambda i: i.pop("capacity_ci"), "must be given together"),
    (lambda i: i.update(h3_resolution=None), "needs h3_resolution"),
])
def test_ci_and_capacity_rules(mutate, msg):
    ws = spatial_world_state()
    mutate(ws["cv_asset_inventories"][0])
    with pytest.raises(ValidationError, match=msg):
        WorldStateContract.model_validate(ws)


def test_h3_resolution_must_match_layer():
    ws = spatial_world_state()
    ws["cv_asset_inventories"][0]["h3_resolution"] = 9
    with pytest.raises(ValidationError, match="does not match spatial_layer"):
        WorldStateContract.model_validate(ws)


def test_h3_hex_requires_spatial_layer():
    ws = spatial_world_state()
    del ws["spatial_layer"]
    with pytest.raises(ValidationError, match="no spatial_layer"):
        WorldStateContract.model_validate(ws)
    ws["cv_asset_inventories"][0].update(spatial_aggregation="region_total", h3_resolution=None)
    WorldStateContract.model_validate(ws)  # region totals need no layer


def test_audited_precision_gate():
    ws = spatial_world_state()
    ws["cv_asset_inventories"][0]["validation_precision"] = MIN_AUDITED_CV_PRECISION - 0.01
    with pytest.raises(ValidationError, match="validation_precision"):
        WorldStateContract.model_validate(ws)
    ws["epistemic_status"] = "raw"
    WorldStateContract.model_validate(ws)  # raw drafts may carry a weak detector
    ws["epistemic_status"] = "audited"
    ws["cv_asset_inventories"][0]["validation_precision"] = MIN_AUDITED_CV_PRECISION
    WorldStateContract.model_validate(ws)  # exactly 0.70 passes


@pytest.mark.parametrize("source_id", ["rs_layer", "cv_det"])
def test_model_sources_barred_from_hard_invariants(source_id):
    ws = spatial_world_state(status="raw")
    ws["hard_invariants"]["solar_kw"] = {"min": 0, "max": 1, "source_id": source_id}
    with pytest.raises(ValidationError, match="Move it to uncertain_priors"):
        WorldStateContract.model_validate(ws)


def test_new_source_ids_must_exist():
    ws = spatial_world_state()
    ws["spatial_layer"]["source_id"] = "nope"
    with pytest.raises(ValidationError, match="spatial_layer references unknown"):
        WorldStateContract.model_validate(ws)
    ws = spatial_world_state()
    ws["cv_asset_inventories"][0]["source_id"] = "nope"
    with pytest.raises(ValidationError, match="references unknown source_id 'nope'"):
        WorldStateContract.model_validate(ws)


def test_layer_path_pattern_and_columns():
    ws = spatial_world_state()
    ws["spatial_layer"]["geoparquet_path"] = "runs/iter_001/other.geoparquet"
    with pytest.raises(ValidationError):
        WorldStateContract.model_validate(ws)
    ws = spatial_world_state()
    ws["spatial_layer"]["h3_resolution"] = 16
    with pytest.raises(ValidationError):
        WorldStateContract.model_validate(ws)
    ws = spatial_world_state()
    ws["spatial_layer"]["layer_columns"].append("h3_res8")
    with pytest.raises(ValidationError, match="must not repeat"):
        WorldStateContract.model_validate(ws)


# --------------------------------------------------------------------------- pipelines (tmp dir only)
geo = pytest.importorskip("engine.geo.h3_grid_builder", reason="h3/geopandas not installed")
vision = pytest.importorskip("engine.vision.asset_extractor")
ingest_mod = pytest.importorskip("engine.geo.ingest_spatial_cv")


def _raw_iteration(repo, n="009"):
    """A raw C1 world state with a correct dataset checksum, in a tmp repo root."""
    d = write_iteration(repo, n, stages=())
    ws = world_state(f"iter_{n}", status="raw")
    ws["checksum_sha256"] = hashlib.sha256((d / "01_dataset.parquet").read_bytes()).hexdigest()
    (d / "01_world_state.json").write_text(json.dumps(ws, indent=2))
    return d


def test_grid_builder_is_deterministic(tmp_path):
    a = geo.build_spatial_layer(tmp_path / "a", "009")
    b = geo.build_spatial_layer(tmp_path / "b", "009")
    assert a == b  # includes the file SHA-256
    pa = tmp_path / "a" / a.geoparquet_path
    pb = tmp_path / "b" / b.geoparquet_path
    assert geo.logical_content_sha256(pa) == geo.logical_content_sha256(pb)
    assert a.h3_resolution == 8 and a.hex_count > 500 and a.h3_index_column == "h3_res8"


def test_logical_hash_survives_reencoding(tmp_path):
    import pyarrow.parquet as pq

    spec = geo.build_spatial_layer(tmp_path, "009")
    src = tmp_path / spec.geoparquet_path
    other = tmp_path / "reencoded.parquet"
    pq.write_table(pq.read_table(src).replace_schema_metadata(None), other, compression="zstd")
    assert geo.sha256_file(src) != geo.sha256_file(other)
    assert geo.logical_content_sha256(src) == geo.logical_content_sha256(other)


def test_mock_extractor_fast_deterministic_and_valid():
    gdf = geo.build_grid_frame()
    args = (gdf["h3_res8"].tolist(), gdf["area_km2"].to_numpy(), gdf["cv_holdout"].to_numpy())
    t0 = time.perf_counter()
    r1 = vision.extract_mock_calibrated(*args, res=8, seed=7)
    elapsed = time.perf_counter() - t0
    r2 = vision.extract_mock_calibrated(*args, res=8, seed=7)
    assert elapsed < 2.0
    assert [i.model_dump() for i in r1.inventories] == [i.model_dump() for i in r2.inventories]
    for inv in r1.inventories:
        assert inv.count_ci.contains(inv.estimated_count) and inv.count_ci.level == 0.95
        assert inv.validation_precision >= MIN_AUDITED_CV_PRECISION
    blob = json.dumps([i.model_dump() for i in r1.inventories])
    assert len(blob) < 5000  # aggregates only: no imagery, tiles or per-hex rows in JSON
    assert set(r1.hex_columns) == {vision.count_column(p.asset_class) for p in vision.MOCK_PROFILES}


def test_adapters_never_download(tmp_path, monkeypatch):
    for cls in vision.ADAPTERS.values():
        monkeypatch.delenv(cls.weights_env, raising=False)
        with pytest.raises(vision.WeightsUnavailableError, match="never downloads"):
            cls().load()
        with pytest.raises(vision.WeightsUnavailableError, match="does not exist"):
            cls(tmp_path / "missing").load()


def test_ingest_smoke_and_c1_gate(repo):
    _raw_iteration(repo)
    r = ingest_mod.ingest(repo, "009")
    assert r.passed, r.errors
    ws = json.loads((runs_dir(repo) / "iter_009/01_world_state.json").read_text())
    assert ws["epistemic_status"] == "raw"
    assert {s["source_type"] for s in ws["sources"]} >= {"remote_sensing_foundation", "cv_inference"}
    assert len(ws["cv_asset_inventories"]) == 3
    # Audited copy passes too (all mock detectors clear the 0.70 gate).
    ws["epistemic_status"] = "audited"
    (runs_dir(repo) / "iter_009/01_world_state.json").write_text(json.dumps(ws))
    assert lineage.validate_stage(repo, "c1", "009", require_audited=True).errors == []


def test_ingest_refuses_sealed_or_audited(repo):
    d = _raw_iteration(repo)
    ws = json.loads((d / "01_world_state.json").read_text())
    ws["epistemic_status"] = "audited"
    (d / "01_world_state.json").write_text(json.dumps(ws))
    with pytest.raises(ingest_mod.IngestRefused, match="only raw"):
        ingest_mod.ingest(repo, "009")
    (d / "MANIFEST.sha256").write_text("")
    with pytest.raises(ingest_mod.IngestRefused, match="sealed"):
        ingest_mod.ingest(repo, "009")


def test_c1_missing_or_mismatched_geoparquet(repo):
    _raw_iteration(repo)
    assert ingest_mod.ingest(repo, "009").passed
    gp = runs_dir(repo) / "iter_009/01_spatial_state.geoparquet"
    good = gp.read_bytes()
    gp.write_bytes(good + b"tampered")
    assert any("Spatial layer checksum mismatch" in e for e in lineage.validate_stage(repo, "c1", "009").errors)
    gp.unlink()
    assert any("Missing spatial layer" in e for e in lineage.validate_stage(repo, "c1", "009").errors)
    gp.write_bytes(good)
    ws_path = runs_dir(repo) / "iter_009/01_world_state.json"
    ws = json.loads(ws_path.read_text())
    bad = copy.deepcopy(ws)
    bad["spatial_layer"]["hex_count"] += 1
    ws_path.write_text(json.dumps(bad))
    assert any("rows but spatial_layer.hex_count" in e for e in lineage.validate_stage(repo, "c1", "009").errors)
    bad = copy.deepcopy(ws)
    bad["spatial_layer"]["layer_columns"].append("not_a_column")
    ws_path.write_text(json.dumps(bad))
    assert any("missing declared columns" in e for e in lineage.validate_stage(repo, "c1", "009").errors)


def test_c1_layer_path_must_be_own_iteration(repo):
    _raw_iteration(repo)
    assert ingest_mod.ingest(repo, "009").passed
    ws_path = runs_dir(repo) / "iter_009/01_world_state.json"
    ws = json.loads(ws_path.read_text())
    ws["spatial_layer"]["geoparquet_path"] = "runs/iter_001/01_spatial_state.geoparquet"
    ws_path.write_text(json.dumps(ws))
    assert any("own iteration" in e for e in lineage.validate_stage(repo, "c1", "009").errors)


# --------------------------------------------------------------------------- regression (read-only)
COMMITTED = [n for n in lineage.list_iterations(ROOT) if 1 <= int(n) <= 7]


@pytest.mark.parametrize("n", COMMITTED)
def test_committed_world_states_still_validate_unchanged(n):
    path = RUNS / f"iter_{n}" / "01_world_state.json"
    before = path.read_bytes()
    raw = json.loads(before)
    m = WorldStateContract.model_validate(raw)
    assert m.spatial_layer is None and m.cv_asset_inventories == []
    assert m.model_dump(exclude_unset=True) == raw  # round trip adds and drops nothing
    assert lineage.validate_stage(ROOT, "c1", n, require_audited=True).errors == []
    assert path.read_bytes() == before  # nothing was written
