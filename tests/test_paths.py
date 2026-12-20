"""Canonical + legacy artifact path regexes and in-memory legacy resolution (no artifact rewritten)."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys

import pytest
from pydantic import ValidationError

import lineage
from c1_world_state import SpatialLayerSpec, WorldStateContract
from conftest import RUNS, ROOT, runs_dir, world_state, write_iteration
from engine.gates import paths

CANON_DS = "domains/elder_care_raas/runs/iter_001/01_dataset.parquet"
LEGACY_DS = "runs/iter_001/01_dataset.parquet"
CANON_GP = "domains/elder_care_raas/runs/iter_001/01_spatial_state.geoparquet"
LEGACY_GP = "runs/iter_001/01_spatial_state.geoparquet"

BAD_DATASET_PATHS = [
    "../runs/iter_001/01_dataset.parquet",
    "runs/../runs/iter_001/01_dataset.parquet",
    "domains/elder_care_raas/../x/runs/iter_001/01_dataset.parquet",
    "/runs/iter_001/01_dataset.parquet",
    "/abs/domains/elder_care_raas/runs/iter_001/01_dataset.parquet",
    "C:/domains/elder_care_raas/runs/iter_001/01_dataset.parquet",
    "domains/Elder-Care/runs/iter_001/01_dataset.parquet",      # capitals and hyphen
    "domains/elder.care/runs/iter_001/01_dataset.parquet",      # dot in slug
    "domains//runs/iter_001/01_dataset.parquet",                # empty slug
    "domains/elder_care_raas/runs/iter_1/01_dataset.parquet",   # not 3 digits
    "domains/elder_care_raas/iter_001/01_dataset.parquet",      # missing runs/
    "runs/iter_001/01_dataset.parquet\n",                       # trailing newline
    "runs/iter_001/other.parquet",
]


def _ws(path: str) -> dict:
    ws = world_state()
    ws["dataset_path"] = path
    return ws


def _layer(path: str) -> dict:
    return {
        "geoparquet_path": path, "checksum_sha256": "a" * 64, "h3_resolution": 8,
        "h3_index_column": "h3_res8", "hex_count": 1, "coverage_area_km2": 1.0, "source_id": "census",
    }


# --------------------------------------------------------------------------- regexes
@pytest.mark.parametrize("path", [CANON_DS, LEGACY_DS, "domains/other_domain_2/runs/iter_123/01_dataset.parquet"])
def test_dataset_path_accepts_canonical_and_legacy(path):
    assert WorldStateContract.model_validate(_ws(path)).dataset_path == path


@pytest.mark.parametrize("path", BAD_DATASET_PATHS)
def test_dataset_path_rejects_traversal_absolute_and_bad_slugs(path):
    with pytest.raises(ValidationError):
        WorldStateContract.model_validate(_ws(path))


@pytest.mark.parametrize("path", [CANON_GP, LEGACY_GP])
def test_geoparquet_path_accepts_canonical_and_legacy(path):
    assert SpatialLayerSpec.model_validate(_layer(path)).geoparquet_path == path


@pytest.mark.parametrize("path", [p.replace("01_dataset.parquet", "01_spatial_state.geoparquet")
                                  for p in BAD_DATASET_PATHS if "01_dataset" in p] + [CANON_DS, LEGACY_DS])
def test_geoparquet_path_rejects_traversal_absolute_and_bad_slugs(path):
    with pytest.raises(ValidationError):
        SpatialLayerSpec.model_validate(_layer(path))


# --------------------------------------------------------------------------- resolver
def test_resolver_maps_legacy_to_cartridge(tmp_path):
    r, errs = paths.resolve_recorded_path(tmp_path, LEGACY_DS, iter_num="001", expected_name="01_dataset.parquet")
    assert errs == [] and r.legacy and r.path == tmp_path / "domains/elder_care_raas/runs/iter_001/01_dataset.parquet"
    r2, errs2 = paths.resolve_recorded_path(tmp_path, CANON_DS, iter_num="001", expected_name="01_dataset.parquet")
    assert errs2 == [] and not r2.legacy and r2.path == r.path


@pytest.mark.parametrize("recorded,needle", [
    ("runs/iter_002/01_dataset.parquet", "own iteration"),
    ("domains/other/runs/iter_001/01_dataset.parquet", "domain 'other'"),
    ("domains/Bad-Slug/runs/iter_001/01_dataset.parquet", "malformed domain slug"),
    ("../runs/iter_001/01_dataset.parquet", "'..'"),
    ("/etc/passwd", "relative"),
    ("runs\\iter_001\\01_dataset.parquet", "relative"),
    ("runs/iter_001/01_world_state.json", "own iteration"),
])
def test_resolver_rejections(tmp_path, recorded, needle):
    r, errs = paths.resolve_recorded_path(tmp_path, recorded, iter_num="001", expected_name="01_dataset.parquet")
    assert r is None and any(needle in e for e in errs), errs


@pytest.mark.parametrize("slug", ["", "Elder", "elder-care", "a/b", "..", "x y"])
def test_check_slug_rejects(slug):
    with pytest.raises(paths.DomainError):
        paths.check_slug(slug)


# --------------------------------------------------------------------------- C1 gate, no mutation
def _snapshot(d):
    return {p.name: p.read_bytes() for p in sorted(d.iterdir()) if p.is_file()}


@pytest.mark.parametrize("recorded", [LEGACY_DS, CANON_DS])
def test_c1_resolves_dataset_path_in_memory_without_rewriting(repo, recorded):
    ws = world_state()
    ws["dataset_path"] = recorded
    ws["checksum_sha256"] = hashlib.sha256(b"PAR1-fake-parquet-001").hexdigest()  # conftest's fake parquet
    d = write_iteration(repo, stages=("c1",), c1=ws)
    before = _snapshot(d)
    assert lineage.validate_stage(repo, "c1", "001", require_audited=True).errors == []
    assert lineage.iteration_status(repo, "001")["stages"]["c1"]["passed"]
    assert _snapshot(d) == before
    assert json.loads((d / "01_world_state.json").read_text())["dataset_path"] == recorded


def test_c1_rejects_foreign_domain_and_cross_iteration(repo):
    ws = world_state()
    ws["dataset_path"] = "domains/other_domain/runs/iter_001/01_dataset.parquet"
    write_iteration(repo, stages=("c1",), c1=ws)
    assert any("domain 'other_domain'" in e for e in lineage.validate_stage(repo, "c1", "001").errors)
    ws = world_state("iter_002")
    ws["dataset_path"] = "domains/elder_care_raas/runs/iter_001/01_dataset.parquet"
    write_iteration(repo, "002", stages=("c1",), c1=ws)
    assert any("own iteration" in e for e in lineage.validate_stage(repo, "c1", "002").errors)


def test_c1_resolves_legacy_geoparquet_path_without_rewriting(repo):
    pytest.importorskip("engine.geo.h3_grid_builder", reason="h3/geopandas not installed")
    from engine.geo import ingest_spatial_cv

    d = write_iteration(repo, "009", stages=())
    ws = world_state("iter_009", status="raw")
    ws["checksum_sha256"] = hashlib.sha256((d / "01_dataset.parquet").read_bytes()).hexdigest()
    (d / "01_world_state.json").write_text(json.dumps(ws, indent=2))
    assert ingest_spatial_cv.ingest(repo, "009").passed
    raw = json.loads((d / "01_world_state.json").read_text())
    assert raw["spatial_layer"]["geoparquet_path"] == "domains/elder_care_raas/runs/iter_009/01_spatial_state.geoparquet"
    # Rewrite the pointer to the legacy form (as a pre-cartridge world state would have it).
    raw["spatial_layer"]["geoparquet_path"] = "runs/iter_009/01_spatial_state.geoparquet"
    (d / "01_world_state.json").write_text(json.dumps(raw, indent=2))
    before = _snapshot(d)
    assert lineage.validate_stage(repo, "c1", "009").errors == []
    assert _snapshot(d) == before


def test_committed_world_states_keep_legacy_paths_and_bytes():
    """Every pre-cartridge world state (iter_001-008) records the legacy form; later ones (written after the
    engine/domains split, from iter_009) record the canonical form. All still pass C1 with the bytes unchanged."""
    for n in lineage.list_iterations(ROOT):
        path = RUNS / f"iter_{n}" / "01_world_state.json"
        before = path.read_bytes()
        expected = (f"runs/iter_{n}/01_dataset.parquet" if int(n) <= 8
                    else f"domains/elder_care_raas/runs/iter_{n}/01_dataset.parquet")
        assert json.loads(before)["dataset_path"] == expected
        assert lineage.validate_stage(ROOT, "c1", n, require_audited=True).errors == []
        assert path.read_bytes() == before


# --------------------------------------------------------------------------- CLI
def _cli(*args, root=None):
    env = dict(os.environ)
    if root is not None:
        env["THINK_TANK_ROOT"] = str(root)
    return subprocess.run([sys.executable, str(ROOT / "engine" / "gates" / "validate.py"), *args],
                          capture_output=True, text=True, env=env)


def test_cli_rejects_malformed_domain():
    for bad in ("Elder", "../x", "a/b"):
        r = _cli("--domain", bad, "status", "001")
        assert r.returncode == 1 and "invalid domain slug" in r.stdout


def test_cli_domain_flag_and_ranges(repo):
    write_iteration(repo, "001")
    r = _cli("--domain=elder_care_raas", "c3", "001", root=repo)
    assert r.returncode == 0 and "domains/elder_care_raas/runs/iter_001/03_sim_results.json" in r.stdout
    r = _cli("all", "001..002", root=repo)
    assert r.returncode == 1  # iter_002 is missing
    assert r.stdout.count("[PASS]") == 4 and "Missing artifact: domains/elder_care_raas/runs/iter_002/" in r.stdout
    r = _cli("--domain", "other_domain", "c1", "001", root=repo)
    assert r.returncode == 1 and "domains/other_domain/runs/iter_001" in r.stdout


def test_historical_import_paths_are_the_same_objects():
    import c1_world_state
    import claim_gates
    from contracts import lineage as contracts_lineage
    from contracts.c3_sim_results import SimResultsContract
    from engine.contracts.c1_world_state import WorldStateContract as W
    from engine.contracts.c3_sim_results import SimResultsContract as S
    from engine.gates import claim_gates as cg
    from engine.gates import lineage as eng_lineage

    assert c1_world_state.WorldStateContract is W and SimResultsContract is S
    assert lineage is eng_lineage and contracts_lineage is eng_lineage
    assert claim_gates is cg and lineage.check_claim_gates is cg.check_claim_gates
    assert lineage.UNVERIFIED_CLAUSE_RE is cg.UNVERIFIED_CLAUSE_RE
    ws = copy.deepcopy(world_state())
    assert W.model_validate(ws).run_id == "iter_001"
    assert runs_dir(ROOT) == RUNS
