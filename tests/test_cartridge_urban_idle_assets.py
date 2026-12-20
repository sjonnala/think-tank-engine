"""Tests for the urban_idle_asset_sharing cartridge (Shapley archetype + H3 GeoParquet + mock SAM 3 CV)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from domains.urban_idle_asset_sharing.pipelines.ingest import ingest_iter_001 as ing
from domains.urban_idle_asset_sharing.pipelines.sim import coalition_game as cg
from domains.urban_idle_asset_sharing.pipelines.sim import sim_iter_001 as s1
from domains.urban_idle_asset_sharing.pipelines.sim import sim_iter_002 as s2
from engine.gates import lineage, registry, release_blockers
from engine.geo.h3_grid_builder import logical_content_sha256, write_layer
from engine.mechanisms import ARCHETYPES, ShapleyAllocation

ROOT = Path(__file__).resolve().parent.parent
DOMAIN = "urban_idle_asset_sharing"
DOMAIN_DIR = ROOT / "domains" / DOMAIN


# --------------------------------------------------------------------------- Shapley allocator
def _glove_like(players):
    """A small game with a dummy ('d'), two symmetric players ('a', 'b') and a complement ('c')."""
    def v(s):
        left = ("a" in s) + ("b" in s)
        return float(min(left, 1 if "c" in s else 0) * 10 + 2 * left)
    return v


def test_allocator_satisfies_protocol():
    alloc = cg.ShapleyAllocator()
    assert isinstance(alloc, ShapleyAllocation)
    assert ARCHETYPES["shapley"] is ShapleyAllocation


@pytest.mark.parametrize("exact_max", [12, 0])  # exact enumeration and seeded permutation sampling
def test_shapley_axioms_exact_and_sampled(exact_max):
    players = ["a", "b", "c", "d"]
    v = _glove_like(players)
    phi = cg.ShapleyAllocator(exact_max=exact_max, n_permutations=4000, seed=3).allocate(players, v)
    assert math.isclose(sum(phi.values()), v(frozenset(players)), abs_tol=1e-9)  # efficiency (exact for both)
    assert phi["d"] == 0.0                                                        # dummy
    if exact_max:
        assert math.isclose(phi["a"], phi["b"], abs_tol=1e-12)                    # symmetry
        assert math.isclose(phi["c"], 20 / 3, abs_tol=1e-9)  # c adds 10 unless it precedes both a and b
    else:
        assert abs(phi["a"] - phi["b"]) < 0.3


def test_vectorized_shapley_matches_generic():
    rng = np.random.default_rng(0)
    n = 5
    v = rng.normal(size=2 ** n)
    v[0] = 0.0
    phi_vec = cg.shapley_from_values(v)
    names = [str(i) for i in range(n)]
    idx = lambda s: sum(1 << int(p) for p in s)  # noqa: E731
    phi_gen = cg.ShapleyAllocator().allocate(names, lambda s: v[idx(s)])
    assert np.allclose(phi_vec, [phi_gen[p] for p in names], atol=1e-12)
    assert math.isclose(phi_vec.sum(), v[-1], abs_tol=1e-12)


# --------------------------------------------------------------------------- the feeder game
@pytest.fixture(scope="module")
def world():
    return s1.load_world("002")


@pytest.fixture(scope="module")
def draw(world):
    return s1.make_draw(world, 1001)


def _plan(world, draw, levers, rule):
    pl = s1.build_players(world, draw, s1.plan_multiplier(world, rule, len(world.feeders)))
    fd = s1.feeder_params(world, draw, levers, s1.LAMBDA_DESIGN)
    return pl, fd


LV2 = s2.internal({"peak_coincidence_penalty_weight": 1.0, "municipal_waiver_usd_per_renter_kwh": 0.05,
                   "reserve_ruin_target": 0.05})


def test_energy_part_is_an_lp_game_with_nonempty_core(world, draw):
    """With fees switched off, the Owen dual-price allocation sums to v(N) and lies in the class core."""
    rule = s2.RULE
    pl, fd = _plan(world, draw, LV2, rule)
    from dataclasses import replace
    fd0 = replace(fd, admin=0.0)
    cl = cg.class_aggregate(pl)
    v_c = cg.values(cl, fd0, rule, cg.subset_masks(4)).mean(0)
    owen = cg.owen_allocation(cl, fd0, rule)
    assert np.allclose(owen.sum(-1), v_c[:, -1], atol=1e-6)
    assert (cg.max_excess(owen, v_c) <= 1e-6).mean() == 1.0


def test_core_anchored_payout_in_class_core(world, draw):
    rule = s2.RULE
    pl, fd = _plan(world, draw, LV2, rule)
    eq = cg.opt_out_equilibrium(pl, fd, rule)
    cl = cg.class_aggregate(pl.masked(eq.active[None]))
    v_c = cg.values(cl, fd, rule, cg.subset_masks(4)).mean(0)
    x_c = np.stack([(eq.phi * (s1.CLS == c)).sum(-1) for c in range(4)], -1)
    coal = eq.active.sum(-1) >= 2
    assert np.allclose(eq.phi.sum(-1), eq.v_all[:, -1], atol=1e-6)
    assert (cg.max_excess(x_c, v_c)[coal] <= 1e-6).mean() >= 0.95
    assert (eq.phi >= eq.standalone - 1e-9)[eq.active].all()  # individual rationality of enrolled parcels


def test_sybil_split_invariance_class_pools(world, draw):
    rule = s2.RULE
    pl, fd = _plan(world, draw, LV2, rule)
    phi, _ = cg.annual_payouts(pl, fd, rule, want_values=False)
    split = s1._augment(pl, lambda x: np.concatenate([x[..., :1] / 3] * 3 + [x[..., 1:]], -1))
    split.cls = np.array([cg.CLS_W] * 3 + list(s1.CLS[1:]))
    phi_s, _ = cg.annual_payouts(split, fd, rule, want_values=False)
    assert np.allclose(phi_s[:, :3].sum(-1), phi[:, 0], atol=1e-9)
    assert np.allclose(phi_s[:, 3:], phi[:, 1:], atol=1e-9)


def test_iter_001_per_parcel_waiver_rewards_splitting(world):
    """Documents the iter_001 exploit that iter_002 removes: per-parcel waivers pay for sybil splits."""
    d = s1.make_draw(world, 1001)
    lv = {"coalition_inclusion_floor": 0.0, "peak_coincidence_penalty_weight": 0.0,
          "municipal_waiver_usd_per_parcel_day": 2.5, "reserve_ruin_target": 0.05}
    pl, fd = _plan(world, d, lv, s1.RULE)
    phi, _ = cg.annual_payouts(pl, fd, s1.RULE)
    split = s1._augment(pl, lambda x: np.concatenate([x[..., :1] / 3] * 3 + [x[..., 1:]], -1))
    split.cls = np.array([cg.CLS_W] * 3 + list(s1.CLS[1:]))
    phi_s, _ = cg.annual_payouts(split, fd, s1.RULE, want_values=False)
    assert (phi_s[:, :3].sum(-1) - phi[:, 0]).max() > 1e-3


def test_dummy_and_twins_get_dummy_and_equal_payouts(world, draw):
    rule = s2.RULE
    pl, fd = _plan(world, draw, LV2, rule)
    aug = s1._augment(pl, lambda x: np.concatenate([x[..., :7], x[..., 7:8] / 2, x[..., 7:8] / 2,
                                                    np.zeros_like(x[..., :1])], -1))
    aug.cls = np.array(list(s1.CLS[:7]) + [cg.CLS_M] * 3)
    phi, _ = cg.annual_payouts(aug, fd, rule, want_values=False)
    assert np.abs(phi[:, 9]).max() == 0.0
    assert np.allclose(phi[:, 7], phi[:, 8], atol=1e-12)


def test_tau_star_bisection_meets_target(world, draw):
    out = s2.evaluate(world, draw, {"peak_coincidence_penalty_weight": 0.5, "municipal_waiver_usd_per_renter_kwh": 0.05,
                                    "reserve_ruin_target": 0.05}, s1.LAMBDA_DESIGN, scenarios=())
    assert out["tau_feasible"] == 1.0
    assert 0.0 <= out["tau_star"] <= 0.95


# --------------------------------------------------------------------------- spatial layer and gates
def test_h3_geoparquet_is_deterministic(tmp_path):
    import geopandas as gpd

    gdf1, res1 = ing.build_spatial_frame()
    gdf2, _ = ing.build_spatial_frame()
    a = write_layer(gdf1, tmp_path / "a", "001", ing.RES, ing.LAYER_SOURCE_ID, DOMAIN)
    b = write_layer(gdf2, tmp_path / "b", "001", ing.RES, ing.LAYER_SOURCE_ID, DOMAIN)
    pa, pb = tmp_path / "a" / a.geoparquet_path, tmp_path / "b" / b.geoparquet_path
    assert a.checksum_sha256 == b.checksum_sha256
    assert logical_content_sha256(pa) == logical_content_sha256(pb)
    assert a.hex_count == 715 and a.h3_resolution == 8
    gen = gpd.read_parquet(pa)
    com = gpd.read_parquet(DOMAIN_DIR / "runs" / "iter_002" / "01_spatial_state.geoparquet")
    assert list(gen.columns) == list(com.columns) and len(gen) == len(com)
    for col in ("h3_res8", "cv_holdout", ing.FEEDER_COLUMN, ing.IRRADIANCE_COLUMN,
                "cv_commercial_flat_roof_count", "cv_surface_parking_lot_count"):
        assert (gen[col].to_numpy() == com[col].to_numpy()).all(), col
    for col in ("centroid_lat", "centroid_lon", "area_km2"):
        assert np.allclose(gen[col].to_numpy(), com[col].to_numpy(), atol=1e-10, rtol=0.0), col
    assert gen.geometry.geom_equals_exact(com.geometry, tolerance=1e-10).all()
    assert all(inv.validation_precision >= 0.70 for inv in res1.inventories)


@pytest.mark.parametrize("n", ["001", "002"])
def test_committed_world_states_pass_audited_c1_with_spatial_layer(n):
    r = lineage.validate_stage(ROOT, "c1", n, require_audited=True, domain=DOMAIN)
    assert r.passed, r.errors
    ws = lineage.load_stage(ROOT, "c1", n, DOMAIN)
    assert ws.spatial_layer is not None and not lineage.check_spatial_layer(ROOT, n, ws, DOMAIN)
    barred = {"projection", "advocacy_or_media", "remote_sensing_foundation", "cv_inference"}
    types = {s.source_id: s.source_type for s in ws.sources}
    assert all(types[m.source_id] not in barred for m in ws.hard_invariants.values())


def test_registry_and_release_blockers_valid():
    assert registry.validate_registry(ROOT) == []
    rb = release_blockers.load(DOMAIN_DIR / "release_blockers.yaml")
    assert set(rb.claims) == {"CLAIM-1", "CLAIM-2", "CLAIM-3"}
    p = rb.parameters["objective_peak_feeder_overload_and_renter_exclusion_shadow_cost_usd"]
    assert p.sanity_check == "shadow_cost" and p.value >= 0.16
    assert release_blockers.enforced_claims_for_iteration(DOMAIN_DIR, "001") == ["CLAIM-1", "CLAIM-2", "CLAIM-3"]


def test_iter_001_is_an_unsealed_diagnostic():
    assert not lineage.is_sealed(ROOT, "001", DOMAIN)
    res = json.loads((DOMAIN_DIR / "runs" / "iter_001" / "03_sim_results.json").read_text())
    assert any(a.startswith("[CLAIM-3] FAIL") for a in res["anomalies"])


def test_iter_002_strict_seal_verifies():
    entry = next(d for d in registry.load_registry(ROOT).domains if d.slug == DOMAIN)
    if entry.last_sealed_iter != "iter_002":
        pytest.skip("iter_002 is not sealed (see reports/urban_idle_asset_sharing_diagnostic.md)")
    assert lineage.verify_seal(ROOT, "002", allow_audit_override=False, domain=DOMAIN) == []
    manifest = (DOMAIN_DIR / "runs" / "iter_002" / "MANIFEST.sha256").read_text()
    assert "01_spatial_state.geoparquet" in manifest
