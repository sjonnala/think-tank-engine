"""Tests for urban_idle_asset_sharing iter_003 (parcel-level contracting, metered settlement, liability layers)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from domains.urban_idle_asset_sharing.pipelines.ingest import ingest_iter_001 as ing
from domains.urban_idle_asset_sharing.pipelines.sim import coalition_game as cg
from domains.urban_idle_asset_sharing.pipelines.sim import core_projection as cp
from domains.urban_idle_asset_sharing.pipelines.sim import sim_iter_001 as s1
from domains.urban_idle_asset_sharing.pipelines.sim import sim_iter_003 as s3
from engine.gates import lineage, registry
from engine.geo.h3_grid_builder import logical_content_sha256, write_layer

ROOT = Path(__file__).resolve().parent.parent
DOMAIN = "urban_idle_asset_sharing"
RUNS = ROOT / "domains" / DOMAIN / "runs"
LV = {"peak_coincidence_penalty_weight": 1.0, "municipal_waiver_usd_per_renter_kwh": 0.05, "reserve_ruin_target": 0.05,
      "metered_payout_holdback_share": 0.25, "installer_feeder_share_cap": 0.35}
N_AUDIT = 40  # feeders used by the heavier per-parcel audits (keeps the test fast)


@pytest.fixture(scope="module")
def world():
    return s1.load_world("003")


@pytest.fixture(scope="module")
def ctx(world):
    d = s1.make_draw(world, 1001)
    ex = s3.make_extra(world, d)
    r = s3.evaluate(world, d, ex, LV, s1.LAMBDA_DESIGN)
    return r


def _sub(c, n=N_AUDIT):
    """Plan players and feeder params restricted to the first n feeders."""
    pl = c.plan_pl
    f = lambda a: a[:, :n]  # noqa: E731
    sub_pl = cg.Players(f(pl.g), f(pl.b), f(pl.lD), f(pl.lE), pl.cls, f(pl.vkw))
    fd = c.fd_plan
    kw = {}
    for k in ("p_day", "p_eve", "p_exp", "admin", "wheel", "prem", "peak_kw", "rating_kw", "rev_limit_kw", "lem_total", "kappa", "rho"):
        val = np.asarray(getattr(fd, k))
        kw[k] = val[..., :n] if val.ndim and val.shape[-1] == len(c.world.feeders) else val
    from dataclasses import replace
    return sub_pl, replace(fd, **kw), c.eq.active[:n]


# --------------------------------------------------------------------------- D1 payout rule (CLAIM-1)
def test_marginal_rule_efficiency_symmetry_dummy(ctx):
    c = ctx["_ctx"]
    F = len(c.world.feeders)
    allm = (c.eq.active * (1 << np.arange(s3.N))).sum(-1)
    assert np.allclose(c.eq.x.sum(-1), c.eq.v[np.arange(F), allm], atol=1e-9)
    assert (c.eq.x >= c.eq.standalone - 1e-9)[c.eq.active].all()
    pl, fd, act = _sub(c)
    aug = s1._augment(pl.masked(act[None]), lambda a: np.concatenate([a[..., :7], a[..., 7:8] / 2, a[..., 7:8] / 2,
                                                                       np.zeros_like(a[..., :1])], -1))
    aug.cls = np.array(list(s1.CLS[:7]) + [cg.CLS_M] * 3)
    act_aug = np.concatenate([act[:, :7], np.repeat(act[:, 7:8], 2, 1), np.ones((act.shape[0], 1), bool)], 1)
    x, _, _ = s3.marginal_payouts(aug, fd, act_aug)
    assert np.abs(x[:, 9]).max() <= 1e-9
    assert np.abs(np.where(act[:, 7], x[:, 7] - x[:, 8], 0.0)).max() <= 1e-9


def test_k_sybil_three_way_split_never_gains(ctx):
    c = ctx["_ctx"]
    pl, fd, act = _sub(c)
    x, _, _ = s3.marginal_payouts(pl, fd, act)
    apl = pl.masked(act[None])
    for j in range(s3.N):
        sp = s3._split(apl, j)
        actj = np.concatenate([act[:, :j], np.repeat(act[:, j:j + 1], 3, 1), act[:, j + 1:]], 1)
        xs, _, _ = s3.marginal_payouts(sp, fd, actj)
        gain = np.where(act[:, j], xs[:, j:j + 3].sum(-1) - x[:, j], 0.0)
        assert gain.max() <= 1e-6, (j, gain.max())


def test_k_withhold_capacity_reduction_never_gains(ctx):
    c = ctx["_ctx"]
    pl, fd, act = _sub(c)
    x, _, _ = s3.marginal_payouts(pl, fd, act)
    apl = pl.masked(act[None])
    for a in (0.5, 0.75, 0.9, 0.99):
        for j in range(s3.N):
            xw, _, _ = s3.marginal_payouts(s3._scale(apl, j, a), fd, act)
            assert np.where(act[:, j], xw[:, j] - x[:, j], 0.0).max() <= 1e-6, (a, j)


def test_core_projected_shapley_is_in_core_but_pays_splitters():
    """The D1 design trade-off on a small game: projecting Shapley onto the core reaches the core exactly."""
    rng = np.random.default_rng(4)
    n = 5
    v = rng.normal(size=2 ** n)
    v[0] = 0.0
    v[-1] = 6.0
    x, eps = cp.project_core(cg.shapley_from_values(v), v)
    A = cp.coalition_rows(n)
    assert abs(x.sum() - v[-1]) < 1e-9
    assert (A @ x - (v[1:-1] - eps)).min() >= -1e-9


# --------------------------------------------------------------------------- CLAIM-2 parcel-level core
def test_parcel_core_measured_at_registered_parcel_level(ctx):
    c = ctx["_ctx"]
    F = len(c.world.feeders)
    allm = (c.eq.active * (1 << np.arange(s3.N))).sum(-1)
    exc = c.eq.v - c.eq.x @ cg.subset_masks(s3.N).T
    sub = (cg.subset_masks(s3.N) @ (1 << np.arange(s3.N))).astype(int)
    inside = (sub[None, :] & ~allm[:, None]) == 0
    share = float(((np.where(inside, exc, -np.inf).max(-1) <= 1e-6) | ~c.coalition).mean())
    assert 0.0 <= share <= 1.0
    res = json.loads((RUNS / "iter_003" / "03_sim_results.json").read_text())
    line = next(a for a in res["anomalies"] if a.startswith("[CLAIM-2]"))
    m = re.search(r"min over seeds ([0-9.]+) of feeder games \(threshold 0\.95 in every seed\)", line)
    assert m, line
    if float(m.group(1)) < 0.95:          # K_core below threshold must fail the claim, never be waved through
        assert line.startswith("[CLAIM-2] FAIL") and "K_core" in line and "(FAIL)" in line
    assert share >= float(m.group(1)) - 1e-12  # seed 1001 is one of the 64 seeds behind the reported minimum


# --------------------------------------------------------------------------- CLAIM-3 settlement and liability
def test_metered_settlement_shortfall_never_draws_the_account():
    gain = np.full((3, 12), 100.0)
    low = gain * 0.4   # metered gain far below plan (obstructed roofs)
    claims = np.zeros((3, 12))
    for g in (gain, low):
        _, final, mb, _ = s3.account(g, claims, np.zeros(3), 0.25)
        assert (mb >= -1e-9).all() and np.allclose(final, 0.0)
    claims[:, 4] = 50.0
    _, _, mb, t_star = s3.account(low, claims, np.zeros(3), 0.25)
    assert (mb < 0).all() and (t_star < 12).all()       # an unreserved claim beyond the holdback is insolvency
    _, _, mb, _ = s3.account(low, claims, np.full(3, 50.0), 0.25)
    assert (mb >= -1e-9).all()


def test_obstruction_and_liability_tail_solvent_on_seed_1001(ctx):
    assert ctx["tau_feasible"] == 1.0
    for arm in ("SC_CV_LOWER", "SC_CV_OBSTRUCTION", "SC_LIABILITY_TAIL"):
        assert ctx[arm]["reserve_insolvency_rate"] <= LV["reserve_ruin_target"], arm
    # ex-post settlement: the CV arms differ in payouts, not in claims, so they share the central insolvency
    assert ctx["SC_CV_OBSTRUCTION"]["reserve_insolvency_rate"] == ctx["SC_CENTRAL"]["reserve_insolvency_rate"]


def test_liability_layers_cluster_retention_and_cap(world):
    d = s1.make_draw(world, 1002)
    F = len(world.feeders)
    b = np.full(F, 400.0)
    u = np.zeros((F, 12))   # no ordinary claims
    sev = np.ones((F, 12, s1.MAX_EVENTS))
    pool0, ex0 = s3.liability(u, sev, b, d.pr, False, 0.35, 1e6)
    assert pool0.sum() == 0.0 and ex0.sum() == 0.0
    pool, ex = s3.liability(u, sev, b, d.pr, True, 0.6, 1e6)
    ded, med = d.pr["liability_deductible_per_claim_usd"], d.pr["liability_claim_severity_median_usd"]
    assert np.allclose(pool[:, s3.CLUSTER_ONSET], min(4 * med, ded))
    assert np.allclose(ex[:, s3.CLUSTER_ONSET], max(4 * med - ded, 0.0))
    pool_c, ex_c = s3.liability(u, sev, b, d.pr, True, 0.35, 1e6)
    assert (pool_c + ex_c).sum() < (pool + ex).sum()       # the installer share cap shrinks the cluster loss


def test_credit_suspension_does_not_trigger_insolvency(ctx):
    c = ctx["_ctx"]
    met, gain, _ = s3.actual(c, "SC_CENTRAL", credit_from=s3.CREDIT_ONSET)
    assert met["reserve_insolvency_rate"] == ctx["SC_CENTRAL"]["reserve_insolvency_rate"]
    assert met["coalition_gain_usd_per_feeder_day"] < ctx["SC_CENTRAL"]["coalition_gain_usd_per_feeder_day"]


def test_grid_charging_net_out_and_peak_credit_in_j(ctx):
    c = ctx["_ctx"]
    base = {"sq": {"SC_CENTRAL": {"J": 0.0}}, "central": ctx["SC_CENTRAL"]}
    g = s3.grid_charging(c, base)
    assert g["credit_leakage_metered_usd_per_feeder_day"] == 0.0
    assert g["credit_leakage_unmetered_usd_per_feeder_day"] > 0.0
    assert g["J_unmetered"] > g["J"]
    assert ctx["SC_CENTRAL"]["peak_credit_transfer_usd_per_feeder_day"] > 0.0  # booked as a cost in J (w_pk = 1)


def test_meter_inflation_submeter_removes_leakage(ctx):
    c = ctx["_ctx"]
    m = s3.meter_inflation(c, {"sq": {"SC_CENTRAL": {"J": 0.0}}, "central": ctx["SC_CENTRAL"]})
    assert m["credit_leakage_submeter_usd_per_feeder_day"] == 0.0
    assert m["credit_leakage_unmitigated_usd_per_feeder_day"] > 0.0
    assert m["credit_leakage_household_cap_usd_per_feeder_day"] <= m["credit_leakage_unmitigated_usd_per_feeder_day"] + 1e-12


# --------------------------------------------------------------------------- spatial layer, gates, registry
def test_h3_geoparquet_iter_003_deterministic(tmp_path):
    import geopandas as gpd

    gdf1, _ = ing.build_spatial_frame()
    gdf2, _ = ing.build_spatial_frame()
    a = write_layer(gdf1, tmp_path / "a", "003", ing.RES, ing.LAYER_SOURCE_ID, DOMAIN)
    b = write_layer(gdf2, tmp_path / "b", "003", ing.RES, ing.LAYER_SOURCE_ID, DOMAIN)
    pa, pb = tmp_path / "a" / a.geoparquet_path, tmp_path / "b" / b.geoparquet_path
    assert logical_content_sha256(pa) == logical_content_sha256(pb)   # same machine
    gen = gpd.read_parquet(pa)
    com = gpd.read_parquet(RUNS / "iter_003" / "01_spatial_state.geoparquet")
    assert list(gen.columns) == list(com.columns) and len(gen) == len(com) == 715
    for col in ("h3_res8", "cv_holdout", ing.FEEDER_COLUMN, ing.IRRADIANCE_COLUMN,
                "cv_commercial_flat_roof_count", "cv_surface_parking_lot_count"):
        assert (gen[col].to_numpy() == com[col].to_numpy()).all(), col
    for col in ("centroid_lat", "centroid_lon", "area_km2"):
        assert np.allclose(gen[col].to_numpy(), com[col].to_numpy(), atol=1e-10, rtol=0.0), col
    assert gen.geometry.geom_equals_exact(com.geometry, tolerance=1e-10).all()


def test_iter_003_upstream_gates_pass():
    for stage in ("c1", "c2"):
        r = lineage.validate_stage(ROOT, stage, "003", require_audited=(stage == "c1"), domain=DOMAIN)
        assert r.passed, (stage, r.errors)
    spec = lineage.load_stage(ROOT, "c2", "003", DOMAIN)
    prev = lineage.load_stage(ROOT, "c4", "002", DOMAIN)
    assert {s.parameter for s in prev.next_iter_shocks} <= {s.parameter for s in spec.shock_integration}


def test_registry_matches_iter_003_seal_state():
    entry = next(d for d in registry.load_registry(ROOT).domains if d.slug == DOMAIN)
    assert entry.latest_iter == "iter_003"
    sealed = lineage.is_sealed(ROOT, "003", DOMAIN)
    if sealed:
        assert entry.last_sealed_iter == "iter_003"
        assert lineage.verify_seal(ROOT, "003", allow_audit_override=False, domain=DOMAIN) == []
    else:
        assert entry.last_sealed_iter == "iter_002"
        res = json.loads((RUNS / "iter_003" / "03_sim_results.json").read_text())
        assert any(re.match(r"^\[CLAIM-\d\] FAIL", a) for a in res["anomalies"])
