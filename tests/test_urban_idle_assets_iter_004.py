"""Tests for urban_idle_asset_sharing iter_004 (Owen dual-price parcel allocation, VCG settlement, 24-step liability)."""
from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from domains.urban_idle_asset_sharing.pipelines.ingest import ingest_iter_001 as ing
from domains.urban_idle_asset_sharing.pipelines.sim import coalition_game as cg
from domains.urban_idle_asset_sharing.pipelines.sim import dual_price_game as dp
from domains.urban_idle_asset_sharing.pipelines.sim import sim_iter_001 as s1
from domains.urban_idle_asset_sharing.pipelines.sim import sim_iter_004 as s4
from engine.gates import lineage, registry
from engine.geo.h3_grid_builder import logical_content_sha256, write_layer

ROOT = Path(__file__).resolve().parent.parent
DOMAIN = "urban_idle_asset_sharing"
RUNS = ROOT / "domains" / DOMAIN / "runs"
LV = {"peak_coincidence_penalty_weight": 0.5, "municipal_waiver_usd_per_renter_kwh": 0.05,
      "renter_credit_tenant_onbill_share": 0.5, "metered_payout_holdback_share": 0.25, "reserve_ruin_target": 0.05,
      "city_xol_premium_loading": 1.0, "installer_feeder_share_cap": 0.35, "peak_credit_counterfactual_baseline": 1.0}
NF = 40  # feeders used by the per-parcel audits (keeps the test fast)


@pytest.fixture(scope="module")
def world():
    return s1.load_world("004")


@pytest.fixture(scope="module")
def ctx(world):
    d = s1.make_draw(world, 1001)
    ex = s4.make_extra(world, d)
    return s4.evaluate(world, d, ex, LV, s1.LAMBDA_DESIGN)


def _sub(c, n=NF):
    f = lambda a: a[..., :n, :]  # noqa: E731
    pl = s4._map(c.plan_pl, f, c.plan_pl.cls)
    g = lambda a: np.asarray(a)[..., :n] if np.ndim(a) else a  # noqa: E731
    pr = c.pr_plan
    pr = dp.Prices(pr.eta, *(g(getattr(pr, k)) for k in ("wheel", "u1", "uM", "uR", "uo", "u1g", "usg", "uog", "c_eve", "c_rev")),
                   pr.rc_in, pr.bcf)
    return pl, pr, c.active[:n], c.fee[:n], c.pi[:n]


# --------------------------------------------------------------------------- LP3 dual and the core (D1)
def test_lp3_analytic_dual_strong_duality_random():
    rng = np.random.default_rng(7)
    shp = (4000,)
    G, B, LD, LEM, LER = (rng.uniform(0, 100, shp) * (rng.random(shp) > 0.1) for _ in range(5))
    u1, uR, uo = rng.uniform(0, 0.2, shp), rng.uniform(0, 0.2, shp), rng.uniform(0, 0.08, shp)
    uM = uR + rng.uniform(0, 0.05, shp)
    (yG, yLD, yB, yM, yR), obj = dp.lp3_dual(G, B, LD, LEM, LER, 0.85, u1, uM, uR, uo)
    assert np.allclose(obj, dp.lp3_value(G, B, LD, LEM, LER, 0.85, u1, uM, uR, uo), rtol=1e-12, atol=1e-10)
    # dual feasibility
    assert (yG >= uo - 1e-15).all() and (yG + yLD >= u1 - 1e-15).all()
    assert (yG + yB + yM >= uM - 1e-15).all() and (yG + yB + yR >= uR - 1e-15).all()
    assert min(y.min() for y in (yLD, yB, yM, yR)) >= 0.0


def test_full_registration_core_counts_opted_out_parcels(ctx):
    """K_core is measured over all registered parcels, opted-out ones paid their standalone value (red-team fix)."""
    c = ctx["_ctx"]
    a = s4.rule_audit(c)
    present = c.plan_pl.present.any(0)
    assert a["opted_out_parcels"] == float((present & ~c.active).sum())
    assert a["games"] == float((present.sum(-1) >= 2).sum())
    assert 0.0 <= a["core_parcel_share"] <= 1.0 and a["core_active_only_share_diag"] == 1.0


def test_dual_price_allocation_in_parcel_core_and_efficient(ctx):
    c = ctx["_ctx"]
    pl, pr, act, fee, pi = _sub(c)
    o = dp.owen_payouts(pl, pr, act, fee, pi)
    v = dp.values(pl.masked(act), pr, cg.subset_masks(s4.N), fee, pi).mean(0)
    allm = (act * (1 << np.arange(s4.N))).sum(-1)
    assert np.abs(o["x"].sum(-1) - v[np.arange(len(act)), allm]).max() <= 1e-9
    share, mx, _ = s4.core_share(o["x"], v, act, o["coal"])
    assert share == 1.0 and mx <= 1e-9
    assert ((o["x"] >= o["sa"] - 1e-9) | ~act).all()


def test_split_and_same_class_merge_leave_owner_payout_unchanged(ctx):
    c = ctx["_ctx"]
    pl, pr, act, fee, pi = _sub(c)
    apl = pl.masked(act)
    x = dp.owen_payouts(pl, pr, act, fee, pi)["x"]
    for j in range(s4.N):
        actj = np.concatenate([act[:, :j], np.repeat(act[:, j:j + 1], 3, 1), act[:, j + 1:]], 1)
        xs = dp.owen_payouts(s4._split(apl, j), pr, actj, fee, pi)["x"]
        assert np.abs(np.where(act[:, j], xs[:, j:j + 3].sum(-1) - x[:, j], 0.0)).max() <= 1e-9, j
    for a, b in s4.SAME_CLASS_PAIRS:
        both = act[:, a] & act[:, b]
        mpl, keep = s4._merge(apl, a, b)
        xm = dp.owen_payouts(mpl, pr, act[:, keep], fee, pi)["x"]
        assert np.abs(np.where(both, xm[:, keep.index(a)] - x[:, a] - x[:, b], 0.0)).max() <= 1e-9, (a, b)


def test_resource_mix_split_conserves_resources_and_is_audited(ctx):
    """A supply / load meter split keeps every resource total; the K_sybil audit covers it (the standalone credit a_i
    is not additive across such splits, so any gain it finds is reported, never assumed away)."""
    c = ctx["_ctx"]
    pl, pr, act, fee, pi = _sub(c)
    apl = pl.masked(act)
    for w in s4.MIX_SPLITS:
        for j in range(s4.N):
            sp = s4._split_mix(apl, j, w)
            for name in ("g", "b", "lD", "lE", "vkw"):
                tot = getattr(sp, name)[..., j:j + 3].sum(-1)
                assert np.allclose(tot, getattr(apl, name)[..., j], atol=1e-12), (name, j)
    a = s4.rule_audit(c)
    assert "sybil_mix_max_gain" in a and "sybil_mix_gain_games" in a


def test_dummy_and_symmetric_twins(ctx):
    c = ctx["_ctx"]
    pl, pr, act, fee, pi = _sub(c)
    aug = s4._map(pl.masked(act), lambda a: np.concatenate([a[..., :7], a[..., 7:8] / 2, a[..., 7:8] / 2,
                                                              np.zeros_like(a[..., :1])], -1), list(s4.CLS[:7]) + [cg.CLS_M] * 3)
    act_aug = np.concatenate([act[:, :7], np.repeat(act[:, 7:8], 2, 1), np.ones((len(act), 1), bool)], 1)
    xa = dp.owen_payouts(aug, pr, act_aug, fee, pi)["x"]
    assert np.abs(xa[:, 9]).max() <= 1e-12
    assert np.abs(np.where(act[:, 7], xa[:, 7] - xa[:, 8], 0.0)).max() <= 1e-12


def test_vcg_withholding_never_pays_even_with_private_use(ctx):
    c = ctx["_ctx"]
    pl, pr, act, fee, pi = _sub(c)
    sa = dp.owen_payouts(pl, pr, act, fee, pi)["sa"]
    v_exp = s4.grand(pl, pr, act, fee, pi)["v"].mean(0)
    for a in (0.5, 0.9, 0.99):
        for j in range(s4.N):
            vm = s4.v_metered(pl, s4._scale(pl, [j], a), pr, act, fee, pi).mean(0)
            delta = v_exp - vm
            assert (delta >= -1e-9)[act[:, j]].all()
            assert ((1 - a) * sa[:, j] - delta <= 1e-9)[act[:, j]].all(), (a, j)
        for i, j in s4.SAME_CLASS_PAIRS:
            vm = s4.v_metered(pl, s4._scale(pl, [i, j], a), pr, act, fee, pi).mean(0)
            ok = act[:, i] & act[:, j]
            assert ((1 - a) * (sa[:, i] + sa[:, j]) - (v_exp - vm) <= 1e-9)[ok].all(), (a, i, j)


def test_vcg_settlement_is_budget_balanced_and_spares_compliant_members(ctx):
    c = ctx["_ctx"]
    cen_m, cen = s4.actual(c, "SC_CENTRAL")
    dev = c.active & np.isin(np.arange(s4.N), [4, 5])[None]
    m, e = s4.actual(c, "SC_CENTRAL", met_fn=lambda pl: s4._scale(pl, [4, 5], 0.7), dev=dev)
    comp = c.active & ~dev
    assert np.abs((e["x"] - cen["x"]) * comp).max() <= 1e-9          # compliant members keep their payouts
    assert ((e["x"] - cen["x"]) * dev <= 1e-9).all()                  # deviators never gain
    v_met = s4.v_metered(e["pl"], e["pl_met"], e["pr"], c.active & c.coalition[:, None], c.fee, c.pi)
    coal = c.coalition
    assert np.allclose(e["x"].sum(-1)[:, coal], v_met[:, coal], atol=1e-8)


# --------------------------------------------------------------------------- settlement, smoothing, liability
def test_smoothing_pays_at_least_standalone_and_conserves():
    rng = np.random.default_rng(3)
    x = rng.normal(5, 4, size=(s4.T, 3, 2))
    sa = np.abs(rng.normal(4, 1, size=(s4.T, 3, 2)))
    comp = np.ones((3, 2), bool)
    pay, path, resid = s4.smoothing(x, sa, comp)
    assert (pay >= sa - 1e-12).all()
    assert np.allclose(pay.sum(0) * s4.DAYS - resid, x.sum(0) * s4.DAYS)  # outstanding advances are netted at maturity
    assert np.allclose(path[:, -1], -resid.sum(-1))


def test_account_releases_holdbacks_at_each_contract_year_end():
    gain = np.full((2, s4.T), 100.0)
    A, final, mb, t_star, _ = s4.account(gain, np.zeros((2, s4.T)), np.zeros(2), 0.25)
    assert np.allclose(A[:, 11], 0.0) and np.allclose(A[:, 23], 0.0) and (mb >= -1e-9).all()
    claims = np.zeros((2, s4.T))
    claims[:, 11] = 10.0                           # at the year-end release nothing is held back to absorb it
    _, _, mb, t_star, _ = s4.account(gain, claims, np.zeros(2), 0.25)
    assert (mb < 0).all() and (t_star == 11).all()
    _, _, mb, _, _ = s4.account(gain, claims, np.full(2, 10.0), 0.25)   # a bond of the claim size covers it
    assert (mb >= -1e-9).all()


def test_cluster_loss_uncapped_and_p90_target(world):
    d = s1.make_draw(world, 1002)
    F = len(world.feeders)
    b = np.full(F, 400.0)
    u = np.zeros((F, s4.T))
    sev = np.ones((F, s4.T, s1.MAX_EVENTS))
    p35, e35 = s4.liability(u, sev, b, d.pr, True, 0.35, 1e7)
    p1, e1 = s4.liability(u, sev, b, d.pr, True, 1.0, 1e7)
    ded, med = d.pr["liability_deductible_per_claim_usd"], d.pr["liability_claim_severity_median_usd"]
    assert np.allclose(p1[:, s4.CLUSTER_ONSET] + e1[:, s4.CLUSTER_ONSET], 4 * med / 0.6)
    assert (p1 + e1).sum() > (p35 + e35).sum()
    from scipy.stats import binom
    for n in (1, 3, 20, 110):
        p = s4.p90_target(0.05, n)
        k = int(np.floor(0.05 * n + 1e-12))
        assert 0.0 < p < 1.0 and binom.sf(k, n, p) <= 0.10 + 1e-9 and binom.sf(k, n, p + 1e-3) > 0.10


def test_seed_1001_plan_solvent_and_off_game_renter_credit(ctx):
    c = ctx["_ctx"]
    assert ctx["tau_feasible"] == 1.0
    for arm in s4.SOLVENCY_ARMS:
        assert ctx[arm]["reserve_insolvency_rate"] <= LV["reserve_ruin_target"], arm
    # the renter credit is split: half on-bill to tenants (off-game), half an in-game per-kWh value
    m = ctx["SC_CENTRAL"]
    assert m["renter_onbill_credit_usd_per_feeder_day"] > 0.0
    assert m["waiver_cost_usd_per_feeder_day"] >= m["renter_onbill_credit_usd_per_feeder_day"]
    assert c.pr_plan.rc_in == pytest.approx(0.05 * 0.5)
    # liquidity-adjusted IR holds for every enrolled parcel
    lm = s4.liquidity_margin(c.o, c.active, c.tau * c.X, c.float0, LV["metered_payout_holdback_share"])
    assert (lm >= -1e-9)[c.active].all()


# --------------------------------------------------------------------------- spatial layer, gates, results
def test_h3_geoparquet_iter_004_deterministic(tmp_path):
    import geopandas as gpd

    gdf1, _ = ing.build_spatial_frame()
    gdf2, _ = ing.build_spatial_frame()
    a = write_layer(gdf1, tmp_path / "a", "004", ing.RES, ing.LAYER_SOURCE_ID, DOMAIN)
    b = write_layer(gdf2, tmp_path / "b", "004", ing.RES, ing.LAYER_SOURCE_ID, DOMAIN)
    pa, pb = tmp_path / "a" / a.geoparquet_path, tmp_path / "b" / b.geoparquet_path
    assert logical_content_sha256(pa) == logical_content_sha256(pb)   # same machine: exact
    gen = gpd.read_parquet(pa)
    com = gpd.read_parquet(RUNS / "iter_004" / "01_spatial_state.geoparquet")
    assert list(gen.columns) == list(com.columns) and len(gen) == len(com) == 715
    for col in ("h3_res8", "cv_holdout", ing.FEEDER_COLUMN, ing.IRRADIANCE_COLUMN,
                "cv_commercial_flat_roof_count", "cv_surface_parking_lot_count"):
        assert (gen[col].to_numpy() == com[col].to_numpy()).all(), col
    for col in ("centroid_lat", "centroid_lon", "area_km2"):           # cross-ISA libh3 float rule
        assert np.allclose(gen[col].to_numpy(), com[col].to_numpy(), atol=1e-10, rtol=0.0), col
    assert gen.geometry.geom_equals_exact(com.geometry, tolerance=1e-10).all()


def test_iter_004_upstream_gates_pass():
    for stage in ("c1", "c2"):
        r = lineage.validate_stage(ROOT, stage, "004", require_audited=(stage == "c1"), domain=DOMAIN)
        assert r.passed, (stage, r.errors)
    spec = lineage.load_stage(ROOT, "c2", "004", DOMAIN)
    prev = lineage.load_stage(ROOT, "c4", "003", DOMAIN)
    assert {s.parameter for s in prev.next_iter_shocks} <= {s.parameter for s in spec.shock_integration}
    assert spec.sweep_grid.steps == 24 and len(spec.sweep_grid.seeds) == 64


def test_iter_004_results_and_registry_agree():
    res_path = RUNS / "iter_004" / "03_sim_results.json"
    if not res_path.exists():
        pytest.skip("iter_004 results not written yet")
    res = json.loads(res_path.read_text())
    verdicts = {m.group(1): m.group(2) for a in res["anomalies"] if (m := re.match(r"^\[(CLAIM-\d)\] (PASS|FAIL):", a))}
    assert set(verdicts) == {"CLAIM-1", "CLAIM-2", "CLAIM-3"}
    entry = next(d for d in registry.load_registry(ROOT).domains if d.slug == DOMAIN)
    sealed = lineage.is_sealed(ROOT, "004", DOMAIN)
    if sealed:
        assert set(verdicts.values()) == {"PASS"}
        assert entry.last_sealed_iter == "iter_004" and entry.last_sealed_iter_status == "sealed_strict"
        assert lineage.verify_seal(ROOT, "004", allow_audit_override=False, domain=DOMAIN) == []
    else:
        assert entry.latest_iter == "iter_004" and entry.last_sealed_iter == "iter_002"
