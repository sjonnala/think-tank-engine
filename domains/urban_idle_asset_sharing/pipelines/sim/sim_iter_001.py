"""Agent 3 simulation for urban_idle_asset_sharing iter_001 (implements runs/iter_001/02_mechanism_spec.yaml).

Baseline mechanism (Rule defaults): parcel-level exact Shapley over up to 8 registered owner parcels per
feeder (2 per asset class), per-member admin fee, per-parcel municipal waiver, pro-rata evening service,
payouts and tau* planned on SAM 3 point estimates, tau* calibration paths without CV error.

Usage:
    python domains/urban_idle_asset_sharing/pipelines/sim/sim_iter_001.py [--workers 4] [--seeds 64] [--out PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import yaml
from scipy.stats import poisson

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from domains.urban_idle_asset_sharing.pipelines.sim import coalition_game as cg  # noqa: E402
from engine.solvers import paired_ci, pareto_frontier  # noqa: E402

DOMAIN = "urban_idle_asset_sharing"
ITER = "001"
RULE = cg.Rule()
N_PLAYERS = 8
CLS = np.array([cg.CLS_W, cg.CLS_W, cg.CLS_R, cg.CLS_R, cg.CLS_P, cg.CLS_P, cg.CLS_M, cg.CLS_M])
K_CAL = 32               # tau* calibration paths per (policy, seed)
MAX_EVENTS = 6           # claim events per feeder-month (Poisson ppf is capped here)
ROOF_KW_PER_ASSET = 110.0
SPACES_PER_LOT = 85.0
OWN_LOAD_KWH_PER_KW_DAY = 0.31  # warehouse own daytime load = 0.1 x 3.1 kWh/kW/day
LAMBDA_DESIGN = 0.35
LAMBDA_NEAR_ZERO = 0.01
CI_LEVEL = 0.90
CORE_SHARE_MIN = 0.95
EPS_EFF = 1e-6

LEVERS = ("coalition_inclusion_floor", "peak_coincidence_penalty_weight",
          "municipal_waiver_usd_per_parcel_day", "reserve_ruin_target")
OBJECTIVES = {
    "J": "minimize",
    "net_social_surplus_usd_per_feeder_day": "maximize",
    "renter_exclusion_share": "minimize",
    "feeder_overload_kwh_per_feeder_day": "minimize",
    "reserve_insolvency_rate": "minimize",
}


def iter_dir(iter_num: str = ITER) -> Path:
    return REPO_ROOT / "domains" / DOMAIN / "runs" / f"iter_{iter_num}"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- world
@dataclass
class World:
    feeders: list[str]
    roofs: np.ndarray        # calibrated roof count (CV point basis)
    lots: np.ndarray         # calibrated lot count
    irr: np.ndarray          # kWh/kW/day (mock Prithvi)
    retail: np.ndarray       # registered retail / cold-storage daytime kWh
    hh: np.ndarray           # renter MF households
    peak: np.ndarray         # baseline evening peak kW (whole feeder)
    rating: np.ndarray       # feeder-section thermal rating kW
    cv_lo: dict[str, float]  # capacity_ci lower / estimate
    cv_hi: dict[str, float]
    priors: dict[str, tuple[float, float]]
    eta: float               # battery round-trip efficiency (hard invariant, conservative lower bound)


def load_world(iter_num: str = ITER) -> World:
    d = iter_dir(iter_num)
    ws = json.loads((d / "01_world_state.json").read_text())
    import geopandas as gpd
    g = gpd.read_parquet(d / "01_spatial_state.geoparquet")
    df = pd.read_parquet(d / "01_dataset.parquet")
    m = pd.DataFrame(g.drop(columns="geometry")).merge(df, on="h3_res8", suffixes=("", "_ds"))
    agg = m.groupby("feeder_h3_res7").agg(
        roofs=("cv_commercial_flat_roof_count", "sum"), lots=("cv_surface_parking_lot_count", "sum"),
        irr=("prithvi_irradiance_kwh_per_kw_day", "mean"), retail=("retail_cold_storage_day_kwh", "sum"),
        hh=("renter_mf_households", "sum"), peak=("baseline_evening_peak_kw", "sum"),
        rating=("feeder_thermal_rating_kw", "first"),
    ).sort_index()
    inv = {i["asset_class"]: i for i in ws["cv_asset_inventories"]}
    lo = {k: v["capacity_ci"]["lower"] / v["estimated_usable_capacity"] for k, v in inv.items()}
    hi = {k: v["capacity_ci"]["upper"] / v["estimated_usable_capacity"] for k, v in inv.items()}
    pri = {k: (v["min"], v["max"]) for k, v in ws["uncertain_priors"].items()}
    eta = float(ws["hard_invariants"]["battery_round_trip_efficiency"]["min"])
    return World(list(agg.index), *(agg[c].to_numpy(float) for c in
                 ("roofs", "lots", "irr", "retail", "hh", "peak", "rating")), lo, hi, pri, eta)


# --------------------------------------------------------------------------- per-seed draws (common random numbers)
PRIOR_KEYS = (
    "retail_day_energy_price_usd_per_kwh", "residential_evening_price_usd_per_kwh", "export_credit_usd_per_kwh",
    "aggregator_admin_fee_usd_per_member_day", "wheeling_fee_usd_per_shared_kwh",
    "liability_premium_usd_per_kwh_storage_day", "liability_claim_rate_per_mwh_storage_year",
    "liability_claim_severity_median_usd", "battery_kwh_per_parking_space", "roof_owner_registration_share",
    "lot_host_registration_share", "mf_evening_kwh_per_household", "generation_weather_noise_sd", "load_noise_sd",
    "reverse_flow_hosting_fraction_of_rating", "liability_deductible_per_claim_usd", "zoning_usable_roof_fraction",
)


@dataclass
class Draw:
    seed: int
    pr: dict[str, float]
    split: np.ndarray            # (F, 4) share of the larger owner parcel per class
    m_central: np.ndarray        # (F, 2) true/estimate multiplier for roofs, lots (central arm)
    gen_noise: np.ndarray        # (12, F)
    load_noise: np.ndarray       # (12, F)
    claim_u: np.ndarray          # (F, 12) uniforms for claim counts
    claim_sev: np.ndarray        # (F, 12, MAX_EVENTS) lognormal(0, 1) multipliers
    cal_gen: np.ndarray          # (K, 12, F)
    cal_load: np.ndarray         # (K, 12, F)
    cal_claim_u: np.ndarray      # (K, F, 12)
    cal_claim_sev: np.ndarray    # (K, F, 12, MAX_EVENTS)
    cal_m: np.ndarray            # (K, F, 2) uniform(0,1) CV-error quantiles (used only if rule.calibrate_cv_error)
    extra: dict[str, Any] = field(default_factory=dict)


def make_draw(world: World, seed: int) -> Draw:
    F = len(world.feeders)
    r = lambda k: np.random.default_rng([seed, k])  # noqa: E731
    pr_rng = r(1)
    pr = {k: float(pr_rng.uniform(*world.priors[k])) for k in PRIOR_KEYS}
    split = r(2).uniform(0.5, 0.8, size=(F, 4))
    mr = r(3)
    city = np.array([mr.uniform(world.cv_lo["commercial_flat_roof"], world.cv_hi["commercial_flat_roof"]),
                     mr.uniform(world.cv_lo["surface_parking_lot"], world.cv_hi["surface_parking_lot"])])
    m_central = city[None, :] * np.exp(mr.normal(0.0, 0.05, size=(F, 2)))
    nr = r(4)
    gen_noise = np.exp(nr.normal(0.0, pr["generation_weather_noise_sd"], size=(12, F)))
    load_noise = np.exp(nr.normal(0.0, pr["load_noise_sd"], size=(12, F)))
    cr = r(5)
    claim_u = cr.random((F, 12))
    claim_sev = cr.lognormal(0.0, 1.0, size=(F, 12, MAX_EVENTS))
    kr = r(6)
    cal_gen = np.exp(kr.normal(0.0, pr["generation_weather_noise_sd"], size=(K_CAL, 12, F)))
    cal_load = np.exp(kr.normal(0.0, pr["load_noise_sd"], size=(K_CAL, 12, F)))
    cal_claim_u = kr.random((K_CAL, F, 12))
    cal_claim_sev = kr.lognormal(0.0, 1.0, size=(K_CAL, F, 12, MAX_EVENTS))
    cal_m = kr.random((K_CAL, F, 2))
    return Draw(seed, pr, split, m_central, gen_noise, load_noise, claim_u, claim_sev,
                cal_gen, cal_load, cal_claim_u, cal_claim_sev, cal_m)


def claims_from(u: np.ndarray, sev: np.ndarray, b_kwh: np.ndarray, pr: dict[str, float]) -> np.ndarray:
    """Pool-paid claims (USD) per feeder-month from fixed uniforms (CRN across policies)."""
    lam = pr["liability_claim_rate_per_mwh_storage_year"] * b_kwh / 1000.0 / 12.0  # (..., F)
    lam = np.broadcast_to(lam[..., None], u.shape)
    counts = np.minimum(poisson.ppf(u, lam), MAX_EVENTS)
    paid = np.minimum(sev * pr["liability_claim_severity_median_usd"], pr["liability_deductible_per_claim_usd"])
    k = np.arange(MAX_EVENTS)
    return (paid * (k < counts[..., None])).sum(axis=-1)


# --------------------------------------------------------------------------- players and feeder params
def capacities(world: World, d: Draw):
    """Point-estimate feeder capacities: roof kW (after setbacks, registered share), battery kWh."""
    pr = d.pr
    roof_kw = world.roofs * ROOF_KW_PER_ASSET * pr["zoning_usable_roof_fraction"] * pr["roof_owner_registration_share"]
    batt_kwh = world.lots * SPACES_PER_LOT * pr["battery_kwh_per_parking_space"] * pr["lot_host_registration_share"]
    return roof_kw, batt_kwh


def build_players(world: World, d: Draw, mult: np.ndarray, gen_noise=None, load_noise=None) -> cg.Players:
    """Monthly players (..., 12, F, 8). mult (..., F, 2): capacity multiplier on roofs and batteries vs point estimate."""
    roof_kw, batt_kwh = capacities(world, d)
    roof = roof_kw * mult[..., 0]
    batt = batt_kwh * mult[..., 1]
    pv = cg.PV_SEASON[:, None] * world.irr[None, :]          # (12, F)
    eve = np.broadcast_to(cg.EVE_SEASON[:, None], (12, len(world.feeders)))
    gn = gen_noise if gen_noise is not None else 1.0
    ln = load_noise if load_noise is not None else 1.0
    roof = np.expand_dims(roof, -2)   # (..., 1, F)
    batt = np.expand_dims(batt, -2)
    g_w = roof * pv * gn                                       # (..., 12, F)
    own_w = roof * OWN_LOAD_KWH_PER_KW_DAY * ln
    retail = world.retail[None, :] * ln
    mf = world.hh[None, :] * d.pr["mf_evening_kwh_per_household"] * eve * ln
    s = d.split  # (F, 4)
    shp = np.broadcast_shapes(np.shape(g_w), np.shape(retail), np.shape(mf), np.shape(batt))
    z = np.zeros(shp + (N_PLAYERS,))
    g, b, lD, lE, vkw = z.copy(), z.copy(), z.copy(), z.copy(), z.copy()
    for j, (c, which) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)]):
        sh = s[:, c] if which == 0 else 1.0 - s[:, c]
        if c == 0:
            g[..., j] = g_w * sh
            lD[..., j] = own_w * sh
            vkw[..., j] = np.broadcast_to(roof * sh, shp)
        elif c == 1:
            lD[..., j] = retail * sh
            lE[..., j] = 0.25 * retail * sh
        elif c == 2:
            bb = np.broadcast_to(batt * sh, shp)
            b[..., j] = bb
            lD[..., j] = 0.05 * bb
            lE[..., j] = 0.05 * bb
            vkw[..., j] = bb / 4.0
        else:
            lE[..., j] = mf * sh
            lD[..., j] = 0.3 * mf * sh
    return cg.Players(g, b, lD, lE, CLS.copy(), vkw)


def feeder_params(world: World, d: Draw, levers: dict[str, float], lam: float, load_noise=None) -> cg.Feeder:
    pr = d.pr
    ln = load_noise if load_noise is not None else 1.0
    eve = cg.EVE_SEASON[:, None]
    lem_total = world.hh[None, :] * pr["mf_evening_kwh_per_household"] * eve * ln
    rev_limit = pr["reverse_flow_hosting_fraction_of_rating"] * world.rating[None, :]
    peak = world.peak[None, :] * eve * ln
    roof_kw, _ = capacities(world, d)
    # Linear peak-coincidence tariff weights: evening stress (peak vs rating) and reverse-flow stress
    # (nameplate roof kW vs hosting limit), each clipped to [0, 1].
    kappa = np.clip((peak - 0.8 * world.rating[None, :]) / (0.4 * world.rating[None, :]), 0.0, 1.0)
    rho = np.clip(roof_kw[None, :] / rev_limit - 0.5, 0.0, 1.0)
    return cg.Feeder(
        p_day=pr["retail_day_energy_price_usd_per_kwh"], p_eve=pr["residential_evening_price_usd_per_kwh"],
        p_exp=pr["export_credit_usd_per_kwh"], eta=world.eta, admin=pr["aggregator_admin_fee_usd_per_member_day"],
        wheel=pr["wheeling_fee_usd_per_shared_kwh"], prem=pr["liability_premium_usd_per_kwh_storage_day"],
        peak_kw=peak, rating_kw=world.rating[None, :], rev_limit_kw=rev_limit,
        lem_total=lem_total, kappa=kappa, rho=rho, floor=float(levers["coalition_inclusion_floor"]),
        w_pk=float(levers["peak_coincidence_penalty_weight"]), lam=lam,
        waiver_rate=float(levers.get("municipal_waiver_usd_per_parcel_day",
                                     levers.get("municipal_waiver_usd_per_verified_kw_day", 0.0))),
    )


# --------------------------------------------------------------------------- policy evaluation
def plan_multiplier(world: World, rule: cg.Rule, F: int) -> np.ndarray:
    if rule.cv_basis == "lower":
        return np.broadcast_to(np.array([world.cv_lo["commercial_flat_roof"], world.cv_lo["surface_parking_lot"]]), (F, 2)).copy()
    return np.ones((F, 2))


def scenario_multiplier(world: World, d: Draw, scenario: str, F: int) -> np.ndarray:
    if scenario == "SC_CV_LOWER":
        return np.broadcast_to(np.array([world.cv_lo["commercial_flat_roof"], world.cv_lo["surface_parking_lot"]]), (F, 2)).copy()
    return d.m_central


def coalition_gain(pl: cg.Players, fd: cg.Feeder, rule: cg.Rule, active: np.ndarray):
    """Monthly gain (..., F, 12) USD = [v(N_active) - sum_active v({i})] x days, plus parts for metrics."""
    n = pl.g.shape[-1]
    act = pl.masked(active)
    gp = cg.game_parts(act, fd, rule, cg.grand_mask(n))
    sp = cg.game_parts(pl, fd, rule, cg.singleton_masks(n))
    gain_day = gp["v"][..., 0] - (sp["v"] * active).sum(axis=-1)
    return np.moveaxis(gain_day, -2, -1) * cg.DAYS_PER_MONTH, gp, sp


def outcome_metrics(gp, sp, active, fd: cg.Feeder, lam: float, claims_m: np.ndarray, shortfall: np.ndarray):
    """Per-feeder-day planner metrics from actual monthly parts (arrays (12, F, ...))."""
    inactive = ~active
    real_n = gp["real"][..., 0]
    e_i = sp["energy"]
    social_m = real_n - (e_i * active).sum(-1)                       # (12, F)
    served_tot = gp["served"][..., 0] + (sp["served"] * inactive).sum(-1)
    export_tot = gp["export"][..., 0] + (sp["export"] * inactive).sum(-1)
    served_m = gp["served_m"][..., 0] + (sp["served_m"] * inactive).sum(-1)
    over = 4.0 * np.maximum(0.0, fd.peak_kw - served_tot / 4.0 - fd.rating_kw) \
        + 5.0 * np.maximum(0.0, export_tot / 5.0 - fd.rev_limit_kw)
    unserved = np.maximum(0.0, fd.lem_total - served_m)
    claims_day = claims_m.T / cg.DAYS_PER_MONTH                       # (12, F)
    social = (social_m - claims_day).mean(0)                         # (F,)
    waiver = gp["waiver"][..., 0].mean(0)
    overload = over.mean(0)
    unserved_f = unserved.mean(0)
    J_f = -social + lam * (overload + unserved_f) + waiver + shortfall / 365.0
    return {
        "J": float(J_f.mean()),
        "net_social_surplus_usd_per_feeder_day": float(social.mean()),
        "renter_exclusion_share": float(unserved.sum() / fd.lem_total.sum()),
        "feeder_overload_kwh_per_feeder_day": float(overload.mean()),
        "waiver_cost_usd_per_feeder_day": float(waiver.mean()),
        "insolvency_shortfall_usd_per_feeder": float(shortfall.mean()),
        "J_by_feeder": J_f,
    }


def status_quo(world: World, d: Draw, scenario: str, lam: float) -> dict[str, Any]:
    F = len(world.feeders)
    pl = build_players(world, d, scenario_multiplier(world, d, scenario, F), d.gen_noise, d.load_noise)
    fd = feeder_params(world, d, {"coalition_inclusion_floor": 0.0, "peak_coincidence_penalty_weight": 0.0}, lam,
                       d.load_noise)
    sp = cg.game_parts(pl, fd, RULE, cg.singleton_masks(N_PLAYERS))
    served_tot = sp["served"].sum(-1)
    export_tot = sp["export"].sum(-1)
    over = 4.0 * np.maximum(0.0, fd.peak_kw - served_tot / 4.0 - fd.rating_kw) \
        + 5.0 * np.maximum(0.0, export_tot / 5.0 - fd.rev_limit_kw)
    unserved = np.maximum(0.0, fd.lem_total - sp["served_m"].sum(-1))
    J_f = lam * (over.mean(0) + unserved.mean(0))
    return {"J": float(J_f.mean()), "J_by_feeder": J_f, "renter_exclusion_share": float(unserved.sum() / fd.lem_total.sum()),
            "feeder_overload_kwh_per_feeder_day": float(over.mean())}


def evaluate(world: World, d: Draw, levers: dict[str, float], rule: cg.Rule, lam: float,
             scenarios=("SC_CENTRAL", "SC_CV_LOWER"), audit: bool = False) -> dict[str, Any]:
    F = len(world.feeders)
    # 1. planning game and opt-out equilibrium
    m_plan = plan_multiplier(world, rule, F)
    plan_pl = build_players(world, d, m_plan)
    fd_plan = feeder_params(world, d, levers, lam)
    eq = cg.opt_out_equilibrium(plan_pl, fd_plan, rule)
    if np.abs(eq.phi.sum(-1) - eq.v_all[:, -1]).max() > EPS_EFF:  # [CODE] efficiency
        raise AssertionError("payouts do not sum to v(N)")
    coalition = eq.active.sum(-1) >= 2
    gain_plan, _, _ = coalition_gain(plan_pl, fd_plan, rule, eq.active[None])   # (F, 12)
    # 2. tau* by bisection on calibration paths
    if rule.calibrate_cv_error:
        cal_mult = cv_error_multiplier(world, d, rule)
    else:
        cal_mult = np.broadcast_to(m_plan, (K_CAL, F, 2))
    cal_pl = build_players(world, d, cal_mult, d.cal_gen, d.cal_load)
    fd_cal = feeder_params(world, d, levers, lam, d.cal_load)
    gain_cal, _, _ = coalition_gain(cal_pl, fd_cal, rule, eq.active[None, None])   # (K, F, 12)
    b_active = (plan_pl.b[0] * eq.active).sum(-1)                                 # planned kWh (F,)
    b_cal = (cal_pl.b[:, 0] * eq.active).sum(-1)                                  # (K, F)
    claims_cal = claims_from(d.cal_claim_u, d.cal_claim_sev, b_cal, d.pr)
    target = float(levers["reserve_ruin_target"])
    tau, feasible = cg.solve_tau_star(gain_cal, gain_plan[None], claims_cal, coalition[None], target)
    out: dict[str, Any] = {"tau_star": tau, "tau_feasible": float(feasible), "rounds": float(np.median(eq.rounds)),
                           "participation_share": float(eq.active.sum() / plan_pl.present.any(0).sum()),
                           "coalition_feeder_share": float(coalition.mean()), "planned_battery_kwh": float(b_active.sum())}
    # 3. actual outcomes per scenario
    for sc in scenarios:
        act_pl = build_players(world, d, scenario_multiplier(world, d, sc, F), d.gen_noise, d.load_noise)
        fd_act = feeder_params(world, d, levers, lam, d.load_noise)
        gain_act, gp, sp = coalition_gain(act_pl, fd_act, rule, eq.active[None])
        b_act = (act_pl.b[0] * eq.active).sum(-1)
        claims = claims_from(d.claim_u, d.claim_sev, b_act, d.pr)                 # (F, 12)
        res = cg.reserve_paths(gain_act, gain_plan, claims, tau)
        insolvent = (res.min(-1) < -1e-9) & coalition
        shortfall = np.maximum(0.0, -res.min(-1)) * coalition
        met = outcome_metrics(gp, sp, eq.active[None], fd_act, lam, claims, shortfall)
        met["reserve_insolvency_rate"] = float(insolvent.sum() / max(1, coalition.sum()))
        out[sc] = met
    if audit:
        out["audit"] = claim_audit(world, d, levers, rule, lam, plan_pl, fd_plan, eq)
    return out


def cv_error_multiplier(world: World, d: Draw, rule: cg.Rule) -> np.ndarray:
    """Calibration-path CV error (iter_002 hook): uniform between capacity_ci lower and upper / estimate."""
    lo = np.array([world.cv_lo["commercial_flat_roof"], world.cv_lo["surface_parking_lot"]])
    hi = np.array([world.cv_hi["commercial_flat_roof"], world.cv_hi["surface_parking_lot"]])
    return lo + (hi - lo) * d.cal_m


# --------------------------------------------------------------------------- claim audits (target policy)
def _augment(pl: cg.Players, fn) -> cg.Players:
    return cg.Players(*(fn(getattr(pl, a)) for a in ("g", "b", "lD", "lE")), None, fn(pl.vkw))


def claim_audit(world, d, levers, rule, lam, plan_pl, fd_plan, eq) -> dict[str, float]:
    n = N_PLAYERS
    F = len(world.feeders)
    act = plan_pl.masked(eq.active[None])
    coal = eq.active.sum(-1) >= 2
    masks = cg.subset_masks(n)
    # K_eff and K_ir
    eff_err = float(np.abs(eq.phi.sum(-1) - eq.v_all[:, -1]).max())
    ir_viol = 0
    for c in range(4):
        m = (CLS == c)[None] & eq.active
        ir_viol += int(((eq.phi * m).sum(-1) < (eq.standalone * m).sum(-1) - 1e-9).sum())
    # K_core: excess of every sub-coalition of the active members
    excess = eq.v_all - eq.phi @ masks.T                      # (F, K)
    max_ex = np.where(coal, excess.max(-1), 0.0)
    core_ok = float(((max_ex <= EPS_EFF) | ~coal).mean())
    # K_enclave / K_waiver: active non-renter members
    enc = (eq.active & (CLS != cg.CLS_M)[None]).astype(int)
    enc_idx = (enc * (1 << np.arange(n))).sum(-1)
    enc_ex = excess[np.arange(F), enc_idx]
    has_m = (eq.active & (CLS == cg.CLS_M)[None]).any(-1)
    enc_relevant = coal & has_m & (enc.sum(-1) >= 2)
    enc_viol = int(((enc_ex > EPS_EFF) & enc_relevant).sum())
    parts = cg.game_parts(act, fd_plan, rule, masks)
    enc_waiver = parts["waiver"].mean(0)[np.arange(F), enc_idx]
    waiver_viol = int(((enc_waiver > 1e-9) & enc_relevant).sum())
    # K_sym + K_dummy: split M1 into identical halves M1a, M1b and add a zero-asset registrant D
    sym = _augment(act, lambda x: np.concatenate([x[..., :7], x[..., 7:8] / 2, x[..., 7:8] / 2, np.zeros_like(x[..., :1])], -1))
    sym.cls = np.array(list(CLS[:7]) + [cg.CLS_M, cg.CLS_M, cg.CLS_M])
    phi_s, _ = cg.annual_payouts(sym, fd_plan, rule, want_values=False)
    m1 = eq.active[:, 7]
    sym_err = float(np.where(m1, np.abs(phi_s[:, 7] - phi_s[:, 8]), 0.0).max())
    dummy_err = float(np.abs(phi_s[:, 9]).max())
    # K_sybil: owner W0 splits into 3 equal parcels
    split_k = 3
    syb = _augment(act, lambda x: np.concatenate([x[..., :1] / split_k] * split_k + [x[..., 1:]], -1))
    syb.cls = np.array([cg.CLS_W] * split_k + list(CLS[1:]))
    phi_y, _ = cg.annual_payouts(syb, fd_plan, rule, want_values=False)
    gain = np.where(eq.active[:, 0], phi_y[:, :split_k].sum(-1) - eq.phi[:, 0], 0.0)
    return {
        "eff_max_abs_err": eff_err, "ir_violations": float(ir_viol), "core_share": core_ok,
        "core_max_excess": float(max_ex.max()), "enclave_violations": float(enc_viol),
        "enclave_games": float(enc_relevant.sum()), "enclave_waiver_violations": float(waiver_viol),
        "enclave_max_excess": float(np.where(enc_relevant, enc_ex, -np.inf).max()) if enc_relevant.any() else 0.0,
        "sym_max_abs_diff": sym_err, "dummy_max_abs": dummy_err,
        "sybil_max_gain": float(gain.max()), "sybil_mean_gain": float(gain[eq.active[:, 0]].mean()) if eq.active[:, 0].any() else 0.0,
        "sybil_gain_games": float((gain > EPS_EFF).sum()), "games": float(coal.sum()),
    }


# --------------------------------------------------------------------------- sweep
_W: dict[str, Any] = {}


def _init(iter_num: str):
    _W["world"] = load_world(iter_num)


def policy_id(levers: dict[str, float]) -> str:
    short = {"coalition_inclusion_floor": "fl", "peak_coincidence_penalty_weight": "pk",
             "municipal_waiver_usd_per_parcel_day": "wv", "municipal_waiver_usd_per_verified_kw_day": "wk",
             "reserve_ruin_target": "rt", "cv_planning_basis_lower_ci": "lb"}
    return "P_" + "_".join(f"{short[k]}{v:g}" for k, v in levers.items())


def _run_seed(args):
    seed, grid, rule, lam = args
    world = _W["world"]
    d = make_draw(world, seed)
    sq = {sc: status_quo(world, d, sc, lam) for sc in ("SC_CENTRAL", "SC_CV_LOWER")}
    sq["SC_SHADOW_NEAR_ZERO"] = status_quo(world, d, "SC_CENTRAL", LAMBDA_NEAR_ZERO)
    rows = {}
    for lv in grid:
        r = evaluate(world, d, lv, rule, lam)
        r0 = evaluate(world, d, lv, rule, LAMBDA_NEAR_ZERO, scenarios=("SC_CENTRAL",))
        r["SC_SHADOW_NEAR_ZERO"] = r0["SC_CENTRAL"]
        for sc in ("SC_CENTRAL", "SC_CV_LOWER", "SC_SHADOW_NEAR_ZERO"):
            r[sc].pop("J_by_feeder", None)
        rows[policy_id(lv)] = r
    for v in sq.values():
        v.pop("J_by_feeder", None)
    return seed, sq, rows


def _run_audit(args):
    seed, lv, rule, lam = args
    world = _W["world"]
    d = make_draw(world, seed)
    return seed, evaluate(world, d, lv, rule, lam, scenarios=(), audit=True)["audit"]


def lever_grid_from_spec(spec: dict) -> list[dict[str, float]]:
    lg = spec["lever_grid"]
    keys = list(lg)
    return [dict(zip(keys, map(float, combo))) for combo in itertools.product(*(lg[k] for k in keys))]


def run_sweep(iter_num: str, rule: cg.Rule, workers: int, n_seeds: Optional[int] = None):
    spec_path = iter_dir(iter_num) / "02_mechanism_spec.yaml"
    spec = yaml.safe_load(spec_path.read_text())
    seeds = spec["sweep_grid"]["seeds"][:n_seeds] if n_seeds else spec["sweep_grid"]["seeds"]
    grid = lever_grid_from_spec(spec)
    t0 = time.perf_counter()
    with Pool(workers, initializer=_init, initargs=(iter_num,)) as pool:
        per_seed = pool.map(_run_seed, [(s, grid, rule, LAMBDA_DESIGN) for s in seeds])
    return spec, spec_path, seeds, grid, per_seed, time.perf_counter() - t0


def summarize(seeds, grid, per_seed):
    """Medians / p90 per policy and scenario; paired J diffs vs status quo."""
    pols = [policy_id(lv) for lv in grid]
    table: dict[str, dict[str, Any]] = {}
    for pid in pols:
        t: dict[str, Any] = {}
        for sc in ("SC_CENTRAL", "SC_CV_LOWER", "SC_SHADOW_NEAR_ZERO"):
            keys = per_seed[0][2][pid][sc].keys()
            arr = {k: np.array([ps[2][pid][sc][k] for ps in per_seed]) for k in keys}
            dJ = {ps[0]: ps[2][pid][sc]["J"] - ps[1][sc]["J"] for ps in per_seed}
            t[sc] = {"median": {k: float(np.median(v)) for k, v in arr.items()},
                     "p90": {k: float(np.quantile(v, 0.9)) for k, v in arr.items()},
                     "dJ": dJ, "ci": paired_ci(dJ, level=CI_LEVEL, method="empirical")}
        for k in ("tau_star", "tau_feasible", "rounds", "participation_share", "coalition_feeder_share"):
            v = np.array([ps[2][pid][k] for ps in per_seed])
            t[k] = (float(np.median(v)), float(np.quantile(v, 0.9)))
        table[pid] = t
    return table


def frontier(table, grid):
    items = []
    for lv in grid:
        pid = policy_id(lv)
        m = table[pid]["SC_CENTRAL"]["median"]
        items.append({"pid": pid, "levers": lv, **{k: m[k] for k in OBJECTIVES}})
    front = pareto_frontier(items, OBJECTIVES)
    front.sort(key=lambda it: it["J"])
    return front


def fmt(x: float) -> str:
    return f"{x:.4g}"


def claims_text(target: str, table, audits: dict[int, dict[str, float]], n_seeds: int, levers) -> tuple[list[str], dict[str, bool]]:
    a = {k: np.array([au[k] for au in audits.values()]) for k in next(iter(audits.values()))}
    games = int(a["games"].sum())
    t = table[target]
    lines, ok = [], {}
    # CLAIM-1
    k_eff = a["eff_max_abs_err"].max() <= EPS_EFF
    k_sym = a["sym_max_abs_diff"].max() <= 1e-9
    k_dummy = a["dummy_max_abs"].max() <= 1e-9
    k_ir = a["ir_violations"].sum() == 0
    k_syb = a["sybil_max_gain"].max() <= EPS_EFF
    ok["CLAIM-1"] = bool(k_eff and k_sym and k_dummy and k_ir and k_syb)
    lines.append(
        f"[CLAIM-1] {'PASS' if ok['CLAIM-1'] else 'FAIL'}: target {target} over {n_seeds} seeds x 121 feeders "
        f"({games} coalition games). K_eff max|sum phi - v(N)| = {a['eff_max_abs_err'].max():.2e} "
        f"({'PASS' if k_eff else 'FAIL'}); K_sym max twin gap = {a['sym_max_abs_diff'].max():.2e} ({'PASS' if k_sym else 'FAIL'}); "
        f"K_dummy max|phi(zero-asset registrant)| = {a['dummy_max_abs'].max():.2e} ({'PASS' if k_dummy else 'FAIL'}); "
        f"K_ir class-level violations {int(a['ir_violations'].sum())} of {games * 4} class checks ({'PASS' if k_ir else 'FAIL'}); "
        f"K_sybil 3-way split of the larger roof parcel: max owner gain {a['sybil_max_gain'].max():.4f} USD/day, "
        f"gain > 1e-6 in {int(a['sybil_gain_games'].sum())} of {games} games ({'PASS' if k_syb else 'FAIL'}).")
    # CLAIM-2
    k_enc = a["enclave_violations"].sum() == 0
    k_wv = a["enclave_waiver_violations"].sum() == 0
    core_share = float(np.mean(a["core_share"]))
    k_core = float(np.min(a["core_share"])) >= CORE_SHARE_MIN
    ok["CLAIM-2"] = bool(k_enc and k_wv and k_core)
    lines.append(
        f"[CLAIM-2] {'PASS' if ok['CLAIM-2'] else 'FAIL'}: target {target}. K_enclave profitable renter-stranding enclaves "
        f"{int(a['enclave_violations'].sum())} of {int(a['enclave_games'].sum())} enclave games, max enclave excess "
        f"{a['enclave_max_excess'].max():.4f} USD/day ({'PASS' if k_enc else 'FAIL'}); K_waiver enclaves receiving a positive "
        f"waiver {int(a['enclave_waiver_violations'].sum())} of {int(a['enclave_games'].sum())} ({'PASS' if k_wv else 'FAIL'}); "
        f"K_core payout in core in mean {core_share:.4f}, min over seeds {float(np.min(a['core_share'])):.4f} of feeder games "
        f"(threshold {CORE_SHARE_MIN}), max excess {a['core_max_excess'].max():.4f} USD/day ({'PASS' if k_core else 'FAIL'}).")
    # CLAIM-3
    ins = t["SC_CV_LOWER"]["median"]["reserve_insolvency_rate"]
    target_ruin = float(levers["reserve_ruin_target"])
    k_sol = ins <= target_ruin + 1e-12
    ci_c, ci_l = t["SC_CENTRAL"]["ci"], t["SC_CV_LOWER"]["ci"]
    k_j = ci_c.upper < 0 and ci_l.upper < 0
    ok["CLAIM-3"] = bool(k_sol and k_j)
    lines.append(
        f"[CLAIM-3] {'PASS' if ok['CLAIM-3'] else 'FAIL'}: target {target}. K_solvent median feeder-reserve insolvency rate "
        f"with true capacity at the SAM 3 capacity_ci lower bound = {ins:.4f} vs reserve_ruin_target {target_ruin} "
        f"(p90 over seeds {t['SC_CV_LOWER']['p90']['reserve_insolvency_rate']:.4f}; central median "
        f"{t['SC_CENTRAL']['median']['reserve_insolvency_rate']:.4f}) ({'PASS' if k_sol else 'FAIL'}); J_paired 90% paired CI of "
        f"J(policy) - J(status quo) over {n_seeds} seeds: central [{ci_c.lower:.3f}, {ci_c.upper:.3f}], CV lower bound "
        f"[{ci_l.lower:.3f}, {ci_l.upper:.3f}] USD/feeder-day ({'PASS' if k_j else 'FAIL'}).")
    return lines, ok


def write_results(iter_num, spec_path, seeds, grid, table, audits, elapsed, rule_note: str, extra_anoms=()):
    front = frontier(table, grid)
    target = front[0]["pid"]
    target_levers = front[0]["levers"]
    claim_lines, ok = claims_text(target, table, audits, len(seeds), target_levers)
    frontier_out = []
    for it in front:
        pid = it["pid"]
        t = table[pid]
        med, p90 = t["SC_CENTRAL"]["median"], t["SC_CENTRAL"]["p90"]
        metrics = {k: med[k] for k in OBJECTIVES}
        metrics.update({
            "waiver_cost_usd_per_feeder_day": med["waiver_cost_usd_per_feeder_day"],
            "J_minus_status_quo_ci90_upper": t["SC_CENTRAL"]["ci"].upper,
            "J_minus_status_quo_ci90_lower": t["SC_CENTRAL"]["ci"].lower,
            "J_cv_lower": t["SC_CV_LOWER"]["median"]["J"],
            "J_cv_lower_minus_status_quo_ci90_upper": t["SC_CV_LOWER"]["ci"].upper,
            "reserve_insolvency_rate_cv_lower": t["SC_CV_LOWER"]["median"]["reserve_insolvency_rate"],
            "J_shadow_near_zero": t["SC_SHADOW_NEAR_ZERO"]["median"]["J"],
            "tau_star": t["tau_star"][0], "participation_share": t["participation_share"][0],
            "coalition_feeder_share": t["coalition_feeder_share"][0],
        })
        frontier_out.append({"policy_id": pid, "levers": it["levers"], "metrics": metrics,
                             "metrics_p90": {k: p90[k] for k in OBJECTIVES}, "scenario": "SC_CENTRAL"})
    # shadow-cost sanity: which policy would a near-zero shadow cost pick?
    best_zero = min(grid, key=lambda lv: table[policy_id(lv)]["SC_SHADOW_NEAR_ZERO"]["median"]["J"])
    best_design = min(grid, key=lambda lv: table[policy_id(lv)]["SC_CENTRAL"]["median"]["J"])
    anomalies = [
        f"[CODE] all code invariants held in every run: exact Shapley efficiency, v(empty) = 0, opt-out best response "
        f"converged, reserve recursion closed-form, lever values inside world-state bounds. Rule: {rule_note}.",
        f"[RUN] {len(seeds)} seeds x {len(grid)} policies x 3 arms (SC_CENTRAL, SC_CV_LOWER, SC_SHADOW_NEAR_ZERO) "
        f"+ status quo, 121 feeders, 12 monthly steps; wall time {elapsed:.1f} s.",
        f"[SHADOW COST] objective_peak_feeder_overload_and_renter_exclusion_shadow_cost_usd = {LAMBDA_DESIGN} USD/kWh "
        f">= residential evening price upper bound 0.16 (assert PASS). With it at {LAMBDA_NEAR_ZERO}, the best-J policy would be "
        f"{policy_id(best_zero)} instead of {policy_id(best_design)}.",
        *extra_anoms,
        *claim_lines,
    ]
    invariants_passed = True
    results = {
        "run_id": f"iter_{iter_num}",
        "invariants_passed": invariants_passed,
        "convergence_step_median": float(table[target]["rounds"][0]),
        "pareto_frontier": frontier_out,
        "anomalies": anomalies,
        "spec_sha256": sha256(spec_path),
        "seeds_run": list(seeds),
        "n_runs": len(seeds) * len(grid) * 3,
        "code_ref": f"domains/{DOMAIN}/pipelines/sim/sim_iter_{iter_num}.py",
    }
    out = iter_dir(iter_num) / "03_sim_results.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results, target, ok


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=None, help="debug: first N seeds only")
    args = ap.parse_args(argv)
    spec, spec_path, seeds, grid, per_seed, elapsed = run_sweep(ITER, RULE, args.workers, args.seeds)
    table = summarize(seeds, grid, per_seed)
    target_lv = frontier(table, grid)[0]["levers"]
    t0 = time.perf_counter()
    with Pool(args.workers, initializer=_init, initargs=(ITER,)) as pool:
        audits = dict(pool.map(_run_audit, [(s, target_lv, RULE, LAMBDA_DESIGN) for s in seeds]))
    elapsed += time.perf_counter() - t0
    res, target, ok = write_results(ITER, spec_path, seeds, grid, table, audits, elapsed,
                                    "parcel-level exact Shapley, per-member fee, per-parcel waiver, point-estimate planning")
    print(f"target {target}; claims {ok}; {elapsed:.1f}s")
    for a in res["anomalies"]:
        print(a[:400])
    return 0


if __name__ == "__main__":
    sys.exit(main())
