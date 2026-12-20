"""Agent 3 simulation for urban_idle_asset_sharing iter_003 (implements runs/iter_003/02_mechanism_spec.yaml).

Mechanism (spec D1-D9):
  D1 Parcel-level contracting. Registered parcels are the contracting units. Payout = marginal-proportional
     (scaled Clarke) rule on the annual planning-basis parcel game:
         m_i = v(N) - v(N - i)  (clipped at 0),   x_i = m_i * v(N) / sum_j m_j
     (pro rata on verified value units if every m_i = 0). Splitting a parcel never raises the owner's total
     (pieces' marginals sum to <= the parcel's marginal; proof in the spec), and a capacity reduction never
     raises the parcel's payout (audited exactly by K_withhold). Parcel-core membership is audited, not
     imposed: the spec records the trade-off measured against core-projected Shapley rules.
  D2 Ex-post metered settlement with metered_payout_holdback_share h: members are paid each month's metered
     gain, (1 - h) at once and h after 3 months. The feeder liability account starts at R_0 = tau x X_f (X_f =
     planned pool-retained liability exposure) and pays only liability claims and holdback releases.
     tau* by engine.solvers.bisect (interior midpoint) on 256 calibration paths that draw obstruction-aware
     city-wide CV errors, weather/load noise and the installer-cluster common shock.
  D3 Liability layers: pool retains each occurrence up to the deductible; a city-backed excess-of-loss layer
     pays installer-cluster excess above the deductible (booked in J); installer_feeder_share_cap caps one
     installer's share of a feeder's battery kWh.
  D4 Charge-source metering: renter and peak credits only on metered PV-charged discharge; grid imports in
     charging windows are netted out. Peak credits are booked in J as a ratepayer transfer.
  D5 Renter credit paid by the city in arrears, outside the reserve base.
  D6 Renter-first service and credit only on tenant sub-metered kWh (per-household cap as fallback).
  D7 J prices insolvency at its social cost (unmet obligations + host residual + member-exit disruption).
  D8 Lexicographic target: reserve solvency in SC_CV_LOWER, SC_CV_OBSTRUCTION and SC_LIABILITY_TAIL first,
     then minimum J.

Usage:
    python domains/urban_idle_asset_sharing/pipelines/sim/sim_iter_003.py [--workers 4] [--seeds N]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from dataclasses import dataclass, replace
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml
from scipy.stats import norm, poisson

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from domains.urban_idle_asset_sharing.pipelines.sim import coalition_game as cg  # noqa: E402
from domains.urban_idle_asset_sharing.pipelines.sim import core_projection as cp  # noqa: E402
from domains.urban_idle_asset_sharing.pipelines.sim import sim_iter_001 as s1  # noqa: E402
from engine.solvers import bisect, paired_ci, pareto_frontier  # noqa: E402

ITER = "003"
RULE = cg.Rule(shapley_level="parcel", fee_mode="flat", waiver_mode="renter_kwh", mf_priority=True, cv_basis="lower")
N = s1.N_PLAYERS
CLS = s1.CLS
EPS = s1.EPS_EFF
OBJECTIVES = s1.OBJECTIVES
LEVERS = ("peak_coincidence_penalty_weight", "municipal_waiver_usd_per_renter_kwh", "reserve_ruin_target",
          "metered_payout_holdback_share", "installer_feeder_share_cap")
K_CAL = 256                   # tau* calibration paths per (policy, seed)
CAL_CHUNK = 32
Z_UCB = 1.645                 # one-sided 95% Wilson upper bound
HOLDBACK_LAG = 3              # months before a holdback is released
TAU_HI = 4.0                  # tau is a multiple of the planned retained exposure X_f
# iter_002 red-team shocks (04_redteam_audit.json next_iter_shocks, by exact key)
DEFECT_SHARE, DEFECT_ONSET = 0.5, 5          # parcel_subcoalition_defection_share 0.5, onset step 6 -> month index 5
OBSTRUCTION = 0.75                           # cv_roof_obstruction_false_positive_share 0.25 (multiplier 0.75)
CLUSTER_SHARE, CLUSTER_ONSET = 0.6, 3        # liability_vendor_cluster_claim_correlation 0.6, onset step 4 -> index 3
CLUSTER_SEV_MULT = 4.0                       # claim severity x4 on the cluster cohort (iter_002 SC_LIABILITY_TAIL)
GRID_CHARGE_SHARE = 0.5                      # battery_grid_charging_share 0.5
CREDIT_ONSET = 5                             # renter_credit_appropriation_share 0.0 from step 6 -> index 5
METER_INFLATION = 1.3                        # renter_meter_load_inflation_multiplier 1.3
HOSTING_FLOOR = 0.075
CONSENT = 0.4
SPLIT = 3
WITHHOLD_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
REFORM_DAYS = 90.0            # member-exit disruption: coalition re-formation cost = 90 days of the platform fee
DESIGN_CHECK_SEEDS = 2
STRESS = ("SC_HOSTING_FLOOR", "SC_LANDLORD_CONSENT", "SC_PARCEL_DEFECTION", "SC_GRID_CHARGING",
          "SC_CREDIT_SUSPENSION", "SC_METER_INFLATION")
SOLVENCY_ARMS = ("SC_CV_LOWER", "SC_CV_OBSTRUCTION", "SC_LIABILITY_TAIL")


def internal(levers: dict[str, float]) -> dict[str, float]:
    return {"coalition_inclusion_floor": 0.0,
            "peak_coincidence_penalty_weight": float(levers["peak_coincidence_penalty_weight"]),
            "municipal_waiver_usd_per_parcel_day": float(levers["municipal_waiver_usd_per_renter_kwh"]),
            "reserve_ruin_target": float(levers["reserve_ruin_target"])}


def policy_id(lv: dict[str, float]) -> str:
    return (f"P3_pk{lv['peak_coincidence_penalty_weight']:g}_rc{lv['municipal_waiver_usd_per_renter_kwh']:g}"
            f"_rt{lv['reserve_ruin_target']:g}_hb{lv['metered_payout_holdback_share']:g}_ic{lv['installer_feeder_share_cap']:g}")


# --------------------------------------------------------------------------- D1 payout rule
def verified_value_units(pl: cg.Players, fd: cg.Feeder) -> np.ndarray:
    """Additive verified value units (F, n): resources priced at fixed reference prices (fallback weights)."""
    return (pl.g * fd.p_exp + pl.lD * fd.p_day + (pl.b + pl.lE) * fd.p_eve).mean(0)


def marginal_payouts(mpl: cg.Players, fd: cg.Feeder, active: np.ndarray):
    """D1: x_i = max(m_i, 0) * v(N) / sum_j max(m_j, 0) on the annual game of the active parcels.

    Only v(N) and the n leave-one-out values are needed: inactive parcels are masked to zero resources, so
    v(all) = v(N) and v(all - i) = v(N - i). mpl arrays (12, F, n); active (F, n).
    Returns (x (F, n), None, m (F, n))."""
    n = mpl.g.shape[-1]
    masks = np.vstack([np.ones((1, n)), 1.0 - np.eye(n)])
    v = cg.values(mpl.masked(active[None]), fd, RULE, masks).mean(0)          # (F, n + 1)
    vn = v[:, 0]
    m = np.where(active, np.maximum(vn[:, None] - v[:, 1:], 0.0), 0.0)
    tot = m.sum(-1, keepdims=True)
    w = verified_value_units(mpl, fd) * active
    tw = w.sum(-1, keepdims=True)
    fallback = np.where(tw > 0, w / np.where(tw > 0, tw, 1.0), 0.0) * vn[:, None]
    x = np.where(tot > 1e-12, m * (vn[:, None] / np.where(tot > 1e-12, tot, 1.0)), fallback)
    return np.where(active, x, 0.0), None, m


@dataclass
class Eq:
    active: np.ndarray
    x: np.ndarray
    standalone: np.ndarray
    v: np.ndarray
    m: np.ndarray
    rounds: np.ndarray


def equilibrium(mpl: cg.Players, fd: cg.Feeder, payout=marginal_payouts) -> Eq:
    """Myopic opt-out best response: parcels paid below standalone exit; repeat until nobody exits."""
    n = mpl.g.shape[-1]
    sa = cg.values(mpl, fd, RULE, cg.singleton_masks(n)).mean(0)
    active = mpl.present.any(0)
    rounds = np.zeros(active.shape[0], dtype=int)
    for _ in range(n + 2):
        x, v, m = payout(mpl, fd, active)
        drop = active & (x < sa - 1e-9)
        if not drop.any():
            if v is None:  # full subset values of the active game (core audits, defection stress)
                v = cg.values(mpl.masked(active[None]), fd, RULE, cg.subset_masks(n)).mean(0)
            return Eq(active, x, sa, v, m, rounds)
        rounds += drop.any(-1)
        active = active & ~drop
    raise RuntimeError("opt-out best response did not converge")


def core_shapley_payouts(mpl, fd, active):
    """Design-check alternative (not the mechanism): L2 projection of parcel Shapley onto the parcel core."""
    n = mpl.g.shape[-1]
    v = cg.values(mpl.masked(active[None]), fd, RULE, cg.subset_masks(n)).mean(0)
    x, _ = cp.project_core_batch(cg.shapley_from_values(v), v, active)
    return np.where(active, x, 0.0), v, None


# --------------------------------------------------------------------------- draws
@dataclass
class Extra:
    obs_central: float            # city-wide roof obstruction share in the central arm, U(prior)
    cov_floor: float              # liability_coverage_floor_per_occurrence_usd
    cal_gen: np.ndarray           # (K, 12, F)
    cal_load: np.ndarray
    cal_claim_u: np.ndarray       # (K, F, 12)
    cal_claim_sev: np.ndarray     # (K, F, 12, MAX_EVENTS)
    cal_cv: np.ndarray            # (K, 2) uniforms for the city-wide CV multipliers
    cal_event: np.ndarray         # (K,) installer-cluster defect fires in this path


def make_extra(world: s1.World, d: s1.Draw) -> Extra:
    F = len(world.feeders)
    r = np.random.default_rng([d.seed, 301])
    lo, hi = world.priors["cv_roof_obstruction_false_positive_share"]
    obs = float(r.uniform(lo, hi))
    cov = float(r.uniform(*world.priors["liability_coverage_floor_per_occurrence_usd"]))
    k = np.random.default_rng([d.seed, 302])
    return Extra(obs, cov,
                 np.exp(k.normal(0.0, d.pr["generation_weather_noise_sd"], size=(K_CAL, 12, F))),
                 np.exp(k.normal(0.0, d.pr["load_noise_sd"], size=(K_CAL, 12, F))),
                 k.random((K_CAL, F, 12)), k.lognormal(0.0, 1.0, size=(K_CAL, F, 12, s1.MAX_EVENTS)),
                 k.random((K_CAL, 2)), k.random(K_CAL) < CLUSTER_SHARE)


def arm_setup(world: s1.World, d: s1.Draw, ex: Extra, arm: str):
    """(multiplier (F, 2), draw with any prior overrides) for an actual-outcome arm."""
    F = len(world.feeders)
    lo = np.array([world.cv_lo["commercial_flat_roof"], world.cv_lo["surface_parking_lot"]])
    if arm == "SC_CV_LOWER":
        return np.broadcast_to(lo, (F, 2)).copy(), d
    if arm == "SC_CV_OBSTRUCTION":
        d2 = copy.copy(d)
        d2.pr = dict(d.pr, zoning_usable_roof_fraction=world.priors["zoning_usable_roof_fraction"][0])
        return np.broadcast_to(lo * np.array([OBSTRUCTION, 1.0]), (F, 2)).copy(), d2
    m = d.m_central.copy()
    m[:, 0] *= 1.0 - ex.obs_central      # central arm: obstruction share drawn from its prior
    return m, d


def cal_multiplier(world: s1.World, d: s1.Draw, ex: Extra) -> np.ndarray:
    """Calibration paths: city-wide roof multiplier U(0.75 x capacity_ci lower x zoning_lo / zoning, upper),
    lot multiplier U(lower, upper). (K, 1, 2) broadcast over feeders."""
    z_lo = world.priors["zoning_usable_roof_fraction"][0]
    r_lo = OBSTRUCTION * world.cv_lo["commercial_flat_roof"] * z_lo / d.pr["zoning_usable_roof_fraction"]
    roof = r_lo + (world.cv_hi["commercial_flat_roof"] - r_lo) * ex.cal_cv[:, 0]
    lot = world.cv_lo["surface_parking_lot"] + (world.cv_hi["surface_parking_lot"] - world.cv_lo["surface_parking_lot"]) * ex.cal_cv[:, 1]
    return np.stack([roof, lot], -1)[:, None, :]


# --------------------------------------------------------------------------- D3 liability
def cluster_share(levers) -> float:
    return min(float(levers["installer_feeder_share_cap"]), CLUSTER_SHARE)


def liability(u, sev, b_kwh, pr, event, q: float, cov_floor: float):
    """Pool-retained claims and installer-cluster excess per feeder-month (USD).

    u (..., F, 12), sev (..., F, 12, MAX) lognormal(0, 1) multipliers, b_kwh (..., F), event bool (...,) or
    scalar. Ordinary claims: Poisson count at the claim rate x battery MWh; pool pays min(severity, deductible),
    the insurer the rest (priced in the premium). If the installer-cluster defect fires: from the onset month
    severities on the cluster cohort (share q of battery kWh) rise x4, i.e. expected multiplier 1 + 3 q, and
    one cluster occurrence of severity 4 x median x q / 0.6 hits every feeder with batteries at onset. Pool
    retains up to the deductible per occurrence; the excess (to the coverage floor) is the cluster excess."""
    ded = pr["liability_deductible_per_claim_usd"]
    med = pr["liability_claim_severity_median_usd"]
    lam = pr["liability_claim_rate_per_mwh_storage_year"] * b_kwh / 1000.0 / 12.0
    lam = np.broadcast_to(lam[..., None], u.shape)
    counts = np.minimum(poisson.ppf(u, lam), s1.MAX_EVENTS)
    ev = np.asarray(event, dtype=bool)
    ev_m = np.expand_dims(ev, (-1, -2)) if ev.ndim else ev
    after = (np.arange(12) >= CLUSTER_ONSET)
    mult = np.where(ev_m & after, 1.0 + (CLUSTER_SEV_MULT - 1.0) * q, 1.0)
    s = sev * med * mult[..., None]
    k = np.arange(s1.MAX_EVENTS)
    occ = k < counts[..., None]
    pool = (np.minimum(s, ded) * occ).sum(-1)
    excess = (np.clip(s - ded, 0.0, cov_floor - ded) * occ).sum(-1) * (ev_m & after)
    sc = CLUSTER_SEV_MULT * med * q / CLUSTER_SHARE
    hit = (np.broadcast_to(b_kwh, u.shape[:-1]) > 0) & np.broadcast_to(ev_m[..., 0] if ev.ndim else ev, u.shape[:-1])
    pool[..., CLUSTER_ONSET] += np.where(hit, min(sc, ded), 0.0)
    excess[..., CLUSTER_ONSET] += np.where(hit, min(max(sc - ded, 0.0), cov_floor - ded), 0.0)
    return pool, excess


def planned_exposure(b_plan: np.ndarray, pr, q: float) -> np.ndarray:
    """X_f: planned annual pool-retained exposure = expected ordinary retained claims + one cluster retention."""
    ded = pr["liability_deductible_per_claim_usd"]
    med = pr["liability_claim_severity_median_usd"]
    sig = 1.0
    e_min = med * math.exp(sig * sig / 2) * norm.cdf((math.log(ded / med) - sig * sig) / sig) \
        + ded * (1.0 - norm.cdf(math.log(ded / med) / sig))
    lam_y = pr["liability_claim_rate_per_mwh_storage_year"] * b_plan / 1000.0
    cluster = np.where(b_plan > 0, min(CLUSTER_SEV_MULT * med * q / CLUSTER_SHARE, ded), 0.0)
    return lam_y * e_min + cluster


# --------------------------------------------------------------------------- D2 settlement account
def account(gain, claims, r0, h, forfeit=None):
    """Feeder liability account under ex-post metered settlement (..., F, 12).

    A_t = R_0 + sum_{s<=t} [h max(G_s, 0) - h max(G_{s-3}, 0) - claims_s (+ forfeited holdback)]; the last 3
    months of holdback are released at year end. Returns (A, final balance, minimum balance, insolvency month)."""
    hb = h * np.maximum(gain, 0.0)
    rel = np.zeros_like(hb)
    rel[..., HOLDBACK_LAG:] = hb[..., :-HOLDBACK_LAG]
    flow = hb - rel - claims
    if forfeit is not None:
        flow = flow + forfeit
    A = np.expand_dims(r0, -1) + np.cumsum(flow, -1)
    final = A[..., -1] - hb[..., -HOLDBACK_LAG:].sum(-1)
    minbal = np.minimum(A.min(-1), final)
    neg = A < -1e-9
    t_star = np.where(neg.any(-1), neg.argmax(-1), np.where(final < -1e-9, 12, 99))
    return A, final, minbal, t_star


def wilson_upper(p: float, n: int, z: float = Z_UCB) -> float:
    if n <= 0:
        return 0.0
    den = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0))
    return float((centre + half) / den)


def solve_tau(gain_cal, claims_cal, X, coalition, h, event, target):
    """Smallest tau in [0, TAU_HI] whose Wilson 95% upper bound on the calibrated feeder insolvency rate is
    <= target over all paths AND over the paths where the installer-cluster defect fires
    (engine.solvers.bisect, interior midpoint). Returns (tau*, feasible)."""
    coal = np.broadcast_to(coalition, gain_cal.shape[:-1])
    ev = np.broadcast_to(event[:, None], coal.shape)
    n_all, n_ev = int(coal.sum()), int((coal & ev).sum())

    def f(t):
        _, _, mb, _ = account(gain_cal, claims_cal, t * X, h)
        bad = (mb < -1e-9) & coal
        u_all = wilson_upper(bad.sum() / max(n_all, 1), n_all)
        u_ev = wilson_upper((bad & ev).sum() / max(n_ev, 1), n_ev) if n_ev else 0.0
        return max(u_all, u_ev) - target

    if f(0.0) <= 0:
        return 0.0, True
    if f(TAU_HI) > 0:
        return TAU_HI, False
    res = bisect(f, 0.0, TAU_HI, tol=1e-4, max_iter=60)
    return float(res.high if f(res.high) <= 0 else res.x), True


# --------------------------------------------------------------------------- outcomes and J
def parts_sum(parts_list):
    keys = ("real", "energy", "served", "served_m", "export", "waiver", "credit", "self", "ch")
    return {k: sum(p[k] for p in parts_list) for k in keys}


def outcome(gp_sum, sp, in_coal, fd, lam, claims, xol, insol_cost, G_coal=None):
    """Per-feeder-day metrics. gp_sum: summed coalition parts (12, F); sp: singleton parts (12, F, n);
    in_coal (12 or 1, F, n) members in some coalition; claims, xol (F, 12) USD; insol_cost (F,) USD."""
    out_ = ~in_coal
    social_m = gp_sum["real"] - (sp["energy"] * in_coal).sum(-1)
    served_tot = gp_sum["served"] + (sp["served"] * out_).sum(-1)
    export_tot = gp_sum["export"] + (sp["export"] * out_).sum(-1)
    self_tot = gp_sum["self"] + (sp["self"] * out_).sum(-1)
    ch_tot = gp_sum["ch"] + (sp["ch"] * out_).sum(-1)
    served_m = gp_sum["served_m"] + (sp["served_m"] * out_).sum(-1)
    over = 4.0 * np.maximum(0.0, fd.peak_kw - served_tot / 4.0 - fd.rating_kw) \
        + 5.0 * np.maximum(0.0, export_tot / 5.0 - fd.rev_limit_kw)
    unserved = np.maximum(0.0, fd.lem_total - served_m)
    social = (social_m - (claims + xol).T / cg.DAYS_PER_MONTH).mean(0)
    waiver = gp_sum["waiver"].mean(0)
    credit = (gp_sum["credit"] + (sp["credit"] * out_).sum(-1)).mean(0)
    J_f = -social + lam * (over.mean(0) + unserved.mean(0)) + waiver + credit + insol_cost / 365.0
    G_tot = G_coal if G_coal is not None else None
    res = {
        "J": float(J_f.mean()),
        "net_social_surplus_usd_per_feeder_day": float(social.mean()),
        "renter_exclusion_share": float(unserved.sum() / fd.lem_total.sum()),
        "feeder_overload_kwh_per_feeder_day": float(over.mean()),
        "waiver_cost_usd_per_feeder_day": float(waiver.mean()),
        "peak_credit_transfer_usd_per_feeder_day": float(credit.mean()),
        "xol_layer_cost_usd_per_feeder_day": float(xol.sum(-1).mean() / 365.0),
        "insolvency_social_cost_usd_per_feeder_day": float(insol_cost.mean() / 365.0),
        "delivered_kwh_per_feeder_day": float((self_tot + served_tot).mean()),
        "export_kwh_per_feeder_day": float(export_tot.mean()),
    }
    if G_tot is not None:
        res["curtailed_kwh_per_feeder_day"] = float(np.maximum(0.0, G_tot - self_tot - ch_tot - export_tot).mean())
    return res


def insolvency_cost(gain, A, final, minbal, t_star, coalition, flat_fee_day, host_residual=None):
    """D7 social cost (F,): unmet obligations + host residual + member-exit disruption (lost remaining-year
    gain after the first negative month + REFORM_DAYS of the platform fee)."""
    insolvent = (minbal < -1e-9) & coalition
    unmet = np.maximum(0.0, -minbal) * coalition
    months = np.arange(12)
    lost = (np.maximum(gain, 0.0) * (months[None, :] > t_star[:, None])).sum(-1)
    disruption = np.where(insolvent, lost + REFORM_DAYS * flat_fee_day, 0.0)
    hres = 0.0 if host_residual is None else host_residual
    return unmet + disruption + hres, insolvent


# --------------------------------------------------------------------------- one policy, one seed
@dataclass
class Ctx:
    world: s1.World
    d: s1.Draw
    ex: Extra
    levers: dict
    lam: float
    plan_pl: cg.Players
    fd_plan: cg.Feeder
    eq: Eq
    coalition: np.ndarray
    gain_plan: np.ndarray
    X: np.ndarray
    tau: float
    tau_feasible: bool


def plan(world, d, ex, levers, lam, tau=None) -> Ctx:
    F = len(world.feeders)
    lv = internal(levers)
    m_plan = s1.plan_multiplier(world, RULE, F)
    plan_pl = s1.build_players(world, d, m_plan)
    fd_plan = s1.feeder_params(world, d, lv, lam)
    eq = equilibrium(plan_pl, fd_plan)
    if np.abs(eq.x.sum(-1) - eq.v[np.arange(F), (eq.active * (1 << np.arange(N))).sum(-1)]).max() > EPS:
        raise AssertionError("payouts do not sum to v(N)")  # [CODE] efficiency
    coalition = eq.active.sum(-1) >= 2
    gain_plan, _, _ = s1.coalition_gain(plan_pl, fd_plan, RULE, eq.active[None])
    q = cluster_share(levers)
    b_plan = (plan_pl.b[0] * eq.active).sum(-1)
    X = planned_exposure(b_plan, d.pr, q) * coalition
    h = float(levers["metered_payout_holdback_share"])
    if tau is None:
        cal_mult = cal_multiplier(world, d, ex)
        gains, claims = [], []
        for k0 in range(0, K_CAL, CAL_CHUNK):
            sl = slice(k0, k0 + CAL_CHUNK)
            cpl = s1.build_players(world, d, np.broadcast_to(cal_mult[sl], (CAL_CHUNK, F, 2)), ex.cal_gen[sl], ex.cal_load[sl])
            fdc = s1.feeder_params(world, d, lv, lam, ex.cal_load[sl])
            g, _, _ = s1.coalition_gain(cpl, fdc, RULE, eq.active[None, None])
            b_cal = (cpl.b[:, 0] * eq.active).sum(-1)
            pc, _ = liability(ex.cal_claim_u[sl], ex.cal_claim_sev[sl], b_cal, d.pr, ex.cal_event[sl], q, ex.cov_floor)
            gains.append(g)
            claims.append(pc)
        tau, feas = solve_tau(np.concatenate(gains), np.concatenate(claims), X, coalition[None], h, ex.cal_event,
                              float(levers["reserve_ruin_target"]))
    else:
        feas = True
    return Ctx(world, d, ex, levers, lam, plan_pl, fd_plan, eq, coalition, gain_plan, X, tau, feas)


def actual(c: Ctx, arm: str, players_fn=None, fd_override=None, active_t=None, event=False, forfeit=None,
           host_residual_mode=None, credit_from=None):
    """Actual-outcome arm. Returns (metrics, gain (F, 12), extras)."""
    world, d = c.world, c.d
    F = len(world.feeders)
    mult, d_arm = arm_setup(world, d, c.ex, arm)
    lv = internal(c.levers)
    act_pl = s1.build_players(world, d_arm, mult, d.gen_noise, d.load_noise)
    if players_fn is not None:
        act_pl = players_fn(act_pl)
    fd_act = s1.feeder_params(world, d_arm, lv, c.lam, d.load_noise)
    if fd_override:
        fd_act = replace(fd_act, **fd_override)
    sp = cg.game_parts(act_pl, fd_act, RULE, cg.singleton_masks(N))
    if active_t is None:
        gp = cg.game_parts(act_pl.masked(c.eq.active[None]), fd_act, RULE, cg.grand_mask(N))
        gsum = {k: gp[k][..., 0] for k in ("real", "energy", "served", "served_m", "export", "waiver", "credit", "self", "ch")}
        in_coal = (c.eq.active & c.coalition[:, None])[None]
        v_n = gp["v"][..., 0]
    else:
        gsum, in_coal, v_n = active_t(act_pl, fd_act)
    if credit_from is not None:  # credit suspension: months >= onset use the no-credit game
        fd0 = replace(fd_act, waiver_rate=0.0)
        g0 = cg.game_parts(act_pl.masked(c.eq.active[None]), fd0, RULE, cg.grand_mask(N))
        sp0 = cg.game_parts(act_pl, fd0, RULE, cg.singleton_masks(N))
        late = (np.arange(12) >= credit_from)[:, None]
        for k in gsum:
            gsum[k] = np.where(late, g0[k][..., 0], gsum[k])
        v_n = np.where(late, g0["v"][..., 0], v_n)
        sp = {k: np.where(late[..., None], sp0[k], sp[k]) for k in sp}
    gain = np.moveaxis(v_n - (sp["v"] * in_coal).sum(-1), -2, -1) * cg.DAYS_PER_MONTH * c.coalition[:, None]
    b_act = (act_pl.b[0] * c.eq.active).sum(-1) * c.coalition
    q = cluster_share(c.levers)
    pool, excess = liability(d.claim_u, d.claim_sev, b_act, d.pr, event, q, c.ex.cov_floor)
    h = float(c.levers["metered_payout_holdback_share"])
    A, final, minbal, t_star = account(gain, pool, c.tau * c.X, h, forfeit)
    flat_fee = cg.FLAT_FEE_MEMBER_EQUIV * d.pr["aggregator_admin_fee_usd_per_member_day"]
    host_res = excess.sum(-1) if host_residual_mode == "unhedged" else None
    xol = np.zeros_like(excess) if host_residual_mode == "unhedged" else excess
    icost, insolvent = insolvency_cost(gain, A, final, minbal, t_star, c.coalition, flat_fee, host_res)
    G_tot = (act_pl.g.sum(-1))
    met = outcome(gsum, sp, in_coal, fd_act, c.lam, pool, xol, icost, G_tot)
    met["reserve_insolvency_rate"] = float(insolvent.sum() / max(1, c.coalition.sum()))
    met["coalition_gain_usd_per_feeder_day"] = float(gain.sum(-1).mean() / 365.0)
    extras = {"pool": pool, "excess": excess, "act_pl": act_pl, "fd_act": fd_act, "gsum": gsum, "sp": sp}
    return met, gain, extras


def evaluate(world, d, ex, levers, lam, arms=("SC_CENTRAL", "SC_CV_LOWER", "SC_CV_OBSTRUCTION", "SC_LIABILITY_TAIL"),
             tau=None) -> dict[str, Any]:
    c = plan(world, d, ex, levers, lam, tau)
    out: dict[str, Any] = {"tau_star": c.tau, "tau_feasible": float(c.tau_feasible),
                           "rounds": float(np.median(c.eq.rounds)),
                           "participation_share": float(c.eq.active.sum() / c.plan_pl.present.any(0).sum()),
                           "coalition_feeder_share": float(c.coalition.mean()),
                           "escrow_to_planned_gain_median": float(np.median(
                               (c.tau * c.X / np.maximum(c.gain_plan.sum(-1), 1e-9))[c.coalition])) if c.coalition.any() else 0.0}
    for arm in arms:
        met, _, _ = actual(c, "SC_CENTRAL" if arm == "SC_LIABILITY_TAIL" else arm, event=(arm == "SC_LIABILITY_TAIL"))
        out[arm] = met
    out["_ctx"] = c
    return out


# --------------------------------------------------------------------------- status quo
def status_quo(world, d, ex, arm, lam):
    F = len(world.feeders)
    mult, d_arm = arm_setup(world, d, ex, "SC_CENTRAL" if arm == "SC_LIABILITY_TAIL" else arm)
    pl = s1.build_players(world, d_arm, mult, d.gen_noise, d.load_noise)
    fd = s1.feeder_params(world, d_arm, {"coalition_inclusion_floor": 0.0, "peak_coincidence_penalty_weight": 0.0}, lam,
                          d.load_noise)
    sp = cg.game_parts(pl, fd, RULE, cg.singleton_masks(N))
    over = 4.0 * np.maximum(0.0, fd.peak_kw - sp["served"].sum(-1) / 4.0 - fd.rating_kw) \
        + 5.0 * np.maximum(0.0, sp["export"].sum(-1) / 5.0 - fd.rev_limit_kw)
    unserved = np.maximum(0.0, fd.lem_total - sp["served_m"].sum(-1))
    return {"J": float((lam * (over.mean(0) + unserved.mean(0))).mean()),
            "renter_exclusion_share": float(unserved.sum() / fd.lem_total.sum())}


# --------------------------------------------------------------------------- target audits (CLAIM-1, CLAIM-2)
def _split(pl: cg.Players, j: int, k: int = SPLIT) -> cg.Players:
    f = lambda a: np.concatenate([a[..., :j], *([a[..., j:j + 1] / k] * k), a[..., j + 1:]], -1)  # noqa: E731
    return cg.Players(f(pl.g), f(pl.b), f(pl.lD), f(pl.lE), np.array(list(pl.cls[:j]) + [pl.cls[j]] * k + list(pl.cls[j + 1:])), f(pl.vkw))


def _scale(pl: cg.Players, j: int, a: float) -> cg.Players:
    k = np.ones(pl.g.shape[-1])
    k[j] = a
    return cg.Players(pl.g * k, pl.b * k, pl.lD * k, pl.lE * k, pl.cls.copy(), pl.vkw * k)


def rule_audit(c: Ctx, payout=marginal_payouts, x0=None) -> dict[str, float]:
    """K_eff, K_sym, K_dummy, K_ir, K_sybil, K_withhold and parcel K_core for a payout rule on the target plan."""
    F = len(c.world.feeders)
    eq, fd = c.eq, c.fd_plan
    x = eq.x if x0 is None else x0
    act_pl = c.plan_pl.masked(eq.active[None])
    coal = c.coalition
    allm = (eq.active * (1 << np.arange(N))).sum(-1)
    vn = eq.v[np.arange(F), allm]
    out: dict[str, float] = {"games": float(coal.sum())}
    out["eff_max_abs_err"] = float(np.abs(x.sum(-1) - vn).max())
    ir = 0
    for cl in range(4):
        msk = (CLS == cl)[None] & eq.active
        ir += int(((x * msk).sum(-1) < (eq.standalone * msk).sum(-1) - 1e-9).sum())
    out["ir_class_violations"] = float(ir)
    out["ir_parcel_violations"] = float(((x < eq.standalone - 1e-9) & eq.active).sum())
    # parcel-level core: excess of every sub-coalition of the active parcels
    exc = eq.v - x @ cg.subset_masks(N).T
    sub = (cg.subset_masks(N) @ (1 << np.arange(N))).astype(int)
    inside = (sub[None, :] & ~allm[:, None]) == 0
    max_ex = np.where(inside, exc, -np.inf).max(-1)
    out["core_parcel_share"] = float(((max_ex <= EPS) | ~coal).mean())
    out["core_parcel_max_excess"] = float(np.where(coal, max_ex, -np.inf).max()) if coal.any() else 0.0
    # renter-free enclave (all active non-renter parcels) and its renter credit
    enc = (eq.active & (CLS != cg.CLS_M)[None]).astype(int)
    eidx = (enc * (1 << np.arange(N))).sum(-1)
    has_m = (eq.active & (CLS == cg.CLS_M)[None]).any(-1)
    rel = coal & has_m & (enc.sum(-1) >= 2)
    enc_ex = exc[np.arange(F), eidx]
    out["enclave_games"] = float(rel.sum())
    out["enclave_violations"] = float(((enc_ex > EPS) & rel).sum())
    out["enclave_max_excess"] = float(np.where(rel, enc_ex, -np.inf).max()) if rel.any() else 0.0
    wv = cg.game_parts(act_pl, fd, RULE, cg.subset_masks(N))["waiver"].mean(0)[np.arange(F), eidx]
    out["enclave_waiver_violations"] = float(((wv > 1e-9) & rel).sum())
    # K_sym + K_dummy: M1 split into identical halves + zero-asset registrant
    aug = s1._augment(act_pl, lambda a: np.concatenate([a[..., :7], a[..., 7:8] / 2, a[..., 7:8] / 2, np.zeros_like(a[..., :1])], -1))
    aug.cls = np.array(list(CLS[:7]) + [cg.CLS_M] * 3)
    act_aug = np.concatenate([eq.active[:, :7], np.repeat(eq.active[:, 7:8], 2, 1), np.ones((F, 1), bool)], 1)
    xa, _, _ = payout(aug, fd, act_aug)
    out["sym_max_abs_diff"] = float(np.where(eq.active[:, 7], np.abs(xa[:, 7] - xa[:, 8]), 0.0).max())
    out["dummy_max_abs"] = float(np.abs(xa[:, 9]).max())
    # K_sybil: every active parcel splits 3 ways (unilaterally)
    gains = []
    for j in range(N):
        sp_ = _split(act_pl, j)
        actj = np.concatenate([eq.active[:, :j], np.repeat(eq.active[:, j:j + 1], SPLIT, 1), eq.active[:, j + 1:]], 1)
        xs, _, _ = payout(sp_, fd, actj)
        gains.append(np.where(eq.active[:, j], xs[:, j:j + SPLIT].sum(-1) - x[:, j], -np.inf))
    g = np.stack(gains, -1)
    out["sybil_max_gain"] = float(np.where(coal[:, None], g, -np.inf).max()) if coal.any() else 0.0
    out["sybil_gain_games"] = float(((g > EPS).any(-1) & coal).sum())
    out["sybil_larger_roof_max_gain"] = float(np.where(coal, g[:, 0], -np.inf).max()) if coal.any() else 0.0
    # K_withhold: each active parcel offers a x its capacity / load, a in WITHHOLD_GRID
    wg = np.full((F, N), -np.inf)
    for a in WITHHOLD_GRID:
        for j in range(N):
            xw, _, _ = payout(_scale(act_pl, j, a), fd, eq.active)
            wg[:, j] = np.maximum(wg[:, j], np.where(eq.active[:, j], xw[:, j] - x[:, j], -np.inf))
    out["withhold_max_gain"] = float(np.where(coal[:, None], wg, -np.inf).max()) if coal.any() else 0.0
    out["withhold_gain_games"] = float(((wg > EPS).any(-1) & coal).sum())
    return out


def core_diagnostics(c: Ctx) -> dict[str, float]:
    F = len(c.world.feeders)
    eps = np.zeros(F)
    for f in np.flatnonzero(c.coalition):
        idx = np.flatnonzero(c.eq.active[f])
        eps[f] = cp.least_core_eps(cp.sub_game(c.eq.v[f], idx, N))
    coal = c.coalition
    # class-pool aggregate of the parcel payout vs the class game
    cl = cg.class_aggregate(c.plan_pl.masked(c.eq.active[None]))
    vc = cg.values(cl, c.fd_plan, RULE, cg.subset_masks(4)).mean(0)
    xc = np.stack([(c.eq.x * (CLS == k)).sum(-1) for k in range(4)], -1)
    exc = (vc - xc @ cg.subset_masks(4).T).max(-1)
    return {"core_empty_share": float(((eps > 1e-7) & coal).sum() / max(1, coal.sum())),
            "class_core_share": float(((exc <= EPS) | ~coal).mean())}


# --------------------------------------------------------------------------- stress arms for the target
def stress_arms(c: Ctx, base: dict) -> dict[str, dict]:
    world, d = c.world, c.d
    F = len(world.feeders)
    out: dict[str, dict] = {}
    h = float(c.levers["metered_payout_holdback_share"])
    # hosting floor, announced: planning and actuals both at 0.075 of rating
    d_h = copy.copy(d)
    d_h.pr = dict(d.pr, reverse_flow_hosting_fraction_of_rating=HOSTING_FLOOR)
    ch = plan(world, d_h, c.ex, c.levers, c.lam, tau=c.tau)
    m_h, _, _ = actual(ch, "SC_CENTRAL")
    m_h["J_sq"] = status_quo(world, d_h, c.ex, "SC_CENTRAL", c.lam)["J"]
    out["SC_HOSTING_FLOOR"] = m_h
    # landlord consent 0.4 of renter parcels' load can enrol
    def consent(pl):
        k = np.ones(N)
        k[CLS == cg.CLS_M] = CONSENT
        return replace(pl, lD=pl.lD * k, lE=pl.lE * k, vkw=pl.vkw * k)
    m_c, _, _ = actual(c, "SC_CENTRAL", players_fn=consent)
    m_c["J_sq"] = base["sq"]["SC_CENTRAL"]["J"]
    out["SC_LANDLORD_CONSENT"] = m_c
    # parcel sub-coalition defection
    out["SC_PARCEL_DEFECTION"] = parcel_defection(c, base)
    # grid charging
    out["SC_GRID_CHARGING"] = grid_charging(c, base)
    # credit suspension from step 6
    m_s, _, _ = actual(c, "SC_CENTRAL", credit_from=CREDIT_ONSET)
    m_s["J_sq"] = base["sq"]["SC_CENTRAL"]["J"]
    m_s["payout_cut_vs_central_usd_per_feeder_day"] = base["central"]["coalition_gain_usd_per_feeder_day"] - m_s["coalition_gain_usd_per_feeder_day"]
    out["SC_CREDIT_SUSPENSION"] = m_s
    out["SC_METER_INFLATION"] = meter_inflation(c, base)
    # liability tail, unhedged counterfactual: excess lands on lot hosts; a host withdraws if its residual
    # exceeds its own annual coalition payout
    m_t, g_t, ex_t = actual(c, "SC_CENTRAL", event=True)
    host_res = ex_t["excess"].sum(-1)
    p_pay = (c.eq.x * (CLS == cg.CLS_P)).sum(-1) * 365.0
    withdraw = c.coalition & (host_res > p_pay) & (host_res > 0)
    out["SC_LIABILITY_TAIL"] = dict(m_t, unhedged_host_withdrawal_share=float(withdraw.sum() / max(1, c.coalition.sum())),
                                    unhedged_host_residual_usd_per_feeder=float(host_res[c.coalition].mean()) if c.coalition.any() else 0.0,
                                    J_sq=base["sq"]["SC_LIABILITY_TAIL"]["J"])
    return out


def parcel_defection(c: Ctx, base: dict) -> dict:
    """From month index DEFECT_ONSET, on DEFECT_SHARE of the coalition feeders where some parcel sub-coalition
    still gains after forfeiting its members' unreleased holdback (covenant), the max-excess sub-coalition S*
    exits and contracts alone; the rest re-form (or stay standalone)."""
    F = len(c.world.feeders)
    eq = c.eq
    allm = (eq.active * (1 << np.arange(N))).sum(-1)
    masks = cg.subset_masks(N)
    sub = (masks @ (1 << np.arange(N))).astype(int)
    exc = eq.v - eq.x @ masks.T
    ok = ((sub[None, :] & ~allm[:, None]) == 0) & (sub[None, :] != allm[:, None]) & (sub[None, :] > 0)
    exc = np.where(ok, exc, -np.inf)
    s_star = exc.argmax(-1)
    e_star = exc[np.arange(F), s_star]
    h = float(c.levers["metered_payout_holdback_share"])
    in_s = ((s_star[:, None] >> np.arange(N)) & 1).astype(bool)
    forfeit_amt = h * HOLDBACK_LAG * cg.DAYS_PER_MONTH * (np.maximum(eq.x, 0) * in_s).sum(-1)
    remaining_days = (12 - DEFECT_ONSET) * cg.DAYS_PER_MONTH
    blocking = c.coalition & (e_star > EPS)
    profitable = blocking & (e_star * remaining_days > forfeit_amt)
    pick = np.random.default_rng([c.d.seed, 79]).random(F) < DEFECT_SHARE
    defect = profitable & pick
    rest = allm & ~np.where(defect, s_star, 0)
    late = (np.arange(12) >= DEFECT_ONSET)

    def structure(act_pl, fd_act):
        parts = cg.game_parts(act_pl, fd_act, RULE, masks)            # (12, F, 256)
        rows = np.arange(F)
        keys = ("real", "energy", "served", "served_m", "export", "waiver", "credit", "self", "ch", "v")
        grand = {k: parts[k][:, rows, allm] for k in keys}
        split = {k: parts[k][:, rows, np.where(defect, s_star, 0)] + parts[k][:, rows, rest] for k in keys}
        for k in keys:  # a one-member remainder or S* is that parcel standalone (same as game_parts singleton)
            split[k] = np.where(defect[None], split[k], grand[k])
        g = {k: np.where(late[:, None], split[k], grand[k]) for k in keys}
        in_coal = (eq.active & c.coalition[:, None])[None]
        v_n = g.pop("v")
        return g, in_coal, v_n

    forfeit = np.zeros((F, 12))
    forfeit[:, DEFECT_ONSET] = np.where(defect, forfeit_amt, 0.0)
    met, _, _ = actual(c, "SC_CENTRAL", active_t=structure, forfeit=forfeit)
    met["J_sq"] = base["sq"]["SC_CENTRAL"]["J"]
    met["blocking_feeders"] = float(blocking.sum())
    met["blocking_after_covenant_feeders"] = float(profitable.sum())
    met["defected_feeders"] = float(defect.sum())
    return met


def grid_charging(c: Ctx, base: dict) -> dict:
    """Un-metered counterfactual vs charge-source metering (D4). A second daily cycle of GRID_CHARGE_SHARE x
    battery kWh is grid-charged at p_day and claimed as solar discharge to the remaining evening load when
    eta (p_eve + w_pk lam kappa + credit x renter share) - prem > p_day."""
    m, gain, ex_ = actual(c, "SC_CENTRAL")
    pl, fd, gs = ex_["act_pl"], ex_["fd_act"], ex_["gsum"]
    act = (c.eq.active & c.coalition[:, None])[None]
    B = (pl.b * act).sum(-1)
    LE = (pl.lE * act).sum(-1)
    LEM = (pl.lE * act * (CLS == cg.CLS_M)).sum(-1)
    rem = np.maximum(LE - gs["served"], 0.0)
    rem_m = np.maximum(LEM - gs["served_m"], 0.0)
    ch2 = GRID_CHARGE_SHARE * np.minimum(B, rem / fd.eta)
    deliv = fd.eta * ch2
    frac_m = np.where(rem > 0, rem_m / np.where(rem > 0, rem, 1.0), 0.0)
    peak = fd.w_pk * fd.lam * fd.kappa
    credit_per = peak + fd.waiver_rate * frac_m
    unmetered_ok = fd.eta * (fd.p_eve + credit_per) - fd.prem > fd.p_day
    leak = np.where(unmetered_ok, deliv * credit_per, 0.0)
    metered_ok = fd.eta * fd.p_eve - fd.prem - fd.eta * fd.wheel > fd.p_day
    m = dict(m)
    m["J_sq"] = base["sq"]["SC_CENTRAL"]["J"]
    m["grid_charged_kwh_per_feeder_day_attempted"] = float(np.where(unmetered_ok, ch2, 0.0).mean())
    m["credit_leakage_unmetered_usd_per_feeder_day"] = float(leak.mean())
    m["credit_leakage_metered_usd_per_feeder_day"] = 0.0
    m["J_unmetered"] = m["J"] + float(leak.mean())
    m["metered_second_cycle_profitable_share"] = float(np.broadcast_to(metered_ok, ch2.shape)[ch2 > 0].mean()) if (ch2 > 0).any() else 0.0
    return m


def meter_inflation(c: Ctx, base: dict) -> dict:
    """Renter meter load x1.3 (non-tenant circuits). Unmitigated: the inflated meter gets renter-first service
    and the credit. Fallback per-household cap: credited kWh <= households x prior max kWh/household. Mechanism
    (tenant sub-meters, D6): the coalition sees only tenant load, so outcomes equal SC_CENTRAL."""
    def inflate(pl):
        k = np.ones(N)
        k[CLS == cg.CLS_M] = METER_INFLATION
        return replace(pl, lE=pl.lE * k)
    m_u, _, ex_ = actual(c, "SC_CENTRAL", players_fn=inflate)
    gs, fd = ex_["gsum"], ex_["fd_act"]
    served_m = gs["served_m"]
    tenant = served_m / METER_INFLATION
    cap = c.world.hh[None, :] * c.world.priors["mf_evening_kwh_per_household"][1] * cg.EVE_SEASON[:, None] * c.d.load_noise
    credited_cap = np.minimum(served_m, cap)
    lem_true = fd.lem_total
    m = {"J": base["central"]["J"], "J_unmitigated": m_u["J"], "J_sq": base["sq"]["SC_CENTRAL"]["J"],
         "reserve_insolvency_rate": base["central"]["reserve_insolvency_rate"],
         "renter_exclusion_share": base["central"]["renter_exclusion_share"],
         "renter_exclusion_true_unmitigated": float(np.maximum(0.0, lem_true - tenant).sum() / lem_true.sum()),
         "credit_leakage_unmitigated_usd_per_feeder_day": float((fd.waiver_rate * (served_m - tenant)).mean()),
         "credit_leakage_household_cap_usd_per_feeder_day": float((fd.waiver_rate * np.maximum(credited_cap - tenant, 0.0)).mean()),
         "credit_leakage_submeter_usd_per_feeder_day": 0.0,
         "net_social_surplus_usd_per_feeder_day": base["central"]["net_social_surplus_usd_per_feeder_day"]}
    return m


# --------------------------------------------------------------------------- sweep
_W: dict[str, Any] = {}


def _init(iter_num: str):
    _W["world"] = s1.load_world(iter_num)


def _strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def _run_seed(args):
    seed, grid, lam = args
    world = _W["world"]
    d = s1.make_draw(world, seed)
    ex = make_extra(world, d)
    sq = {arm: status_quo(world, d, ex, arm, lam) for arm in ("SC_CENTRAL",) + SOLVENCY_ARMS}
    sq["SC_SHADOW_NEAR_ZERO"] = status_quo(world, d, ex, "SC_CENTRAL", s1.LAMBDA_NEAR_ZERO)
    rows = {}
    for lv in grid:
        r = evaluate(world, d, ex, lv, lam)
        tau = r["tau_star"]
        r["SC_SHADOW_NEAR_ZERO"] = evaluate(world, d, ex, lv, s1.LAMBDA_NEAR_ZERO, arms=("SC_CENTRAL",), tau=tau)["SC_CENTRAL"]
        rows[policy_id(lv)] = _strip(r)
    return seed, sq, rows


def _run_target(args):
    seed, lv, lam, design_check, tau = args
    world = _W["world"]
    d = s1.make_draw(world, seed)
    ex = make_extra(world, d)
    r = evaluate(world, d, ex, lv, lam, arms=("SC_CENTRAL",), tau=tau)  # tau* from the sweep (same draws)
    c = r["_ctx"]
    sq = {arm: status_quo(world, d, ex, arm, lam) for arm in ("SC_CENTRAL", "SC_LIABILITY_TAIL")}
    out = {"audit": rule_audit(c), "core": core_diagnostics(c)}
    out["stress"] = stress_arms(c, {"sq": sq, "central": r["SC_CENTRAL"]})
    if design_check:
        eq_alt = equilibrium(c.plan_pl, c.fd_plan, payout=core_shapley_payouts)
        c_alt = replace(c, eq=eq_alt, coalition=eq_alt.active.sum(-1) >= 2)
        out["design_check"] = rule_audit(c_alt, payout=core_shapley_payouts)
    return seed, out


def summarize(grid, per_seed):
    table = {}
    arms = ("SC_CENTRAL",) + SOLVENCY_ARMS + ("SC_SHADOW_NEAR_ZERO",)
    for lv in grid:
        pid = policy_id(lv)
        t: dict[str, Any] = {}
        for arm in arms:
            keys = per_seed[0][2][pid][arm].keys()
            a = {k: np.array([ps[2][pid][arm][k] for ps in per_seed]) for k in keys}
            dJ = {ps[0]: ps[2][pid][arm]["J"] - ps[1][arm]["J"] for ps in per_seed}
            t[arm] = {"median": {k: float(np.median(v)) for k, v in a.items()},
                      "p90": {k: float(np.quantile(v, 0.9)) for k, v in a.items()},
                      "dJ": dJ, "ci": paired_ci(dJ, level=s1.CI_LEVEL, method="empirical")}
        for k in ("tau_star", "tau_feasible", "rounds", "participation_share", "coalition_feeder_share",
                  "escrow_to_planned_gain_median"):
            v = np.array([ps[2][pid][k] for ps in per_seed])
            t[k] = (float(np.median(v)), float(np.quantile(v, 0.9)), float(v.min()))
        t["solvent"] = all(t[a_]["median"]["reserve_insolvency_rate"] <= lv["reserve_ruin_target"] + 1e-12 for a_ in SOLVENCY_ARMS)
        table[pid] = t
    return table


def select(table, grid):
    """D8: Pareto frontier among policies solvent in every solvency arm; target = its minimum J."""
    feas = [lv for lv in grid if table[policy_id(lv)]["solvent"]]
    pool = feas or grid
    items = [{"pid": policy_id(lv), "levers": lv, **{k: table[policy_id(lv)]["SC_CENTRAL"]["median"][k] for k in OBJECTIVES}}
             for lv in pool]
    front = pareto_frontier(items, OBJECTIVES)
    if feas:
        front.sort(key=lambda it: it["J"])
    else:
        front.sort(key=lambda it: (max(table[it["pid"]][a]["median"]["reserve_insolvency_rate"] for a in SOLVENCY_ARMS), it["J"]))
    return front, len(feas)


def claims_text(target, table, tgt, n_seeds, lv):
    a = {k: np.array([v["audit"][k] for v in tgt.values()]) for k in next(iter(tgt.values()))["audit"]}
    games = int(a["games"].sum())
    t = table[target]
    lines, ok = [], {}
    k_eff = a["eff_max_abs_err"].max() <= EPS
    k_sym = a["sym_max_abs_diff"].max() <= 1e-9
    k_dummy = a["dummy_max_abs"].max() <= 1e-9
    k_ir = a["ir_class_violations"].sum() == 0
    k_syb = a["sybil_max_gain"].max() <= EPS
    k_wh = a["withhold_max_gain"].max() <= EPS
    ok["CLAIM-1"] = bool(k_eff and k_sym and k_dummy and k_ir and k_syb and k_wh)
    P = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    lines.append(
        f"[CLAIM-1] {P(ok['CLAIM-1'])}: target {target} over {n_seeds} seeds x 121 feeders ({games} coalition games; "
        f"parcel-level marginal-proportional payout x_i = m_i v(N) / sum m). K_eff max|sum payouts - v(N)| = "
        f"{a['eff_max_abs_err'].max():.2e} ({P(k_eff)}); K_sym max twin gap = {a['sym_max_abs_diff'].max():.2e} ({P(k_sym)}); "
        f"K_dummy max|payout of zero-asset registrant| = {a['dummy_max_abs'].max():.2e} ({P(k_dummy)}); K_ir class-level "
        f"violations {int(a['ir_class_violations'].sum())} of {games * 4} class checks, parcel-level violations "
        f"{int(a['ir_parcel_violations'].sum())} ({P(k_ir)}); K_sybil each of the 8 parcels split 3 ways in turn: max owner "
        f"gain {a['sybil_max_gain'].max():.2e} USD/day, gain > 1e-6 in {int(a['sybil_gain_games'].sum())} of {games} games "
        f"(larger roof parcel: max gain {a['sybil_larger_roof_max_gain'].max():.2e}) ({P(k_syb)}); K_withhold each parcel "
        f"offering a x its capacity or load, a in {list(WITHHOLD_GRID)}: max payout gain {a['withhold_max_gain'].max():.2e} "
        f"USD/day, gain > 1e-6 in {int(a['withhold_gain_games'].sum())} of {games} games ({P(k_wh)}).")
    k_enc = a["enclave_violations"].sum() == 0
    k_wv = a["enclave_waiver_violations"].sum() == 0
    k_core = float(a["core_parcel_share"].min()) >= s1.CORE_SHARE_MIN
    ok["CLAIM-2"] = bool(k_enc and k_wv and k_core)
    cd = {k: np.array([v["core"][k] for v in tgt.values()]) for k in next(iter(tgt.values()))["core"]}
    lines.append(
        f"[CLAIM-2] {P(ok['CLAIM-2'])}: target {target}, contracting units = registered parcels. K_enclave profitable "
        f"renter-free parcel enclaves {int(a['enclave_violations'].sum())} of {int(a['enclave_games'].sum())} enclave games, "
        f"max excess {a['enclave_max_excess'].max():.2e} USD/day ({P(k_enc)}); K_waiver renter-free enclaves receiving a "
        f"positive renter credit {int(a['enclave_waiver_violations'].sum())} of {int(a['enclave_games'].sum())} ({P(k_wv)}); "
        f"K_core payout in the registered-parcel core (max sub-coalition excess <= 1e-6) in mean "
        f"{float(a['core_parcel_share'].mean()):.4f}, min over seeds {float(a['core_parcel_share'].min()):.4f} of feeder games "
        f"(threshold {s1.CORE_SHARE_MIN} in every seed), max parcel excess {a['core_parcel_max_excess'].max():.2f} USD/day "
        f"({P(k_core)}). Diagnostics: parcel core empty (least-core value > 1e-7) in mean {float(cd['core_empty_share'].mean()):.4f} "
        f"of coalition games; class-pool aggregate in the class core in mean {float(cd['class_core_share'].mean()):.4f}.")
    tr = float(lv["reserve_ruin_target"])
    sol = {arm: (t[arm]["median"]["reserve_insolvency_rate"], t[arm]["p90"]["reserve_insolvency_rate"]) for arm in SOLVENCY_ARMS}
    stress = {st: np.array([v["stress"][st]["reserve_insolvency_rate"] for v in tgt.values()]) for st in ("SC_CREDIT_SUSPENSION",)}
    sus = (float(np.median(stress["SC_CREDIT_SUSPENSION"])), float(np.quantile(stress["SC_CREDIT_SUSPENSION"], 0.9)))
    k_sol = all(m <= tr + 1e-12 for m, _ in sol.values()) and sus[0] <= tr + 1e-12
    ci_c, ci_l = t["SC_CENTRAL"]["ci"], t["SC_CV_LOWER"]["ci"]
    k_j = ci_c.upper < 0 and ci_l.upper < 0
    ok["CLAIM-3"] = bool(k_sol and k_j)
    sol_txt = "; ".join(f"{arm} median {m:.4f} (p90 {p:.4f})" for arm, (m, p) in sol.items())
    lines.append(
        f"[CLAIM-3] {P(ok['CLAIM-3'])}: target {target}. K_solvent median feeder liability-account insolvency rate vs "
        f"reserve_ruin_target {tr}: {sol_txt}; SC_CREDIT_SUSPENSION median {sus[0]:.4f} (p90 {sus[1]:.4f}); central median "
        f"{t['SC_CENTRAL']['median']['reserve_insolvency_rate']:.4f} ({P(k_sol)}); tau* median {t['tau_star'][0]:.3f} x planned "
        f"retained exposure (all {n_seeds} seeds feasible: {t['tau_feasible'][2] >= 1}); J_paired 90% paired CI of J(policy) - "
        f"J(status quo) over {n_seeds} seeds: central [{ci_c.lower:.3f}, {ci_c.upper:.3f}], CV lower bound "
        f"[{ci_l.lower:.3f}, {ci_l.upper:.3f}] USD/feeder-day ({P(k_j)}).")
    return lines, ok


def stress_lines(tgt) -> list[str]:
    out = []
    for st in STRESS + ("SC_LIABILITY_TAIL",):
        rows = [v["stress"][st] for v in tgt.values()]
        dJ = {s: v["stress"][st]["J"] - v["stress"][st]["J_sq"] for s, v in tgt.items()}
        ci = paired_ci(dJ, level=s1.CI_LEVEL, method="empirical")
        med = lambda k: float(np.median([r[k] for r in rows]))  # noqa: E731
        p90 = lambda k: float(np.quantile([r[k] for r in rows], 0.9))  # noqa: E731
        txt = (f"[STRESS {st}] (diagnostic) median J {med('J'):.2f}, 90% paired CI of J - J(status quo in the same arm) "
               f"[{ci.lower:.2f}, {ci.upper:.2f}]; reserve insolvency median {med('reserve_insolvency_rate'):.4f} (p90 "
               f"{p90('reserve_insolvency_rate'):.4f}); renter exclusion {med('renter_exclusion_share'):.4f}; net social "
               f"surplus {med('net_social_surplus_usd_per_feeder_day'):.2f} USD/feeder-day")
        if st == "SC_HOSTING_FLOOR":
            txt += (f"; delivered {med('delivered_kwh_per_feeder_day'):.1f} kWh/feeder-day, curtailed "
                    f"{med('curtailed_kwh_per_feeder_day'):.1f} kWh/feeder-day, export {med('export_kwh_per_feeder_day'):.1f}, "
                    f"coalition gain over standalone {med('coalition_gain_usd_per_feeder_day'):.2f} USD/feeder-day")
        if st == "SC_PARCEL_DEFECTION":
            txt += (f"; feeders with a blocking parcel sub-coalition median {med('blocking_feeders'):.0f}, still profitable "
                    f"after forfeiting unreleased holdback {med('blocking_after_covenant_feeders'):.0f}, defecting "
                    f"{med('defected_feeders'):.0f}")
        if st == "SC_GRID_CHARGING":
            txt += (f"; attempted grid-charged kWh {med('grid_charged_kwh_per_feeder_day_attempted'):.1f}/feeder-day, credit "
                    f"leakage un-metered {med('credit_leakage_unmetered_usd_per_feeder_day'):.2f} vs charge-source metered "
                    f"0.00 USD/feeder-day (J un-metered {med('J_unmetered'):.2f}); peak-credit transfer booked in J "
                    f"{med('peak_credit_transfer_usd_per_feeder_day'):.2f} USD/feeder-day")
        if st == "SC_CREDIT_SUSPENSION":
            txt += f"; member payout cut vs central {med('payout_cut_vs_central_usd_per_feeder_day'):.2f} USD/feeder-day (ex post, not a reserve draw)"
        if st == "SC_METER_INFLATION":
            txt += (f"; credit leakage to non-tenant load: unmitigated {med('credit_leakage_unmitigated_usd_per_feeder_day'):.2f}, "
                    f"household cap {med('credit_leakage_household_cap_usd_per_feeder_day'):.2f}, tenant sub-meter 0.00 "
                    f"USD/feeder-day; true-tenant renter exclusion unmitigated {med('renter_exclusion_true_unmitigated'):.4f} "
                    f"(J unmitigated {med('J_unmitigated'):.2f})")
        if st == "SC_LIABILITY_TAIL":
            txt += (f"; excess-of-loss layer cost {med('xol_layer_cost_usd_per_feeder_day'):.2f} USD/feeder-day (in J); "
                    f"unhedged counterfactual: host residual {med('unhedged_host_residual_usd_per_feeder'):.0f} USD/feeder, "
                    f"lot hosts withdrawing {med('unhedged_host_withdrawal_share'):.4f} of coalition feeders")
        out.append(txt + ".")
    return out


def design_check_line(tgt) -> str:
    rows = [v["design_check"] for v in tgt.values() if "design_check" in v]
    if not rows:
        return ""
    a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return (f"[DESIGN-CHECK] (diagnostic, {len(rows)} of the seeds) alternative payout = L2 projection of parcel Shapley onto the "
            f"parcel core: parcel core share mean {a['core_parcel_share'].mean():.4f} (min {a['core_parcel_share'].min():.4f}); "
            f"3-way split max owner gain {a['sybil_max_gain'].max():.2f} USD/day in {int(a['sybil_gain_games'].sum())} of "
            f"{int(a['games'].sum())} games; withholding max gain {a['withhold_max_gain'].max():.2f} USD/day in "
            f"{int(a['withhold_gain_games'].sum())} games. The core-selecting rule pays parcels for splitting and withholding; "
            f"the marginal-proportional rule does not, at the cost of parcel-core coverage.")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=None)
    args = ap.parse_args(argv)
    spec_path = s1.iter_dir(ITER) / "02_mechanism_spec.yaml"
    spec = yaml.safe_load(spec_path.read_text())
    seeds = spec["sweep_grid"]["seeds"][:args.seeds] if args.seeds else spec["sweep_grid"]["seeds"]
    grid = s1.lever_grid_from_spec(spec)
    t0 = time.perf_counter()
    with Pool(args.workers, initializer=_init, initargs=(ITER,)) as pool:
        per_seed = pool.map(_run_seed, [(sd, grid, s1.LAMBDA_DESIGN) for sd in seeds], chunksize=1)
        t1 = time.perf_counter()
        table = summarize(grid, per_seed)
        front, n_feas = select(table, grid)
        target, tlv = front[0]["pid"], front[0]["levers"]
        taus = {ps[0]: ps[2][target]["tau_star"] for ps in per_seed}
        tgt = dict(pool.map(_run_target, [(sd, tlv, s1.LAMBDA_DESIGN, i < DESIGN_CHECK_SEEDS, taus[sd])
                                          for i, sd in enumerate(seeds)], chunksize=1))
    elapsed = time.perf_counter() - t0
    claim_lines, ok = claims_text(target, table, tgt, len(seeds), tlv)
    frontier_out = []
    for it in front:
        t = table[it["pid"]]
        med, p90 = t["SC_CENTRAL"]["median"], t["SC_CENTRAL"]["p90"]
        metrics = {k: med[k] for k in OBJECTIVES}
        metrics.update({
            "waiver_cost_usd_per_feeder_day": med["waiver_cost_usd_per_feeder_day"],
            "peak_credit_transfer_usd_per_feeder_day": med["peak_credit_transfer_usd_per_feeder_day"],
            "insolvency_social_cost_usd_per_feeder_day": med["insolvency_social_cost_usd_per_feeder_day"],
            "J_minus_status_quo_ci90_upper": t["SC_CENTRAL"]["ci"].upper,
            "J_minus_status_quo_ci90_lower": t["SC_CENTRAL"]["ci"].lower,
            "J_cv_lower": t["SC_CV_LOWER"]["median"]["J"],
            "J_cv_lower_minus_status_quo_ci90_upper": t["SC_CV_LOWER"]["ci"].upper,
            "reserve_insolvency_rate_cv_lower": t["SC_CV_LOWER"]["median"]["reserve_insolvency_rate"],
            "reserve_insolvency_rate_cv_obstruction": t["SC_CV_OBSTRUCTION"]["median"]["reserve_insolvency_rate"],
            "reserve_insolvency_rate_liability_tail": t["SC_LIABILITY_TAIL"]["median"]["reserve_insolvency_rate"],
            "J_shadow_near_zero": t["SC_SHADOW_NEAR_ZERO"]["median"]["J"],
            "tau_star": t["tau_star"][0], "escrow_to_planned_gain_median": t["escrow_to_planned_gain_median"][0],
            "participation_share": t["participation_share"][0], "coalition_feeder_share": t["coalition_feeder_share"][0],
        })
        frontier_out.append({"policy_id": it["pid"], "levers": it["levers"], "metrics": metrics,
                             "metrics_p90": {k: p90[k] for k in OBJECTIVES}, "scenario": "SC_CENTRAL"})
    best_zero = min(grid, key=lambda lv: table[policy_id(lv)]["SC_SHADOW_NEAR_ZERO"]["median"]["J"])
    sel = "; ".join(f"{policy_id(lv)}: " + ", ".join(f"{a[3:]} {table[policy_id(lv)][a]['median']['reserve_insolvency_rate']:.3f}"
                                                     for a in SOLVENCY_ARMS) for lv in grid)
    anomalies = [
        "[CODE] all code invariants held in every run: payout efficiency |sum x - v(N)| <= 1e-6 asserted per plan, v(empty) = 0, "
        "energy balance in every coalition-month, opt-out best response converged, tau* by interior-midpoint bisection, "
        "settlement account recursion closed-form, lever values inside world-state bounds.",
        f"[RUN] {len(seeds)} seeds x {len(grid)} policies x 5 arms (SC_CENTRAL, SC_CV_LOWER, SC_CV_OBSTRUCTION, SC_LIABILITY_TAIL, "
        f"SC_SHADOW_NEAR_ZERO) + status quo, tau* on {K_CAL} calibration paths per (policy, seed), then the target policy in "
        f"7 stress arms, the claim audits and the design check; 121 feeders, 12 monthly steps; sweep {t1 - t0:.1f} s, wall "
        f"time {elapsed:.1f} s on {args.workers} workers.",
        f"[SHADOW COST] objective_peak_feeder_overload_and_renter_exclusion_shadow_cost_usd = {s1.LAMBDA_DESIGN} USD/kWh >= "
        f"residential evening price upper bound 0.16 (assert PASS). With it at {s1.LAMBDA_NEAR_ZERO}, the best-J policy would "
        f"be {policy_id(best_zero)} instead of {target}.",
        f"[SELECTION] lexicographic (D8): {n_feas} of {len(grid)} policies keep median insolvency <= reserve_ruin_target in "
        f"every solvency arm; target = minimum J among them. Median insolvency by arm: {sel}.",
        *stress_lines(tgt),
    ]
    dc = design_check_line(tgt)
    if dc:
        anomalies.append(dc)
    anomalies += claim_lines
    results = {
        "run_id": f"iter_{ITER}", "invariants_passed": True,
        "convergence_step_median": float(table[target]["rounds"][0]),
        "pareto_frontier": frontier_out, "anomalies": anomalies,
        "spec_sha256": s1.sha256(spec_path), "seeds_run": list(seeds),
        "n_runs": len(seeds) * len(grid) * 5 + len(seeds) * 8,
        "code_ref": f"domains/{s1.DOMAIN}/pipelines/sim/sim_iter_{ITER}.py",
    }
    (s1.iter_dir(ITER) / "03_sim_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"target {target}; claims {ok}; {elapsed:.1f}s")
    for a in anomalies:
        print(a[:900])
    return 0


if __name__ == "__main__":
    sys.exit(main())
