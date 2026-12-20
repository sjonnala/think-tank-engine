"""Agent 3 simulation for urban_idle_asset_sharing iter_004 (implements runs/iter_004/02_mechanism_spec.yaml).

Mechanism (spec D1-D10; game and allocation in dual_price_game.py):
  D1 Owen / Aumann-Shapley dual-price parcel allocation. Each month an analytic optimal dual of the coalition LP
     prices every pooled resource; parcel i is paid y . r_i + a_i - phi_i F - psi_i pi. In the registered-parcel core
     by weak duality; linear in each parcel's resources (split- and same-class-merge-proof); cross-class common owners
     keep distinct per-class meters, so their payout is the sum of their meters' payouts.
  D2 Verified binary enrollment (SAM 3 CV + interconnection / interval-meter verification): a parcel enrolls its
     whole verified meter or opts out to v({i}); partial capacity reports are rejected. Myopic opt-out on the planning
     game (capacity_ci lower bound), the parcel below standalone with the smallest dual-priced gain exits first.
  D3 Per-parcel monthly metered settlement with VCG marginal damage: a set W delivering a < 1 of its weather-
     normalized verified availability bears Delta_W = V_t(expected) - V_t(metered), deducted from its payout and
     escrow; compliant members get their expected-availability payouts; sum of payouts = V_t(metered).
  D4 Annual minimum term with a seasonal smoothing account: in every month (the brief requires Nov-Feb) each compliant
     parcel is paid at least its monthly standalone value; top-ups are advanced from a member-funded float and
     recovered from the parcel's own later surplus above standalone (residual netted from its bond refund at maturity).
  D5 Liability: refundable member reserve bond R_0 = tau* X_f (X_f at installer concentration q = 1.0), returned at
     the 24-month maturity net of retained claims; pool retains each occurrence up to the deductible; city excess-of-
     loss layer above it, priced at city_xol_premium_loading x expected payout and charged to battery hosts before
     payouts. tau* by bisection on 256 calibration paths x 24 months that draw q up to 1.0.
  D6 metered_payout_holdback_share h on positive monthly coalition gain, released after 3 months and in full at each
     contract-year end; member liquidity cost member_liquidity_discount_rate_annual on bond, float and holdback in the
     opt-out check (IR) and in J.
  D7 Renter credit: share renter_credit_tenant_onbill_share paid on-bill to tenant households (off-game) per credited
     storage-delivered renter kWh (tenant sub-meters on tenant_submeter_coverage_share, a binding prior-median
     seasonal per-household cap elsewhere); the rest is an in-game per-kWh value. Zero for renter-free enclaves.
  D8 Peak credit only on feeder-head peak relief against the fixed no-tariff standalone baseline, rate capped at the
     avoided feeder upgrade cost; net social surplus measured against the tariff-independent standalone baseline.
  D9 Metering: revenue-grade parcel meters, tenant sub-meters and charge-source meters booked in J (annualized);
     interval PV-charge matching with a residual misattribution share.
  D10 Selection: policies solvent at p90 over seeds in SC_CV_LOWER, SC_CV_OBSTRUCTION, SC_LIABILITY_TAIL (q = 1.0)
     and SC_CREDIT_SUSPENSION; Pareto on SC_CENTRAL medians; minimum J, ties (paired CI of the J difference
     containing 0) broken toward lower public and ratepayer transfers.

Usage:
    python domains/urban_idle_asset_sharing/pipelines/sim/sim_iter_004.py [--workers 4] [--seeds N]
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
from scipy.stats import binom, norm, poisson

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from domains.urban_idle_asset_sharing.pipelines.sim import coalition_game as cg  # noqa: E402
from domains.urban_idle_asset_sharing.pipelines.sim import dual_price_game as dp  # noqa: E402
from domains.urban_idle_asset_sharing.pipelines.sim import sim_iter_001 as s1  # noqa: E402
from engine.solvers import bisect, paired_ci, pareto_frontier  # noqa: E402

ITER = "004"
N = s1.N_PLAYERS
CLS = s1.CLS
EPS = s1.EPS_EFF
OBJECTIVES = s1.OBJECTIVES
T = 24                        # monthly steps (2 contract years); step 1 = January
DAYS = cg.DAYS_PER_MONTH
K_CAL = 256
CAL_CHUNK = 32
Z_UCB = 1.645
HOLDBACK_LAG = 3
TAU_HI = 8.0
WINTER = (10, 11, 0, 1)       # Nov, Dec, Jan, Feb (calendar month index)
PEAK_HOURS = 4.0              # evening peak window used to turn USD/kW-yr into USD/kWh
METER_LIFE_YEARS = 10.0
REFORM_DAYS = 90.0
# installer-cluster liability (iter_002 / iter_003 encoding, q now uncapped)
EVENT_P = 0.6                 # calibration paths on which the installer-cluster defect fires
CLUSTER_ONSET = 3             # step 4
CLUSTER_SEV_MULT = 4.0
CLUSTER_REF = 0.6             # cluster occurrence severity = 4 med q / 0.6
Q_STRESS_STRATUM = 0.25       # share of calibration paths with single-vendor procurement (q = 1.0)
Q_TAIL = 1.0                  # liability_vendor_cluster_claim_correlation 1.0 (SC_LIABILITY_TAIL, onset step 4)
# iter_003 red-team shocks (04_redteam_audit.json next_iter_shocks, by exact key)
MERGE_SHARE = 0.5             # common_owner_parcel_merge_share
JOINT_WITHHOLD = 0.7          # same_class_joint_withholding_factor (audited over JOINT_GRID)
JOINT_GRID = (0.5, 0.7, 0.9)
LIQ_RATE = 0.15               # member_liquidity_discount_rate_annual
SOC_MULT, SOC_ONSET = 0.7, 3  # lot_host_operational_soc_reserve_multiplier 0.7 from step 4
RENEWAL_SHARE, RENEWAL_ONSET = 1.0, 12   # annual_renewal_parcel_defection_share 1.0 at step 13
WINTER_EXIT, WINTER_ONSET = 1.0, 10      # winter_monthly_ir_exit_share 1.0 from step 11
SUBMETER_COV = 0.3            # tenant_submeter_coverage_share
# carried-over stresses
OBSTRUCTION = 0.75
GRID_CHARGE_SHARE = 0.5
CREDIT_ONSET = 5
METER_INFLATION = 1.3
HOSTING_FLOOR = 0.075
CONSENT = 0.4
SPLIT = 3
WITHHOLD_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
SAME_CLASS_PAIRS = ((0, 1), (2, 3), (4, 5), (6, 7))
CROSS_PAIR = (0, 4)           # W1 + P1 common owner
SOLVENCY_ARMS = ("SC_CV_LOWER", "SC_CV_OBSTRUCTION", "SC_LIABILITY_TAIL", "SC_CREDIT_SUSPENSION")
STRESS = ("SC_HOSTING_FLOOR", "SC_LANDLORD_CONSENT", "SC_GRID_CHARGING", "SC_METER_INFLATION", "SC_PARCEL_MERGE",
          "SC_JOINT_WITHHOLD", "SC_LOT_SOC_RESERVE", "SC_RENEWAL_DEFECTION", "SC_WINTER_EXIT")
DESIGN_PRIORS = ("avoided_feeder_upgrade_cost_usd_per_kw_year", "revenue_grade_meter_capex_usd_per_parcel",
                 "tenant_submeter_capex_usd_per_household", "charge_source_misattribution_share",
                 "installer_cap_breach_probability")


def crf(rate: float, years: float) -> float:
    return rate / (1.0 - (1.0 + rate) ** -years)


def policy_id(lv: dict[str, float]) -> str:
    return (f"P4_pk{lv['peak_coincidence_penalty_weight']:g}_rc{lv['municipal_waiver_usd_per_renter_kwh']:g}"
            f"_ob{lv['renter_credit_tenant_onbill_share']:g}_hb{lv['metered_payout_holdback_share']:g}"
            f"_rt{lv['reserve_ruin_target']:g}_xl{lv['city_xol_premium_loading']:g}")


def internal(lv: dict[str, float]) -> dict[str, float]:
    return {"coalition_inclusion_floor": 0.0, "peak_coincidence_penalty_weight": float(lv["peak_coincidence_penalty_weight"]),
            "municipal_waiver_usd_per_parcel_day": 0.0}


# --------------------------------------------------------------------------- draws
@dataclass
class Extra:
    obs_central: float
    cov_floor: float
    dz: dict                      # design placeholder priors drawn per seed
    gen: np.ndarray               # (T, F) actual-arm weather noise
    load: np.ndarray
    claim_u: np.ndarray           # (F, T)
    claim_sev: np.ndarray         # (F, T, MAX)
    cal_gen: np.ndarray           # (K, T, F)
    cal_load: np.ndarray
    cal_claim_u: np.ndarray       # (K, F, T)
    cal_claim_sev: np.ndarray     # (K, F, T, MAX)
    cal_cv: np.ndarray            # (K, 2)
    cal_event: np.ndarray         # (K,)
    cal_stratum: np.ndarray       # (K,) single-vendor stratum (q = 1.0)
    cal_breach: np.ndarray        # (K,) uniforms for the cap-breach draw
    cal_qu: np.ndarray            # (K,) uniforms for q given a breach


def make_extra(world: s1.World, d: s1.Draw) -> Extra:
    F = len(world.feeders)
    r = np.random.default_rng([d.seed, 401])
    obs = float(r.uniform(*world.priors["cv_roof_obstruction_false_positive_share"]))
    cov = float(r.uniform(*world.priors["liability_coverage_floor_per_occurrence_usd"]))
    dz = {k: float(r.uniform(*world.priors[k])) for k in DESIGN_PRIORS}
    gsd, lsd = d.pr["generation_weather_noise_sd"], d.pr["load_noise_sd"]
    gen = np.exp(r.normal(0.0, gsd, size=(T, F)))
    load = np.exp(r.normal(0.0, lsd, size=(T, F)))
    cu = r.random((F, T))
    cs = r.lognormal(0.0, 1.0, size=(F, T, s1.MAX_EVENTS))
    k = np.random.default_rng([d.seed, 402])
    return Extra(obs, cov, dz, gen, load, cu, cs,
                 np.exp(k.normal(0.0, gsd, size=(K_CAL, T, F))), np.exp(k.normal(0.0, lsd, size=(K_CAL, T, F))),
                 k.random((K_CAL, F, T)), k.lognormal(0.0, 1.0, size=(K_CAL, F, T, s1.MAX_EVENTS)),
                 k.random((K_CAL, 2)), k.random(K_CAL) < EVENT_P, np.arange(K_CAL) < int(Q_STRESS_STRATUM * K_CAL),
                 k.random(K_CAL), k.random(K_CAL))


def cal_q(ex: Extra, cap: float) -> np.ndarray:
    """Realized installer concentration per calibration path: 1.0 on the single-vendor stratum; elsewhere the cap
    holds unless breached (probability installer_cap_breach_probability), then q ~ U(cap, 1.0)."""
    breach = ex.cal_breach < ex.dz["installer_cap_breach_probability"]
    q = np.where(breach, cap + (1.0 - cap) * ex.cal_qu, cap)
    return np.where(ex.cal_stratum, 1.0, q)


# --------------------------------------------------------------------------- 24-month players and feeders
def _cat_players(a: cg.Players, b: cg.Players) -> cg.Players:
    c = lambda x, y: np.concatenate([x, y], axis=-3)  # noqa: E731
    return cg.Players(c(a.g, b.g), c(a.b, b.b), c(a.lD, b.lD), c(a.lE, b.lE), a.cls.copy(), c(a.vkw, b.vkw))


def players24(world, d, mult, gn, ln) -> cg.Players:
    """(..., T, F, n): two contract years with their own weather and load noise (gn, ln (..., T, F))."""
    return _cat_players(s1.build_players(world, d, mult, gn[..., :12, :], ln[..., :12, :]),
                        s1.build_players(world, d, mult, gn[..., 12:, :], ln[..., 12:, :]))


def feeder24(world, d, lvi, lam, ln) -> cg.Feeder:
    f1 = s1.feeder_params(world, d, lvi, lam, ln[..., :12, :])
    f2 = s1.feeder_params(world, d, lvi, lam, ln[..., 12:, :])
    c = lambda x, y: np.concatenate([np.asarray(x, float), np.asarray(y, float)], axis=-2)  # noqa: E731
    return replace(f1, peak_kw=c(f1.peak_kw, f2.peak_kw), lem_total=c(f1.lem_total, f2.lem_total), kappa=c(f1.kappa, f2.kappa))


def cap_rate(ex: Extra) -> float:
    return ex.dz["avoided_feeder_upgrade_cost_usd_per_kw_year"] / (365.0 * PEAK_HOURS)


def prices(fd: cg.Feeder, lv, ex: Extra, rc_in=None) -> dp.Prices:
    rc = float(lv["municipal_waiver_usd_per_renter_kwh"])
    ob = float(lv["renter_credit_tenant_onbill_share"])
    return dp.make_prices(fd, rc * (1.0 - ob) if rc_in is None else rc_in, cap_rate(ex),
                          float(lv["peak_credit_counterfactual_baseline"]))


def arm_setup(world, d, ex: Extra, arm: str):
    F = len(world.feeders)
    lo = np.array([world.cv_lo["commercial_flat_roof"], world.cv_lo["surface_parking_lot"]])
    if arm == "SC_CV_LOWER":
        return np.broadcast_to(lo, (F, 2)).copy(), d
    if arm == "SC_CV_OBSTRUCTION":
        d2 = copy.copy(d)
        d2.pr = dict(d.pr, zoning_usable_roof_fraction=world.priors["zoning_usable_roof_fraction"][0])
        return np.broadcast_to(lo * np.array([OBSTRUCTION, 1.0]), (F, 2)).copy(), d2
    m = d.m_central.copy()
    m[:, 0] *= 1.0 - ex.obs_central
    return m, d


def cal_multiplier(world, d, ex: Extra) -> np.ndarray:
    z_lo = world.priors["zoning_usable_roof_fraction"][0]
    r_lo = OBSTRUCTION * world.cv_lo["commercial_flat_roof"] * z_lo / d.pr["zoning_usable_roof_fraction"]
    roof = r_lo + (world.cv_hi["commercial_flat_roof"] - r_lo) * ex.cal_cv[:, 0]
    lot = world.cv_lo["surface_parking_lot"] + (world.cv_hi["surface_parking_lot"] - world.cv_lo["surface_parking_lot"]) * ex.cal_cv[:, 1]
    return np.stack([roof, lot], -1)[:, None, :]


# --------------------------------------------------------------------------- D5 liability
def liability(u, sev, b_kwh, pr, event, q, cov_floor):
    """Pool-retained claims and city excess-of-loss payouts per feeder-month (..., F, T).

    u (..., F, T), sev (..., F, T, MAX), b_kwh (..., F), event and q bool / float (...,) or scalars. Ordinary claims:
    Poisson count at the claim rate x battery MWh, lognormal severity; the pool pays min(severity, deductible). If the
    installer-cluster defect fires, from CLUSTER_ONSET severities rise by 1 + 3q in expectation (cohort share q x4) and
    one cluster occurrence of severity 4 med q / 0.6 hits every feeder with batteries; the pool retains to the
    deductible and the excess (to the coverage floor) is the city excess-of-loss payout."""
    ded = pr["liability_deductible_per_claim_usd"]
    med = pr["liability_claim_severity_median_usd"]
    lam = pr["liability_claim_rate_per_mwh_storage_year"] * b_kwh / 1000.0 / 12.0
    lam = np.broadcast_to(np.asarray(lam)[..., None], u.shape)
    counts = np.minimum(poisson.ppf(u, lam), s1.MAX_EVENTS)
    ev = np.asarray(event, dtype=bool)
    qq = np.asarray(q, dtype=float)
    ev_m = np.expand_dims(ev, (-1, -2)) if ev.ndim else ev
    q_m = np.expand_dims(qq, (-1, -2)) if qq.ndim else qq
    after = np.arange(T) >= CLUSTER_ONSET
    mult = np.where(ev_m & after, 1.0 + (CLUSTER_SEV_MULT - 1.0) * q_m, 1.0)
    s = sev * med * mult[..., None]
    occ = np.arange(s1.MAX_EVENTS) < counts[..., None]
    pool = (np.minimum(s, ded) * occ).sum(-1)
    excess = (np.clip(s - ded, 0.0, cov_floor - ded) * occ).sum(-1) * (ev_m & after)
    sc = CLUSTER_SEV_MULT * med * qq / CLUSTER_REF
    hitshape = u.shape[:-1]
    hit = (np.broadcast_to(b_kwh, hitshape) > 0) & np.broadcast_to(np.expand_dims(ev, -1) if ev.ndim else ev, hitshape)
    scb = np.broadcast_to(np.expand_dims(sc, -1) if np.ndim(sc) else sc, hitshape)
    pool[..., CLUSTER_ONSET] += np.where(hit, np.minimum(scb, ded), 0.0)
    excess[..., CLUSTER_ONSET] += np.where(hit, np.clip(scb - ded, 0.0, cov_floor - ded), 0.0)
    return pool, excess


def planned_exposure(b_plan, pr, q: float = Q_TAIL) -> np.ndarray:
    """X_f: planned pool-retained exposure over the 24-month term = 2 years of expected ordinary retained claims +
    one cluster retention at installer concentration q (1.0: the cap is not assumed to bind)."""
    ded = pr["liability_deductible_per_claim_usd"]
    med = pr["liability_claim_severity_median_usd"]
    e_min = med * math.exp(0.5) * norm.cdf(math.log(ded / med) - 1.0) + ded * (1.0 - norm.cdf(math.log(ded / med)))
    lam_y = pr["liability_claim_rate_per_mwh_storage_year"] * b_plan / 1000.0
    cluster = np.where(b_plan > 0, min(CLUSTER_SEV_MULT * med * q / CLUSTER_REF, ded), 0.0)
    return 2.0 * lam_y * e_min + cluster


# --------------------------------------------------------------------------- D6 settlement account
def account(gain, claims, r0, h, forfeit=None):
    """Feeder liability account (..., F, T): A_t = R_0 + sum_{s<=t} [h G_s^+ - releases_s - C_s (+ forfeits)];
    holdbacks are released after 3 months and in full at each contract-year end (t = 11, 23).
    Returns (A, final, min balance, first negative month (99 if none), mean holdback outstanding)."""
    hb = h * np.maximum(gain, 0.0)
    rel = np.zeros_like(hb)
    for t in range(T):
        m = t % 12
        if m >= HOLDBACK_LAG:
            rel[..., t] += hb[..., t - HOLDBACK_LAG]
        if m == 11:
            rel[..., t] += hb[..., t - 2] + hb[..., t - 1] + hb[..., t]
    flow = hb - rel - claims
    if forfeit is not None:
        flow = flow + forfeit
    A = np.expand_dims(r0, -1) + np.cumsum(flow, -1)
    out_hb = np.cumsum(hb - rel, -1)
    final = A[..., -1]
    minbal = A.min(-1)
    neg = A < -1e-9
    t_star = np.where(neg.any(-1), neg.argmax(-1), 99)
    return A, final, minbal, t_star, out_hb.mean(-1)


def wilson_upper(p: float, n: int, z: float = Z_UCB) -> float:
    if n <= 0:
        return 0.0
    den = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0))
    return float((centre + half) / den)


def solve_tau(gain_cal, claims_cal, X, coalition, h, event, stratum, target):
    """Smallest tau in [0, TAU_HI] whose one-sided 95% Wilson upper bound on the calibrated feeder insolvency rate is
    <= target over all paths, over the event paths and (where a zero-failure bound can reach the target) over the event
    paths with q = 1.0, and whose calibrated rate on those q = 1.0 event paths is <= p90_target(target, #battery
    coalition feeders) (bisect, interior midpoint)."""
    coal = np.broadcast_to(coalition, gain_cal.shape[:-1])
    ev = np.broadcast_to(event[:, None], coal.shape)
    st = np.broadcast_to((event & stratum)[:, None], coal.shape)
    n_all, n_ev, n_st = int(coal.sum()), int((coal & ev).sum()), int((coal & st).sum())
    t_st = p90_target(target, int(np.asarray(coalition).sum()))

    def f(t):
        _, _, mb, _, _ = account(gain_cal, claims_cal, t * X, h)
        bad = (mb < -1e-9) & coal
        u = [wilson_upper(bad.sum() / max(n_all, 1), n_all)]
        if n_ev:
            u.append(wilson_upper((bad & ev).sum() / n_ev, n_ev))
        if n_st:
            r_st = (bad & st).sum() / n_st
            if wilson_upper(0.0, n_st) <= target:      # a Wilson bound is attainable only with enough path-feeders
                u.append(wilson_upper(r_st, n_st))
            u.append(r_st + target - t_st)
        return max(u) - target

    if f(0.0) <= 0:
        return 0.0, True
    if f(TAU_HI) > 0:
        return TAU_HI, False
    res = bisect(f, 0.0, TAU_HI, tol=1e-4, max_iter=60)
    return float(res.high if f(res.high) <= 0 else res.x), True


# --------------------------------------------------------------------------- D1/D3 settlement
def settle(pl: cg.Players, pr: dp.Prices, active, phi, psi, fee, pi):
    """Monthly D1 payouts on (expected) resources: x_t (..., T, F, n), standalone sa_t, coalition flag (F,).
    pi is the XoL premium rate per battery kWh-day (F,), charged on each parcel's battery kWh; psi is unused (kept for
    call compatibility: the premium is additive, not a lump sum)."""
    base, _, _, sa_obj = dp.dual_base(pl, pr, active)
    sa = sa_obj.v                    # standalone of the active parcels (inactive hold zero resources)
    coal = (active & pl.present.any(axis=tuple(range(pl.g.ndim - 2)))).sum(-1) >= 2
    charge = phi * np.asarray(fee)[:, None] + np.asarray(pi)[:, None] * pl.b
    x = np.where(coal[:, None], base - charge, sa) * active
    return x, sa * active, coal


def grand(pl: cg.Players, pr: dp.Prices, active, fee, pi):
    """Grand-coalition parts of the active parcels (..., F) per key."""
    parts = dp.coalition_parts(pl.masked(active), pr, cg.grand_mask(N), np.asarray(fee), np.asarray(pi))
    return {k: v[..., 0] for k, v in parts.items()}


def v_metered(pl_exp, pl_met, pr, active, fee, pi):
    """Grand-coalition value on metered resources with the XoL premium still owed on the verified (enrolled) battery
    kWh: under-delivery does not reduce the premium contract."""
    v = grand(pl_met, pr, active, fee, pi)["v"]
    return v - np.asarray(pi) * ((pl_exp.b - pl_met.b) * active).sum(-1)


def vcg(pl_exp, pl_met, pr, active, x, fee, pi, dev):
    """D3: deviators dev (F, n) (or (T, F, n)) bear Delta = V_t(expected) - V_t(metered), apportioned by their
    dual-valued shortfall. Returns (payouts, Delta (T, F), V_met (T, F))."""
    v_exp = grand(pl_exp, pr, active, fee, pi)["v"]
    v_met = v_metered(pl_exp, pl_met, pr, active, fee, pi)
    delta = np.maximum(v_exp - v_met, 0.0)
    base_e, _, _, _ = dp.dual_base(pl_exp, pr, active)
    # shortfall value units: dual prices of the expected game applied to the undelivered resources
    _, _, duals, _ = dp.dual_base(pl_exp, pr, active)
    yG, yLD, yB, yM, yR = (np.expand_dims(y, -1) for y in duals)
    g0, l0, b0, m0, r0_ = dp.resources(pl_exp.masked(active))
    g1, l1, b1, m1, r1 = dp.resources(pl_met.masked(active))
    w = yG * (g0 - g1) + yLD * (l0 - l1) + yB * (b0 - b1) + (yM * (m0 - m1) + yR * (r0_ - r1)) / pr.eta
    w = np.maximum(w, 0.0) * dev
    tw = w.sum(-1, keepdims=True)
    nd = np.maximum(np.broadcast_to(dev, w.shape).sum(-1, keepdims=True), 1)
    share = np.where(tw > 1e-15, w / np.where(tw > 1e-15, tw, 1.0), dev / nd) * dev
    del base_e
    return x - share * delta[..., None], delta, v_met


def smoothing(x, sa, compliant, float0=None):
    """D4 seasonal smoothing per compliant parcel. Every month a compliant parcel paid below its monthly standalone
    value is topped up to it from the smoothing account (the owner brief requires Nov-Feb; iter_004 applies it in
    every month, so no member ever faces a negative-month cash call); the advance is recovered from the same parcel's
    later surplus above standalone; any advance left at maturity is netted from its bond refund.
    x, sa (..., T, F, n); compliant (F, n) or broadcastable. Returns (payments, account path (..., F, T),
    residual advance at maturity (..., F, n) USD)."""
    pay = np.array(x, copy=True)
    shp = np.broadcast_shapes(x.shape[:-3] + x.shape[-2:], np.shape(compliant)[-2:])
    adv = np.zeros(shp)
    flow = []
    for t in range(T):
        xt, st = x[..., t, :, :], sa[..., t, :, :]
        top = np.maximum(st - xt, 0.0) * compliant
        rec = np.minimum(adv, np.maximum(xt - st, 0.0)) * compliant
        pay[..., t, :, :] = xt + top - rec
        adv = adv + top - rec
        flow.append((rec - top).sum(-1))
    path = np.cumsum(np.stack(flow, -1), -1) * DAYS
    if float0 is not None:
        path = path + np.expand_dims(float0, -1)
    return pay, path, adv * DAYS


# --------------------------------------------------------------------------- planning
@dataclass
class Ctx:
    world: s1.World
    d: s1.Draw
    ex: Extra
    levers: dict
    lam: float
    plan_pl: cg.Players
    pr_plan: dp.Prices
    fee: np.ndarray
    pi: np.ndarray
    o: dict
    active: np.ndarray
    coalition: np.ndarray
    rounds: np.ndarray
    X: np.ndarray
    tau: float
    tau_feasible: bool
    float0: np.ndarray
    liquidity_exits: int
    q_cal: np.ndarray
    locked_out: np.ndarray        # (F, n) liquidity-constrained exits (cannot re-enter)
    converged: np.ndarray         # (F,) opt-out / re-entry dynamics reached a fixed point


def fee_of(d) -> float:
    return cg.FLAT_FEE_MEMBER_EQUIV * d.pr["aggregator_admin_fee_usd_per_member_day"]


def liquidity_margin(c_o, active, R0, float0, h):
    """Per-parcel liquidity-adjusted average-day gain (F, n): x - sa - r (bond_i + float_i + holdback_i) / 365.
    Members post the reserve bond and the seasonal float by fee shares phi (out of year-1 payouts); holdback
    outstanding ~ h x 3 months x the parcel's daily gain."""
    gain = (c_o["x"] - c_o["sa"]) * active
    hold = h * HOLDBACK_LAG * DAYS * np.maximum(gain, 0.0)
    L = LIQ_RATE * (c_o["phi"] * (R0 + float0)[:, None] + hold) / 365.0
    return gain - L * active


def p90_target(target: float, n: int) -> float:
    """Largest calibrated per-feeder insolvency probability p for which the realized insolvency share of n independent
    battery feeders exceeds target in at most 10% of seeds: P(Bin(n, p) > floor(target n)) <= 0.10 (exact binomial,
    bisection). Sizes the q = 1.0 stratum for K_solvent at p90."""
    if n <= 0:
        return target
    k = math.floor(target * n + 1e-12)
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if binom.sf(k, n, mid) <= 0.10:
            lo = mid
        else:
            hi = mid
    return lo


def calibrate(world, d, ex, lv, lam, active, coalition, o, fee, pi, q):
    F = len(world.feeders)
    lvi = internal(lv)
    cm = cal_multiplier(world, d, ex)
    gains, claims, fneed = [], [], []
    for k0 in range(0, K_CAL, CAL_CHUNK):
        sl = slice(k0, k0 + CAL_CHUNK)
        n = len(range(K_CAL)[sl])
        cpl = players24(world, d, np.broadcast_to(cm[sl], (n, F, 2)), ex.cal_gen[sl], ex.cal_load[sl])
        prc = prices(feeder24(world, d, lvi, lam, ex.cal_load[sl]), lv, ex)
        x, sa, _ = settle(cpl, prc, active, o["phi"], o["psi"], fee, pi)
        g = np.moveaxis((x - sa).sum(-1), -2, -1) * DAYS * coalition[:, None]
        _, path, _ = smoothing(x, sa, active)
        fneed.append(np.maximum(-path.min(-1), 0.0))  # (chunk, F) largest cumulative advance
        b_cal = (cpl.b[:, 0] * active).sum(-1)
        pc, _ = liability(ex.cal_claim_u[sl], ex.cal_claim_sev[sl], b_cal, d.pr, ex.cal_event[sl], q[sl], ex.cov_floor)
        gains.append(g)
        claims.append(pc)
    return np.concatenate(gains), np.concatenate(claims), np.concatenate(fneed).max(0) * coalition


FLOAT_MARGIN = 1.5           # seasonal float = 1.5 x the largest calibrated cumulative winter advance


def plan(world, d, ex, lv, lam, tau=None, cache: dict | None = None) -> Ctx:
    """Planning stage. cache (per seed) memoizes calibration paths by (prices, premium, active set): the holdback
    and on-bill levers do not change them."""
    F = len(world.feeders)
    lvi = internal(lv)
    plan_pl = s1.build_players(world, d, s1.plan_multiplier(world, cg.Rule(cv_basis="lower"), F))
    pr_plan = prices(s1.feeder_params(world, d, lvi, lam), lv, ex)
    fee = np.full(F, fee_of(d))
    q = cal_q(ex, float(lv["installer_feeder_share_cap"]))
    rc_in = float(lv["municipal_waiver_usd_per_renter_kwh"]) * (1.0 - float(lv["renter_credit_tenant_onbill_share"]))
    pkey = (float(lv["peak_coincidence_penalty_weight"]), rc_in, float(lv["city_xol_premium_loading"]),
            float(lv["installer_feeder_share_cap"]), float(lv["peak_credit_counterfactual_baseline"]), lam)
    # D5 premium rate: loading x expected city XoL payout per feeder-day on the registered battery set (prior measure:
    # the single-vendor stratum oversamples q = 1.0 for tau* only), quoted per registered battery kWh-day so it is an
    # additive charge on each enrolled battery
    b_reg = (plan_pl.b[0] * plan_pl.present.any(0)).sum(-1)
    _, exc = liability(ex.cal_claim_u, ex.cal_claim_sev, b_reg, d.pr, ex.cal_event, q, ex.cov_floor)
    pi_f = float(lv["city_xol_premium_loading"]) * exc[~ex.cal_stratum].sum(-1).mean(0) / (T * DAYS)
    pi = np.where(b_reg > 0, pi_f / np.where(b_reg > 0, b_reg, 1.0), 0.0)
    o, active, rounds, conv = dp.opt_out_equilibrium(plan_pl, pr_plan, fee, pi)
    locked = np.zeros_like(active)
    h = float(lv["metered_payout_holdback_share"])
    exits = 0
    max_it = int(active.size) + 1          # each pass locks out >= 1 parcel, so this bound always terminates
    for it in range(max_it):
        coalition = o["coal"].copy()
        if np.abs(o["x"].sum(-1) - grand(plan_pl, pr_plan, active, fee, pi)["v"].mean(0)).max() > EPS:
            raise AssertionError("payouts do not sum to v(N)")  # [CODE] efficiency
        b_act = (plan_pl.b[0] * active).sum(-1) * coalition
        X = planned_exposure(b_act, d.pr) * coalition
        exposed = coalition & (b_act > 0)        # feeders whose account carries battery liability
        key = pkey + (active.tobytes(),)
        if cache is not None and key in cache:
            g_cal, c_cal, need = cache[key]
        else:
            g_cal, c_cal, need = calibrate(world, d, ex, lv, lam, active, coalition, o, fee, pi, q)
            if cache is not None:
                cache[key] = (g_cal, c_cal, need)
        float0 = FLOAT_MARGIN * need
        if tau is None or it > 0:
            tau_, feas = solve_tau(g_cal, c_cal, X, exposed[None], h, ex.cal_event, ex.cal_stratum,
                                   float(lv["reserve_ruin_target"]))
        else:
            tau_, feas = tau, True
        margin = liquidity_margin(o, active, tau_ * X, float0, h)
        bad = active & (margin < -1e-9)
        if not bad.any():
            break
        if it == max_it - 1:
            raise RuntimeError("liquidity-adjusted opt-out did not converge")
        # liquidity-constrained parcels exit, battery hosts first (their liability is what the bond backs; without
        # them X_f = 0 and no bond is needed), then the rest re-form
        first = bad & (CLS == cg.CLS_P)[None]
        drop = np.where(first.any(-1, keepdims=True), first, bad)
        exits += int(drop.sum())
        locked = locked | drop
        o, active, r2, conv = dp.opt_out_equilibrium(plan_pl, pr_plan, fee, pi, active0=active & ~drop, locked_out=locked)
        rounds = rounds + r2 + drop.any(-1)
    return Ctx(world, d, ex, lv, lam, plan_pl, pr_plan, fee, pi, o, active, coalition, rounds, X, tau_, feas,
               float0, exits, q, locked, conv)


# --------------------------------------------------------------------------- actual outcomes and J
def actual(c: Ctx, arm: str, players_fn=None, met_fn=None, dev=None, event=False, credit_from=None,
           active_t=None, smooth=True, d_override=None):
    """One actual-outcome arm over 24 months. active_t (T, F, n) optionally overrides monthly membership (exits).
    Returns (metrics, extras)."""
    world, ex, lv = c.world, c.ex, c.levers
    d = c.d if d_override is None else d_override
    F = len(world.feeders)
    mult, d_arm = arm_setup(world, d, ex, arm)
    pl = players24(world, d_arm, mult, ex.gen, ex.load)
    if players_fn is not None:
        pl = players_fn(pl)
    fd = feeder24(world, d_arm, internal(lv), c.lam, ex.load)
    pr = prices(fd, lv, ex)
    pr0 = prices(fd, lv, ex, rc_in=0.0)
    act = c.active
    coal = c.coalition
    late = np.zeros(T, bool) if credit_from is None else np.arange(T) >= credit_from
    x, sa, _ = settle(pl, pr, act, c.o["phi"], c.o["psi"], c.fee, c.pi)
    if credit_from is not None:
        x0, _, _ = settle(pl, pr0, act, c.o["phi"], c.o["psi"], c.fee, c.pi)
        x = np.where(late[:, None, None], x0, x)
    pl_met = met_fn(pl) if met_fn is not None else pl
    delta = np.zeros((T, F))
    if met_fn is not None:
        x, delta, _ = vcg(pl, pl_met, pr, act, x, c.fee, c.pi, dev)
    memb = (act & coal[:, None])[None] if active_t is None else (active_t & act)
    memb = memb & (memb.sum(-1, keepdims=True) >= 2)                     # (T or 1, F, n) coalition members
    coal_t = np.broadcast_to(memb.any(-1), (T, F))
    gp = grand(pl_met, pr, memb, c.fee, c.pi)
    gp0 = grand(pl_met, pr0, memb, c.fee, c.pi)
    owed = np.asarray(c.pi) * ((pl.b - pl_met.b) * memb).sum(-1)     # premium stays owed on verified battery kWh
    gp["v"], gp0["v"] = gp["v"] - owed, gp0["v"] - owed
    if credit_from is not None:
        gp = {k: np.where(late[:, None], gp0[k], gp[k]) for k in gp}
    sa_all = dp.standalone(pl_met, pr)
    gain = np.where(coal_t, gp["v"] - (sa_all.v * memb).sum(-1), 0.0).T * DAYS        # (F, T) USD per month
    b_act = (pl.b[0] * act).sum(-1) * coal
    pool, excess = liability(ex.claim_u, ex.claim_sev, b_act, d.pr, event, Q_TAIL, ex.cov_floor)
    h = float(lv["metered_payout_holdback_share"])
    R0 = c.tau * c.X
    A, final, minbal, t_star, hold_mean = account(gain, pool, R0, h)
    exposed = coal & (b_act > 0)
    insolvent = (minbal < -1e-9) & coal
    lost = (np.maximum(gain, 0.0) * (np.arange(T)[None, :] > t_star[:, None])).sum(-1)
    icost = np.maximum(0.0, -minbal) * coal + np.where(insolvent, lost + REFORM_DAYS * c.fee, 0.0)
    if smooth:
        compliant = act if dev is None else act & ~np.asarray(dev).reshape((-1,) + act.shape).any(0)
        pay, spath, resid = smoothing(x, sa, compliant, c.float0)
    else:
        pay, spath, resid = x, np.zeros((F, T)), np.zeros((F, N))
    premium_tot = c.pi * b_act * T * DAYS
    xol_unfunded = np.maximum(0.0, excess.sum(-1) - premium_tot)
    # D7 renter credit: in-game part (inside v) and on-bill part (off-game, tenants)
    rc = float(lv["municipal_waiver_usd_per_renter_kwh"]) * (~late)[:, None]
    ob = float(lv["renter_credit_tenant_onbill_share"])
    served_m = np.where(coal_t, gp["served_m"], 0.0)
    lem_coal = (pl_met.lE * (CLS == cg.CLS_M) * memb).sum(-1)
    split_m = np.stack([d.split[:, 3], 1.0 - d.split[:, 3]], -1)
    hh_coal = world.hh * (split_m * (act & coal[:, None])[:, 6:8]).sum(-1)
    med_hh = float(np.mean(world.priors["mf_evening_kwh_per_household"]))
    cap_load = hh_coal[None] * med_hh * np.concatenate([cg.EVE_SEASON] * 2)[:, None]
    att = np.where(lem_coal > 0, np.minimum(1.0, cap_load / np.where(lem_coal > 0, lem_coal, 1.0)), 0.0)
    credited = served_m * (SUBMETER_COV + (1.0 - SUBMETER_COV) * att)
    onbill_cost = rc * ob * credited
    ingame_cost = rc * (1.0 - ob) * served_m
    incr = np.maximum(served_m - np.where(coal_t, gp0["served_m"], 0.0), 0.0)
    # D8 peak credit (ratepayer transfer) against the fixed no-tariff standalone baseline
    s0 = (sa_all.served * memb).sum(-1)
    e0 = (sa_all.export * memb).sum(-1)
    credit = np.where(coal_t, pr.c_eve * (gp["served"] - pr.bcf * s0) - pr.c_rev * (gp["export"] - pr.bcf * e0), 0.0)
    out_ = ~memb
    tot = lambda k, a: np.where(coal_t, gp[k], 0.0) + (getattr(sa_all, a) * out_).sum(-1)  # noqa: E731
    served_tot, export_tot, self_tot, ch_tot = tot("served", "served"), tot("export", "export"), tot("self", "self_"), tot("ch", "ch")
    served_m_tot = served_m + (sa_all.served_m * out_).sum(-1)
    over = 4.0 * np.maximum(0.0, fd.peak_kw - served_tot / 4.0 - fd.rating_kw) \
        + 5.0 * np.maximum(0.0, export_tot / 5.0 - fd.rev_limit_kw)
    unserved = np.maximum(0.0, fd.lem_total - served_m_tot)
    indiv = ((sa_all.self_ + sa_all.served) * memb).sum(-1)
    real = np.asarray(fd.p_day) * gp["self"] + np.asarray(fd.p_eve) * gp["served"] + np.asarray(fd.p_exp) * gp["export"] \
        - c.fee - pr.wheel * (gp["self"] + gp["served"] - indiv) - np.asarray(fd.prem) * gp["ch"]
    social_m = np.where(coal_t, real - (sa_all.energy * memb).sum(-1), 0.0)
    crf_ = crf(LIQ_RATE, METER_LIFE_YEARS)
    # revenue-grade asset meters on enrolled roofs (PV output) and lots (charge-source); loads settle on the utility's
    # existing interval meters. Tenant sub-meters exist only to attribute a paid renter credit.
    n_meter = ((act & coal[:, None]) & ((CLS == cg.CLS_W) | (CLS == cg.CLS_P))).sum(-1)
    sub_on = float(float(lv["municipal_waiver_usd_per_renter_kwh"]) > 0)
    capex = (n_meter * ex.dz["revenue_grade_meter_capex_usd_per_parcel"]
             + sub_on * SUBMETER_COV * hh_coal * ex.dz["tenant_submeter_capex_usd_per_household"]) * crf_ / 365.0 * coal
    capital = LIQ_RATE * (R0 + c.float0 + hold_mean) / 365.0 * coal
    premium_day = c.pi * b_act
    horizon = T * DAYS
    social = social_m.mean(0) - premium_day - capex - capital - (pool.sum(-1) + xol_unfunded) / horizon
    waiver = (onbill_cost + ingame_cost).mean(0)
    J_f = -social + c.lam * (over.mean(0) + unserved.mean(0)) + waiver + credit.mean(0) + icost / horizon
    hh_tot = max(hh_coal.sum(), 1.0)
    met = {
        "J": float(J_f.mean()),
        "net_social_surplus_usd_per_feeder_day": float(social.mean()),
        "renter_exclusion_share": float(unserved.sum() / fd.lem_total.sum()),
        "feeder_overload_kwh_per_feeder_day": float(over.mean()),
        "reserve_insolvency_rate": float(insolvent.sum() / max(1, exposed.sum())),
        "reserve_insolvency_rate_all_coalition_feeders": float(insolvent.sum() / max(1, coal.sum())),
        "battery_feeder_count": float(exposed.sum()),
        "waiver_cost_usd_per_feeder_day": float(waiver.mean()),
        "renter_onbill_credit_usd_per_feeder_day": float(onbill_cost.mean()),
        "tenant_onbill_savings_usd_per_household_month": float(onbill_cost.sum() * DAYS / hh_tot / T),
        "renter_credited_kwh_per_feeder_day": float(credited.mean()),
        "renter_dispatch_incremental_kwh_per_feeder_day": float(incr.mean()),
        "peak_credit_transfer_usd_per_feeder_day": float(credit.mean()),
        "xol_premium_usd_per_feeder_day": float(premium_day.mean()),
        "xol_payout_usd_per_feeder_day": float(excess.sum(-1).mean() / horizon),
        "xol_unfunded_usd_per_feeder_day": float(xol_unfunded.mean() / horizon),
        "meter_capex_usd_per_feeder_day": float(capex.mean()),
        "capital_carrying_cost_usd_per_feeder_day": float(capital.mean()),
        "insolvency_social_cost_usd_per_feeder_day": float(icost.mean() / horizon),
        "delivered_kwh_per_feeder_day": float((self_tot + served_tot).mean()),
        "export_kwh_per_feeder_day": float(export_tot.mean()),
        "curtailed_kwh_per_feeder_day": float(np.maximum(0.0, pl_met.g.sum(-1) - self_tot - ch_tot - export_tot).mean()),
        "coalition_gain_usd_per_feeder_day": float(gain.sum(-1).mean() / horizon),
        "public_ratepayer_transfer_usd_per_feeder_day": float((waiver + credit.mean(0) + xol_unfunded / horizon).mean()),
        "smoothing_min_balance_usd": float(spath.min()),
        "smoothing_residual_usd_per_feeder": float(resid.sum(-1).mean()),
        "bond_refund_usd_per_feeder": float(np.maximum(final, 0.0)[coal].mean()) if coal.any() else 0.0,
        "vcg_delta_usd_per_feeder_day": float(delta.mean()),
    }
    extras = {"x": x, "pay": pay, "sa": sa, "pl": pl, "pl_met": pl_met, "pr": pr, "fd": fd, "gain": gain, "A": A,
              "delta": delta, "credited": credited, "served_m": served_m, "lem_coal": lem_coal, "excess": excess,
              "hh_coal": hh_coal, "cap_load": cap_load, "gp": gp, "memb": memb, "R0": R0, "hold_mean": hold_mean,
              "minbal": minbal, "resid": resid}
    return met, extras


def evaluate(world, d, ex, lv, lam, arms=("SC_CENTRAL",) + SOLVENCY_ARMS, tau=None, cache=None) -> dict[str, Any]:
    c = plan(world, d, ex, lv, lam, tau, cache)
    present = c.plan_pl.present.any(0)
    out: dict[str, Any] = {
        "tau_star": c.tau, "tau_feasible": float(c.tau_feasible), "rounds": float(np.median(c.rounds)),
        "participation_share": float(c.active.sum() / present.sum()),
        "coalition_feeder_share": float(c.coalition.mean()),
        "liquidity_exits": float(c.liquidity_exits),
        "bond_to_annual_gain_median": float(np.median((c.tau * c.X / np.maximum(365 * (c.o["x"] - c.o["sa"]).sum(-1), 1e-9))[c.coalition])) if c.coalition.any() else 0.0,
        "xol_premium_quote_usd_per_feeder_day": float(np.median((c.pi * (c.plan_pl.b[0] * present).sum(-1))[(c.plan_pl.b[0] * present).sum(-1) > 0])) if (c.plan_pl.b[0] * present).sum() > 0 else 0.0,
        "dynamics_converged_share": float(c.converged.mean()),
    }
    for k in range(4):
        out[f"participation_class_{k}"] = float((c.active & (CLS == k)).sum() / max(1, (present & (CLS == k)).sum()))
    for arm in arms:
        if arm == "SC_LIABILITY_TAIL":
            met, _ = actual(c, "SC_CENTRAL", event=True)
        elif arm == "SC_CREDIT_SUSPENSION":
            met, _ = actual(c, "SC_CENTRAL", credit_from=CREDIT_ONSET)
        else:
            met, _ = actual(c, arm)
        out[arm] = met
    out["_ctx"] = c
    return out


def status_quo(world, d, ex, arm, lam):
    F = len(world.feeders)
    mult, d_arm = arm_setup(world, d, ex, "SC_CENTRAL" if arm in ("SC_LIABILITY_TAIL", "SC_CREDIT_SUSPENSION") else arm)
    pl = players24(world, d_arm, mult, ex.gen, ex.load)
    lv0 = {"coalition_inclusion_floor": 0.0, "peak_coincidence_penalty_weight": 0.0, "municipal_waiver_usd_per_parcel_day": 0.0}
    fd = feeder24(world, d_arm, lv0, lam, ex.load)
    sa = dp.standalone(pl, dp.make_prices(fd, 0.0, np.inf))
    over = 4.0 * np.maximum(0.0, fd.peak_kw - sa.served.sum(-1) / 4.0 - fd.rating_kw) \
        + 5.0 * np.maximum(0.0, sa.export.sum(-1) / 5.0 - fd.rev_limit_kw)
    unserved = np.maximum(0.0, fd.lem_total - sa.served_m.sum(-1))
    del F
    return {"J": float((lam * (over.mean(0) + unserved.mean(0))).mean()),
            "renter_exclusion_share": float(unserved.sum() / fd.lem_total.sum())}


# --------------------------------------------------------------------------- target audits (CLAIM-1, CLAIM-2)
def _players(g, b, lD, lE, cls, vkw) -> cg.Players:
    return cg.Players(g, b, lD, lE, np.asarray(cls), vkw)


def _map(pl: cg.Players, fn, cls) -> cg.Players:
    return _players(fn(pl.g), fn(pl.b), fn(pl.lD), fn(pl.lE), cls, fn(pl.vkw))


def _split(pl: cg.Players, j: int, k: int = SPLIT) -> cg.Players:
    f = lambda a: np.concatenate([a[..., :j], *([a[..., j:j + 1] / k] * k), a[..., j + 1:]], -1)  # noqa: E731
    return _map(pl, f, list(pl.cls[:j]) + [pl.cls[j]] * k + list(pl.cls[j + 1:]))


# resource-mix 3-way splits (red team, iter_004): one owner re-registers a parcel's supply and load on separate
# verified meters. Weights per attribute over the three new meters.
MIX_SPLITS = (
    {"g": (1, 0, 0), "b": (1, 0, 0), "vkw": (1, 0, 0), "lD": (0, 0.5, 0.5), "lE": (0, 0.5, 0.5)},  # supply | load/2 | load/2
    {"g": (1, 0, 0), "vkw": (1, 0, 0), "b": (0, 1, 0), "lD": (0, 0, 1), "lE": (0, 0, 1)},          # PV | battery | load
)


def _split_mix(pl: cg.Players, j: int, w: dict) -> cg.Players:
    def f(name):
        a = getattr(pl, name)
        return np.concatenate([a[..., :j], *[a[..., j:j + 1] * s for s in w[name]], a[..., j + 1:]], -1)
    return _players(f("g"), f("b"), f("lD"), f("lE"), list(pl.cls[:j]) + [pl.cls[j]] * 3 + list(pl.cls[j + 1:]), f("vkw"))


def _merge(pl: cg.Players, a: int, b: int, cls_a: int | None = None) -> tuple[cg.Players, list[int]]:
    keep = [k for k in range(pl.g.shape[-1]) if k != b]

    def f(x):
        y = x[..., keep].copy()
        y[..., keep.index(a)] = x[..., a] + x[..., b]
        return y
    cls = pl.cls[keep].copy()
    if cls_a is not None:
        cls[keep.index(a)] = cls_a
    return _map(pl, f, cls), keep


def _scale(pl: cg.Players, js, a: float, months=None) -> cg.Players:
    k = np.ones(pl.g.shape[-1])
    k[list(js)] = a
    if months is None:
        return _map(pl, lambda x: x * k, pl.cls)
    mk = np.ones(pl.g.shape[-3])[:, None, None] * np.ones_like(k)
    mk[months] = k
    return _map(pl, lambda x: x * mk, pl.cls)


def core_share(x, v_all, active, coal):
    """(share of coalition feeders whose payout is in the parcel core, max excess) over subsets of the active set."""
    masks = cg.subset_masks(x.shape[-1])
    allm = (active * (1 << np.arange(x.shape[-1]))).sum(-1)
    sub = (masks @ (1 << np.arange(x.shape[-1]))).astype(int)
    inside = (sub[None, :] & ~allm[:, None]) == 0
    mx = np.where(inside, v_all - x @ masks.T, -np.inf).max(-1)
    share = float((mx[coal] <= EPS).mean()) if coal.any() else 1.0
    return share, float(mx[coal].max()) if coal.any() else 0.0, mx


def rule_audit(c: Ctx) -> dict[str, float]:
    F = len(c.world.feeders)
    pl, pr, act, coal, o = c.plan_pl, c.pr_plan, c.active, c.coalition, c.o
    fee, pi = c.fee, c.pi
    masks = cg.subset_masks(N)
    present = pl.present.any(0)
    x, sa = o["x"], o["sa"]
    # the contracting units are ALL registered parcels: enrolled ones are paid x, opted-out ones v({j})
    x_full = np.where(act, x, o["sa_all"]) * present
    v_all = dp.values(pl.masked(present), pr, masks, fee, pi).mean(0)
    v_act = dp.values(pl.masked(act), pr, masks, fee, pi).mean(0)
    allm = (act * (1 << np.arange(N))).sum(-1)
    vn = v_act[np.arange(F), allm]
    games = present.sum(-1) >= 2                      # every feeder with >= 2 registered parcels is a game
    out: dict[str, float] = {"games": float(games.sum()), "coalition_games": float(coal.sum())}
    out["eff_max_abs_err"] = float(np.abs(x.sum(-1) - vn).max())
    ir = 0
    for k in range(4):
        m = (CLS == k)[None] & act
        ir += int(((x * m).sum(-1) < (sa * m).sum(-1) - 1e-9).sum())
    out["ir_class_violations"] = float(ir)
    out["ir_parcel_violations"] = float(((x < sa - 1e-9) & act).sum())
    lm = liquidity_margin(o, act, c.tau * c.X, c.float0, float(c.levers["metered_payout_holdback_share"]))
    out["ir_liquidity_min_margin"] = float(np.where(act & coal[:, None], lm, np.inf).min()) if coal.any() else 0.0
    out["ir_liquidity_violations"] = float(((lm < -1e-9) & act).sum())
    share, mx, _ = core_share(x_full, v_all, present, games)
    out["core_parcel_share"], out["core_parcel_max_excess"] = share, mx
    out["core_active_only_share_diag"] = core_share(x, v_act, act, coal)[0]
    out["opted_out_parcels"] = float((present & ~act).sum())
    out["dynamics_unconverged_feeders"] = float((~c.converged).sum())
    # renter-free enclave (ALL registered non-renter parcels, opted-out ones included) and its renter credit
    enc = (present & (CLS != cg.CLS_M)[None]).astype(int)
    eidx = (enc * (1 << np.arange(N))).sum(-1)
    has_m = (present & (CLS == cg.CLS_M)[None]).any(-1)
    rel = games & has_m & (enc.sum(-1) >= 2)
    enc_ex = (v_all - x_full @ masks.T)[np.arange(F), eidx]
    out["enclave_games"] = float(rel.sum())
    out["enclave_violations"] = float(((enc_ex > EPS) & rel).sum())
    out["enclave_max_excess"] = float(np.where(rel, enc_ex, -np.inf).max()) if rel.any() else 0.0
    parts = dp.coalition_parts(pl.masked(present), pr, masks, fee, pi)
    enc_served_m = parts["served_m"].mean(0)[np.arange(F), eidx]
    out["enclave_waiver_violations"] = float(((enc_served_m * float(c.levers["municipal_waiver_usd_per_renter_kwh"]) > 1e-12) & rel).sum())
    # K_sym + K_dummy: M2 split into identical halves + a zero-asset registrant
    aug = _map(pl.masked(act), lambda a: np.concatenate([a[..., :7], a[..., 7:8] / 2, a[..., 7:8] / 2, np.zeros_like(a[..., :1])], -1),
               list(CLS[:7]) + [cg.CLS_M] * 3)
    act_aug = np.concatenate([act[:, :7], np.repeat(act[:, 7:8], 2, 1), np.ones((F, 1), bool)], 1)
    xa = dp.owen_payouts(aug, pr, act_aug, fee, pi)["x"]
    out["sym_max_abs_diff"] = float(np.where(act[:, 7], np.abs(xa[:, 7] - xa[:, 8]), 0.0).max())
    out["dummy_max_abs"] = float(np.abs(xa[:, 9]).max())
    # K_sybil: every active parcel splits 3 ways
    g = np.full((F, N), -np.inf)
    for j in range(N):
        actj = np.concatenate([act[:, :j], np.repeat(act[:, j:j + 1], SPLIT, 1), act[:, j + 1:]], 1)
        xs = dp.owen_payouts(_split(pl.masked(act), j), pr, actj, fee, pi)["x"]
        g[:, j] = np.where(act[:, j], xs[:, j:j + SPLIT].sum(-1) - x[:, j], -np.inf)
    out["sybil_max_gain"] = float(np.where(coal[:, None], g, -np.inf).max()) if coal.any() else 0.0
    out["sybil_gain_games"] = float(((g > EPS).any(-1) & coal).sum())
    # K_sybil (resource-mix): supply and load of one parcel re-registered on separate meters (MIX_SPLITS)
    gm = np.full((F, N), -np.inf)
    for j in range(N):
        actj = np.concatenate([act[:, :j], np.repeat(act[:, j:j + 1], 3, 1), act[:, j + 1:]], 1)
        for w in MIX_SPLITS:
            xs = dp.owen_payouts(_split_mix(pl.masked(act), j, w), pr, actj, fee, pi)["x"]
            gm[:, j] = np.maximum(gm[:, j], np.where(act[:, j], xs[:, j:j + 3].sum(-1) - x[:, j], -np.inf))
    out["sybil_mix_max_gain"] = float(np.where(coal[:, None], gm, -np.inf).max()) if coal.any() else 0.0
    out["sybil_mix_gain_games"] = float(((gm > EPS).any(-1) & coal).sum())
    # K_merge: same-class pairs registered as one parcel; cross-class W1 + P1 common owner (per-class meters)
    mg = -np.inf
    mgames = 0
    for a, b in SAME_CLASS_PAIRS:
        both = (act[:, a] | act[:, b]) & present[:, a] & present[:, b] & coal
        ma = act.copy()
        ma[:, a] |= act[:, b]
        mpl, keep = _merge(pl.masked(present), a, b)
        xm = dp.owen_payouts(mpl, pr, ma[:, keep], fee, pi)["x"]
        gm = xm[:, keep.index(a)] - x_full[:, a] - x_full[:, b]
        mg = max(mg, float(np.where(both, gm, -np.inf).max()) if both.any() else -np.inf)
        mgames += int(((gm > EPS) & both).sum())
    a, b = CROSS_PAIR
    both = act[:, a] & act[:, b] & coal
    out["merge_pairs_tested"] = float(sum(int(((act[:, i] | act[:, j]) & present[:, i] & present[:, j] & coal).sum()) for i, j in SAME_CLASS_PAIRS)
                                      + int((act[:, a] & act[:, b] & coal).sum()))
    # rule: a cross-class common owner keeps one revenue-grade meter per class, so its payout is the sum of its meters'
    # payouts (gain 0 by construction); diagnostics: (i) the payout if the rule priced the merged meter as one parcel,
    # (ii) the owner's behind-the-meter outside option (W+P on one meter, standalone, no tariff)
    mpl, keep = _merge(pl.masked(act), a, b, cls_a=cg.CLS_W)
    xm = dp.owen_payouts(mpl, pr, act[:, keep], fee, pi)["x"]
    gwp = xm[:, keep.index(a)] - x[:, a] - x[:, b]
    out["merge_max_gain"] = float(max(mg, 0.0 if both.any() else mg))
    out["merge_gain_games"] = float(mgames)
    out["merge_wp_single_meter_max_gain_diag"] = float(np.where(both, gwp, -np.inf).max()) if both.any() else 0.0
    btm = dp.standalone(mpl, pr).v.mean(0)[:, keep.index(a)]
    short = btm - x[:, a] - x[:, b]
    out["merge_wp_btm_exit_feeders_diag"] = float(((short > EPS) & both).sum())
    out["merge_wp_btm_max_shortfall_diag"] = float(np.where(both, short, -np.inf).max()) if both.any() else 0.0
    # K_withhold (operational, D3): each active parcel delivers a x its verified availability all year; the VCG
    # settlement deducts Delta = V(expected) - V(metered). Payout gain = -Delta; net gain adds the standalone value of
    # the withheld capacity used privately, (1 - a) v({i}).
    v_exp = grand(pl, pr, act, fee, pi)["v"].mean(0)
    wg, wn = -np.inf, -np.inf
    wgames = 0
    for aa in WITHHOLD_GRID:
        for j in range(N):
            vm = v_metered(pl, _scale(pl, [j], aa), pr, act, fee, pi).mean(0)
            dlt = np.maximum(v_exp - vm, 0.0)
            ok = act[:, j] & coal
            if ok.any():
                wg = max(wg, float((-dlt)[ok].max()))
                net = (1.0 - aa) * sa[:, j] - dlt
                wn = max(wn, float(net[ok].max()))
                wgames += int(((net > EPS) & ok).sum())
    out["withhold_max_gain"], out["withhold_max_net_gain"], out["withhold_gain_games"] = wg, wn, float(wgames)
    pg, pn = -np.inf, -np.inf
    pgames = 0
    for aa in JOINT_GRID:
        for i, j in SAME_CLASS_PAIRS:
            vm = v_metered(pl, _scale(pl, [i, j], aa), pr, act, fee, pi).mean(0)
            dlt = np.maximum(v_exp - vm, 0.0)
            ok = act[:, i] & act[:, j] & coal
            if ok.any():
                pg = max(pg, float((-dlt)[ok].max()))
                net = (1.0 - aa) * (sa[:, i] + sa[:, j]) - dlt
                pn = max(pn, float(net[ok].max()))
                pgames += int(((net > EPS) & ok).sum())
    out["withhold_pair_max_gain"], out["withhold_pair_max_net_gain"], out["withhold_pair_gain_games"] = pg, pn, float(pgames)
    out["withhold_pairs_tested"] = float(sum(int((act[:, i] & act[:, j] & coal).sum()) for i, j in SAME_CLASS_PAIRS))
    return out


def central_core(c: Ctx) -> dict[str, float]:
    """Diagnostic: D1 payouts on the SC_CENTRAL metered year-1 game (verified capacity, realized weather), all
    registered parcels (opted-out ones at standalone)."""
    mult, d_arm = arm_setup(c.world, c.d, c.ex, "SC_CENTRAL")
    pl = players24(c.world, d_arm, mult, c.ex.gen, c.ex.load)
    pr = prices(feeder24(c.world, d_arm, internal(c.levers), c.lam, c.ex.load), c.levers, c.ex)
    x, _, _ = settle(pl, pr, c.active, c.o["phi"], c.o["psi"], c.fee, c.pi)
    sl = lambda a: a[:12]  # noqa: E731
    pl1 = _map(pl, sl, pl.cls)
    pr1 = dp.Prices(pr.eta, *(sl(getattr(pr, k)) for k in ("wheel", "u1", "uM", "uR", "uo", "u1g", "usg", "uog", "c_eve", "c_rev")),
                    pr.rc_in, pr.bcf)
    present = c.plan_pl.present.any(0)
    sa1 = dp.standalone(pl1, pr1).v.mean(0)
    x_full = np.where(c.active, x[:12].mean(0), sa1) * present
    v_all = dp.values(pl1.masked(present), pr1, cg.subset_masks(N), c.fee, c.pi).mean(0)
    share, mx, _ = core_share(x_full, v_all, present, present.sum(-1) >= 2)
    return {"central_core_share": share, "central_core_max_excess": mx}


# --------------------------------------------------------------------------- stress arms for the target
def stress_arms(c: Ctx, base: dict) -> dict[str, dict]:
    world, d, ex, lv = c.world, c.d, c.ex, c.levers
    F = len(world.feeders)
    out: dict[str, dict] = {}
    sq = base["sq"]
    cen_m, cen = actual(c, "SC_CENTRAL")
    # hosting floor, announced
    d_h = copy.copy(d)
    d_h.pr = dict(d.pr, reverse_flow_hosting_fraction_of_rating=HOSTING_FLOOR)
    ch = plan(world, d_h, ex, lv, c.lam, tau=c.tau)
    m_h, _ = actual(ch, "SC_CENTRAL")
    m_h["J_sq"] = status_quo(world, d_h, ex, "SC_CENTRAL", c.lam)["J"]
    out["SC_HOSTING_FLOOR"] = m_h

    def consent(pl):
        k = np.where(CLS == cg.CLS_M, CONSENT, 1.0)
        return replace(pl, lD=pl.lD * k, lE=pl.lE * k, vkw=pl.vkw * k)
    m_c, _ = actual(c, "SC_CENTRAL", players_fn=consent)
    out["SC_LANDLORD_CONSENT"] = dict(m_c, J_sq=sq["SC_CENTRAL"]["J"])
    out["SC_GRID_CHARGING"] = grid_charging(c, cen_m, cen, sq)
    out["SC_METER_INFLATION"] = meter_inflation(c, cen_m, sq)
    out["SC_PARCEL_MERGE"] = parcel_merge(c, cen_m, sq)
    out["SC_JOINT_WITHHOLD"] = joint_withhold(c, cen_m, cen, sq)
    out["SC_LOT_SOC_RESERVE"] = soc_reserve(c, cen_m, cen, sq)
    out["SC_RENEWAL_DEFECTION"] = renewal_defection(c, cen_m, sq)
    out["SC_WINTER_EXIT"] = winter_exit(c, cen_m, cen, sq)
    # diagnostic: XoL premium unloaded (loading 0) -> battery participation sensitivity
    c0 = plan(world, d, ex, dict(lv, city_xol_premium_loading=0.0), c.lam)
    m0, _ = actual(c0, "SC_CENTRAL")
    out["SC_XOL_UNLOADED"] = dict(m0, J_sq=sq["SC_CENTRAL"]["J"],
                                  battery_participation=float((c0.active & (CLS == cg.CLS_P)).sum() / max(1, (c0.plan_pl.present.any(0) & (CLS == cg.CLS_P)).sum())))
    del F
    return out


def grid_charging(c, cen_m, cen, sq):
    """Un-metered vs interval-matched (D9) grid charging: a second cycle of GRID_CHARGE_SHARE x battery kWh is
    grid-charged and claimed as solar discharge to the remaining evening load. Interval matching credits only
    min(charge, metered roof surplus) per interval; a residual misattribution share leaks."""
    pl, pr, gp = cen["pl"], cen["pr"], cen["gp"]
    memb = cen["memb"]
    B = (pl.b * memb).sum(-1)
    LE = (pl.lE * memb).sum(-1)
    LEM = (pl.lE * memb * (CLS == cg.CLS_M)).sum(-1)
    rem = np.maximum(LE - gp["served"], 0.0)
    rem_m = np.maximum(LEM - gp["served_m"], 0.0)
    ch2 = GRID_CHARGE_SHARE * np.minimum(B, rem / pr.eta)
    deliv = pr.eta * ch2
    frac_m = np.where(rem > 0, rem_m / np.where(rem > 0, rem, 1.0), 0.0)
    rc = float(c.levers["municipal_waiver_usd_per_renter_kwh"])
    credit_per = pr.c_eve + rc * frac_m
    leak_un = deliv * credit_per
    # interval matching: credited charge = min(charge, metered roof surplus); the part of the grid cycle matched by
    # concurrent roof export is dispatch-equivalent to storing that PV (no leakage), the rest leaks at the residual
    # misattribution share
    matched = np.minimum(ch2, gp["export"])
    mis = c.ex.dz["charge_source_misattribution_share"]
    leak_m = mis * pr.eta * (ch2 - matched) * credit_per
    m = dict(cen_m, J_sq=sq["SC_CENTRAL"]["J"])
    m["grid_charged_kwh_per_feeder_day_attempted"] = float(ch2.mean())
    m["credit_leakage_unmetered_usd_per_feeder_day"] = float(leak_un.mean())
    m["credit_leakage_interval_matched_usd_per_feeder_day"] = float(leak_m.mean())
    m["J_unmetered"] = cen_m["J"] + float(leak_un.mean())
    m["J"] = cen_m["J"] + float(leak_m.mean())
    return m


def meter_inflation(c, cen_m, sq):
    """Renter meter evening kWh x1.3 from non-tenant circuits. Unmitigated: every served renter-meter kWh is
    credited. D6/D9: tenant_submeter_coverage_share of households are sub-metered (exact); the rest are credited
    only up to the binding prior-median seasonal per-household cap on the meter's load attribution."""
    def inflate(pl):
        k = np.where(CLS == cg.CLS_M, METER_INFLATION, 1.0)
        return replace(pl, lE=pl.lE * k)
    m_u, ex_ = actual(c, "SC_CENTRAL", players_fn=inflate)
    rc = float(c.levers["municipal_waiver_usd_per_renter_kwh"])   # in-game and on-bill parts both ride on credited kWh
    served_m, lem, cap = ex_["served_m"], ex_["lem_coal"], ex_["cap_load"]
    tenant = served_m / METER_INFLATION
    att = np.where(lem > 0, np.minimum(1.0, cap / np.where(lem > 0, lem, 1.0)), 0.0)
    credited = served_m * (SUBMETER_COV / METER_INFLATION + (1.0 - SUBMETER_COV) * att)
    m = dict(m_u, J_sq=sq["SC_CENTRAL"]["J"])
    m["credit_leakage_unmitigated_usd_per_feeder_day"] = float((rc * (served_m - tenant)).mean())
    m["credit_leakage_mitigated_usd_per_feeder_day"] = float((rc * np.maximum(credited - tenant, 0.0)).mean())
    m["tenant_undercredit_usd_per_feeder_day"] = float((rc * np.maximum(tenant - credited, 0.0)).mean())
    m["household_cap_binding_share"] = float(((cap < lem) & (lem > 0)).sum() / max(1, (lem > 0).sum()))
    return m


def parcel_merge(c, cen_m, sq):
    """common_owner_parcel_merge_share 0.5: on half the coalition feeders one owner holds both parcels of a class
    (run per class) or W1 + P1. Same-class: payouts unchanged (linear rule). W1 + P1: the owner exits to a
    behind-the-meter merged standalone where that beats its two meters' payouts; the rest re-form."""
    F = len(c.world.feeders)
    pick = (np.random.default_rng([c.d.seed, 83]).random(F) < MERGE_SHARE) & c.coalition
    o, act = c.o, c.active
    mx = 0.0
    for a, b in SAME_CLASS_PAIRS:
        both = act[:, a] & act[:, b] & pick
        mpl, keep = _merge(c.plan_pl.masked(act), a, b)
        xm = dp.owen_payouts(mpl, c.pr_plan, act[:, keep], c.fee, c.pi)["x"]
        gm = xm[:, keep.index(a)] - o["x"][:, a] - o["x"][:, b]
        if both.any():
            mx = max(mx, float(np.abs(gm[both]).max()))
    a, b = CROSS_PAIR
    both = act[:, a] & act[:, b] & pick
    mpl, keep = _merge(c.plan_pl.masked(act), a, b, cls_a=cg.CLS_W)
    btm = dp.standalone(mpl, c.pr_plan).v.mean(0)[:, keep.index(a)]
    exit_ = both & (btm > o["x"][:, a] + o["x"][:, b] + EPS)
    m = dict(cen_m, J_sq=sq["SC_CENTRAL"]["J"])
    if exit_.any():
        act2 = act.copy()
        act2[exit_, a] = False
        act2[exit_, b] = False
        o2, act2, _, _ = dp.opt_out_equilibrium(c.plan_pl, c.pr_plan, c.fee, c.pi, active0=act2, locked_out=c.locked_out | (~act2 & c.active))
        c2 = replace(c, o=o2, active=act2, coalition=o2["coal"])
        m2, _ = actual(c2, "SC_CENTRAL")
        m = dict(m2, J_sq=sq["SC_CENTRAL"]["J"])
    m["same_class_merge_max_payout_change"] = mx
    m["wp_common_owner_feeders"] = float(both.sum())
    m["wp_btm_exits"] = float(exit_.sum())
    return m


def _vcg_arm(c, cen_m, cen, sq, js_list, a, months=None):
    """Operational under-delivery by parcel sets js (a x verified availability) settled by D3."""
    rows = []
    for js in js_list:
        dev = np.zeros(N, bool)
        dev[list(js)] = True
        devm = c.active & dev[None]
        if months is not None:
            devm = devm[None] & np.isin(np.arange(T), months)[:, None, None]
        m, e = actual(c, "SC_CENTRAL", met_fn=lambda pl, js=js: _scale(pl, js, a, months), dev=devm)
        dpay = (e["x"] - cen["x"])                                   # (T, F, n) payout change vs compliant
        comp = ~np.broadcast_to(devm, dpay.shape)
        dev_change = (dpay * ~comp).sum(-1)                          # deviators' payout change per month
        # escrow: deviators' holdback outstanding + their bond share; uncovered = negative payouts beyond it
        neg = np.maximum(-(e["x"] * ~comp), 0.0).sum(-1).sum(0) * DAYS
        esc = (c.o["phi"] * dev[None]).sum(-1) * e["R0"] + float(c.levers["metered_payout_holdback_share"]) * \
            HOLDBACK_LAG * DAYS * np.maximum((cen["x"] - cen["sa"]) * dev[None], 0.0).sum(-1).max(0)
        rows.append({"m": m, "dev_max_change": float(dev_change.max()), "comp_max_abs_change": float(np.abs(dpay * comp).max()),
                     "uncovered": float(np.maximum(neg - esc, 0.0).mean()), "delta": m["vcg_delta_usd_per_feeder_day"]})
    worst = max(rows, key=lambda r: r["m"]["J"])
    m = dict(worst["m"], J_sq=sq["SC_CENTRAL"]["J"])
    m["deviator_max_payout_change_usd_per_day"] = max(r["dev_max_change"] for r in rows)
    m["compliant_max_abs_payout_change_usd_per_day"] = max(r["comp_max_abs_change"] for r in rows)
    m["uncovered_shortfall_usd_per_feeder"] = max(r["uncovered"] for r in rows)
    m["vcg_delta_max_usd_per_feeder_day"] = max(r["delta"] for r in rows)
    return m


def joint_withhold(c, cen_m, cen, sq):
    return _vcg_arm(c, cen_m, cen, sq, SAME_CLASS_PAIRS, JOINT_WITHHOLD)


def soc_reserve(c, cen_m, cen, sq):
    return _vcg_arm(c, cen_m, cen, sq, [(4, 5)], SOC_MULT, months=list(range(SOC_ONSET, T)))


def renewal_defection(c, cen_m, sq):
    """annual_renewal_parcel_defection_share 1.0 at step 13: every blocking sub-coalition of the year-2 enrollment game
    (over ALL registered parcels, opted-out ones at standalone) forms on its own with zero holdback forfeiture; its
    enrolled members leave the coalition (valued conservatively at standalone), the rest re-form."""
    F = len(c.world.feeders)
    present = c.plan_pl.present.any(0)
    x_full = np.where(c.active, c.o["x"], c.o["sa_all"]) * present
    v_all = dp.values(c.plan_pl.masked(present), c.pr_plan, cg.subset_masks(N), c.fee, c.pi).mean(0)
    games = present.sum(-1) >= 2
    _, _, mx = core_share(x_full, v_all, present, games)
    blocking = games & (mx > EPS)
    m = dict(cen_m, J_sq=sq["SC_CENTRAL"]["J"])
    if blocking.any():
        masks = cg.subset_masks(N)
        allm = (present * (1 << np.arange(N))).sum(-1)
        sub = (masks @ (1 << np.arange(N))).astype(int)
        ok = ((sub[None, :] & ~allm[:, None]) == 0) & (sub[None, :] > 0)
        exc = np.where(ok, v_all - x_full @ masks.T, -np.inf)
        s_star = exc.argmax(-1)
        in_s = ((s_star[:, None] >> np.arange(N)) & 1).astype(bool) & blocking[:, None]
        act_t = np.broadcast_to(c.active, (T, F, N)).copy()
        act_t[RENEWAL_ONSET:] &= ~in_s[None]
        m2, _ = actual(c, "SC_CENTRAL", active_t=act_t)
        m = dict(m2, J_sq=sq["SC_CENTRAL"]["J"])
    m["blocking_feeders_at_renewal"] = float(blocking.sum())
    m["renewal_exits"] = float(blocking.sum() * RENEWAL_SHARE)
    return m


def winter_exit(c, cen_m, cen, sq):
    """winter_monthly_ir_exit_share 1.0 from step 11: parcels paid below their monthly standalone value in Nov-Feb
    exit until March. With D4 smoothing no compliant parcel is; the counterfactual without smoothing is reported."""
    act = c.active
    winter = np.isin(np.arange(T) % 12, WINTER) & (np.arange(T) >= WINTER_ONSET)
    below_s = (cen["pay"] < cen["sa"] - 1e-9) & act[None] & winter[:, None, None]
    below_u = (cen["x"] < cen["sa"] - 1e-9) & act[None] & winter[:, None, None]
    m = dict(cen_m, J_sq=sq["SC_CENTRAL"]["J"])
    m["winter_below_standalone_parcel_months_smoothed"] = float(below_s.sum())
    m["winter_below_standalone_parcel_months_unsmoothed"] = float(below_u.sum())
    act_t = np.broadcast_to(act, (T,) + act.shape) & ~below_u
    mu, _ = actual(c, "SC_CENTRAL", active_t=act_t)
    m["J_unsmoothed_exits"] = mu["J"]
    m["renter_exclusion_unsmoothed_exits"] = mu["renter_exclusion_share"]
    # realized (ex-post) class-level IR over the 24 months: payments net of advances left at maturity vs standalone
    net = cen["pay"].sum(0) * DAYS - cen["resid"]
    sa_tot = cen["sa"].sum(0) * DAYS
    viol = 0
    for k in range(4):
        msk = (CLS == k)[None] & act & c.coalition[:, None]
        viol += int((((net * msk).sum(-1) < (sa_tot * msk).sum(-1) - 1e-6) & msk.any(-1)).sum())
    m["realized_ir_class_violations"] = float(viol)
    m["any_month_below_standalone_parcel_months_smoothed"] = float(((cen["pay"] < cen["sa"] - 1e-9) & act[None]).sum())
    m["smoothing_min_balance_usd"] = cen_m["smoothing_min_balance_usd"]
    return m


# --------------------------------------------------------------------------- sweep
_W: dict[str, Any] = {}


def _init(iter_num: str):
    _W["world"] = s1.load_world(iter_num)


def _strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def lever_grid(spec: dict) -> list[dict[str, float]]:
    """Product of spec.lever_grid, skipping on-bill shares below 1 when the renter credit is 0 (identical policies)."""
    grid = s1.lever_grid_from_spec(spec)
    return [lv for lv in grid if not (lv["municipal_waiver_usd_per_renter_kwh"] == 0.0 and lv["renter_credit_tenant_onbill_share"] < 1.0)]


def shadow(c: Ctx, lam0: float) -> dict:
    """SC_SHADOW_NEAR_ZERO: tariff and J at lam0; equilibrium re-solved, design tau*, bond and float kept."""
    world, d, ex, lv = c.world, c.d, c.ex, c.levers
    pr0 = prices(s1.feeder_params(world, d, internal(lv), lam0), lv, ex)
    o, act, rounds, _ = dp.opt_out_equilibrium(c.plan_pl, pr0, c.fee, c.pi, locked_out=c.locked_out)
    c0 = replace(c, lam=lam0, pr_plan=pr0, o=o, active=act, coalition=o["coal"], rounds=rounds)
    m, _ = actual(c0, "SC_CENTRAL")
    return m


def _run_seed(args):
    seed, grid, lam = args
    world = _W["world"]
    d = s1.make_draw(world, seed)
    ex = make_extra(world, d)
    sq = {arm: status_quo(world, d, ex, arm, lam) for arm in ("SC_CENTRAL",) + SOLVENCY_ARMS}
    sq["SC_SHADOW_NEAR_ZERO"] = status_quo(world, d, ex, "SC_CENTRAL", s1.LAMBDA_NEAR_ZERO)
    cache: dict = {}
    rows = {}
    for lv in grid:
        r = evaluate(world, d, ex, lv, lam, cache=cache)
        r["SC_SHADOW_NEAR_ZERO"] = shadow(r["_ctx"], s1.LAMBDA_NEAR_ZERO)
        rows[policy_id(lv)] = _strip(r)
    return seed, sq, rows


def _run_target(args):
    seed, lv, lam = args
    world = _W["world"]
    d = s1.make_draw(world, seed)
    ex = make_extra(world, d)
    r = evaluate(world, d, ex, lv, lam, arms=("SC_CENTRAL",))
    c = r["_ctx"]
    sq = {"SC_CENTRAL": status_quo(world, d, ex, "SC_CENTRAL", lam)}
    out = {"audit": rule_audit(c), "core": central_core(c), "tau": c.tau}
    out["stress"] = stress_arms(c, {"sq": sq})
    return seed, out


ARMS_ALL = ("SC_CENTRAL",) + SOLVENCY_ARMS + ("SC_SHADOW_NEAR_ZERO",)
SCALARS = ("tau_star", "tau_feasible", "rounds", "participation_share", "coalition_feeder_share", "liquidity_exits",
           "bond_to_annual_gain_median", "xol_premium_quote_usd_per_feeder_day", "dynamics_converged_share",
           "participation_class_0", "participation_class_1", "participation_class_2", "participation_class_3")


def summarize(grid, per_seed):
    table = {}
    for lv in grid:
        pid = policy_id(lv)
        t: dict[str, Any] = {}
        for arm in ARMS_ALL:
            keys = per_seed[0][2][pid][arm].keys()
            a = {k: np.array([ps[2][pid][arm][k] for ps in per_seed]) for k in keys}
            dJ = {ps[0]: ps[2][pid][arm]["J"] - ps[1][arm]["J"] for ps in per_seed}
            t[arm] = {"median": {k: float(np.median(v)) for k, v in a.items()},
                      "p90": {k: float(np.quantile(v, 0.9)) for k, v in a.items()},
                      "dJ": dJ, "ci": paired_ci(dJ, level=s1.CI_LEVEL, method="empirical"),
                      "J_by_seed": {ps[0]: ps[2][pid][arm]["J"] for ps in per_seed}}
        for k in SCALARS:
            v = np.array([ps[2][pid][k] for ps in per_seed])
            t[k] = (float(np.median(v)), float(np.quantile(v, 0.9)), float(v.min()))
        rt = lv["reserve_ruin_target"] + 1e-12
        t["solvent"] = all(t[a]["p90"]["reserve_insolvency_rate"] <= rt and t[a]["median"]["reserve_insolvency_rate"] <= rt
                           for a in SOLVENCY_ARMS)
        table[pid] = t
    return table


def select(table, grid):
    """D10: Pareto frontier of the policies solvent at p90 in every solvency arm; target = minimum median J; among
    frontier policies whose paired 90% CI of J - J(min) contains 0, the lowest public + ratepayer transfer wins."""
    feas = [lv for lv in grid if table[policy_id(lv)]["solvent"]]
    pool = feas or grid
    items = [{"pid": policy_id(lv), "levers": lv, **{k: table[policy_id(lv)]["SC_CENTRAL"]["median"][k] for k in OBJECTIVES}}
             for lv in pool]
    front = pareto_frontier(items, OBJECTIVES)
    if not feas:
        front.sort(key=lambda it: (max(table[it["pid"]][a]["p90"]["reserve_insolvency_rate"] for a in SOLVENCY_ARMS), it["J"]))
        return front, 0, []
    front.sort(key=lambda it: it["J"])
    best = front[0]["pid"]
    ties = []
    for it in front:
        jb, jp = table[best]["SC_CENTRAL"]["J_by_seed"], table[it["pid"]]["SC_CENTRAL"]["J_by_seed"]
        ci = paired_ci({s: jp[s] - jb[s] for s in jb}, level=s1.CI_LEVEL, method="empirical")
        if ci.lower <= 0.0 <= ci.upper or it["pid"] == best:
            ties.append(it["pid"])
    tr = lambda pid: table[pid]["SC_CENTRAL"]["median"]["public_ratepayer_transfer_usd_per_feeder_day"]  # noqa: E731
    winner = min(ties, key=lambda pid: (tr(pid), table[pid]["SC_CENTRAL"]["median"]["J"]))
    front.sort(key=lambda it: (it["pid"] != winner, it["J"]))
    return front, len(feas), ties


# --------------------------------------------------------------------------- claims and report lines
def _P(b: bool) -> str:
    return "PASS" if b else "FAIL"


def claims_text(target, table, tgt, n_seeds, lv):
    A = {k: np.array([v["audit"][k] for v in tgt.values()]) for k in next(iter(tgt.values()))["audit"]}
    games = int(A["games"].sum())
    t = table[target]
    ok = {}
    k_eff = A["eff_max_abs_err"].max() <= EPS
    k_sym = A["sym_max_abs_diff"].max() <= 1e-9
    k_dummy = A["dummy_max_abs"].max() <= 1e-9
    k_ir = A["ir_class_violations"].sum() == 0 and A["ir_parcel_violations"].sum() == 0 and A["ir_liquidity_violations"].sum() == 0
    k_syb = max(A["sybil_max_gain"].max(), A["sybil_mix_max_gain"].max()) <= EPS
    k_mrg = A["merge_max_gain"].max() <= EPS
    k_wh = A["withhold_max_gain"].max() <= EPS and A["withhold_max_net_gain"].max() <= EPS
    k_whp = A["withhold_pair_max_gain"].max() <= EPS and A["withhold_pair_max_net_gain"].max() <= EPS
    ok["CLAIM-1"] = bool(k_eff and k_sym and k_dummy and k_ir and k_syb and k_mrg and k_wh and k_whp)
    l1 = (f"[CLAIM-1] {_P(ok['CLAIM-1'])}: target {target} over {n_seeds} seeds x 121 feeders ({int(A['coalition_games'].sum())} "
          f"coalition games; Owen dual-price parcel allocation x_i = y . r_i + a_i - rho b_i - phi_i F on the annual verified "
          f"planning game). "
          f"K_eff max|sum payouts - v(N)| = {A['eff_max_abs_err'].max():.2e} ({_P(k_eff)}); K_sym max twin gap = "
          f"{A['sym_max_abs_diff'].max():.2e} ({_P(k_sym)}); K_dummy max|payout of zero-asset registrant| = "
          f"{A['dummy_max_abs'].max():.2e} ({_P(k_dummy)}); K_ir class-level violations {int(A['ir_class_violations'].sum())} "
          f"of {int(A['coalition_games'].sum()) * 4}, parcel-level {int(A['ir_parcel_violations'].sum())}, liquidity-adjusted (bond, float and holdback "
          f"at 15%/yr) {int(A['ir_liquidity_violations'].sum())}, min liquidity-adjusted margin {A['ir_liquidity_min_margin'].min():.2e} "
          f"USD/day ({_P(k_ir)}); K_sybil each of the 8 parcels split 3 ways in turn: max owner gain {A['sybil_max_gain'].max():.2e} "
          f"USD/day, gain > 1e-6 in {int(A['sybil_gain_games'].sum())} of {int(A['coalition_games'].sum())} games; resource-mix splits "
          f"(supply | load/2 | load/2 and PV | battery | load on separate verified meters): max owner gain "
          f"{A['sybil_mix_max_gain'].max():.2e} USD/day, gain > 1e-6 in {int(A['sybil_mix_gain_games'].sum())} games ({_P(k_syb)}); K_merge same-class pairs "
          f"W1+W2, R1+R2, P1+P2, M1+M2 registered as one parcel (including an opted-out parcel merged into an enrolled one) and the W1+P1 common owner (one meter per class, payout = sum "
          f"of its meters): max owner gain {A['merge_max_gain'].max():.2e} USD/day over {int(A['merge_pairs_tested'].sum())} "
          f"pair-games, gain > 1e-6 in {int(A['merge_gain_games'].sum())} ({_P(k_mrg)}); K_withhold (operational, VCG "
          f"settlement) each parcel delivering a x verified availability, a in {list(WITHHOLD_GRID)}: max payout gain "
          f"{A['withhold_max_gain'].max():.2e}, max gain including private standalone use of the withheld capacity "
          f"{A['withhold_max_net_gain'].max():.2e} USD/day ({_P(k_wh)}); K_withhold_pair both same-class parcels at a in "
          f"{list(JOINT_GRID)} over {int(A['withhold_pairs_tested'].sum())} pair-games: max payout gain "
          f"{A['withhold_pair_max_gain'].max():.2e}, including private use {A['withhold_pair_max_net_gain'].max():.2e} USD/day "
          f"({_P(k_whp)}).")
    k_enc = A["enclave_violations"].sum() == 0
    k_wv = A["enclave_waiver_violations"].sum() == 0
    shares = A["core_parcel_share"]
    k_core = float(shares.min()) >= s1.CORE_SHARE_MIN
    ok["CLAIM-2"] = bool(k_enc and k_wv and k_core)
    cd = {k: np.array([v["core"][k] for v in tgt.values()]) for k in next(iter(tgt.values()))["core"]}
    rn = np.array([v["stress"]["SC_RENEWAL_DEFECTION"]["blocking_feeders_at_renewal"] for v in tgt.values()])
    l2 = (f"[CLAIM-2] {_P(ok['CLAIM-2'])}: target {target}, contracting units = all registered parcels, enrolled or opted out "
          f"(cross-class common owners keep one meter per class; opt-out dynamics with re-entry ended at a fixed point on all "
          f"but {int(A['dynamics_unconverged_feeders'].sum())} feeder-seeds, where a refused opted-out parcel still has a "
          f"positive shadow gain). K_enclave (enclave of every registered non-renter "
          f"parcel) profitable renter-free parcel enclaves {int(A['enclave_violations'].sum())} of "
          f"{int(A['enclave_games'].sum())} enclave games, max excess {A['enclave_max_excess'].max():.2e} USD/day ({_P(k_enc)}); "
          f"K_waiver renter-free enclaves receiving a positive renter credit (in-game or on-bill) "
          f"{int(A['enclave_waiver_violations'].sum())} of {int(A['enclave_games'].sum())} ({_P(k_wv)}); K_core payout in the "
          f"registered-parcel core (max sub-coalition excess <= 1e-6) in mean {shares.mean():.4f}, min over seeds "
          f"{shares.min():.4f} of feeder games over ALL registered parcels (opted-out parcels at their standalone value; "
          f"{int(A['opted_out_parcels'].sum())} opted-out parcel-seeds included; threshold {s1.CORE_SHARE_MIN} in every seed), "
          f"max parcel excess {A['core_parcel_max_excess'].max():.2e} USD/day ({_P(k_core)}). Diagnostics: blocking parcel sub-coalitions at the "
          f"month-13 renewal (annual_renewal_parcel_defection_share 1.0) {int(rn.sum())} over all seeds; ex-post core on the "
          f"SC_CENTRAL metered year-1 game (ex-ante fee shares) mean {cd['central_core_share'].mean():.4f}, min "
          f"{cd['central_core_share'].min():.4f}, max excess {cd['central_core_max_excess'].max():.2f} USD/day.")
    tr = float(lv["reserve_ruin_target"])
    sol = {arm: (t[arm]["median"]["reserve_insolvency_rate"], t[arm]["p90"]["reserve_insolvency_rate"]) for arm in SOLVENCY_ARMS}
    k_sol = all(m <= tr + 1e-12 and p <= tr + 1e-12 for m, p in sol.values())
    ci_c, ci_l = t["SC_CENTRAL"]["ci"], t["SC_CV_LOWER"]["ci"]
    k_j = ci_c.upper < 0 and ci_l.upper < 0
    ok["CLAIM-3"] = bool(k_sol and k_j)
    sol_txt = "; ".join(f"{a} median {m:.4f} p90 {p:.4f}" for a, (m, p) in sol.items())
    l3 = (f"[CLAIM-3] {_P(ok['CLAIM-3'])}: target {target}. K_solvent feeder liability-account insolvency rate (share of "
          f"coalition feeders holding batteries) vs reserve_ruin_target {tr}, median and p90 over seeds: {sol_txt} "
          f"(SC_LIABILITY_TAIL at liability_vendor_cluster_claim_correlation 1.0 from step 4) ({_P(k_sol)}); tau* median "
          f"{t['tau_star'][0]:.3f} x planned retained exposure at q = 1.0 (all {n_seeds} seeds feasible: "
          f"{t['tau_feasible'][2] >= 1}); J_paired 90% paired CI of J(policy) - J(status quo) over {n_seeds} seeds: central "
          f"[{ci_c.lower:.3f}, {ci_c.upper:.3f}], CV lower bound [{ci_l.lower:.3f}, {ci_l.upper:.3f}] USD/feeder-day ({_P(k_j)}).")
    return [l1, l2, l3], ok


def stress_lines(tgt) -> list[str]:
    out = []
    for st in STRESS + ("SC_XOL_UNLOADED",):
        rows = [v["stress"][st] for v in tgt.values()]
        dJ = {s: v["stress"][st]["J"] - v["stress"][st]["J_sq"] for s, v in tgt.items()}
        ci = paired_ci(dJ, level=s1.CI_LEVEL, method="empirical")
        med = lambda k: float(np.median([r[k] for r in rows]))  # noqa: E731
        mx = lambda k: float(np.max([r[k] for r in rows]))  # noqa: E731
        sm = lambda k: float(np.sum([r[k] for r in rows]))  # noqa: E731
        p90 = lambda k: float(np.quantile([r[k] for r in rows], 0.9))  # noqa: E731
        txt = (f"[STRESS {st}] (diagnostic) median J {med('J'):.2f}, 90% paired CI of J - J(status quo) [{ci.lower:.2f}, "
               f"{ci.upper:.2f}]; insolvency median {med('reserve_insolvency_rate'):.4f} (p90 {p90('reserve_insolvency_rate'):.4f}); "
               f"renter exclusion {med('renter_exclusion_share'):.4f}; net social surplus "
               f"{med('net_social_surplus_usd_per_feeder_day'):.2f} USD/feeder-day")
        if st == "SC_HOSTING_FLOOR":
            txt += (f"; delivered {med('delivered_kwh_per_feeder_day'):.1f} kWh/feeder-day, curtailed {med('curtailed_kwh_per_feeder_day'):.1f}, "
                    f"export {med('export_kwh_per_feeder_day'):.1f}, coalition gain {med('coalition_gain_usd_per_feeder_day'):.2f} USD/feeder-day")
        if st == "SC_GRID_CHARGING":
            txt += (f"; attempted grid-charged {med('grid_charged_kwh_per_feeder_day_attempted'):.1f} kWh/feeder-day; credit leakage "
                    f"un-metered {med('credit_leakage_unmetered_usd_per_feeder_day'):.2f} vs interval-matched with residual "
                    f"misattribution {med('credit_leakage_interval_matched_usd_per_feeder_day'):.2f} USD/feeder-day (J un-metered "
                    f"{med('J_unmetered'):.2f})")
        if st == "SC_METER_INFLATION":
            txt += (f"; on-bill credit leakage to non-tenant load unmitigated {med('credit_leakage_unmitigated_usd_per_feeder_day'):.3f}, "
                    f"with 30% sub-meters + prior-median household cap {med('credit_leakage_mitigated_usd_per_feeder_day'):.3f} USD/feeder-day; "
                    f"tenant under-credit {med('tenant_undercredit_usd_per_feeder_day'):.3f}; cap binding on "
                    f"{med('household_cap_binding_share'):.3f} of feeder-months")
        if st == "SC_PARCEL_MERGE":
            txt += (f"; same-class merged registrations max payout change {mx('same_class_merge_max_payout_change'):.2e} USD/day; "
                    f"W1+P1 common owners {sm('wp_common_owner_feeders'):.0f} feeder-seeds, behind-the-meter exits "
                    f"{sm('wp_btm_exits'):.0f}")
        if st in ("SC_JOINT_WITHHOLD", "SC_LOT_SOC_RESERVE"):
            txt += (f"; VCG damage Delta median {med('vcg_delta_max_usd_per_feeder_day'):.2f} USD/feeder-day; deviators' max payout "
                    f"change {mx('deviator_max_payout_change_usd_per_day'):.2e} (never positive), compliant members' max |change| "
                    f"{mx('compliant_max_abs_payout_change_usd_per_day'):.2e} USD/day; deviators' negative payouts beyond their escrow "
                    f"median {med('uncovered_shortfall_usd_per_feeder'):.2f} (max {mx('uncovered_shortfall_usd_per_feeder'):.2f}) USD/feeder")
        if st == "SC_RENEWAL_DEFECTION":
            txt += f"; blocking sub-coalitions at renewal {sm('blocking_feeders_at_renewal'):.0f} over all seeds, exits {sm('renewal_exits'):.0f}"
        if st == "SC_WINTER_EXIT":
            txt += (f"; compliant parcel-months paid below monthly standalone with D4 smoothing {sm('any_month_below_standalone_parcel_months_smoothed'):.0f} "
                    f"(winter {sm('winter_below_standalone_parcel_months_smoothed'):.0f}); without smoothing "
                    f"{med('winter_below_standalone_parcel_months_unsmoothed'):.0f} winter parcel-months per seed would exit (J "
                    f"{med('J_unsmoothed_exits'):.2f}, renter exclusion {med('renter_exclusion_unsmoothed_exits'):.4f}); smoothing "
                    f"account min balance {float(np.min([r['smoothing_min_balance_usd'] for r in rows])):.2f} USD; realized 24-month "
                    f"class-level IR (payments net of advances left at maturity vs standalone) violated in "
                    f"{sm('realized_ir_class_violations'):.0f} class-feeder games over all seeds (diagnostic; K_ir is defined on the "
                    f"planning game)")
        if st == "SC_XOL_UNLOADED":
            txt += f"; battery-host participation {med('battery_participation'):.3f} with city_xol_premium_loading 0 (sensitivity, not a policy)"
        out.append(txt + ".")
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)
    spec_path = s1.iter_dir(ITER) / "02_mechanism_spec.yaml"
    spec = yaml.safe_load(spec_path.read_text())
    seeds = spec["sweep_grid"]["seeds"][:args.seeds] if args.seeds else spec["sweep_grid"]["seeds"]
    grid = lever_grid(spec)
    t0 = time.perf_counter()
    with Pool(args.workers, initializer=_init, initargs=(ITER,)) as pool:
        per_seed = pool.map(_run_seed, [(sd, grid, s1.LAMBDA_DESIGN) for sd in seeds], chunksize=1)
        t1 = time.perf_counter()
        print(f"sweep {t1 - t0:.1f}s", flush=True)
        table = summarize(grid, per_seed)
        front, n_feas, ties = select(table, grid)
        target, tlv = front[0]["pid"], front[0]["levers"]
        tgt = dict(pool.map(_run_target, [(sd, tlv, s1.LAMBDA_DESIGN) for sd in seeds], chunksize=1))
    elapsed = time.perf_counter() - t0
    claim_lines, ok = claims_text(target, table, tgt, len(seeds), tlv)
    frontier_out = []
    for it in front:
        t = table[it["pid"]]
        med, p90 = t["SC_CENTRAL"]["median"], t["SC_CENTRAL"]["p90"]
        metrics = {k: med[k] for k in OBJECTIVES}
        for k in ("waiver_cost_usd_per_feeder_day", "renter_onbill_credit_usd_per_feeder_day", "peak_credit_transfer_usd_per_feeder_day",
                  "xol_premium_usd_per_feeder_day", "meter_capex_usd_per_feeder_day", "capital_carrying_cost_usd_per_feeder_day",
                  "insolvency_social_cost_usd_per_feeder_day", "public_ratepayer_transfer_usd_per_feeder_day",
                  "renter_credited_kwh_per_feeder_day", "tenant_onbill_savings_usd_per_household_month", "battery_feeder_count"):
            metrics[k] = med[k]
        metrics.update({
            "J_minus_status_quo_ci90_upper": t["SC_CENTRAL"]["ci"].upper,
            "J_minus_status_quo_ci90_lower": t["SC_CENTRAL"]["ci"].lower,
            "J_cv_lower": t["SC_CV_LOWER"]["median"]["J"],
            "J_cv_lower_minus_status_quo_ci90_upper": t["SC_CV_LOWER"]["ci"].upper,
            **{f"reserve_insolvency_rate_p90_{a[3:].lower()}": t[a]["p90"]["reserve_insolvency_rate"] for a in SOLVENCY_ARMS},
            "J_shadow_near_zero": t["SC_SHADOW_NEAR_ZERO"]["median"]["J"],
            "tau_star": t["tau_star"][0], "participation_share": t["participation_share"][0],
            "battery_host_participation": t["participation_class_2"][0],
            "coalition_feeder_share": t["coalition_feeder_share"][0],
            "xol_premium_quote_usd_per_feeder_day": t["xol_premium_quote_usd_per_feeder_day"][0],
            "liquidity_exits": t["liquidity_exits"][0],
        })
        frontier_out.append({"policy_id": it["pid"], "levers": it["levers"], "metrics": metrics,
                             "metrics_p90": {k: p90[k] for k in OBJECTIVES}, "scenario": "SC_CENTRAL"})
    best_zero = min(grid, key=lambda lv: table[policy_id(lv)]["SC_SHADOW_NEAR_ZERO"]["median"]["J"])
    sel = "; ".join(f"{policy_id(lv)}: J {table[policy_id(lv)]['SC_CENTRAL']['median']['J']:.1f}, worst p90 insolvency "
                    f"{max(table[policy_id(lv)][a]['p90']['reserve_insolvency_rate'] for a in SOLVENCY_ARMS):.3f}, battery hosts "
                    f"{table[policy_id(lv)]['participation_class_2'][0]:.2f}" for lv in grid)
    tc = table[target]["SC_CENTRAL"]["median"]
    anomalies = [
        "[CODE] all code invariants held in every run: LP3 strong duality (analytic dual objective = greedy primal to 1e-9 "
        "relative) in every month and path; payout efficiency |sum x - v(N)| <= 1e-6 asserted per plan; v(empty) = 0; energy "
        "balance per coalition-month; opt-out / re-entry and liquidity-adjusted opt-out dynamics terminated in bounded rounds (not "
        "always at a fixed point: see CLAIM-2); tau* by interior-midpoint bisection; "
        "settlement, VCG and smoothing recursions closed-form; lever values inside world-state bounds.",
        f"[RUN] {len(seeds)} seeds x {len(grid)} policies x 6 arms (SC_CENTRAL, SC_CV_LOWER, SC_CV_OBSTRUCTION, SC_LIABILITY_TAIL, "
        f"SC_CREDIT_SUSPENSION, SC_SHADOW_NEAR_ZERO) + status quo, tau* on {K_CAL} calibration paths x {T} months per (policy, "
        f"seed), then the target in {len(STRESS) + 1} stress arms and the claim audits; 121 feeders, {T} monthly steps; sweep "
        f"{t1 - t0:.1f} s, wall time {elapsed:.1f} s on {args.workers} workers.",
        f"[SHADOW COST] objective_peak_feeder_overload_and_renter_exclusion_shadow_cost_usd = {s1.LAMBDA_DESIGN} USD/kWh >= "
        f"residential evening price upper bound 0.16 (assert PASS). With it at {s1.LAMBDA_NEAR_ZERO}, the best-J policy would be "
        f"{policy_id(best_zero)} instead of {target}.",
        f"[SELECTION] D10: {n_feas} of {len(grid)} policies keep median and p90 insolvency <= reserve_ruin_target in every "
        f"solvency arm; target = minimum median J among them ({len(ties)} frontier policies tie on the paired 90% CI; the lowest "
        f"public + ratepayer transfer wins). By policy: {sel}.",
        f"[DESIGN] target central medians: battery hosts enrolled {table[target]['participation_class_2'][0]:.3f} of registered lots "
        f"(XoL premium {table[target]['xol_premium_quote_usd_per_feeder_day'][0]:.2f} USD/feeder-day on the registered battery set, charged per enrolled battery kWh), "
        f"liquidity exits {table[target]['liquidity_exits'][0]:.0f}; renter credit on-bill {tc['renter_onbill_credit_usd_per_feeder_day']:.2f} "
        f"USD/feeder-day = {tc['tenant_onbill_savings_usd_per_household_month']:.3f} USD per household-month, credited "
        f"{tc['renter_credited_kwh_per_feeder_day']:.1f} kWh/feeder-day of which dispatch-incremental "
        f"{tc['renter_dispatch_incremental_kwh_per_feeder_day']:.1f}; peak credit vs the fixed no-tariff baseline "
        f"{tc['peak_credit_transfer_usd_per_feeder_day']:.2f} USD/feeder-day; meter capex {tc['meter_capex_usd_per_feeder_day']:.2f}, "
        f"capital carrying cost {tc['capital_carrying_cost_usd_per_feeder_day']:.2f}, XoL premium {tc['xol_premium_usd_per_feeder_day']:.2f} "
        f"USD/feeder-day in J; bond refund at maturity {tc['bond_refund_usd_per_feeder']:.0f} USD/feeder.",
        *stress_lines(tgt),
        *claim_lines,
    ]
    results = {
        "run_id": f"iter_{ITER}", "invariants_passed": True,
        "convergence_step_median": float(table[target]["rounds"][0]),
        "pareto_frontier": frontier_out, "anomalies": anomalies,
        "spec_sha256": s1.sha256(spec_path), "seeds_run": list(seeds),
        "n_runs": len(seeds) * len(grid) * 6 + len(seeds) * (len(STRESS) + 1),
        "code_ref": f"domains/{s1.DOMAIN}/pipelines/sim/sim_iter_{ITER}.py",
    }
    if not args.no_write:
        (s1.iter_dir(ITER) / "03_sim_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"target {target}; claims {ok}; {elapsed:.1f}s")
    for a in anomalies:
        print(a[:1500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
