"""iter_004 characteristic function and Owen / Aumann-Shapley dual-price parcel allocation.

Additive helper for sim_iter_004.py (urban_idle_asset_sharing). It does not change coalition_game.py, so the
iter_001 - iter_003 games and outputs are untouched.

Game (per feeder, per month, USD per day). Resources of parcel i: r_i = (g_i, lD_i, b_i, lEM_i, lER_i) = daytime
generation, daytime load, battery kWh, renter (M) evening load and other evening load. For a coalition S with at
least two enrolled (present) parcels:

    v(S) = LP3(r_S; u_net) + sum_{i in S} a_i - F - pi * 1[B_S > 0]

  LP3 is the linear program max u1 s + uM cM + uR cR + uo x  s.t.  s + cM + cR + x <= G,  s <= LD,  cM + cR <= B,
  cM <= LEM / eta,  cR <= LER / eta  (x export, curtailed when uo = 0), at the coalition's net per-kWh use values:
      u1 = p_day - wheel,  uR = eta (p_eve + c_eve - wheel) - prem,  uM = uR + eta rc_in,  uo = max(p_exp - c_rev, 0)
  with c_eve = min(w_pk lam kappa, cap), c_rev = min(w_pk lam rho, cap) the capped peak-coincidence credit rates and
  rc_in the in-game share of the renter credit. The additive term a_i = wheel indiv_i - c_eve served0_i + c_rev
  export0_i refunds wheeling on what i would have used alone and measures the peak credit against the fixed
  no-tariff standalone baseline (served0_i, export0_i = i's standalone no-tariff flows). F is the flat platform fee and
  pi the priced excess-of-loss (and installer first-loss warranty) premium of a coalition holding batteries.
  For a single present parcel, v({i}) = its standalone gross no-tariff value (no wheeling, no fee, no tariff).

Allocation (Owen 1975; Aumann-Shapley value of the homogeneous LP part): per month, an optimal dual y of LP3 at the
grand coalition's pooled resources prices every resource; parcel i gets
    x_i = y . r_i + a_i - phi_i F - psi_i pi
  phi_i = parcel i's share of the positive annual dual-priced gain over standalone (fee shares, sum 1), psi_i = its
  share of active battery kWh (the premium is borne by battery hosts). By weak LP duality y . r_S >= LP3(r_S) for
  every S, and phi(S) F + psi(S) pi <= F + pi 1[B_S > 0], so x(S) >= v(S) for every sub-coalition: the payout is in
  the registered-parcel core whenever the grand coalition covers its fee. x is linear in each parcel's resources, so
  splitting or merging same-class parcels (proportional resource vectors) leaves the owner's total unchanged.

The dual is analytic: LP3's dual objective is convex piecewise linear in y_G with breakpoints at the use values, and
for fixed y_G the storage duals are optimal at y_B in {0, dR, dM}; the minimum over those 12 candidates equals the
primal value (strong duality, asserted to 1e-9 relative), so kink rounding is at machine precision (no finite
differences).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from domains.urban_idle_asset_sharing.pipelines.sim import coalition_game as cg  # noqa: E402

DUALITY_RTOL = 1e-9


@dataclass
class Prices:
    """Per-kWh use values, broadcast to the batch shape (..., months, F) without the parcel axis."""

    eta: float
    wheel: np.ndarray
    u1: np.ndarray       # coalition net values (tariff relative to the fixed baseline)
    uM: np.ndarray
    uR: np.ndarray
    uo: np.ndarray
    u1g: np.ndarray      # standalone gross, no tariff
    usg: np.ndarray
    uog: np.ndarray
    c_eve: np.ndarray
    c_rev: np.ndarray
    rc_in: float
    bcf: float = 1.0     # share of the fixed standalone baseline netted from the peak credit (lever)


def make_prices(fd: cg.Feeder, rc_in: float, cap_rate, bcf: float = 1.0) -> Prices:
    """cap_rate: avoided-upgrade cost per kWh of peak relief (broadcastable); np.inf for an uncapped credit."""
    f = lambda a: np.asarray(a, dtype=float)  # noqa: E731
    shp = np.broadcast_shapes(np.shape(fd.p_day), np.shape(fd.kappa), np.shape(fd.rho), np.shape(fd.peak_kw))
    b = lambda a: np.broadcast_to(f(a), shp).astype(float)  # noqa: E731
    c_eve = np.minimum(fd.w_pk * fd.lam * b(fd.kappa), cap_rate)
    c_rev = np.minimum(fd.w_pk * fd.lam * b(fd.rho), cap_rate)
    w = b(fd.wheel)
    u1 = b(fd.p_day) - w
    uR = fd.eta * (b(fd.p_eve) + c_eve - w) - b(fd.prem)
    uM = uR + fd.eta * rc_in
    uo = np.maximum(b(fd.p_exp) - c_rev, 0.0)
    return Prices(fd.eta, w, u1, uM, uR, uo, b(fd.p_day), fd.eta * b(fd.p_eve) - b(fd.prem), b(fd.p_exp),
                  c_eve, c_rev, float(rc_in), float(bcf))


def resources(pl: cg.Players):
    """(g, lD, b, lEM, lER) arrays (..., n)."""
    is_m = (pl.cls == cg.CLS_M).astype(float)
    return pl.g, pl.lD, pl.b, pl.lE * is_m, pl.lE * (1.0 - is_m)


def lp3_flows(G, B, LD, LEM, LER, eta, u1, uM, uR, uo):
    self_, chM, chR, export = cg._core3(G, B, LD, LEM, LER, eta, u1, uM, uR, uo)
    return self_, chM, chR, export


def lp3_value(G, B, LD, LEM, LER, eta, u1, uM, uR, uo):
    s, cm, cr, x = lp3_flows(G, B, LD, LEM, LER, eta, u1, uM, uR, uo)
    return u1 * s + uM * cm + uR * cr + uo * x


def lp3_dual(G, B, LD, LEM, LER, eta, u1, uM, uR, uo):
    """Analytic optimal dual (yG, yLD, yB, yM, yR) of LP3 and its objective (strong duality asserted)."""
    if np.any(uM < uR - 1e-15):
        raise AssertionError("uM >= uR required (renter credit is non-negative)")
    capM, capR = LEM / eta, LER / eta
    best = None
    for yG in (uo, np.maximum(u1, uo), np.maximum(uM, uo), np.maximum(uR, uo)):
        yLD = np.maximum(0.0, u1 - yG)
        dM = np.maximum(0.0, uM - yG)
        dR = np.maximum(0.0, uR - yG)
        for t in (np.zeros_like(dM), dR, dM):
            yB, yM, yR = t, dM - t, np.maximum(0.0, dR - t)
            obj = G * yG + LD * yLD + B * yB + capM * yM + capR * yR
            cand = (obj, yG, yLD, yB, yM, yR)
            if best is None:
                best = [np.array(c, dtype=float, copy=True) for c in np.broadcast_arrays(*cand)]
            else:
                pick = obj < best[0]
                best = [np.where(pick, c, b_) for c, b_ in zip(np.broadcast_arrays(*cand), best)]
    obj, yG, yLD, yB, yM, yR = best
    primal = lp3_value(G, B, LD, LEM, LER, eta, u1, uM, uR, uo)
    gap = np.abs(obj - primal)
    if np.any(gap > DUALITY_RTOL * (1.0 + np.abs(primal))):
        raise AssertionError(f"LP3 strong duality violated (max gap {gap.max():.3e})")
    return (yG, yLD, yB, yM, yR), obj


@dataclass
class Standalone:
    v: np.ndarray        # (..., n) standalone gross no-tariff value per day
    self_: np.ndarray
    served: np.ndarray
    served_m: np.ndarray
    export: np.ndarray
    ch: np.ndarray
    energy: np.ndarray   # = v (no fee, no tariff, no credit)


def standalone(pl: cg.Players, pr: Prices) -> Standalone:
    g, lD, b, lem, ler = resources(pl)
    e = lambda a: np.expand_dims(a, -1)  # noqa: E731
    s, cm, cr, x = lp3_flows(g, b, lD, lem, ler, pr.eta, e(pr.u1g), e(pr.usg), e(pr.usg), e(pr.uog))
    v = e(pr.u1g) * s + e(pr.usg) * (cm + cr) + e(pr.uog) * x
    return Standalone(v, s, pr.eta * (cm + cr), pr.eta * cm, x, cm + cr, v)


def additive(pl: cg.Players, pr: Prices, sa: Standalone) -> np.ndarray:
    """a_i (..., n): wheeling refund on standalone use minus the fixed-baseline peak credit term."""
    e = lambda a: np.expand_dims(a, -1)  # noqa: E731
    return e(pr.wheel) * (sa.self_ + sa.served) + pr.bcf * (-e(pr.c_eve) * sa.served + e(pr.c_rev) * sa.export)


def coalition_parts(pl: cg.Players, pr: Prices, masks: np.ndarray, fee, pi, sa: Standalone | None = None):
    """Value components for every coalition in masks (K, n); arrays (..., K). fee, pi broadcast to (..., F)."""
    sa = standalone(pl, pr) if sa is None else sa
    a = additive(pl, pr, sa)
    mT = masks.T
    S = lambda x: x @ mT  # noqa: E731
    g, lD, b, lem, ler = resources(pl)
    G, LD, B, LEM, LER = S(g), S(lD), S(b), S(lem), S(ler)
    e = lambda x: np.expand_dims(np.asarray(x, dtype=float), -1)  # noqa: E731
    s, cm, cr, x = lp3_flows(G, B, LD, LEM, LER, pr.eta, e(pr.u1), e(pr.uM), e(pr.uR), e(pr.uo))
    lp = e(pr.u1) * s + e(pr.uM) * cm + e(pr.uR) * cr + e(pr.uo) * x
    n_present = S(pl.present.astype(float))
    coal = n_present >= 2 - 1e-9
    has_b = B > 1e-12
    v_coal = lp + S(a) - e(fee) - e(pi) * has_b
    v_single = S(sa.v)               # a single present parcel (others absent) is standalone
    v = np.where(coal, v_coal, v_single)
    served = pr.eta * (cm + cr)
    out = {
        "v": v, "coal": coal,
        "self": np.where(coal, s, S(sa.self_)), "served": np.where(coal, served, S(sa.served)),
        "served_m": np.where(coal, pr.eta * cm, S(sa.served_m)), "export": np.where(coal, x, S(sa.export)),
        "ch": np.where(coal, cm + cr, S(sa.ch)),
    }
    return out


def values(pl: cg.Players, pr: Prices, masks: np.ndarray, fee, pi) -> np.ndarray:
    return coalition_parts(pl, pr, masks, fee, pi)["v"]


def dual_base(pl: cg.Players, pr: Prices, active: np.ndarray):
    """Monthly dual-priced value y . r_i + a_i for the active parcels (..., n), the LP3 dual objective (...,) and the
    duals. Inactive parcels hold zero resources."""
    act = pl.masked(active)
    g, lD, b, lem, ler = resources(act)
    tot = [x.sum(-1) for x in (g, b, lD, lem, ler)]
    (yG, yLD, yB, yM, yR), obj = lp3_dual(*tot, pr.eta, pr.u1, pr.uM, pr.uR, pr.uo)
    e = lambda x: np.expand_dims(x, -1)  # noqa: E731
    lp_i = e(yG) * g + e(yLD) * lD + e(yB) * b + e(yM) * lem / pr.eta + e(yR) * ler / pr.eta
    sa = standalone(act, pr)
    a = additive(act, pr, sa)
    return lp_i + a, obj, (yG, yLD, yB, yM, yR), sa


def owen_payouts(pl: cg.Players, pr: Prices, active: np.ndarray, fee, pi):
    """Owen dual-price parcel payouts.

    pl arrays (M, F, n) (M months), active (F, n). fee, pi (F,) USD/day (pi applies when active batteries exist).
    Returns dict with monthly payouts x_t (M, F, n), annual-average x (F, n), fee shares phi, premium shares psi,
    standalone values sa (F, n, annual) and monthly sa_t, coalition flag (F,)."""
    base_t, obj_t, duals, sa_obj = dual_base(pl, pr, active[None])
    sa_full = standalone(pl, pr)                            # standalone of every parcel (active or not)
    sa_t = sa_full.v
    pres = active & pl.present.any(0)                       # an enrolled parcel with no resources is a dummy
    n_act = pres.sum(-1)
    coal = n_act >= 2
    gain = (base_t - sa_t).mean(0) * active                 # annual dual-priced gain over standalone (F, n)
    gp = np.maximum(gain, 0.0)
    tot = gp.sum(-1, keepdims=True)
    na = np.maximum(n_act, 1)[:, None]
    phi = np.where(tot > 0, gp / np.where(tot > 0, tot, 1.0), pres / na) * active
    bkwh = (pl.b.mean(0) * active)
    tb = bkwh.sum(-1, keepdims=True)
    psi = np.where(tb > 0, bkwh / np.where(tb > 0, tb, 1.0), 0.0)
    has_b = tb[:, 0] > 1e-12
    charge = phi * np.asarray(fee, dtype=float)[:, None] + psi * (np.asarray(pi, dtype=float) * has_b)[:, None]
    x_t = np.where(coal[None, :, None], base_t - charge[None], sa_t) * active[None]
    return {"x_t": x_t, "x": x_t.mean(0), "phi": phi, "psi": psi, "sa_t": sa_t * active[None],
            "sa": (sa_t * active[None]).mean(0), "coal": coal, "base_t": base_t * active[None], "gain": gain,
            "lp_obj_t": obj_t, "duals": duals}


__all__ = ["Prices", "Standalone", "additive", "coalition_parts", "dual_base", "lp3_dual", "lp3_value",
           "make_prices", "owen_payouts", "resources", "standalone", "values"]


def opt_out_equilibrium(pl: cg.Players, pr: Prices, fee, pi, active0: np.ndarray | None = None, max_rounds: int = 32):
    """Myopic opt-out: while some active parcel is paid below its standalone value, the parcel paid below standalone
    with the smallest dual-priced gain exits (one per feeder per round; among those who want out, it adds least).
    Returns (owen payout dict, active (F, n), rounds (F,))."""
    active = pl.present.any(0) if active0 is None else active0.copy()
    rounds = np.zeros(active.shape[0], dtype=int)
    for _ in range(max_rounds):
        o = owen_payouts(pl, pr, active, fee, pi)
        below = active & (o["x"] < o["sa"] - 1e-9)
        bad = below.any(-1)
        if not bad.any():
            return o, active, rounds
        key = np.where(below, o["gain"], np.inf)
        j = key.argmin(-1)
        drop = np.zeros_like(active)
        drop[np.arange(active.shape[0]), j] = True
        active = active & ~(drop & bad[:, None])
        rounds += bad
    raise RuntimeError("opt-out best response did not converge")
