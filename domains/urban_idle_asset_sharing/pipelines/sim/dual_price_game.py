"""iter_004 characteristic function and Owen / Aumann-Shapley dual-price parcel allocation.

Additive helper for sim_iter_004.py (urban_idle_asset_sharing). It does not change coalition_game.py, so the
iter_001 - iter_003 games and outputs are untouched.

Game (per feeder, per month, USD per day). Resources of parcel i: r_i = (g_i, lD_i, b_i, lEM_i, lER_i) = daytime
generation, daytime load, battery kWh, renter (M) evening load and other evening load. For a coalition S with at
least two enrolled (present) parcels:

    v(S) = LP3(r_S; u_net) + sum_{i in S} (a_i - rho b_i) - F

  LP3 is the linear program max u1 s + uM cM + uR cR + uo x  s.t.  s + cM + cR + x <= G,  s <= LD,  cM + cR <= B,
  cM <= LEM / eta,  cR <= LER / eta  (x export, curtailed when uo = 0), at the coalition's net per-kWh use values:
      u1 = p_day - wheel,  uR = eta (p_eve + c_eve - wheel) - prem,  uM = uR + eta rc_in,  uo = max(p_exp - c_rev, 0)
  with c_eve = min(w_pk lam kappa, cap), c_rev = min(w_pk lam rho, cap) the capped peak-coincidence credit rates and
  rc_in the in-game share of the renter credit. The additive term a_i = wheel indiv_i - c_eve served0_i + c_rev
  export0_i refunds wheeling on what i would have used alone and measures the peak credit against the fixed
  no-tariff standalone baseline (served0_i, export0_i = i's standalone no-tariff flows). F is the flat platform fee and
  rho the excess-of-loss premium rate per enrolled battery kWh-day (an additive, risk-rated charge, so the game stays a
  linear-production game plus additive terms; a lump-sum premium per battery feeder cannot be priced by duals and
  made battery exits inefficient in the first iter_004 run).
  For a single present parcel, v({i}) = its standalone gross no-tariff value (no wheeling, no fee, no tariff).

Allocation (Owen 1975; Aumann-Shapley value of the homogeneous LP part): per month, an optimal dual y of LP3 at the
grand coalition's pooled resources prices every resource; parcel i gets
    x_i = y . r_i + a_i - rho b_i - phi_i F
  phi_i = parcel i's share of the positive annual dual-priced gain over standalone (fee shares, sum 1). Opted-out parcels
  are paid v({i}). By weak LP duality y . r_S >= LP3(r_S) for EVERY S (dual feasibility does not depend on resources),
  and phi(S) F <= F, so x(S) >= v(S) for every coalition of registered parcels, opted-out ones included, provided every
  opted-out parcel j satisfies y . r_j + a_j - rho b_j <= v({j}) at the final duals (the re-entry condition the
  opt-out equilibrium enforces) and the grand coalition covers its fee. x is linear in each parcel's resources, so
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


def coalition_parts(pl: cg.Players, pr: Prices, masks: np.ndarray, fee, rho, sa: Standalone | None = None):
    """Value components for every coalition in masks (K, n); arrays (..., K). fee (USD/day) and rho (premium USD per
    battery kWh-day) broadcast to (..., F)."""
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
    v_coal = lp + S(a) - e(fee) - e(rho) * B
    del has_b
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


def values(pl: cg.Players, pr: Prices, masks: np.ndarray, fee, rho) -> np.ndarray:
    return coalition_parts(pl, pr, masks, fee, rho)["v"]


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


def owen_payouts(pl: cg.Players, pr: Prices, active: np.ndarray, fee, rho):
    """Owen dual-price parcel payouts.

    pl arrays (M, F, n) (M months), active (F, n). fee (F,) USD/day, rho (F,) premium USD per battery kWh-day.
    Returns dict with monthly payouts x_t (M, F, n), annual-average x (F, n), fee shares phi, standalone values sa
    (F, n, annual) and monthly sa_t, coalition flag (F,), and shadow_gain (F, n): every registered parcel's annual
    dual-priced value net of premium minus standalone at the current duals (re-entry test for opted-out parcels)."""
    base_t, obj_t, duals, sa_obj = dual_base(pl, pr, active[None])
    sa_full = standalone(pl, pr)                            # standalone of every parcel (active or not)
    sa_t = sa_full.v
    present = pl.present.any(0)
    pres = active & present                                 # an enrolled parcel with no resources is a dummy
    n_act = pres.sum(-1)
    coal = n_act >= 2
    rho_ = np.asarray(rho, dtype=float)[None, :, None]
    prem_t = rho_ * pl.b
    gain = (base_t - prem_t - sa_t).mean(0) * active        # annual dual-priced gain over standalone (F, n)
    gp = np.maximum(gain, 0.0)
    tot = gp.sum(-1, keepdims=True)
    na = np.maximum(n_act, 1)[:, None]
    phi = np.where(tot > 0, gp / np.where(tot > 0, tot, 1.0), pres / na) * active
    charge = phi * np.asarray(fee, dtype=float)[:, None]
    x_t = np.where(coal[None, :, None], base_t - prem_t - charge[None], sa_t) * active[None]
    # shadow value of every registered parcel at the current duals (inactive parcels were masked out of base_t)
    yG, yLD, yB, yM, yR = (np.expand_dims(y, -1) for y in duals)
    g, lD, b, lem, ler = resources(pl)
    lp_all = yG * g + yLD * lD + yB * b + yM * lem / pr.eta + yR * ler / pr.eta
    shadow = (lp_all + additive(pl, pr, sa_full) - prem_t - sa_t).mean(0) * present
    return {"x_t": x_t, "x": x_t.mean(0), "phi": phi, "psi": phi, "sa_t": sa_t * active[None],
            "sa": (sa_t * active[None]).mean(0), "coal": coal, "base_t": base_t * active[None], "gain": gain,
            "lp_obj_t": obj_t, "duals": duals, "shadow_gain": shadow, "sa_all": sa_t.mean(0)}


def opt_out_equilibrium(pl: cg.Players, pr: Prices, fee, rho, active0: np.ndarray | None = None, max_rounds: int = 64,
                        locked_out: np.ndarray | None = None):
    """Myopic opt-out with re-entry. Each round, per feeder: if some active parcel is paid below standalone, the one with
    the smallest dual-priced gain among those exits; otherwise the opted-out registered parcel (not locked out) with the
    largest positive shadow gain at the current duals tries to re-enter, and the entry stands only if afterwards every
    member, the entrant included, is paid at least its standalone value (no cycling); a refused entrant is not offered
    again. Returns (owen payout dict, active (F, n), rounds (F,), fixed point (F,)): fixed point is False where an
    opted-out parcel still has a positive shadow gain (the full-registration core can then fail there)."""
    present = pl.present.any(0)
    active = present.copy() if active0 is None else active0.copy()
    tried = np.zeros_like(active) if locked_out is None else locked_out.copy()
    rounds = np.zeros(active.shape[0], dtype=int)
    F = active.shape[0]
    rows = np.arange(F)
    o = owen_payouts(pl, pr, active, fee, rho)
    for _ in range(max_rounds):
        below = active & (o["x"] < o["sa"] - 1e-9)
        bad = below.any(-1)
        if bad.any():
            j = np.where(below, o["gain"], np.inf).argmin(-1)
            active = active.copy()
            active[rows[bad], j[bad]] = False
            rounds += bad
            o = owen_payouts(pl, pr, active, fee, rho)
            continue
        cand = present & ~active & ~tried & (o["shadow_gain"] > 1e-9)
        re = cand.any(-1)
        if not re.any():
            break
        k = np.where(cand, o["shadow_gain"], -np.inf).argmax(-1)
        trial = active.copy()
        trial[rows[re], k[re]] = True
        ot = owen_payouts(pl, pr, trial, fee, rho)
        ok = re & ~(trial & (ot["x"] < ot["sa"] - 1e-9)).any(-1)
        tried[rows[re], k[re]] = True
        if ok.any():
            active = np.where(ok[:, None], trial, active)
            rounds += ok
            o = owen_payouts(pl, pr, active, fee, rho)
    else:
        raise RuntimeError("opt-out / re-entry dynamics did not settle")
    fixed = ~(present & ~active & (o["shadow_gain"] > 1e-9)).any(-1)
    return o, active, rounds, fixed


__all__ = ["Prices", "Standalone", "additive", "coalition_parts", "dual_base", "lp3_dual", "lp3_value",
           "make_prices", "owen_payouts", "resources", "standalone", "values"]
