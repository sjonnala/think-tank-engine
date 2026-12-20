"""Feeder-hex cooperative coalition game for urban_idle_asset_sharing (shared by sim_iter_001 / sim_iter_002).

Closed-form characteristic function (per feeder, per day; all energies kWh, money USD). For a coalition
S of players with daytime generation g, battery capacity b, daytime load lD and evening load lE:

    G = sum g, B = sum b, LD = sum lD, LE = sum lE, LE_M = sum lE over renter multi-family (M) players
    LP-greedy: G goes to self-consumption (cap LD, value p_day), store-and-serve (cap min(B, LE/eta), value
    eta * (p_eve + w_pk * lam * kappa) - prem) and export (value p_exp - w_pk * lam * rho; curtailed if <= 0),
    best value first; served = eta * ch
    served_M = served * LE_M / LE           (rule mf_priority = False, pro rata)
             = min(served, LE_M)            (rule mf_priority = True, renter-first covenant)
    export = sur - ch
    energy(S)  = p_day * self + p_eve * served + p_exp * export
    coal(S)    = 1[# enrolled members >= 2]
    fees(S)    = coal * admin * n_fee(S)                  n_fee = enrolled members (fee_mode member)
                                                             or classes present (fee_mode class)
               + coal * wheel * (self + served - sum_i (self_i + served_i))   (allocation at net prices)
               + prem * ch                               (premium on utilized storage kWh)
    waiver(S)  = coal * 1[served_M / LE_M_feeder >= floor] * (rate * #qualifying parcels   waiver_mode parcel
                                                               | rate * verified kW)         waiver_mode kw
    credit(S)  = w_pk * lam * (kappa * served - rho * export)   (linear peak-coincidence tariff; kappa, rho per feeder)
    v(S)       = energy - fees + waiver + credit,  v(empty) = 0

ShapleyAllocator implements engine.mechanisms.ShapleyAllocation: exact enumeration for n <= exact_max,
permutation sampling (seeded) above it. Both keep efficiency exactly (every permutation's marginals sum to
v(N) - v(empty)) and give a dummy player exactly 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import combinations
from typing import Callable, FrozenSet, Mapping, Sequence

import numpy as np

from engine.mechanisms import ShapleyAllocation
from engine.solvers import bisect

CLS_W, CLS_R, CLS_P, CLS_M = 0, 1, 2, 3
CLASS_NAMES = ("commercial_roof", "retail_cold_storage", "lot_battery_host", "renter_multifamily")
DAYS_PER_MONTH = 365.0 / 12.0
MONTHS = 12
# Seattle seasonal shapes (normalized to mean 1). PV: winter trough; evening residential load: winter peak.
PV_SEASON = np.array([0.30, 0.50, 0.85, 1.15, 1.45, 1.55, 1.70, 1.50, 1.15, 0.70, 0.35, 0.25])
PV_SEASON = PV_SEASON / PV_SEASON.mean()
EVE_SEASON = np.array([1.25, 1.20, 1.10, 1.00, 0.90, 0.85, 0.85, 0.85, 0.90, 1.00, 1.15, 1.25])
EVE_SEASON = EVE_SEASON / EVE_SEASON.mean()
TOL = 1e-9
FLAT_FEE_MEMBER_EQUIV = 4.0  # flat coalition fee = 4 member fees (iter_002 fee_mode flat)


# --------------------------------------------------------------------------- Shapley (generic)
class ShapleyAllocator:
    """Shapley values of a characteristic function. Satisfies engine.mechanisms.ShapleyAllocation."""

    def __init__(self, exact_max: int = 12, n_permutations: int = 2000, seed: int = 0) -> None:
        self.exact_max = exact_max
        self.n_permutations = n_permutations
        self.seed = seed

    def allocate(self, players: Sequence[str], value: Callable[[FrozenSet[str]], float]) -> Mapping[str, float]:
        players = list(players)
        n = len(players)
        if len(set(players)) != n:
            raise ValueError("players must be unique")
        if n == 0:
            return {}
        if n <= self.exact_max:
            cache: dict[FrozenSet[str], float] = {}

            def v(s: FrozenSet[str]) -> float:
                if s not in cache:
                    cache[s] = 0.0 if not s else float(value(s))
                return cache[s]

            phi = {}
            fact = [math.factorial(k) for k in range(n + 1)]
            for i, p in enumerate(players):
                others = players[:i] + players[i + 1:]
                total = 0.0
                for k in range(n):
                    w = fact[k] * fact[n - k - 1] / fact[n]
                    for comb in combinations(others, k):
                        s = frozenset(comb)
                        total += w * (v(s | {p}) - v(s))
                phi[p] = total
            return phi
        rng = np.random.default_rng(self.seed)
        acc = dict.fromkeys(players, 0.0)
        v_empty = 0.0
        for _ in range(self.n_permutations):
            order = rng.permutation(n)
            prev, s = v_empty, frozenset()
            for j in order:
                s = s | {players[j]}
                cur = float(value(s))
                acc[players[j]] += cur - prev
                prev = cur
        return {p: acc[p] / self.n_permutations for p in players}


assert isinstance(ShapleyAllocator(), ShapleyAllocation)


# --------------------------------------------------------------------------- vectorized exact Shapley
@lru_cache(maxsize=None)
def subset_masks(n: int) -> np.ndarray:
    """(2^n, n) 0/1 matrix; row k is the subset with bitmask k."""
    k = np.arange(2 ** n)
    return ((k[:, None] >> np.arange(n)) & 1).astype(float)


@lru_cache(maxsize=None)
def _shapley_tables(n: int):
    k = np.arange(2 ** n)
    size = subset_masks(n).sum(axis=1).astype(int)
    fact = np.array([math.factorial(j) for j in range(n + 1)], dtype=float)
    out = []
    for i in range(n):
        wo = k[((k >> i) & 1) == 0]
        wi = wo | (1 << i)
        w = fact[size[wo]] * fact[n - size[wo] - 1] / fact[n]
        out.append((wo, wi, w))
    return out


def shapley_from_values(v: np.ndarray) -> np.ndarray:
    """v: (..., 2^n) subset values (v[..., 0] = v(empty) = 0). Returns (..., n) exact Shapley values."""
    n = int(round(math.log2(v.shape[-1])))
    tabs = _shapley_tables(n)
    return np.stack([((v[..., wi] - v[..., wo]) * w).sum(axis=-1) for wo, wi, w in tabs], axis=-1)


# --------------------------------------------------------------------------- characteristic function
@dataclass(frozen=True)
class Rule:
    """Mechanism rule switches. iter_001 = defaults; iter_002 hardens them."""

    shapley_level: str = "parcel"     # parcel | class (class Shapley, pro rata in class) | class_core (class
                                      # Shapley blended toward the Owen dual-price allocation until in the class core)
    fee_mode: str = "member"          # member | class | flat
    waiver_mode: str = "parcel"       # parcel | kw | renter_kwh (linear credit per kWh served to renters)
    mf_priority: bool = False         # renter-first evening service covenant
    cv_basis: str = "point"           # point | lower  (planning capacity for payouts, reserve and waiver)
    calibrate_cv_error: bool = False  # tau* calibration paths include CV capacity error
    floor_dispatch: bool = False      # coalitions may dispatch renter-first when worth more (inclusion covenant)


@dataclass
class Players:
    """Per-player daily attributes; arrays broadcast to (..., n)."""

    g: np.ndarray
    b: np.ndarray
    lD: np.ndarray
    lE: np.ndarray
    cls: np.ndarray        # (n,) int
    vkw: np.ndarray        # verified kW for the kw waiver (planning basis)

    def masked(self, active: np.ndarray) -> "Players":
        a = active.astype(float)
        return replace(self, g=self.g * a, b=self.b * a, lD=self.lD * a, lE=self.lE * a, vkw=self.vkw * a)

    @property
    def asset(self) -> np.ndarray:
        return (self.g > 0) | (self.b > 0)

    @property
    def present(self) -> np.ndarray:
        return (self.g > 0) | (self.b > 0) | (self.lD > 0) | (self.lE > 0)


@dataclass
class Feeder:
    """Per-feeder parameters; arrays broadcast against the batch dims of Players (without n)."""

    p_day: np.ndarray
    p_eve: np.ndarray
    p_exp: np.ndarray
    eta: float
    admin: np.ndarray
    wheel: np.ndarray
    prem: np.ndarray
    peak_kw: np.ndarray
    rating_kw: np.ndarray
    rev_limit_kw: np.ndarray
    lem_total: np.ndarray
    kappa: np.ndarray = 0.0      # evening-peak coincidence weight of the feeder (0..1)
    rho: np.ndarray = 0.0        # reverse-flow stress weight of the feeder (0..1)
    floor: float = 0.0
    w_pk: float = 0.0
    lam: float = 0.35
    waiver_rate: float = 0.0


def _core(G, B, LD, LE, LEM, eta, prio, store_first=False, curtail=False, use_self=True, use_store=True):
    """Fractional-knapsack allocation of daytime generation G to its three uses, best value first.

    Uses: daytime self-consumption (cap LD), store-and-serve evening load (cap min(B, LE / eta)) and
    export (uncapped; curtailed when its effective value is <= 0). A use worth less than export is not
    used (use_self / use_store False). Greedy by value on one source with independent caps is the LP
    optimum, so v is a linear-production (Owen) game on pooled resources."""
    cap_self = np.where(use_self, LD, 0.0)
    cap_st = np.where(use_store, np.minimum(B, LE / eta), 0.0)
    self0 = np.minimum(G, cap_self)
    ch0 = np.minimum(G - self0, cap_st)
    ch1 = np.minimum(G, cap_st)
    self1 = np.minimum(G - ch1, cap_self)
    self_ = np.where(store_first, self1, self0)
    ch = np.where(store_first, ch1, ch0)
    served = eta * ch
    if prio:
        served_m = np.minimum(served, LEM)
    else:
        served_m = np.where(LE > 0, served * LEM / np.where(LE > 0, LE, 1.0), 0.0)
    export = np.where(curtail, 0.0, G - self_ - ch)
    return self_, ch, served, served_m, export


def _core3(G, B, LD, LEM, LER, eta, u1, uM, uR, u_out):
    """LP-greedy with two evening sinks (renter M first, other evening R) sharing storage B (waiver_mode renter_kwh).

    Values per kWh of generation: self u1, store->M uM >= store->R uR, export u_out (curtail if 0). Uses worth
    <= u_out are skipped. Returns (self, chM, chR, export)."""
    c1 = np.where(u1 > u_out, LD, 0.0)
    cM = np.where(uM > u_out, LEM / eta, 0.0)
    cR = np.where(uR > u_out, LER / eta, 0.0)

    def seq(order):
        rem, b_left = G, B
        out = {}
        for use in order:
            if use == "s":
                a = np.minimum(rem, c1)
            else:
                a = np.minimum(np.minimum(rem, b_left), cM if use == "m" else cR)
                b_left = b_left - a
            out[use] = a
            rem = rem - a
        return out["s"], out["m"], out["r"], rem

    pos = np.where(u1 > uM, 0, np.where(u1 > uR, 1, 2))
    r0, r1, r2 = seq("smr"), seq("msr"), seq("mrs")
    self_, chM, chR, rem = (np.where(pos == 0, a, np.where(pos == 1, b, c)) for a, b, c in zip(r0, r1, r2))
    export = np.where(u_out > 0, rem, 0.0)
    return self_, chM, chR, export


def lp3_value(G, B, LD, LEM, LER, eta, u1, uM, uR, u_out):
    self_, chM, chR, export = _core3(G, B, LD, LEM, LER, eta, u1, uM, uR, u_out)
    return u1 * self_ + uM * chM + uR * chR + u_out * export


def game_parts(pl: Players, fd: Feeder, rule: Rule, masks: np.ndarray) -> dict[str, np.ndarray]:
    """Value components for every coalition in `masks` (K, n). Returns arrays of shape (..., K)."""
    mT = masks.T  # (n, K)
    is_m = (pl.cls == CLS_M).astype(float)
    S = lambda x: x @ mT  # noqa: E731
    G, B, LD, LE = S(pl.g), S(pl.b), S(pl.lD), S(pl.lE)
    LEM = S(pl.lE * is_m)
    ex = lambda a: np.expand_dims(np.asarray(a, dtype=float), -1)  # noqa: E731
    exb = lambda a: np.asarray(a, dtype=float)  # noqa: E731  (batch shape, no subset axis)
    asset = pl.asset.astype(float)
    n_asset = S(asset)
    n_present = S(pl.present.astype(float))
    coal = (n_present >= 2 - 1e-9).astype(float)   # >= 2 enrolled members (any asset or load)
    # Effective per-kWh values of the three uses (linear peak-coincidence tariff). Coalitions also pay the
    # wheeling fee on every kWh they self-consume or serve (refunded for what each member would have used
    # alone), so they allocate with net prices: v(S) = LP_net(S) + wheel * sum_i indiv_i, an Owen linear
    # production game plus an additive term.
    w = exb(fd.wheel)
    u_self_g = exb(fd.p_day)
    u_store_g = fd.eta * (exb(fd.p_eve) + fd.w_pk * fd.lam * exb(fd.kappa)) - exb(fd.prem)
    u_exp = exb(fd.p_exp) - fd.w_pk * fd.lam * exb(fd.rho)
    u_out = np.maximum(u_exp, 0.0)          # value of the residual use (export, or curtail at 0)
    e = lambda a: np.expand_dims(a, -1)  # noqa: E731
    curtail = e(u_exp <= 0.0)

    def flows(u_self, u_store, G_, B_, LD_, LE_, LEM_):
        return _core(G_, B_, LD_, LE_, LEM_, fd.eta, rule.mf_priority, e(u_store > u_self), curtail,
                     e(u_self > u_out), e(u_store > u_out))

    flows_g = flows(u_self_g, u_store_g, G, B, LD, LE, LEM)
    flows_n = flows(u_self_g - w, u_store_g - fd.eta * w, G, B, LD, LE, LEM)
    self_, ch, served, served_m, export = (np.where(coal > 0, fn, fg) for fn, fg in zip(flows_n, flows_g))
    s1, _, sv1, _, _ = flows(u_self_g, u_store_g, pl.g, pl.b, pl.lD, pl.lE, pl.lE * is_m)
    if rule.waiver_mode == "renter_kwh":
        # Linear renter-service credit: the city pays waiver_rate per kWh of storage discharge delivered to renter
        # multi-family evening load by a coalition; renter load is served first (higher value).
        sM = fd.waiver_rate
        uo = e(u_out)
        u1n, uMn, uRn = e(u_self_g - w), e(u_store_g - fd.eta * w + fd.eta * sM), e(u_store_g - fd.eta * w)
        cs, cm, cr, cx = _core3(G, B, LD, LEM, LE - LEM, fd.eta, u1n, uMn, uRn, uo)
        gs, gm, gr, gx = _core3(G, B, LD, LEM, LE - LEM, fd.eta, e(u_self_g), e(u_store_g), e(u_store_g), uo)
        pick = coal > 0
        self_ = np.where(pick, cs, gs)
        chm, chr_ = np.where(pick, cm, gm), np.where(pick, cr, gr)
        ch = chm + chr_
        served, served_m = fd.eta * ch, fd.eta * chm
        export = np.where(pick, cx, gx)
        a1, am, ar, _ = _core3(pl.g, pl.b, pl.lD, pl.lE * is_m, pl.lE * (1 - is_m), fd.eta,
                                e(u_self_g), e(u_store_g), e(u_store_g), e(u_out))
        s1, sv1 = a1, fd.eta * (am + ar)
    indiv = S(s1 + sv1)
    if rule.fee_mode == "member":
        n_fee = n_present
    elif rule.fee_mode == "class":
        n_fee = sum(((S(pl.present * (pl.cls == c)) > 0.5).astype(float)) for c in range(4))
    else:  # flat: one coalition platform fee, priced as FLAT_FEE_MEMBER_EQUIV members
        n_fee = np.full_like(n_asset, FLAT_FEE_MEMBER_EQUIV)
    lem_tot = ex(fd.lem_total)

    def assemble(self_, ch, served, served_m, export):
        energy = ex(fd.p_day) * self_ + ex(fd.p_eve) * served + ex(fd.p_exp) * export
        shared = (self_ + served - indiv) * coal
        fees = coal * ex(fd.admin) * n_fee + ex(fd.wheel) * shared + ex(fd.prem) * ch
        incl = np.where(lem_tot > 0, served_m / np.where(lem_tot > 0, lem_tot, 1.0), 0.0)
        qualifies = coal * (incl >= fd.floor - 1e-12)
        if rule.waiver_mode == "parcel":
            qual = (asset * ((pl.cls == CLS_W) | (pl.cls == CLS_P))).astype(float)
            waiver = qualifies * fd.waiver_rate * S(qual)
        elif rule.waiver_mode == "kw":
            waiver = qualifies * fd.waiver_rate * S(pl.vkw)
        else:  # renter_kwh: linear credit, no threshold (floor is not used)
            waiver = coal * fd.waiver_rate * served_m
        # [CODE] energy balance: allocated uses never exceed generation, storage or evening load
        if not (np.all(self_ + ch + export <= G + 1e-6) and np.all(ch <= B + 1e-6) and np.all(served <= LE + 1e-6)):
            raise AssertionError("energy balance violated")
        credit = fd.w_pk * fd.lam * (ex(fd.kappa) * served - ex(fd.rho) * export)
        real = energy - fees
        v = real + waiver + credit
        return {"v": v, "real": real, "energy": energy, "self": self_, "fees": fees, "waiver": waiver,
                "credit": credit, "served": served, "served_m": served_m, "export": export, "incl": incl,
                "qualifies": qualifies, "B": B, "ch": ch}

    out = assemble(self_, ch, served, served_m, export)
    out["renter_first"] = np.zeros_like(out["v"], dtype=bool)
    if rule.floor_dispatch:
        # Coalitions may instead dispatch renter-first (storage before daytime self-consumption) when that is
        # worth more, e.g. to meet the inclusion floor; keeps v(S) monotone in the waiver test.
        fr = _core(G, B, LD, LE, LEM, fd.eta, rule.mf_priority, True, curtail, e(u_self_g - w > u_out), True)
        alt = assemble(*fr)
        pick = (alt["v"] > out["v"] + 1e-12) & (coal > 0)
        out = {k: np.where(pick, alt[k], out[k]) for k in out if k != "renter_first"}
        out["renter_first"] = pick
    return out


def values(pl: Players, fd: Feeder, rule: Rule, masks: np.ndarray) -> np.ndarray:
    return game_parts(pl, fd, rule, masks)["v"]


def singleton_masks(n: int) -> np.ndarray:
    return np.eye(n)


def grand_mask(n: int) -> np.ndarray:
    return np.ones((1, n))


# --------------------------------------------------------------------------- payout rules
def class_aggregate(pl: Players) -> Players:
    """Sum parcel attributes per class (4 class players)."""
    agg = lambda x: np.stack([(x * (pl.cls == c)).sum(axis=-1) for c in range(4)], axis=-1)  # noqa: E731
    return Players(agg(pl.g), agg(pl.b), agg(pl.lD), agg(pl.lE), np.arange(4), agg(pl.vkw))


def pro_rata_weight(pl: Players) -> np.ndarray:
    """Within-class pro-rata basis: roof kW-gen (W), daytime load (R), battery kWh (P), evening load (M)."""
    cls = pl.cls
    return np.where(cls == CLS_W, pl.g, np.where(cls == CLS_R, pl.lD, np.where(cls == CLS_P, pl.b, pl.lE)))


def annual(fn: Callable[[Players], np.ndarray], monthly_players: Players) -> np.ndarray:
    """Average-day value over the 12 months: monthly_players arrays have a leading month axis."""
    return fn(monthly_players).mean(axis=0)


# --------------------------------------------------------------------------- annual payouts and opt-out
def annual_payouts(mpl: Players, fd_m: Feeder, rule: Rule, want_values: bool = True):
    """Annual average-day payouts (F, n) for the coalition of all nonzero players in mpl (12, F, n).

    parcel rule: exact Shapley on the annual game. class rule: exact Shapley on the annual 4-class game,
    split pro rata within each class on annual weights. Returns (phi, v_all) with v_all the annual
    parcel-level subset values (F, 2^n) when want_values, else None."""
    n = mpl.g.shape[-1]
    v_all = values(mpl, fd_m, rule, subset_masks(n)).mean(axis=0) if (want_values or rule.shapley_level == "parcel") else None
    if rule.shapley_level == "parcel":
        return shapley_from_values(v_all), v_all
    cl = class_aggregate(mpl)
    v_c = values(cl, fd_m, rule, subset_masks(4)).mean(axis=0)
    phi_c = shapley_from_values(v_c)
    if rule.shapley_level == "class_core":
        phi_c, _ = core_anchored(phi_c, owen_allocation(cl, fd_m, rule), v_c)
    w = pro_rata_weight(mpl).mean(axis=0)
    phi = np.zeros_like(w)
    for c in range(4):
        wc = np.where(mpl.cls == c, w, 0.0)
        tot = wc.sum(axis=-1, keepdims=True)
        phi = phi + np.where(tot > 0, wc / np.where(tot > 0, tot, 1.0), 0.0) * phi_c[..., c:c + 1]
    return phi, v_all


@dataclass
class Equilibrium:
    active: np.ndarray           # (F, n) bool
    phi: np.ndarray              # (F, n) annual average-day payouts (0 for inactive)
    standalone: np.ndarray       # (F, n) annual average-day standalone value v({i})
    v_all: np.ndarray            # (F, 2^n) annual average-day subset values on the active set
    rounds: np.ndarray           # (F,) best-response rounds that dropped someone


def opt_out_equilibrium(mpl: Players, fd_m: Feeder, rule: Rule, max_rounds: int | None = None) -> Equilibrium:
    """Myopic best response: players whose payout is below their standalone value drop out, repeat.

    mpl arrays: (12, F, n); fd_m arrays broadcast to (12, F)."""
    n = mpl.g.shape[-1]
    sa = values(mpl, fd_m, rule, singleton_masks(n)).mean(axis=0)  # (F, n)
    active = mpl.present.any(axis=0)                                # (F, n)
    rounds = np.zeros(active.shape[0], dtype=int)
    for _ in range(max_rounds or n + 1):
        if rule.shapley_level != "parcel":
            # class pools: a coalition needs >= 2 asset classes; otherwise everyone stays standalone
            n_cls = sum((active & (mpl.cls == c)[None]).any(-1).astype(int) for c in range(4))
            active = active & (n_cls >= 2)[:, None]
        phi, v_all = annual_payouts(mpl.masked(active[None]), fd_m, rule)
        phi = np.where(active, phi, 0.0)
        drop = active & (phi < sa - 1e-9)
        if not drop.any():
            return Equilibrium(active, phi, sa, v_all, rounds)
        rounds = rounds + drop.any(axis=1)
        active = active & ~drop
    raise RuntimeError("opt-out best response did not converge")


# --------------------------------------------------------------------------- Owen dual prices and core anchoring
def _dual_prices(pl: Players, fd: Feeder, rule: Rule, renter_first=False):
    """Dual prices (y_G, y_LD, y_B, y_LE) of the grand coalition's net-price LP, per batch element (..., )."""
    eta = fd.eta
    G, B, LD, LE = (x.sum(axis=-1) for x in (pl.g, pl.b, pl.lD, pl.lE))
    w = np.asarray(fd.wheel, dtype=float)
    u1 = np.asarray(fd.p_day, dtype=float) - w
    u2 = eta * (np.asarray(fd.p_eve, dtype=float) + fd.w_pk * fd.lam * np.asarray(fd.kappa, dtype=float)) \
        - np.asarray(fd.prem, dtype=float) - eta * w
    u_out = np.maximum(np.asarray(fd.p_exp, dtype=float) - fd.w_pk * fd.lam * np.asarray(fd.rho, dtype=float), 0.0)
    u1, u2, u_out = np.broadcast_arrays(u1 + 0 * G, u2 + 0 * G, u_out + 0 * G)
    e1, e2 = u1 > u_out, (u2 > u_out) | renter_first
    cap1 = np.where(e1, LD, 0.0)
    cap2 = np.where(e2, np.minimum(B, LE / eta), 0.0)
    sf = (u2 > u1) | renter_first
    cap_a, u_a = np.where(sf, cap2, cap1), np.where(sf, u2, u1)
    cap_b, u_b = np.where(sf, cap1, cap2), np.where(sf, u1, u2)
    fa = np.minimum(G, cap_a)
    fb = np.minimum(G - fa, cap_b)
    resid = G - fa - fb
    y_g = np.where(resid > 1e-12, u_out, np.where(fb > 0, u_b, np.where(fa > 0, u_a, np.maximum(u_out, 0.0))))
    y_ld = np.where(e1, np.maximum(0.0, u1 - y_g), 0.0)
    y_st = np.where(e2, np.maximum(0.0, u2 - y_g), 0.0)
    b_binds = B <= LE / eta
    y_b = np.where(b_binds, y_st, 0.0)
    y_le = np.where(b_binds, 0.0, y_st / eta)
    return y_g, y_ld, y_b, y_le


def _lp3_gradient_allocation(cl: Players, fd: Feeder) -> np.ndarray:
    """Dual-price (Aumann-Shapley) allocation of the coalition LP of waiver_mode renter_kwh.

    LP_net is positively homogeneous and piecewise linear in the pooled resources (G, B, LD, LE_M, LE_R), so
    the price of each resource is its partial derivative; it is taken by a one-sided finite difference
    (step 1e-7 x resource + 1e-9) and x_c = sum_k price_k * r_{c,k}. Efficiency is restored exactly by the
    caller (fee line), which absorbs any kink rounding."""
    is_m = (cl.cls == CLS_M).astype(float)
    res = [cl.g, cl.b, cl.lD, cl.lE * is_m, cl.lE * (1 - is_m)]
    tot = [r.sum(axis=-1) for r in res]
    w = np.asarray(fd.wheel, dtype=float)
    u_store_g = fd.eta * (np.asarray(fd.p_eve, dtype=float) + fd.w_pk * fd.lam * np.asarray(fd.kappa, dtype=float)) \
        - np.asarray(fd.prem, dtype=float)
    u1 = np.asarray(fd.p_day, dtype=float) - w
    uM = u_store_g - fd.eta * w + fd.eta * fd.waiver_rate
    uR = u_store_g - fd.eta * w
    u_out = np.maximum(np.asarray(fd.p_exp, dtype=float) - fd.w_pk * fd.lam * np.asarray(fd.rho, dtype=float), 0.0)
    base = lp3_value(*tot, fd.eta, u1, uM, uR, u_out)
    alloc = np.zeros_like(cl.g)
    for k in range(5):
        h = 1e-7 * tot[k] + 1e-9
        bumped = list(tot)
        bumped[k] = tot[k] + h
        price = (lp3_value(*bumped, fd.eta, u1, uM, uR, u_out) - base) / h
        alloc = alloc + np.expand_dims(price, -1) * res[k]
    return alloc


def owen_allocation(cl: Players, fd_m: Feeder, rule: Rule) -> np.ndarray:
    """Annual Owen (dual-price) allocation of the class game, (F, n_classes); sums to v_A(N).

    Monthly: x_c = y . r_c (LP part at net prices) + wheel * indiv_c (refund) + rate * vkw_c * qualifies(N)
    (kw waiver) ; the flat coalition fee is charged in proportion to each class's positive gain over its
    standalone value. Linear in each class's resources, so pro rata splitting inside a class is exact."""
    n = cl.g.shape[-1]
    parts_n = game_parts(cl, fd_m, rule, grand_mask(n))
    e = lambda a: np.expand_dims(a, -1)  # noqa: E731
    if rule.waiver_mode == "renter_kwh":
        lp = _lp3_gradient_allocation(cl, fd_m)
    else:
        y_g, y_ld, y_b, y_le = _dual_prices(cl, fd_m, rule, parts_n["renter_first"][..., 0])
        lp = e(y_g) * cl.g + e(y_ld) * cl.lD + e(y_b) * cl.b + e(y_le) * cl.lE
    single = game_parts(cl, fd_m, rule, singleton_masks(n))
    # refund term: wheel * (standalone self + served) of each player
    refund = np.expand_dims(np.asarray(fd_m.wheel, dtype=float), -1) * (single["self"] + single["served"])
    coal_n = (cl.present.sum(axis=-1) >= 2).astype(float)
    refund = refund * e(coal_n)
    if rule.waiver_mode == "renter_kwh":
        wv = 0.0  # the renter-service credit is priced inside the LP (store->renter value)
    elif rule.waiver_mode == "kw":
        wv = parts_n["waiver"][..., :1] * np.where(cl.vkw.sum(-1, keepdims=True) > 0,
                                                   cl.vkw / np.where(cl.vkw.sum(-1, keepdims=True) > 0,
                                                                     cl.vkw.sum(-1, keepdims=True), 1.0), 0.0)
    else:
        qual = (cl.asset * ((cl.cls == CLS_W) | (cl.cls == CLS_P))).astype(float)
        wv = e(parts_n["qualifies"][..., 0]) * fd_m.waiver_rate * qual
    x = (lp + refund + wv).mean(axis=0) if lp.ndim == 3 else lp + refund + wv
    v_n = parts_n["v"][..., 0]
    v_n = v_n.mean(axis=0) if v_n.ndim == 2 else v_n
    sa = single["v"].mean(axis=0) if single["v"].ndim == 3 else single["v"]
    fee = x.sum(axis=-1) - v_n                     # what the fee (and any rounding) must take back
    gain = np.maximum(x - sa, 0.0) * cl.present.any(axis=0)
    tot = gain.sum(axis=-1, keepdims=True)
    share = np.where(tot > 0, gain / np.where(tot > 0, tot, 1.0), 1.0 / n)
    return x - share * np.expand_dims(fee, -1)


def max_excess(x: np.ndarray, v_all: np.ndarray) -> np.ndarray:
    """max_S [v(S) - x(S)] over all coalitions (F,)."""
    n = x.shape[-1]
    return (v_all - x @ subset_masks(n).T).max(axis=-1)


def core_anchored(phi: np.ndarray, owen: np.ndarray, v_all: np.ndarray, tol: float = 1e-9, iters: int = 50):
    """x(theta) = (1 - theta) phi + theta owen with the smallest theta in [0, 1] that puts x in the core.

    max_excess(x(theta)) is convex in theta (max of affine functions), so {theta: excess <= tol} is an interval
    containing theta = 1 whenever owen is in the core; vectorized interior-midpoint bisection over feeders.
    Returns (x, theta)."""
    ex0 = max_excess(phi, v_all)
    ex1 = max_excess(owen, v_all)
    lo = np.zeros(phi.shape[:-1])
    hi = np.ones(phi.shape[:-1])
    need = (ex0 > tol) & (ex1 <= tol)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ok = max_excess((1 - mid[..., None]) * phi + mid[..., None] * owen, v_all) <= tol
        hi = np.where(need & ok, mid, hi)
        lo = np.where(need & ~ok, mid, lo)
    theta = np.where(ex0 <= tol, 0.0, np.where(need, hi, 1.0))
    return (1 - theta[..., None]) * phi + theta[..., None] * owen, theta


# --------------------------------------------------------------------------- reserve and tau*
def reserve_paths(gain_act: np.ndarray, gain_plan: np.ndarray, claims: np.ndarray, tau: float) -> np.ndarray:
    """Feeder liability-pool reserve (..., F, 12), pre-funded at enrolment.

    R_0 = tau * sum_m max(gain_plan_m, 0) (members escrow a share tau of the planned annual coalition gain);
    members are then paid the planned monthly gain, so R_t = R_0 + sum_{s<=t} (gain_act_s - gain_plan_s - claims_s).
    Insolvent if R_t < 0 for some t."""
    r0 = tau * np.maximum(gain_plan, 0.0).sum(axis=-1, keepdims=True)
    return r0 + np.cumsum(gain_act - gain_plan - claims, axis=-1)


def insolvency_rate(gain_act, gain_plan, claims, tau, coalition) -> float:
    r = reserve_paths(gain_act, gain_plan, claims, tau)
    bad = (r.min(axis=-1) < -1e-9) & coalition
    denom = np.broadcast_to(coalition, bad.shape).sum()
    return float(bad.sum() / denom) if denom else 0.0


def solve_tau_star(gain_act, gain_plan, claims, coalition, target: float, hi: float = 0.95):
    """Smallest reserve rate tau in [0, hi] with insolvency rate <= target (engine.solvers.bisect,
    interior midpoint). Returns (tau*, feasible)."""
    f = lambda t: insolvency_rate(gain_act, gain_plan, claims, t, coalition) - target  # noqa: E731
    if f(0.0) <= 0:
        return 0.0, True
    if f(hi) > 0:
        return hi, False
    res = bisect(f, 0.0, hi, tol=1e-4, max_iter=60)
    return float(res.high if f(res.high) <= 0 else res.x), True


def draw_claims(rng: np.random.Generator, b_kwh: np.ndarray, rate_per_mwh_year: float, sev_median: float,
                deductible: float, shape: tuple) -> np.ndarray:
    """Pool-paid liability claims per feeder-month (USD): Poisson count, lognormal severity capped at the deductible."""
    lam = rate_per_mwh_year * b_kwh / 1000.0 / 12.0
    lam = np.broadcast_to(lam, shape)
    counts = rng.poisson(lam)
    total = np.zeros(shape)
    mx = int(counts.max()) if counts.size else 0
    for k in range(mx):
        sev = np.minimum(rng.lognormal(math.log(sev_median), 1.0, size=shape), deductible)
        total += np.where(counts > k, sev, 0.0)
    return total


__all__ = [
    "CLASS_NAMES", "CLS_M", "CLS_P", "CLS_R", "CLS_W", "DAYS_PER_MONTH", "EVE_SEASON", "Equilibrium", "Feeder",
    "PV_SEASON", "Players", "Rule", "ShapleyAllocator", "annual_payouts", "class_aggregate", "core_anchored", "max_excess", "owen_allocation", "draw_claims", "game_parts",
    "grand_mask", "insolvency_rate", "opt_out_equilibrium", "pro_rata_weight", "reserve_paths",
    "shapley_from_values", "singleton_masks", "solve_tau_star", "subset_masks", "values",
]
