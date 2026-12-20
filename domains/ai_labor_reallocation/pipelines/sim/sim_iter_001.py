"""Agent 3 simulation for ai_labor_reallocation iter_001.

Implements domains/ai_labor_reallocation/runs/iter_001/02_mechanism_spec.yaml (sections A.1-A.17):
a 60-month agent-based junior labor market cleared each month by worker-proposing deferred acceptance
(AILaborDeferredAcceptance, an engine.mechanisms.matching.MatchingMechanism), myopic quantal-response
AI-augmented firms, apprenticeship credit / mentorship cap / clawback / voucher levers and a training
levy tau* solved by engine.solvers.bisect. Writes 03_sim_results.json (C3).

Usage: .venv/bin/python domains/ai_labor_reallocation/pipelines/sim/sim_iter_001.py [--workers 4] [--quick]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from engine.mechanisms.matching import MatchingMechanism  # noqa: E402
from engine.solvers import bisect, paired_ci, paired_differences, pareto_frontier  # noqa: E402
from engine.solvers.pareto import pareto_mask  # noqa: E402

DOMAIN = "ai_labor_reallocation"
ITER = "001"
RUN_DIR = REPO / "domains" / DOMAIN / "runs" / f"iter_{ITER}"
SPEC_PATH = RUN_DIR / "02_mechanism_spec.yaml"
WS_PATH = RUN_DIR / "01_world_state.json"
OUT_PATH = RUN_DIR / "03_sim_results.json"

# ----------------------------------------------------------------------------- A.1 structural constants
N_F = 20
N_W0 = 1000
J0 = 250
MS0 = 750
PHI0 = 0.5
MU = 1.25
H_MYOPIC = 24
T_CR = 12
T_TRAINED = 12
GAMMA_E = 0.5
GAMMA_V = 0.5
AB_OUT = 0.15
KAPPA_V = 0.15
OMEGA_V = 0.5
D_VOUCH = 6
LAMBDA_MCPF = 0.20
BETA = 0.97 ** (1.0 / 12.0)
SIGMA_W = math.log(212000.0 / 133000.0) / 1.2816
W_M = 133000.0 / 12.0
T_STEPS = 60
SC = 11600.0
SC_LOW = 6583.3 + 2345.2
SC_HIGH = 8666.7 + 6951.0
TAU_LO, TAU_HI = 0.0, 0.03
SEEDS = list(range(64))
PILOT = list(range(8))
SEL = list(range(32))
SCREEN = list(range(16))
SCENARIOS = ("central", "rate_cycle", "bandwidth_slack", "vendor_replacement_stress")

# status codes
ST_FUTURE, ST_POOL, ST_TRAIN, ST_JUN, ST_MID, ST_SEN, ST_EXIT = 0, 1, 2, 3, 4, 5, 6


def round_half_up(x):
    return np.floor(np.asarray(x) + 0.5).astype(np.int64)


def rhu(x: float) -> int:
    return int(math.floor(x + 0.5))


# ----------------------------------------------------------------------------- matching mechanism (A.6)
class AILaborDeferredAcceptance:
    """Worker-proposing deferred acceptance. Satisfies engine.mechanisms.matching.MatchingMechanism."""

    def __init__(self) -> None:
        self._proposers: dict[str, list[str]] = {}
        self._receivers: dict[str, list[str]] = {}
        self._capacities: dict[str, int] = {}

    # generic textbook DA -------------------------------------------------------
    def match(
        self,
        proposers: Mapping[str, Sequence[str]],
        receivers: Mapping[str, Sequence[str]],
        capacities: Mapping[str, int],
    ) -> Mapping[str, str | None]:
        self._proposers = {p: list(v) for p, v in proposers.items()}
        self._receivers = {r: list(v) for r, v in receivers.items()}
        self._capacities = {r: int(c) for r, c in capacities.items()}
        rank = {r: {p: k for k, p in enumerate(lst)} for r, lst in self._receivers.items()}
        nxt = {p: 0 for p in self._proposers}
        held: dict[str, list[str]] = {r: [] for r in self._receivers}
        free = [p for p in self._proposers]
        while free:
            new_free: list[str] = []
            for p in free:
                prefs = self._proposers[p]
                placed = False
                while nxt[p] < len(prefs):
                    r = prefs[nxt[p]]
                    nxt[p] += 1
                    if r not in rank or p not in rank[r] or self._capacities.get(r, 0) <= 0:
                        continue
                    held[r].append(p)
                    held[r].sort(key=lambda q: rank[r][q])
                    if len(held[r]) > self._capacities[r]:
                        rejected = held[r].pop()
                        if rejected != p:
                            new_free.append(rejected)
                            placed = True
                            break
                        continue
                    placed = True
                    break
                if not placed and nxt[p] < len(prefs):
                    new_free.append(p)
            free = new_free
        out: dict[str, str | None] = {p: None for p in self._proposers}
        for r, lst in held.items():
            for p in lst:
                out[p] = r
        return out

    def is_stable(self, assignment: Mapping[str, str | None]) -> bool:
        """No blocking pair over the lists of the last market (vectorized P x F check)."""
        props = list(self._proposers)
        recs = list(self._receivers)
        if not props or not recs:
            return True
        pidx = {p: i for i, p in enumerate(props)}
        ridx = {r: j for j, r in enumerate(recs)}
        P, F = len(props), len(recs)
        big = 10 ** 9
        prank = np.full((P, F), big, dtype=np.int64)  # proposer's rank of receiver (lower = better)
        rrank = np.full((F, P), big, dtype=np.int64)
        for p, lst in self._proposers.items():
            for k, r in enumerate(lst):
                if r in ridx:
                    prank[pidx[p], ridx[r]] = k
        for r, lst in self._receivers.items():
            for k, p in enumerate(lst):
                if p in pidx:
                    rrank[ridx[r], pidx[p]] = k
        cap = np.array([self._capacities.get(r, 0) for r in recs])
        a = np.full(P, -1, dtype=np.int64)
        for p, r in assignment.items():
            if r is not None:
                if p not in pidx or r not in ridx:
                    return False
                a[pidx[p]] = ridx[r]
        load = np.bincount(a[a >= 0], minlength=F)
        if np.any(load > cap):
            return False
        matched = a >= 0
        if np.any(prank[matched, a[matched]] >= big) or np.any(rrank[a[matched], np.nonzero(matched)[0]] >= big):
            return False
        cur = np.where(matched, prank[np.arange(P), np.where(matched, a, 0)], big)
        acceptable = (prank < big) & (rrank.T < big)
        prefers = acceptable & (prank < cur[:, None])
        worst = np.full(F, -1, dtype=np.int64)  # worst (largest) receiver rank among assignees
        for j in range(F):
            members = np.nonzero(a == j)[0]
            if members.size:
                worst[j] = rrank[j, members].max()
        room = load < cap
        better = rrank.T < worst[None, :]
        block = prefers & (room[None, :] | better)
        return not bool(block.any())


assert isinstance(AILaborDeferredAcceptance(), MatchingMechanism)


def serial_dictatorship(util: np.ndarray, z: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """Fast path: common firm ranking by z -> unique stable matching. util[P, F] (-inf = unacceptable)."""
    P = util.shape[0]
    a = np.full(P, -1, dtype=np.int64)
    remaining = cap.astype(np.int64).copy()
    total = int(remaining.sum())
    if total == 0 or P == 0:
        return a
    order = np.lexsort((np.arange(P), -z))
    for i in order:
        if total == 0:
            break
        u = np.where(remaining > 0, util[i], -np.inf)
        j = int(np.argmax(u))
        if not np.isfinite(u[j]):
            continue
        a[i] = j
        remaining[j] -= 1
        total -= 1
    return a


def blocking_pairs(util: np.ndarray, z: np.ndarray, cap: np.ndarray, a: np.ndarray) -> int:
    """Vectorized is_stable on arrays: number of blocking pairs (0 = stable)."""
    P, F = util.shape
    if P == 0 or F == 0:
        return 0
    load = np.bincount(a[a >= 0], minlength=F)
    if np.any(load > cap):
        return 10 ** 6
    acceptable = np.isfinite(util) & (cap[None, :] > 0)
    matched = a >= 0
    if np.any(~acceptable[matched, a[matched]]):
        return 10 ** 6
    cur = np.where(matched, util[np.arange(P), np.where(matched, a, 0)], -np.inf)
    prefers = acceptable & (util > cur[:, None])
    worst = np.full(F, np.inf)
    if matched.any():
        np.minimum.at(worst, a[matched], z[matched])
    room = load < cap
    better = z[:, None] > worst[None, :]
    return int((prefers & (room[None, :] | better)).sum())


# ----------------------------------------------------------------------------- samplers
def su(rng, lo, med, hi):
    c = rng.random()
    x = rng.random()
    return lo + x * (med - lo) if c < 0.5 else med + x * (hi - med)


# ----------------------------------------------------------------------------- seed context (A.1, A.2, A.16)
@dataclass
class SeedCtx:
    seed: int
    draws: dict
    firm: dict
    init: dict
    pre: dict
    calib: dict
    bounds_ok: bool


def largest_remainder(total: int, w: np.ndarray) -> np.ndarray:
    q = total * w
    base = np.floor(q).astype(np.int64)
    rem = total - int(base.sum())
    frac = q - base
    order = np.lexsort((np.arange(len(w)), -frac))
    base[order[:rem]] += 1
    return base


def make_seed(seed: int) -> SeedCtx:
    rng0 = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    d = {}
    d["w_J"] = rng0.uniform(79000.0, 104000.0) / 12.0
    d["h_sep"] = su(rng0, 0.020, 0.026, 0.032)
    d["u_cs"] = rng0.uniform(0.061, 0.075)
    d["ue_cs"] = su(rng0, 0.15, 0.165, 0.19)
    d["dE"] = rng0.uniform(-0.16, -0.10)
    d["T_JM"] = su(rng0, 18.0, 24.0, 36.0)
    d["T_MS"] = su(rng0, 36.0, 48.0, 60.0)
    d["span"] = su(rng0, 1.0, 2.0, 4.0)
    d["a_v"] = rng0.uniform(0.70, 0.90)
    r_f = np.array([su(rng0, 15.0, 25.0, 40.0) for _ in range(N_F)])
    u_f = np.array([rng0.triangular(0.0, 0.32, 0.46) for _ in range(N_F)])
    p_ann = np.array([su(rng0, 0.15, 0.25, 0.35) for _ in range(N_F)])
    zprime = np.array([rng0.standard_normal() for _ in range(N_F)])
    fd = dict(r_f=r_f, u_f=u_f, p_ann=p_ann, p_f=1.0 - (1.0 - p_ann) ** (1.0 / 12.0),
              w_Sf=133000.0 * np.exp(SIGMA_W * np.abs(zprime)) / 12.0)
    bounds_ok = bool(
        79000 / 12 <= d["w_J"] <= 104000 / 12 and 0.020 <= d["h_sep"] <= 0.032 and 0.061 <= d["u_cs"] <= 0.075
        and 0.15 <= d["ue_cs"] <= 0.19 and -0.16 <= d["dE"] <= -0.10 and 18 <= d["T_JM"] <= 36
        and 36 <= d["T_MS"] <= 60 and 1.0 <= d["span"] <= 4.0 and 0.70 <= d["a_v"] <= 0.90
        and np.all((r_f >= 15) & (r_f <= 40)) and np.all((u_f >= 0) & (u_f <= 0.46))
        and np.all((p_ann >= 0.15) & (p_ann <= 0.35))
    )
    # calibration (A.1)
    T_JM, T_MS = d["T_JM"], d["T_MS"]
    delta_ms = J0 / (T_JM * MS0)
    M0 = rhu((J0 / T_JM) / (1.0 / T_MS + delta_ms))
    S0 = MS0 - M0
    lam_E = (J0 / T_JM) / (1.0 - d["u_cs"] - d["ue_cs"])
    U_init = rhu(J0 * (d["u_cs"] + d["ue_cs"]) / (1.0 - d["u_cs"] - d["ue_cs"]))
    calib = dict(delta_ms=delta_ms, M0=M0, S0=S0, lam_E=lam_E, U_init=U_init,
                 A60=sum((BETA * (1.0 - delta_ms)) ** k for k in range(1, 61)))
    # init stream (k=1)
    rng1 = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    Z = rng1.standard_normal(N_F)
    om = np.maximum(np.exp(0.5 * Z), 0.02)
    om = om / om.sum()
    Jf0 = largest_remainder(J0, om)
    Mf0 = largest_remainder(M0, om)
    Sf0 = largest_remainder(S0, om)
    theta = Jf0 / np.maximum(Mf0 + Sf0, 1)
    e_j = rng1.uniform(0.0, T_JM, size=J0)
    ab_j = rng1.standard_normal(J0)
    taste_j = rng1.gumbel(0.0, 1.0, size=(J0, N_F))
    tb_j = rng1.random(J0)
    ab_u = rng1.standard_normal(U_init)
    taste_u = rng1.gumbel(0.0, 1.0, size=(U_init, N_F))
    tb_u = rng1.random(U_init)
    # entrants stream (k=2)
    rng2 = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    n_ent = rng2.poisson(lam_E, size=T_STEPS)
    tot_ent = int(n_ent.sum())
    ab_e = rng2.standard_normal(tot_ent)
    taste_e = rng2.gumbel(0.0, 1.0, size=(tot_ent, N_F))
    tb_e = rng2.random(tot_ent)
    N = N_W0 + U_init + tot_ent
    # worker arrays: ids 0..J0-1 juniors, J0..N_W0-1 mids/seniors, then initial pool, then entrants by month
    status = np.full(N, ST_FUTURE, dtype=np.int8)
    firm = np.full(N, -1, dtype=np.int64)
    e = np.zeros(N)
    tenure = np.zeros(N, dtype=np.int64)
    ab = np.zeros(N)
    taste = np.zeros((N, N_F))
    tb = np.zeros(N)
    entry_month = np.full(N, -1, dtype=np.int64)
    status[:J0] = ST_JUN
    firm[:J0] = np.repeat(np.arange(N_F), Jf0)
    e[:J0] = e_j
    tenure[:J0] = np.floor(e_j).astype(np.int64)
    ab[:J0], taste[:J0], tb[:J0] = ab_j, taste_j, tb_j
    k = J0
    for f in range(N_F):
        status[k:k + Mf0[f]] = ST_MID
        firm[k:k + Mf0[f]] = f
        k += Mf0[f]
    for f in range(N_F):
        status[k:k + Sf0[f]] = ST_SEN
        firm[k:k + Sf0[f]] = f
        k += Sf0[f]
    assert k == N_W0
    status[N_W0:N_W0 + U_init] = ST_POOL
    ab[N_W0:N_W0 + U_init], taste[N_W0:N_W0 + U_init], tb[N_W0:N_W0 + U_init] = ab_u, taste_u, tb_u
    s0 = N_W0 + U_init
    ab[s0:], taste[s0:], tb[s0:] = ab_e, taste_e, tb_e
    entry_month[s0:] = np.repeat(np.arange(T_STEPS), n_ent)
    init = dict(status=status, firm=firm, e=e, tenure=tenure, Jf0=Jf0, Mf0=Mf0, Sf0=Sf0, theta=theta, N=N,
                U_init=U_init)
    # pre-drawn uniforms (k=3..6)
    rng3 = np.random.default_rng(np.random.SeedSequence([seed, 3]))
    rng4 = np.random.default_rng(np.random.SeedSequence([seed, 4]))
    rng5 = np.random.default_rng(np.random.SeedSequence([seed, 5]))
    rng6 = np.random.default_rng(np.random.SeedSequence([seed, 6]))
    L = np.array([su(rng6, 6.0, 9.0, 18.0) for _ in range(N)])
    pre = dict(
        usep=rng3.random((T_STEPS, N)), upoach=rng4.random((T_STEPS, N)),
        uexit=rng5.random((T_STEPS, N)), ums=rng5.random((T_STEPS, N)),
        L=L, ucomp=rng6.random(N), ab=ab, taste=taste, tb=tb, entry_month=entry_month,
    )
    bounds_ok = bounds_ok and bool(np.all((L >= 6) & (L <= 18)))
    return SeedCtx(seed, d, fd, init, pre, calib, bounds_ok)


# ----------------------------------------------------------------------------- policy
@dataclass(frozen=True)
class Policy:
    s: float
    cap: float
    claw: float
    vouch: float

    @property
    def pid(self) -> str:
        return f"s{int(round(self.s * 100)):02d}_k{int(self.cap)}_c{int(self.claw):02d}_v{int(self.vouch):02d}"

    @property
    def is_sq(self) -> bool:
        return self.s == 0 and self.claw == 0 and self.vouch == 0 and self.cap == 1.0


def policy_set() -> list[Policy]:
    ps = [Policy(0.0, 1.0, 0.0, 0.0), Policy(0.0, 1.0, 0.0, 12.0)]
    for s in (0.25, 0.5):
        for cap in (1.0, 2.0):
            for c in (0.0, 12.0, 24.0):
                for v in (0.0, 12.0):
                    ps.append(Policy(s, cap, c, v))
    return ps


def theta_c(claw: float) -> list[int]:
    c = int(claw)
    vals = {T_CR, max(c, T_CR)}
    if c >= 2:
        vals.add(c - 1)
    return sorted(vals)


# ----------------------------------------------------------------------------- one run (A.4)
def run(ctx: SeedCtx, pol: Policy, tau: float, scenario: str, *, deviation: int | None = None,
        audit: bool = False, delta_override: str | None = None, a_v_override: float | None = None) -> dict:
    d, fd, cal, init, pre = ctx.draws, ctx.firm, ctx.calib, ctx.init, ctx.pre
    w_J, h_sep, T_JM, T_MS = d["w_J"], d["h_sep"], d["T_JM"], d["T_MS"]
    span = d["span"]
    r_f = fd["r_f"].copy()
    a_v = d["a_v"] if a_v_override is None else a_v_override
    if scenario == "bandwidth_slack":
        r_f = np.full(N_F, 15.0)
        span = 4.0
    m_AI = 1.0 + fd["u_f"]
    p_f, w_Sf = fd["p_f"], fd["w_Sf"]
    c_rev = r_f * w_Sf / 160.0
    delta_ms = cal["delta_ms"]
    phi1 = MU * W_M / w_J

    def delta_t(t: int) -> float:
        if delta_override == "pre_ai":
            return 1.0
        if scenario in ("central", "bandwidth_slack"):
            return 1.0 + d["dE"]
        if scenario == "rate_cycle":
            return 1.0 + d["dE"] * max(0.0, 1.0 - t / 24.0)
        if scenario == "vendor_replacement_stress":
            return 1.0 - a_v
        raise ValueError(scenario)

    N = init["N"]
    status = init["status"].copy()
    firm = init["firm"].copy()
    e = init["e"].copy()
    tenure = init["tenure"].copy()
    credited = np.zeros(N, dtype=bool)
    cred_recv = np.zeros(N)
    vouchered = np.zeros(N, dtype=bool)
    completed = np.zeros(N, dtype=bool)
    spell = np.zeros(N, dtype=np.int64)
    train_start = np.full(N, -1, dtype=np.int64)
    train_end = np.full(N, -1, dtype=np.int64)
    dev_term = np.zeros(N, dtype=bool)  # terminated by the deviant: never re-credited by it
    ab, taste, tb, entry_month = pre["ab"], pre["taste"], pre["tb"], pre["entry_month"]
    usep, upoach, uexit, ums, Lv, ucomp = pre["usep"], pre["upoach"], pre["uexit"], pre["ums"], pre["L"], pre["ucomp"]
    theta = init["theta"]
    s, cap_k, claw, V = pol.s, pol.cap, pol.claw, pol.vouch
    fstar = int(np.argmax(init["Sf0"])) if deviation is not None else -1

    def counts(st):
        return np.bincount(firm[status == st], minlength=N_F)

    # accumulators
    J_tot = 0.0
    fund = 0.0
    Pi = np.zeros(N_F)
    U_disc = 0.0
    U_sum = 0
    surp_disc = tuition_disc = rev_disc = 0.0
    out_disc = 0.0
    credits_tot = clawback_tot = review_disc = 0.0
    hires = credited_hires = 0
    n_markets = n_block = 0
    audit_markets = audit_mismatch = 0
    exits_cum = 0
    viol = []
    ms36 = None
    cred_promoted = cred_lost = 0
    npv_ref = None
    zeta = None
    mech = AILaborDeferredAcceptance() if audit else None
    kk = np.arange(H_MYOPIC)
    surv = ((1.0 - h_sep) ** kk)[None, :] * (1.0 - p_f)[:, None] ** np.maximum(0, kk - T_TRAINED)[None, :]
    disc_k = BETA ** kk

    def npv(lam, cred, tau_):
        ek = kk[None, :] * lam[:, None]
        phi = PHI0 + (phi1 - PHI0) * np.minimum(ek / T_JM, 1.0)
        jun = ek < T_JM
        credit = s * cred[:, None] * (kk[None, :] < T_CR)
        pi_j = w_J * m_AI[:, None] * phi - w_J * (1.0 - credit) - c_rev[:, None] - tau_ * w_J
        pi_m = (MU - 1.0) * W_M - tau_ * W_M
        pi = np.where(jun, pi_j, pi_m)
        return (disc_k[None, :] * surv * pi).sum(axis=1)

    for t in range(T_STEPS):
        bt = BETA ** t
        # S1 mids/seniors
        ms = (status == ST_MID) | (status == ST_SEN)
        ex = ms & (uexit[t] < delta_ms)
        status[ex] = ST_EXIT
        exits_cum += int(ex.sum())
        pm = (status == ST_MID) & (ums[t] < 1.0 / T_MS)
        status[pm] = ST_SEN
        # S2 junior separations and poaching
        jun = status == ST_JUN
        sep = jun & (usep[t] < h_sep)
        cred_lost += int((sep & credited).sum())
        status[sep] = ST_POOL
        spell[sep] = 0
        credited[sep] = False
        firm[sep] = -1
        tenure[sep] = 0
        jun = status == ST_JUN
        cand = np.nonzero(jun & (tenure >= T_TRAINED) & (upoach[t] < p_f[np.where(jun, firm, 0)]))[0]
        if cand.size:
            Sf = counts(ST_SEN)
            Jf = counts(ST_JUN)
            spare = np.floor(span * Sf).astype(np.int64) - Jf
            for i in cand:
                f = firm[i]
                sp = spare.copy()
                sp[f] = np.iinfo(np.int64).min
                g = int(np.argmax(sp))
                if sp[g] <= 0:
                    continue
                if credited[i]:
                    cred_lost += 1
                firm[i] = g
                tenure[i] = 0
                credited[i] = False
                cred_recv[i] = 0.0
                spare[f] += 1
                spare[g] -= 1
        # S3 churn-mill terminations
        claw_f = np.zeros(N_F)
        if deviation is not None:
            term = (status == ST_JUN) & (firm == fstar) & credited & (tenure == deviation)
            idx = np.nonzero(term)[0]
            if idx.size:
                if deviation < claw:
                    claw_f[fstar] = cred_recv[idx].sum()
                cred_lost += idx.size
                status[idx] = ST_POOL
                spell[idx] = 0
                credited[idx] = False
                firm[idx] = -1
                tenure[idx] = 0
                cred_recv[idx] = 0.0
                dev_term[idx] = True
        # S4 accrual
        Sf = counts(ST_SEN)
        Jf = counts(ST_JUN)
        lam = np.where(Jf == 0, 1.0, np.minimum(1.0, span * Sf / np.maximum(Jf, 1)))
        jun = status == ST_JUN
        e[jun] += lam[firm[jun]]
        tenure[jun] += 1
        # S5 promotions
        pr = jun & (e >= T_JM)
        cred_promoted += int((pr & credited).sum())
        status[pr] = ST_MID
        credited[pr] = False
        # S6 pool: entrants, returning trainees, voucher enrollment
        status[(entry_month == t) & (status == ST_FUTURE)] = ST_POOL
        ret = (status == ST_TRAIN) & (train_end == t)
        if ret.any():
            ridx = np.nonzero(ret)[0]
            comp = ucomp[ridx] < np.minimum(1.0, V / Lv[ridx])
            ci = ridx[comp]
            e[ci] = np.minimum(e[ci] + OMEGA_V * Lv[ci], T_JM - 1.0)
            completed[ci] = True
            status[ridx] = ST_POOL
            spell[ridx] = 0
        if V > 0:
            enr = (status == ST_POOL) & (spell >= D_VOUCH) & ~vouchered
            if enr.any():
                status[enr] = ST_TRAIN
                vouchered[enr] = True
                train_start[enr] = t
                train_end[enr] = t + round_half_up(Lv[enr])
        # S7 posting
        Sf = counts(ST_SEN)
        Mf = counts(ST_MID)
        Jf = counts(ST_JUN)
        Cf = np.bincount(firm[(status == ST_JUN) & credited], minlength=N_F)
        capf = np.floor(cap_k * Sf).astype(np.int64)
        cred_flag = ((s > 0) & (Cf < capf)).astype(float)
        if t == 0:
            npv_ref = npv(lam, np.zeros(N_F), 0.0)
            zeta = max(0.5, (math.sqrt(3.0) / math.pi) * float(np.std(npv_ref)) / w_J)
        nv = npv(lam, cred_flag, tau)
        chi = 2.0 / (1.0 + np.exp(-(nv - npv_ref) / (zeta * w_J)))
        D = round_half_up(theta * (Mf + Sf) * delta_t(t) * chi)
        bw = np.floor(span * Sf).astype(np.int64)
        Vf = np.maximum(0, np.minimum(D, bw) - Jf)
        if deviation is not None:
            Vf[fstar] = max(int(Vf[fstar]), int(capf[fstar] - Cf[fstar]), 0)
        # S8 matching
        pool = np.nonzero(status == ST_POOL)[0]
        P = pool.size
        n_markets += 1
        if P > 0 and Vf.sum() > 0:
            q = np.log1p(span * Sf / np.maximum(Jf, 1))
            util = q[None, :] + taste[pool]
            util = np.where(Vf[None, :] > 0, util, -np.inf)
            z = ab[pool] + GAMMA_E * np.minimum(e[pool] / T_JM, 1.0) + GAMMA_V * completed[pool] + 1e-9 * tb[pool]
            a = serial_dictatorship(util, z, Vf)
            nb = blocking_pairs(util, z, Vf, a)
            if nb:
                n_block += 1
            if audit:
                audit_markets += 1
                firms_open = [f for f in range(N_F) if Vf[f] > 0]
                props = {f"w{pool[i]}": [f"f{f}" for f in sorted(firms_open, key=lambda f: (-util[i, f], f))]
                         for i in range(P)}
                zorder = np.lexsort((np.arange(P), -z))
                recv = {f"f{f}": [f"w{pool[i]}" for i in zorder] for f in firms_open}
                caps = {f"f{f}": int(Vf[f]) for f in firms_open}
                g_assign = mech.match(props, recv, caps)
                fast = {f"w{pool[i]}": (f"f{a[i]}" if a[i] >= 0 else None) for i in range(P)}
                if dict(g_assign) != fast or not mech.is_stable(g_assign):
                    audit_mismatch += 1
            # hires (S9)
            J_pre = Jf.copy()
            hired = np.nonzero(a >= 0)[0]
            if hired.size:
                if np.any(np.bincount(a[hired], minlength=N_F) > Vf):
                    viol.append(f"t{t}: hires exceed vacancies")
                order = hired[np.lexsort((np.arange(hired.size), -z[hired]))]
                for i_loc in order:
                    i = pool[i_loc]
                    f = int(a[i_loc])
                    status[i] = ST_JUN
                    firm[i] = f
                    tenure[i] = 0
                    spell[i] = 0
                    cred_recv[i] = 0.0
                    hires += 1
                    if s > 0 and Cf[f] < capf[f] and not (deviation is not None and f == fstar and dev_term[i]):
                        credited[i] = True
                        Cf[f] += 1
                        credited_hires += 1
                Jpost = counts(ST_JUN)
                comp_f = np.arange(N_F) != fstar
                if np.any((Jpost > np.maximum(bw, J_pre)) & comp_f):
                    viol.append(f"t{t}: compliant firm above its bandwidth target after hiring (vacancies)")
                hired_ids = pool[hired]
                newcred = np.bincount(firm[hired_ids[credited[hired_ids]]], minlength=N_F)
                if np.any((newcred > 0) & (Cf > capf)):
                    viol.append(f"t{t}: credited hires above the mentorship cap (credits)")
        # S10 accounting
        jun = status == ST_JUN
        Sf = counts(ST_SEN)
        Mf = counts(ST_MID)
        Jf = counts(ST_JUN)
        fj = firm[jun]
        ph = PHI0 + (phi1 - PHI0) * np.minimum(e[jun] / T_JM, 1.0)
        y = w_J * m_AI[fj] * (1.0 + AB_OUT * ab[jun]) * ph
        jsurp_f = np.bincount(fj, weights=y - w_J, minlength=N_F)
        rev_f = c_rev * np.minimum(Jf, np.floor(span * Sf))
        mspart = Mf * (MU - 1.0) * W_M + Sf * (MU - 1.0) * w_Sf
        surp_f = jsurp_f - rev_f + mspart
        paycr = jun & credited & (tenure < T_CR)
        cr_i = np.where(paycr, s * w_J, 0.0)
        cred_recv += cr_i
        credits_f = np.bincount(firm[paycr], weights=cr_i[paycr], minlength=N_F)
        credits_t = float(credits_f.sum())
        trainees = status == ST_TRAIN
        funded = trainees & ((t - train_start) < np.minimum(V, round_half_up(Lv)))
        tuition_t = KAPPA_V * w_J * int(funded.sum())
        payroll_f = w_J * Jf + W_M * Mf + w_Sf * Sf
        rev_t = tau * float(payroll_f.sum())
        clawback_t = float(claw_f.sum())
        out_t = credits_t + tuition_t - clawback_t
        U_t = int((status == ST_POOL).sum() + trainees.sum())
        surp_t = float(surp_f.sum())
        J_tot += bt * (surp_t - SC * U_t - tuition_t - LAMBDA_MCPF * rev_t)
        U_disc += bt * U_t
        U_sum += U_t
        surp_disc += bt * surp_t
        tuition_disc += bt * tuition_t
        rev_disc += bt * rev_t
        out_disc += bt * out_t
        fund += bt * (rev_t - out_t)
        credits_tot += credits_t
        clawback_tot += clawback_t
        review_disc += bt * float(rev_f.sum())
        Pi += bt * (surp_f + credits_f - tau * payroll_f - claw_f)
        spell[status == ST_POOL] += 1
        # headcount conservation
        n_emp = int(((status == ST_JUN) | (status == ST_MID) | (status == ST_SEN)).sum())
        n_entered = N_W0 + init["U_init"] + int((entry_month[entry_month >= 0] <= t).sum())
        if n_emp + U_t + exits_cum != n_entered:
            viol.append(f"t{t}: headcount {n_emp}+{U_t}+{exits_cum} != {n_entered}")
        if t == 35:
            ms36 = (Mf.sum() + Sf.sum()) / MS0
    Sf = counts(ST_SEN)
    Mf = counts(ST_MID)
    Jf = counts(ST_JUN)
    TV = cal["A60"] * float((Mf * (MU - 1.0) * W_M + Sf * (MU - 1.0) * w_Sf).sum())
    J_tot += BETA ** 60 * TV
    raw = dict(surp=surp_disc, U=U_disc, tuition=tuition_disc, rev=rev_disc, tvd=BETA ** 60 * TV)
    if deviation is None and clawback_tot != 0.0:
        viol.append("clawback in compliant run")
    if s == 0 and credits_tot != 0.0:
        viol.append("credits with s = 0")
    return dict(
        J=1e-6 * J_tot, pipeline=(Mf.sum() + Sf.sum()) / MS0, U_sum=U_sum, U_disc=U_disc,
        fund_outlay=1e-6 * out_disc, fund_balance=1e-6 * fund, ms36=ms36, jun60=Jf.sum() / J0,
        credited_hires=credited_hires, hires=hires, scarring=1e-6 * SC * U_disc, review=1e-6 * review_disc,
        clawback=1e-6 * clawback_tot, n_markets=n_markets, n_block=n_block, audit_markets=audit_markets,
        audit_mismatch=audit_mismatch, Pi=(1e-6 * Pi).tolist(), fstar=fstar, viol=viol,
        fund_identity=abs(fund - (rev_disc - out_disc)) <= 1e-6 * max(1.0, abs(fund)),
        cred_promoted=cred_promoted, cred_lost=cred_lost, zeta=zeta, surp=1e-6 * surp_disc,
        tuition=1e-6 * tuition_disc, rev=1e-6 * rev_disc, raw=raw,
    )


# ----------------------------------------------------------------------------- parallel helpers
_CTX: dict[int, SeedCtx] = {}


def ctx_for(seed: int) -> SeedCtx:
    if seed not in _CTX:
        _CTX[seed] = make_seed(seed)
    return _CTX[seed]


def _job(args):
    seed, pol, tau, scenario, kw = args
    return (seed, pol.pid, tau, scenario, kw.get("deviation")), run(ctx_for(seed), pol, tau, scenario, **kw)


class Runner:
    def __init__(self, workers: int):
        self.pool = Pool(workers) if workers > 1 else None
        self.workers = workers
        self.n_runs = 0

    def map(self, jobs):
        self.n_runs += len(jobs)
        if self.pool is None:
            return [_job(j) for j in jobs]
        return self.pool.map(_job, jobs, chunksize=max(1, len(jobs) // (self.workers * 4)))


def med(xs):
    return float(np.median(np.asarray(xs, dtype=float)))


def p90(xs):
    return float(np.quantile(np.asarray(xs, dtype=float), 0.9))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- main sweep
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="smoke test on few seeds (no output written)")
    args = ap.parse_args(argv)
    t_start = time.time()
    seeds = SEEDS if not args.quick else list(range(4))
    pilot = PILOT if not args.quick else [0, 1]
    sel = SEL if not args.quick else seeds
    screen = SCREEN if not args.quick else [0, 1]
    R = Runner(args.workers)
    anomalies: list[str] = []
    invariants: dict[str, bool] = {}
    pols = policy_set()
    SQ = pols[0]

    # ---- benchmark (A.12 runtime guard)
    tb0 = time.time()
    R.map([(sd, pols[2], 0.0, "central", {}) for sd in seeds[:20]] if not args.quick else [(0, SQ, 0.0, "central", {})])
    bench = (time.time() - tb0) / (20 if not args.quick else 1)
    projected_one_cpu = bench * args.workers * 5432 / 60.0 if args.workers > 1 else bench * 5432 / 60.0
    anomalies.append(f"[RUN BUDGET] benchmark 20 central runs: {bench:.3f} s wall per run on {args.workers} workers; "
                     f"projected <= {bench * 5432 / 60:.1f} min wall for the 5432-run bound "
                     f"({projected_one_cpu:.1f} min single-CPU equivalent; guard 20 min).")
    if bench * 5432 / 60.0 > 20.0:
        print("\n".join(anomalies))
        print("[STOP] projected sweep exceeds the 20 minute guard")
        return 1

    # ---- A.10 tau* bisection
    tau_star: dict[str, float] = {SQ.pid: 0.0}
    tau_feas: dict[str, int] = {SQ.pid: 1}
    conv_steps = []
    bis_blocks = [0, 0]
    for p in pols[1:]:
        cache: dict[float, float] = {}

        def F(tau, p=p, cache=cache):
            if tau not in cache:
                res = R.map([(sd, p, tau, "central", {}) for sd in pilot])
                bis_blocks[0] += sum(r["n_block"] for _, r in res)
                bis_blocks[1] += sum(r["n_markets"] for _, r in res)
                cache[tau] = med([r["fund_balance"] for _, r in res])
            return cache[tau]

        if F(TAU_LO) >= 0:
            tau_star[p.pid], tau_feas[p.pid] = 0.0, 1
            anomalies.append(f"[TAU {p.pid}] tau* = 0 (fund solvent without levy); F(0) = {F(TAU_LO):.4f} MUSD.")
        elif F(TAU_HI) < 0:
            tau_star[p.pid], tau_feas[p.pid] = TAU_HI, 0
            anomalies.append(f"[TAU-INFEASIBLE {p.pid}] F(0.03) = {F(TAU_HI):.4f} MUSD < 0.")
        else:
            r = bisect(F, TAU_LO, TAU_HI, target=0.0, tol=5e-4, max_iter=60, split=0.5)
            tau_star[p.pid], tau_feas[p.pid] = r.high, 1
            conv_steps.append(r.iterations)
            anomalies.append(f"[TAU {p.pid}] tau* = {r.high:.6f} (bracket [{r.low:.6f}, {r.high:.6f}], r.x = {r.x:.6f}, "
                             f"{r.iterations} iterations); F(tau*) = {F(r.high):.4f} MUSD (pilot median, seeds "
                             f"{pilot[0]}..{pilot[-1]}).")

    # ---- central 26 x 64
    res = R.map([(sd, p, tau_star[p.pid], "central", {}) for p in pols for sd in seeds])
    C: dict[str, dict[int, dict]] = {p.pid: {} for p in pols}
    for (sd, pid, _, _, _), r in res:
        C[pid][sd] = r

    def medsel(pid, key, ss=sel):
        return med([C[pid][s][key] for s in ss])

    objs = {"J_welfare_musd": "maximize", "pipeline_ratio_t60": "maximize",
            "unmatched_junior_months": "minimize", "fund_outlay_musd": "minimize"}
    keymap = {"J_welfare_musd": "J", "pipeline_ratio_t60": "pipeline", "unmatched_junior_months": "U_sum",
              "fund_outlay_musd": "fund_outlay"}

    def objvec(pid, ss):
        return {o: med([C[pid][s][keymap[o]] for s in ss]) for o in objs}

    sel_vals = [objvec(p.pid, sel) for p in pols]
    on_front_sel = dict(zip([p.pid for p in pols], pareto_mask(sel_vals, objs)))
    all_vals = [objvec(p.pid, seeds) for p in pols]
    on_front_all = dict(zip([p.pid for p in pols], pareto_mask(all_vals, objs)))

    # ---- churn screening (A.11), seeds 0..15
    def churn(p: Policy, ss):
        if p.s == 0:
            return {"dpi": 0.0, "dJ": 0.0, "theta": [], "per": {}}
        jobs = [(sd, p, tau_star[p.pid], "central", {"deviation": tt}) for tt in theta_c(p.claw) for sd in ss]
        out = R.map(jobs)
        per = {}
        for (sd, pid, _, _, tt), r in out:
            base = C[p.pid][sd]
            fs = r["fstar"]
            per.setdefault(tt, {"dpi": [], "dJ": [], "n_block": 0, "markets": 0})
            per[tt]["dpi"].append(r["Pi"][fs] - base["Pi"][fs])
            per[tt]["dJ"].append(r["J"] - base["J"])
            per[tt]["n_block"] += r["n_block"]
            per[tt]["markets"] += r["n_markets"]
            if r["viol"]:
                per[tt].setdefault("viol", []).extend(r["viol"])
        dpi = max(med(v["dpi"]) for v in per.values())
        dJ = max(med(v["dJ"]) for v in per.values())
        return {"dpi": dpi, "dJ": dJ, "theta": theta_c(p.claw), "per": per}

    screen_res = {p.pid: churn(p, screen) for p in pols[1:]}
    screen_pass = {pid: (v["dpi"] <= 0 and v["dJ"] <= 0) for pid, v in screen_res.items()}
    dev_blocks = sum(v2["n_block"] for v in screen_res.values() for v2 in v["per"].values())
    dev_markets = sum(v2["markets"] for v in screen_res.values() for v2 in v["per"].values())

    # ---- A.13 recommendation
    feas = [p for p in pols[1:] if tau_feas[p.pid] and screen_pass[p.pid] and medsel(p.pid, "pipeline") >= 1.0
            and on_front_sel[p.pid]]

    def rank_key(p):
        return (-round(medsel(p.pid, "J"), 6), -p.claw, p.cap, medsel(p.pid, "fund_outlay"), p.pid)

    if feas:
        best_J = max(medsel(p.pid, "J") for p in feas)
        tied = [p for p in feas if abs(medsel(p.pid, "J") - best_J) <= 1e-6 * abs(best_J)]
        x_rec = sorted(tied, key=lambda p: (-p.claw, p.cap, medsel(p.pid, "fund_outlay"), p.pid))[0]
        why = "argmax median J over Feas (seeds 0..31)"
    else:
        fallback = [p for p in pols[1:] if tau_feas[p.pid] and screen_pass[p.pid]] or pols[1:]
        x_rec = sorted(fallback, key=rank_key)[0]
        why = "Feas empty; fallback argmax J over tau-feasible, churn-screen-passing policies"
    x_J = max(pols, key=lambda p: (medsel(p.pid, "J"), p.pid))
    anomalies.append(f"[DECISION] Feas = {[p.pid for p in feas]}; x_rec = {x_rec.pid} ({why}); x_J = {x_J.pid} "
                     f"(max median J in central over all 26, seeds 0..31).")

    # ---- CLAIM-2 on x_rec, all seeds
    claim2 = churn(x_rec, seeds) if x_rec.s > 0 else {"dpi": 0.0, "dJ": 0.0, "theta": [], "per": {}}
    dev_blocks += sum(v["n_block"] for v in claim2["per"].values())
    dev_markets += sum(v["markets"] for v in claim2["per"].values())

    # ---- other scenarios on the comparison set
    comp = []
    for p in (SQ, x_rec, x_J, pols[1]):
        if p not in comp:
            comp.append(p)
    arms: dict[str, dict[str, dict[int, dict]]] = {}
    for sc in SCENARIOS[1:]:
        out = R.map([(sd, p, tau_star[p.pid], sc, {}) for p in comp for sd in seeds])
        arms[sc] = {p.pid: {} for p in comp}
        for (sd, pid, _, _, _), r in out:
            arms[sc][pid][sd] = r

    # ---- pre-AI calibration (A.15)
    cal_out = [run(ctx_for(sd), SQ, 0.0, "central", delta_override="pre_ai") for sd in pilot]
    R.n_runs += len(cal_out)
    cal_j = med([r["jun60"] for r in cal_out])
    cal_ms = med([r["pipeline"] for r in cal_out])
    invariants["pre_ai_calibration"] = 0.90 <= cal_j <= 1.10 and 0.90 <= cal_ms <= 1.10
    cr = C[x_rec.pid]
    comp_share = (sum(r["cred_promoted"] for r in cr.values())
                  / max(1, sum(r["cred_promoted"] + r["cred_lost"] for r in cr.values())))
    anomalies.append(f"[CALIBRATION] pre-AI SQ (Delta = 1, seeds {pilot[0]}..{pilot[-1]}): median junior stock t60/t0 = "
                     f"{cal_j:.3f}, MS60/MS0 = {cal_ms:.3f} (band [0.90, 1.10]) -> "
                     f"{'PASS' if invariants['pre_ai_calibration'] else 'FAIL'}; credited apprentices of x_rec promoted "
                     f"vs lost before promotion: completion share {comp_share:.3f} (apprenticeship_completion_rate "
                     f"[0.35, 0.50], diagnostic only; censored at t = 60).")

    # ---- generic-match audit: central, pilot seeds, SQ and x_rec, all months
    aud = [run(ctx_for(sd), p, tau_star[p.pid], "central", audit=True) for p in (SQ, x_rec) for sd in pilot]
    R.n_runs += len(aud)
    audit_markets = sum(r["audit_markets"] for r in aud)
    audit_total = sum(r["n_markets"] for r in aud)
    audit_mismatch = sum(r["audit_mismatch"] for r in aud)
    # determinism: audit runs must equal the stored central runs bitwise on J
    det_ok = all(r["J"] == C[p.pid][sd]["J"] and r["U_sum"] == C[p.pid][sd]["U_sum"]
                 for r, (p, sd) in zip(aud, [(p, sd) for p in (SQ, x_rec) for sd in pilot]))

    # ---- echo-chamber guard: a_v replaced leaves non-vendor arms unchanged
    echo_ok = True
    for sd in pilot[:2]:
        for sc in ("central", "rate_cycle", "bandwidth_slack"):
            for av in (0.70, 0.90):
                r1 = run(ctx_for(sd), x_rec, tau_star[x_rec.pid], sc, a_v_override=av)
                r0 = C[x_rec.pid][sd] if sc == "central" else arms[sc][x_rec.pid][sd]
                R.n_runs += 1
                echo_ok &= (r1["J"] == r0["J"] and r1["U_sum"] == r0["U_sum"] and r1["pipeline"] == r0["pipeline"])
    calib_rec_av = True  # calibration run never reads a_v (delta_override pre_ai)

    # ---- invariants over every stored run
    all_runs = [r for pid in C for r in C[pid].values()] + \
               [r for sc in arms for pid in arms[sc] for r in arms[sc][pid].values()] + cal_out + aud
    viol = [v for r in all_runs for v in r["viol"]]
    for v in screen_res.values():
        for v2 in v["per"].values():
            viol += v2.get("viol", [])
    viol_headcount = [v for v in viol if "headcount" in v]
    viol_market = [v for v in viol if "vacancies" in v]
    viol_credit = [v for v in viol if "credits" in v]
    viol_claw = [v for v in viol if "clawback" in v]
    invariants["headcount"] = not viol_headcount
    invariants["market_feasibility"] = not viol_market
    invariants["credit_accounting"] = not viol_credit
    invariants["clawback_accounting"] = not viol_claw
    fund_ok = all(r["fund_identity"] for r in all_runs) and all(0 <= v <= 0.03 for v in tau_star.values())
    fund_ok &= all(C[SQ.pid][sd]["fund_outlay"] == 0 for sd in seeds)
    invariants["fund_identity_and_solvency"] = fund_ok
    # shadow-cost linear identity on one seed
    sc_ok = SC >= 7500.0
    for r0 in (C[SQ.pid][seeds[0]], C[x_rec.pid][seeds[0]]):
        rw = r0["raw"]
        for scv in (SC_LOW, SC_HIGH):
            j_lin = r0["J"] + (SC - scv) * 1e-6 * rw["U"]
            j_dir = 1e-6 * (rw["surp"] - scv * rw["U"] - rw["tuition"] - LAMBDA_MCPF * rw["rev"] + rw["tvd"])
            sc_ok &= abs(j_lin - j_dir) <= 1e-9
    invariants["shadow_cost"] = sc_ok
    invariants["echo_chamber_guard"] = echo_ok and calib_rec_av
    invariants["bounds"] = all(ctx_for(sd).bounds_ok for sd in seeds) and all(
        0 <= p.s <= 0.5 and 1 <= p.cap <= 4 and 0 <= p.claw <= 24 and 0 <= p.vouch <= 18 for p in pols)
    invariants["determinism"] = det_ok
    for k, v in invariants.items():
        anomalies.append(f"[CODE {k}] {'PASS' if v else 'FAIL'}")
    if viol:
        anomalies.append(f"[CODE violations] {len(viol)} violations, first: {viol[:3]}")

    # ---- CLAIM-1
    blocks = sum(r["n_block"] for r in all_runs) + dev_blocks + bis_blocks[0]
    markets = sum(r["n_markets"] for r in all_runs) + dev_markets + bis_blocks[1]
    c1_pass = blocks == 0 and audit_mismatch == 0 and audit_markets > 0
    anomalies.append(
        f"[CLAIM-1 all_seed_periods] {'PASS' if c1_pass else 'FAIL'}: blocking-pair markets = {blocks} of {markets} "
        f"checked (bisection, central, arms, churn deviations, calibration and audit runs); generic match equals fast "
        f"path on {audit_markets - audit_mismatch} of {audit_markets} non-trivial audit markets "
        f"({audit_total} audit seed-months; trivial markets have no seeker or no vacancy).")

    # ---- CLAIM-2
    if x_rec.s > 0:
        c2_pass = claim2["dpi"] <= 0 and claim2["dJ"] <= 0
        detail = "; ".join(f"tau_term {tt}: median dPayoff {med(v['dpi']):.4f}, median dJ {med(v['dJ']):.4f}"
                           for tt, v in sorted(claim2["per"].items()))
        anomalies.append(
            f"[CLAIM-2 firm_payoff,planner_J] {'PASS' if c2_pass else 'FAIL'}: x_rec={x_rec.pid}, "
            f"f*=argmax S_f0 per seed, Theta={claim2['theta']}; max median dPayoff = "
            f"{claim2['dpi']:.4f} MUSD {'<=' if claim2['dpi'] <= 0 else '>'} 0; max median dJ = {claim2['dJ']:.4f} MUSD "
            f"{'<=' if claim2['dJ'] <= 0 else '>'} 0; {len(seeds)} of {len(seeds)} seeds per tau_term ({detail}).")
    else:
        c2_pass = True
        anomalies.append(f"[CLAIM-2 firm_payoff,planner_J] PASS: x_rec={x_rec.pid} pays no credit "
                         f"(apprenticeship_wage_credit_share = 0), so a churn mill earns no subsidy; dPayoff = dJ = 0.")

    # ---- CLAIM-3
    ratio = med([C[x_rec.pid][sd]["pipeline"] for sd in seeds])
    diffs = paired_differences({sd: C[x_rec.pid][sd]["J"] for sd in seeds}, {sd: C[SQ.pid][sd]["J"] for sd in seeds})
    ci = paired_ci(diffs, level=0.90, method="empirical")
    cib = paired_ci(diffs, level=0.90, method="bootstrap", n_boot=2000, seed=0)
    c3_pass = ratio >= 1.0 and ci.lower > 0
    anomalies.append(
        f"[CLAIM-3 pipeline_t60,J_ci] {'PASS' if c3_pass else 'FAIL'}: x_rec={x_rec.pid}; median MS60/MS0 = {ratio:.4f} "
        f"{'>=' if ratio >= 1.0 else '<'} 1.0; 90% paired CI (empirical) of J(x_rec)-J(SQ) = [{ci.lower:.3f}, "
        f"{ci.upper:.3f}] MUSD with lower {'>' if ci.lower > 0 else '<='} 0 ({len(seeds)} seeds); bootstrap "
        f"[{cib.lower:.3f}, {cib.upper:.3f}].")
    for label, scv in (("SC_low", SC_LOW), ("SC_high", SC_HIGH)):
        dd = {sd: diffs[sd] + (SC - scv) * 1e-6 * (C[x_rec.pid][sd]["U_disc"] - C[SQ.pid][sd]["U_disc"]) for sd in seeds}
        c = paired_ci(dd, level=0.90, method="empirical")
        anomalies.append(f"[SC-SENSITIVITY] {label} = {scv:.1f}: 90% empirical paired CI of J(x_rec)-J(SQ) = "
                         f"[{c.lower:.3f}, {c.upper:.3f}] MUSD.")

    # ---- additionality and arms
    for p in comp[1:]:
        if p.s > 0:
            add = med([(C[p.pid][sd]["hires"] - C[SQ.pid][sd]["hires"]) / max(1, C[p.pid][sd]["credited_hires"])
                       for sd in seeds])
            anomalies.append(f"[ADDITIONALITY {p.pid}] median (hires(p) - hires(SQ)) / credited hires = {add:.3f}.")
    for sc in arms:
        for p in comp:
            rr = arms[sc][p.pid]
            sq = arms[sc][SQ.pid]
            anomalies.append(
                f"[ARM {sc}] {p.pid}: median pipeline {med([rr[s]['pipeline'] for s in seeds]):.3f}; median J - J(SQ) = "
                f"{med([rr[s]['J'] - sq[s]['J'] for s in seeds]):.3f} MUSD; fund balance median "
                f"{med([rr[s]['fund_balance'] for s in seeds]):.3f}, p10 "
                f"{float(np.quantile([rr[s]['fund_balance'] for s in seeds], 0.1)):.3f} MUSD.")
    for p in pols:
        if p.s == 0 and p.pid != SQ.pid:
            anomalies.append(f"[CHURN {p.pid}] apprenticeship_wage_credit_share = 0: no credit to churn; churn metrics "
                             f"reported as 0.")

    # ---- results
    def entry(p: Policy, store: dict, scenario: str, pid_label: str, churn_vals):
        ss = seeds
        vals = {
            "J_welfare_musd": [store[s]["J"] for s in ss],
            "pipeline_ratio_t60": [store[s]["pipeline"] for s in ss],
            "unmatched_junior_months": [store[s]["U_sum"] for s in ss],
            "fund_outlay_musd": [store[s]["fund_outlay"] for s in ss],
            "ms_ratio_t36": [store[s]["ms36"] for s in ss],
            "junior_stock_ratio_t60": [store[s]["jun60"] for s in ss],
            "fund_balance_musd": [store[s]["fund_balance"] for s in ss],
            "credited_hires": [store[s]["credited_hires"] for s in ss],
            "total_hires": [store[s]["hires"] for s in ss],
            "scarring_cost_musd": [store[s]["scarring"] for s in ss],
            "review_cost_musd": [store[s]["review"] for s in ss],
            "clawback_musd": [store[s]["clawback"] for s in ss],
            "blocking_pair_markets": [store[s]["n_block"] for s in ss],
        }
        metrics = {k: med(v) for k, v in vals.items()}
        m90 = {k: p90(v) for k, v in vals.items()}
        metrics.update(tau_star=tau_star[p.pid], tau_feasible=float(tau_feas[p.pid]),
                       on_frontier=float(on_front_all[p.pid]) if scenario == "central" else 0.0,
                       on_frontier_sel=float(on_front_sel[p.pid]) if scenario == "central" else 0.0,
                       churn_max_dpayoff_musd=float(churn_vals["dpi"]), churn_max_dJ_musd=float(churn_vals["dJ"]))
        return {"policy_id": pid_label,
                "levers": {"apprenticeship_wage_credit_share": p.s, "senior_mentorship_ratio_cap": p.cap,
                           "clawback_retention_months": p.claw, "voucher_retraining_months": p.vouch,
                           "training_levy_rate": tau_star[p.pid]},
                "metrics": metrics, "metrics_p90": m90, "scenario": scenario}

    # weighted score over the 26 central medians
    med64 = {p.pid: objvec(p.pid, seeds) for p in pols}
    ws = {}
    for o, dirn in objs.items():
        lo = min(v[o] for v in med64.values())
        hi = max(v[o] for v in med64.values())
        for pid, v in med64.items():
            x = 0.5 if hi == lo else (v[o] - lo) / (hi - lo)
            ws[pid] = ws.get(pid, 0.0) + {"J_welfare_musd": 0.5, "pipeline_ratio_t60": 0.2,
                                          "unmatched_junior_months": 0.2, "fund_outlay_musd": 0.1}[o] * (
                x if dirn == "maximize" else 1.0 - x)
    frontier = []
    included = []
    for p in pols:
        if on_front_all[p.pid] or p in (SQ, x_rec):
            ch = screen_res.get(p.pid, {"dpi": 0.0, "dJ": 0.0}) if p != x_rec else claim2
            e_ = entry(p, C[p.pid], "central", p.pid, ch)
            e_["metrics"]["weighted_score"] = ws[p.pid]
            frontier.append(e_)
            included.append(p.pid)
    for sc in arms:
        for p in comp:
            e_ = entry(p, arms[sc][p.pid], sc, f"{p.pid}@{sc}", {"dpi": 0.0, "dJ": 0.0})
            e_["metrics"]["weighted_score"] = 0.0
            frontier.append(e_)
    anomalies.append(f"[FRONTIER] central Pareto frontier (64-seed medians): {[p.pid for p in pols if on_front_all[p.pid]]}; "
                     f"selection frontier (seeds 0..31): {[p.pid for p in pols if on_front_sel[p.pid]]}.")
    for p in pols:
        m = med64[p.pid]
        anomalies.append(f"[POLICY {p.pid}] median J {m['J_welfare_musd']:.2f} MUSD, pipeline {m['pipeline_ratio_t60']:.3f}, "
                         f"unmatched {m['unmatched_junior_months']:.0f} junior-months, outlay {m['fund_outlay_musd']:.2f} MUSD, "
                         f"tau* {tau_star[p.pid]:.5f}, churn screen {'pass' if screen_pass.get(p.pid, True) else 'fail'} "
                         f"(max median dPayoff {screen_res.get(p.pid, {'dpi': 0})['dpi']:.4f}, dJ "
                         f"{screen_res.get(p.pid, {'dJ': 0})['dJ']:.4f}).")
    elapsed = time.time() - t_start
    anomalies.append(f"[RUN BUDGET] {R.n_runs} runs of 60 months in {elapsed / 60:.1f} min wall on {args.workers} workers.")
    inv_ok = all(invariants.values())
    if not inv_ok:
        anomalies.append("[CODE] at least one non-claim invariant failed; see the [CODE ...] lines.")
    if args.quick:
        print("\n".join(anomalies))
        return 0
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    except OSError:
        sha = "unknown"
    out = {
        "run_id": f"iter_{ITER}",
        "invariants_passed": bool(inv_ok),
        "convergence_step_median": float(np.median(conv_steps)) if conv_steps else 0.0,
        "pareto_frontier": frontier,
        "anomalies": anomalies,
        "spec_sha256": sha256(SPEC_PATH),
        "seeds_run": seeds,
        "n_runs": R.n_runs,
        "code_ref": f"domains/{DOMAIN}/pipelines/sim/sim_iter_{ITER}.py@{sha}",
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("\n".join(anomalies))
    print(f"wrote {OUT_PATH.relative_to(REPO)} in {elapsed / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
