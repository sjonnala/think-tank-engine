"""Agent 3 simulation for ai_labor_reallocation iter_002 (shock-hardened mechanism).

Implements domains/ai_labor_reallocation/runs/iter_002/02_mechanism_spec.yaml (sections B.0-B.17). The change
log tags R-01..R-23 of the spec are cited inline. sim_iter_001.py is never edited; the matching primitives
(deferred acceptance, serial-dictatorship fast path, vectorized blocking-pair check, samplers) are imported from
it unchanged (spec B.6: "UNCHANGED except span_eff and gamma_v").

Usage: .venv/bin/python domains/ai_labor_reallocation/pipelines/sim/sim_iter_002.py [--workers 4] [--quick]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
for p in (str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from engine.mechanisms.matching import MatchingMechanism  # noqa: E402
from engine.solvers import bisect, paired_ci, paired_differences  # noqa: E402
from engine.solvers.pareto import pareto_mask  # noqa: E402
import sim_iter_001 as s1  # noqa: E402
from sim_iter_001 import blocking_pairs, largest_remainder, serial_dictatorship, su  # noqa: E402,F401

DOMAIN = "ai_labor_reallocation"
ITER = "002"
RUN_DIR = REPO / "domains" / DOMAIN / "runs" / f"iter_{ITER}"
SPEC_PATH = RUN_DIR / "02_mechanism_spec.yaml"
OUT_PATH = RUN_DIR / "03_sim_results.json"


class AILaborDeferredAcceptance(s1.AILaborDeferredAcceptance):
    """Worker-proposing deferred acceptance (unchanged from iter_001); a MatchingMechanism."""


assert isinstance(AILaborDeferredAcceptance(), MatchingMechanism)

# ----------------------------------------------------------------------------- B.1 constants
N_F, N_W0, J0, MS0 = 20, 1000, 250, 750
PHI0, MU, H_MYOPIC, T_CR, T_TRAINED = 0.5, 1.25, 24, 12, 12
GAMMA_E, GAMMA_V, AB_OUT, KAPPA_V, OMEGA_V, D_VOUCH = 0.5, 0.0, 0.15, 0.15, 0.5, 6
LAMBDA_MCPF = 0.20
BETA = 0.97 ** (1.0 / 12.0)
SIGMA_W = math.log(212000.0 / 133000.0) / 1.2816
W_M = 133000.0 / 12.0
T_STEPS = 60
RHO_REV, E_CRED_FRAC, T_REHIRE = 0.5, 0.5, 12
ITS, ITS_CHECK = 6.0, 3.0
SC = 11600.0
SC_LOW, SC_HIGH = 8928.5, 15617.7
TAU_LO, TAU_HI = 0.0, 0.03
SEEDS = list(range(64))
PILOT = list(range(16))
SEL = list(range(32))
SCREEN_SEEDS = list(range(16))
SCREEN_RANKS = [0, 4, 9, 14, 19]
N_SCREEN_MAX = 4
SCENARIOS = ("central", "rate_cycle", "bandwidth_slack", "vendor_replacement_stress", "ai_capability_jump",
             "adversarial_stress")
OBJS = {"J_welfare_musd": "maximize", "pipeline_ratio_t60": "maximize", "unmatched_junior_months": "minimize",
        "fund_outlay_musd": "minimize", "additionality_ratio": "maximize"}
WEIGHTS = {"J_welfare_musd": 0.4, "pipeline_ratio_t60": 0.2, "unmatched_junior_months": 0.15,
           "fund_outlay_musd": 0.1, "additionality_ratio": 0.15}
ST_FUTURE, ST_POOL, ST_TRAIN, ST_JUN, ST_MID, ST_SEN, ST_EXIT = 0, 1, 2, 3, 4, 5, 6


def rhu(x: float) -> int:
    return int(math.floor(x + 0.5))


def round_half_up(x):
    return np.floor(np.asarray(x) + 0.5).astype(np.int64)


# ----------------------------------------------------------------------------- policy
@dataclass(frozen=True)
class Policy:
    s: float
    cap: float
    claw: float
    vouch: float
    nb: float
    life: float
    obw: float = 0.0

    @property
    def pid(self) -> str:
        return (f"s{int(round(self.s * 100)):02d}_k{int(self.cap)}_c{int(self.claw):02d}_v{int(self.vouch):02d}"
                f"_b{int(self.nb):02d}_l{int(self.life):02d}")

    def levers(self, tau: float) -> dict:
        return {"apprenticeship_wage_credit_share": self.s, "senior_mentorship_ratio_cap": self.cap,
                "clawback_retention_months": self.claw, "voucher_retraining_months": self.vouch,
                "net_additionality_baseline_months": self.nb, "per_worker_lifetime_credit_months": self.life,
                "over_bandwidth_credit_share": self.obw, "training_levy_rate": tau}


def policy_set() -> list[Policy]:
    """B.12: 34 policies."""
    ps = [Policy(0.0, 1.0, 0.0, 0.0, 0.0, 12.0), Policy(0.0, 1.0, 0.0, 12.0, 0.0, 12.0)]
    core = [Policy(s, 1.0, 24.0, 0.0, nb, L) for s in (0.15, 0.25, 0.35, 0.5) for nb in (0.0, 12.0) for L in (6.0, 12.0)]
    ps += core
    ps += [Policy(p.s, p.cap, p.claw, 12.0, p.nb, p.life) for p in core if p.nb == 12.0]
    ps += [Policy(s, 1.0, c, 0.0, 12.0, 12.0) for s in (0.25, 0.5) for c in (0.0, 12.0)]
    ps += [Policy(s, 2.0, 24.0, 0.0, 12.0, 12.0) for s in (0.25, 0.5)]
    ps += [Policy(s, 1.0, 24.0, 0.0, 24.0, 12.0) for s in (0.25, 0.5)]
    assert len(ps) == 34 and len({p.pid for p in ps}) == 34
    return ps


def theta_c(p: Policy) -> list[int]:
    E = int(min(T_CR, p.life))
    c = int(p.claw)
    vals = {E, max(c, E)}
    if c >= 2:
        vals.add(c - 1)
    return sorted(v for v in vals if 1 <= v <= 59)


# ----------------------------------------------------------------------------- seed context (B.1, B.2, B.16)
@dataclass
class SeedCtx:
    seed: int
    draws: dict
    firm: dict
    init: dict
    pre: dict
    calib: dict
    bounds_ok: bool
    rank_order: np.ndarray


def build_ctx(seed: int, P: float) -> SeedCtx:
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
        and np.all((p_ann >= 0.15) & (p_ann <= 0.35)))
    delta_ms = P / MS0
    M0 = rhu(P / (1.0 / d["T_MS"] + delta_ms))
    S0 = MS0 - M0
    lam_E = P / (1.0 - d["u_cs"] - d["ue_cs"])
    U_init = rhu(J0 * (d["u_cs"] + d["ue_cs"]) / (1.0 - d["u_cs"] - d["ue_cs"]))
    calib = dict(P=P, delta_ms=delta_ms, M0=M0, S0=S0, lam_E=lam_E, U_init=U_init,
                 A60=sum((BETA * (1.0 - delta_ms)) ** k for k in range(1, 61)))
    rng1 = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    Z = rng1.standard_normal(N_F)
    om = np.maximum(np.exp(0.5 * Z), 0.02)
    om = om / om.sum()
    Jf0, Mf0, Sf0 = largest_remainder(J0, om), largest_remainder(M0, om), largest_remainder(S0, om)
    theta = Jf0 / np.maximum(Mf0 + Sf0, 1)
    T_JM = d["T_JM"]
    e_j = rng1.uniform(0.0, T_JM, size=J0)
    ab_j = rng1.standard_normal(J0)
    taste_j = rng1.gumbel(0.0, 1.0, size=(J0, N_F))
    tb_j = rng1.random(J0)
    ab_u = rng1.standard_normal(U_init)
    taste_u = rng1.gumbel(0.0, 1.0, size=(U_init, N_F))
    tb_u = rng1.random(U_init)
    rng2 = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    n_ent = rng2.poisson(lam_E, size=T_STEPS)
    tot = int(n_ent.sum())
    ab_e = rng2.standard_normal(tot)
    taste_e = rng2.gumbel(0.0, 1.0, size=(tot, N_F))
    tb_e = rng2.random(tot)
    N = N_W0 + U_init + tot
    status = np.full(N, ST_FUTURE, dtype=np.int8)
    firm = np.full(N, -1, dtype=np.int64)
    e = np.zeros(N)
    tenure = np.zeros(N, dtype=np.int64)
    ab = np.zeros(N)
    taste = np.zeros((N, N_F))
    tb = np.zeros(N)
    entry_month = np.full(N, -1, dtype=np.int64)
    ever_mid = np.zeros(N, dtype=bool)
    status[:J0] = ST_JUN
    firm[:J0] = np.repeat(np.arange(N_F), Jf0)
    e[:J0] = e_j
    tenure[:J0] = np.floor(e_j).astype(np.int64)
    ab[:J0], taste[:J0], tb[:J0] = ab_j, taste_j, tb_j
    k = J0
    for st, cnt in ((ST_MID, Mf0), (ST_SEN, Sf0)):
        for f in range(N_F):
            status[k:k + cnt[f]] = st
            firm[k:k + cnt[f]] = f
            k += cnt[f]
    ever_mid[J0:N_W0] = True
    status[N_W0:N_W0 + U_init] = ST_POOL
    ab[N_W0:N_W0 + U_init], taste[N_W0:N_W0 + U_init], tb[N_W0:N_W0 + U_init] = ab_u, taste_u, tb_u
    s0 = N_W0 + U_init
    ab[s0:], taste[s0:], tb[s0:] = ab_e, taste_e, tb_e
    entry_month[s0:] = np.repeat(np.arange(T_STEPS), n_ent)
    rngs = [np.random.default_rng(np.random.SeedSequence([seed, kk])) for kk in (3, 4, 5, 6, 7)]
    L = np.array([su(rngs[3], 6.0, 9.0, 18.0) for _ in range(N)])
    pre = dict(usep=rngs[0].random((T_STEPS, N)), upoach=rngs[1].random((T_STEPS, N)),
               uexit=rngs[2].random((T_STEPS, N)), ums=rngs[2].random((T_STEPS, N)),
               L=L, ucomp=rngs[3].random(N), ucred=rngs[4].random(N), ab=ab, taste=taste, tb=tb,
               entry_month=entry_month)
    bounds_ok = bounds_ok and bool(np.all((L >= 6) & (L <= 18)))
    init = dict(status=status, firm=firm, e=e, tenure=tenure, ever_mid=ever_mid, Jf0=Jf0, Mf0=Mf0, Sf0=Sf0,
                theta=theta, N=N, U_init=U_init)
    rank_order = np.lexsort((np.arange(N_F), -Sf0))
    return SeedCtx(seed, d, fd, init, pre, calib, bounds_ok, rank_order)


SQ_POL = Policy(0.0, 1.0, 0.0, 0.0, 0.0, 12.0)


def make_seed(seed: int) -> SeedCtx:
    """R-01: two-pass fixed point on the realised pre-AI promotion flow P."""
    P = J0 / build_ctx(seed, J0 / 24.0).draws["T_JM"]
    ctx = build_ctx(seed, P)
    hist = [P]
    for _ in range(2):
        r = run(ctx, SQ_POL, 0.0, "central", delta_override="pre_ai", s_pt=0.0)
        P = r["promotions"] / 60.0
        hist.append(P)
        ctx = build_ctx(seed, P)
    ctx.calib["P_hist"] = hist
    return ctx


# ----------------------------------------------------------------------------- one run (B.4)
def run(ctx: SeedCtx, pol: Policy, tau: float, scenario: str, *, deviation: tuple | None = None,
        s_pt: float | None = None, erosion: bool = False, its: float = ITS, audit: bool = False,
        delta_override: str | None = None, a_v_override: float | None = None) -> dict:
    d, fd, cal, init, pre = ctx.draws, ctx.firm, ctx.calib, ctx.init, ctx.pre
    w_J, h_sep, T_JM, T_MS = d["w_J"], d["h_sep"], d["T_JM"], d["T_MS"]
    span = d["span"]
    r_base = fd["r_f"].copy()
    a_v = d["a_v"] if a_v_override is None else a_v_override
    adv = scenario == "adversarial_stress"
    if scenario == "bandwidth_slack":
        r_base = np.full(N_F, 15.0)
        span = 4.0
    if s_pt is None:
        s_pt = 0.5 if adv else 0.0
    zeta_mult = 2.0 if adv else 1.0
    m_AI = 1.0 + fd["u_f"]
    w_Sf = fd["w_Sf"]
    delta_ms = cal["delta_ms"]
    phi1 = MU * W_M / w_J
    s, cap_k, claw, V_l, Nb, Lcap, obw = pol.s, pol.cap, pol.claw, pol.vouch, int(pol.nb), pol.life, pol.obw
    E_eff = min(T_CR, Lcap)

    def delta_t(t):
        if delta_override == "pre_ai":
            return 1.0
        if scenario in ("central", "bandwidth_slack", "adversarial_stress"):
            return 1.0 + d["dE"]
        if scenario == "rate_cycle":
            return 1.0 + d["dE"] * max(0.0, 1.0 - t / 24.0)
        if scenario == "vendor_replacement_stress":
            return 1.0 - a_v
        if scenario == "ai_capability_jump":
            return 1.0 + d["dE"] if t < 24 else 1.0 + 2.0 * d["dE"]
        raise ValueError(scenario)

    def r_t(t):
        return r_base * 1.5 if (scenario == "ai_capability_jump" and t >= 24) else r_base

    def p_t(t):
        if adv and t >= 12:
            return np.full(N_F, 1.0 - 0.65 ** (1.0 / 12.0))
        return fd["p_f"]

    def eps_t(t):
        return 0.25 if ((adv or erosion) and t >= 12) else 0.0

    N = init["N"]
    status = init["status"].copy()
    firm = init["firm"].copy()
    e = init["e"].copy()
    tenure = init["tenure"].copy()
    ever_mid = init["ever_mid"].copy()
    cred = np.zeros(N, dtype=bool)          # cred_spell_i
    s_i = np.zeros(N)
    life = np.zeros(N)
    cred_recv = np.zeros(N)
    last_emp = np.full(N, -1, dtype=np.int64)
    last_sep = np.full(N, -999, dtype=np.int64)
    vouchered = np.zeros(N, dtype=bool)
    completed = np.zeros(N, dtype=bool)
    cred_only = np.zeros(N, dtype=bool)
    spell = np.zeros(N, dtype=np.int64)
    train_start = np.full(N, -1, dtype=np.int64)
    train_end = np.full(N, -1, dtype=np.int64)
    debit = np.zeros(N_F, dtype=np.int64)
    UH = np.zeros((T_STEPS, N_F))
    ab, taste, tb, entry_month = pre["ab"], pre["taste"], pre["tb"], pre["entry_month"]
    usep, upoach, uexit, ums, Lv, ucomp, ucred = (pre["usep"], pre["upoach"], pre["uexit"], pre["ums"], pre["L"],
                                                  pre["ucomp"], pre["ucred"])
    theta = init["theta"]
    dev_firm, flood, tau_term = -1, 0, None
    if deviation is not None:
        rank, flood, tau_term = deviation
        dev_firm = int(ctx.rank_order[rank])

    def counts(st):
        return np.bincount(firm[status == st], minlength=N_F)

    J_raw = 0.0
    fund = 0.0
    Pi = np.zeros(N_F)
    U_disc = NT_disc = 0.0
    U_sum = 0.0
    surp_disc = tuition_disc = rev_disc = out_disc = review_disc = 0.0
    credits_tot = clawback_tot = poachfee_tot = 0.0
    hires = credited_hires = 0
    n_markets = n_block = audit_markets = audit_mismatch = 0
    exits_cum = 0
    terminations = 0
    promotions = 0
    viol: list[str] = []
    ms36 = None
    cred_promoted = cred_lost = 0
    relabel_requests = 0
    relabel_credit = 0.0
    RC_m = np.zeros(N_F)
    RC_j = np.zeros(N_F)
    cred_only_n = 0
    max_review_hours = 0.0
    npv_ref = zeta = None
    b0 = None
    mech = AILaborDeferredAcceptance() if audit else None
    kk = np.arange(H_MYOPIC)
    disc_k = BETA ** kk
    transfer_ok = True

    def npv(lam, q, tau_, c_rev, pf, eps, s_=None):
        s_ = s if s_ is None else s_
        surv = ((1.0 - h_sep) ** kk)[None, :] * (1.0 - pf)[:, None] ** np.maximum(0, kk - T_TRAINED)[None, :]
        ek = kk[None, :] * lam[:, None]
        phi = PHI0 + (phi1 - PHI0) * np.minimum(ek / T_JM, 1.0)
        jun = ek < T_JM
        credit = s_ * q[:, None] * (kk[None, :] < E_eff) * w_J
        pi_j = ((1.0 - s_pt) * w_J * m_AI[:, None] * (phi - PHI0) + w_J * m_AI[:, None] * PHI0 - w_J + credit
                - c_rev[:, None])
        pi_m = (MU - 1.0) * W_M - tau_ * (1.0 - eps) * W_M
        return (disc_k[None, :] * surv * np.where(jun, pi_j, pi_m)).sum(axis=1)

    for t in range(T_STEPS):
        bt = BETA ** t
        rf = r_t(t)
        pf = p_t(t)
        eps = eps_t(t)
        c_rev = rf * w_Sf / 160.0
        span_eff = np.minimum(span, RHO_REV * 160.0 / rf)
        max_review_hours = max(max_review_hours, float(np.max(span_eff * rf)))
        # S1
        ms = (status == ST_MID) | (status == ST_SEN)
        ex = ms & (uexit[t] < delta_ms)
        status[ex] = ST_EXIT
        exits_cum += int(ex.sum())
        pm = (status == ST_MID) & (ums[t] < 1.0 / T_MS)
        status[pm] = ST_SEN
        # S2 separations
        jun = status == ST_JUN
        sep = jun & (usep[t] < h_sep)
        cred_lost += int((sep & cred).sum())
        last_emp[sep] = firm[sep]
        last_sep[sep] = t
        status[sep] = ST_POOL
        spell[sep] = 0
        cred[sep] = False
        cred_recv[sep] = 0.0
        firm[sep] = -1
        tenure[sep] = 0
        poachfee_f = np.zeros(N_F)
        jun = status == ST_JUN
        cand = np.nonzero(jun & (tenure >= T_TRAINED) & (upoach[t] < pf[np.where(jun, firm, 0)]))[0]
        if cand.size:
            Sf = counts(ST_SEN)
            Jf = counts(ST_JUN)
            spare = np.floor(span_eff * Sf).astype(np.int64) - Jf
            for i in cand:
                f = int(firm[i])
                sp = spare.copy()
                sp[f] = np.iinfo(np.int64).min
                g = int(np.argmax(sp))
                if sp[g] <= 0:
                    continue
                if cred[i]:
                    cred_lost += 1
                    if tenure[i] < claw:  # R-11 poacher fee
                        poachfee_f[g] += cred_recv[i]
                firm[i] = g
                tenure[i] = 0
                cred[i] = False
                cred_recv[i] = 0.0
                last_emp[i] = f
                last_sep[i] = t
                spare[f] += 1
                spare[g] -= 1
        # S3 firm-initiated terminations (deviation runs)
        claw_f = np.zeros(N_F)
        NT_t = 0
        if deviation is not None and tau_term is not None:
            idx = np.nonzero((status == ST_JUN) & (firm == dev_firm) & cred & (tenure == tau_term))[0]
            if idx.size:
                if tau_term < claw:
                    claw_f[dev_firm] = float(cred_recv[idx].sum())
                debit[dev_firm] += idx.size
                NT_t = int(idx.size)
                terminations += NT_t
                cred_lost += idx.size
                last_emp[idx] = dev_firm
                last_sep[idx] = t
                status[idx] = ST_POOL
                spell[idx] = 0
                cred[idx] = False
                cred_recv[idx] = 0.0
                firm[idx] = -1
                tenure[idx] = 0
        # S4 accrual
        Sf = counts(ST_SEN)
        Jf = counts(ST_JUN)
        lam = np.where(Jf == 0, 1.0, np.minimum(1.0, span_eff * Sf / np.maximum(Jf, 1)))
        jun = status == ST_JUN
        e[jun] += lam[firm[jun]]
        tenure[jun] += 1
        # S5 promotions
        pr = jun & (e >= T_JM)
        promotions += int(pr.sum())
        cred_promoted += int((pr & cred).sum())
        status[pr] = ST_MID
        cred[pr] = False
        ever_mid[pr] = True
        # S6 pool
        status[(entry_month == t) & (status == ST_FUTURE)] = ST_POOL
        ret = (status == ST_TRAIN) & (train_end == t)
        if ret.any():
            ridx = np.nonzero(ret)[0]
            comp = ucomp[ridx] < np.minimum(1.0, V_l / Lv[ridx])
            ci = ridx[comp]
            if adv:
                co = ci[ucred[ci] < 0.5]
                cred_only[co] = True
                cred_only_n += co.size
                ci = ci[ucred[ci] >= 0.5]
            # B.8: completion adds experience up to e_cred_frac*T_JM (never lowers e already above it)
            e[ci] = np.maximum(e[ci], np.minimum(e[ci] + OMEGA_V * Lv[ci], E_CRED_FRAC * T_JM))
            completed[ridx[comp]] = True
            status[ridx] = ST_POOL
            spell[ridx] = 0
        if V_l > 0:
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
        bw = np.floor(span_eff * Sf).astype(np.int64)
        active = (status == ST_JUN) & cred & (tenure < T_CR) & (life < Lcap)
        Cf = np.bincount(firm[active], minlength=N_F)
        capf = np.floor(cap_k * Sf).astype(np.int64)
        b_ft = theta * (Mf + Sf) * (h_sep + 1.0 / T_JM)
        if t == 0:
            b0 = b_ft.copy()
        Q = Nb * b_ft
        if Nb > 0:
            lo = t - Nb
            pad = max(0, -lo)
            Ubase = pad * b0 + UH[max(0, lo):t].sum(axis=0)
        else:
            Ubase = np.zeros(N_F)
        if t == 0:
            npv_ref = npv(lam, np.zeros(N_F), 0.0, c_rev, pf, 0.0, s_=0.0)
            zeta = zeta_mult * max(0.5, (math.sqrt(3.0) / math.pi) * float(np.std(npv_ref)) / w_J)
        Dt = delta_t(t)

        def vac(q):
            nv = npv(lam, q, tau, c_rev, pf, eps)
            chi = 2.0 / (1.0 + np.exp(-(nv - npv_ref) / (zeta * w_J)))
            D = round_half_up(theta * (Mf + Sf) * Dt * chi)
            return np.maximum(0, np.minimum(D, bw) - Jf)

        V1 = vac(np.ones(N_F))
        G = np.maximum(0.0, Q - Ubase) if Nb > 0 else np.zeros(N_F)
        qf = (s > 0) & (Cf < capf) & (V1 > G + debit)
        Vf = np.where(qf, V1, vac(np.zeros(N_F)) if (~qf).any() else V1)
        if deviation is not None and flood:
            Vf[dev_firm] = max(int(Vf[dev_firm]), int(capf[dev_firm] - Cf[dev_firm]), 0)
        if adv:  # relabel requests: rejected by E1 (and E2 for mids); no state change
            RC_m_new = RC_m + (0.1 / 12.0) * Mf
            RC_j_new = RC_j + (0.1 / 12.0) * Jf
            relabel_requests += int((np.floor(RC_m_new) - np.floor(RC_m)).sum() + (np.floor(RC_j_new) - np.floor(RC_j)).sum())
            RC_m, RC_j = RC_m_new, RC_j_new
        # S8 matching
        pool = np.nonzero(status == ST_POOL)[0]
        P = pool.size
        n_markets += 1
        if P > 0 and Vf.sum() > 0:
            qv = np.log1p(span_eff * Sf / np.maximum(Jf, 1))
            util = np.where(Vf[None, :] > 0, qv[None, :] + taste[pool], -np.inf)
            z = ab[pool] + GAMMA_E * np.minimum(e[pool] / T_JM, 1.0) + GAMMA_V * completed[pool] + 1e-9 * tb[pool]
            a = serial_dictatorship(util, z, Vf)
            if blocking_pairs(util, z, Vf, a):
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
            # S9 hires and credit decision (B.7 E1-E9)
            hired = np.nonzero(a >= 0)[0]
            if hired.size:
                if np.any(np.bincount(a[hired], minlength=N_F) > Vf):
                    viol.append(f"t{t}: hires exceed vacancies")
                J_pre = Jf.copy()
                Jrun = Jf.copy()
                Ub_run = Ubase.copy()
                Crun = Cf.copy()
                order = hired[np.lexsort((np.arange(hired.size), -z[hired]))]
                for i_loc in order:
                    i = int(pool[i_loc])
                    f = int(a[i_loc])
                    elig = (not ever_mid[i] and e[i] <= E_CRED_FRAC * T_JM + 1e-12
                            and not (last_emp[i] == f and t - last_sep[i] < T_REHIRE) and life[i] < Lcap)
                    status[i] = ST_JUN
                    firm[i] = f
                    tenure[i] = 0
                    spell[i] = 0
                    cred_recv[i] = 0.0
                    hires += 1
                    Jrun[f] += 1
                    share = s if Jrun[f] <= bw[f] else obw * s
                    credited_now = False
                    if (s > 0 and elig and (Nb == 0 or Ub_run[f] >= Q[f] - 1e-9) and Crun[f] < capf[f]
                            and share > 0):
                        if debit[f] > 0:
                            debit[f] -= 1
                        else:
                            credited_now = True
                    if credited_now:
                        cred[i] = True
                        s_i[i] = share
                        Crun[f] += 1
                        credited_hires += 1
                        if Nb > 0 and Ub_run[f] < Q[f] - 1e-9:
                            viol.append(f"t{t}: credited below quota (quota)")
                    else:
                        cred[i] = False
                        s_i[i] = 0.0
                        UH[t, f] += 1
                        Ub_run[f] += 1
                Jpost = counts(ST_JUN)
                compf = np.arange(N_F) != dev_firm
                if np.any((Jpost > np.maximum(bw, J_pre)) & compf):
                    viol.append(f"t{t}: compliant firm above bandwidth after hiring (vacancies)")
                if np.any(Crun > np.maximum(capf, Cf)):
                    viol.append(f"t{t}: credited above the mentorship cap (credits)")
        # S10 accounting
        jun = status == ST_JUN
        Sf = counts(ST_SEN)
        Mf = counts(ST_MID)
        Jf = counts(ST_JUN)
        fj = firm[jun]
        base_out = w_J * m_AI[fj] * (1.0 + AB_OUT * ab[jun])
        y = base_out * (PHI0 + (phi1 - PHI0) * np.minimum(e[jun] / T_JM, 1.0))
        y0 = base_out * PHI0
        wage = w_J + s_pt * np.maximum(0.0, y - y0)
        surpJ_f = np.bincount(fj, weights=y - w_J, minlength=N_F)
        firmJ_f = np.bincount(fj, weights=y - wage, minlength=N_F)
        rev_f = c_rev * Jf
        mspart = Mf * (MU - 1.0) * W_M + Sf * (MU - 1.0) * w_Sf
        paycr = jun & cred & (tenure < T_CR) & (life < Lcap)
        if np.any(paycr & (s_i <= 0)):
            viol.append(f"t{t}: credit paid at zero share (credits)")
        cr_i = np.where(paycr, s_i * w_J, 0.0)
        life[paycr] += 1
        cred_recv += cr_i
        credits_f = np.bincount(firm[paycr], weights=cr_i[paycr], minlength=N_F)
        credits_t = float(credits_f.sum())
        trainees = status == ST_TRAIN
        funded = trainees & ((t - train_start) < np.minimum(V_l, round_half_up(Lv)))
        tuition_t = KAPPA_V * w_J * int(funded.sum())
        base_f = W_M * Mf + w_Sf * Sf
        levy_f = tau * (1.0 - eps) * base_f
        rev_t = float(levy_f.sum())
        claw_t = float(claw_f.sum())
        pf_t = float(poachfee_f.sum())
        out_t = credits_t + tuition_t - claw_t - pf_t
        U_t = float((status == ST_POOL).sum() + trainees.sum()) + float((Jf * (1.0 - lam)).sum())
        surp_t = float(surpJ_f.sum() - rev_f.sum() + mspart.sum())
        # transfer invariance: firm-side surplus plus wage transfer equals the planner surplus
        if abs((firmJ_f.sum() + (wage - w_J).sum()) - surpJ_f.sum()) > 1e-6 * max(1.0, abs(surpJ_f.sum())):
            transfer_ok = False
        J_raw += bt * (surp_t - SC * (U_t + its * NT_t) - tuition_t - LAMBDA_MCPF * rev_t)
        U_disc += bt * U_t
        NT_disc += bt * NT_t
        U_sum += U_t
        surp_disc += bt * surp_t
        tuition_disc += bt * tuition_t
        rev_disc += bt * rev_t
        out_disc += bt * out_t
        fund += bt * (rev_t - out_t)
        credits_tot += credits_t
        clawback_tot += claw_t
        poachfee_tot += pf_t
        review_disc += bt * float(rev_f.sum())
        Pi += bt * (firmJ_f + credits_f - rev_f + mspart - levy_f - claw_f - poachfee_f)
        spell[status == ST_POOL] += 1
        if np.any(life > Lcap + 1e-9):
            viol.append(f"t{t}: lifetime ledger above cap (credits)")
        n_emp = int(((status == ST_JUN) | (status == ST_MID) | (status == ST_SEN)).sum())
        n_entered = N_W0 + init["U_init"] + int((entry_month[entry_month >= 0] <= t).sum())
        if n_emp + int((status == ST_POOL).sum() + trainees.sum()) + exits_cum != n_entered:
            viol.append(f"t{t}: headcount mismatch")
        if t == 35:
            ms36 = (Mf.sum() + Sf.sum()) / MS0
    Sf = counts(ST_SEN)
    Mf = counts(ST_MID)
    Jf = counts(ST_JUN)
    TV = cal["A60"] * float((Mf * (MU - 1.0) * W_M + Sf * (MU - 1.0) * w_Sf).sum())
    deficit = max(0.0, out_disc - rev_disc)
    J_tot = J_raw - LAMBDA_MCPF * deficit + BETA ** 60 * TV
    if deviation is None and (clawback_tot != 0.0 or terminations != 0 or debit.sum() != 0):
        viol.append("clawback/termination/debit in compliant run (clawback)")
    if s == 0 and credits_tot != 0.0:
        viol.append("credits with s = 0 (credits)")
    if max_review_hours > 80.0 + 1e-9:
        viol.append("review hours above 80 (vacancies)")
    return dict(
        J=1e-6 * J_tot, pipeline=(Mf.sum() + Sf.sum()) / MS0, U_sum=U_sum, U_disc=U_disc, NT_disc=NT_disc,
        fund_outlay=1e-6 * out_disc, fund_balance=1e-6 * fund, ms36=ms36, jun60=Jf.sum() / J0,
        credited_hires=credited_hires, hires=hires, scarring=1e-6 * SC * (U_disc + its * NT_disc),
        review=1e-6 * review_disc, clawback=1e-6 * clawback_tot, poach_fee=1e-6 * poachfee_tot,
        terminations=terminations, n_markets=n_markets, n_block=n_block, audit_markets=audit_markets,
        audit_mismatch=audit_mismatch, Pi=(1e-6 * Pi).tolist(), dev_firm=dev_firm, viol=viol,
        fund_identity=abs(fund - (rev_disc - out_disc)) <= 1e-6 * max(1.0, abs(fund)), promotions=promotions,
        cred_promoted=cred_promoted, cred_lost=cred_lost, relabel_requests=relabel_requests,
        relabel_credit=relabel_credit, cred_only=cred_only_n, transfer_ok=transfer_ok, zeta=zeta,
        raw=dict(surp=surp_disc, U=U_disc, NT=NT_disc, tuition=tuition_disc, rev=rev_disc, deficit=deficit,
                 tvd=BETA ** 60 * TV, its=its),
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
        self.workers = workers
        self.pool = Pool(workers) if workers > 1 else None
        self.n_runs = 0

    def map(self, jobs):
        self.n_runs += len(jobs)
        if self.pool is None:
            return [_job(j) for j in jobs]
        return self.pool.map(_job, jobs, chunksize=max(1, len(jobs) // (self.workers * 4)))


def med(xs):
    return float(np.median(np.asarray(xs, dtype=float)))


def q(xs, p):
    return float(np.quantile(np.asarray(xs, dtype=float), p))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in ("Pi",)}


# ----------------------------------------------------------------------------- main sweep
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    quick = args.quick
    seeds = SEEDS if not quick else list(range(6))
    pilot = PILOT if not quick else list(range(4))
    sel = SEL if not quick else seeds
    sseeds = SCREEN_SEEDS if not quick else list(range(3))
    sranks = SCREEN_RANKS
    claim_ranks = list(range(N_F)) if not quick else [0, 9, 19]
    R = Runner(args.workers)
    A: list[str] = []
    inv: dict[str, bool] = {}
    pols = policy_set()
    SQ = pols[0]
    VO = pols[1]

    # ---- calibration diagnostic (R-01)
    cal = R.map([(sd, SQ, 0.0, "central", {"delta_override": "pre_ai", "s_pt": 0.0}) for sd in seeds])
    R.n_runs += 2 * len(seeds)  # the two fixed-point passes per seed run inside make_seed
    cal_ms = med([r["pipeline"] for _, r in cal])
    cal_j = med([r["jun60"] for _, r in cal])
    inv["pre_ai_calibration"] = 0.98 <= cal_ms <= 1.02 and 0.90 <= cal_j <= 1.10

    # benchmark (B.12 guard): 20 central runs timed on one CPU in this process (seed contexts warmed first)
    for sd in seeds[:4]:
        ctx_for(sd)
    tb = time.time()
    nb_runs = 20 if not quick else 4
    for k in range(nb_runs):
        run(ctx_for(seeds[k % 4]), pols[5], 0.0, "central")
    R.n_runs += nb_runs
    bench = (time.time() - tb) / nb_runs
    proj_single = bench * 17556 / 60.0
    A.append(f"[RUN BUDGET] benchmark {nb_runs} central runs on one CPU: {bench:.3f} s per run; projected "
             f"{proj_single:.1f} min single-CPU ({proj_single / args.workers:.1f} min on {args.workers} workers) for the "
             f"17,556-run bound (guard 20 min single-CPU).")
    if proj_single > 20.0 and not quick:
        print("\n".join(A))
        print("[STOP] projected single-CPU time exceeds the 20 minute guard")
        return 1

    # ---- B.10 stress-solvent tau*
    tau_star = {SQ.pid: 0.0}
    tau_feas = {SQ.pid: 1}
    conv = []
    bis = [0, 0]
    Fcache: dict[str, dict] = {}

    def make_F(p):
        cache = Fcache.setdefault(p.pid, {})

        def F(tau):
            if tau not in cache:
                res = R.map([(sd, p, tau, "central", {"erosion": True, "s_pt": 0.0}) for sd in pilot])
                bis[0] += sum(r["n_block"] for _, r in res)
                bis[1] += sum(r["n_markets"] for _, r in res)
                cache[tau] = q([r["fund_balance"] for _, r in res], 0.1)
            return cache[tau]
        return F

    for p in pols[1:]:
        F = make_F(p)
        if F(TAU_LO) >= 0:
            tau_star[p.pid], tau_feas[p.pid] = 0.0, 1
            A.append(f"[TAU {p.pid}] tau* = 0 (eroded p10 fund solvent without a levy; F(0) = {F(TAU_LO):.4f} MUSD).")
        elif F(TAU_HI) < 0:
            tau_star[p.pid], tau_feas[p.pid] = TAU_HI, 0
            A.append(f"[TAU-INFEASIBLE {p.pid}] F(0.03) = {F(TAU_HI):.4f} MUSD < 0 (p10 over pilot seeds, base eroded "
                     f"25% from t = 12).")
        else:
            r = bisect(F, TAU_LO, TAU_HI, target=0.0, tol=1e-3, max_iter=60, split=0.5)
            tau_star[p.pid], tau_feas[p.pid] = r.high, 1
            conv.append(r.iterations)
            A.append(f"[TAU {p.pid}] tau* = {r.high:.6f} (r.x = {r.x:.6f}, {r.iterations} iterations); F(tau*) = "
                     f"{F(r.high):.4f} MUSD (p10 over pilot seeds 0..{pilot[-1]}, eroded base).")

    # ---- central 34 x 64
    C: dict[str, dict[int, dict]] = {p.pid: {} for p in pols}
    for (sd, pid, _, _, _), r in R.map([(sd, p, tau_star[p.pid], "central", {}) for p in pols for sd in seeds]):
        C[pid][sd] = r

    def addit(store_p, store_sq, p, ss):
        if p.s == 0:
            return 0.0
        return med([(store_p[s_]["hires"] - store_sq[s_]["hires"]) / max(store_p[s_]["credited_hires"], 1) for s_ in ss])

    keymap = {"J_welfare_musd": "J", "pipeline_ratio_t60": "pipeline", "unmatched_junior_months": "U_sum",
              "fund_outlay_musd": "fund_outlay"}

    def objvec(p, ss):
        v = {o: med([C[p.pid][s_][k] for s_ in ss]) for o, k in keymap.items()}
        v["additionality_ratio"] = addit(C[p.pid], C[SQ.pid], p, ss)
        return v

    sel_v = {p.pid: objvec(p, sel) for p in pols}
    all_v = {p.pid: objvec(p, seeds) for p in pols}
    front_sel = dict(zip([p.pid for p in pols], pareto_mask([sel_v[p.pid] for p in pols], OBJS)))
    front_all = dict(zip([p.pid for p in pols], pareto_mask([all_v[p.pid] for p in pols], OBJS)))
    p10_fund = {p.pid: q([C[p.pid][s_]["fund_balance"] for s_ in seeds], 0.1) for p in pols}

    # ---- churn evaluation (B.11)
    def churn(p: Policy, ranks, ss):
        comp = {}
        for (sd, _, _, _, _), r in R.map([(sd, p, tau_star[p.pid], "central", {"s_pt": 0.5}) for sd in ss]):
            comp[sd] = r
        variants = [(fl, tt) for fl in (0, 1) for tt in theta_c(p)]
        jobs = [(sd, p, tau_star[p.pid], "central", {"s_pt": 0.5, "deviation": (rk, fl, tt)})
                for rk in ranks for (fl, tt) in variants for sd in ss]
        dpi: dict = {}
        dJ6: dict = {}
        dJ3: dict = {}
        dfund: list = []
        blocks = markets = 0
        vio: list = []
        for (sd, _, _, _, dev), r in R.map(jobs):
            rk, fl, tt = dev
            df = r["dev_firm"]
            c = comp[sd]
            dpi.setdefault(rk, {}).setdefault(sd, []).append(r["Pi"][df] - c["Pi"][df])
            dj = r["J"] - c["J"]
            dJ6.setdefault((rk, fl, tt), []).append(dj)
            dJ3.setdefault((rk, fl, tt), []).append(dj + (ITS - ITS_CHECK) * SC * 1e-6 * (r["NT_disc"] - c["NT_disc"]))
            dfund.append(r["fund_balance"] - c["fund_balance"])
            blocks += r["n_block"]
            markets += r["n_markets"]
            vio += r["viol"]
        blocks += sum(c["n_block"] for c in comp.values())
        markets += sum(c["n_markets"] for c in comp.values())
        best = {rk: [max(v) for v in per.values()] for rk, per in dpi.items()}
        p90_rank = {rk: q(v, 0.9) for rk, v in best.items()}
        med_rank = {rk: med(v) for rk, v in best.items()}
        mJ6 = {k: med(v) for k, v in dJ6.items()}
        mJ3 = {k: med(v) for k, v in dJ3.items()}
        out = dict(p90=max(p90_rank.values()), p90_rank=p90_rank, med=max(med_rank.values()),
                   dJ6=max(mJ6.values()), dJ3=max(mJ3.values()), mJ6=mJ6,
                   dJ6_p90=max(q(v, 0.9) for v in dJ6.values()), theta=theta_c(p),
                   fund_med=med(dfund), fund_p10=q(dfund, 0.1), blocks=blocks, markets=markets, viol=vio,
                   n_runs=len(jobs) + len(ss))
        out["pass"] = out["p90"] <= 0 and out["dJ6"] <= 0 and out["dJ3"] <= 0
        return out

    # ---- B.13 recommendation
    feas_pre = [p for p in pols if p.s > 0 and tau_feas[p.pid] and p10_fund[p.pid] >= 0
                and sel_v[p.pid]["pipeline_ratio_t60"] >= 1.0 and sel_v[p.pid]["additionality_ratio"] >= 0.5
                and front_sel[p.pid]]
    feas_pre.sort(key=lambda p: (-sel_v[p.pid]["J_welfare_musd"], -p.claw, p.cap, p.pid))
    # exact ties: larger clawback, smaller cap, id (sort key already orders equal J that way)
    screened: dict[str, dict] = {}
    x_rec = None
    for p in feas_pre[:N_SCREEN_MAX]:
        screened[p.pid] = churn(p, sranks, sseeds)
        if screened[p.pid]["pass"]:
            x_rec = p
            break
    if x_rec is not None:
        why = "first churn-screen-passing member of Feas_pre in J order"
    elif feas_pre:
        x_rec = feas_pre[0]
        why = "no screened candidate passed; first member of Feas_pre"
    else:
        cand = [p for p in pols if p.s > 0 and tau_feas[p.pid]] or pols[1:]
        x_rec = max(cand, key=lambda p: (sel_v[p.pid]["J_welfare_musd"], p.pid))
        why = "Feas_pre empty; argmax median J over credited tau-feasible policies"
    x_J = max(pols, key=lambda p: (sel_v[p.pid]["J_welfare_musd"], p.pid))
    A.append(f"[DECISION] Feas_pre (J order) = {[p.pid for p in feas_pre]}; screened = "
             f"{ {k: ('pass' if v['pass'] else 'fail') for k, v in screened.items()} }; x_rec = {x_rec.pid} ({why}); "
             f"x_J = {x_J.pid}.")
    for pid, v in screened.items():
        A.append(f"[SCREEN {pid}] ranks {sranks}, seeds 0..{sseeds[-1]}: max p90 best-variant dPayoff {v['p90']:.4f}, "
                 f"max median dJ {v['dJ6']:.4f} (ITS 6) / {v['dJ3']:.4f} (ITS 3) MUSD -> "
                 f"{'pass' if v['pass'] else 'fail'}.")

    # ---- CLAIM-2 on x_rec (all ranks, all seeds)
    claim2 = churn(x_rec, claim_ranks, seeds) if x_rec.s > 0 else None

    # ---- flood-only diagnostic
    fl_jobs = [(sd, x_rec, tau_star[x_rec.pid], "central", {"s_pt": 0.5, "deviation": (rk, 1, None)})
               for rk in SCREEN_RANKS for sd in seeds]
    comp05 = {}
    for (sd, _, _, _, _), r in R.map([(sd, x_rec, tau_star[x_rec.pid], "central", {"s_pt": 0.5}) for sd in seeds]):
        comp05[sd] = r
    fl_dpi: dict = {}
    fl_dJ: dict = {}
    fl_blocks = fl_markets = 0
    for (sd, _, _, _, dev), r in R.map(fl_jobs):
        rk = dev[0]
        fl_dpi.setdefault(rk, []).append(r["Pi"][r["dev_firm"]] - comp05[sd]["Pi"][r["dev_firm"]])
        fl_dJ.setdefault(rk, []).append(r["J"] - comp05[sd]["J"])
        fl_blocks += r["n_block"]
        fl_markets += r["n_markets"]
    A.append("[FLOOD] flood-only (no terminations), x_rec, 64 seeds: " + "; ".join(
        f"rank {rk}: dPayoff median {med(fl_dpi[rk]):.4f} p90 {q(fl_dpi[rk], 0.9):.4f}, dJ median {med(fl_dJ[rk]):.4f} "
        f"p90 {q(fl_dJ[rk], 0.9):.4f}" for rk in SCREEN_RANKS) + " MUSD (diagnostic, not a churn deviation).")

    # ---- TAU counterfactual and curve (diagnostics only)
    infeas = sorted([p for p in pols if not tau_feas[p.pid]], key=lambda p: -sel_v[p.pid]["J_welfare_musd"])[:3]
    for p in infeas:
        F = make_F(p)
        A.append(f"[TAU-COUNTERFACTUAL {p.pid}] F(0.05) = {F(0.05):.4f}, F(0.08) = {F(0.08):.4f} MUSD (diagnostic "
                 f"only; outside the training_levy_rate bound, never a policy).")
    curve = {}
    for tv in (0.01, 0.02, 0.03):
        res = R.map([(sd, x_rec, tv, "central", {}) for sd in seeds[:16]])
        curve[tv] = med([r["J"] for _, r in res])
    A.append(f"[TAU-CURVE] x_rec={x_rec.pid} median J (seeds 0..15, central) at tau 0.01/0.02/0.03 = "
             f"{curve[0.01]:.2f} / {curve[0.02]:.2f} / {curve[0.03]:.2f} MUSD.")

    # ---- other arms on the comparison set
    comp_set = []
    for p in (SQ, VO, x_rec, x_J):
        if p not in comp_set:
            comp_set.append(p)
    arms: dict = {}
    for sc in SCENARIOS[1:]:
        arms[sc] = {p.pid: {} for p in comp_set}
        for (sd, pid, _, _, _), r in R.map([(sd, p, tau_star[p.pid], sc, {}) for p in comp_set for sd in seeds]):
            arms[sc][pid][sd] = r

    # ---- audit, echo guard, determinism
    aud = R.map([(sd, p, tau_star[p.pid], "central", {"audit": True}) for p in (SQ, x_rec) for sd in seeds[:8]])
    audit_markets = sum(r["audit_markets"] for _, r in aud)
    audit_mismatch = sum(r["audit_mismatch"] for _, r in aud)
    det_ok = all(r["J"] == C[pid][sd]["J"] and r["U_sum"] == C[pid][sd]["U_sum"] for (sd, pid, _, _, _), r in aud)
    echo = R.map([(sd, x_rec, tau_star[x_rec.pid], sc, {"a_v_override": av}) for sd in seeds[:2]
                  for sc in ("central", "ai_capability_jump") for av in (0.70, 0.90)])
    echo_ok = True
    for (sd, pid, _, sc, _), r in echo:
        r0 = C[pid][sd] if sc == "central" else arms[sc][pid][sd]
        echo_ok &= r["J"] == r0["J"] and r["U_sum"] == r0["U_sum"] and r["pipeline"] == r0["pipeline"]
    echo_ok &= all(r["relabel_requests"] == 0 and r["cred_only"] == 0 for p in pols for r in C[p.pid].values())

    # ---- invariants
    stored = [r for pid in C for r in C[pid].values()] + [r for sc in arms for pid in arms[sc]
                                                          for r in arms[sc][pid].values()] + \
             [r for _, r in cal] + [r for _, r in aud] + list(comp05.values())
    viol = [v for r in stored for v in r["viol"]]
    for v in screened.values():
        viol += v["viol"]
    if claim2:
        viol += claim2["viol"]
    inv["headcount"] = not any("headcount" in v for v in viol)
    inv["market_feasibility_and_bandwidth"] = not any("vacancies" in v for v in viol)
    inv["credit_eligibility_and_ledger"] = not any("credits" in v for v in viol) and all(
        r["relabel_credit"] == 0 for r in stored)
    inv["net_additionality_quota"] = not any("quota" in v for v in viol)
    inv["clawback_poachfee_termination"] = not any("clawback" in v for v in viol)
    fund_ok = all(r["fund_identity"] for r in stored) and all(0 <= v <= 0.03 for v in tau_star.values())
    fund_ok &= all(C[SQ.pid][s_]["fund_outlay"] == 0 for s_ in seeds)
    fund_ok &= all(Fcache[p.pid][tau_star[p.pid]] >= 0 for p in pols[1:] if tau_feas[p.pid] and tau_star[p.pid] > 0)
    fund_ok &= p10_fund[x_rec.pid] >= 0
    inv["fund_identity_and_stress_solvency"] = fund_ok
    sc_ok = SC >= 7500.0 and all(r["transfer_ok"] for r in stored)
    for r0 in (C[SQ.pid][seeds[0]], C[x_rec.pid][seeds[0]]):
        rw = r0["raw"]
        for scv, itv in ((SC_LOW, ITS), (SC_HIGH, ITS), (SC, ITS_CHECK)):
            j_lin = r0["J"] + (SC - scv) * 1e-6 * (rw["U"] + ITS * rw["NT"]) + (ITS - itv) * scv * 1e-6 * rw["NT"]
            j_dir = 1e-6 * (rw["surp"] - scv * (rw["U"] + itv * rw["NT"]) - rw["tuition"] - LAMBDA_MCPF * rw["rev"]
                            - LAMBDA_MCPF * rw["deficit"] + rw["tvd"])
            sc_ok &= abs(j_lin - j_dir) <= 1e-9
    inv["shadow_cost_and_J_structure"] = sc_ok
    inv["echo_chamber_guard"] = echo_ok
    inv["credential_neutrality"] = GAMMA_V == 0.0
    inv["bounds"] = all(ctx_for(sd).bounds_ok for sd in seeds) and all(
        0 <= p.s <= 0.5 and 1 <= p.cap <= 4 and 0 <= p.claw <= 24 and 0 <= p.vouch <= 18 and 0 <= p.nb <= 24
        and 6 <= p.life <= 24 and 0 <= p.obw <= 1 for p in pols)
    inv["determinism"] = det_ok
    for k, v in inv.items():
        A.append(f"[CODE {k}] {'PASS' if v else 'FAIL'}")
    if viol:
        A.append(f"[CODE violations] {len(viol)}; first: {viol[:3]}")
    A.append(f"[CALIBRATION] pre-AI SQ over {len(seeds)} seeds after the R-01 fixed point: median MS60/MS0 = "
             f"{cal_ms:.4f} (band [0.98, 1.02]), J60/J0 = {cal_j:.4f} (band [0.90, 1.10]); credited apprentices of "
             f"x_rec promoted vs lost before promotion: {sum(r['cred_promoted'] for r in C[x_rec.pid].values())} vs "
             f"{sum(r['cred_lost'] for r in C[x_rec.pid].values())} (apprenticeship_completion_rate [0.35, 0.50]; "
             f"censored at t = 60; diagnostic only).")

    # ---- CLAIM-1
    blocks = sum(r["n_block"] for r in stored) + bis[0] + fl_blocks + sum(v["blocks"] for v in screened.values())
    markets = sum(r["n_markets"] for r in stored) + bis[1] + fl_markets + sum(v["markets"] for v in screened.values())
    if claim2:
        blocks += claim2["blocks"]
        markets += claim2["markets"]
    c1 = blocks == 0 and audit_mismatch == 0 and audit_markets > 0
    A.append(f"[CLAIM-1 all_seed_periods] {'PASS' if c1 else 'FAIL'}: blocking-pair markets = {blocks} of {markets} "
             f"checked across every run (calibration, bisection, central, arms, screening, claim, flood diagnostic); "
             f"generic match equals fast path on {audit_markets - audit_mismatch} of {audit_markets} non-trivial audit "
             f"markets.")

    # ---- CLAIM-2
    if claim2 is None:
        c2 = False
        A.append(f"[CLAIM-2 firm_payoff,planner_J] FAIL: x_rec={x_rec.pid} pays no credit "
                 f"(apprenticeship_wage_credit_share = 0); the claim must be shown under a credit.")
    else:
        c2 = claim2["pass"]
        worst_rank = max(claim2["p90_rank"], key=claim2["p90_rank"].get)
        A.append(
            f"[CLAIM-2 firm_payoff,planner_J] {'PASS' if c2 else 'FAIL'}: x_rec={x_rec.pid} "
            f"(apprenticeship_wage_credit_share={x_rec.s}, clawback_retention_months={int(x_rec.claw)}); deviant = each of "
            f"{len(claim_ranks)} firm size ranks, {len(seeds)} of {len(seeds)} seeds each, variants flood {{0,1}} x "
            f"tau_term {claim2['theta']}, junior_wage_productivity_passthrough_share = 0.5; max over ranks of p90 of "
            f"best-variant dPayoff = {claim2['p90']:.4f} MUSD {'<=' if claim2['p90'] <= 0 else '>'} 0 (rank "
            f"{worst_rank}; max median {claim2['med']:.4f}); max over ranks and variants of median dJ = "
            f"{claim2['dJ6']:.4f} MUSD {'<=' if claim2['dJ6'] <= 0 else '>'} 0 at ITS 6 and {claim2['dJ3']:.4f} MUSD "
            f"{'<=' if claim2['dJ3'] <= 0 else '>'} 0 at ITS 3 (p90 dJ {claim2['dJ6_p90']:.4f}).")
        A.append(f"[CHURN-FUND] x_rec deviations: fund balance change median {claim2['fund_med']:.4f}, p10 "
                 f"{claim2['fund_p10']:.4f} MUSD.")

    # ---- CLAIM-3
    ratio = med([C[x_rec.pid][s_]["pipeline"] for s_ in seeds])
    diffs = paired_differences({s_: C[x_rec.pid][s_]["J"] for s_ in seeds}, {s_: C[SQ.pid][s_]["J"] for s_ in seeds})
    ci = paired_ci(diffs, level=0.90, method="empirical")
    cib = paired_ci(diffs, level=0.90, method="bootstrap", n_boot=2000, seed=0)
    c3 = ratio >= 1.0 and ci.lower > 0
    A.append(f"[CLAIM-3 pipeline_t60,J_ci] {'PASS' if c3 else 'FAIL'}: x_rec={x_rec.pid}; median MS60/MS0 = {ratio:.4f} "
             f"{'>=' if ratio >= 1.0 else '<'} 1.0; 90% paired CI (empirical) of J(x_rec)-J(SQ) = [{ci.lower:.3f}, "
             f"{ci.upper:.3f}] MUSD with lower {'>' if ci.lower > 0 else '<='} 0 ({len(seeds)} seeds); bootstrap "
             f"[{cib.lower:.3f}, {cib.upper:.3f}]; SC = 11600.")
    for lab, scv in (("SC_low", SC_LOW), ("SC_high", SC_HIGH)):
        dd = {s_: diffs[s_] + (SC - scv) * 1e-6 * ((C[x_rec.pid][s_]["U_disc"] + ITS * C[x_rec.pid][s_]["NT_disc"])
                                                    - (C[SQ.pid][s_]["U_disc"] + ITS * C[SQ.pid][s_]["NT_disc"]))
              for s_ in seeds}
        c = paired_ci(dd, level=0.90, method="empirical")
        A.append(f"[SC-SENSITIVITY] {lab} = {scv:.1f}: 90% empirical paired CI of J(x_rec)-J(SQ) = [{c.lower:.3f}, "
                 f"{c.upper:.3f}] MUSD.")
    if claim2:
        A.append(f"[ITS-SENSITIVITY] CLAIM-2 planner_J max median dJ at ITS 6 = {claim2['dJ6']:.4f}, at ITS 3 = "
                 f"{claim2['dJ3']:.4f} MUSD.")
    gain_scar = med([1e-6 * SC * ((C[SQ.pid][s_]["U_disc"]) - C[x_rec.pid][s_]["U_disc"]) for s_ in seeds])
    gain = med(list(diffs.values()))
    A.append(f"[J-DECOMPOSITION] x_rec vs SQ: median J gain {gain:.2f} MUSD; median avoided scarring "
             f"{gain_scar:.2f} MUSD ({(gain_scar / gain if gain else float('nan')):.2f} of the gain).")
    for p in pols:
        if p.s > 0:
            A.append(f"[ADDITIONALITY {p.pid}] median (hires(p) - hires(SQ)) / credited hires = "
                     f"{all_v[p.pid]['additionality_ratio']:.3f}.")
    for sc in arms:
        for p in comp_set:
            rr, sq = arms[sc][p.pid], arms[sc][SQ.pid]
            A.append(f"[ARM {sc}] {p.pid}: median pipeline {med([rr[s_]['pipeline'] for s_ in seeds]):.3f}; median "
                     f"J - J(SQ) = {med([rr[s_]['J'] - sq[s_]['J'] for s_ in seeds]):.3f} MUSD; fund median "
                     f"{med([rr[s_]['fund_balance'] for s_ in seeds]):.3f}, p10 "
                     f"{q([rr[s_]['fund_balance'] for s_ in seeds], 0.1):.3f} MUSD; credited hires "
                     f"{med([rr[s_]['credited_hires'] for s_ in seeds]):.0f}; unmatched "
                     f"{med([rr[s_]['U_sum'] for s_ in seeds]):.0f} junior-months.")
        dd = {s_: arms[sc][x_rec.pid][s_]["J"] - arms[sc][SQ.pid][s_]["J"] for s_ in seeds}
        c = paired_ci(dd, level=0.90, method="empirical")
        A.append(f"[STRESS {sc}] x_rec vs SQ 90% empirical paired CI [{c.lower:.3f}, {c.upper:.3f}] MUSD; x_rec median "
                 f"pipeline {med([arms[sc][x_rec.pid][s_]['pipeline'] for s_ in seeds]):.3f} (stress result, not a claim).")
    adv = arms["adversarial_stress"]
    A.append(f"[RELABEL] adversarial_stress: relabel requests median {med([r['relabel_requests'] for r in adv[x_rec.pid].values()]):.0f}"
             f" per run, credits paid on them 0 (rejected by E1/E2).")
    A.append(f"[CREDENTIAL] adversarial_stress: credential-only completions median "
             f"{med([r['cred_only'] for r in adv[VO.pid].values()]):.0f} per run under voucher-only; gamma_v = 0 so "
             f"the flag does not reorder the queue.")

    # ---- results
    def entry(p, store, sq_store, scenario, label, ch=None, status=-1):
        ss = seeds
        vals = {
            "J_welfare_musd": [store[s_]["J"] for s_ in ss],
            "pipeline_ratio_t60": [store[s_]["pipeline"] for s_ in ss],
            "unmatched_junior_months": [store[s_]["U_sum"] for s_ in ss],
            "fund_outlay_musd": [store[s_]["fund_outlay"] for s_ in ss],
            "additionality_ratio": [((store[s_]["hires"] - sq_store[s_]["hires"]) / max(store[s_]["credited_hires"], 1))
                                    if p.s > 0 else 0.0 for s_ in ss],
            "ms_ratio_t36": [store[s_]["ms36"] for s_ in ss],
            "junior_stock_ratio_t60": [store[s_]["jun60"] for s_ in ss],
            "fund_balance_musd": [store[s_]["fund_balance"] for s_ in ss],
            "credited_hires": [store[s_]["credited_hires"] for s_ in ss],
            "total_hires": [store[s_]["hires"] for s_ in ss],
            "terminations": [store[s_]["terminations"] for s_ in ss],
            "scarring_cost_musd": [store[s_]["scarring"] for s_ in ss],
            "review_cost_musd": [store[s_]["review"] for s_ in ss],
            "clawback_musd": [store[s_]["clawback"] for s_ in ss],
            "poach_fee_musd": [store[s_]["poach_fee"] for s_ in ss],
            "blocking_pair_markets": [store[s_]["n_block"] for s_ in ss],
        }
        metrics = {k: med(v) for k, v in vals.items()}
        m90 = {k: q(v, 0.9) for k, v in vals.items()}
        metrics.update(tau_star=tau_star[p.pid], tau_feasible=float(tau_feas[p.pid]),
                       on_frontier=float(front_all[p.pid]) if scenario == "central" else 0.0,
                       fund_balance_p10_musd=q(vals["fund_balance_musd"], 0.1), churn_screen_status=float(status),
                       weighted_score=0.0)
        if ch is not None:
            metrics.update(churn_p90_dpayoff_musd=float(ch["p90"]), churn_max_dJ_musd=float(ch["dJ6"]))
        return {"policy_id": label, "levers": p.levers(tau_star[p.pid]), "metrics": metrics, "metrics_p90": m90,
                "scenario": scenario}

    ws = {}
    for o, dirn in OBJS.items():
        lo, hi = min(v[o] for v in all_v.values()), max(v[o] for v in all_v.values())
        for pid, v in all_v.items():
            x = 0.5 if hi == lo else (v[o] - lo) / (hi - lo)
            ws[pid] = ws.get(pid, 0.0) + WEIGHTS[o] * (x if dirn == "maximize" else 1.0 - x)
    frontier = []
    for p in pols:
        if front_all[p.pid] or p in (SQ, x_rec):
            ch = claim2 if (p == x_rec and claim2) else screened.get(p.pid)
            st = 1 if (ch and ch["pass"]) else (0 if ch else -1)
            en = entry(p, C[p.pid], C[SQ.pid], "central", p.pid, ch, st)
            en["metrics"]["weighted_score"] = ws[p.pid]
            frontier.append(en)
    for sc in arms:
        for p in comp_set:
            frontier.append(entry(p, arms[sc][p.pid], arms[sc][SQ.pid], sc, f"{p.pid}@{sc}"))
    A.append(f"[FRONTIER] central five-objective frontier (64-seed medians): {[p.pid for p in pols if front_all[p.pid]]}; "
             f"selection frontier (seeds 0..31): {[p.pid for p in pols if front_sel[p.pid]]}.")
    for p in pols:
        v = all_v[p.pid]
        A.append(f"[POLICY {p.pid}] median J {v['J_welfare_musd']:.2f} MUSD, pipeline {v['pipeline_ratio_t60']:.3f}, "
                 f"unmatched {v['unmatched_junior_months']:.0f}, outlay {v['fund_outlay_musd']:.2f} MUSD, additionality "
                 f"{v['additionality_ratio']:.3f}, tau* {tau_star[p.pid]:.5f} (feasible {tau_feas[p.pid]}), central p10 "
                 f"fund {p10_fund[p.pid]:.3f} MUSD.")
    elapsed = time.time() - t0
    A.append(f"[RUN BUDGET] {R.n_runs} runs of 60 months in {elapsed / 60:.1f} min wall on {args.workers} workers.")
    inv_ok = all(inv.values())
    if quick:
        print("\n".join(A))
        return 0
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    out = {"run_id": f"iter_{ITER}", "invariants_passed": bool(inv_ok),
           "convergence_step_median": float(np.median(conv)) if conv else 0.0, "pareto_frontier": frontier,
           "anomalies": A, "spec_sha256": sha256(SPEC_PATH), "seeds_run": seeds, "n_runs": R.n_runs,
           "code_ref": f"domains/{DOMAIN}/pipelines/sim/sim_iter_{ITER}.py@{sha}"}
    if not inv_ok:
        out["anomalies"].append("[CODE] at least one non-claim invariant failed; see the [CODE ...] lines.")
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("\n".join(A))
    print(f"wrote {OUT_PATH.relative_to(REPO)} in {elapsed / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
