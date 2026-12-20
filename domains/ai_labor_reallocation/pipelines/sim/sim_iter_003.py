"""Agent 3 simulation for ai_labor_reallocation iter_003 (churn-closure mechanism).

Implements domains/ai_labor_reallocation/runs/iter_003/02_mechanism_spec.yaml (sections B.0-B.17). The change log
tags R-24..R-44 of the spec are cited inline; rules not restated there are as iter_002 (R-01..R-23) and follow
sim_iter_002.py line by line. sim_iter_001.py and sim_iter_002.py are never edited; the matching primitives
(deferred acceptance, serial-dictatorship fast path, vectorized blocking-pair check, samplers) are imported from them
unchanged.

Usage: .venv/bin/python domains/ai_labor_reallocation/pipelines/sim/sim_iter_003.py [--workers 4] [--quick]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
for p in (str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from engine.mechanisms.matching import MatchingMechanism  # noqa: E402
from engine.solvers.bisection import bisect  # noqa: E402
from engine.solvers.paired_ci import paired_ci, paired_differences  # noqa: E402
from engine.solvers.pareto import pareto_mask  # noqa: E402
import sim_iter_002 as s2  # noqa: E402
from sim_iter_001 import blocking_pairs, largest_remainder, serial_dictatorship, su  # noqa: E402

DOMAIN = "ai_labor_reallocation"
ITER = "003"
RUN_DIR = REPO / "domains" / DOMAIN / "runs" / f"iter_{ITER}"
SPEC_PATH = RUN_DIR / "02_mechanism_spec.yaml"
OUT_PATH = RUN_DIR / "03_sim_results.json"


class AILaborDeferredAcceptance(s2.AILaborDeferredAcceptance):
    """Worker-proposing deferred acceptance (unchanged from iter_001/002); a MatchingMechanism."""


assert isinstance(AILaborDeferredAcceptance(), MatchingMechanism)

# ----------------------------------------------------------------------------- B.1 constants (UNCHANGED + NEW)
N_F, N_W0, J0, MS0 = s2.N_F, s2.N_W0, s2.J0, s2.MS0
PHI0, MU, H_MYOPIC, T_CR, T_TRAINED = s2.PHI0, s2.MU, s2.H_MYOPIC, s2.T_CR, s2.T_TRAINED
GAMMA_E, GAMMA_V, AB_OUT, KAPPA_V, OMEGA_V, D_VOUCH = s2.GAMMA_E, s2.GAMMA_V, s2.AB_OUT, s2.KAPPA_V, s2.OMEGA_V, s2.D_VOUCH
LAMBDA_MCPF, BETA, SIGMA_W, W_M, T_STEPS = s2.LAMBDA_MCPF, s2.BETA, s2.SIGMA_W, s2.W_M, s2.T_STEPS
RHO_REV, E_CRED_FRAC, T_REHIRE = s2.RHO_REV, s2.E_CRED_FRAC, s2.T_REHIRE
ITS, ITS_CHECK, SC, SC_LOW, SC_HIGH = s2.ITS, s2.ITS_CHECK, s2.SC, s2.SC_LOW, s2.SC_HIGH
TAU_LO, TAU_HI = 0.0, 0.03
W_IDLE = 12          # R-29
N_SP = 4             # R-34 round(0.2 * 20)
PP_MARGIN = 1.0      # R-26
H_EXIT_CENTRAL, PS_CENTRAL = 0.02, 0.5      # R-37
H_EXIT_HIGH, PS_HIGH = 0.12, 0.25
SEEDS = list(range(64))
PILOT = list(range(16))
SEL = list(range(32))
SCREEN_SEEDS = list(range(16))
SCREEN_RANKS = [0, 4, 9, 14, 19]
N_SCREEN_MAX = 4
ARMS = ("central_no_exit", "rate_cycle", "bandwidth_slack", "vendor_replacement_stress", "ai_capability_jump",
        "demand_tail_t36", "adversarial_stress", "strategic_poacher", "pool_exit_high")
SCENARIOS = ("central",) + ARMS
OBJS = s2.OBJS
WEIGHTS = s2.WEIGHTS
ST_FUTURE, ST_POOL, ST_TRAIN, ST_JUN, ST_MID, ST_SEN, ST_EXIT, ST_OCC = 0, 1, 2, 3, 4, 5, 6, 7
rhu, round_half_up, med, q = s2.rhu, s2.round_half_up, s2.med, s2.q


# ----------------------------------------------------------------------------- policy (B.12)
@dataclass(frozen=True)
class Policy:
    s: float
    cap: float
    claw: float
    vouch: float
    nb: float
    life: float
    vest: int = 0      # clawback_vesting_rule
    qrule: int = 0     # net_additionality_quota_counting_rule
    dindex: int = 0    # net_additionality_baseline_demand_index
    idle: int = 0      # idle_fund_levy_rebate_rule
    scope: int = 1     # corporate_group_debit_scope
    ptc: float = 0.0   # poach_training_compensation_share
    obw: float = 0.0

    @property
    def pid(self) -> str:
        return (f"s{int(round(self.s * 100)):02d}_k{int(self.cap)}_c{int(self.claw):02d}_v{int(self.vouch):02d}"
                f"_b{int(self.nb):02d}_l{int(self.life):02d}_r{self.vest}{self.qrule}{self.dindex}{self.idle}"
                f"_g{self.scope}_p{int(round(self.ptc * 10)):02d}")

    def levers(self, tau: float) -> dict:
        return {"apprenticeship_wage_credit_share": self.s, "senior_mentorship_ratio_cap": self.cap,
                "clawback_retention_months": self.claw, "voucher_retraining_months": self.vouch,
                "net_additionality_baseline_months": self.nb, "per_worker_lifetime_credit_months": self.life,
                "over_bandwidth_credit_share": self.obw, "clawback_vesting_rule": float(self.vest),
                "net_additionality_quota_counting_rule": float(self.qrule),
                "net_additionality_baseline_demand_index": float(self.dindex),
                "idle_fund_levy_rebate_rule": float(self.idle), "corporate_group_debit_scope": float(self.scope),
                "poach_training_compensation_share": self.ptc, "training_levy_rate": tau}


H = dict(vest=1, qrule=1, dindex=1, idle=1, scope=2, ptc=0.5)
SQ_POL = Policy(0.0, 1.0, 0.0, 0.0, 0.0, 12.0)
VO_POL = Policy(0.0, 1.0, 0.0, 12.0, 0.0, 12.0, idle=1)
REF_POL = Policy(0.35, 1.0, 24.0, 0.0, 12.0, 12.0, **H)


def policy_set() -> list[Policy]:
    """B.12: 38 policies."""
    ps = [SQ_POL, VO_POL]
    ps += [Policy(s, 1.0, 24.0, 0.0, nb, L, **H) for s in (0.15, 0.25, 0.35, 0.5) for nb in (0.0, 12.0)
           for L in (6.0, 12.0)]
    r = REF_POL
    ps += [replace(r, vest=0), replace(r, qrule=0), replace(r, dindex=0), replace(r, idle=0), replace(r, scope=1),
           replace(r, ptc=0.0), replace(r, ptc=1.0)]
    ps += [Policy(0.35, 1.0, 24.0, 0.0, 12.0, 12.0)]
    ps += [Policy(s, 1.0, c, 0.0, 12.0, 12.0, **H) for s in (0.25, 0.35) for c in (0.0, 12.0)]
    ps += [Policy(s, 2.0, 24.0, 0.0, 12.0, 12.0, **H) for s in (0.25, 0.5)]
    ps += [Policy(s, 1.0, 24.0, 0.0, 24.0, 12.0, **H) for s in (0.25, 0.5)]
    ps += [Policy(s, 1.0, 24.0, 12.0, 12.0, 12.0, **H) for s in (0.15, 0.25, 0.35, 0.5)]
    assert len(ps) == 38 and len({p.pid for p in ps}) == 38, len(ps)
    return ps


def theta_c(p: Policy) -> list:
    """B.11 termination triggers: PC, Theta_fix = {E, c-1, c, c+1} within [1, 59], PP."""
    E = int(min(T_CR, p.life))
    c = int(p.claw)
    fix = sorted(v for v in {E, c - 1, c, c + 1} if 1 <= v <= 59)
    return ["PC"] + fix + ["PP"]


def theta_rot(p: Policy) -> list:
    E = int(min(T_CR, p.life))
    c = int(p.claw)
    tc_ = c if 1 <= c <= 59 else E
    return ["PC", tc_, "PP"]


def variants(p: Policy) -> list:
    """(kind, trigger): T termination-only, FT flood + termination, ROT affiliate rotation, LAU launder, FL pure flood."""
    v = [("T", tr) for tr in theta_c(p)] + [("FT", tr) for tr in theta_c(p)]
    v += [("ROT", tr) for tr in theta_rot(p)] + [("LAU", None), ("FL", None)]
    return v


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
    rank_of: np.ndarray
    sp: np.ndarray


def build_ctx(seed: int, P: float) -> SeedCtx:
    b = s2.build_ctx(seed, P)  # streams 0..7 exactly as iter_002
    N = b.init["N"]
    rng8 = np.random.default_rng(np.random.SeedSequence([seed, 8]))
    sp = np.array(sorted(rng8.permutation(N_F)[:N_SP]), dtype=np.int64)
    rng9 = np.random.default_rng(np.random.SeedSequence([seed, 9]))
    b.pre["uocc"] = rng9.random((T_STEPS, N))
    rank_of = np.empty(N_F, dtype=np.int64)
    rank_of[b.rank_order] = np.arange(N_F)
    return SeedCtx(seed, b.draws, b.firm, b.init, b.pre, b.calib, b.bounds_ok, b.rank_order, rank_of, sp)


def make_seed(seed: int) -> SeedCtx:
    """R-01 two-pass fixed point on the realised pre-AI promotion flow P (central world incl. pool exit 0.02)."""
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
        delta_override: str | None = None, a_v_override: float | None = None, selftest: bool = False) -> dict:
    d, fd, cal, init, pre = ctx.draws, ctx.firm, ctx.calib, ctx.init, ctx.pre
    w_J, h_sep, T_JM, T_MS = d["w_J"], d["h_sep"], d["T_JM"], d["T_MS"]
    span = d["span"]
    r_base = fd["r_f"].copy()
    a_v = d["a_v"] if a_v_override is None else a_v_override
    adv = scenario == "adversarial_stress"
    sp_on = scenario == "strategic_poacher"
    if scenario == "bandwidth_slack":
        r_base = np.full(N_F, 15.0)
        span = 4.0
    if scenario == "central_no_exit":
        h_exit, ps = 0.0, PS_CENTRAL
    elif scenario == "pool_exit_high":
        h_exit, ps = H_EXIT_HIGH, PS_HIGH
    else:
        h_exit, ps = H_EXIT_CENTRAL, PS_CENTRAL
    if s_pt is None:
        s_pt = 0.5 if adv else 0.0
    zeta_mult = 2.0 if adv else 1.0
    m_AI = 1.0 + fd["u_f"]
    w_Sf = fd["w_Sf"]
    delta_ms = cal["delta_ms"]
    phi1 = MU * W_M / w_J
    s, cap_k, claw, V_l, Nb, Lcap, obw = pol.s, pol.cap, pol.claw, pol.vouch, int(pol.nb), pol.life, pol.obw
    vest, qrule, dindex, idle_rule, scope, ptc = pol.vest, pol.qrule, pol.dindex, pol.idle, pol.scope, pol.ptc
    E_eff = min(T_CR, Lcap)
    is_sp = np.zeros(N_F, dtype=bool)
    if sp_on:
        is_sp[ctx.sp] = True
    rank_of, rank_order = ctx.rank_of, ctx.rank_order
    grp = np.arange(N_F) if scope == 1 else rank_of // 2
    partner = rank_order[rank_of ^ 1]

    def delta_t(t):
        if delta_override == "pre_ai":
            return 1.0
        if scenario in ("central", "central_no_exit", "bandwidth_slack", "adversarial_stress", "strategic_poacher",
                        "pool_exit_high"):
            return 1.0 + d["dE"]
        if scenario == "rate_cycle":
            return 1.0 + d["dE"] * max(0.0, 1.0 - t / 24.0)
        if scenario == "vendor_replacement_stress":
            return 1.0 - a_v
        if scenario == "ai_capability_jump":
            return 1.0 + d["dE"] if t < 24 else 1.0 + 2.0 * d["dE"]
        if scenario == "demand_tail_t36":
            return 1.0 + d["dE"] if t < 36 else 1.0 + 3.0 * d["dE"]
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
    cred = np.zeros(N, dtype=bool)
    s_i = np.zeros(N)
    life = np.zeros(N)
    cred_recv = np.zeros(N)
    ncm = np.zeros(N, dtype=np.int64)
    tc = np.zeros(N)
    paid_last = np.full(N, -1, dtype=np.int64)
    last_emp = np.full(N, -1, dtype=np.int64)
    last_sep = np.full(N, -999, dtype=np.int64)
    vouchered = np.zeros(N, dtype=bool)
    completed = np.zeros(N, dtype=bool)
    spell = np.zeros(N, dtype=np.int64)
    train_start = np.full(N, -1, dtype=np.int64)
    train_end = np.full(N, -1, dtype=np.int64)
    debit = np.zeros(N_F, dtype=np.int64)  # indexed by enforcement group id
    UH = np.zeros((T_STEPS, N_F))
    OutG = np.zeros(T_STEPS)
    ab, taste, tb, entry_month = pre["ab"], pre["taste"], pre["tb"], pre["entry_month"]
    usep, upoach, uexit, ums, Lv, ucomp, ucred, uocc = (pre["usep"], pre["upoach"], pre["uexit"], pre["ums"],
                                                       pre["L"], pre["ucomp"], pre["ucred"], pre["uocc"])
    theta = init["theta"]
    dev_firm, aff_firm, kind, trig = -1, -1, None, None
    if deviation is not None:
        rank, kind, trig = deviation
        dev_firm = int(rank_order[rank])
        aff_firm = int(partner[dev_firm])
    flood_dev = kind in ("FT", "FL")

    def counts(st):
        return np.bincount(firm[status == st], minlength=N_F)

    J_raw = fund = 0.0
    Pi = np.zeros(N_F)
    U_disc = NT_disc = X_disc = U_sum = 0.0
    surp_disc = tuition_disc = rev_disc = out_disc = review_disc = 0.0
    credits_tot = clawback_tot = poachfee_tot = origin_fee_tot = 0.0
    hires = credited_hires = 0
    hires_f = np.zeros(N_F, dtype=np.int64)
    cred_f = np.zeros(N_F, dtype=np.int64)
    n_markets = n_block = audit_markets = audit_mismatch = 0
    exits_cum = occ_cum = 0
    terminations = promotions = 0
    n_clawbacks = 0
    debits_added = 0
    viol: list[str] = []
    ms36 = None
    cred_promoted = cred_lost = 0
    relabel_requests = relabel_credits = 0
    relabel_fail: dict[str, int] = {}
    RC_m = np.zeros(N_F)
    RC_j = np.zeros(N_F)
    cred_only_n = 0
    max_review_hours = 0.0
    strategic_poaches = exo_poaches = 0
    side_hires = side_credited = 0
    quota_overbw = 0
    quota_overbw_weight = 0.0
    idle_months = 0
    junior_months = 0
    b0 = None
    mech = AILaborDeferredAcceptance() if audit else None
    kk = np.arange(H_MYOPIC)
    disc_k = BETA ** kk
    transfer_ok = True

    def npv(lam, qv, tau_, c_rev, pf, eps, s_=None):
        s_ = s if s_ is None else s_
        surv = ((1.0 - h_sep) ** kk)[None, :] * (1.0 - pf)[:, None] ** np.maximum(0, kk - T_TRAINED)[None, :]
        ek = kk[None, :] * lam[:, None]
        phi = PHI0 + (phi1 - PHI0) * np.minimum(ek / T_JM, 1.0)
        jun = ek < T_JM
        credit = s_ * qv[:, None] * (kk[None, :] < E_eff) * w_J
        pi_j = ((1.0 - s_pt) * w_J * m_AI[:, None] * (phi - PHI0) + w_J * m_AI[:, None] * PHI0 - w_J + credit
                - c_rev[:, None])
        pi_m = (MU - 1.0) * W_M - tau_ * (1.0 - eps) * W_M
        return (disc_k[None, :] * surv * np.where(jun, pi_j, pi_m)).sum(axis=1)

    def lam_now(span_eff):
        Sf_, Jf_ = counts(ST_SEN), counts(ST_JUN)
        return np.where(Jf_ == 0, 1.0, np.minimum(1.0, span_eff * Sf_ / np.maximum(Jf_, 1)))

    def vested(i):
        if vest == 0:
            return tenure[i] >= claw
        return e[i] >= T_JM and tenure[i] >= claw

    def reset_spell(i):
        cred[i] = False
        cred_recv[i] = 0.0
        ncm[i] = 0
        tc[i] = 0.0
        tenure[i] = 0

    # reference NPV and logit scale from the t = 0 state (B.5)
    span0 = np.minimum(span, RHO_REV * 160.0 / r_t(0))
    npv_ref = npv(lam_now(span0), np.zeros(N_F), 0.0, r_t(0) * w_Sf / 160.0, p_t(0), 0.0, s_=0.0)
    zeta = zeta_mult * max(0.5, (math.sqrt(3.0) / math.pi) * float(np.std(npv_ref)) / w_J)

    for t in range(T_STEPS):
        bt = BETA ** t
        rf = r_t(t)
        pf = p_t(t)
        eps = eps_t(t)
        c_rev = rf * w_Sf / 160.0
        span_eff = np.minimum(span, RHO_REV * 160.0 / rf)
        max_review_hours = max(max_review_hours, float(np.max(span_eff * rf)))
        Dt = delta_t(t)
        idle_t = int(idle_rule == 1 and t >= W_IDLE and OutG[t - W_IDLE:t].sum() == 0.0)
        idle_months += idle_t
        tau_t = tau * (1 - idle_t)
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
        ncm[sep] = 0
        tc[sep] = 0.0
        firm[sep] = -1
        tenure[sep] = 0
        PF_paid = np.zeros(N_F)
        OF_paid = np.zeros(N_F)
        OF_recv = np.zeros(N_F)
        moved = np.zeros(N, dtype=bool)
        jun = status == ST_JUN
        cand = np.nonzero(jun & (tenure >= T_TRAINED) & (upoach[t] < pf[np.where(jun, firm, 0)]))[0]
        if cand.size:
            Sf = counts(ST_SEN)
            Jf = counts(ST_JUN)
            spare = np.floor(span_eff * Sf).astype(np.int64) - Jf
            spare[is_sp] = np.iinfo(np.int64).min // 2
            for i in cand:
                f = int(firm[i])
                sp_ = spare.copy()
                sp_[f] = np.iinfo(np.int64).min
                g = int(np.argmax(sp_))
                if sp_[g] <= 0:
                    continue
                if cred[i]:
                    cred_lost += 1
                pfee = cred_recv[i] if (cred[i] and not vested(i)) else 0.0
                ofee = ptc * max(0.0, tc[i] - cred_recv[i])
                PF_paid[g] += pfee
                OF_paid[g] += ofee
                OF_recv[f] += ofee
                firm[i] = g
                reset_spell(i)
                last_emp[i] = f
                last_sep[i] = t
                spare[f] += 1
                spare[g] -= 1
                moved[i] = True
                exo_poaches += 1
        # S2b strategic poaching (R-34)
        if sp_on:
            lam_sp = lam_now(span_eff)
            nv0 = npv(lam_sp, np.zeros(N_F), tau_t, c_rev, pf, eps)
            chi0 = 2.0 / (1.0 + np.exp(-(nv0 - npv_ref) / (zeta * w_J)))
            Sf = counts(ST_SEN)
            Mf = counts(ST_MID)
            Jf = counts(ST_JUN)
            D0 = round_half_up(theta * (Mf + Sf) * Dt * chi0)
            bwn = np.floor(span_eff * Sf).astype(np.int64)
            for g in ctx.sp:
                g = int(g)
                room = max(0, int(min(D0[g], bwn[g]) - Jf[g]))
                if room <= 0:
                    continue
                jun = status == ST_JUN
                cidx = np.nonzero(jun & (tenure >= T_TRAINED) & ~moved & ~is_sp[np.where(jun, firm, 0)])[0]
                if cidx.size == 0:
                    continue
                surv = ((1.0 - h_sep) ** kk) * (1.0 - pf[g]) ** np.maximum(0, kk - T_TRAINED)
                Ek = e[cidx][:, None] + kk[None, :]
                phi = PHI0 + (phi1 - PHI0) * np.minimum(Ek / T_JM, 1.0)
                pij = ((1.0 - s_pt) * w_J * m_AI[g] * (phi - PHI0) + w_J * m_AI[g] * PHI0 - w_J - c_rev[g])
                pim = (MU - 1.0) * W_M - tau_t * (1.0 - eps) * W_M
                val = (disc_k[None, :] * surv[None, :] * np.where(Ek < T_JM, pij, pim)).sum(axis=1)
                pfee = np.array([cred_recv[i] if (cred[i] and not vested(i)) else 0.0 for i in cidx])
                ofee = ptc * np.maximum(0.0, tc[cidx] - cred_recv[cidx])
                net = val - pfee - ofee
                order = np.lexsort((cidx, -net))
                for oi in order:
                    if room <= 0 or net[oi] <= 0:
                        break
                    i = int(cidx[oi])
                    f = int(firm[i])
                    ug = math.log1p(span_eff[g] * Sf[g] / max(Jf[g], 1)) + taste[i, g]
                    uf = math.log1p(span_eff[f] * Sf[f] / max(Jf[f], 1)) + taste[i, f]
                    if not ug > uf:
                        continue
                    if cred[i]:
                        cred_lost += 1
                    PF_paid[g] += pfee[oi]
                    OF_paid[g] += ofee[oi]
                    OF_recv[f] += ofee[oi]
                    firm[i] = g
                    reset_spell(i)
                    last_emp[i] = f
                    last_sep[i] = t
                    moved[i] = True
                    Jf[f] -= 1
                    Jf[g] += 1
                    room -= 1
                    strategic_poaches += 1
        # S3 firm-initiated terminations (deviation runs)
        claw_f = np.zeros(N_F)
        NT_t = 0
        side_list = np.zeros(0, dtype=np.int64)
        if deviation is not None and kind != "FL":
            base = (status == ST_JUN) & (firm == dev_firm)
            if kind == "LAU":
                term = base & ~cred & (tenure >= 1) & (e + 1.0 <= E_CRED_FRAC * T_JM)
            else:
                term = base & cred
                if trig == "PC":
                    term &= (paid_last == t - 1) & ((tenure + 1 >= T_CR) | (life >= Lcap))
                elif trig == "PP":
                    term &= (tenure >= claw) & (e >= T_JM - PP_MARGIN) & (e < T_JM)
                else:
                    term &= tenure == int(trig)
            idx = np.nonzero(term)[0]
            for i in idx:
                if cred[i] and not vested(i):
                    claw_f[dev_firm] += cred_recv[i]
                    n_clawbacks += 1
                db = 1 if vest == 0 else max(1, int(ncm[i]))
                debit[grp[dev_firm]] += db
                debits_added += db
                if cred[i]:
                    cred_lost += 1
                last_emp[i] = dev_firm
                last_sep[i] = t
                status[i] = ST_POOL
                spell[i] = 0
                firm[i] = -1
                reset_spell(i)
            NT_t = int(idx.size)
            terminations += NT_t
            if kind in ("ROT", "LAU"):
                side_list = idx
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
        ncm[pr] = 0
        tc[pr] = 0.0
        # S6 pool: entrants, returning trainees, occupational exit (R-37), voucher enrollment
        status[(entry_month == t) & (status == ST_FUTURE)] = ST_POOL
        ret = (status == ST_TRAIN) & (train_end == t)
        if ret.any():
            ridx = np.nonzero(ret)[0]
            comp = ucomp[ridx] < np.minimum(1.0, V_l / Lv[ridx])
            ci = ridx[comp]
            if adv:
                co = ci[ucred[ci] < 0.5]
                cred_only_n += co.size
                ci = ci[ucred[ci] >= 0.5]
            e[ci] = np.maximum(e[ci], np.minimum(e[ci] + OMEGA_V * Lv[ci], E_CRED_FRAC * T_JM))
            completed[ridx[comp]] = True
            status[ridx] = ST_POOL
            spell[ridx] = 0
        if h_exit > 0:
            oc = (status == ST_POOL) & (spell >= 1) & (uocc[t] < h_exit)
            if oc.any():
                status[oc] = ST_OCC
                occ_cum += int(oc.sum())
        if V_l > 0:
            enr = (status == ST_POOL) & (spell >= D_VOUCH) & ~vouchered
            if enr.any():
                status[enr] = ST_TRAIN
                vouchered[enr] = True
                train_start[enr] = t
                train_end[enr] = t + round_half_up(Lv[enr])
        # S7 posting (B.5 two-pass quantal rule + best-response top-up R-25)
        Sf = counts(ST_SEN)
        Mf = counts(ST_MID)
        Jf = counts(ST_JUN)
        bw = np.floor(span_eff * Sf).astype(np.int64)
        active = (status == ST_JUN) & cred & (tenure < T_CR) & (life < Lcap)
        Cf = np.bincount(firm[active], minlength=N_F)
        capf = np.floor(cap_k * Sf).astype(np.int64)
        X_ind = Dt if dindex == 1 else 1.0
        b_ft = theta * (Mf + Sf) * (h_sep + 1.0 / T_JM) * X_ind
        if t == 0:
            b0 = b_ft.copy()
        Q = Nb * b_ft
        if Nb > 0:
            lo = t - Nb
            pad = max(0, -lo)
            Ubase = pad * b0 + UH[max(0, lo):t].sum(axis=0)
        else:
            Ubase = np.zeros(N_F)
        G = np.maximum(0.0, Q - Ubase) if Nb > 0 else np.zeros(N_F)
        dbt = debit[grp].astype(float)

        def vac(qv, nv):
            chi = 2.0 / (1.0 + np.exp(-(nv - npv_ref) / (zeta * w_J)))
            D = round_half_up(theta * (Mf + Sf) * Dt * chi)
            return np.maximum(0, np.minimum(D, bw) - Jf)

        NPV1 = npv(lam, np.ones(N_F), tau_t, c_rev, pf, eps)
        NPV0 = npv(lam, np.zeros(N_F), tau_t, c_rev, pf, eps)
        V1 = vac(1, NPV1)
        V0 = vac(0, NPV0)
        qf = (s > 0) & (Cf < capf) & (V1 > G + dbt)
        V_QR = np.where(qf, V1, V0)
        Vf = V_QR.copy()
        A_ = np.maximum(0, bw - Jf)
        B_ = np.maximum(0, capf - Cf)
        K_ = (G + dbt) if qrule == 0 else dbt
        if s > 0:
            V_top = np.minimum(A_, np.floor(K_ + B_ + 1e-9).astype(np.int64))

            def ncr(V):
                if qrule == 0:
                    return np.minimum(B_, np.maximum(0.0, V - G - dbt))
                return np.where(G > 0, 0.0, np.minimum(B_, np.maximum(0.0, V - dbt)))

            dn = ncr(V_top) - ncr(V_QR)
            dPi_block = dn * NPV1 + ((V_top - V_QR) - dn) * NPV0
            ok = (V_top > V_QR) & (dPi_block > 0)
            if qrule == 1:
                ok &= G <= 0
            Vf = np.where(ok, V_top, V_QR)
        Vf[is_sp] = 0
        if flood_dev:
            Vf[dev_firm] = max(int(Vf[dev_firm]), int(math.floor(K_[dev_firm] + B_[dev_firm] + 1e-9)), 0)
        Vf = Vf.astype(np.int64)
        pool_at_open = status == ST_POOL
        Crun = Cf.copy()
        Ub_run = Ubase.copy()

        def credit_decision(i, f, j_after, mode, skip=False):
            """B.7 E1-E9 and the debit (R-35 single function; mode 'hire' or 'dry_run')."""
            if not skip:
                if not (mode == "hire" and pool_at_open[i]):
                    return False, 0.0, "E1"
                if ever_mid[i]:
                    return False, 0.0, "E2"
                if e[i] > E_CRED_FRAC * T_JM + 1e-12:
                    return False, 0.0, "E3"
                le = int(last_emp[i])
                if le >= 0 and grp[le] == grp[f] and t - last_sep[i] < T_REHIRE:
                    return False, 0.0, "E4"
                if life[i] >= Lcap:
                    return False, 0.0, "E5"
                if Nb > 0:
                    cnt = Ub_run[f] if qrule == 0 else Ubase[f]
                    if cnt < Q[f] - 1e-9:
                        return False, 0.0, "E7"
                if Crun[f] >= capf[f]:
                    return False, 0.0, "E8"
            share = s if j_after <= bw[f] else obw * s
            if s <= 0 or share <= 0:
                return False, 0.0, "E9"
            if debit[grp[f]] > 0:
                if mode == "hire":
                    debit[grp[f]] -= 1
                return False, 0.0, "debit"
            return True, share, None

        if adv:  # live relabel harness (R-35), no state change
            RC_m_new = RC_m + (0.1 / 12.0) * Mf
            RC_j_new = RC_j + (0.1 / 12.0) * Jf
            n_m = (np.floor(RC_m_new) - np.floor(RC_m)).astype(np.int64)
            n_j = (np.floor(RC_j_new) - np.floor(RC_j)).astype(np.int64)
            RC_m, RC_j = RC_m_new, RC_j_new
            for f in np.nonzero((n_m + n_j) > 0)[0]:
                mids = np.nonzero((status == ST_MID) & (firm == f))[0]
                juns = np.nonzero((status == ST_JUN) & (firm == f) & ~cred)[0]
                cands = list(mids[np.lexsort((mids, e[mids]))][:n_m[f]]) + list(juns[np.lexsort((juns, e[juns]))][:n_j[f]])
                for i in cands:
                    relabel_requests += 1
                    ok_, _, why = credit_decision(int(i), int(f), int(Jf[f]), "dry_run", skip=selftest)
                    relabel_credits += int(ok_)
                    key = why or "credited"
                    relabel_fail[key] = relabel_fail.get(key, 0) + 1
        # S8 side hires (rotation and launder deviations) then the market
        Jrun = Jf.copy()
        unc_hires: list[tuple[int, int]] = []
        J_pre = Jf.copy()
        cap_used = np.zeros(N_F, dtype=np.int64)

        def do_hire(i, f):
            nonlocal hires, credited_hires, quota_overbw, quota_overbw_weight
            status[i] = ST_JUN
            firm[i] = f
            spell[i] = 0
            reset_spell(i)
            paid_last[i] = -1
            hires += 1
            hires_f[f] += 1
            Jrun[f] += 1
            cr, share, _ = credit_decision(i, f, int(Jrun[f]), "hire")
            le = int(last_emp[i])
            if cr and le >= 0 and grp[le] == grp[f] and t - last_sep[i] < T_REHIRE:
                viol.append(f"t{t}: same-group rehire credited (credits)")
            if cr:
                cred[i] = True
                s_i[i] = share
                Crun[f] += 1
                credited_hires += 1
                cred_f[f] += 1
                if Nb > 0 and (Ub_run[f] if qrule == 0 else Ubase[f]) < Q[f] - 1e-9:
                    viol.append(f"t{t}: credited below quota (quota)")
            else:
                cred[i] = False
                s_i[i] = 0.0
                if qrule == 0:
                    UH[t, f] += 1
                    Ub_run[f] += 1
                    if Jrun[f] > bw[f]:
                        quota_overbw += 1
                        quota_overbw_weight += 1.0
                else:
                    unc_hires.append((f, int(Jrun[f])))
            return cr

        if side_list.size:
            a = aff_firm
            room = max(0, int(bw[a] - Jrun[a]))
            for i in sorted(int(x) for x in side_list):
                if room <= 0:
                    break
                if status[i] != ST_POOL:
                    continue
                side_hires += 1
                side_credited += int(do_hire(i, a))
                room -= 1
                cap_used[a] += 1
            Vf[a] = max(0, int(Vf[a] - cap_used[a]))
        pool = np.nonzero(status == ST_POOL)[0]
        P = pool.size
        n_markets += 1
        if P > 0 and Vf.sum() > 0:
            qv_ = np.log1p(span_eff * Sf / np.maximum(Jrun, 1))
            util = np.where(Vf[None, :] > 0, qv_[None, :] + taste[pool], -np.inf)
            z = ab[pool] + GAMMA_E * np.minimum(e[pool] / T_JM, 1.0) + GAMMA_V * completed[pool] + 1e-9 * tb[pool]
            a_ = serial_dictatorship(util, z, Vf)
            if blocking_pairs(util, z, Vf, a_):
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
                fast = {f"w{pool[i]}": (f"f{a_[i]}" if a_[i] >= 0 else None) for i in range(P)}
                if dict(g_assign) != fast or not mech.is_stable(g_assign):
                    audit_mismatch += 1
            hired = np.nonzero(a_ >= 0)[0]
            if hired.size:
                if np.any(np.bincount(a_[hired], minlength=N_F) > Vf):
                    viol.append(f"t{t}: hires exceed vacancies")
                order = hired[np.lexsort((np.arange(hired.size), -z[hired]))]
                for i_loc in order:
                    i = int(pool[i_loc])
                    f = int(a_[i_loc])
                    do_hire(i, f)
        Jpost = counts(ST_JUN)
        compf = np.arange(N_F) != dev_firm
        if np.any((Jpost > np.maximum(bw, J_pre)) & compf):
            viol.append(f"t{t}: compliant firm above bandwidth after hiring (vacancies)")
        if np.any(Crun > np.maximum(capf, Cf)):
            viol.append(f"t{t}: credited above the mentorship cap (credits)")
        if qrule == 1 and unc_hires:
            lam_post = np.where(Jpost == 0, 1.0, np.minimum(1.0, span_eff * Sf / np.maximum(Jpost, 1)))
            nunc = np.zeros(N_F)
            for f, jr in unc_hires:
                nunc[f] += 1
                if jr <= bw[f]:
                    UH[t, f] += lam_post[f]
                else:
                    quota_overbw += 1
            if np.any(UH[t] > nunc + 1e-9) or np.any(UH[t] < -1e-12):
                viol.append(f"t{t}: quota weight out of range (quota)")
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
        ncm[paycr] += 1
        paid_last[paycr] = t
        cred_recv += cr_i
        credits_f = np.bincount(firm[paycr], weights=cr_i[paycr], minlength=N_F)
        credits_t = float(credits_f.sum())
        tc[jun] += c_rev[fj] + wage - y
        junior_months += int(jun.sum())
        trainees = status == ST_TRAIN
        funded = trainees & ((t - train_start) < np.minimum(V_l, round_half_up(Lv)))
        tuition_t = KAPPA_V * w_J * int(funded.sum())
        OutG[t] = credits_t + tuition_t
        base_f = W_M * Mf + w_Sf * Sf
        levy_f = tau * (1.0 - eps) * (1 - idle_t) * base_f
        rev_t = float(levy_f.sum())
        claw_t = float(claw_f.sum())
        pf_t = float(PF_paid.sum())
        of_t = float(OF_paid.sum())
        if abs(of_t - float(OF_recv.sum())) > 1e-6 * max(1.0, of_t):
            viol.append(f"t{t}: origin fees do not net to zero (clawback)")
        out_t = credits_t + tuition_t - claw_t - pf_t
        X_t = occ_cum
        U_t = float((status == ST_POOL).sum() + trainees.sum()) + float((Jf * (1.0 - lam)).sum()) + ps * X_t
        surp_t = float(surpJ_f.sum() - rev_f.sum() + mspart.sum())
        if abs((firmJ_f.sum() + (wage - w_J).sum()) - surpJ_f.sum()) > 1e-6 * max(1.0, abs(surpJ_f.sum())):
            transfer_ok = False
        J_raw += bt * (surp_t - SC * (U_t + its * NT_t) - tuition_t - LAMBDA_MCPF * rev_t)
        U_disc += bt * U_t
        NT_disc += bt * NT_t
        X_disc += bt * X_t
        U_sum += U_t
        surp_disc += bt * surp_t
        tuition_disc += bt * tuition_t
        rev_disc += bt * rev_t
        out_disc += bt * out_t
        fund += bt * (rev_t - out_t)
        credits_tot += credits_t
        clawback_tot += claw_t
        poachfee_tot += pf_t
        origin_fee_tot += of_t
        review_disc += bt * float(rev_f.sum())
        Pi += bt * (firmJ_f + credits_f - rev_f + mspart - levy_f - claw_f - PF_paid - OF_paid + OF_recv)
        spell[status == ST_POOL] += 1
        if np.any(life > Lcap + 1e-9):
            viol.append(f"t{t}: lifetime ledger above cap (credits)")
        if np.any(debit < 0):
            viol.append(f"t{t}: negative debit (clawback)")
        n_emp = int(((status == ST_JUN) | (status == ST_MID) | (status == ST_SEN)).sum())
        n_entered = N_W0 + init["U_init"] + int((entry_month[entry_month >= 0] <= t).sum())
        if n_emp + int((status == ST_POOL).sum() + trainees.sum()) + exits_cum + occ_cum != n_entered:
            viol.append(f"t{t}: headcount mismatch")
        if int((status == ST_OCC).sum()) != occ_cum:
            viol.append(f"t{t}: occupational exit count mismatch (headcount)")
        if idle_rule == 1 and idle_t == 1 and rev_t != 0.0:
            viol.append(f"t{t}: levy collected in an idle month (fund)")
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
    if relabel_credits != 0 and not selftest:
        viol.append("relabel request credited (credits)")
    if max_review_hours > 80.0 + 1e-9:
        viol.append("review hours above 80 (vacancies)")
    return dict(
        J=1e-6 * J_tot, pipeline=(Mf.sum() + Sf.sum()) / MS0, U_sum=U_sum, U_disc=U_disc, NT_disc=NT_disc,
        X_disc=X_disc, fund_outlay=1e-6 * out_disc, fund_balance=1e-6 * fund, ms36=ms36, jun60=Jf.sum() / J0,
        credited_hires=credited_hires, hires=hires, scarring=1e-6 * SC * (U_disc + its * NT_disc),
        review=1e-6 * review_disc, clawback=1e-6 * clawback_tot, poach_fee=1e-6 * poachfee_tot,
        origin_fee=1e-6 * origin_fee_tot, terminations=terminations, n_clawbacks=n_clawbacks,
        debits_added=debits_added, n_markets=n_markets, n_block=n_block, audit_markets=audit_markets,
        audit_mismatch=audit_mismatch, Pi=(1e-6 * Pi).tolist(), hires_f=hires_f.tolist(), cred_f=cred_f.tolist(), dev_firm=dev_firm, aff_firm=aff_firm, viol=viol,
        fund_identity=abs(fund - (rev_disc - out_disc)) <= 1e-6 * max(1.0, abs(fund)), promotions=promotions,
        cred_promoted=cred_promoted, cred_lost=cred_lost, relabel_requests=relabel_requests,
        relabel_credits=relabel_credits, relabel_fail=relabel_fail, cred_only=cred_only_n, transfer_ok=transfer_ok,
        zeta=zeta, occ_exits=occ_cum, strategic_poaches=strategic_poaches, exo_poaches=exo_poaches,
        junior_months=junior_months, side_hires=side_hires, side_credited=side_credited, quota_overbw=quota_overbw,
        quota_overbw_weight=quota_overbw_weight, idle_months=idle_months,
        raw=dict(surp=surp_disc, U=U_disc, NT=NT_disc, X=X_disc, tuition=tuition_disc, rev=rev_disc,
                 deficit=deficit, tvd=BETA ** 60 * TV, its=its, ps=ps),
    )


# ----------------------------------------------------------------------------- parallel helpers
_CTX: dict[int, SeedCtx] = {}


def ctx_for(seed: int) -> SeedCtx:
    if seed not in _CTX:
        _CTX[seed] = make_seed(seed)
    return _CTX[seed]


def _job(args):
    seed, pol, tau, scenario, kw = args
    return run(ctx_for(seed), pol, tau, scenario, **kw)


def _key(job):
    seed, pol, tau, scenario, kw = job
    return (seed, pol.pid, float(tau), scenario, tuple(sorted((k, v) for k, v in kw.items())))


class Runner:
    """Process pool with a result cache: runs with identical inputs are executed once (B.12)."""

    def __init__(self, workers: int):
        self.workers = workers
        self.pool = Pool(workers) if workers > 1 else None
        self.n_runs = 0
        self.cache: dict = {}

    def map(self, jobs):
        todo, seen = [], set()
        for j in jobs:
            k = _key(j)
            if k not in self.cache and k not in seen:
                seen.add(k)
                todo.append(j)
        if todo:
            self.n_runs += len(todo)
            if self.pool is None:
                res = [_job(j) for j in todo]
            else:
                res = self.pool.map(_job, todo, chunksize=max(1, len(todo) // (self.workers * 8)))
            for j, r in zip(todo, res):
                self.cache[_key(j)] = r
        return [(j, self.cache[_key(j)]) for j in jobs]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ci90(d: dict):
    return paired_ci(d, level=0.90, method="empirical")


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
    SQ, VO = pols[0], pols[1]
    by_pid = {p.pid: p for p in pols}

    # ---- calibration (R-01, with pool exit 0.02)
    cal = [r for _, r in R.map([(sd, SQ, 0.0, "central", {"delta_override": "pre_ai", "s_pt": 0.0}) for sd in seeds])]
    R.n_runs += 2 * len(seeds)
    cal_ms = med([r["pipeline"] for r in cal])
    cal_j = med([r["jun60"] for r in cal])
    inv["pre_ai_calibration"] = 0.98 <= cal_ms <= 1.02 and 0.90 <= cal_j <= 1.10

    # ---- benchmark guard (B.12)
    for sd in seeds[:4]:
        ctx_for(sd)
    tb = time.time()
    nb_runs = 20 if not quick else 4
    for k in range(nb_runs):
        run(ctx_for(seeds[k % 4]), REF_POL, 0.0, "central")
    R.n_runs += nb_runs
    bench = (time.time() - tb) / nb_runs
    proj_single = bench * 43628 / 60.0
    A.append(f"[RUN BUDGET] benchmark {nb_runs} central runs of {REF_POL.pid} on one CPU: {bench:.3f} s per run; "
             f"projected {proj_single:.1f} min single-CPU ({proj_single / args.workers:.1f} min on {args.workers} "
             f"workers) for the 43,628-run bound (guard 50 min single-CPU).")
    if proj_single > 50.0 and not quick:
        print("\n".join(A))
        print("[STOP] projected single-CPU time exceeds the 50 minute guard")
        return 1

    # ---- B.10 dual-stress solvent tau*
    tau_star = {SQ.pid: 0.0}
    tau_feas = {SQ.pid: 1}
    conv = []
    bis_res: list = []
    Fcache: dict[str, dict] = {}

    def make_F(p):
        cache = Fcache.setdefault(p.pid, {})

        def F(tau):
            if tau not in cache:
                jobs = [(sd, p, tau, "central", {"erosion": True, "s_pt": 0.0}) for sd in pilot]
                jobs += [(sd, p, tau, "adversarial_stress", {}) for sd in pilot]
                res = R.map(jobs)
                bis_res.extend(r for _, r in res)
                fc = q([r["fund_balance"] for j, r in res if j[3] == "central"], 0.1)
                fa = q([r["fund_balance"] for j, r in res if j[3] == "adversarial_stress"], 0.1)
                cache[tau] = (min(fc, fa), fc, fa)
            return cache[tau][0]
        return F

    for p in pols[1:]:
        F = make_F(p)
        if F(TAU_LO) >= 0:
            tau_star[p.pid], tau_feas[p.pid] = 0.0, 1
            A.append(f"[TAU {p.pid}] tau* = 0 (min p10 fund solvent without a levy; F(0) = {F(TAU_LO):.4f} MUSD).")
        elif F(TAU_HI) < 0:
            tau_star[p.pid], tau_feas[p.pid] = TAU_HI, 0
            _, fc, fa = Fcache[p.pid][TAU_HI]
            A.append(f"[TAU-INFEASIBLE {p.pid}] F(0.03) = {F(TAU_HI):.4f} MUSD < 0 (central-with-erosion p10 {fc:.4f}, "
                     f"adversarial_stress p10 {fa:.4f}; pilot seeds).")
        else:
            r = bisect(F, TAU_LO, TAU_HI, target=0.0, tol=1e-3, max_iter=60, split=0.5)
            tau_star[p.pid], tau_feas[p.pid] = r.high, 1
            conv.append(r.iterations)
            _, fc, fa = Fcache[p.pid][r.high]
            A.append(f"[TAU {p.pid}] tau* = {r.high:.6f} (r.x = {r.x:.6f}, {r.iterations} iterations); F(tau*) = "
                     f"{min(fc, fa):.4f} MUSD (central-with-erosion p10 {fc:.4f}, adversarial_stress p10 {fa:.4f}; "
                     f"binding arm {'adversarial_stress' if fa < fc else 'central-with-erosion'}).")

    # ---- central 38 x 64
    C: dict[str, dict[int, dict]] = {p.pid: {} for p in pols}
    for (sd, p, _, _, _), r in R.map([(sd, p, tau_star[p.pid], "central", {}) for p in pols for sd in seeds]):
        C[p.pid][sd] = r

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

    # ---- Feas_pre with the adversarial_stress 64-seed solvency condition (B.13)
    ADV: dict[str, dict[int, dict]] = {}

    def adv_runs(p):
        if p.pid not in ADV:
            ADV[p.pid] = {}
            for (sd, _, _, _, _), r in R.map([(sd, p, tau_star[p.pid], "adversarial_stress", {}) for sd in seeds]):
                ADV[p.pid][sd] = r
        return ADV[p.pid]

    pre_ok = [p for p in pols if p.s > 0 and tau_feas[p.pid] and p10_fund[p.pid] >= 0
              and sel_v[p.pid]["pipeline_ratio_t60"] >= 1.0 and sel_v[p.pid]["additionality_ratio"] >= 0.5
              and front_sel[p.pid]]
    adv_p10 = {}
    for p in pre_ok:
        adv_p10[p.pid] = q([r["fund_balance"] for r in adv_runs(p).values()], 0.1)
    feas_pre = [p for p in pre_ok if adv_p10[p.pid] >= 0]
    feas_pre.sort(key=lambda p: (-sel_v[p.pid]["J_welfare_musd"], -p.claw, -p.vest, -p.scope, p.cap, p.pid))

    # ---- churn evaluation (B.11)
    SPA: dict[str, dict[int, dict]] = {}

    def sp_runs(p, tau=None):
        key = p.pid if tau is None else f"{p.pid}@{tau}"
        if key not in SPA:
            SPA[key] = {}
            tv = tau_star.get(p.pid, tau) if tau is None else tau
            for (sd, _, _, _, _), r in R.map([(sd, p, tv, "strategic_poacher", {}) for sd in seeds]):
                SPA[key][sd] = r
        return SPA[key]

    def churn(p: Policy, ranks, ss):
        tv = tau_star[p.pid]
        base = {sd: r for (sd, _, _, _, _), r in R.map([(sd, p, tv, "central", {"s_pt": 0.5}) for sd in ss])}
        vs = variants(p)
        jobs = [(sd, p, tv, "central", {"s_pt": 0.5, "deviation": (rk,) + v}) for rk in ranks for v in vs for sd in ss]
        dpi: dict = {}
        dJ6: dict = {}
        dJ3: dict = {}
        flood_pi: dict = {}
        flood_J: dict = {}
        incr_pi: dict = {}
        incr_J: dict = {}
        dfund: list = []
        store: dict = {}
        blocks = markets = 0
        vio: list = []
        vest_chk = []
        rot_side = []
        for (sd, _, _, _, kw), r in R.map(jobs):
            rk, kind, trig = kw["deviation"]
            store[(rk, kind, trig, sd)] = r
            c = base[sd]
            df, af = r["dev_firm"], r["aff_firm"]
            if kind in ("ROT", "LAU"):
                g = r["Pi"][df] + r["Pi"][af] - c["Pi"][df] - c["Pi"][af]
                rot_side.append((kind, trig, r["side_hires"], r["side_credited"], g))
            else:
                g = r["Pi"][df] - c["Pi"][df]
            dj = r["J"] - c["J"]
            dj3 = dj + (ITS - ITS_CHECK) * SC * 1e-6 * (r["NT_disc"] - c["NT_disc"])
            if kind == "FL":
                flood_pi.setdefault(rk, []).append(g)
                flood_J.setdefault(rk, []).append(dj)
            else:
                dpi.setdefault(rk, {}).setdefault(sd, []).append(g)
                dJ6.setdefault((rk, kind, trig), []).append(dj)
                dJ3.setdefault((rk, kind, trig), []).append(dj3)
                dfund.append(r["fund_balance"] - c["fund_balance"])
                if kind in ("T", "FT"):
                    vest_chk.append((r["terminations"], r["n_clawbacks"], r["debits_added"]))
            blocks += r["n_block"]
            markets += r["n_markets"]
            vio += r["viol"]
        for (rk, kind, trig, sd), r in store.items():
            if kind == "FT":
                fl = store[(rk, "FL", None, sd)]
                df = r["dev_firm"]
                incr_pi.setdefault(trig, []).append(r["Pi"][df] - fl["Pi"][df])
                incr_J.setdefault(trig, []).append(r["J"] - fl["J"])
        blocks += sum(c["n_block"] for c in base.values())
        markets += sum(c["n_markets"] for c in base.values())
        best = {rk: [max(v) for v in per.values()] for rk, per in dpi.items()}
        p90_rank = {rk: q(v, 0.9) for rk, v in best.items()}
        med_rank = {rk: med(v) for rk, v in best.items()}
        mJ6 = {k: med(v) for k, v in dJ6.items()}
        mJ3 = {k: med(v) for k, v in dJ3.items()}
        best_var = {}
        for rk, per in dpi.items():
            # variant attaining the best dPi most often at this rank (diagnostic)
            vt = [v for v in vs if v[0] != "FL"]
            cnt: dict = {}
            for sd, lst in per.items():
                cnt[vt[int(np.argmax(lst))]] = cnt.get(vt[int(np.argmax(lst))], 0) + 1
            best_var[rk] = max(cnt, key=cnt.get)
        out = dict(p90=max(p90_rank.values()), p90_rank=p90_rank, med=max(med_rank.values()), best_var=best_var,
                   dJ6=max(mJ6.values()), dJ3=max(mJ3.values()), mJ6=mJ6, mJ3=mJ3,
                   dJ6_arg=max(mJ6, key=mJ6.get), dJ6_p90=max(q(v, 0.9) for v in dJ6.values()),
                   n_var=len([v for v in vs if v[0] != "FL"]), theta=theta_c(p), theta_rot=theta_rot(p),
                   fl_p90={rk: q(v, 0.9) for rk, v in flood_pi.items()},
                   fl_med={rk: med(v) for rk, v in flood_pi.items()},
                   flJ_med={rk: med(v) for rk, v in flood_J.items()}, flJ_p90={rk: q(v, 0.9) for rk, v in flood_J.items()},
                   incr={tr: (med(v), q(v, 0.9), med(incr_J[tr])) for tr, v in incr_pi.items()},
                   fund_med=med(dfund), fund_p10=q(dfund, 0.1), blocks=blocks, markets=markets, viol=vio,
                   vest_chk=vest_chk, rot_side=rot_side, store=store, base=base,
                   per_var_p90={v: max(q([per[sd][i] for sd in per], 0.9) for per in dpi.values())
                                for i, v in enumerate([v for v in vs if v[0] != "FL"])})
        out["pass"] = out["p90"] <= 0 and out["dJ6"] <= 0 and out["dJ3"] <= 0
        return out

    def sp_check(p):
        rr, sq = sp_runs(p), sp_runs(SQ)
        ratio = med([rr[s_]["pipeline"] for s_ in seeds])
        ci = ci90({s_: rr[s_]["J"] - sq[s_]["J"] for s_ in seeds})
        return ratio, ci

    def central_ci(p):
        return ci90({s_: C[p.pid][s_]["J"] - C[SQ.pid][s_]["J"] for s_ in seeds})

    screened: dict[str, dict] = {}
    x_rec = None
    for p in feas_pre[:N_SCREEN_MAX]:
        ch = churn(p, sranks, sseeds)
        ratio_sp, ci_sp = sp_check(p)
        ci_c = central_ci(p)
        ch["sp_ratio"], ch["sp_ci"], ch["c_ci"] = ratio_sp, ci_sp, ci_c
        ch["screen_pass"] = ch["pass"] and ratio_sp >= 1.0 and ci_sp.lower > 0 and ci_c.lower > 0
        screened[p.pid] = ch
        if ch["screen_pass"]:
            x_rec = p
            break
    if x_rec is not None:
        why = "first screen-passing member of Feas_pre in J order"
    elif feas_pre:
        x_rec = feas_pre[0]
        why = "no screened candidate passed; first member of Feas_pre"
    else:
        cand = [p for p in pols if p.s > 0 and tau_feas[p.pid]] or pols[1:]
        x_rec = max(cand, key=lambda p: (sel_v[p.pid]["J_welfare_musd"], p.pid))
        why = "Feas_pre empty; argmax median J over credited tau-feasible policies"
    x_J = max(pols, key=lambda p: (sel_v[p.pid]["J_welfare_musd"], p.pid))
    A.append(f"[DECISION] pre-Feas (before the adversarial solvency condition) = {[p.pid for p in pre_ok]}; "
             f"adversarial_stress 64-seed p10 fund = { {k: round(v, 4) for k, v in adv_p10.items()} }; Feas_pre (J order) "
             f"= {[p.pid for p in feas_pre]}; screened = "
             f"{ {k: ('pass' if v['screen_pass'] else 'fail') for k, v in screened.items()} }; x_rec = {x_rec.pid} ({why}); "
             f"x_J = {x_J.pid}.")
    for pid, v in screened.items():
        A.append(f"[SCREEN {pid}] ranks {sranks}, seeds 0..{sseeds[-1]}, {v['n_var']} termination-bearing variants: max "
                 f"p90 best-variant dPayoff {v['p90']:.4f}, max median dJ {v['dJ6']:.4f} (ITS 6) / {v['dJ3']:.4f} (ITS 3) "
                 f"MUSD; strategic_poacher median pipeline {v['sp_ratio']:.4f}, CI lower {v['sp_ci'].lower:.3f}; central CI "
                 f"lower {v['c_ci'].lower:.3f} -> {'pass' if v['screen_pass'] else 'fail'}.")

    # ---- CLAIM-2 and the BR-check on x_rec (all ranks, all seeds)
    claim2 = churn(x_rec, claim_ranks, seeds) if x_rec.s > 0 else None

    # ---- TAU counterfactual and curve (diagnostics only)
    infeas = sorted([p for p in pols if not tau_feas[p.pid]], key=lambda p: -sel_v[p.pid]["J_welfare_musd"])[:3]
    for p in infeas:
        F = make_F(p)
        A.append(f"[TAU-COUNTERFACTUAL {p.pid}] F(0.05) = {F(0.05):.4f}, F(0.08) = {F(0.08):.4f} MUSD (diagnostic "
                 f"only; outside the training_levy_rate bound, never a policy).")
    curve = {}
    for tv in (0.01, 0.02, 0.03):
        curve[tv] = med([r["J"] for _, r in R.map([(sd, x_rec, tv, "central", {}) for sd in seeds[:16]])])
    A.append(f"[TAU-CURVE] x_rec={x_rec.pid} median J (seeds 0..15, central) at tau 0.01/0.02/0.03 = "
             f"{curve[0.01]:.2f} / {curve[0.02]:.2f} / {curve[0.03]:.2f} MUSD.")

    # ---- other arms on the comparison set
    comp_set = []
    for p in (SQ, VO, x_rec, x_J):
        if p not in comp_set:
            comp_set.append(p)
    arms: dict = {}
    for sc in ARMS:
        arms[sc] = {p.pid: {} for p in comp_set}
        for (sd, p, _, _, _), r in R.map([(sd, p, tau_star[p.pid], sc, {}) for p in comp_set for sd in seeds]):
            arms[sc][p.pid][sd] = r
    # fee ablation of x_rec in strategic_poacher (same tau*)
    fee_runs = {}
    for k in (0.0, 0.5, 1.0):
        pk = replace(x_rec, ptc=k)
        fee_runs[k] = {sd: r for (sd, _, _, _, _), r in
                       R.map([(sd, pk, tau_star[x_rec.pid], "strategic_poacher", {}) for sd in seeds])}

    # ---- diagnostics on ablations (screen subset): VESTING and ROTATION
    def small_churn(p, kinds):
        tv = tau_star.get(p.pid, tau_star[x_rec.pid])
        base = {sd: r for (sd, _, _, _, _), r in R.map([(sd, p, tv, "central", {"s_pt": 0.5}) for sd in sseeds])}
        out = {}
        jobs = [(sd, p, tv, "central", {"s_pt": 0.5, "deviation": (rk,) + v}) for rk in sranks for v in kinds
                for sd in sseeds]
        for (sd, _, _, _, kw), r in R.map(jobs):
            rk, kind, trig = kw["deviation"]
            c = base[sd]
            df, af = r["dev_firm"], r["aff_firm"]
            g = (r["Pi"][df] + r["Pi"][af] - c["Pi"][df] - c["Pi"][af]) if kind in ("ROT", "LAU") else \
                r["Pi"][df] - c["Pi"][df]
            out.setdefault((kind, trig), []).append((g, r["n_clawbacks"], r["debits_added"], r["side_credited"],
                                                    r["clawback"], r["terminations"]))
        return out

    tau_c = int(x_rec.claw) if 1 <= int(x_rec.claw) <= 59 else int(min(T_CR, x_rec.life))
    v_alt = replace(x_rec, vest=1 - x_rec.vest)
    sv = {pp.vest: small_churn(pp, [("T", tau_c)]) for pp in (x_rec, v_alt)}
    for vv in (1, 0):
        lst = sv[vv][("T", tau_c)]
        A.append(f"[VESTING] clawback_vesting_rule {vv} ({'x_rec' if vv == x_rec.vest else 'ablation'}), termination-only "
                 f"at tau_term = {tau_c}, ranks {sranks}, seeds 0..{sseeds[-1]}: clawback repayments "
                 f"{sum(x[1] for x in lst)} of {sum(x[5] for x in lst)} terminations ({sum(x[4] for x in lst):.3f} MUSD), "
                 f"debits {sum(x[2] for x in lst)}; dPayoff p90 {q([x[0] for x in lst], 0.9):.4f}, max "
                 f"{max(x[0] for x in lst):.4f} MUSD.")
    g_alt = replace(x_rec, scope=3 - x_rec.scope)
    rot_kinds = [("ROT", tr) for tr in theta_rot(x_rec)] + [("LAU", None)]
    sg = {pp.scope: small_churn(pp, rot_kinds) for pp in (x_rec, g_alt)}
    for gg in (2, 1):
        parts = []
        for kv in rot_kinds:
            lst = sg[gg][kv]
            parts.append(f"{kv[0]}{'' if kv[1] is None else ' ' + str(kv[1])}: credits on side hires "
                         f"{sum(x[3] for x in lst)}, group dPayoff p90 {q([x[0] for x in lst], 0.9):.4f}")
        A.append(f"[ROTATION] corporate_group_debit_scope {gg} ({'x_rec' if gg == x_rec.scope else 'ablation'}; ranks "
                 f"{sranks}, seeds 0..{sseeds[-1]}): " + "; ".join(parts) + " MUSD.")

    # ---- audit, echo guard, determinism, relabel self-test
    aud = R.map([(sd, p, tau_star[p.pid], "central", {"audit": True}) for p in (SQ, x_rec) for sd in seeds[:8]])
    audit_markets = sum(r["audit_markets"] for _, r in aud)
    audit_mismatch = sum(r["audit_mismatch"] for _, r in aud)
    det_ok = all(r["J"] == C[p.pid][sd]["J"] and r["U_sum"] == C[p.pid][sd]["U_sum"] for (sd, p, _, _, _), r in aud)
    rerun = run(ctx_for(seeds[0]), x_rec, tau_star[x_rec.pid], "central")
    R.n_runs += 1
    det_ok &= rerun["J"] == C[x_rec.pid][seeds[0]]["J"] and rerun["Pi"] == C[x_rec.pid][seeds[0]]["Pi"]
    echo = R.map([(sd, x_rec, tau_star[x_rec.pid], sc, {"a_v_override": av}) for sd in seeds[:2]
                  for sc in ("central", "ai_capability_jump") for av in (0.70, 0.90)])
    echo_ok = True
    for (sd, p, _, sc, _), r in echo:
        r0 = C[p.pid][sd] if sc == "central" else arms[sc][p.pid][sd]
        echo_ok &= r["J"] == r0["J"] and r["U_sum"] == r0["U_sum"] and r["pipeline"] == r0["pipeline"]
    echo_ok &= all(r["relabel_requests"] == 0 and r["cred_only"] == 0 for p in pols for r in C[p.pid].values())
    selft = R.map([(sd, x_rec, tau_star[x_rec.pid], "adversarial_stress", {"selftest": True}) for sd in seeds[:4]])
    selftest_credits = [r["relabel_credits"] for _, r in selft]

    # ---- invariants
    stored = [r for pid in C for r in C[pid].values()] + [r for sc in arms for pid in arms[sc]
                                                          for r in arms[sc][pid].values()]
    stored += cal + [r for _, r in aud] + [r for d_ in ADV.values() for r in d_.values()]
    stored += [r for d_ in SPA.values() for r in d_.values()] + [r for d_ in fee_runs.values() for r in d_.values()]
    stored += bis_res
    viol = [v for r in stored for v in r["viol"]]
    for v in screened.values():
        viol += v["viol"]
    if claim2:
        viol += claim2["viol"]
    inv["headcount"] = not any("headcount" in v for v in viol)
    inv["market_feasibility_and_bandwidth"] = not any("vacancies" in v for v in viol)
    relabel_total = sum(r["relabel_credits"] for r in stored)
    relabel_req = [r["relabel_requests"] for r in stored if r["relabel_requests"] > 0]
    inv["credit_eligibility_ledger_and_live_relabel_harness"] = (not any("credits" in v for v in viol)
                                                                  and relabel_total == 0 and max(selftest_credits) > 0
                                                                  and len(relabel_req) > 0)
    vest_ok = not any("clawback" in v for v in viol)
    if claim2 and x_rec.vest == 1:
        vest_ok &= all(nc == nt and db >= nt for nt, nc, db in claim2["vest_chk"])
    for vv, lst in ((v_alt.vest, sv[v_alt.vest][("T", tau_c)]), (x_rec.vest, sv[x_rec.vest][("T", tau_c)])):
        if vv == 1:
            vest_ok &= all(x[1] == x[5] and x[2] >= x[5] for x in lst)
        else:
            vest_ok &= all(x[1] == (x[5] if tau_c < x_rec.claw else 0) and x[2] == x[5] for x in lst)
    inv["promotion_vested_clawback_and_debit"] = vest_ok
    rot_ok = not any("same-group rehire" in v for v in viol)
    rot_ok &= all(x[3] == 0 for kv in rot_kinds for x in sg[2][kv])
    if claim2 and x_rec.scope == 2:
        rot_ok &= all(sc_ == 0 for (_, _, _, sc_, _) in claim2["rot_side"])
    inv["affiliate_group_rotation_block"] = rot_ok
    inv["net_additionality_quota"] = not any("quota" in v for v in viol)
    fund_ok = all(r["fund_identity"] for r in stored) and all(0 <= v <= 0.03 for v in tau_star.values())
    fund_ok &= all(C[SQ.pid][s_]["fund_outlay"] == 0 for s_ in seeds) and not any("(fund)" in v for v in viol)
    fund_ok &= all(Fcache[p.pid][tau_star[p.pid]][0] >= 0 for p in pols[1:] if tau_feas[p.pid] and tau_star[p.pid] > 0)
    x_adv_p10 = q([r["fund_balance"] for r in adv_runs(x_rec).values()], 0.1)
    fund_ok &= p10_fund[x_rec.pid] >= 0 and x_adv_p10 >= 0
    inv["fund_identity_dual_solvency_and_idle_rule"] = fund_ok
    sc_ok = SC >= 7500.0 and all(r["transfer_ok"] for r in stored)
    for r0 in (C[SQ.pid][seeds[0]], C[x_rec.pid][seeds[0]]):
        rw = r0["raw"]
        for scv, itv, psv in ((SC_LOW, ITS, rw["ps"]), (SC_HIGH, ITS, rw["ps"]), (SC, ITS_CHECK, rw["ps"]),
                              (SC, ITS, 0.25)):
            j_lin = (r0["J"] + (SC - scv) * 1e-6 * (rw["U"] + ITS * rw["NT"]) + (ITS - itv) * scv * 1e-6 * rw["NT"]
                     + (rw["ps"] - psv) * scv * 1e-6 * rw["X"])
            U2 = rw["U"] - (rw["ps"] - psv) * rw["X"]
            j_dir = 1e-6 * (rw["surp"] - scv * (U2 + itv * rw["NT"]) - rw["tuition"] - LAMBDA_MCPF * rw["rev"]
                            - LAMBDA_MCPF * rw["deficit"] + rw["tvd"])
            sc_ok &= abs(j_lin - j_dir) <= 1e-9
    inv["shadow_cost_and_J_structure"] = sc_ok
    inv["echo_chamber_guard"] = echo_ok
    inv["credential_neutrality"] = GAMMA_V == 0.0
    inv["bounds_and_rule_codes"] = all(ctx_for(sd).bounds_ok for sd in seeds) and all(
        0 <= p.s <= 0.5 and 1 <= p.cap <= 4 and 0 <= p.claw <= 24 and 0 <= p.vouch <= 18 and 0 <= p.nb <= 24
        and 6 <= p.life <= 24 and 0 <= p.obw <= 1 and p.vest in (0, 1) and p.qrule in (0, 1) and p.dindex in (0, 1)
        and p.idle in (0, 1) and p.scope in (1, 2) and 0 <= p.ptc <= 1 for p in pols)
    inv["determinism"] = det_ok
    for k, v in inv.items():
        A.append(f"[CODE {k}] {'PASS' if v else 'FAIL'}")
    if viol:
        A.append(f"[CODE violations] {len(viol)}; first: {viol[:3]}")
    A.append(f"[CALIBRATION] pre-AI SQ over {len(seeds)} seeds after the R-01 fixed point (pool exit 0.02): median "
             f"MS60/MS0 = {cal_ms:.4f} (band [0.98, 1.02]), J60/J0 = {cal_j:.4f} (band [0.90, 1.10]); credited "
             f"apprentices of x_rec promoted vs lost before promotion: "
             f"{sum(r['cred_promoted'] for r in C[x_rec.pid].values())} vs "
             f"{sum(r['cred_lost'] for r in C[x_rec.pid].values())} (apprenticeship_completion_rate [0.35, 0.50]; "
             f"censored at t = 60; diagnostic only).")

    # ---- CLAIM-1
    all_runs = list(R.cache.values())
    blocks = sum(r["n_block"] for r in all_runs)
    markets = sum(r["n_markets"] for r in all_runs)
    c1 = blocks == 0 and audit_mismatch == 0 and audit_markets > 0
    A.append(f"[CLAIM-1 all_seed_periods] {'PASS' if c1 else 'FAIL'}: blocking-pair markets = {blocks} of {markets} "
             f"checked across every run (calibration, bisection, central, Feas solvency, arms, screening, claim and "
             f"BR-check deviations, fee ablation, counterfactual, self-test); generic match equals fast path on "
             f"{audit_markets - audit_mismatch} of {audit_markets} non-trivial audit markets.")

    # ---- CLAIM-2
    if claim2 is None:
        c2 = False
        A.append(f"[CLAIM-2 firm_payoff,planner_J] FAIL: x_rec={x_rec.pid} pays no credit "
                 f"(apprenticeship_wage_credit_share = 0); the claim must be shown under a credit.")
    else:
        c2 = claim2["pass"]
        worst_rank = max(claim2["p90_rank"], key=claim2["p90_rank"].get)
        th = ", ".join(str(x) for x in claim2["theta"])
        thr = ", ".join(str(x) for x in claim2["theta_rot"])
        A.append(
            f"[CLAIM-2 firm_payoff,planner_J] {'PASS' if c2 else 'FAIL'}: x_rec={x_rec.pid} "
            f"(apprenticeship_wage_credit_share={x_rec.s}, clawback_retention_months={int(x_rec.claw)}, "
            f"clawback_vesting_rule={x_rec.vest}, corporate_group_debit_scope={x_rec.scope}); baseline = best-response "
            f"compliant vacancy rule; deviant = each of {len(claim_ranks)} firm size ranks (with its affiliate for rotation "
            f"and launder), {len(seeds)} of {len(seeds)} seeds each, {claim2['n_var']} termination-bearing variants: "
            f"termination-only and flood+termination over tau_term [{th}], affiliate rotation over [{thr}], affiliate "
            f"launder; junior_wage_productivity_passthrough_share = 0.5; max over ranks of p90 of best-variant dPayoff = "
            f"{claim2['p90']:.4f} MUSD {'<=' if claim2['p90'] <= 0 else '>'} 0 (rank {worst_rank}; max median "
            f"{claim2['med']:.4f}); max over ranks and variants of median dJ = {claim2['dJ6']:.4f} MUSD "
            f"{'<=' if claim2['dJ6'] <= 0 else '>'} 0 at ITS 6 and {claim2['dJ3']:.4f} MUSD "
            f"{'<=' if claim2['dJ3'] <= 0 else '>'} 0 at ITS 3.")
        n_pos = sum(1 for v in claim2["p90_rank"].values() if v > 0)
        A.append(f"[CLAIM-2 DETAIL] ranks with p90 best-variant dPayoff > 0: {n_pos} of {len(claim_ranks)}; per-rank p90 "
                 + "; ".join(f"r{rk} {v:.4f} ({claim2['best_var'][rk][0]} {claim2['best_var'][rk][1]})"
                             for rk, v in sorted(claim2["p90_rank"].items()))
                 + "; per-variant max-over-ranks p90 dPayoff: "
                 + "; ".join(f"{v[0]} {v[1]}: {x:.4f}" for v, x in claim2["per_var_p90"].items())
                 + f"; median dJ maximised by {claim2['dJ6_arg']} (p90 dJ {claim2['dJ6_p90']:.4f}).")
        A.append("[BR-CHECK] pure over-bandwidth flood (equilibrium best-response check, not a CLAIM-2 clause), x_rec, "
                 f"{len(seeds)} seeds: ranks with p90 dPayoff > 0: "
                 f"{sum(1 for v in claim2['fl_p90'].values() if v > 0)} of {len(claim_ranks)}; "
                 + "; ".join(f"r{rk} p90 {claim2['fl_p90'][rk]:.4f} med {claim2['fl_med'][rk]:.4f} dJ med "
                             f"{claim2['flJ_med'][rk]:.4f}" for rk in sorted(claim2["fl_p90"])) + " MUSD.")
        A.append("[CHURN-INCREMENT] flood+termination minus pure flood, same rank and seed (diagnostic): "
                 + "; ".join(f"tau_term {tr}: dPayoff median {a:.4f} p90 {b:.4f}, dJ median {c:.4f}"
                             for tr, (a, b, c) in claim2["incr"].items()) + " MUSD.")
        A.append(f"[CHURN-FUND] x_rec termination-bearing deviations: fund balance change median {claim2['fund_med']:.4f}, "
                 f"p10 {claim2['fund_p10']:.4f} MUSD.")

    # ---- CLAIM-3 (central and strategic_poacher)
    ratio = med([C[x_rec.pid][s_]["pipeline"] for s_ in seeds])
    diffs = paired_differences({s_: C[x_rec.pid][s_]["J"] for s_ in seeds}, {s_: C[SQ.pid][s_]["J"] for s_ in seeds})
    ci = ci90(diffs)
    cib = paired_ci(diffs, level=0.90, method="bootstrap", n_boot=2000, seed=0)
    spx, sps = arms["strategic_poacher"][x_rec.pid], arms["strategic_poacher"][SQ.pid]
    ratio_sp = med([spx[s_]["pipeline"] for s_ in seeds])
    diffs_sp = paired_differences({s_: spx[s_]["J"] for s_ in seeds}, {s_: sps[s_]["J"] for s_ in seeds})
    ci_sp = ci90(diffs_sp)
    cib_sp = paired_ci(diffs_sp, level=0.90, method="bootstrap", n_boot=2000, seed=0)
    c3 = ratio >= 1.0 and ci.lower > 0 and ratio_sp >= 1.0 and ci_sp.lower > 0

    def cmp(x, lim, strict=False):
        return (">" if x > lim else "<=") if strict else (">=" if x >= lim else "<")
    A.append(f"[CLAIM-3 pipeline_t60,J_ci] {'PASS' if c3 else 'FAIL'}: x_rec={x_rec.pid}; central "
             f"(pool_exit_to_adjacent_occupation_rate_monthly = 0.02, pool_exit_partial_scarring_share = 0.5): median "
             f"MS60/MS0 = {ratio:.4f} {cmp(ratio, 1.0)} 1.0, 90% paired CI (empirical) of J(x_rec)-J(SQ) = "
             f"[{ci.lower:.3f}, {ci.upper:.3f}] MUSD with lower {cmp(ci.lower, 0, True)} 0 ({len(seeds)} seeds), bootstrap "
             f"[{cib.lower:.3f}, {cib.upper:.3f}]; strategic_poacher (strategic_poacher_firm_share = 0.2, "
             f"poach_training_compensation_share = {x_rec.ptc}): median MS60/MS0 = {ratio_sp:.4f} {cmp(ratio_sp, 1.0)} "
             f"1.0, 90% paired CI (empirical) = [{ci_sp.lower:.3f}, {ci_sp.upper:.3f}] MUSD with lower "
             f"{cmp(ci_sp.lower, 0, True)} 0 ({len(seeds)} seeds), bootstrap [{cib_sp.lower:.3f}, {cib_sp.upper:.3f}]; "
             f"SC = 11600.")
    for lab, scv in (("SC_low", SC_LOW), ("SC_high", SC_HIGH)):
        dd = {s_: diffs[s_] + (SC - scv) * 1e-6 * ((C[x_rec.pid][s_]["U_disc"] + ITS * C[x_rec.pid][s_]["NT_disc"])
                                                    - (C[SQ.pid][s_]["U_disc"] + ITS * C[SQ.pid][s_]["NT_disc"]))
              for s_ in seeds}
        c = ci90(dd)
        A.append(f"[SC-SENSITIVITY] {lab} = {scv:.1f}: central 90% empirical paired CI of J(x_rec)-J(SQ) = "
                 f"[{c.lower:.3f}, {c.upper:.3f}] MUSD.")
    if claim2:
        A.append(f"[ITS-SENSITIVITY] CLAIM-2 planner_J max median dJ at ITS 6 = {claim2['dJ6']:.4f}, at ITS 3 = "
                 f"{claim2['dJ3']:.4f} MUSD.")

    def ps_shift(store_x, store_s, ps_new, ps_old):
        return {s_: (store_x[s_]["J"] + (ps_old - ps_new) * SC * 1e-6 * store_x[s_]["X_disc"])
                - (store_s[s_]["J"] + (ps_old - ps_new) * SC * 1e-6 * store_s[s_]["X_disc"]) for s_ in seeds}
    ex_parts = []
    ne, ph = arms["central_no_exit"], arms["pool_exit_high"]
    for lab, dd, pipe in (
            ("(0, -) central_no_exit", {s_: ne[x_rec.pid][s_]["J"] - ne[SQ.pid][s_]["J"] for s_ in seeds},
             med([ne[x_rec.pid][s_]["pipeline"] for s_ in seeds])),
            ("(0.02, 0.5) central", diffs, ratio),
            ("(0.02, 0.25) central by the ps identity", ps_shift(C[x_rec.pid], C[SQ.pid], 0.25, 0.5), ratio),
            ("(0.12, 0.25) pool_exit_high", {s_: ph[x_rec.pid][s_]["J"] - ph[SQ.pid][s_]["J"] for s_ in seeds},
             med([ph[x_rec.pid][s_]["pipeline"] for s_ in seeds])),
            ("(0.12, 0.5) pool_exit_high by the ps identity", ps_shift(ph[x_rec.pid], ph[SQ.pid], 0.5, 0.25),
             med([ph[x_rec.pid][s_]["pipeline"] for s_ in seeds]))):
        c = ci90(dd)
        ex_parts.append(f"{lab}: CI [{c.lower:.3f}, {c.upper:.3f}], median pipeline {pipe:.4f}")
    A.append("[EXIT-SENSITIVITY] x_rec vs SQ 90% empirical paired CI by (h_exit, ps): " + "; ".join(ex_parts)
             + " MUSD (reported, not gated).")
    gain_scar = med([1e-6 * SC * (C[SQ.pid][s_]["U_disc"] - C[x_rec.pid][s_]["U_disc"]) for s_ in seeds])
    gain = med(list(diffs.values()))
    A.append(f"[J-DECOMPOSITION] x_rec vs SQ (central): median J gain {gain:.2f} MUSD; median avoided scarring "
             f"{gain_scar:.2f} MUSD ({(gain_scar / gain if gain else float('nan')):.2f} of the gain).")
    for p in pols:
        if p.s > 0:
            A.append(f"[ADDITIONALITY {p.pid}] median (hires(p) - hires(SQ)) / credited hires = "
                     f"{all_v[p.pid]['additionality_ratio']:.3f}.")
    for sc in ARMS:
        for p in comp_set:
            rr, sq = arms[sc][p.pid], arms[sc][SQ.pid]
            A.append(f"[ARM {sc}] {p.pid}: median pipeline {med([rr[s_]['pipeline'] for s_ in seeds]):.3f}; median "
                     f"J - J(SQ) = {med([rr[s_]['J'] - sq[s_]['J'] for s_ in seeds]):.3f} MUSD; fund median "
                     f"{med([rr[s_]['fund_balance'] for s_ in seeds]):.3f}, p10 "
                     f"{q([rr[s_]['fund_balance'] for s_ in seeds], 0.1):.3f} MUSD; credited hires "
                     f"{med([rr[s_]['credited_hires'] for s_ in seeds]):.0f}; unmatched "
                     f"{med([rr[s_]['U_sum'] for s_ in seeds]):.0f} junior-months; levy suspended months "
                     f"{med([rr[s_]['idle_months'] for s_ in seeds]):.0f}.")
        c = ci90({s_: arms[sc][x_rec.pid][s_]["J"] - arms[sc][SQ.pid][s_]["J"] for s_ in seeds})
        A.append(f"[STRESS {sc}] x_rec vs SQ 90% empirical paired CI [{c.lower:.3f}, {c.upper:.3f}] MUSD; x_rec median "
                 f"pipeline {med([arms[sc][x_rec.pid][s_]['pipeline'] for s_ in seeds]):.3f} (stress result, not a claim).")
    dt = arms["demand_tail_t36"]
    A.append(f"[DEMAND-TAIL] demand_tail_t36 x_rec: credited hires median {med([r['credited_hires'] for r in dt[x_rec.pid].values()]):.0f}, "
             f"fund median {med([r['fund_balance'] for r in dt[x_rec.pid].values()]):.3f} p10 "
             f"{q([r['fund_balance'] for r in dt[x_rec.pid].values()], 0.1):.3f} MUSD, J - J(SQ) median "
             f"{med([dt[x_rec.pid][s_]['J'] - dt[SQ.pid][s_]['J'] for s_ in seeds]):.3f} MUSD.")
    A.append("[IDLE] median levy-suspended months for x_rec by arm: " + "; ".join(
        f"{sc} {med([r['idle_months'] for r in arms[sc][x_rec.pid].values()]):.0f}" for sc in ARMS)
        + f"; central {med([r['idle_months'] for r in C[x_rec.pid].values()]):.0f}.")
    A.append(f"[QUOTA] x_rec central: over-bandwidth uncredited hires median "
             f"{med([r['quota_overbw'] for r in C[x_rec.pid].values()]):.0f} per run, weight counted toward the window "
             f"{sum(r['quota_overbw_weight'] for r in C[x_rec.pid].values()):.1f} in total (rule "
             f"{x_rec.qrule}); iter_002-rule ablation {replace(x_rec, qrule=0).pid}: "
             + (f"over-bandwidth uncredited hires median "
                f"{med([r['quota_overbw'] for r in C[replace(x_rec, qrule=0).pid].values()]):.0f}, weight counted "
                f"{sum(r['quota_overbw_weight'] for r in C[replace(x_rec, qrule=0).pid].values()):.1f}."
                if replace(x_rec, qrule=0).pid in C else "not in the policy set."))
    pparts, mparts = [], []
    for k, rs in fee_runs.items():
        sp_sq = arms["strategic_poacher"][SQ.pid]
        pparts.append(f"fee {k}: strategic poaches median {med([r['strategic_poaches'] for r in rs.values()]):.0f}, "
                      f"origin fees {med([r['origin_fee'] for r in rs.values()]):.3f}, fund poach fees "
                      f"{med([r['poach_fee'] for r in rs.values()]):.3f} MUSD, J - J(SQ) median "
                      f"{med([rs[s_]['J'] - sp_sq[s_]['J'] for s_ in seeds]):.3f}, pipeline "
                      f"{med([r['pipeline'] for r in rs.values()]):.3f}")
        mparts.append(f"fee {k}: {med([1000.0 * (r['strategic_poaches'] + r['exo_poaches']) / max(r['junior_months'], 1) for r in rs.values()]):.2f}")
    A.append("[POACHER] x_rec in strategic_poacher: " + "; ".join(pparts) + ".")
    A.append("[MOBILITY] junior job-to-job moves per 1,000 junior-months, x_rec in strategic_poacher: "
             + "; ".join(mparts) + " (wage bidding not modelled).")
    advx = adv_runs(x_rec)
    tally: dict = {}
    for r in advx.values():
        for k, v in r["relabel_fail"].items():
            tally[k] = tally.get(k, 0) + v
    A.append(f"[RELABEL] adversarial_stress x_rec: relabel requests median {med([r['relabel_requests'] for r in advx.values()]):.0f} "
             f"per run, credits granted by credit_decision on them {sum(r['relabel_credits'] for r in advx.values())} "
             f"(all runs: {relabel_total}); first failing screen tally {tally}; mutation self-test (E1-E5, E7, E8 "
             f"skipped in the harness only, seeds 0..3): relabel credits {selftest_credits}.")
    A.append(f"[CREDENTIAL] adversarial_stress: credential-only completions median "
             f"{med([r['cred_only'] for r in arms['adversarial_stress'][VO.pid].values()]):.0f} per run under voucher-only; "
             f"gamma_v = 0 so the flag does not reorder the queue.")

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
            "origin_fee_musd": [store[s_]["origin_fee"] for s_ in ss],
            "occupational_exits": [store[s_]["occ_exits"] for s_ in ss],
            "strategic_poaches": [store[s_]["strategic_poaches"] for s_ in ss],
            "levy_suspended_months": [store[s_]["idle_months"] for s_ in ss],
            "blocking_pair_markets": [store[s_]["n_block"] for s_ in ss],
        }
        metrics = {k: float(med(v)) for k, v in vals.items()}
        m90 = {k: float(q(v, 0.9)) for k, v in vals.items()}
        advp = q([r["fund_balance"] for r in ADV[p.pid].values()], 0.1) if p.pid in ADV else 0.0
        metrics.update(tau_star=tau_star[p.pid], tau_feasible=float(tau_feas[p.pid]),
                       on_frontier=float(front_all[p.pid]) if scenario == "central" else 0.0,
                       fund_balance_p10_musd=q(vals["fund_balance_musd"], 0.1),
                       adversarial_fund_balance_p10_musd=float(advp), churn_screen_status=float(status),
                       weighted_score=0.0)
        if ch is not None:
            metrics.update(churn_p90_dpayoff_musd=float(ch["p90"]), churn_max_dJ_musd=float(ch["dJ6"]),
                           br_flood_p90_dpayoff_musd=float(max(ch["fl_p90"].values())))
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
            st = 1 if (ch and ch.get("screen_pass", ch["pass"])) else (0 if ch else -1)
            if p == x_rec and claim2:
                st = 1 if (claim2["pass"]) else 0
            en = entry(p, C[p.pid], C[SQ.pid], "central", p.pid, ch, st)
            en["metrics"]["weighted_score"] = ws[p.pid]
            frontier.append(en)
    for sc in ARMS:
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
