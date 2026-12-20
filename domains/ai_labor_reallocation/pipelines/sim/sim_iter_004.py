"""Agent 3 simulation for ai_labor_reallocation iter_004 (incentive-compatible closure attempt).

Implements domains/ai_labor_reallocation/runs/iter_004/02_mechanism_spec.yaml. Rules not restated there are as
iter_003 and follow sim_iter_003.py line by line; the change-log tags R-45.. of the spec are cited inline.
sim_iter_001.py, sim_iter_002.py and sim_iter_003.py are never edited; the seed context (streams 0..9, R-01
calibration) and the matching primitives are imported from them unchanged, so every iter_004 run shares common
random numbers with iter_003.

Usage: .venv/bin/python domains/ai_labor_reallocation/pipelines/sim/sim_iter_004.py [--workers 4] [--quick]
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
import sim_iter_003 as s3  # noqa: E402
from sim_iter_001 import blocking_pairs, largest_remainder, serial_dictatorship, su  # noqa: E402,F401

DOMAIN = "ai_labor_reallocation"
ITER = "004"
RUN_DIR = REPO / "domains" / DOMAIN / "runs" / f"iter_{ITER}"
SPEC_PATH = RUN_DIR / "02_mechanism_spec.yaml"
OUT_PATH = RUN_DIR / "03_sim_results.json"


class AILaborDeferredAcceptance(s3.AILaborDeferredAcceptance):
    """Worker-proposing deferred acceptance (unchanged from iter_001..003); a MatchingMechanism."""


assert isinstance(AILaborDeferredAcceptance(), MatchingMechanism)

# ----------------------------------------------------------------------------- B.1 constants (UNCHANGED + NEW)
N_F, N_W0, J0, MS0 = s2.N_F, s2.N_W0, s2.J0, s2.MS0
PHI0, MU, H_MYOPIC, T_CR, T_TRAINED = s2.PHI0, s2.MU, s2.H_MYOPIC, s2.T_CR, s2.T_TRAINED
GAMMA_E, GAMMA_V, AB_OUT, KAPPA_V, OMEGA_V, D_VOUCH = s2.GAMMA_E, s2.GAMMA_V, s2.AB_OUT, s2.KAPPA_V, s2.OMEGA_V, s2.D_VOUCH
LAMBDA_MCPF, BETA, SIGMA_W, W_M, T_STEPS = s2.LAMBDA_MCPF, s2.BETA, s2.SIGMA_W, s2.W_M, s2.T_STEPS
RHO_REV, E_CRED_FRAC, T_REHIRE = s2.RHO_REV, s2.E_CRED_FRAC, s2.T_REHIRE
ITS, ITS_CHECK, SC, SC_LOW, SC_HIGH = s2.ITS, s2.ITS_CHECK, s2.SC, s2.SC_LOW, s2.SC_HIGH
TAU_LO, TAU_HI = 0.0, 0.03
W_IDLE = s3.W_IDLE
N_SP = s3.N_SP
PP_MARGIN = s3.PP_MARGIN
H_EXIT_CENTRAL, PS_CENTRAL = s3.H_EXIT_CENTRAL, s3.PS_CENTRAL
H_EXIT_HIGH, PS_HIGH = s3.H_EXIT_HIGH, s3.PS_HIGH
W_TOP = 12             # R-47 train-or-pay trailing window (months)
ONSET_STRIKE = 6       # R-48 junior_hiring_strike_coalition_share onset_step
STRIKE_SHARE = 0.5     # R-48 coalition share (top 50% of firms by S_f0)
DG_N, DG_T = 36, 12    # R-45 debit_gift placebo: 36 synthetic debits at t = 12
DIL_MULT = 2.0         # R-50 over_bandwidth_dilution_shadow_cost_multiplier (headline J)
EPS_CC = 1.0           # R-51 countercyclical cap denominator floor (USD)
RUN_BOUND = 85000      # B.12 run bound used by the benchmark guard (stop above 65 single-CPU minutes)
SEEDS = list(range(64))
PILOT = list(range(16))
SEL = list(range(32))
SCREEN_SEEDS = list(range(16))
SCREEN_RANKS = [0, 4, 9, 14, 19]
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
    settle: int = 0    # termination_debit_settlement_rule (R-45)
    top: int = 0       # train_or_pay_levy_rule (R-47)
    topm: float = 0.0  # train_or_pay_surcharge_months (R-47)
    tsh: float = 0.0   # train_or_pay_target_share (R-47)
    ccap: int = 0      # countercyclical_credit_outlay_cap_rule (R-51)
    apr: int = 0       # affiliate_poach_rotation_rule (R-52)

    @property
    def pid(self) -> str:
        return (f"s{int(round(self.s * 100)):02d}_k{int(self.cap)}_c{int(self.claw):02d}_v{int(self.vouch):02d}"
                f"_b{int(self.nb):02d}_l{int(self.life):02d}_r{self.vest}{self.qrule}{self.dindex}{self.idle}"
                f"_g{self.scope}_p{int(round(self.ptc * 10)):02d}_x{self.settle}{self.top}{self.ccap}{self.apr}"
                f"_m{int(self.topm):02d}_h{int(round(self.tsh * 100)):02d}")

    def levers(self, tau: float) -> dict:
        return {"apprenticeship_wage_credit_share": self.s, "senior_mentorship_ratio_cap": self.cap,
                "clawback_retention_months": self.claw, "voucher_retraining_months": self.vouch,
                "net_additionality_baseline_months": self.nb, "per_worker_lifetime_credit_months": self.life,
                "over_bandwidth_credit_share": self.obw, "clawback_vesting_rule": float(self.vest),
                "net_additionality_quota_counting_rule": float(self.qrule),
                "net_additionality_baseline_demand_index": float(self.dindex),
                "idle_fund_levy_rebate_rule": float(self.idle), "corporate_group_debit_scope": float(self.scope),
                "poach_training_compensation_share": self.ptc,
                "termination_debit_settlement_rule": float(self.settle),
                "train_or_pay_levy_rule": float(self.top), "train_or_pay_surcharge_months": self.topm,
                "train_or_pay_target_share": self.tsh,
                "countercyclical_credit_outlay_cap_rule": float(self.ccap),
                "affiliate_poach_rotation_rule": float(self.apr), "training_levy_rate": tau}


H3 = dict(vest=1, qrule=1, dindex=1, idle=1, scope=2, ptc=0.5)          # iter_003 x_rec rule codes
H4 = dict(H3, settle=1, top=1, topm=24.0, tsh=0.5, ccap=1, apr=1)       # every iter_004 rule on
SQ_POL = Policy(0.0, 1.0, 0.0, 0.0, 0.0, 12.0)
VO_POL = Policy(0.0, 1.0, 0.0, 12.0, 0.0, 12.0, idle=1)
REF_POL = Policy(0.35, 1.0, 24.0, 0.0, 12.0, 12.0, **H4)


def policy_set() -> list[Policy]:
    """B.12 policy set (see the spec for the list)."""
    ps = [SQ_POL, VO_POL]
    ps += [Policy(s, 1.0, 24.0, 0.0, 12.0, L, **H4) for s in (0.15, 0.25, 0.35, 0.5) for L in (6.0, 12.0)]
    r = REF_POL
    ps += [replace(r, settle=0), replace(r, top=0, topm=0.0, tsh=0.0), replace(r, ccap=0), replace(r, apr=0),
           replace(r, topm=6.0), replace(r, topm=12.0), replace(r, topm=36.0), replace(r, tsh=0.25),
           replace(r, tsh=0.75)]
    ps += [Policy(0.35, 1.0, 24.0, 0.0, 12.0, 6.0, **H3)]                 # iter_003 x_rec, iter_003 rules
    ps += [Policy(s, 1.0, 24.0, 0.0, 0.0, 12.0, **H4) for s in (0.25, 0.35)]
    ps += [Policy(s, 2.0, 24.0, 0.0, 12.0, 12.0, **H4) for s in (0.25, 0.5)]
    ps += [Policy(s, 1.0, 24.0, 12.0, 12.0, 12.0, **H4) for s in (0.25, 0.35)]
    assert len({p.pid for p in ps}) == len(ps), len(ps)
    return ps


def theta_c(p: Policy) -> list:
    return s3.theta_c(p)


def theta_rot(p: Policy) -> list:
    return s3.theta_rot(p)


def variants(p: Policy) -> list:
    """(kind, trigger): T termination-only, FT flood + termination, ROT affiliate rotation, APR affiliate poach
    rotation, LAU launder, PZ unilateral post_zero strike, DG debit_gift placebo, FL pure flood (planner gate only)."""
    v = [("T", tr) for tr in theta_c(p)] + [("FT", tr) for tr in theta_c(p)]
    v += [("ROT", tr) for tr in theta_rot(p)] + [("APR", tr) for tr in theta_rot(p)]
    v += [("LAU", None), ("PZ", None), ("DG", None), ("FL", None)]
    return v


GROUP_KINDS = ("ROT", "LAU", "APR")


# ----------------------------------------------------------------------------- seed context (B.1, B.2, B.16)
SeedCtx = s3.SeedCtx
build_ctx = s3.build_ctx
make_seed = s3.make_seed   # iter_003 R-01 fixed point, identical seed contexts (common random numbers)


# ----------------------------------------------------------------------------- one run (B.4)
def run(ctx: SeedCtx, pol: Policy, tau: float, scenario: str, *, deviation: tuple | None = None,
        s_pt: float | None = None, erosion: bool = False, its: float = ITS, audit: bool = False,
        delta_override: str | None = None, a_v_override: float | None = None, selftest: bool = False,
        strike: int = 0) -> dict:
    """One 60-month run. strike = number of the largest firms by S_f0 that post zero vacancies from
    ONSET_STRIKE (R-48 coalition arm; 0 = no strike)."""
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
    settle, top_on, topm, tsh, ccap, apr = pol.settle, pol.top, pol.topm, pol.tsh, pol.ccap, pol.apr
    top_on = int(top_on == 1 and s > 0)
    E_eff = min(T_CR, Lcap)
    is_sp = np.zeros(N_F, dtype=bool)
    if sp_on:
        is_sp[ctx.sp] = True
    rank_of, rank_order = ctx.rank_of, ctx.rank_order
    grp = np.arange(N_F) if scope == 1 else rank_of // 2
    corp = rank_of // 2                      # corporate pair (R-52 affiliate poach rotation uses the real pairs)
    partner = rank_order[rank_of ^ 1]
    strikers = np.zeros(N_F, dtype=bool)
    if strike > 0:
        strikers[rank_order[:strike]] = True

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
    debit = np.zeros(N_F, dtype=np.int64)  # indexed by enforcement group id (settlement rule 0 only)
    inbw_h = np.zeros((T_STEPS, N_F))       # R-47 in-bandwidth pool hires per month
    b_hist = np.zeros((T_STEPS, N_F))       # R-47 replacement-flow target b_f,t
    rev_hist = np.zeros(T_STEPS)            # R-51 undiscounted levy revenue (incl. surcharges)
    gout_hist = np.zeros(T_STEPS)           # R-51 undiscounted gross programme outlay (credits + tuition)
    cash = 0.0                              # R-51 undiscounted fund cash balance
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
    pz_dev = kind == "PZ"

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
    dc_tot = sur_tot = 0.0
    n_settled = n_settled_dev = 0
    apr_moves = apr_intra = 0
    kappa_min = 1.0
    kappa_months = 0
    dil_disc = 0.0
    base_disc = 0.0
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

    s_bel = [s]   # R-51: posting belief uses the month's countercyclical share s * kappa_t

    def npv(lam, qv, tau_, c_rev, pf, eps, s_=None):
        s_ = s_bel[0] if s_ is None else s_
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

    def separation_charge(db):
        """R-45 cash settlement of a termination debit: max(s * w_J * db, ITS * SC) USD, paid to the fund."""
        return max(s * w_J * db, ITS * SC)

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
        # R-51 countercyclical credit outlay cap (start-of-month, known to firms)
        kap = 1.0
        if ccap == 1 and s > 0 and t > 0:
            lo12 = max(0, t - W_TOP)
            o12 = float(gout_hist[lo12:t].sum())
            if o12 > 0:
                kap = min(1.0, (float(rev_hist[lo12:t].sum()) + max(0.0, cash)) / max(EPS_CC, o12))
        kappa_min = min(kappa_min, kap)
        kappa_months += int(kap < 1.0)
        s_bel[0] = s * kap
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
        OF_fund = [0.0]                 # R-52 origin fees on intra-group poaches, routed to the fund
        dcf = np.zeros(N_F)             # R-45 cash settlement charges paid this month, by firm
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
                if apr == 1 and corp[g] == corp[f]:      # R-52 intra-group poach = termination + rehire
                    OF_fund[0] += ofee
                    if cred[i] or ncm[i] > 0:
                        dcf[f] += separation_charge(max(1, int(ncm[i])))
                        n_settled += 1
                    apr_intra += 1
                else:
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
                    if apr == 1 and corp[g] == corp[f]:  # R-52
                        OF_fund[0] += ofee[oi]
                        if cred[i] or ncm[i] > 0:
                            dcf[f] += separation_charge(max(1, int(ncm[i])))
                            n_settled += 1
                        apr_intra += 1
                    else:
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
        # S3 firm-initiated terminations and affiliate poach rotation (deviation runs, B.11)
        claw_f = np.zeros(N_F)
        NT_t = 0
        side_list = np.zeros(0, dtype=np.int64)
        if kind == "DG" and t == DG_T:                       # R-45 debit_gift placebo, no termination
            if settle == 1:
                dcf[dev_firm] += DG_N * s * w_J
            else:
                debit[grp[dev_firm]] += DG_N
            debits_added += DG_N
        if deviation is not None and kind in ("T", "FT", "ROT", "LAU", "APR"):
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
            if kind == "APR":                                # R-52: the affiliate poaches instead of a termination
                a_ = aff_firm
                room_a = int(np.floor(span_eff[a_] * counts(ST_SEN)[a_])) - int(counts(ST_JUN)[a_])
                for i in idx:
                    if room_a <= 0:
                        break
                    pfee = cred_recv[i] if (cred[i] and not vested(i)) else 0.0
                    ofee = ptc * max(0.0, tc[i] - cred_recv[i])
                    PF_paid[a_] += pfee
                    OF_paid[a_] += ofee
                    if pfee > 0:
                        n_clawbacks += 1
                    if apr == 1:                         # R-52 rule: intra-group poach settles in cash
                        OF_fund[0] += ofee
                        db = max(1, int(ncm[i]))
                        dcf[dev_firm] += separation_charge(db)
                        n_settled += 1
                        n_settled_dev += 1
                        debits_added += db
                        apr_intra += 1
                    else:
                        OF_recv[dev_firm] += ofee
                    if cred[i]:
                        cred_lost += 1
                    firm[i] = a_
                    reset_spell(i)
                    last_emp[i] = dev_firm
                    last_sep[i] = t
                    moved[i] = True
                    room_a -= 1
                    apr_moves += 1
                idx = np.zeros(0, dtype=np.int64)
            for i in idx:
                if cred[i] and not vested(i):
                    claw_f[dev_firm] += cred_recv[i]
                    n_clawbacks += 1
                db = 1 if vest == 0 else max(1, int(ncm[i]))
                if settle == 1:                              # R-45 cash settlement, out of the posting belief
                    ch = separation_charge(db)
                    dcf[dev_firm] += ch
                    n_settled += 1
                    n_settled_dev += 1
                else:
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
        dbt = debit[grp].astype(float) if settle == 0 else np.zeros(N_F)   # R-45: settled debits never enter q, ncr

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
        # R-47 target flow: demand-indexed replacement flow, capped by the month's spare in-bandwidth seats
        b_hist[t] = np.minimum(theta * (Mf + Sf) * (h_sep + 1.0 / T_JM) * Dt, A_)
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
        if t >= ONSET_STRIKE:                       # R-48 coalition strike and R-46 unilateral post_zero
            Vf[strikers] = 0
            if pz_dev:
                Vf[dev_firm] = 0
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
            if settle == 0 and debit[grp[f]] > 0:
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
            if Jrun[f] <= bw[f]:
                inbw_h[t, f] += 1.0                  # R-47 in-bandwidth pool hire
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
        cr_i = np.where(paycr, s_i * w_J * kap, 0.0)        # R-51 countercyclical scale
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
        sur_f = np.zeros(N_F)
        if top_on and t >= W_TOP - 1:                               # R-47 train-or-pay surcharge
            H12 = inbw_h[t - W_TOP + 1:t + 1].sum(axis=0)
            T12 = tsh * b_hist[t - W_TOP + 1:t + 1].sum(axis=0)
            sur_f = topm * w_J * np.maximum(0.0, T12 - H12) / W_TOP
        levy_t = float(levy_f.sum())
        base_disc += bt * float(base_f.sum())
        rev_t = levy_t + float(sur_f.sum())
        claw_t = float(claw_f.sum())
        pf_t = float(PF_paid.sum())
        of_t = float(OF_paid.sum())
        dc_t = float(dcf.sum())
        if abs(of_t - float(OF_recv.sum()) - OF_fund[0]) > 1e-6 * max(1.0, of_t):
            viol.append(f"t{t}: origin fees do not net to zero (clawback)")
        out_t = credits_t + tuition_t - claw_t - pf_t - dc_t - OF_fund[0]
        rev_hist[t] = rev_t
        gout_hist[t] = credits_t + tuition_t
        cash += rev_t - out_t
        dc_tot += dc_t
        sur_tot += float(sur_f.sum())
        X_t = occ_cum
        D_t = float((Jf * (1.0 - lam)).sum())
        dil_disc += bt * D_t
        U_t = float((status == ST_POOL).sum() + trainees.sum()) + D_t + ps * X_t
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
        Pi += bt * (firmJ_f + credits_f - rev_f + mspart - levy_f - claw_f - PF_paid - OF_paid + OF_recv - dcf - sur_f)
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
        if idle_rule == 1 and idle_t == 1 and levy_t != 0.0:
            viol.append(f"t{t}: levy collected in an idle month (fund)")
        if t == 35:
            ms36 = (Mf.sum() + Sf.sum()) / MS0
    Sf = counts(ST_SEN)
    Mf = counts(ST_MID)
    Jf = counts(ST_JUN)
    TV = cal["A60"] * float((Mf * (MU - 1.0) * W_M + Sf * (MU - 1.0) * w_Sf).sum())
    # R-46 firm terminal value on the retained t = 60 mid/senior stock (same A60 annuity as the planner's TV)
    TVf = cal["A60"] * (Mf * (MU - 1.0) * W_M + Sf * (MU - 1.0) * w_Sf)
    Pi_tv = Pi + BETA ** 60 * TVf
    deficit = max(0.0, out_disc - rev_disc)
    J_tot = J_raw - LAMBDA_MCPF * deficit + BETA ** 60 * TV          # dilution multiplier 1.0 (iter_003 J)
    J_dil = J_tot - (DIL_MULT - 1.0) * SC * dil_disc                  # R-50 headline J (multiplier 2.0)
    if deviation is None and (clawback_tot != 0.0 or terminations != 0 or debit.sum() != 0):
        viol.append("clawback/termination/debit in compliant run (clawback)")
    if s == 0 and credits_tot != 0.0:
        viol.append("credits with s = 0 (credits)")
    if relabel_credits != 0 and not selftest:
        viol.append("relabel request credited (credits)")
    if max_review_hours > 80.0 + 1e-9:
        viol.append("review hours above 80 (vacancies)")
    return dict(
        J=1e-6 * J_dil, J_dil1=1e-6 * J_tot, dil_disc=dil_disc, pipeline=(Mf.sum() + Sf.sum()) / MS0, U_sum=U_sum, U_disc=U_disc, NT_disc=NT_disc,
        X_disc=X_disc, fund_outlay=1e-6 * out_disc, fund_balance=1e-6 * fund, ms36=ms36, jun60=Jf.sum() / J0,
        credited_hires=credited_hires, hires=hires, scarring=1e-6 * SC * (U_disc + its * NT_disc),
        review=1e-6 * review_disc, clawback=1e-6 * clawback_tot, poach_fee=1e-6 * poachfee_tot,
        origin_fee=1e-6 * origin_fee_tot, terminations=terminations, n_clawbacks=n_clawbacks,
        debits_added=debits_added, n_markets=n_markets, n_block=n_block, audit_markets=audit_markets,
        audit_mismatch=audit_mismatch, Pi=(1e-6 * Pi_tv).tolist(), Pi_flow=(1e-6 * Pi).tolist(), hires_f=hires_f.tolist(), cred_f=cred_f.tolist(), dev_firm=dev_firm, aff_firm=aff_firm, viol=viol,
        fund_identity=abs(fund - (rev_disc - out_disc)) <= 1e-6 * max(1.0, abs(fund)), promotions=promotions,
        cred_promoted=cred_promoted, cred_lost=cred_lost, relabel_requests=relabel_requests,
        relabel_credits=relabel_credits, relabel_fail=relabel_fail, cred_only=cred_only_n, transfer_ok=transfer_ok,
        zeta=zeta, occ_exits=occ_cum, strategic_poaches=strategic_poaches, exo_poaches=exo_poaches,
        junior_months=junior_months, side_hires=side_hires, side_credited=side_credited, quota_overbw=quota_overbw,
        quota_overbw_weight=quota_overbw_weight, idle_months=idle_months,
        settle_charge=1e-6 * dc_tot, n_settled=n_settled, n_settled_dev=n_settled_dev, surcharge=1e-6 * sur_tot, apr_moves=apr_moves,
        apr_intra=apr_intra, base_disc=base_disc, floor_firm=int(rank_order[(int(rank_of[dev_firm]) + 10) % N_F]) if dev_firm >= 0 else 0,
        kappa_min=kappa_min, kappa_months=kappa_months, cash=1e-6 * cash,
        raw=dict(surp=surp_disc, U=U_disc, NT=NT_disc, X=X_disc, tuition=tuition_disc, rev=rev_disc,
                 deficit=deficit, tvd=BETA ** 60 * TV, its=its, ps=ps, dil=dil_disc),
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


# ----------------------------------------------------------------------------- B.11 churn statistics
def pair_payoff(r: dict, c: dict, kind: str) -> tuple[float, float, float]:
    """(raw dPi of the deviant unit, placebo-differenced dPi, bystander floor statistic).

    Unit = the deviant firm, or the deviant plus its affiliate for group kinds (ROT, LAU, APR). Bystanders = every
    firm outside the deviant's corporate pair; the placebo subtracts their median dPi once (the owner's formula
    dPi_adj = dPi_dev - median_bystanders dPi_bys, for group units too). The bystander floor applies the same
    differencing to one fixed bystander (the firm ten size ranks away from the deviant), as a diagnostic of the
    statistic's noise floor."""
    df, af = r["dev_firm"], r["aff_firm"]
    m = 2 if kind in GROUP_KINDS else 1
    g = r["Pi"][df] - c["Pi"][df] + ((r["Pi"][af] - c["Pi"][af]) if m == 2 else 0.0)
    byf = [b for b in range(N_F) if b not in (df, af)]
    by = np.array([r["Pi"][b] - c["Pi"][b] for b in byf])
    mb = float(np.median(by))
    fb = int(r["floor_firm"])
    return g, g - mb, float(r["Pi"][fb] - c["Pi"][fb]) - mb


def claim2_stats(store: dict, base: dict, ranks: list, ss: list, vs: list) -> dict:
    """CLAIM-2 clauses (B.14): firm_payoff = raw per-(rank, variant) median <= 0 AND placebo p90 of max_v <= 0;
    planner_J = non-flood variants' median dJ <= 0 (ITS 6 and 3), flood+termination minus same-seed flood <= 0,
    and the pure flood's median dJ <= 0, all with J at the dilution multiplier 2.0 (1.0 reported)."""
    pay_vs = [v for v in vs if v[0] != "FL"]
    nonflood = [v for v in vs if v[0] not in ("FT", "FL")]
    raw_med, p90adj, floor90, p90raw = {}, {}, {}, {}
    dJ6, dJ3, dJ1, incr6, incr3, flJ, flJ1, flpi = {}, {}, {}, {}, {}, {}, {}, {}
    dJ1_3, incr1, incr1_3 = {}, {}, {}
    arg_adj = {}
    for rk in ranks:
        mx, fl_mx, am, rmx = [], [], [], []
        for sd in ss:
            c = base[sd]
            best, bfl, bv, braw = -1e18, -1e18, None, -1e18
            for v in pay_vs:
                r = store[(rk, v, sd)]
                g, ga, fb = pair_payoff(r, c, v[0])
                raw_med.setdefault((rk, v), []).append(g)
                if ga > best:
                    best, bv = ga, v
                bfl = max(bfl, fb)
                braw = max(braw, g)
            mx.append(best)
            rmx.append(braw)
            fl_mx.append(bfl)
            am.append(bv)
            for v in vs:
                r = store[(rk, v, sd)]
                dj = r["J"] - c["J"]
                dj3 = dj + (ITS - ITS_CHECK) * SC * 1e-6 * (r["NT_disc"] - c["NT_disc"])
                if v[0] == "FL":
                    flJ.setdefault(rk, []).append(dj)
                    flJ1.setdefault(rk, []).append(r["J_dil1"] - c["J_dil1"])
                    flpi.setdefault(rk, []).append(pair_payoff(r, c, "FL")[0])
                elif v[0] == "FT":
                    fl = store[(rk, ("FL", None), sd)]
                    d6 = r["J"] - fl["J"]
                    its_c = (ITS - ITS_CHECK) * SC * 1e-6 * (r["NT_disc"] - fl["NT_disc"])
                    incr6.setdefault((rk, v), []).append(d6)
                    incr3.setdefault((rk, v), []).append(d6 + its_c)
                    d1 = r["J_dil1"] - fl["J_dil1"]
                    incr1.setdefault((rk, v), []).append(d1)
                    incr1_3.setdefault((rk, v), []).append(d1 + its_c)
                else:
                    dJ6.setdefault((rk, v), []).append(dj)
                    dJ3.setdefault((rk, v), []).append(dj3)
                    d1 = r["J_dil1"] - c["J_dil1"]
                    dJ1.setdefault((rk, v), []).append(d1)
                    dJ1_3.setdefault((rk, v), []).append(d1 + (dj3 - dj))
        p90adj[rk] = q(mx, 0.9)
        p90raw[rk] = q(rmx, 0.9)
        floor90[rk] = q(fl_mx, 0.9)
        cnt: dict = {}
        for v in am:
            cnt[v] = cnt.get(v, 0) + 1
        arg_adj[rk] = max(cnt, key=cnt.get)
    rm = {k: med(x) for k, x in raw_med.items()}
    out = dict(
        raw_max=max(rm.values()), raw_arg=max(rm, key=rm.get), raw_pos=sorted(((v, k) for k, v in rm.items() if v > 0),
                                                                             reverse=True, key=lambda z: z[0]),
        raw_by_var={v: max(rm[(rk, v)] for rk in ranks) for v in pay_vs},
        p90=max(p90adj.values()), p90_rank=p90adj, p90_arg=max(p90adj, key=p90adj.get), arg_adj=arg_adj,
        floor=max(floor90.values()), p90raw=max(p90raw.values()),
        p90_by_var={v: max(q([pair_payoff(store[(rk, v, sd)], base[sd], v[0])[1] for sd in ss], 0.9) for rk in ranks)
                    for v in pay_vs},
        dJ6=max(med(x) for x in dJ6.values()), dJ3=max(med(x) for x in dJ3.values()),
        dJ1=max(med(x) for x in dJ1.values()), dJ1_3=max(med(x) for x in dJ1_3.values()),
        incr1=max(med(x) for x in incr1.values()) if incr1 else 0.0,
        incr1_3=max(med(x) for x in incr1_3.values()) if incr1_3 else 0.0,
        dJ6_arg=max(dJ6, key=lambda k: med(dJ6[k])),
        incr6=max(med(x) for x in incr6.values()) if incr6 else 0.0,
        incr3=max(med(x) for x in incr3.values()) if incr3 else 0.0,
        flJ=max(med(x) for x in flJ.values()), flJ1=max(med(x) for x in flJ1.values()),
        flJ_arg=max(flJ, key=lambda k: med(flJ[k])),
        fl_pi_med=max(med(x) for x in flpi.values()), fl_pi_p90=max(q(x, 0.9) for x in flpi.values()),
        n_var=len(pay_vs), n_nonflood=len(nonflood),
    )
    out["firm_payoff_pass"] = out["raw_max"] <= 0 and out["p90"] <= 0
    out["planner_J_pass"] = out["dJ6"] <= 0 and out["dJ3"] <= 0 and out["incr6"] <= 0 and out["incr3"] <= 0 \
        and out["flJ"] <= 0
    out["pass"] = out["firm_payoff_pass"] and out["planner_J_pass"]
    out["violation"] = (max(0.0, out["raw_max"]) + max(0.0, out["p90"]) + max(0.0, out["dJ6"]) + max(0.0, out["dJ3"])
                        + max(0.0, out["incr6"]) + max(0.0, out["incr3"]) + max(0.0, out["flJ"]))
    return out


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
    sranks = SCREEN_RANKS if not quick else [0, 19]
    claim_ranks = list(range(N_F)) if not quick else [0, 9, 19]
    R = Runner(args.workers)
    A: list[str] = []
    inv: dict[str, bool] = {}
    pols = policy_set()
    SQ, VO = pols[0], pols[1]

    # ---- calibration (iter_003 R-01 fixed point, imported seed contexts)
    cal = [r for _, r in R.map([(sd, SQ, 0.0, "central", {"delta_override": "pre_ai", "s_pt": 0.0}) for sd in seeds])]
    R.n_runs += 2 * len(seeds)
    cal_ms = med([r["pipeline"] for r in cal])
    cal_j = med([r["jun60"] for r in cal])
    inv["pre_ai_calibration"] = 0.98 <= cal_ms <= 1.02 and 0.90 <= cal_j <= 1.10

    # ---- benchmark guard
    for sd in seeds[:4]:
        ctx_for(sd)
    tb = time.time()
    nb_runs = 20 if not quick else 4
    for k in range(nb_runs):
        run(ctx_for(seeds[k % 4]), REF_POL, 0.0, "central")
    R.n_runs += nb_runs
    bench = (time.time() - tb) / nb_runs
    bound = RUN_BOUND
    proj_single = bench * bound / 60.0
    A.append(f"[RUN BUDGET] benchmark {nb_runs} central runs of {REF_POL.pid} on one CPU: {bench:.3f} s per run; "
             f"projected {proj_single:.1f} min single-CPU ({proj_single / args.workers:.1f} min on {args.workers} "
             f"workers) for the {bound:,}-run bound (guard 65 min single-CPU).")
    if proj_single > 65.0 and not quick:
        print("\n".join(A))
        print("[STOP] projected single-CPU time exceeds the 65 minute guard")
        return 1

    # ---- B.10 triple-stress solvent tau* (R-49)
    tau_star = {SQ.pid: 0.0}
    tau_feas = {SQ.pid: 1}
    conv = []
    bis_res: list = []
    Fcache: dict[str, dict] = {}
    F_ARMS = (("central", {"erosion": True, "s_pt": 0.0}), ("adversarial_stress", {}), ("ai_capability_jump", {}))

    def make_F(p):
        cache = Fcache.setdefault(p.pid, {})

        def F(tau):
            if tau not in cache:
                jobs = [(sd, p, tau, sc, kw) for sc, kw in F_ARMS for sd in pilot]
                res = R.map(jobs)
                bis_res.extend(r for _, r in res)
                vals = [q([r["fund_balance"] for j, r in res if j[3] == sc], 0.1) for sc, _ in F_ARMS]
                cache[tau] = (min(vals), *vals)
            return cache[tau][0]
        return F

    def tau_line(p, x):
        _, fc, fa, fj = Fcache[p.pid][x]
        arms3 = {"central-with-erosion": fc, "adversarial_stress": fa, "ai_capability_jump": fj}
        return (f"central-with-erosion p10 {fc:.4f}, adversarial_stress p10 {fa:.4f}, ai_capability_jump p10 {fj:.4f}; "
                f"binding arm {min(arms3, key=arms3.get)}")

    for p in pols[1:]:
        F = make_F(p)
        if F(TAU_LO) >= 0:
            tau_star[p.pid], tau_feas[p.pid] = 0.0, 1
            A.append(f"[TAU {p.pid}] tau* = 0 (min of three p10 fund balances solvent without a levy; F(0) = "
                     f"{F(TAU_LO):.4f} MUSD).")
        elif F(TAU_HI) < 0:
            tau_star[p.pid], tau_feas[p.pid] = TAU_HI, 0
            A.append(f"[TAU-INFEASIBLE {p.pid}] F(0.03) = {F(TAU_HI):.4f} MUSD < 0 ({tau_line(p, TAU_HI)}; pilot seeds).")
        else:
            r = bisect(F, TAU_LO, TAU_HI, target=0.0, tol=1e-3, max_iter=60, split=0.5)
            tau_star[p.pid], tau_feas[p.pid] = r.high, 1
            conv.append(r.iterations)
            A.append(f"[TAU {p.pid}] tau* = {r.high:.6f} (interior-midpoint bisection, r.x = {r.x:.6f}, {r.iterations} "
                     f"iterations); F(tau*) = {F(r.high):.4f} MUSD ({tau_line(p, r.high)}).")

    # ---- central, s_pt 0 (headline) and s_pt 0.5 (R-48 best-responding firms)
    C: dict[str, dict[int, dict]] = {p.pid: {} for p in pols}
    C5: dict[str, dict[int, dict]] = {p.pid: {} for p in pols}
    for (sd, p, _, _, _), r in R.map([(sd, p, tau_star[p.pid], "central", {}) for p in pols for sd in seeds]):
        C[p.pid][sd] = r
    for (sd, p, _, _, _), r in R.map([(sd, p, tau_star[p.pid], "central", {"s_pt": 0.5}) for p in pols for sd in seeds]):
        C5[p.pid][sd] = r

    keymap = {"J_welfare_musd": "J", "pipeline_ratio_t60": "pipeline", "unmatched_junior_months": "U_sum",
              "fund_outlay_musd": "fund_outlay"}

    def addit(store_p, store_sq, p, ss):
        if p.s == 0:
            return 0.0
        return med([(store_p[s_]["hires"] - store_sq[s_]["hires"]) / max(store_p[s_]["credited_hires"], 1) for s_ in ss])

    def objvec(store, p, ss, jkey="J"):
        v = {o: med([store[p.pid][s_][k if o != "J_welfare_musd" else jkey] for s_ in ss]) for o, k in keymap.items()}
        v["additionality_ratio"] = addit(store[p.pid], store[SQ.pid], p, ss)
        return v

    sel_v = {p.pid: objvec(C, p, sel) for p in pols}
    all_v = {p.pid: objvec(C, p, seeds) for p in pols}
    all_v1 = {p.pid: objvec(C, p, seeds, "J_dil1") for p in pols}
    all_v5 = {p.pid: objvec(C5, p, seeds) for p in pols}
    front_sel = dict(zip([p.pid for p in pols], pareto_mask([sel_v[p.pid] for p in pols], OBJS)))
    front_all = dict(zip([p.pid for p in pols], pareto_mask([all_v[p.pid] for p in pols], OBJS)))
    front_all1 = dict(zip([p.pid for p in pols], pareto_mask([all_v1[p.pid] for p in pols], OBJS)))
    front_all5 = dict(zip([p.pid for p in pols], pareto_mask([all_v5[p.pid] for p in pols], OBJS)))
    p10_fund = {p.pid: q([C[p.pid][s_]["fund_balance"] for s_ in seeds], 0.1) for p in pols}

    # ---- Feas_pre with 64-seed p10 >= 0 in all three stress arms (R-49)
    STRESS: dict[str, dict[str, dict[int, dict]]] = {}

    def stress_runs(p):
        if p.pid not in STRESS:
            STRESS[p.pid] = {}
            for sc, kw in F_ARMS:
                lab = "central_erosion" if sc == "central" else sc
                STRESS[p.pid][lab] = {sd: r for (sd, _, _, _, _), r in
                                      R.map([(sd, p, tau_star[p.pid], sc, kw) for sd in seeds])}
        return STRESS[p.pid]

    def stress_p10(p):
        return {lab: q([r["fund_balance"] for r in st.values()], 0.1) for lab, st in stress_runs(p).items()}

    pre_ok = [p for p in pols if p.s > 0 and tau_feas[p.pid] and p10_fund[p.pid] >= 0
              and sel_v[p.pid]["pipeline_ratio_t60"] >= 1.0 and sel_v[p.pid]["additionality_ratio"] >= 0.5
              and front_sel[p.pid]]
    sp10 = {p.pid: stress_p10(p) for p in pre_ok}
    feas_pre = [p for p in pre_ok if min(sp10[p.pid].values()) >= 0]
    feas_pre.sort(key=lambda p: (-sel_v[p.pid]["J_welfare_musd"], -p.claw, -p.vest, -p.scope, -p.settle, -p.top,
                                 -p.ccap, -p.apr, p.cap, p.pid))
    # deduplicate members whose 64-seed central outcome vectors are identical (R-53)
    dedup, seen_vec, dup_of = [], {}, {}
    for p in feas_pre:
        vec = tuple(round(C[p.pid][sd]["J"], 9) for sd in seeds) + tuple(C[p.pid][sd]["hires"] for sd in seeds)
        if vec in seen_vec:
            dup_of[p.pid] = seen_vec[vec]
            continue
        seen_vec[vec] = p.pid
        dedup.append(p)

    # ---- churn evaluation (B.11)
    def churn(p: Policy, ranks, ss):
        tv = tau_star[p.pid]
        base = {sd: r for (sd, _, _, _, _), r in R.map([(sd, p, tv, "central", {"s_pt": 0.5}) for sd in ss])}
        vs = variants(p)
        jobs = [(sd, p, tv, "central", {"s_pt": 0.5, "deviation": (rk,) + v}) for rk in ranks for v in vs for sd in ss]
        store, vio = {}, []
        blocks = markets = 0
        diag: dict = {}
        for (sd, _, _, _, kw), r in R.map(jobs):
            rk, kind, trig = kw["deviation"]
            store[(rk, (kind, trig), sd)] = r
            blocks += r["n_block"]
            markets += r["n_markets"]
            vio += r["viol"]
            d = diag.setdefault((kind, trig), dict(term=0, claw=0, settled=0, apr=0, side_cred=0, dc=0.0))
            d["term"] += r["terminations"]
            d["claw"] += r["n_clawbacks"]
            d["settled"] += r["n_settled_dev"]
            d["apr"] += r["apr_moves"]
            d["side_cred"] += r["side_credited"]
            d["dc"] += r["settle_charge"] - base[sd]["settle_charge"]
        blocks += sum(c["n_block"] for c in base.values())
        markets += sum(c["n_markets"] for c in base.values())
        out = claim2_stats(store, base, ranks, ss, vs)
        out.update(blocks=blocks, markets=markets, viol=vio, diag=diag, theta=theta_c(p), theta_rot=theta_rot(p),
                   store=store, base=base)
        return out

    def sp_check(p):
        rr = {sd: r for (sd, _, _, _, _), r in R.map([(sd, p, tau_star[p.pid], "strategic_poacher", {}) for sd in seeds])}
        sq = {sd: r for (sd, _, _, _, _), r in R.map([(sd, SQ, 0.0, "strategic_poacher", {}) for sd in seeds])}
        return med([rr[s_]["pipeline"] for s_ in seeds]), ci90({s_: rr[s_]["J"] - sq[s_]["J"] for s_ in seeds})

    def central_ci(p, store=None):
        store = store or C
        return ci90({s_: store[p.pid][s_]["J"] - store[SQ.pid][s_]["J"] for s_ in seeds})

    screened: dict[str, dict] = {}
    x_rec = None
    for p in dedup:
        ch = churn(p, sranks, sseeds)
        ratio_sp, ci_sp = sp_check(p)
        ci_c = central_ci(p)
        ci_5 = central_ci(p, C5)
        ch["sp_ratio"], ch["sp_ci"], ch["c_ci"], ch["c5_ci"] = ratio_sp, ci_sp, ci_c, ci_5
        ch["screen_pass"] = (ch["pass"] and ratio_sp >= 1.0 and ci_sp.lower > 0 and ci_c.lower > 0
                             and ci_5.lower > 0)
        screened[p.pid] = ch
        if ch["screen_pass"] and x_rec is None:
            x_rec = p
    blocked = False
    if x_rec is not None:
        why = "first screen-passing member of deduplicated Feas_pre in J order"
    elif dedup:
        x_rec = min(dedup, key=lambda p: (screened[p.pid]["violation"], -sel_v[p.pid]["J_welfare_musd"], p.pid))
        why = ("recommendation_fallback_rule: no screened member passed the screen (CLAIM-2 clauses and CLAIM-3 "
               "pre-checks); smallest screen CLAIM-2 violation "
               f"({screened[x_rec.pid]['violation']:.4f} MUSD); RELEASE BLOCKED")
        blocked = True
    else:
        cand = [p for p in pols if p.s > 0 and tau_feas[p.pid]] or pols[1:]
        x_rec = max(cand, key=lambda p: (sel_v[p.pid]["J_welfare_musd"], p.pid))
        why = "Feas_pre empty; argmax median J over credited tau-feasible policies; RELEASE BLOCKED"
        blocked = True
    x_J = max(pols, key=lambda p: (sel_v[p.pid]["J_welfare_musd"], p.pid))
    A.append(f"[DECISION] pre-Feas = {[p.pid for p in pre_ok]}; 64-seed p10 fund (central-with-erosion, "
             f"adversarial_stress, ai_capability_jump) = { {k: tuple(round(x, 3) for x in v.values()) for k, v in sp10.items()} }; "
             f"Feas_pre (J order) = {[p.pid for p in feas_pre]}; duplicates removed = {dup_of}; screened = "
             f"{ {k: ('pass' if v['screen_pass'] else 'fail') for k, v in screened.items()} }; x_rec = {x_rec.pid} ({why}); "
             f"x_J = {x_J.pid}.")
    for pid, v in screened.items():
        A.append(f"[SCREEN {pid}] ranks {sranks}, seeds 0..{sseeds[-1]}, {v['n_var']} payoff variants: raw max median "
                 f"dPayoff {v['raw_max']:.4f}, placebo-differenced max p90 {v['p90']:.4f}, max median dJ {v['dJ6']:.4f} "
                 f"(ITS 6) / {v['dJ3']:.4f} (ITS 3), churn increment {v['incr6']:.4f}, pure flood dJ {v['flJ']:.4f} MUSD "
                 f"(violation {v['violation']:.4f}); strategic_poacher median pipeline {v['sp_ratio']:.4f}, CI lower "
                 f"{v['sp_ci'].lower:.3f}; central CI lower {v['c_ci'].lower:.3f} (s_pt 0), {v['c5_ci'].lower:.3f} "
                 f"(s_pt 0.5) -> {'pass' if v['screen_pass'] else 'fail'}.")

    # ---- CLAIM-2 on x_rec (all ranks, all seeds)
    claim2 = churn(x_rec, claim_ranks, seeds) if x_rec.s > 0 else None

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

    # ---- R-48 coalition strike arm (top 50% by S_f0 from t = 6), x_rec and SQ, s_pt 0 and 0.5
    n_strike = int(round(STRIKE_SHARE * N_F))
    STR: dict = {}
    for p in (x_rec, SQ):
        for spt in (0.0, 0.5):
            for st in (0, n_strike):
                STR[(p.pid, spt, st)] = {sd: r for (sd, _, _, _, _), r in R.map(
                    [(sd, p, tau_star[p.pid], "central", {"s_pt": spt, "strike": st}) for sd in seeds])}
    strike_res = {}
    for spt in (0.0, 0.5):
        for p in (x_rec, SQ):
            agg, per = [], []
            for sd in seeds:
                r, c = STR[(p.pid, spt, n_strike)][sd], STR[(p.pid, spt, 0)][sd]
                d = [r["Pi"][f] - c["Pi"][f] for f in ctx_for(sd).rank_order[:n_strike]]
                agg.append(sum(d))
                per.extend(d)
            strike_res[(p.pid, spt)] = (med(agg), q(agg, 0.9), med(per), float(np.mean(np.array(per) > 0)))
        ci_s = ci90({sd: STR[(x_rec.pid, spt, n_strike)][sd]["J"] - STR[(SQ.pid, spt, n_strike)][sd]["J"] for sd in seeds})
        pipe_s = med([STR[(x_rec.pid, spt, n_strike)][sd]["pipeline"] for sd in seeds])
        strike_res[("claim3", spt)] = (pipe_s, ci_s)
    per_striker = {}
    for spt in (0.0, 0.5):
        per_striker[spt] = max(med([STR[(x_rec.pid, spt, n_strike)][sd]["Pi"][int(ctx_for(sd).rank_order[k])]
                                    - STR[(x_rec.pid, spt, 0)][sd]["Pi"][int(ctx_for(sd).rank_order[k])] for sd in seeds])
                               for k in range(n_strike))
    strike_unprof = all(strike_res[(x_rec.pid, spt)][0] <= 0 and per_striker[spt] <= 0 for spt in (0.0, 0.5))
    strike_c3 = all(strike_res[("claim3", spt)][0] >= 1.0 and strike_res[("claim3", spt)][1].lower > 0
                    for spt in (0.0, 0.5))

    # ---- ablations: countercyclical cap, debit settlement, affiliate poach rule (diagnostics + invariants)
    cc_on, cc_off = replace(x_rec, ccap=1), replace(x_rec, ccap=0)
    CC = {}
    for sc in ("ai_capability_jump", "vendor_replacement_stress", "demand_tail_t36"):
        for pp in (cc_on, cc_off):
            CC[(pp.ccap, sc)] = {sd: r for (sd, _, _, _, _), r in R.map(
                [(sd, pp, tau_star[x_rec.pid], sc, {}) for sd in seeds])}

    def small_churn(p, kinds):
        tv = tau_star[x_rec.pid]
        base = {sd: r for (sd, _, _, _, _), r in R.map([(sd, p, tv, "central", {"s_pt": 0.5}) for sd in sseeds])}
        out = {}
        for (sd, _, _, _, kw), r in R.map([(sd, p, tv, "central", {"s_pt": 0.5, "deviation": (rk,) + v})
                                          for rk in sranks for v in kinds for sd in sseeds]):
            rk, kind, trig = kw["deviation"]
            out.setdefault((kind, trig), []).append(pair_payoff(r, base[sd], kind)[0])
        return out

    top_on = x_rec if x_rec.top == 1 else replace(x_rec, top=1, topm=REF_POL.topm, tsh=REF_POL.tsh)
    dg_abl = {pp.settle: small_churn(pp, [("DG", None), ("T", "PC")])
              for pp in (replace(x_rec, settle=1), replace(x_rec, settle=0))}
    apr_abl = {pp.apr: small_churn(pp, [("APR", "PC")]) for pp in (replace(x_rec, apr=1), replace(x_rec, apr=0))}
    pz_abl = {pp.top: small_churn(pp, [("PZ", None)]) for pp in (top_on, replace(x_rec, top=0, topm=0.0, tsh=0.0))}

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
    stored = [r for d_ in (C, C5) for pid in d_ for r in d_[pid].values()]
    stored += [r for sc in arms for pid in arms[sc] for r in arms[sc][pid].values()]
    stored += cal + [r for _, r in aud] + bis_res
    stored += [r for st in STRESS.values() for d_ in st.values() for r in d_.values()]
    stored += [r for d_ in STR.values() for r in d_.values()] + [r for d_ in CC.values() for r in d_.values()]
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
    settle_ok = not any("clawback" in v for v in viol)
    if claim2 and x_rec.settle == 1:
        d = claim2["diag"]
        settle_ok &= all(d[(k, tr)]["claw"] == d[(k, tr)]["term"] for (k, tr) in d if k == "T") if x_rec.vest == 1 else True
        settle_ok &= all(max(dg_abl[1][("DG", None)]) <= 0 for _ in [0])
        settle_ok &= all(d[(k, tr)]["settled"] == d[(k, tr)]["term"] for (k, tr) in d if k in ("T", "FT", "ROT", "LAU"))
    inv["cash_settlement_and_debit_gift_placebo"] = settle_ok
    rot_ok = not any("same-group rehire" in v for v in viol)
    if claim2 and x_rec.scope == 2:
        rot_ok &= claim2["diag"].get(("ROT", "PC"), {"side_cred": 0})["side_cred"] == 0
    if claim2 and x_rec.apr == 1:
        rot_ok &= all(claim2["diag"][(k, tr)]["settled"] == claim2["diag"][(k, tr)]["apr"]
                      for (k, tr) in claim2["diag"] if k == "APR")
    inv["affiliate_group_rotation_and_poach_block"] = rot_ok
    inv["net_additionality_quota"] = not any("quota" in v for v in viol)
    fund_ok = all(r["fund_identity"] for r in stored) and all(0 <= v <= 0.03 for v in tau_star.values())
    fund_ok &= all(C[SQ.pid][s_]["fund_outlay"] == 0 for s_ in seeds) and not any("(fund)" in v for v in viol)
    fund_ok &= all(Fcache[p.pid][tau_star[p.pid]][0] >= 0 for p in pols[1:] if tau_feas[p.pid] and tau_star[p.pid] > 0)
    x_sp10 = stress_p10(x_rec)
    fund_ok &= p10_fund[x_rec.pid] >= 0 and min(x_sp10.values()) >= 0
    inv["fund_identity_triple_stress_solvency"] = fund_ok
    sc_ok = SC >= 7500.0 and all(r["transfer_ok"] for r in stored)
    for r0 in (C[SQ.pid][seeds[0]], C[x_rec.pid][seeds[0]]):
        rw = r0["raw"]
        for scv, itv, psv in ((SC_LOW, ITS, rw["ps"]), (SC_HIGH, ITS, rw["ps"]), (SC, ITS_CHECK, rw["ps"]),
                              (SC, ITS, 0.25)):
            j_lin = (r0["J_dil1"] + (SC - scv) * 1e-6 * (rw["U"] + ITS * rw["NT"])
                     + (ITS - itv) * scv * 1e-6 * rw["NT"] + (rw["ps"] - psv) * scv * 1e-6 * rw["X"])
            U2 = rw["U"] - (rw["ps"] - psv) * rw["X"]
            j_dir = 1e-6 * (rw["surp"] - scv * (U2 + itv * rw["NT"]) - rw["tuition"] - LAMBDA_MCPF * rw["rev"]
                            - LAMBDA_MCPF * rw["deficit"] + rw["tvd"])
            sc_ok &= abs(j_lin - j_dir) <= 1e-9
        sc_ok &= abs(r0["J"] - (r0["J_dil1"] - (DIL_MULT - 1.0) * SC * 1e-6 * rw["dil"])) <= 1e-9
    inv["shadow_cost_dilution_and_J_structure"] = sc_ok
    inv["echo_chamber_guard"] = echo_ok
    inv["credential_neutrality"] = GAMMA_V == 0.0
    inv["bounds_and_rule_codes"] = all(ctx_for(sd).bounds_ok for sd in seeds) and all(
        0 <= p.s <= 0.5 and 1 <= p.cap <= 4 and 0 <= p.claw <= 24 and 0 <= p.vouch <= 18 and 0 <= p.nb <= 24
        and 6 <= p.life <= 24 and 0 <= p.obw <= 1 and p.vest in (0, 1) and p.qrule in (0, 1) and p.dindex in (0, 1)
        and p.idle in (0, 1) and p.scope in (1, 2) and 0 <= p.ptc <= 1 and p.settle in (0, 1) and p.top in (0, 1)
        and 0 <= p.topm <= 36 and 0 <= p.tsh <= 1 and p.ccap in (0, 1) and p.apr in (0, 1) for p in pols)
    inv["determinism"] = det_ok
    for k, v in inv.items():
        A.append(f"[CODE {k}] {'PASS' if v else 'FAIL'}")
    if viol:
        A.append(f"[CODE violations] {len(viol)}; first: {viol[:3]}")
    A.append(f"[CALIBRATION] pre-AI SQ over {len(seeds)} seeds after the R-01 fixed point (pool exit 0.02): median "
             f"MS60/MS0 = {cal_ms:.4f} (band [0.98, 1.02]), J60/J0 = {cal_j:.4f} (band [0.90, 1.10]).")

    # ---- CLAIM-1
    all_runs = list(R.cache.values())
    blocks = sum(r["n_block"] for r in all_runs)
    markets = sum(r["n_markets"] for r in all_runs)
    c1 = blocks == 0 and audit_mismatch == 0 and audit_markets > 0
    A.append(f"[CLAIM-1 all_seed_periods] {'PASS' if c1 else 'FAIL'}: blocking-pair markets = {blocks} of {markets} "
             f"checked across every run (calibration, bisection, central at s_pt 0 and 0.5, stress solvency, arms, "
             f"screening, claim deviations, strike arm, ablations, self-test); generic match equals fast path on "
             f"{audit_markets - audit_mismatch} of {audit_markets} non-trivial audit markets.")

    # ---- CLAIM-2
    if claim2 is None:
        c2 = False
        A.append(f"[CLAIM-2 firm_payoff,planner_J] FAIL: x_rec={x_rec.pid} pays no credit "
                 f"(apprenticeship_wage_credit_share = 0); the claim must be shown under a credit.")
    else:
        c2 = claim2["pass"]
        th = ", ".join(str(x) for x in claim2["theta"])
        thr = ", ".join(str(x) for x in claim2["theta_rot"])
        lt = lambda x: "<=" if x <= 0 else ">"  # noqa: E731
        A.append(
            f"[CLAIM-2 firm_payoff,planner_J] {'PASS' if c2 else 'FAIL'}: x_rec={x_rec.pid}"
            f"{' (RELEASE BLOCKED, recommendation_fallback_rule)' if blocked else ''}; baseline = compliant B.5 rule at "
            f"junior_wage_productivity_passthrough_share = 0.5; deviant = each of {len(claim_ranks)} firm size ranks "
            f"(with its affiliate for group kinds), {len(seeds)} of {len(seeds)} seeds, {claim2['n_var']} payoff "
            f"variants (termination-only and flood+termination over tau_term [{th}], affiliate rotation and affiliate "
            f"poach rotation over [{thr}], launder, post_zero, debit_gift); firm payoff includes the t = 60 mid/senior "
            f"terminal value. firm_payoff: raw max over (rank, variant) of median dPayoff = {claim2['raw_max']:.4f} MUSD "
            f"{lt(claim2['raw_max'])} 0 (at {claim2['raw_arg']}); placebo-differenced max over ranks of p90 of max over "
            f"variants = {claim2['p90']:.4f} MUSD {lt(claim2['p90'])} 0 (rank {claim2['p90_arg']}). planner_J (J at "
            f"over_bandwidth_dilution_shadow_cost_multiplier 2.0): max median dJ over non-flood variants = "
            f"{claim2['dJ6']:.4f} MUSD {lt(claim2['dJ6'])} 0 at ITS 6 and {claim2['dJ3']:.4f} {lt(claim2['dJ3'])} 0 at "
            f"ITS 3; max median churn increment J(FT) - J(FL) = {claim2['incr6']:.4f} {lt(claim2['incr6'])} 0 (ITS 6) and "
            f"{claim2['incr3']:.4f} {lt(claim2['incr3'])} 0 (ITS 3); pure over-bandwidth flood max median dJ = "
            f"{claim2['flJ']:.4f} MUSD {lt(claim2['flJ'])} 0.")
        A.append("[CLAIM-2 DETAIL] raw (rank, variant) median dPayoff > 0: "
                 + (", ".join(f"r{k[0]} {k[1][0]} {k[1][1]} {v:.4f}" for v, k in claim2["raw_pos"][:12]) or "none")
                 + "; per-variant max-over-ranks raw median: "
                 + "; ".join(f"{v[0]} {v[1]}: {x:.4f}" for v, x in claim2["raw_by_var"].items())
                 + "; per-variant max-over-ranks placebo p90: "
                 + "; ".join(f"{v[0]} {v[1]}: {x:.4f}" for v, x in claim2["p90_by_var"].items())
                 + "; per-rank placebo p90 of max_v: "
                 + "; ".join(f"r{rk} {v:.4f} ({claim2['arg_adj'][rk][0]} {claim2['arg_adj'][rk][1]})"
                             for rk, v in sorted(claim2["p90_rank"].items()))
                 + f"; bystander noise floor (same differencing on one non-deviating firm, max over ranks of p90 of "
                   f"max_v) {claim2['floor']:.4f} MUSD; median dJ maximised by {claim2['dJ6_arg']}.")
        pj1 = max(claim2["dJ1"], claim2["dJ1_3"], claim2["incr1"], claim2["incr1_3"], claim2["flJ1"]) <= 0
        A.append(f"[DILUTION-SENSITIVITY] planner_J at multiplier 1.0: max median dJ over non-flood variants "
                 f"{claim2['dJ1']:.4f} (ITS 6) / {claim2['dJ1_3']:.4f} (ITS 3), churn increment {claim2['incr1']:.4f} / "
                 f"{claim2['incr1_3']:.4f}, pure flood max median dJ {claim2['flJ1']:.4f} MUSD -> planner_J would "
                 f"{'pass' if pj1 else 'fail'} at 1.0 (at 2.0: {'pass' if claim2['planner_J_pass'] else 'fail'}); "
                 f"{'CONDITIONAL on the 2.0 valuation' if (claim2['planner_J_pass'] and not pj1) else 'not conditional on the multiplier'}.")
        A.append(f"[CLAIM-2 CONTINUITY] iter_003 tail statistic (raw p90 over seeds of max over variants, max over ranks) "
                 f"= {claim2['p90raw']:.4f} MUSD, next to the placebo-differenced {claim2['p90']:.4f} MUSD.")
        A.append(f"[BR-CHECK] pure over-bandwidth flood firm payoff (not a firm_payoff variant): max over ranks of median "
                 f"{claim2['fl_pi_med']:.4f}, of p90 {claim2['fl_pi_p90']:.4f} MUSD; worst flood dJ at rank "
                 f"{claim2['flJ_arg']}.")
        A.append("[CHURN-MECHANICS] x_rec deviations (all ranks and seeds): "
                 + "; ".join(f"{k} {tr}: terminations {d['term']}, clawbacks {d['claw']}, cash settlements {d['settled']} "
                             f"({d['dc']:.2f} MUSD), affiliate poach moves {d['apr']}, credited side hires {d['side_cred']}"
                             for (k, tr), d in claim2["diag"].items() if k in ("T", "ROT", "APR", "LAU", "DG")) + ".")

    # ---- CLAIM-3 (central at s_pt 0 and 0.5, strategic_poacher, strike gate)
    def c3arm(store_x, store_s):
        ratio_ = med([store_x[s_]["pipeline"] for s_ in seeds])
        d_ = paired_differences({s_: store_x[s_]["J"] for s_ in seeds}, {s_: store_s[s_]["J"] for s_ in seeds})
        return ratio_, ci90(d_), paired_ci(d_, level=0.90, method="bootstrap", n_boot=2000, seed=0), d_

    ratio, ci, cib, diffs = c3arm(C[x_rec.pid], C[SQ.pid])
    ratio5, ci5, cib5, _ = c3arm(C5[x_rec.pid], C5[SQ.pid])
    ratio_sp, ci_sp, cib_sp, _ = c3arm(arms["strategic_poacher"][x_rec.pid], arms["strategic_poacher"][SQ.pid])
    strike_ok = strike_unprof or strike_c3
    c3 = (ratio >= 1.0 and ci.lower > 0 and ratio5 >= 1.0 and ci5.lower > 0 and ratio_sp >= 1.0 and ci_sp.lower > 0
          and strike_ok)

    def cmp(x, lim, strict=False):
        return (">" if x > lim else "<=") if strict else (">=" if x >= lim else "<")
    sx0, sx5 = strike_res[(x_rec.pid, 0.0)], strike_res[(x_rec.pid, 0.5)]
    A.append(f"[CLAIM-3 pipeline_t60,J_ci] {'PASS' if c3 else 'FAIL'}: x_rec={x_rec.pid}; central "
             f"(pool exit 0.02, partial scarring 0.5, J at dilution multiplier 2.0): s_pt 0: median MS60/MS0 = "
             f"{ratio:.4f} {cmp(ratio, 1.0)} 1.0, 90% paired CI (empirical) of J(x_rec)-J(SQ) = [{ci.lower:.3f}, "
             f"{ci.upper:.3f}] MUSD, lower {cmp(ci.lower, 0, True)} 0, bootstrap [{cib.lower:.3f}, {cib.upper:.3f}]; s_pt 0.5: "
             f"median MS60/MS0 = {ratio5:.4f} {cmp(ratio5, 1.0)} 1.0, CI [{ci5.lower:.3f}, {ci5.upper:.3f}], lower "
             f"{cmp(ci5.lower, 0, True)} 0; strategic_poacher: median MS60/MS0 = {ratio_sp:.4f} {cmp(ratio_sp, 1.0)} 1.0, "
             f"CI [{ci_sp.lower:.3f}, {ci_sp.upper:.3f}], lower {cmp(ci_sp.lower, 0, True)} 0 ({len(seeds)} seeds each); "
             f"coalition strike (junior_hiring_strike_coalition_share 0.5, onset 6): strikers' aggregate dPayoff median "
             f"{sx0[0]:.3f} (s_pt 0) and {sx5[0]:.3f} (s_pt 0.5) MUSD, largest per-striker-rank median "
             f"{per_striker[0.0]:.3f} / {per_striker[0.5]:.3f} MUSD -> strike "
             f"{'privately unprofitable' if strike_unprof else 'profitable'}; SC = 11600.")
    for spt in (0.0, 0.5):
        pipe_s, ci_s = strike_res[("claim3", spt)]
        a, b = strike_res[(x_rec.pid, spt)], strike_res[(SQ.pid, spt)]
        A.append(f"[STRIKE s_pt {spt}] top {n_strike} firms post zero from t = {ONSET_STRIKE}: x_rec strikers' aggregate "
                 f"dPayoff median {a[0]:.3f} p90 {a[1]:.3f} MUSD, per-striker median {a[2]:.3f}, share of strikers "
                 f"gaining {a[3]:.2f}; under SQ aggregate median {b[0]:.3f} p90 {b[1]:.3f}, per-striker share gaining "
                 f"{b[3]:.2f}; x_rec vs SQ both striking: median pipeline {pipe_s:.4f}, 90% CI [{ci_s.lower:.3f}, "
                 f"{ci_s.upper:.3f}] MUSD.")
    for lab, scv in (("SC_low", SC_LOW), ("SC_high", SC_HIGH)):
        dd = {s_: diffs[s_] + (SC - scv) * 1e-6 * ((C[x_rec.pid][s_]["U_disc"] + ITS * C[x_rec.pid][s_]["NT_disc"])
                                                    - (C[SQ.pid][s_]["U_disc"] + ITS * C[SQ.pid][s_]["NT_disc"]))
              for s_ in seeds}
        c = ci90(dd)
        A.append(f"[SC-SENSITIVITY] {lab} = {scv:.1f}: central 90% empirical paired CI of J(x_rec)-J(SQ) = "
                 f"[{c.lower:.3f}, {c.upper:.3f}] MUSD.")
    c_1 = ci90({s_: C[x_rec.pid][s_]["J_dil1"] - C[SQ.pid][s_]["J_dil1"] for s_ in seeds})
    A.append(f"[DILUTION-SENSITIVITY] central J at multiplier 1.0: CI [{c_1.lower:.3f}, {c_1.upper:.3f}] MUSD; frontier "
             f"at 1.0 = {[p.pid for p in pols if front_all1[p.pid]]}; at 2.0 = {[p.pid for p in pols if front_all[p.pid]]}.")

    def ps_shift(store_x, store_s, ps_new, ps_old):
        return {s_: (store_x[s_]["J"] + (ps_old - ps_new) * SC * 1e-6 * store_x[s_]["X_disc"])
                - (store_s[s_]["J"] + (ps_old - ps_new) * SC * 1e-6 * store_s[s_]["X_disc"]) for s_ in seeds}
    ex_parts = []
    ne, ph = arms["central_no_exit"], arms["pool_exit_high"]
    for lab, dd, pipe in (
            ("(0, -) central_no_exit", {s_: ne[x_rec.pid][s_]["J"] - ne[SQ.pid][s_]["J"] for s_ in seeds},
             med([ne[x_rec.pid][s_]["pipeline"] for s_ in seeds])),
            ("(0.02, 0.5) central", diffs, ratio),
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
    A.append(f"[J-DECOMPOSITION] x_rec vs SQ (central): median J gain {gain:.2f} MUSD; median avoided scarring and "
             f"dilution {gain_scar:.2f} MUSD at multiplier 1.0.")
    # solvency per stress arm, countercyclical cap ablation
    A.append(f"[SOLVENCY] x_rec tau* = {tau_star[x_rec.pid]:.6f}; 64-seed p10 fund balance: central "
             f"{p10_fund[x_rec.pid]:.3f}, central-with-erosion {x_sp10['central_erosion']:.3f}, adversarial_stress "
             f"{x_sp10['adversarial_stress']:.3f}, ai_capability_jump {x_sp10['ai_capability_jump']:.3f} MUSD.")
    cc_parts = []
    for sc in ("ai_capability_jump", "vendor_replacement_stress", "demand_tail_t36"):
        on, off = CC[(1, sc)], CC[(0, sc)]
        cc_parts.append(f"{sc}: p10 fund {q([r['fund_balance'] for r in on.values()], 0.1):.3f} with the cap vs "
                        f"{q([r['fund_balance'] for r in off.values()], 0.1):.3f} without; median months scaled "
                        f"{med([r['kappa_months'] for r in on.values()]):.0f}, median minimum scale "
                        f"{med([r['kappa_min'] for r in on.values()]):.2f}; credited hires "
                        f"{med([r['credited_hires'] for r in on.values()]):.0f} vs "
                        f"{med([r['credited_hires'] for r in off.values()]):.0f}")
    A.append(f"[COUNTERCYCLICAL] countercyclical_credit_outlay_cap_rule 1 vs 0 on x_rec's other levers at x_rec's tau*: "
             + "; ".join(cc_parts) + " MUSD.")
    A.append(f"[SETTLEMENT] debit_gift ({DG_N} debits at t = {DG_T}, no termination), ranks {sranks}, seeds "
             f"0..{sseeds[-1]}: dPayoff max {max(dg_abl[1][('DG', None)]):.4f} MUSD under "
             f"termination_debit_settlement_rule 1 vs p90 {q(dg_abl[0][('DG', None)], 0.9):.4f}, max "
             f"{max(dg_abl[0][('DG', None)]):.4f} under rule 0; termination at PC median dPayoff "
             f"{med(dg_abl[1][('T', 'PC')]):.4f} (rule 1) vs {med(dg_abl[0][('T', 'PC')]):.4f} (rule 0).")
    A.append(f"[AFFILIATE-POACH] APR PC group dPayoff median {med(apr_abl[1][('APR', 'PC')]):.4f}, p90 "
             f"{q(apr_abl[1][('APR', 'PC')], 0.9):.4f} under affiliate_poach_rotation_rule 1 vs median "
             f"{med(apr_abl[0][('APR', 'PC')]):.4f}, p90 {q(apr_abl[0][('APR', 'PC')], 0.9):.4f} under rule 0 MUSD.")
    A.append(f"[TRAIN-OR-PAY] unilateral post_zero dPayoff median {med(pz_abl[1][('PZ', None)]):.4f}, p90 "
             f"{q(pz_abl[1][('PZ', None)], 0.9):.4f} with train_or_pay_levy_rule 1 (surcharge {top_on.topm:.0f} months, "
             f"target share {top_on.tsh}; {'OUT OF PRECEDENT, above the about 6-month Gate 1.5 line' if top_on.topm > 6 else 'within the Gate 1.5 precedent line'}) "
             f"vs median {med(pz_abl[0][('PZ', None)]):.4f}, p90 "
             f"{q(pz_abl[0][('PZ', None)], 0.9):.4f} without; compliant surcharge paid, central median "
             f"{med([r['surcharge'] for r in C[x_rec.pid].values()]):.3f} MUSD per run; levy plus surcharge as a share of "
             f"the payroll-and-compute base (discounted, central median) "
             f"{med([r['raw']['rev'] / max(r['base_disc'], 1.0) for r in C[x_rec.pid].values()]):.4f}.")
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
                     f"{med([rr[s_]['U_sum'] for s_ in seeds]):.0f} junior-months.")
        c = ci90({s_: arms[sc][x_rec.pid][s_]["J"] - arms[sc][SQ.pid][s_]["J"] for s_ in seeds})
        A.append(f"[STRESS {sc}] x_rec vs SQ 90% empirical paired CI [{c.lower:.3f}, {c.upper:.3f}] MUSD; x_rec median "
                 f"pipeline {med([arms[sc][x_rec.pid][s_]['pipeline'] for s_ in seeds]):.3f} (stress result, not a claim).")
    advx = arms["adversarial_stress"][x_rec.pid]
    A.append(f"[RELABEL] adversarial_stress x_rec: relabel requests median "
             f"{med([r['relabel_requests'] for r in advx.values()]):.0f} per run, credits granted "
             f"{sum(r['relabel_credits'] for r in advx.values())} (all runs: {relabel_total}); mutation self-test "
             f"(seeds 0..3) relabel credits {selftest_credits}.")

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
            "J_dilution_1_musd": [store[s_]["J_dil1"] for s_ in ss],
            "ms_ratio_t36": [store[s_]["ms36"] for s_ in ss],
            "junior_stock_ratio_t60": [store[s_]["jun60"] for s_ in ss],
            "fund_balance_musd": [store[s_]["fund_balance"] for s_ in ss],
            "credited_hires": [store[s_]["credited_hires"] for s_ in ss],
            "total_hires": [store[s_]["hires"] for s_ in ss],
            "terminations": [store[s_]["terminations"] for s_ in ss],
            "scarring_cost_musd": [store[s_]["scarring"] for s_ in ss],
            "clawback_musd": [store[s_]["clawback"] for s_ in ss],
            "settlement_charge_musd": [store[s_]["settle_charge"] for s_ in ss],
            "train_or_pay_surcharge_musd": [store[s_]["surcharge"] for s_ in ss],
            "credit_scale_months_below_one": [store[s_]["kappa_months"] for s_ in ss],
            "poach_fee_musd": [store[s_]["poach_fee"] for s_ in ss],
            "origin_fee_musd": [store[s_]["origin_fee"] for s_ in ss],
            "occupational_exits": [store[s_]["occ_exits"] for s_ in ss],
            "strategic_poaches": [store[s_]["strategic_poaches"] for s_ in ss],
            "blocking_pair_markets": [store[s_]["n_block"] for s_ in ss],
        }
        metrics = {k: float(med(v)) for k, v in vals.items()}
        m90 = {k: float(q(v, 0.9)) for k, v in vals.items()}
        metrics.update(tau_star=tau_star[p.pid], tau_feasible=float(tau_feas[p.pid]),
                       on_frontier=float(front_all[p.pid]) if scenario == "central" else 0.0,
                       fund_balance_p10_musd=q(vals["fund_balance_musd"], 0.1), churn_screen_status=float(status),
                       weighted_score=0.0)
        if p.pid in sp10:
            metrics.update({f"{k}_fund_balance_p10_musd": float(v) for k, v in sp10[p.pid].items()})
        if ch is not None:
            metrics.update(churn_raw_max_median_dpayoff_musd=float(ch["raw_max"]),
                           churn_placebo_p90_dpayoff_musd=float(ch["p90"]), churn_max_dJ_musd=float(ch["dJ6"]),
                           churn_increment_dJ_musd=float(ch["incr6"]), flood_dJ_musd=float(ch["flJ"]),
                           churn_violation_musd=float(ch["violation"]))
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
            st = (1 if ch["pass"] else 0) if p == x_rec and claim2 else (
                (1 if ch["screen_pass"] else 0) if ch else -1)
            en = entry(p, C[p.pid], C[SQ.pid], "central", p.pid, ch, st)
            en["metrics"]["weighted_score"] = ws[p.pid]
            frontier.append(en)
    for p in comp_set:
        frontier.append(entry(p, C5[p.pid], C5[SQ.pid], "central_spt05", f"{p.pid}@central_spt05"))
    for sc in ARMS:
        for p in comp_set:
            frontier.append(entry(p, arms[sc][p.pid], arms[sc][SQ.pid], sc, f"{p.pid}@{sc}"))
    for p in (x_rec, SQ):
        frontier.append(entry(p, STR[(p.pid, 0.5, n_strike)], STR[(SQ.pid, 0.5, n_strike)], "coalition_strike",
                              f"{p.pid}@coalition_strike"))
    A.append(f"[FRONTIER] central five-objective frontier (64-seed medians, J at dilution multiplier 2.0, s_pt 0): "
             f"{[p.pid for p in pols if front_all[p.pid]]}; at s_pt 0.5: {[p.pid for p in pols if front_all5[p.pid]]}; "
             f"selection frontier (seeds 0..31): {[p.pid for p in pols if front_sel[p.pid]]}.")
    for p in pols:
        v = all_v[p.pid]
        A.append(f"[POLICY {p.pid}] median J {v['J_welfare_musd']:.2f} MUSD (s_pt 0.5: {all_v5[p.pid]['J_welfare_musd']:.2f}; "
                 f"multiplier 1.0: {all_v1[p.pid]['J_welfare_musd']:.2f}), pipeline {v['pipeline_ratio_t60']:.3f}, "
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
