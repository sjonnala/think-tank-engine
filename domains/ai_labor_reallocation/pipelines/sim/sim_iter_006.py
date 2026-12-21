"""Agent 3 simulation for ai_labor_reallocation iter_006 (v1 domain-closure attempt, strict-seal target).

Implements domains/ai_labor_reallocation/runs/iter_006/02_mechanism_spec.yaml. It starts from sim_iter_005.py (copied,
never imported for its run loop, so iter_005 stays byte-identical) and adds the iter_006 change-log rules R-71..R-86 of
the spec, cited inline. They integrate the 16 iter_005 red-team next_iter_shocks by exact key under the owner's four
approved decisions (uncapped train-or-pay surcharge and token posting; exact over-bandwidth flood separation with
256-seed near-zero resolution and a faithful planner_J scope; R-57 spell carryover with a forfeit-month bar and a gated
flood coalition; six-arm tau* with an MCPF-priced vendor-stress facility). sim_iter_001.py .. sim_iter_005.py are never
edited; the seed context (streams 0..9, R-01 calibration) and the matching primitives are imported from iter_002/iter_003
unchanged, so every iter_006 run shares common random numbers with iter_003..iter_005.

Usage: .venv/bin/python domains/ai_labor_reallocation/pipelines/sim/sim_iter_006.py [--workers 4] [--quick] [--pilot]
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
ITER = "006"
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
DIL_MULT = 2.0         # R-50 over_bandwidth_dilution_shadow_cost_multiplier (headline J and the R-54 charge)
EPS_CC = 1.0           # R-51 countercyclical cap denominator floor (USD)
RUN_BOUND = 90000      # B.12 run bound used by the benchmark guard (stop above 130 single-CPU minutes)
TAU_HEADROOM = 0.9     # R-65 levy_headroom_share: tau* <= 0.9 x 0.03 for a recommendable policy
H_PROB_ANNUAL = 0.1    # R-62 posting_rule_probation_failure_hazard_annual (prior median)
T_PROB = 6             # R-60/R-62 documented probation period (months) exempt from settlement under scope rule 1
STRIKE_INT = 0.5       # R-66 junior_hiring_strike_intensity (partial strike)
FLOOD_COAL = 0.25      # R-67 over_bandwidth_flood_coalition_share (five smallest firms, onset 0)
JUMP3_MULT, JUMP3_T = 3.0, 12   # R-69 early_career_ai_exposed_employment_change x3.0 from t = 12
N_BOOT = 400           # R-56 bootstrap draws for P(median > 0) and the R-77 bootstrap standard errors
N_SCREEN_MAX = 4       # B.12 screen at most this many Feas_pre members (stop at the first pass); R-77 full-rank screen
SEEDS = list(range(64))
PILOT = list(range(16))
SEL = list(range(32))
SCREEN_SEEDS = list(range(32))   # R-77: screen on all 20 ranks x 32 seeds (the gated statistic's ranks)
SCREEN_RANKS = list(range(20))
RES_SEEDS = 256        # R-77 claim2_resolution_seeds: near-zero CLAIM-2 cells are re-run on 256 paired seeds
RES_SE = 2.0           # R-77 a cell is near zero when |statistic| <= 2 bootstrap standard errors
SCREEN_RES = 64        # R-77 near-zero screen cells are resolved on the 64-seed set (pilot: everything on 16 -> 64)
T_FIRE_MIN = 0.10      # R-76 a trigger cell firing in fewer than 10% of seeds is reported as non-firing
H_PROB_STRESS = 0.3    # R-86 posting_rule_probation_failure_hazard_annual evaluated in demand-bound arms
COLLAPSE_DELTA = 0.5   # R-84 declared severe macro-demand collapse state: Delta_t < 0.5 (vendor_replacement_stress)
REHIRE_OLD = 12        # R-85 termination_settlement_rehire_window_months = 12 reproduces the iter_005 rule exactly
ARMS = ("central_no_exit", "rate_cycle", "bandwidth_slack", "vendor_replacement_stress", "ai_capability_jump",
        "demand_tail_t36", "adversarial_stress", "strategic_poacher", "pool_exit_high", "ai_capability_jump_early")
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
    obc: int = 0       # over_bandwidth_junior_month_charge_rule (R-54)
    pfr: int = 0       # over_bandwidth_posting_credit_forfeit_rule (R-55)
    ipr: int = 0       # intra_pair_compliant_reallocation_rule (R-57)
    waiv: int = 0      # train_or_pay_pool_availability_waiver_rule (R-58)
    tscope: int = 0    # termination_settlement_scope_rule (R-60)
    floor: float = 69600.0  # settlement_charge_floor_usd (R-61; iter_004 hard-coded ITS x SC)
    bcap: float = 0.03      # total_levy_burden_share_cap (R-59)
    kfloor: float = 0.0     # countercyclical_credit_scale_floor (R-63)
    bxr: int = 0       # train_or_pay_surcharge_burden_cap_exemption_rule (R-71)
    wmp: int = 0       # train_or_pay_waiver_minimum_posting_rule (R-72)
    ipc: int = 0       # intra_pair_reallocation_spell_carryover_rule (R-79)
    ifb: int = 0       # intra_pair_reallocation_forfeit_month_bar_rule (R-80)
    dfl: float = 0.0   # net_additionality_baseline_demand_index_floor (R-83)
    fac: float = 0.0   # training_fund_contingent_deficit_allowance_musd (R-84)
    rwin: int = 12     # termination_settlement_rehire_window_months (R-85; 12 = the iter_005 rule)

    @property
    def pid(self) -> str:
        return (f"s{int(round(self.s * 100)):02d}_k{int(self.cap)}_c{int(self.claw):02d}_v{int(self.vouch):02d}"
                f"_b{int(self.nb):02d}_l{int(self.life):02d}_r{self.vest}{self.qrule}{self.dindex}{self.idle}"
                f"_g{self.scope}_p{int(round(self.ptc * 10)):02d}_x{self.settle}{self.top}{self.ccap}{self.apr}"
                f"_m{int(self.topm):02d}_h{int(round(self.tsh * 100)):02d}"
                f"_y{self.obc}{self.pfr}{self.ipr}{self.waiv}{self.tscope}_f{int(round(self.floor / 1000.0)):02d}"
                f"_q{int(round(self.bcap * 1000)):02d}_z{int(round(self.kfloor * 10)):02d}"
                f"_e{self.bxr}{self.wmp}{self.ipc}{self.ifb}_d{int(round(self.dfl * 10)):02d}_a{int(round(self.fac)):02d}"
                f"_w{int(self.rwin):02d}")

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
                "affiliate_poach_rotation_rule": float(self.apr),
                "over_bandwidth_junior_month_charge_rule": float(self.obc),
                "over_bandwidth_posting_credit_forfeit_rule": float(self.pfr),
                "intra_pair_compliant_reallocation_rule": float(self.ipr),
                "train_or_pay_pool_availability_waiver_rule": float(self.waiv),
                "termination_settlement_scope_rule": float(self.tscope),
                "settlement_charge_floor_usd": self.floor, "total_levy_burden_share_cap": self.bcap,
                "countercyclical_credit_scale_floor": self.kfloor,
                "train_or_pay_surcharge_burden_cap_exemption_rule": float(self.bxr),
                "train_or_pay_waiver_minimum_posting_rule": float(self.wmp),
                "intra_pair_reallocation_spell_carryover_rule": float(self.ipc),
                "intra_pair_reallocation_forfeit_month_bar_rule": float(self.ifb),
                "net_additionality_baseline_demand_index_floor": self.dfl,
                "training_fund_contingent_deficit_allowance_musd": self.fac,
                "termination_settlement_rehire_window_months": float(self.rwin), "training_levy_rate": tau}


H3 = dict(vest=1, qrule=1, dindex=1, idle=1, scope=2, ptc=0.5)          # iter_003 x_rec rule codes
H4 = dict(H3, settle=1, top=1, topm=24.0, tsh=0.5, ccap=1, apr=1)       # every iter_004 rule on
H5 = dict(H4, topm=6.0, tsh=0.75, ptc=1.0, dindex=0, obc=1, pfr=1, ipr=1, waiv=1, tscope=1, floor=69600.0, bcap=0.03,
          kfloor=0.8)                                                   # iter_005 reference rules (R-54..R-68)
H6 = dict(H5, tsh=1.4, bxr=1, wmp=1, ipc=1, ifb=1, dindex=1, dfl=0.3, fac=5.0, rwin=24)   # iter_006 owner decisions
SQ_POL = Policy(0.0, 1.0, 0.0, 0.0, 0.0, 12.0)
VO_POL = Policy(0.0, 1.0, 0.0, 12.0, 0.0, 12.0, idle=1)
REF_POL = Policy(0.35, 1.0, 24.0, 0.0, 12.0, 12.0, **H6)                # scope rule 1 reference
X5_POL = Policy(0.35, 1.0, 24.0, 0.0, 12.0, 12.0, **dict(H5, tscope=0))  # iter_005 x_rec levers, iter_006 rules off


def policy_set() -> list[Policy]:
    """B.12 policy set (R-87): SQ, VO, the credit-share x lifetime grid under the iter_006 owner decisions at both
    termination_settlement_scope_rule codes, one-at-a-time ablations of REF (every new rule and every tuned lever), and
    the iter_005 x_rec levers with the iter_006 rules off."""
    ps = [SQ_POL, VO_POL]
    ps += [Policy(s, 1.0, 24.0, 0.0, 12.0, L, **dict(H6, tscope=ts)) for ts in (1, 0) for s in (0.25, 0.35, 0.5)
           for L in (6.0, 12.0)]
    r = REF_POL
    ps += [replace(r, tsh=1.0), replace(r, tsh=1.25), replace(r, tsh=1.55), replace(r, topm=9.0), replace(r, topm=12.0)]
    ps += [replace(r, bxr=0), replace(r, wmp=0), replace(r, ipc=0), replace(r, ifb=0),
           replace(r, ipr=0, ipc=0, ifb=0), replace(r, dfl=0.0), replace(r, dindex=0, dfl=0.0), replace(r, fac=0.0),
           replace(r, rwin=12)]
    ps += [X5_POL]
    assert len({p.pid for p in ps}) == len(ps), len(ps)
    return ps


def theta_c(p: Policy) -> list:
    return s3.theta_c(p)


def theta_rot(p: Policy) -> list:
    return s3.theta_rot(p)


def variants(p: Policy) -> list:
    """V (R-74, R-75, R-76, R-85): (kind, trigger). T termination-only, FT over-bandwidth flood + termination (the flood
    component is FLOB), ROT affiliate rotation, APR affiliate poach rotation, LAU launder, PZ unilateral post_zero, TOK
    token posting (min(V_B5, 1)) and posting-scale variants (0.25 and 0.5 x V_B5), DG debit_gift placebo, FLOB pure
    over-bandwidth flood, XS cross-pair swap and RW rehire-after-window (scope rule 1 only). FL (the raw iter_005 flood,
    in-bandwidth filling included) is run and reported beside FLOB but is not in V_pay (R-75)."""
    v = [("T", tr) for tr in theta_c(p)] + [("FT", tr) for tr in theta_c(p)]
    if p.tscope == 1:
        v += [("T", "PR")]                                 # R-60 probation-labelled termination (stricter gate)
    v += [("ROT", tr) for tr in theta_rot(p)] + [("APR", tr) for tr in theta_rot(p)]
    v += [("LAU", None), ("PZ", None), ("TOK", 1), ("TOK", 25), ("TOK", 50), ("DG", None), ("FLOB", None)]
    if p.tscope == 1 and p.settle == 1:
        v += [("XS", None), ("RW", None)]                  # R-85 cross-pair swap and rehire after the window
    return v


REPORTED = [("FL", None)]                                  # R-75 raw flood: run and reported, not gated
GROUP_KINDS = ("ROT", "LAU", "APR", "XS", "RW")
TRIGGER_KINDS = ("T", "FT", "ROT", "APR", "LAU", "XS", "RW")   # R-76 fired = the deviation's own action occurred
PJ_KINDS = ("T", "ROT", "APR", "LAU", "DG", "XS", "RW")        # R-78 gated planner_J (subsidy-claiming deviations)
PZ_KINDS = ("PZ", "TOK")                                       # R-78 firm_payoff only; dJ reported with benchmark


# ----------------------------------------------------------------------------- seed context (B.1, B.2, B.16)
SeedCtx = s3.SeedCtx
build_ctx = s3.build_ctx
make_seed = s3.make_seed   # iter_003 R-01 fixed point, identical seed contexts (common random numbers)


# ----------------------------------------------------------------------------- one run (B.4)
def run(ctx: SeedCtx, pol: Policy, tau: float, scenario: str, *, deviation: tuple | None = None,
        s_pt: float | None = None, erosion: bool = False, its: float = ITS, audit: bool = False,
        delta_override: str | None = None, a_v_override: float | None = None, selftest: bool = False,
        strike: int = 0, strike_int: float = 1.0, flood_coal: int = 0, fwd: int = 1, flood_rule: str = "ob",
        h_prob: float | None = None) -> dict:
    """One 60-month run. strike = number of the largest firms by S_f0 that withhold strike_int of their compliant
    vacancies from ONSET_STRIKE (R-48 coalition arm, R-66 partial intensity; 0 = no strike); flood_coal = number of
    the smallest firms by S_f0 that flood from t = 0 (R-67), with the FLOB over-bandwidth rule (flood_rule "ob", R-81
    gated) or the raw FL rule (flood_rule "raw", reported); fwd = 1 forward-looking posting rule (R-62), 0 = the
    iter_004 myopic B.5 rule; h_prob = the posting belief's annual probation-failure hazard (R-86; None = 0.1)."""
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
    obc, pfr, ipr, waiv, tscope = pol.obc, pol.pfr, pol.ipr, pol.waiv, pol.tscope
    floor_usd, bcap, kfloor = pol.floor, pol.bcap, pol.kfloor
    bxr, wmp, ipc, ifb, dfl, rwin = pol.bxr, pol.wmp, pol.ipc, pol.ifb, pol.dfl, int(pol.rwin)
    new_window = rwin > REHIRE_OLD                         # R-85: the iter_006 rule (any credited hire, marker kept)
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
    flooders = np.zeros(N_F, dtype=bool)       # R-67 coalition flood (smallest firms by S_f0)
    if flood_coal > 0:
        flooders[rank_order[N_F - flood_coal:]] = True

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
        if scenario == "ai_capability_jump_early":                      # R-69
            return 1.0 + d["dE"] if t < JUMP3_T else 1.0 + JUMP3_MULT * d["dE"]
        if scenario == "demand_tail_t36":
            return 1.0 + d["dE"] if t < 36 else 1.0 + 3.0 * d["dE"]
        raise ValueError(scenario)

    def r_t(t):
        if scenario == "ai_capability_jump" and t >= 24:
            return r_base * 1.5
        if scenario == "ai_capability_jump_early" and t >= JUMP3_T:    # R-69 same review-hour shock, earlier
            return r_base * 1.5
        return r_base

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
    k_i = np.ones(N)                        # R-63 credit scale fixed at the hire month (grandfathering)
    realloc = np.zeros(N, dtype=bool)       # R-57 moved once by intra-pair reallocation
    ex_firm = np.full(N, -1, dtype=np.int64)  # R-60 firm whose exempt termination released worker i
    ex_t = np.full(N, -999, dtype=np.int64)
    ex_db = np.zeros(N, dtype=np.int64)
    ff_t = np.full(N, -999, dtype=np.int64)  # R-80 month of a hire made in an R-55 forfeit month
    rw_t = np.full(N, -999, dtype=np.int64)  # R-85 month the RW deviant released worker i (rehire-after-window)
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
    b_hist = np.zeros((T_STEPS, N_F))       # R-47 replacement flow b*_f,t (uncapped)
    tgt_hist = np.zeros((T_STEPS, N_F))     # R-73 monthly train-or-pay target min(A_f,t, tsh * b*_f,t)
    waived = np.zeros((T_STEPS, N_F), dtype=bool)  # R-58 pool-availability waiver by firm-month
    sur_marg = np.zeros(N_F)                # R-62 marginal surcharge saving per in-bandwidth hire (last month)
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
    null_firm = null_aff = -1
    if deviation is not None:
        rank, kind, trig = deviation
        dev_firm = int(rank_order[rank])
        aff_firm = int(partner[dev_firm])
        nr = rank + 2 if rank + 2 < N_F else rank - 2              # R-56 same-size-tier null bystander
        null_firm = int(rank_order[nr])
        null_aff = int(partner[null_firm])
        if kind == "XS":                                            # R-85 swap counterparty: rank + 4 (or - 4)
            sr = rank + 4 if rank + 4 < N_F else rank - 4
            aff_firm = int(rank_order[sr])
    flood_dev = kind in ("FT", "FL", "FLOB")
    flood_ob = kind in ("FT", "FLOB")                               # R-75/R-76 over-bandwidth-only flood component
    pz_dev = kind == "PZ"
    tok_dev = kind == "TOK"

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
    obc_tot = 0.0                           # R-54 over-bandwidth junior-month charges (undiscounted USD)
    obc_dev = 0.0
    obc_viol = 0.0
    realloc_moves = 0                       # R-57
    forfeit_months = forfeit_dev = forfeit_hires = 0   # R-55
    waived_fm = 0                           # R-58 waived firm-months
    sur_capped = 0                          # R-59 firm-months where the burden cap bound
    sur_ff = np.zeros(N_F)                  # train-or-pay surcharge paid by firm (undiscounted USD)
    burden_max = 0.0                        # R-59 max over firm-months of (levy + surcharge) / base
    n_exempt = 0                            # R-60 terminations exempt from settlement
    n_exempt_dev = 0                        # R-60 exempt deviation releases (S3 only)
    n_launder = 0                           # R-60 exempt terminations settled on a same-pair rehire
    dil_disc = 0.0
    base_disc = 0.0
    dev_acts = 0                            # R-76 terminations / moves / debit gifts made by the deviation itself
    fl_acts = 0                             # R-75 months the flood deviation posted above its compliant count
    wh_acts = 0                             # R-74 months the PZ / TOK deviation withheld vacancies
    kf_bind = 0                             # R-82 months where the countercyclical scale floor bound
    levy_share_max = 0.0                    # R-71 max per-firm-month base levy / levy base (the capped quantity)
    n_settle_cred = 0                       # R-85 exempt exits settled on a later credited hire outside the pair
    xs_moves = rw_moves = 0                 # R-85 swap and after-window side hires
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

    hp = H_PROB_ANNUAL if h_prob is None else h_prob        # R-86 demand-bound arm evaluation at 0.3
    h_m = 1.0 - (1.0 - hp) ** (1.0 / 12.0)                  # R-62 monthly probation-failure hazard (belief only)
    kk1 = np.arange(H_MYOPIC + 1)
    win12 = float((BETA ** np.arange(W_TOP)).sum())
    A60 = cal["A60"]

    def settle_belief(qv1: bool) -> np.ndarray:
        """R-62 expected settlement charge per hire by month k (scope rule R-60 decides who is charged)."""
        if fwd != 1 or settle != 1 or s <= 0:
            return np.zeros(H_MYOPIC)
        if tscope == 1:
            if not qv1:
                return np.zeros(H_MYOPIC)
            charged = (kk >= T_PROB) & (kk < claw)
        else:
            charged = np.ones(H_MYOPIC, dtype=bool)
        db = np.maximum(1, np.minimum(kk, E_eff)) if qv1 else np.ones(H_MYOPIC)
        return h_m * charged * np.maximum(s * w_J * db, floor_usd)

    sb1, sb0 = settle_belief(True), settle_belief(False)

    def npv(lam, qv, tau_, c_rev, pf, eps, s_=None):
        """B.5 posting NPV of one junior hire over the H_MYOPIC = 24 month window. fwd 0: the iter_004 myopic rule.
        fwd 1 (R-62) adds (a) the terminal pipeline value: the hire's mid annuity A60 x (MU - 1) x W_M, discounted
        to the month it is expected to become a mid (24 + the junior months it still needs at the firm's lambda)
        and weighted by its survival to month 24; (b) minus the expected settlement charge at the probation-failure
        hazard (scope rule R-60 decides who is charged); (c) plus the train-or-pay surcharge an in-bandwidth hire
        avoids over the next 12 months when the firm is in an uncapped shortfall."""
        s_ = s_bel[0] if s_ is None else s_
        kx = kk1 if fwd == 1 else kk
        surv = ((1.0 - h_sep) ** kx)[None, :] * (1.0 - pf)[:, None] ** np.maximum(0, kx - T_TRAINED)[None, :]
        ek = kx[None, :] * lam[:, None]
        phi = PHI0 + (phi1 - PHI0) * np.minimum(ek / T_JM, 1.0)
        jun = ek < T_JM
        credit = s_ * qv[:, None] * (kx[None, :] < E_eff) * w_J
        pi_j = ((1.0 - s_pt) * w_J * m_AI[:, None] * (phi - PHI0) + w_J * m_AI[:, None] * PHI0 - w_J + credit
                - c_rev[:, None])
        pi_m = (MU - 1.0) * W_M - tau_ * (1.0 - eps) * W_M
        flow = np.where(jun, pi_j, pi_m)
        val = (disc_k[None, :] * surv[:, :H_MYOPIC] * flow[:, :H_MYOPIC]).sum(axis=1)
        if fwd == 1:
            rem = np.maximum(0.0, (T_JM - H_MYOPIC * lam) / np.maximum(lam, 1e-6))          # months still junior
            val = val + BETA ** (H_MYOPIC + rem) * surv[:, H_MYOPIC] * (MU - 1.0) * W_M * A60     # (a)
            qv_ = np.broadcast_to(np.asarray(qv, dtype=float), lam.shape)
            sbel = qv_[:, None] * sb1[None, :] + (1.0 - qv_[:, None]) * sb0[None, :]
            val = val - (disc_k[None, :] * surv[:, :H_MYOPIC] * sbel).sum(axis=1)                # (b)
            val = val + sur_marg * win12                                                         # (c)
        return val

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
        """R-45/R-61 cash settlement of a termination debit: max(s * w_J * db, settlement_charge_floor_usd), paid to
        the fund."""
        return max(s * w_J * db, floor_usd)

    def settled(i) -> bool:
        """R-60 scope: rule 0 settles every firm-initiated termination; rule 1 only credited juniors inside the
        clawback window and past the documented probation period."""
        if tscope == 0:
            return True
        return bool(cred[i]) and tenure[i] < claw and tenure[i] >= T_PROB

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
            kf_bind += int(kap < kfloor)             # R-82 paired reporting: the floor binds this month
            kap = max(kfloor, kap)                   # R-63 floor (applies to new hires only, see do_hire)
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
                        if tscope == 0:                  # R-60: exogenous quits to an affiliate are exempt
                            dcf[f] += separation_charge(max(1, int(ncm[i])))
                            n_settled += 1
                        else:
                            n_exempt += 1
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
                            if tscope == 0:              # R-60
                                dcf[f] += separation_charge(max(1, int(ncm[i])))
                                n_settled += 1
                            else:
                                n_exempt += 1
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
        side_to: list[tuple[int, int]] = []                  # (worker, hiring firm) side hires of this month (S8)
        if kind == "DG" and t == DG_T:                       # R-45 debit_gift placebo, no termination
            if settle == 1:
                dcf[dev_firm] += DG_N * s * w_J
            else:
                debit[grp[dev_firm]] += DG_N
            debits_added += DG_N
            dev_acts += 1
        if deviation is not None and kind in ("T", "FT", "ROT", "LAU", "APR", "XS", "RW"):
            if kind == "XS":
                term_firms = (dev_firm, aff_firm)            # R-85 both swap parties release, each hires the other's
            else:
                term_firms = (dev_firm,)
            idx_all: list[tuple[int, int]] = []
            for tf in term_firms:
                base = (status == ST_JUN) & (firm == tf)
                if kind == "LAU":
                    term = base & ~cred & (tenure >= 1) & (e + 1.0 <= E_CRED_FRAC * T_JM)
                elif kind in ("XS", "RW"):                   # R-85 exempt releases: probation-month credited juniors
                    term = base & ((cred & (tenure == T_PROB - 1))          # and launder-eligible uncredited ones
                                   | (~cred & (tenure >= 1) & (e + 1.0 <= E_CRED_FRAC * T_JM)))
                else:
                    term = base & cred
                    if trig == "PC":
                        term &= (paid_last == t - 1) & ((tenure + 1 >= T_CR) | (life >= Lcap))
                    elif trig == "PP":
                        term &= (tenure >= claw) & (e >= T_JM - PP_MARGIN) & (e < T_JM)
                    elif trig == "PR":                         # R-60 last month of the documented probation period
                        term &= tenure == T_PROB - 1
                    else:
                        term &= tenure == int(trig)
                idx_all += [(int(i), tf) for i in np.nonzero(term)[0]]
            idx = np.array([i for i, _ in idx_all], dtype=np.int64)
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
                        dcf[dev_firm] += separation_charge(db)   # R-60: a firm-initiated move inside the pair
                        n_settled += 1                           # is a termination plus same-pair rehire, so
                        n_settled_dev += 1                       # it is settled whatever the scope rule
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
                    dev_acts += 1
                idx_all = []
                idx = np.zeros(0, dtype=np.int64)
            for i, tf in idx_all:
                if cred[i] and not vested(i):
                    claw_f[tf] += cred_recv[i]
                    n_clawbacks += 1
                db = 1 if vest == 0 else max(1, int(ncm[i]))
                if settle == 1 and settled(i):               # R-45 cash settlement; R-60 scope
                    ch = separation_charge(db)
                    dcf[tf] += ch
                    n_settled += 1
                    n_settled_dev += 1
                elif settle == 1:                            # R-60 exempt from cash: a credit debit instead,
                    debit[grp[tf]] += db                     # settled later on a pair rehire (R-85: or on any
                    n_exempt += 1                            # credited hire inside the rehire window)
                    n_exempt_dev += 1
                    ex_firm[i], ex_t[i], ex_db[i] = tf, t, db
                else:
                    debit[grp[tf]] += db
                debits_added += db
                if cred[i]:
                    cred_lost += 1
                last_emp[i] = tf
                last_sep[i] = t
                status[i] = ST_POOL
                spell[i] = 0
                firm[i] = -1
                reset_spell(i)
                dev_acts += 1
                if kind == "RW":
                    rw_t[i] = t
            NT_t = int(idx.size)
            terminations += NT_t
            if kind in ("ROT", "LAU"):
                side_to = [(i, aff_firm) for i, _ in idx_all]
            elif kind == "XS":                               # each party hires the other's released juniors
                side_to = [(i, aff_firm if tf == dev_firm else dev_firm) for i, tf in idx_all]
        if kind == "RW":                                     # R-85: the affiliate rehires once the window has passed
            back = np.nonzero((status == ST_POOL) & (rw_t >= 0) & (t - rw_t >= rwin))[0]
            side_to += [(int(i), aff_firm) for i in back]
            rw_t[back] = -999
        # S3b R-57 intra-pair compliant reallocation (zero charge), R-89 (iter_006): no receiver shortfall test (S3b
        # moves never count as in-bandwidth pool hires, so they cannot meet a train-or-pay target), and the move is
        # surplus-monotonic: an over-bandwidth sender always moves up to its excess (credit-ended juniors first, then
        # other eligible juniors, by experience descending) into the partner's spare seats; an in-bandwidth credit-ended
        # junior moves only if its monthly net surplus is strictly higher at the partner,
        #   sur_h(i) = w_J*m_AI_h*(1 + AB_OUT*ab_i)*phi(e_i) - c_rev_h  (output at h minus h's senior review cost).
        if ipr == 1:
            Sf_r = counts(ST_SEN)
            Jf_r = counts(ST_JUN)
            bw_r = np.floor(span_eff * Sf_r).astype(np.int64)
            jun = status == ST_JUN
            paying = jun & cred & (tenure + 1 < T_CR) & (life < Lcap)   # paid in this month's S10
            ended = jun & cred & ~paying
            elig = jun & ~paying & ~moved & ~realloc
            if ifb == 1:                                    # R-80 forfeit-month hires are barred for 12 months
                elig &= (t - ff_t) >= 12
            Xo = w_J * (1.0 + AB_OUT * ab) * (PHI0 + (phi1 - PHI0) * np.minimum(e / T_JM, 1.0))
            for pr_ in range(N_F // 2):
                for f, g in ((int(rank_order[2 * pr_]), int(rank_order[2 * pr_ + 1])),
                             (int(rank_order[2 * pr_ + 1]), int(rank_order[2 * pr_]))):
                    room_g = int(bw_r[g] - Jf_r[g])
                    if room_g <= 0:
                        continue
                    over_f = max(0, int(Jf_r[f] - bw_r[f]))
                    cand_e = np.nonzero(elig & ended & (firm == f))[0]
                    cand_e = list(cand_e[np.lexsort((cand_e, -e[cand_e]))])
                    order_ = []
                    if over_f > 0:
                        cand_o = np.nonzero(elig & ~ended & (firm == f))[0]
                        cand_o = list(cand_o[np.lexsort((cand_o, -e[cand_o]))])
                        order_ = (cand_e + cand_o)[:over_f]
                    taken = set(order_)
                    order_ += [i for i in cand_e if i not in taken
                               and Xo[i] * m_AI[g] - c_rev[g] > Xo[i] * m_AI[f] - c_rev[f]]
                    for i in order_:
                        if room_g <= 0:
                            break
                        i = int(i)
                        firm[i] = g
                        if ipc == 0:
                            reset_spell(i)         # iter_005: a new spell at the partner; no clawback, charge or fee
                        # R-79 spell carryover: tenure, ncm, cred, cred_recv, tc, s_i, k_i move with the junior, so
                        # the receiver inherits the full clawback, settlement and poach-fee liability of the spell
                        moved[i] = True
                        realloc[i] = True
                        elig[i] = False
                        Jf_r[f] -= 1
                        Jf_r[g] += 1
                        room_g -= 1
                        realloc_moves += 1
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
        X_ind = max(Dt, dfl) if dindex == 1 else 1.0        # R-83 partial demand indexation X = max(Delta_t, floor)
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
        dbt = debit[grp].astype(float)     # R-45: settled terminations carry no debit; R-60 exempt ones do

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
        # R-47/R-73 target flow: the demand-indexed replacement flow WITHOUT the A_f,t cap (iter_006)
        b_hist[t] = theta * (Mf + Sf) * (h_sep + 1.0 / T_JM) * Dt
        tgt_hist[t] = np.minimum(A_, tsh * b_hist[t])     # R-73 (owner fix): monthly target min(A_f,t, tsh * b*_f,t)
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
        if t >= ONSET_STRIKE:                       # R-48 coalition strike (R-66 intensity) and R-46 post_zero
            Vf[strikers] = np.floor((1.0 - strike_int) * Vf[strikers] + 1e-9).astype(Vf.dtype)
            if pz_dev or tok_dev:
                vb5 = int(Vf[dev_firm])
                if pz_dev:
                    Vf[dev_firm] = 0
                elif trig == 1:                         # R-74 token posting: min(V_B5, 1)
                    Vf[dev_firm] = min(vb5, 1)
                else:                                   # R-74 posting-scale variants 0.25 and 0.5 x V_B5
                    Vf[dev_firm] = int(math.floor(trig / 100.0 * vb5 + 1e-9))
                wh_acts += int(Vf[dev_firm] < vb5)
        if flood_dev:
            fk = int(math.floor(K_[dev_firm] + B_[dev_firm] + 1e-9))
            if not flood_ob or fk > A_[dev_firm]:   # R-75 FLOB/FT post above V_B5 only when floor(K + B) > A_f,t
                fl_acts += int(fk > Vf[dev_firm])
                Vf[dev_firm] = max(int(Vf[dev_firm]), fk, 0)
        for g_ in np.nonzero(flooders)[0]:          # R-67/R-81 coalition flood (FLOB rule gated, raw FL reported)
            fk = int(math.floor(K_[g_] + B_[g_] + 1e-9))
            if flood_rule == "raw" or fk > A_[g_]:
                Vf[g_] = max(int(Vf[g_]), fk, 0)
        Vf = Vf.astype(np.int64)
        # R-55 posting above the remaining review bandwidth forfeits every credit for the month's hires
        forfeit = (Vf > A_) if pfr == 1 else np.zeros(N_F, dtype=bool)
        forfeit_months += int(forfeit.sum())
        if dev_firm >= 0:
            forfeit_dev += int(forfeit[dev_firm])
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
            if forfeit[f]:
                return False, 0.0, "E10"                 # R-55
            if debit[grp[f]] > 0:                    # settle 0 debits and R-60 exempt-termination debits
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
            nonlocal hires, credited_hires, quota_overbw, quota_overbw_weight, forfeit_hires
            nonlocal n_settled, n_settled_dev, n_launder, n_settle_cred
            forfeit_hires += int(forfeit[f])
            if forfeit[f]:
                ff_t[i] = t                          # R-80 hired in an R-55 forfeit month
            rw_t[i] = -999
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
            ef = int(ex_firm[i])
            if ef >= 0:                              # R-60 anti-laundering, R-85 rehire window
                age = t - int(ex_t[i])
                pair_ = corp[f] == corp[ef]
                if new_window:                       # R-85: settle on a pair rehire or ANY credited hire inside the
                    if age < rwin and (pair_ or cr):  # window; the marker survives other (uncredited) hires
                        dcf[ef] += separation_charge(int(ex_db[i]))
                        n_settled += 1
                        n_settled_dev += int(ef == dev_firm or (kind == "XS" and ef == aff_firm))
                        n_launder += int(pair_)
                        n_settle_cred += int(not pair_)
                        ex_firm[i] = -1
                    elif age >= rwin:
                        ex_firm[i] = -1
                else:                                # iter_005 rule: same-pair rehire within T_REHIRE, cleared at
                    if pair_ and age < T_REHIRE:      # any next hire
                        dcf[ef] += separation_charge(int(ex_db[i]))
                        n_settled += 1
                        n_settled_dev += int(ef == dev_firm or (kind == "XS" and ef == aff_firm))
                        n_launder += 1
                    ex_firm[i] = -1
            le = int(last_emp[i])
            if cr and le >= 0 and grp[le] == grp[f] and t - last_sep[i] < T_REHIRE:
                viol.append(f"t{t}: same-group rehire credited (credits)")
            if cr:
                cred[i] = True
                s_i[i] = share
                k_i[i] = kap                         # R-63 grandfathered scale of the hire month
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

        if side_to:
            hf = sorted({h for _, h in side_to})
            room_h = {h: max(0, int(bw[h] - Jrun[h])) for h in hf}
            for i, h in sorted(side_to):
                if room_h[h] <= 0:
                    continue
                if status[i] != ST_POOL:
                    continue
                side_hires += 1
                side_credited += int(do_hire(i, h))
                room_h[h] -= 1
                cap_used[h] += 1
                if kind == "XS":
                    xs_moves += 1
                elif kind == "RW":
                    rw_moves += 1
            for h in hf:
                Vf[h] = max(0, int(Vf[h] - cap_used[h]))
        pool = np.nonzero(status == ST_POOL)[0]
        P = pool.size
        n_markets += 1
        mk_h = np.zeros(N_F, dtype=np.int64)        # R-58 market hires by firm this month
        V_mk = Vf.copy()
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
                    mk_h[f] += 1
        # R-58 waiver: no eligible seeker in the pool at the market's open, or the firm's postings went unfilled
        unfilled = (V_mk > 0) & (mk_h < V_mk)
        if wmp == 1:                                 # R-72: the unfilled-posting branch needs V >= ceil(b*_f,t)
            unfilled &= V_mk >= np.minimum(A_, np.ceil(tsh * b_hist[t] - 1e-9))   # owner fix: tsh inside ceil
        waived[t] = (int(pool_at_open.sum()) == 0) | unfilled
        Jpost = counts(ST_JUN)
        compf = (np.arange(N_F) != dev_firm) & ~flooders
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
        cr_i = np.where(paycr, s_i * w_J * k_i, 0.0)        # R-51 scale, R-63 grandfathered at the hire month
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
        sur_marg[:] = 0.0
        if top_on and t >= W_TOP - 1:                               # R-47 train-or-pay surcharge
            H12 = inbw_h[t - W_TOP + 1:t + 1].sum(axis=0)
            wv = waived[t - W_TOP + 1:t + 1] if waiv == 1 else np.zeros((W_TOP, N_F), dtype=bool)
            T12 = (tgt_hist[t - W_TOP + 1:t + 1] * ~wv).sum(axis=0)        # R-58 waived months carry no target
            waived_fm += int(wv[-1].sum())
            sur_u = topm * w_J * np.maximum(0.0, T12 - H12) / W_TOP
            if bxr == 1:                                                      # R-71: the cap never trims the
                room = np.full(N_F, np.inf)                                   # non-compliance surcharge
            else:
                room = np.maximum(0.0, bcap * base_f - levy_f)                # R-59 burden cap
            sur_f = np.minimum(sur_u, room)
            sur_capped += int((sur_u > room + 1e-9).sum())
            sur_marg[:] = np.where((sur_u > 0) & (sur_u < room), topm * w_J / W_TOP, 0.0)   # R-62 belief
        if np.any(base_f > 0):
            bf = (levy_f + sur_f)[base_f > 0] / base_f[base_f > 0]
            burden_max = max(burden_max, float(bf.max()))
            levy_share_max = max(levy_share_max, float((levy_f[base_f > 0] / base_f[base_f > 0]).max()))
        # R-54 Pigouvian over-bandwidth junior-month charge. R-80: priced on the POST-hire lambda (J after S9),
        # so a month's over-bandwidth hires are charged in their hire month; iter_005 used the S4 (pre-hire) lambda.
        if ifb == 1:
            lam_c = np.where(Jf == 0, 1.0, np.minimum(1.0, span_eff * Sf / np.maximum(Jf, 1)))
        else:
            lam_c = lam
        obcf = DIL_MULT * SC * Jf * (1.0 - lam_c) if obc == 1 else np.zeros(N_F)
        obc_t = float(obcf.sum())
        obc_tot += obc_t
        if dev_firm >= 0:
            obc_dev += float(obcf[dev_firm])
        if obc == 1:
            obc_viol = max(obc_viol, abs(obc_t - DIL_MULT * SC * float((Jf * (1.0 - lam_c)).sum())))
        levy_t = float(levy_f.sum())
        base_disc += bt * float(base_f.sum())
        rev_t = levy_t + float(sur_f.sum())
        claw_t = float(claw_f.sum())
        pf_t = float(PF_paid.sum())
        of_t = float(OF_paid.sum())
        dc_t = float(dcf.sum())
        if abs(of_t - float(OF_recv.sum()) - OF_fund[0]) > 1e-6 * max(1.0, of_t):
            viol.append(f"t{t}: origin fees do not net to zero (clawback)")
        out_t = credits_t + tuition_t - claw_t - pf_t - dc_t - OF_fund[0] - obc_t
        rev_hist[t] = rev_t
        gout_hist[t] = credits_t + tuition_t
        cash += rev_t - out_t
        dc_tot += dc_t
        sur_tot += float(sur_f.sum())
        sur_ff += sur_f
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
        Pi += bt * (firmJ_f + credits_f - rev_f + mspart - levy_f - claw_f - PF_paid - OF_paid + OF_recv - dcf - sur_f
                    - obcf)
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
    # R-84 contingent deficit facility: only in a declared severe macro-demand collapse state (Delta_t < 0.5 in some
    # month: the vendor_replacement_stress arms). The drawn amount (the deficit up to the allowance) is repaid at the
    # horizon from general revenue and charged in J at (1 + lambda_MCPF); the rest of any deficit keeps the
    # lambda_MCPF charge. Outside a declared collapse no borrowing exists and J is the iter_005 J.
    collapse = min(delta_t(t_) for t_ in range(T_STEPS)) < COLLAPSE_DELTA
    fac_draw = min(pol.fac * 1e6, deficit) if (collapse and pol.fac > 0) else 0.0
    J_tot = (J_raw - LAMBDA_MCPF * deficit - 1.0 * fac_draw
             + BETA ** 60 * TV)                                        # dilution multiplier 1.0 (iter_003 J)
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
        obc_charge=1e-6 * obc_tot, obc_dev=1e-6 * obc_dev, obc_identity=obc_viol <= 1e-6, realloc_moves=realloc_moves,
        forfeit_months=forfeit_months, forfeit_dev=forfeit_dev, forfeit_hires=forfeit_hires, waived_fm=waived_fm,
        sur_capped=sur_capped, burden_max=burden_max, n_exempt=n_exempt, n_launder=n_launder, null_firm=null_firm, null_aff=null_aff,
        apr_intra=apr_intra, base_disc=base_disc, floor_firm=int(rank_order[(int(rank_of[dev_firm]) + 10) % N_F]) if dev_firm >= 0 else 0,
        kappa_min=kappa_min, kappa_months=kappa_months, cash=1e-6 * cash,
        sur_f=(1e-6 * sur_ff).tolist(), waived_f=waived.sum(axis=0).tolist(), inbw_f=inbw_h.sum(axis=0).tolist(),
        tgt_f=tgt_hist.sum(axis=0).tolist(), dev_acts=dev_acts, fl_acts=fl_acts, wh_acts=wh_acts, kf_bind=kf_bind, levy_share_max=levy_share_max,
        n_settle_cred=n_settle_cred, n_exempt_dev=n_exempt_dev, xs_moves=xs_moves, rw_moves=rw_moves, fac_draw=1e-6 * fac_draw,
        collapse=bool(collapse),
        excl=sorted({int(dev_firm), int(partner[dev_firm]), int(aff_firm), int(partner[aff_firm])}) if dev_firm >= 0 else [],
        raw=dict(surp=surp_disc, U=U_disc, NT=NT_disc, X=X_disc, tuition=tuition_disc, rev=rev_disc,
                 deficit=deficit, tvd=BETA ** 60 * TV, its=its, ps=ps, dil=dil_disc, fac=fac_draw),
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


# ----------------------------------------------------------------------------- B.11 churn statistics (R-56)
def pair_payoff(r: dict, c: dict, kind: str) -> tuple[float, float, float]:
    """(raw dPi of the deviant unit, placebo-differenced dPi_adj, null-placebo dPi_adj_null).

    Unit = the deviant firm, or the deviant plus its affiliate for group kinds (ROT, LAU, APR, RW), or the deviant plus
    its swap counterparty for XS. Bystanders = every firm outside the unit's corporate pairs (r["excl"]); the placebo
    subtracts their median dPi once (dPi_adj = dPi_dev - median_bystanders dPi_bys). The R-56 null placebo applies
    the identical differencing to a non-deviating same-size-tier bystander unit: the firm two size ranks away (rank + 2,
    or rank - 2 at the two smallest ranks), with its own corporate partner for group kinds."""
    df, af = r["dev_firm"], r["aff_firm"]
    m = 2 if kind in GROUP_KINDS else 1
    g = r["Pi"][df] - c["Pi"][df] + ((r["Pi"][af] - c["Pi"][af]) if m == 2 else 0.0)
    ex = set(r["excl"]) | {df, af}
    byf = [b for b in range(N_F) if b not in ex]
    by = np.array([r["Pi"][b] - c["Pi"][b] for b in byf])
    mb = float(np.median(by))
    nf, nfa = r["null_firm"], r["null_aff"]
    na = r["Pi"][nf] - c["Pi"][nf] + ((r["Pi"][nfa] - c["Pi"][nfa]) if m == 2 else 0.0)
    return g, g - mb, na - mb


def _boot_pos(x: list, rng_idx: np.ndarray) -> float:
    a = np.asarray(x, dtype=float)
    return float(np.mean(np.median(a[rng_idx], axis=1) > 0.0))


def _boot_se(x: list, fn, seed: int = 20260505) -> float:
    """R-77 bootstrap standard error of fn (median or mean) over seeds, N_BOOT draws with replacement."""
    a = np.asarray(x, dtype=float)
    if a.size < 2:
        return 0.0
    idx = np.random.default_rng(seed).integers(0, a.size, size=(N_BOOT, a.size))
    return float(np.std(fn(a[idx], axis=1)))


def trig_fired(r: dict, c: dict, kind: str) -> bool:
    """R-76: whether the deviation itself acted in this run. Trigger kinds: a termination, release or move happened;
    flood kinds: a month posted above the compliant count; PZ/TOK: a month withheld vacancies; DG: the gift was made."""
    if kind in TRIGGER_KINDS or kind == "DG":
        return r["dev_acts"] > 0
    if kind in ("FLOB", "FL"):
        return r["fl_acts"] > 0
    if kind in PZ_KINDS:
        return r["wh_acts"] > 0
    return r["Pi"] != c["Pi"]


def cell_vectors(store: dict, base: dict, rk: int, v: tuple, sds) -> dict:
    """Per-seed vectors of one CLAIM-2 (rank, variant) cell."""
    out = {k: [] for k in ("g", "ga", "na", "pf", "tf", "dj", "dj3", "dj1", "dj13", "inc", "inc3", "inc1", "inc13")}
    kind = v[0]
    for sd in sds:
        r, c = store[(rk, v, sd)], base[sd]
        g, ga, na = pair_payoff(r, c, kind)
        out["g"].append(g)
        out["ga"].append(ga)
        out["na"].append(na)
        out["pf"].append(r["Pi"] != c["Pi"])
        out["tf"].append(trig_fired(r, c, kind))
        dj = r["J"] - c["J"]
        its_c = (ITS - ITS_CHECK) * SC * 1e-6 * (r["NT_disc"] - c["NT_disc"])
        out["dj"].append(dj)
        out["dj3"].append(dj + its_c)
        out["dj1"].append(r["J_dil1"] - c["J_dil1"])
        out["dj13"].append(r["J_dil1"] - c["J_dil1"] + its_c)
        if kind == "FT":                                 # churn increment over the same-seed FLOB flood (R-78)
            fl = store[(rk, ("FLOB", None), sd)]
            d6 = r["J"] - fl["J"]
            ic = (ITS - ITS_CHECK) * SC * 1e-6 * (r["NT_disc"] - fl["NT_disc"])
            out["inc"].append(d6)
            out["inc3"].append(d6 + ic)
            d1 = r["J_dil1"] - fl["J_dil1"]
            out["inc1"].append(d1)
            out["inc13"].append(d1 + ic)
    return out


def near_zero(vec: dict) -> bool:
    """R-77: a cell is near zero when its raw median or its placebo-differenced mean lies within RES_SE bootstrap
    standard errors of 0 (a statistic whose bootstrap distribution is degenerate, se = 0, is exact and is not
    re-run)."""
    g, ga = vec["g"], vec["ga"]
    m, se_m = med(g), _boot_se(g, np.median)
    mu, se_mu = float(np.mean(ga)), _boot_se(ga, np.mean)
    return (se_m > 0 and abs(m) <= RES_SE * se_m) or (se_mu > 0 and abs(mu) <= RES_SE * se_mu)


def claim2_stats(store: dict, base: dict, ranks: list, ss: list, vs: list, res: dict | None = None,
                 reported: list | None = None) -> dict:
    """CLAIM-2 (B.11, B.14; R-56, R-75..R-78, R-81). firm_payoff needs all three clauses over every (rank, variant) of
    V_pay (FLOB, TOK and the scope-rule-1 XS/RW included; raw FL reported only):
    (1) raw median_seed dPi <= 0; strictly < 0 where the deviation itself fires in a majority of seeds; and, R-76, the
        median over the seeds where it fired <= 0 for every cell firing in at least T_FIRE_MIN of the seeds (cells
        firing in fewer are listed as non-firing);
    (2) placebo-differenced mean_seed dPi_adj <= 0;
    (3) p90_seed of max_v dPi_adj <= p90_seed of max_v dPi_adj_null (on the base seed set ss).
    A cell listed in res is evaluated on its resolved seed set (R-77, 256 paired seeds) for (1), (2) and planner_J.
    planner_J (R-78, J at dilution multiplier 2.0): median dJ <= 0 at ITS 6 and 3 for the subsidy-claiming, churn,
    rotation and laundering deviations (T incl. PR, ROT, APR, LAU, DG, XS, RW); the churn increment J(FT) - J(FLOB)
    <= 0 at ITS 6 and 3; the pure over-bandwidth flood FLOB median dJ <= 0. PZ and TOK dJ are reported only."""
    res = res or {}
    reported = reported or []
    vec = {}
    for rk in ranks:
        for v in list(vs) + list(reported):
            vec[(rk, v)] = cell_vectors(store, base, rk, v, res.get((rk, v), ss))
    gated = [(rk, v) for rk in ranks for v in vs]
    rm = {k: med(vec[k]["g"]) for k in gated}
    tshare = {k: float(np.mean(vec[k]["tf"])) for k in gated}
    pshare = {k: float(np.mean(vec[k]["pf"])) for k in gated}
    fshare = {k: (tshare[k] if k[1][0] in TRIGGER_KINDS else pshare[k]) for k in gated}
    strict_bad = {k: rm[k] for k in gated if fshare[k] > 0.5 and rm[k] >= 0.0}
    weak_bad = {k: rm[k] for k in gated if rm[k] > 0.0}
    firing_med = {k: med([g for g, f in zip(vec[k]["g"], vec[k]["tf"]) if f]) for k in gated if any(vec[k]["tf"])}
    firing_bad = {k: firing_med[k] for k in firing_med if tshare[k] >= T_FIRE_MIN and firing_med[k] > 0.0}
    nonfiring = sorted((k for k in gated if k[1][0] in TRIGGER_KINDS and tshare[k] < T_FIRE_MIN),
                       key=lambda z: (z[0], z[1][0], str(z[1][1])))
    mean_adj = {k: float(np.mean(vec[k]["ga"])) for k in gated}
    p90_adj = {k: q(vec[k]["ga"], 0.9) for k in gated}
    rng_idx = np.random.default_rng(20260505).integers(0, len(ss), size=(N_BOOT, len(ss)))
    pboot = {k: _boot_pos(vec[k]["g"], np.random.default_rng(20260505).integers(
        0, len(vec[k]["g"]), size=(N_BOOT, len(vec[k]["g"])))) for k in gated}
    # clause 3 on the base seed set
    mx_r, nmx_r, arg_r = {}, {}, {}
    for rk in ranks:
        mx, nmx, am = [], [], []
        for j, sd in enumerate(ss):
            best, bv, nbest = -1e18, None, -1e18
            for v in vs:
                r = store[(rk, v, sd)]
                _, ga, na = pair_payoff(r, base[sd], v[0])
                if ga > best:
                    best, bv = ga, v
                nbest = max(nbest, na)
            mx.append(best)
            nmx.append(nbest)
            am.append(bv)
        mx_r[rk], nmx_r[rk] = mx, nmx
        k90 = int(math.ceil(0.9 * (len(mx) - 1)))
        arg_r[rk] = am[int(np.argsort(np.asarray(mx), kind="stable")[k90])]
    p90mx = {rk: q(mx_r[rk], 0.9) for rk in ranks}
    p90null = {rk: q(nmx_r[rk], 0.9) for rk in ranks}
    margin3 = {rk: p90mx[rk] - p90null[rk] for rk in ranks}
    # planner_J
    pj = [k for k in gated if k[1][0] in PJ_KINDS]
    ft = [k for k in gated if k[1][0] == "FT"]
    fo = [k for k in gated if k[1][0] == "FLOB"]
    pzk = [k for k in gated if k[1][0] in PZ_KINDS]
    dJ6 = {k: med(vec[k]["dj"]) for k in pj}
    dJ3 = {k: med(vec[k]["dj3"]) for k in pj}
    dJ1 = {k: med(vec[k]["dj1"]) for k in pj}
    dJ1_3 = {k: med(vec[k]["dj13"]) for k in pj}
    incr6 = {k: med(vec[k]["inc"]) for k in ft}
    incr3 = {k: med(vec[k]["inc3"]) for k in ft}
    incr1 = {k: med(vec[k]["inc1"]) for k in ft}
    incr1_3 = {k: med(vec[k]["inc13"]) for k in ft}
    flJ = {k: med(vec[k]["dj"]) for k in fo}
    flJ1 = {k: med(vec[k]["dj1"]) for k in fo}
    pzJ = {k: med(vec[k]["dj"]) for k in pzk}
    rep = {}
    for rk in ranks:
        for v in reported:
            x = vec[(rk, v)]
            rep.setdefault(v, []).append((rk, med(x["g"]), float(np.mean(x["ga"])), q(x["ga"], 0.9), med(x["dj"]),
                                          float(np.mean(x["tf"]))))

    def mx_(d, default=0.0):
        return max(d.values()) if d else default

    def am_(d):
        return max(d, key=d.get) if d else None

    out = dict(
        raw_max=mx_(rm), raw_arg=am_(rm),
        raw_pos=sorted(((v, k) for k, v in weak_bad.items()), reverse=True, key=lambda z: z[0]),
        strict_bad=strict_bad, fire_share=fshare, trig_share=tshare, firing_bad=firing_bad, nonfiring=nonfiring,
        firing_med_max=mx_(firing_med), firing_med_arg=am_(firing_med),
        pboot_max=mx_(pboot), pboot_arg=am_(pboot),
        raw_by_var={v: max(rm[(rk, v)] for rk in ranks) for v in vs},
        mean_max=mx_(mean_adj), mean_arg=am_(mean_adj),
        mean_by_var={v: max(mean_adj[(rk, v)] for rk in ranks) for v in vs},
        p90_by_var={v: max(p90_adj[(rk, v)] for rk in ranks) for v in vs},
        p90_adj_max=mx_(p90_adj), p90_adj_arg=am_(p90_adj),
        p90mx=p90mx, p90null=p90null, margin3=margin3, margin3_max=max(margin3.values()),
        margin3_arg=max(margin3, key=margin3.get), arg_p90=arg_r,
        p90=max(p90mx.values()), floor=max(p90null.values()),
        dJ6=mx_(dJ6), dJ3=mx_(dJ3), dJ1=mx_(dJ1), dJ1_3=mx_(dJ1_3), dJ6_arg=am_(dJ6),
        incr6=mx_(incr6), incr3=mx_(incr3), incr1=mx_(incr1), incr1_3=mx_(incr1_3), incr6_arg=am_(incr6),
        flJ=mx_(flJ), flJ1=mx_(flJ1), flJ_arg=am_(flJ),
        pzJ=mx_(pzJ), pzJ_arg=am_(pzJ), pzJ_by_var={v: max(pzJ[(rk, v)] for rk in ranks) for v in vs
                                                     if v[0] in PZ_KINDS},
        fl_pi_med=max(rm[k] for k in fo) if fo else 0.0,
        fl_pi_mean=max(float(np.mean(vec[k]["g"])) for k in fo) if fo else 0.0,
        fl_pi_p90=max(q(vec[k]["g"], 0.9) for k in fo) if fo else 0.0,
        reported=rep, n_var=len(vs), n_pairs=len(gated), n_resolved=len(res),
        n_resolved_seeds=max((len(x) for x in res.values()), default=len(ss)),
        vec=vec, rng_idx_n=len(rng_idx),
    )
    out["clause1_pass"] = out["raw_max"] <= 0 and not strict_bad and not firing_bad
    out["clause2_pass"] = out["mean_max"] <= 0
    out["clause3_pass"] = out["margin3_max"] <= 0
    out["firm_payoff_pass"] = out["clause1_pass"] and out["clause2_pass"] and out["clause3_pass"]
    out["planner_J_pass"] = out["dJ6"] <= 0 and out["dJ3"] <= 0 and out["incr6"] <= 0 and out["incr3"] <= 0 \
        and out["flJ"] <= 0
    out["pass"] = out["firm_payoff_pass"] and out["planner_J_pass"]
    out["violation"] = (max(0.0, out["raw_max"]) + max(0.0, out["mean_max"]) + max(0.0, out["margin3_max"])
                        + max(0.0, out["dJ6"]) + max(0.0, out["dJ3"]) + max(0.0, out["incr6"])
                        + max(0.0, out["incr3"]) + max(0.0, out["flJ"]) + sum(firing_bad.values())
                        + (1e-6 if strict_bad else 0.0))
    return out


# ----------------------------------------------------------------------------- main sweep
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--pilot", action="store_true",
                    help="16-seed pilot (seeds 0..15 everywhere, no near-zero re-runs); writes nothing")
    ap.add_argument("--force-full", action="store_true",
                    help="run the comparison/stress sweep even if x_rec fails the 64-seed CLAIM-2/CLAIM-3 check")
    args = ap.parse_args(argv)
    t0 = time.time()
    quick, pilot_mode = args.quick, args.pilot
    if quick:
        seeds, bis, sel = list(range(6)), list(range(4)), list(range(6))
        sseeds, sranks, claim_ranks, sres, cres = list(range(3)), [0, 9, 19], [0, 9, 19], 6, 8
        dseeds, dranks = list(range(3)), [0, 19]
    elif pilot_mode:
        seeds, bis, sel = list(PILOT), list(PILOT), list(PILOT)
        sseeds, sranks, claim_ranks, sres, cres = list(PILOT), SCREEN_RANKS, list(range(N_F)), 16, 16   # no R-77 re-runs
        dseeds, dranks = list(PILOT), [0, 4, 9, 14, 19]
    else:
        seeds, bis, sel = SEEDS, PILOT, SEL
        sseeds, sranks, claim_ranks, sres, cres = SCREEN_SEEDS, SCREEN_RANKS, list(range(N_F)), 32, RES_SEEDS
        dseeds, dranks = list(range(16)), [0, 4, 9, 14, 19]
    R = Runner(args.workers)
    A: list[str] = []
    inv: dict[str, bool] = {}
    pols = policy_set()
    SQ, VO = pols[0], pols[1]
    lab_n = f"{len(seeds)} seeds" + (" (16-SEED PILOT)" if pilot_mode else "")
    res_used: set[int] = set(seeds)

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
    proj_single = bench * RUN_BOUND / 60.0
    A.append(f"[RUN BUDGET] benchmark {nb_runs} central runs of {REF_POL.pid} on one CPU: {bench:.3f} s per run; "
             f"projected {proj_single:.1f} min single-CPU ({proj_single / args.workers:.1f} min on {args.workers} "
             f"workers) for the {RUN_BOUND:,}-run bound (guard 130 min single-CPU).")
    if proj_single > 130.0 and not quick:
        print("\n".join(A))
        print("[STOP] projected single-CPU time exceeds the 130 minute guard")
        return 1

    # ---- B.10 six-arm stress-solvent tau* (R-87) with levy headroom 0.9 and the R-84 vendor-stress facility
    tau_star = {SQ.pid: 0.0}
    tau_feas = {SQ.pid: 1}
    conv = []
    bis_res: list = []
    Fcache: dict[str, dict] = {}
    F_ARMS = (("central_erosion", "central", {"erosion": True, "s_pt": 0.0}),
              ("adversarial_stress", "adversarial_stress", {}),
              ("ai_capability_jump", "ai_capability_jump", {}),
              ("vendor_replacement_stress", "vendor_replacement_stress", {}),
              ("demand_tail_t36_erosion", "demand_tail_t36", {"erosion": True}),
              ("ai_capability_jump_early_erosion", "ai_capability_jump_early", {"erosion": True}))
    COLLAPSE_ARMS = ("vendor_replacement_stress",)        # R-84 declared collapse arm (Delta_t < 0.5 every month)
    TAU_CAP = TAU_HEADROOM * TAU_HI

    def allow(p, lab):
        """R-84: the allowance (MUSD) by which the arm's p10 fund balance may be negative: the policy's facility in a
        declared collapse arm, 0 elsewhere (zero borrowing)."""
        return p.fac if lab in COLLAPSE_ARMS else 0.0

    def make_F(p):
        cache = Fcache.setdefault(p.pid, {})

        def F(tau):
            if tau not in cache:
                jobs = [(sd, p, tau, sc, kw) for _, sc, kw in F_ARMS for sd in bis]
                res = R.map(jobs)
                bis_res.extend(r for _, r in res)
                vals = [q([r["fund_balance"] for j, r in res if j[3] == sc and j[4] == kw], 0.1) for _, sc, kw in F_ARMS]
                cache[tau] = (min(v + allow(p, lab) for (lab, _, _), v in zip(F_ARMS, vals)), *vals)
            return cache[tau][0]
        return F

    def tau_line(p, x):
        v = Fcache[p.pid][x][1:]
        arms6 = {lab: val for (lab, _, _), val in zip(F_ARMS, v)}
        slack = {lab: val + allow(p, lab) for lab, val in arms6.items()}
        return (", ".join(f"{k} p10 {val:.4f}" for k, val in arms6.items())
                + f" (vendor facility allowance {p.fac:.1f}); binding arm {min(slack, key=slack.get)}")

    for p in pols[1:]:
        F = make_F(p)
        if F(TAU_LO) >= 0:
            tau_star[p.pid], tau_feas[p.pid] = 0.0, 1
            A.append(f"[TAU {p.pid}] tau* = 0 (six-arm p10 fund balances solvent without a levy; F(0) = "
                     f"{F(TAU_LO):.4f} MUSD).")
        elif F(TAU_HI) < 0:
            tau_star[p.pid], tau_feas[p.pid] = TAU_HI, 0
            A.append(f"[TAU-INFEASIBLE {p.pid}] F(0.03) = {F(TAU_HI):.4f} MUSD < 0 ({tau_line(p, TAU_HI)}; pilot seeds).")
        else:
            r = bisect(F, TAU_LO, TAU_HI, target=0.0, tol=1e-3, max_iter=60, split=0.5)
            tau_star[p.pid] = r.high
            tau_feas[p.pid] = int(r.high <= TAU_CAP + 1e-12)
            conv.append(r.iterations)
            A.append(f"[TAU {p.pid}] tau* = {r.high:.6f} (interior-midpoint bisection, r.x = {r.x:.6f}, {r.iterations} "
                     f"iterations); F(tau*) = {F(r.high):.4f} MUSD ({tau_line(p, r.high)}); levy headroom "
                     f"{'OK' if tau_feas[p.pid] else 'FAIL'} (tau* {'<=' if tau_feas[p.pid] else '>'} 0.9 x 0.03 = "
                     f"{TAU_CAP:.3f}).")

    # ---- central, s_pt 0 (headline) and s_pt 0.5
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

    # ---- Feas_pre: full-seed p10 >= -allowance in all six stress arms and tau* within the headroom (R-84, R-87)
    STRESS: dict[str, dict[str, dict[int, dict]]] = {}

    def stress_runs(p):
        if p.pid not in STRESS:
            STRESS[p.pid] = {}
            for lab, sc, kw in F_ARMS:
                STRESS[p.pid][lab] = {sd: r for (sd, _, _, _, _), r in
                                      R.map([(sd, p, tau_star[p.pid], sc, kw) for sd in seeds])}
        return STRESS[p.pid]

    def stress_p10(p):
        return {lab: q([r["fund_balance"] for r in st.values()], 0.1) for lab, st in stress_runs(p).items()}

    def stress_ok(p, sp):
        return all(v + allow(p, lab) >= 0 for lab, v in sp.items())

    pre_ok = [p for p in pols if p.s > 0 and tau_feas[p.pid] and p10_fund[p.pid] >= 0
              and sel_v[p.pid]["pipeline_ratio_t60"] >= 1.0 and sel_v[p.pid]["additionality_ratio"] >= 0.5
              and front_sel[p.pid]]
    sp10 = {p.pid: stress_p10(p) for p in pre_ok}
    feas_pre = [p for p in pre_ok if stress_ok(p, sp10[p.pid])]
    feas_pre.sort(key=lambda p: (-sel_v[p.pid]["J_welfare_musd"], -p.bxr, -p.wmp, -p.ipc, -p.ifb, p.topm > 6,
                                 -p.obc, -p.pfr, -p.ipr, -p.tscope, -p.waiv, p.cap, p.pid))
    dedup, seen_vec, dup_of = [], {}, {}
    for p in feas_pre:
        vec = tuple(round(C[p.pid][sd]["J"], 9) for sd in seeds) + tuple(C[p.pid][sd]["hires"] for sd in seeds)
        if vec in seen_vec:
            dup_of[p.pid] = seen_vec[vec]
            continue
        seen_vec[vec] = p.pid
        dedup.append(p)

    # ---- churn evaluation (B.11; R-75..R-78) with R-77 near-zero resolution
    def churn(p: Policy, ranks, ss, res_to):
        tv = tau_star[p.pid]
        base = {sd: r for (sd, _, _, _, _), r in R.map([(sd, p, tv, "central", {"s_pt": 0.5}) for sd in ss])}
        vs = variants(p)
        allv = vs + REPORTED
        jobs = [(sd, p, tv, "central", {"s_pt": 0.5, "deviation": (rk,) + v}) for rk in ranks for v in allv for sd in ss]
        store = {}
        for (sd, _, _, _, kw), r in R.map(jobs):
            rk, kind, trig = kw["deviation"]
            store[(rk, (kind, trig), sd)] = r
        cells = [(rk, v) for rk in ranks for v in vs if near_zero(cell_vectors(store, base, rk, v, ss))]
        extra = [sd for sd in range(res_to) if sd not in set(ss)]
        res = {}
        if cells and extra:
            for (sd, _, _, _, _), r in R.map([(sd, p, tv, "central", {"s_pt": 0.5}) for sd in extra]):
                base[sd] = r
            need = set(cells) | {(rk, ("FLOB", None)) for rk, v in cells if v[0] == "FT"}
            jobs2 = [(sd, p, tv, "central", {"s_pt": 0.5, "deviation": (rk,) + v}) for rk, v in sorted(
                need, key=lambda z: (z[0], str(z[1]))) for sd in extra]
            for (sd, _, _, _, kw), r in R.map(jobs2):
                rk, kind, trig = kw["deviation"]
                store[(rk, (kind, trig), sd)] = r
            res = {k: list(ss) + extra for k in cells}
            res_used.update(extra)
        out = claim2_stats(store, base, ranks, ss, vs, res, REPORTED)
        blocks = markets = 0
        vio: list = []
        diag: dict = {}
        for (rk, v, sd), r in store.items():
            blocks += r["n_block"]
            markets += r["n_markets"]
            vio += r["viol"]
            d = diag.setdefault(v, dict(term=0, claw=0, settled=0, exempt=0, launder=0, scred=0, apr=0, side_cred=0,
                                        dc=0.0, forfeit=0, obc=0.0, acts=0, runs=0, xs=0, rw=0))
            d["term"] += r["terminations"]
            d["claw"] += r["n_clawbacks"]
            d["settled"] += r["n_settled_dev"]
            d["exempt"] += r["n_exempt_dev"]
            d["launder"] += r["n_launder"]
            d["scred"] += r["n_settle_cred"]
            d["apr"] += r["apr_moves"]
            d["side_cred"] += r["side_credited"]
            d["dc"] += r["settle_charge"] - base[sd]["settle_charge"]
            d["forfeit"] += r["forfeit_dev"]
            d["obc"] += r["obc_dev"]
            d["acts"] += int(trig_fired(r, base[sd], v[0]))
            d["runs"] += 1
            d["xs"] += r["xs_moves"]
            d["rw"] += r["rw_moves"]
        blocks += sum(c["n_block"] for c in base.values())
        markets += sum(c["n_markets"] for c in base.values())
        out.update(blocks=blocks, markets=markets, viol=vio, diag=diag, theta=theta_c(p), theta_rot=theta_rot(p),
                   store=store, base=base, cells=cells if res else [], res_to=res_to if res else len(ss))
        return out

    # ---- R-81 gated flood coalition (FLOB rule, the five smallest firms from t = 0) and the raw FL coalition
    n_fc = int(round(FLOOD_COAL * N_F))

    def flood_gate(p, ss, res_to):
        tv = tau_star[p.pid]

        def stats(sds):
            b = {sd: r for (sd, _, _, _, _), r in R.map([(sd, p, tv, "central", {"s_pt": 0.5}) for sd in sds])}
            fc = {sd: r for (sd, _, _, _, _), r in R.map([(sd, p, tv, "central", {"s_pt": 0.5, "flood_coal": n_fc})
                                                          for sd in sds])}
            fr = {sd: r for (sd, _, _, _, _), r in R.map([(sd, p, tv, "central", {"s_pt": 0.5, "flood_coal": n_fc,
                                                                                    "flood_rule": "raw"})
                                                          for sd in sds])}
            per = {k: [fc[sd]["Pi"][int(ctx_for(sd).rank_order[N_F - 1 - k])]
                       - b[sd]["Pi"][int(ctx_for(sd).rank_order[N_F - 1 - k])] for sd in sds] for k in range(n_fc)}
            agg = [sum(fc[sd]["Pi"][int(f)] - b[sd]["Pi"][int(f)] for f in ctx_for(sd).rank_order[N_F - n_fc:])
                   for sd in sds]
            per_r = {k: [fr[sd]["Pi"][int(ctx_for(sd).rank_order[N_F - 1 - k])]
                         - b[sd]["Pi"][int(ctx_for(sd).rank_order[N_F - 1 - k])] for sd in sds] for k in range(n_fc)}
            agg_r = [sum(fr[sd]["Pi"][int(f)] - b[sd]["Pi"][int(f)] for f in ctx_for(sd).rank_order[N_F - n_fc:])
                     for sd in sds]
            dJ = [fc[sd]["J"] - b[sd]["J"] for sd in sds]
            dJr = [fr[sd]["J"] - b[sd]["J"] for sd in sds]
            return per, agg, per_r, agg_r, dJ, dJr, list(fc.values()) + list(fr.values()) + list(b.values())

        per, agg, per_r, agg_r, dJ, dJr, runs_ = stats(ss)
        nz = any(_boot_se(x, np.median) > 0 and abs(med(x)) <= RES_SE * _boot_se(x, np.median)
                 for x in list(per.values()) + [agg])
        n_used = len(ss)
        extra = [sd for sd in range(res_to) if sd not in set(ss)]
        if nz and extra:
            per, agg, per_r, agg_r, dJ, dJr, runs_ = stats(list(ss) + extra)
            n_used = len(ss) + len(extra)
            res_used.update(extra)
        per_m = {k: med(x) for k, x in per.items()}
        out = dict(agg=med(agg), per_max=max(per_m.values()), per=per_m, dJ=med(dJ), agg_raw=med(agg_r),
                   per_raw=max(med(x) for x in per_r.values()), dJ_raw=med(dJr), n=n_used, resolved=bool(nz and extra),
                   runs=runs_)
        out["pass"] = out["agg"] <= 0 and out["per_max"] <= 0
        return out

    # ---- CLAIM-3 (central s_pt 0 and 0.5, strategic_poacher, vendor arms R-84, six strike cells R-88)
    STRIKES = (("full_top10", int(round(STRIKE_SHARE * N_F)), 1.0), ("partial_top5", 5, STRIKE_INT),
               ("partial_top10", 10, STRIKE_INT))
    STRIKE_ARMS = (("central", "central", (0.0, 0.5), {}),
                   ("ai_capability_jump_early", "ai_capability_jump_early", (0.0, 0.5), {}),
                   ("vendor_replacement_stress_passthrough", "vendor_replacement_stress", (0.5,), {}))
    STR: dict = {}

    def str_runs(p, sc, spt, k_, it):
        key = (p.pid, sc, spt, k_, it)
        if key not in STR:
            kw = {"s_pt": spt}
            if k_ > 0:
                kw.update(strike=k_, strike_int=it)
            STR[key] = {sd: r for (sd, _, _, _, _), r in R.map([(sd, p, tau_of(p), sc, kw) for sd in seeds])}
        return STR[key]

    def strike_gate(p):
        res_ = {}
        ok_all = True
        for arm, sc, spts, _ in STRIKE_ARMS:
            for lab, k_, it in STRIKES:
                cells_ = []
                for spt in spts:
                    xs_, x0 = str_runs(p, sc, spt, k_, it), str_runs(p, sc, spt, 0, 1.0)
                    ss_ = str_runs(SQ, sc, spt, k_, it)
                    str_runs(SQ, sc, spt, 0, 1.0)
                    agg = [sum(xs_[sd]["Pi"][int(f)] - x0[sd]["Pi"][int(f)] for f in ctx_for(sd).rank_order[:k_])
                           for sd in seeds]
                    per = [med([xs_[sd]["Pi"][int(ctx_for(sd).rank_order[k])] - x0[sd]["Pi"][int(ctx_for(sd).rank_order[k])]
                                for sd in seeds]) for k in range(k_)]
                    share = float(np.mean([xs_[sd]["Pi"][int(f)] - x0[sd]["Pi"][int(f)] > 0
                                           for sd in seeds for f in ctx_for(sd).rank_order[:k_]]))
                    ci_s = ci90({sd: xs_[sd]["J"] - ss_[sd]["J"] for sd in seeds})
                    pipe = med([xs_[sd]["pipeline"] for sd in seeds])
                    unp = med(agg) <= 0 and max(per) <= 0
                    hold = pipe >= 1.0 and ci_s.lower > 0
                    dj = med([xs_[sd]["J"] - x0[sd]["J"] for sd in seeds])
                    cells_.append((spt, med(agg), q(agg, 0.9), max(per), share, pipe, ci_s, unp, hold, dj))
                ok = all(c[7] for c in cells_) or all(c[8] for c in cells_)
                res_[(arm, lab)] = (ok, cells_)
                ok_all &= ok
        return ok_all, res_

    def c3arm(store_x, store_s):
        ratio_ = med([store_x[s_]["pipeline"] for s_ in seeds])
        d_ = paired_differences({s_: store_x[s_]["J"] for s_ in seeds}, {s_: store_s[s_]["J"] for s_ in seeds})
        return ratio_, ci90(d_), paired_ci(d_, level=0.90, method="bootstrap", n_boot=2000, seed=0), d_

    def tau_of(p):
        """tau* of a policy in P; a diagnostic variant of x_rec runs at x_rec's tau* (B.11 diagnostics)."""
        return tau_star[p.pid] if p.pid in tau_star else tau_star[x_rec.pid]

    def arm_runs(p, sc, kw):
        return {sd: r for (sd, _, _, _, _), r in R.map([(sd, p, tau_of(p), sc, kw) for sd in seeds])}

    def c3_check(p):
        parts = {}
        parts["central s_pt 0"] = c3arm(C[p.pid], C[SQ.pid])
        parts["central s_pt 0.5"] = c3arm(C5[p.pid], C5[SQ.pid])
        parts["strategic_poacher"] = c3arm(arm_runs(p, "strategic_poacher", {}), arm_runs(SQ, "strategic_poacher", {}))
        parts["vendor_replacement_stress"] = c3arm(arm_runs(p, "vendor_replacement_stress", {}),
                                                   arm_runs(SQ, "vendor_replacement_stress", {}))
        parts["vendor_replacement_stress_passthrough"] = c3arm(
            arm_runs(p, "vendor_replacement_stress", {"s_pt": 0.5}), arm_runs(SQ, "vendor_replacement_stress", {"s_pt": 0.5}))
        sg_ok, sg = strike_gate(p)
        ok = all(v[0] >= 1.0 and v[1].lower > 0 for v in parts.values()) and sg_ok
        return ok, parts, sg_ok, sg

    def sp_check(p):
        rr, sq = arm_runs(p, "strategic_poacher", {}), arm_runs(SQ, "strategic_poacher", {})
        return med([rr[s_]["pipeline"] for s_ in seeds]), ci90({s_: rr[s_]["J"] - sq[s_]["J"] for s_ in seeds})

    screened: dict[str, dict] = {}
    x_rec = None
    for p in dedup[:N_SCREEN_MAX]:
        ch = churn(p, sranks, sseeds, sres)
        fg = flood_gate(p, sseeds, sres)
        c3ok, c3p, sg_ok, sg = c3_check(p)
        ch["fg"], ch["c3ok"], ch["c3p"], ch["sg_ok"] = fg, c3ok, c3p, sg_ok
        ch["screen_pass"] = ch["pass"] and fg["pass"] and c3ok
        screened[p.pid] = ch
        if ch["screen_pass"]:
            x_rec = p
            break
    blocked = False
    if x_rec is not None:
        why = "first screen-passing member of deduplicated Feas_pre in J order"
    elif screened:
        x_rec = min((p for p in dedup if p.pid in screened),
                    key=lambda p: (screened[p.pid]["violation"] + (0.0 if screened[p.pid]["fg"]["pass"] else 1.0)
                                   + (0.0 if screened[p.pid]["c3ok"] else 1.0), -sel_v[p.pid]["J_welfare_musd"], p.pid))
        why = ("recommendation_fallback_rule: no screened member passed the screen (CLAIM-2 clauses, flood coalition "
               f"and CLAIM-3); smallest screen violation ({screened[x_rec.pid]['violation']:.4f} MUSD) among the "
               f"first {len(screened)} members in J order; RELEASE BLOCKED")
        blocked = True
    else:
        cand = [p for p in pols if p.s > 0 and tau_feas[p.pid]] or [p for p in pols if p.s > 0]
        x_rec = max(cand, key=lambda p: (sel_v[p.pid]["J_welfare_musd"], p.pid))
        why = "Feas_pre empty; argmax median J over credited policies within the levy headroom; RELEASE BLOCKED"
        blocked = True
    x_J = max(pols, key=lambda p: (sel_v[p.pid]["J_welfare_musd"], p.pid))
    A.append(f"[DECISION] pre-Feas = {[p.pid for p in pre_ok]}; full-seed p10 fund (six stress arms) = "
             f"{ {k: tuple(round(x, 3) for x in v.values()) for k, v in sp10.items()} }; Feas_pre (J order) = "
             f"{[p.pid for p in feas_pre]}; duplicates removed = {dup_of}; screened (at most {N_SCREEN_MAX}, stop at "
             f"the first pass) = { {k: ('pass' if v['screen_pass'] else 'fail') for k, v in screened.items()} }; "
             f"x_rec = {x_rec.pid} ({why}); x_J = {x_J.pid}.")
    for pid, v in screened.items():
        A.append(f"[SCREEN {pid}] all {len(sranks)} ranks, seeds 0..{sseeds[-1]} ({len(v['cells'])} near-zero cells "
                 f"resolved on {v['res_to']} seeds), {v['n_var']} payoff variants: raw max median dPayoff "
                 f"{v['raw_max']:.4f} (strict-firing violations {len(v['strict_bad'])}, firing-median violations "
                 f"{len(v['firing_bad'])}), max placebo mean {v['mean_max']:.4f}, max over ranks of p90 max_v minus null "
                 f"p90 {v['margin3_max']:.4f}, planner_J max median dJ {v['dJ6']:.4f} (ITS 6) / {v['dJ3']:.4f} (ITS 3), "
                 f"churn increment {v['incr6']:.4f} / {v['incr3']:.4f}, FLOB dJ {v['flJ']:.4f} MUSD (violation "
                 f"{v['violation']:.4f}); flood coalition aggregate {v['fg']['agg']:.4f}, max per-flooder "
                 f"{v['fg']['per_max']:.4f} ({'pass' if v['fg']['pass'] else 'fail'}); CLAIM-3 pre-check "
                 f"{'pass' if v['c3ok'] else 'fail'} (strike gate {'holds' if v['sg_ok'] else 'BROKEN'}; "
                 + "; ".join(f"{k} pipeline {x[0]:.4f} CI lower {x[1].lower:.3f}" for k, x in v["c3p"].items())
                 + f") -> {'pass' if v['screen_pass'] else 'fail'}.")

    # ---- CLAIM-2 on x_rec (all ranks, all seeds, near-zero cells on RES_SEEDS) and the gated flood coalition
    claim2 = churn(x_rec, claim_ranks, seeds, cres) if x_rec.s > 0 else None
    fgx = flood_gate(x_rec, seeds, cres)
    c3ok, c3p, strike_ok, sgx = c3_check(x_rec)
    if not (quick or pilot_mode or args.force_full) and not (claim2 and claim2["pass"] and fgx["pass"] and c3ok):
        print("\n".join(A))
        print(f"[STOP] x_rec {x_rec.pid} fails the 64-seed gate check before the comparison/stress sweep: CLAIM-2 "
              f"{'pass' if claim2 and claim2['pass'] else 'FAIL'} (raw max {claim2['raw_max']:.4f}, placebo mean max "
              f"{claim2['mean_max']:.4f}, clause-3 margin {claim2['margin3_max']:.4f}, planner_J max dJ "
              f"{claim2['dJ6']:.4f}), flood coalition {'pass' if fgx['pass'] else 'FAIL'}, CLAIM-3 "
              f"{'pass' if c3ok else 'FAIL'}; nothing written ({R.n_runs} runs, {(time.time() - t0) / 60:.1f} min).")
        return 3

    # ---- R-78 displacement-neutral benchmark: PZ and TOK under SQ (no subsidy exists to cycle)
    sq_base = {sd: r for (sd, _, _, _, _), r in R.map([(sd, SQ, 0.0, "central", {"s_pt": 0.5}) for sd in seeds])}
    PZSQ: dict = {}
    for (sd, _, _, _, kw), r in R.map([(sd, SQ, 0.0, "central", {"s_pt": 0.5, "deviation": (rk,) + v})
                                      for rk in claim_ranks for v in (("PZ", None), ("TOK", 1)) for sd in seeds]):
        rk, kind, trig = kw["deviation"]
        PZSQ.setdefault((kind, trig), {}).setdefault(rk, []).append(r["J"] - sq_base[sd]["J"])

    # ---- other arms on the comparison set
    comp_set = []
    for p in (SQ, VO, x_rec, x_J):
        if p not in comp_set:
            comp_set.append(p)
    arms: dict = {}
    for sc in ARMS:
        arms[sc] = {p.pid: arm_runs(p, sc, {}) for p in comp_set}
    VPT: dict = {}
    for lab, kw in (("vendor_spt05", {"s_pt": 0.5}), ("vendor_spt05_erosion", {"s_pt": 0.5, "erosion": True})):
        VPT[lab] = {p.pid: arm_runs(p, "vendor_replacement_stress", kw) for p in (x_rec, SQ)}
    MYO = {p.pid: arm_runs(p, "central", {"fwd": 0}) for p in (x_rec, SQ)}
    HP: dict = {}                                   # R-86 posting belief hazard 0.3 in demand-bound arms
    for sc in ("vendor_replacement_stress", "demand_tail_t36", "ai_capability_jump_early"):
        HP[sc] = (arm_runs(x_rec, sc, {}), arm_runs(x_rec, sc, {"h_prob": H_PROB_STRESS}))

    # ---- diagnostics (dranks x dseeds unless stated)
    def small_churn(p, kinds):
        tv = tau_star[x_rec.pid]
        base = {sd: r for (sd, _, _, _, _), r in R.map([(sd, p, tv, "central", {"s_pt": 0.5}) for sd in dseeds])}
        out = {}
        for (sd, _, _, _, kw), r in R.map([(sd, p, tv, "central", {"s_pt": 0.5, "deviation": (rk,) + v})
                                          for rk in dranks for v in kinds for sd in dseeds]):
            rk, kind, trig = kw["deviation"]
            o = out.setdefault((kind, trig), {"g": [], "f": [], "j": []})
            o["g"].append(pair_payoff(r, base[sd], kind)[0])
            o["f"].append(trig_fired(r, base[sd], kind))
            o["j"].append(r["J"] - base[sd]["J"])
        return out

    on = replace(x_rec, obc=1, pfr=1)
    fl_abl = {lab: small_churn(pp, [("FLOB", None), ("FL", None)])
              for lab, pp in (("both", on), ("charge_only", replace(on, pfr=0)), ("forfeit_only", replace(on, obc=0)),
                              ("neither", replace(on, obc=0, pfr=0)))}
    sc_kinds = [("LAU", None), ("T", "PC"), ("T", "PR"), ("XS", None), ("RW", None)]
    sc_abl = {lab: small_churn(pp, sc_kinds) for lab, pp in
              (("scope1_w24", replace(x_rec, tscope=1, settle=1, rwin=24)),
               ("scope1_w12", replace(x_rec, tscope=1, settle=1, rwin=12)),
               ("scope0", replace(x_rec, tscope=0, settle=1)))}
    ip_kinds = [("APR", "PC"), ("T", 24), ("T", 23), ("ROT", 24), ("APR", 24)]
    ip_abl = {lab: small_churn(pp, ip_kinds) for lab, pp in
              (("carry_bar", replace(x_rec, ipr=1, ipc=1, ifb=1)), ("reset", replace(x_rec, ipr=1, ipc=0, ifb=0)),
               ("off", replace(x_rec, ipr=0, ipc=0, ifb=0)))}
    IPF = {lab: arm_runs(pp, "central", {}) for lab, pp in
           (("carry", replace(x_rec, ipr=1, ipc=1)), ("reset", replace(x_rec, ipr=1, ipc=0)))}
    FCB = {lab: {sd: r for (sd, _, _, _, _), r in R.map([(sd, pp, tau_star[x_rec.pid], "central",
                                                          {"s_pt": 0.5, "flood_coal": n_fc}) for sd in dseeds])}
           for lab, pp in (("bar", replace(x_rec, ifb=1)), ("no_bar", replace(x_rec, ifb=0)))}
    FCB0 = {lab: {sd: r for (sd, _, _, _, _), r in R.map([(sd, pp, tau_star[x_rec.pid], "central", {"s_pt": 0.5})
                                                          for sd in dseeds])}
            for lab, pp in (("bar", replace(x_rec, ifb=1)), ("no_bar", replace(x_rec, ifb=0)))}
    top_on = x_rec if x_rec.top == 1 else replace(x_rec, top=1, topm=REF_POL.topm, tsh=REF_POL.tsh)
    pz_abl = {lab: small_churn(pp, [("PZ", None), ("TOK", 1), ("TOK", 50)]) for lab, pp in
              (("uncapped", replace(top_on, bxr=1, wmp=1)), ("capped", replace(top_on, bxr=0, wmp=1)),
               ("no_min_posting", replace(top_on, bxr=1, wmp=0)),
               ("off", replace(x_rec, top=0, topm=0.0, tsh=0.0, waiv=0)))}
    WV = {lab: arm_runs(pp, "central", {}) for lab, pp in
          (("waiver_minpost", replace(top_on, waiv=1, wmp=1)), ("waiver_only", replace(top_on, waiv=1, wmp=0)),
           ("no_waiver", replace(top_on, waiv=0, wmp=0)))}
    CC = {}
    for sc in ("ai_capability_jump", "vendor_replacement_stress", "demand_tail_t36", "ai_capability_jump_early"):
        for kf in (x_rec.kfloor, 0.0):
            CC[(kf, sc)] = arm_runs(replace(x_rec, kfloor=kf), sc, {})
    FAC = {lab: {kw_lab: arm_runs(pp, "vendor_replacement_stress", kw) for kw_lab, kw in
                 (("spt0", {}), ("spt05", {"s_pt": 0.5}))} for lab, pp in
           (("facility", x_rec), ("no_facility", replace(x_rec, fac=0.0)))}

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

    # ---- invariants (every cached run)
    all_runs = list(R.cache.values())
    viol = [v for r in all_runs for v in r["viol"]]
    inv["headcount"] = not any("headcount" in v for v in viol)
    inv["market_feasibility_and_bandwidth"] = not any("vacancies" in v for v in viol)
    relabel_total = sum(r["relabel_credits"] for (k, r) in R.cache.items() if not dict(k[4]).get("selftest"))
    relabel_req = [r["relabel_requests"] for r in all_runs if r["relabel_requests"] > 0]
    inv["credit_eligibility_ledger_and_live_relabel_harness"] = (
        not any("credits" in v and "selftest" not in v for v in viol) and relabel_total == 0
        and max(selftest_credits) > 0 and len(relabel_req) > 0)
    settle_ok = not any("clawback" in v for v in viol)
    if claim2 and x_rec.settle == 1:
        d = claim2["diag"]
        if x_rec.vest == 1:
            settle_ok &= all(d[k]["claw"] == d[k]["term"] for k in d if k[0] == "T" and k[1] not in ("PR",))
        # R-60/R-85: every firm-initiated release is settled in cash once or exempt (a debit plus a marker that is
        # settled at most once, on a pair rehire or a credited hire inside the window)
        settle_ok &= all(d[k]["settled"] - d[k]["launder"] - d[k]["scred"] + d[k]["exempt"] == d[k]["term"]
                         for k in d if k[0] in ("T", "FT", "ROT", "LAU", "XS", "RW"))
        settle_ok &= all(d[k]["settled"] == d[k]["apr"] for k in d if k[0] == "APR")
    inv["cash_settlement_scope_anti_laundering_and_rehire_window"] = settle_ok
    rot_ok = not any("same-group rehire" in v for v in viol)
    if claim2 and x_rec.scope == 2:
        rot_ok &= claim2["diag"].get(("ROT", "PC"), {"side_cred": 0})["side_cred"] == 0
    inv["affiliate_group_rotation_and_poach_block"] = rot_ok
    inv["net_additionality_quota"] = not any("quota" in v for v in viol)
    fund_ok = all(r["fund_identity"] for r in all_runs) and all(0 <= v <= 0.03 for v in tau_star.values())
    fund_ok &= all(C[SQ.pid][s_]["fund_outlay"] == 0 for s_ in seeds) and not any("(fund)" in v for v in viol)
    fund_ok &= all(Fcache[p.pid][tau_star[p.pid]][0] >= 0 for p in pols[1:] if tau_feas[p.pid] and tau_star[p.pid] > 0)
    x_sp10 = stress_p10(x_rec)
    fund_ok &= (not blocked) <= (p10_fund[x_rec.pid] >= 0 and stress_ok(x_rec, x_sp10))
    # R-84: the facility is drawn only in a declared collapse run and never above the allowance
    fac_ok = all((r["fac_draw"] == 0.0 or r["collapse"]) for r in all_runs)
    fac_ok &= all(r["fac_draw"] <= 5.0 + 1e-9 for r in all_runs)
    fac_ok &= all(r["collapse"] for st in STRESS.values() for r in st["vendor_replacement_stress"].values())
    fac_ok &= not any(r["collapse"] for st in STRESS.values() for lab, d_ in st.items()
                      if lab != "vendor_replacement_stress" for r in d_.values())
    inv["fund_identity_six_arm_solvency_and_facility"] = fund_ok and fac_ok
    inv["over_bandwidth_charge_identity"] = all(r["obc_identity"] for r in all_runs)
    # R-59/R-71: the burden cap bounds the base levy always; it bounds levy + surcharge only when the surcharge is
    # not exempt (no iter_006 run is checked against the iter_005 combined cap when the exemption is on)
    inv["levy_burden_cap"] = all(r["levy_share_max"] <= 0.03 + 1e-9 for r in all_runs)
    sc_ok = SC >= 7500.0 and all(r["transfer_ok"] for r in all_runs)
    for r0 in (C[SQ.pid][seeds[0]], C[x_rec.pid][seeds[0]], arms["vendor_replacement_stress"][x_rec.pid][seeds[0]]):
        rw = r0["raw"]
        for scv, itv, psv in ((SC_LOW, ITS, rw["ps"]), (SC_HIGH, ITS, rw["ps"]), (SC, ITS_CHECK, rw["ps"]),
                              (SC, ITS, 0.25)):
            j_lin = (r0["J_dil1"] + (SC - scv) * 1e-6 * (rw["U"] + ITS * rw["NT"])
                     + (ITS - itv) * scv * 1e-6 * rw["NT"] + (rw["ps"] - psv) * scv * 1e-6 * rw["X"])
            U2 = rw["U"] - (rw["ps"] - psv) * rw["X"]
            j_dir = 1e-6 * (rw["surp"] - scv * (U2 + itv * rw["NT"]) - rw["tuition"] - LAMBDA_MCPF * rw["rev"]
                            - LAMBDA_MCPF * rw["deficit"] - rw["fac"] + rw["tvd"])
            sc_ok &= abs(j_lin - j_dir) <= 1e-9
        sc_ok &= abs(r0["J"] - (r0["J_dil1"] - (DIL_MULT - 1.0) * SC * 1e-6 * rw["dil"])) <= 1e-9
    inv["shadow_cost_dilution_and_J_structure"] = sc_ok
    inv["echo_chamber_guard"] = echo_ok
    inv["credential_neutrality"] = GAMMA_V == 0.0
    inv["bounds_and_rule_codes"] = all(ctx_for(sd).bounds_ok for sd in seeds) and all(
        0 <= p.s <= 0.5 and 1 <= p.cap <= 4 and 0 <= p.claw <= 24 and 0 <= p.vouch <= 18 and 0 <= p.nb <= 24
        and 6 <= p.life <= 24 and 0 <= p.obw <= 1 and p.vest in (0, 1) and p.qrule in (0, 1) and p.dindex in (0, 1)
        and p.idle in (0, 1) and p.scope in (1, 2) and 0 <= p.ptc <= 1 and p.settle in (0, 1) and p.top in (0, 1)
        and 0 <= p.topm <= 36 and 0 <= p.tsh <= 1.6 and p.ccap in (0, 1) and p.apr in (0, 1) and p.obc in (0, 1)
        and p.pfr in (0, 1) and p.ipr in (0, 1) and p.waiv in (0, 1) and p.tscope in (0, 1)
        and 34800 <= p.floor <= 69600 and 0 <= p.bcap <= 0.03 and 0 <= p.kfloor <= 1 and p.bxr in (0, 1)
        and p.wmp in (0, 1) and p.ipc in (0, 1) and p.ifb in (0, 1) and 0 <= p.dfl <= 1 and 0 <= p.fac <= 5
        and p.rwin in (12, 24) for p in pols)
    inv["determinism"] = det_ok
    for k, v in inv.items():
        A.append(f"[CODE {k}] {'PASS' if v else 'FAIL'}")
    if viol:
        A.append(f"[CODE violations] {len(viol)}; first: {viol[:3]}")
    A.append(f"[CALIBRATION] pre-AI SQ over {len(seeds)} seeds after the R-01 fixed point (pool exit 0.02): median "
             f"MS60/MS0 = {cal_ms:.4f} (band [0.98, 1.02]), J60/J0 = {cal_j:.4f} (band [0.90, 1.10]).")

    # ---- CLAIM-1
    blocks = sum(r["n_block"] for r in all_runs)
    markets = sum(r["n_markets"] for r in all_runs)
    c1 = blocks == 0 and audit_mismatch == 0 and audit_markets > 0
    A.append(f"[CLAIM-1 all_seed_periods] {'PASS' if c1 else 'FAIL'}: blocking-pair markets = {blocks} of {markets} "
             f"checked across every run executed (calibration, six-arm bisection, central at s_pt 0 and 0.5, six-arm "
             f"solvency, arms, full-rank screening, claim deviations incl. the 256-seed near-zero resolution, strike "
             f"cells in three arms, flood coalitions, displacement benchmark, ablations, self-test); generic match equals "
             f"the fast path on {audit_markets - audit_mismatch} of {audit_markets} non-trivial audit markets.")

    # ---- CLAIM-2
    def vname(v):
        return f"{v[0]} {v[1]}" if v[1] is not None else v[0]

    lt = lambda x: "<=" if x <= 0 else ">"  # noqa: E731
    if claim2 is None:
        c2 = False
        A.append(f"[CLAIM-2 firm_payoff,planner_J] FAIL: x_rec={x_rec.pid} pays no credit "
                 f"(apprenticeship_wage_credit_share = 0); the claim must be shown under a credit.")
    else:
        c2 = claim2["pass"] and fgx["pass"]
        th = ", ".join(str(x) for x in claim2["theta"])
        thr = ", ".join(str(x) for x in claim2["theta_rot"])
        sb, fb, nf = claim2["strict_bad"], claim2["firing_bad"], claim2["nonfiring"]
        A.append(
            f"[CLAIM-2 firm_payoff,planner_J] {'PASS' if c2 else 'FAIL'}: x_rec={x_rec.pid}"
            f"{' (RELEASE BLOCKED, recommendation_fallback_rule)' if blocked else ''}; baseline = compliant posting rule "
            f"(R-62 forward-looking) at junior_wage_productivity_passthrough_share = 0.5; deviant = each of "
            f"{len(claim_ranks)} firm size ranks (with its affiliate for group kinds, its rank +/- 4 counterparty for "
            f"XS), {len(seeds)} paired seeds with {len(claim2['cells'])} near-zero (rank, variant) cells re-run on "
            f"{claim2['res_to']} paired seeds (claim2_resolution_seeds), {claim2['n_var']} payoff variants in V_pay "
            f"(termination-only and FLOB flood+termination over tau_term [{th}], probation-labelled termination PR, "
            f"affiliate rotation and affiliate poach rotation over [{thr}], launder, post_zero, token posting TOK 1 and "
            f"posting scales 0.25 and 0.5, debit_gift, pure over-bandwidth flood FLOB, cross-pair swap XS and "
            f"rehire-after-window RW), {claim2['n_pairs']} (rank, variant) pairs; firm payoff includes the t = 60 "
            f"mid/senior terminal value. firm_payoff needs all three clauses and the flood coalition: (1) raw max over "
            f"(rank, variant) of median_seed dPayoff = {claim2['raw_max']:.4f} MUSD {lt(claim2['raw_max'])} 0 (at rank "
            f"{claim2['raw_arg'][0]} {vname(claim2['raw_arg'][1])}), cells whose own action fires in a majority of seeds "
            f"with median >= 0: {len(sb)}, cells firing in at least {T_FIRE_MIN:.0%} of seeds with a positive median "
            f"over their fired seeds: {len(fb)} (largest firing median {claim2['firing_med_max']:.4f}); {len(nf)} "
            f"trigger cells fire in fewer than {T_FIRE_MIN:.0%} of seeds and are listed as non-firing in [CLAIM-2 "
            f"DETAIL] (their raw median is still gated) -> clause 1 {'PASS' if claim2['clause1_pass'] else 'FAIL'}; (2) "
            f"max over (rank, variant) of placebo-differenced mean_seed dPayoff_adj = {claim2['mean_max']:.4f} MUSD "
            f"{lt(claim2['mean_max'])} 0 (at rank {claim2['mean_arg'][0]} {vname(claim2['mean_arg'][1])}) -> clause 2 "
            f"{'PASS' if claim2['clause2_pass'] else 'FAIL'}; (3) max over ranks of p90_seed(max_v dPayoff_adj) - "
            f"p90_seed(max_v dPayoff_adj_null) = {claim2['margin3_max']:.4f} MUSD {lt(claim2['margin3_max'])} 0 (rank "
            f"{claim2['margin3_arg']}: {claim2['p90mx'][claim2['margin3_arg']]:.4f} vs null "
            f"{claim2['p90null'][claim2['margin3_arg']]:.4f}) -> clause 3 {'PASS' if claim2['clause3_pass'] else 'FAIL'}; "
            f"flood coalition (FLOB rule, the {n_fc} smallest firms from t = 0, {fgx['n']} seeds): flooders' aggregate "
            f"median dPayoff {fgx['agg']:.4f} {lt(fgx['agg'])} 0 and largest per-flooder median {fgx['per_max']:.4f} "
            f"{lt(fgx['per_max'])} 0 -> {'PASS' if fgx['pass'] else 'FAIL'}. planner_J (J at over_bandwidth_dilution_"
            f"shadow_cost_multiplier 2.0) over the subsidy-claiming, churn-mill, rotation, laundering and over-bandwidth "
            f"flood deviations: max median dJ over T (incl. PR), ROT, APR, LAU, DG, XS, RW = {claim2['dJ6']:.4f} MUSD "
            f"{lt(claim2['dJ6'])} 0 at ITS 6 and {claim2['dJ3']:.4f} {lt(claim2['dJ3'])} 0 at ITS 3 (at "
            f"{('rank ' + str(claim2['dJ6_arg'][0]) + ' ' + vname(claim2['dJ6_arg'][1])) if claim2['dJ6_arg'] else '-'}); "
            f"max median churn increment J(FT) - J(FLOB) = {claim2['incr6']:.4f} {lt(claim2['incr6'])} 0 (ITS 6) and "
            f"{claim2['incr3']:.4f} {lt(claim2['incr3'])} 0 (ITS 3); FLOB max median dJ = {claim2['flJ']:.4f} MUSD "
            f"{lt(claim2['flJ'])} 0 -> planner_J {'PASS' if claim2['planner_J_pass'] else 'FAIL'}; PZ and TOK are gated "
            f"in firm_payoff and their dJ is reported in [DISPLACEMENT-BENCHMARK].")
        A.append("[CLAIM-2 DETAIL] raw (rank, variant) median dPayoff > 0: "
                 + (", ".join(f"r{k[0]} {vname(k[1])} {v:.4f}" for v, k in claim2["raw_pos"][:12]) or "none")
                 + "; firing-majority medians >= 0: "
                 + (", ".join(f"r{k[0]} {vname(k[1])} {v:.4f} (fires {claim2['fire_share'][k]:.2f})"
                              for k, v in sorted(sb.items(), key=lambda z: -z[1])[:12]) or "none")
                 + "; firing medians > 0 (cells firing >= 10%): "
                 + (", ".join(f"r{k[0]} {vname(k[1])} {v:.4f} (fires {claim2['trig_share'][k]:.2f})"
                              for k, v in sorted(fb.items(), key=lambda z: -z[1])[:12]) or "none")
                 + f"; non-firing trigger cells (< {T_FIRE_MIN:.0%} of seeds): {len(nf)} ("
                 + ", ".join(f"r{k[0]} {vname(k[1])}" for k in nf[:40]) + (" ..." if len(nf) > 40 else "") + ")"
                 + f"; near-zero cells re-run on {claim2['res_to']} seeds: {len(claim2['cells'])} ("
                 + ", ".join(f"r{k[0]} {vname(k[1])}" for k in claim2["cells"][:40])
                 + (" ..." if len(claim2["cells"]) > 40 else "") + ")"
                 + f"; largest bootstrap P(median > 0) ({N_BOOT} draws) {claim2['pboot_max']:.3f} at "
                   f"r{claim2['pboot_arg'][0]} {vname(claim2['pboot_arg'][1])}"
                 + "; per-variant max-over-ranks raw median / placebo mean / placebo p90: "
                 + "; ".join(f"{vname(v)}: {claim2['raw_by_var'][v]:.4f} / {claim2['mean_by_var'][v]:.4f} / "
                             f"{claim2['p90_by_var'][v]:.4f}" for v in claim2["raw_by_var"])
                 + "; per-rank p90 of max_v (raw placebo) vs null floor [argmax variant of the p90 seed]: "
                 + "; ".join(f"r{rk} {claim2['p90mx'][rk]:.4f} vs {claim2['p90null'][rk]:.4f} "
                             f"[{vname(claim2['arg_p90'][rk])}]" for rk in sorted(claim2["p90mx"])) + ".")
        fl_rep = claim2["reported"].get(("FL", None), [])
        A.append("[FLOOD-SEPARATION] raw FL (in-bandwidth filling included; reported beside FLOB, not in V_pay): max "
                 f"over ranks of median dPayoff {max(x[1] for x in fl_rep):.4f}, of placebo mean "
                 f"{max(x[2] for x in fl_rep):.4f}, of median dJ {max(x[4] for x in fl_rep):.4f} MUSD; FLOB (gated): max "
                 f"median dPayoff {claim2['fl_pi_med']:.4f}, max mean {claim2['fl_pi_mean']:.4f}, max p90 "
                 f"{claim2['fl_pi_p90']:.4f}, max median dJ {claim2['flJ']:.4f} MUSD; FLOB fires (posts above "
                 f"bandwidth) in {claim2['diag'][('FLOB', None)]['acts']} of {claim2['diag'][('FLOB', None)]['runs']} "
                 f"runs; raw flood coalition (FL rule, reported): aggregate {fgx['agg_raw']:.4f}, max per-flooder "
                 f"{fgx['per_raw']:.4f}, median dJ {fgx['dJ_raw']:.4f} MUSD; FLOB coalition median dJ {fgx['dJ']:.4f} MUSD.")
        pj1 = max(claim2["dJ1"], claim2["dJ1_3"], claim2["incr1"], claim2["incr1_3"], claim2["flJ1"]) <= 0
        A.append(f"[DILUTION-SENSITIVITY] planner_J at multiplier 1.0: max median dJ over gated non-flood variants "
                 f"{claim2['dJ1']:.4f} (ITS 6) / {claim2['dJ1_3']:.4f} (ITS 3), churn increment {claim2['incr1']:.4f} / "
                 f"{claim2['incr1_3']:.4f}, FLOB max median dJ {claim2['flJ1']:.4f} MUSD -> planner_J would "
                 f"{'pass' if pj1 else 'fail'} at 1.0 (at 2.0: {'pass' if claim2['planner_J_pass'] else 'fail'}).")
        pzsq = {v: max(med(x) for x in d_.values()) for v, d_ in PZSQ.items()}
        A.append("[DISPLACEMENT-BENCHMARK] PZ / TOK median dJ under x_rec (max over ranks; reported, not gated, R-78): "
                 + "; ".join(f"{vname(v)} {x:.4f}" for v, x in claim2["pzJ_by_var"].items())
                 + " MUSD; the same deviations under SQ (no credit, no surcharge: the pure displacement effect when a "
                   "firm withholds hiring and others absorb the juniors): "
                 + "; ".join(f"{vname(v)} {x:.4f}" for v, x in pzsq.items()) + " MUSD.")
        A.append("[CHURN-MECHANICS] x_rec deviations (all ranks and seeds incl. resolution seeds): "
                 + "; ".join(f"{vname(k)}: fires in {d['acts']} of {d['runs']} runs, terminations {d['term']}, clawbacks "
                             f"{d['claw']}, cash settlements {d['settled']} ({d['dc']:.2f} MUSD; {d['launder']} on a "
                             f"same-pair rehire, {d['scred']} on a credited hire inside the rehire window), exempt "
                             f"{d['exempt']}, affiliate poach moves {d['apr']}, credited side hires {d['side_cred']}, "
                             f"swap hires {d['xs']}, after-window rehires {d['rw']}, forfeit months {d['forfeit']}, "
                             f"over-bandwidth charges {d['obc']:.2f} MUSD"
                             for k, d in claim2["diag"].items()
                             if k[0] in ("T", "ROT", "APR", "LAU", "DG", "FLOB", "XS", "RW", "PZ", "TOK")
                             and k[1] in ("PC", "PR", None, 24, 1, 23)) + ".")

    # ---- CLAIM-3
    c3 = c3ok
    cmp = lambda x, lim, strict=False: ((">" if x > lim else "<=") if strict else (">=" if x >= lim else "<"))  # noqa
    arm_parts = "; ".join(f"{k}: median MS60/MS0 = {v[0]:.4f} {cmp(v[0], 1.0)} 1.0, 90% paired CI (empirical) of "
                          f"J(x_rec)-J(SQ) = [{v[1].lower:.3f}, {v[1].upper:.3f}] MUSD, lower {cmp(v[1].lower, 0, True)} 0"
                          + (f", bootstrap [{v[2].lower:.3f}, {v[2].upper:.3f}]" if k == "central s_pt 0" else "")
                          for k, v in c3p.items())
    st_parts = []
    for (arm, lab), (ok, cells_) in sgx.items():
        st_parts.append(f"{arm} {lab}: " + ("holds" if ok else "BROKEN") + " ("
                        + ", ".join(f"s_pt {c[0]}: largest per-striker-rank median {c[3]:.3f} MUSD "
                                    f"({'unprofitable' if c[7] else 'PROFITABLE'}), pipeline {c[5]:.4f}, CI lower "
                                    f"{c[6].lower:.3f}" for c in cells_) + ")")
    A.append(f"[CLAIM-3 pipeline_t60,J_ci] {'PASS' if c3 else 'FAIL'}: x_rec={x_rec.pid}; J at dilution multiplier "
             f"2.0, pool exit 0.02, partial scarring 0.5, {lab_n} each; {arm_parts}; strike gate over "
             f"coalition_strike_arm_set (central and ai_capability_jump_early at s_pt 0 and 0.5, "
             f"vendor_replacement_stress_passthrough at s_pt 0.5; per arm and configuration: privately unprofitable at "
             f"every s_pt, or pipeline >= 1.0 with CI lower > 0 at every s_pt): {'holds' if strike_ok else 'BROKEN'} ("
             + "; ".join(st_parts) + "); SC = 11600.")
    diffs = c3p["central s_pt 0"][3]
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
    for lab in VPT:
        xr, sq = VPT[lab][x_rec.pid], VPT[lab][SQ.pid]
        c = ci90({s_: xr[s_]["J"] - sq[s_]["J"] for s_ in seeds})
        pp_ = [xr[s_]["pipeline"] for s_ in seeds]
        A.append(f"[VENDOR-PASSTHROUGH {lab}] x_rec median pipeline {med(pp_):.4f} (p10 {q(pp_, 0.1):.4f}, share of "
                 f"seeds below 1.0 {float(np.mean(np.array(pp_) < 1.0)):.2f}), fund p10 "
                 f"{q([xr[s_]['fund_balance'] for s_ in seeds], 0.1):.3f} MUSD, facility draw median "
                 f"{med([xr[s_]['fac_draw'] for s_ in seeds]):.3f} p90 {q([xr[s_]['fac_draw'] for s_ in seeds], 0.9):.3f} "
                 f"MUSD, x_rec vs SQ 90% CI [{c.lower:.3f}, {c.upper:.3f}] MUSD"
                 + (" (gated in CLAIM-3)." if lab == "vendor_spt05" else " (reported, not gated)."))
    for (arm, lab), (ok, cells_) in sgx.items():
        for c in cells_:
            A.append(f"[STRIKE {arm} {lab} s_pt {c[0]}] strikers' aggregate dPayoff median {c[1]:.3f} p90 {c[2]:.3f} "
                     f"MUSD, largest per-striker-rank median {c[3]:.3f}, share of striker-seeds gaining {c[4]:.2f}, "
                     f"pipeline {c[5]:.4f}, CI lower {c[6].lower:.3f}, median dJ vs no strike {c[9]:.3f} MUSD.")
    ex_parts = []
    ne, ph = arms["central_no_exit"], arms["pool_exit_high"]
    for lab, dd, pipe in (
            ("(0, -) central_no_exit", {s_: ne[x_rec.pid][s_]["J"] - ne[SQ.pid][s_]["J"] for s_ in seeds},
             med([ne[x_rec.pid][s_]["pipeline"] for s_ in seeds])),
            ("(0.02, 0.5) central", diffs, c3p["central s_pt 0"][0]),
            ("(0.12, 0.25) pool_exit_high", {s_: ph[x_rec.pid][s_]["J"] - ph[SQ.pid][s_]["J"] for s_ in seeds},
             med([ph[x_rec.pid][s_]["pipeline"] for s_ in seeds]))):
        c = ci90(dd)
        ex_parts.append(f"{lab}: CI [{c.lower:.3f}, {c.upper:.3f}], median pipeline {pipe:.4f}")
    A.append("[EXIT-SENSITIVITY] x_rec vs SQ 90% empirical paired CI by (h_exit, ps): " + "; ".join(ex_parts)
             + " MUSD (reported, not gated).")
    myo = MYO[x_rec.pid]
    cm = ci90({s_: myo[s_]["J"] - MYO[SQ.pid][s_]["J"] for s_ in seeds})
    A.append(f"[POSTING-RULE] forward-looking (reference) vs the iter_004 myopic rule, x_rec central: median J "
             f"{med([C[x_rec.pid][s_]['J'] for s_ in seeds]):.2f} vs {med([myo[s_]['J'] for s_ in seeds]):.2f} MUSD, "
             f"hires {med([C[x_rec.pid][s_]['hires'] for s_ in seeds]):.0f} vs {med([myo[s_]['hires'] for s_ in seeds]):.0f}, "
             f"credited {med([C[x_rec.pid][s_]['credited_hires'] for s_ in seeds]):.0f} vs "
             f"{med([myo[s_]['credited_hires'] for s_ in seeds]):.0f}; myopic x_rec vs SQ CI [{cm.lower:.3f}, "
             f"{cm.upper:.3f}] MUSD.")
    hp_parts = []
    for sc, (r1, r3) in HP.items():
        hp_parts.append(f"{sc}: hires {med([r['hires'] for r in r1.values()]):.0f} vs "
                        f"{med([r['hires'] for r in r3.values()]):.0f}, credited "
                        f"{med([r['credited_hires'] for r in r1.values()]):.0f} vs "
                        f"{med([r['credited_hires'] for r in r3.values()]):.0f}, pipeline "
                        f"{med([r['pipeline'] for r in r1.values()]):.4f} vs {med([r['pipeline'] for r in r3.values()]):.4f}, "
                        f"median J {med([r['J'] for r in r1.values()]):.2f} vs {med([r['J'] for r in r3.values()]):.2f}")
    A.append(f"[PROBATION-HAZARD] x_rec posting belief hazard {H_PROB_ANNUAL} vs {H_PROB_STRESS} per year in demand-bound "
             "arms (posting_rule_probation_failure_hazard_annual; CH-b): " + "; ".join(hp_parts) + " MUSD.")
    A.append(f"[J-DECOMPOSITION] x_rec vs SQ (central): median J gain {med(list(diffs.values())):.2f} MUSD.")
    A.append(f"[SOLVENCY] x_rec tau* = {tau_star[x_rec.pid]:.6f} (headroom cap {TAU_CAP:.3f}: "
             f"{'within' if tau_star[x_rec.pid] <= TAU_CAP + 1e-12 else 'ABOVE'}); {lab_n} p10 fund balance: central "
             f"{p10_fund[x_rec.pid]:.3f}, " + ", ".join(f"{k} {v:.3f}" for k, v in x_sp10.items())
             + f" MUSD (vendor_replacement_stress may draw the facility down to -{x_rec.fac:.1f}; every other arm needs "
               f">= 0 with no borrowing) -> {'solvent' if stress_ok(x_rec, x_sp10) else 'INSOLVENT'}.")
    fac_parts = []
    for lab, d_ in FAC.items():
        for kl, rr in d_.items():
            fac_parts.append(f"{lab} {kl}: median J {med([r['J'] for r in rr.values()]):.2f}, fund p10 "
                             f"{q([r['fund_balance'] for r in rr.values()], 0.1):.3f}, draw median "
                             f"{med([r['fac_draw'] for r in rr.values()]):.3f} p90 {q([r['fac_draw'] for r in rr.values()], 0.9):.3f}, "
                             f"pipeline {med([r['pipeline'] for r in rr.values()]):.4f}")
    A.append("[FACILITY] training_fund_contingent_deficit_allowance_musd (drawn only when Delta_t < 0.5, repaid at the "
             "horizon and charged in J at 1 + lambda_MCPF) in vendor_replacement_stress: " + "; ".join(fac_parts) + " MUSD.")
    cc_parts = []
    for sc in ("ai_capability_jump", "vendor_replacement_stress", "demand_tail_t36", "ai_capability_jump_early"):
        on_, off_ = CC[(x_rec.kfloor, sc)], CC[(0.0, sc)]
        bind = [sd for sd in seeds if on_[sd]["kf_bind"] > 0]
        dfund = [on_[sd]["fund_balance"] - off_[sd]["fund_balance"] for sd in seeds]
        cc_parts.append(f"{sc}: floor binds in {len(bind)} of {len(seeds)} seeds (median {med([on_[sd]['kf_bind'] for sd in seeds]):.0f} "
                        f"months); paired fund cost of the floor (floor {x_rec.kfloor} minus floor 0, seed by seed) median "
                        f"{med(dfund):.3f}, p10 {q(dfund, 0.1):.3f} MUSD; p10 fund {q([r['fund_balance'] for r in on_.values()], 0.1):.3f} "
                        f"vs {q([r['fund_balance'] for r in off_.values()], 0.1):.3f}; credited hires "
                        f"{med([r['credited_hires'] for r in on_.values()]):.0f} vs {med([r['credited_hires'] for r in off_.values()]):.0f}")
    A.append("[COUNTERCYCLICAL] countercyclical_floor_paired_reporting_rule (new hires only, committed credits "
             "grandfathered), x_rec's tau*: " + "; ".join(cc_parts) + ".")

    def dsum(d_, k):
        o = d_.get(k)
        if not o:
            return "-"
        return f"{med(o['g']):.4f} (fires {float(np.mean(o['f'])):.2f}, dJ {med(o['j']):.4f})"

    A.append(f"[OVER-BANDWIDTH] FLOB / FL dPayoff median (ranks {dranks}, seeds 0..{dseeds[-1]}): "
             + "; ".join(f"{lab}: FLOB {dsum(v, ('FLOB', None))}, FL {dsum(v, ('FL', None))}" for lab, v in fl_abl.items())
             + " MUSD (over_bandwidth_junior_month_charge_rule x over_bandwidth_posting_credit_forfeit_rule).")
    A.append(f"[SETTLEMENT-SCOPE] dPayoff median by rule (ranks {dranks}, seeds 0..{dseeds[-1]}): "
             + "; ".join(f"{lab}: " + ", ".join(f"{vname(k)} {dsum(v, k)}" for k in sc_kinds) for lab, v in sc_abl.items())
             + " MUSD (scope rule 1 with the 24-month any-credited-hire window vs the iter_005 12-month pair rule vs "
               "scope rule 0).")
    pf_c = [r["poach_fee"] for r in IPF["carry"].values()]
    pf_r = [r["poach_fee"] for r in IPF["reset"].values()]
    fcb = {lab: med([sum(FCB[lab][sd]["Pi"][int(f)] - FCB0[lab][sd]["Pi"][int(f)]
                         for f in ctx_for(sd).rank_order[N_F - n_fc:]) for sd in dseeds]) for lab in FCB}
    A.append(f"[INTRA-PAIR] dPayoff median (fires share, dJ) by R-57 variant (ranks {dranks}, seeds 0..{dseeds[-1]}): "
             + "; ".join(f"{lab}: " + ", ".join(f"{vname(k)} {dsum(v, k)}" for k in ip_kinds) for lab, v in ip_abl.items())
             + f"; compliant central poach-fee inflow median {med(pf_c):.3f} MUSD per run with spell carryover vs "
               f"{med(pf_r):.3f} with the iter_005 reset; reallocation moves median "
               f"{med([r['realloc_moves'] for r in IPF['carry'].values()]):.0f}; FLOB flood coalition aggregate median "
               f"{fcb['bar']:.4f} with the forfeit-month bar vs {fcb['no_bar']:.4f} without (seeds 0..{dseeds[-1]}).")
    zero_u = [s_ for s_ in seeds if WV["waiver_minpost"][s_]["U_sum"] == 0]
    A.append(f"[TRAIN-OR-PAY] dPayoff median (fires share, dJ) of PZ / TOK 1 / TOK 50 (ranks {dranks}, seeds "
             f"0..{dseeds[-1]}): " + "; ".join(f"{lab}: " + ", ".join(f"{vname(k)} {dsum(v, k)}" for k in
                                                                       (("PZ", None), ("TOK", 1), ("TOK", 50)))
                                               for lab, v in pz_abl.items())
             + f"; compliant surcharge median per run: waiver + minimum posting "
               f"{med([r['surcharge'] for r in WV['waiver_minpost'].values()]):.3f}, waiver only "
               f"{med([r['surcharge'] for r in WV['waiver_only'].values()]):.3f}, no waiver "
               f"{med([r['surcharge'] for r in WV['no_waiver'].values()]):.3f} MUSD (seeds with zero unmatched "
               f"junior-months {len(zero_u)}); x_rec central max per-firm-month base levy / base "
               f"{max(r['levy_share_max'] for r in C[x_rec.pid].values()):.4f} (cap {x_rec.bcap}), max levy plus "
               f"surcharge / base {max(r['burden_max'] for r in C[x_rec.pid].values()):.4f} (surcharge exempt from the "
               f"cap: {'yes' if x_rec.bxr == 1 else 'no'}); compliant central surcharge median "
               f"{med([r['surcharge'] for r in C[x_rec.pid].values()]):.3f} MUSD per run.")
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
                 f"pipeline {med([arms[sc][x_rec.pid][s_]['pipeline'] for s_ in seeds]):.3f}"
                 + (" (gated in CLAIM-3)." if sc == "vendor_replacement_stress" else " (stress result, not a claim)."))
    advx = arms["adversarial_stress"][x_rec.pid]
    A.append(f"[RELABEL] adversarial_stress x_rec: relabel requests median "
             f"{med([r['relabel_requests'] for r in advx.values()]):.0f} per run, credits granted "
             f"{sum(r['relabel_credits'] for r in advx.values())} (all non-self-test runs: {relabel_total}); mutation "
             f"self-test (seeds 0..3) relabel credits {selftest_credits}.")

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
            "over_bandwidth_charge_musd": [store[s_]["obc_charge"] for s_ in ss],
            "intra_pair_reallocations": [store[s_]["realloc_moves"] for s_ in ss],
            "credit_scale_months_below_one": [store[s_]["kappa_months"] for s_ in ss],
            "credit_scale_floor_binding_months": [store[s_]["kf_bind"] for s_ in ss],
            "facility_draw_musd": [store[s_]["fac_draw"] for s_ in ss],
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
                           churn_placebo_max_mean_dpayoff_musd=float(ch["mean_max"]),
                           churn_max_v_p90_minus_null_musd=float(ch["margin3_max"]),
                           churn_max_dJ_musd=float(ch["dJ6"]), churn_increment_dJ_musd=float(ch["incr6"]),
                           flood_dJ_musd=float(ch["flJ"]), churn_violation_musd=float(ch["violation"]),
                           churn_near_zero_cells_resolved=float(len(ch["cells"])))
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
            st = (1 if (ch["pass"] and fgx["pass"]) else 0) if p == x_rec and claim2 else (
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
        for arm, sc, spts, _ in STRIKE_ARMS:
            for lab, k_, it in STRIKES:
                spt = spts[-1]
                frontier.append(entry(p, str_runs(p, sc, spt, k_, it), str_runs(SQ, sc, spt, k_, it),
                                      "coalition_strike", f"{p.pid}@coalition_strike_{arm}_{lab}"))
        frontier.append(entry(p, VPT["vendor_spt05"][p.pid], VPT["vendor_spt05"][SQ.pid],
                              "vendor_replacement_stress_passthrough", f"{p.pid}@vendor_spt05"))
        frontier.append(entry(p, VPT["vendor_spt05_erosion"][p.pid], VPT["vendor_spt05_erosion"][SQ.pid],
                              "vendor_replacement_stress_passthrough_erosion", f"{p.pid}@vendor_spt05_erosion"))
        frontier.append(entry(p, MYO[p.pid], MYO[SQ.pid], "myopic_posting", f"{p.pid}@myopic_posting"))
    fc_store = {sd: r for (sd, _, _, _, kw), r in R.map([(sd, x_rec, tau_star[x_rec.pid], "central",
                                                         {"s_pt": 0.5, "flood_coal": n_fc}) for sd in seeds])}
    frontier.append(entry(x_rec, fc_store, C5[SQ.pid], "flood_coalition", f"{x_rec.pid}@flood_coalition"))
    for sc, (_, r3) in HP.items():
        frontier.append(entry(x_rec, r3, arms[sc][SQ.pid] if sc in arms else r3, "probation_hazard_stress",
                              f"{x_rec.pid}@probation_hazard_{sc}"))
    A.append(f"[FRONTIER] central five-objective frontier ({lab_n} medians, J at dilution multiplier 2.0, s_pt 0): "
             f"{[p.pid for p in pols if front_all[p.pid]]}; at s_pt 0.5: {[p.pid for p in pols if front_all5[p.pid]]}; "
             f"selection frontier: {[p.pid for p in pols if front_sel[p.pid]]}.")
    for p in pols:
        v = all_v[p.pid]
        A.append(f"[POLICY {p.pid}] median J {v['J_welfare_musd']:.2f} MUSD (s_pt 0.5: {all_v5[p.pid]['J_welfare_musd']:.2f}; "
                 f"multiplier 1.0: {all_v1[p.pid]['J_welfare_musd']:.2f}), pipeline {v['pipeline_ratio_t60']:.3f}, "
                 f"unmatched {v['unmatched_junior_months']:.0f}, outlay {v['fund_outlay_musd']:.2f} MUSD, additionality "
                 f"{v['additionality_ratio']:.3f}, tau* {tau_star[p.pid]:.5f} (within headroom {tau_feas[p.pid]}), "
                 f"central p10 fund {p10_fund[p.pid]:.3f} MUSD.")
    elapsed = time.time() - t0
    A.append(f"[RUN BUDGET] {R.n_runs} runs of 60 months in {elapsed / 60:.1f} min wall on {args.workers} workers.")
    inv_ok = all(inv.values())
    if quick or pilot_mode:
        print("\n".join(A))
        return 0
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    out = {"run_id": f"iter_{ITER}", "invariants_passed": bool(inv_ok),
           "convergence_step_median": float(np.median(conv)) if conv else 0.0, "pareto_frontier": frontier,
           "anomalies": A, "spec_sha256": sha256(SPEC_PATH), "seeds_run": sorted(res_used), "n_runs": R.n_runs,
           "code_ref": f"domains/{DOMAIN}/pipelines/sim/sim_iter_{ITER}.py@{sha}"}
    if not inv_ok:
        out["anomalies"].append("[CODE] at least one non-claim invariant failed; see the [CODE ...] lines.")
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("\n".join(A))
    print(f"wrote {OUT_PATH.relative_to(REPO)} in {elapsed / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
