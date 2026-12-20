"""Deterministic Mesa/NumPy Stackelberg ABM simulation for iter_010 (Agent 3).

iter_010: started from a copy of domains/elder_care_raas/pipelines/sim/sim_iter_009.py (kept unchanged) and changed only
where domains/elder_care_raas/runs/iter_010/02_mechanism_spec.yaml (change list I01-I20, sections F.0-F.19) says so; every
change is tagged [Inn]:
- I01 Medicaid rate under a cut r_mcd = rb_t + max(0, r_idx - rbu): the index supplement is computed against the pre-cut base
  and never backfills the cut (TR_idx = 0); I02 payer-facing MoE clawback CB_t = 0.50*(RG_t + pr_t*cov_t*AGM) billed to the
  payer (no withholding; gp^M = gp); I03 ring-fence pays RG only (U_t = min(RF + RevS + CB, RG_t));
- I04 joint levy cap tau + s <= 0.05/1.8 (LEVY_CAP); I05 payer menu Omega10 (M_rcut 1.0..0.5 x {none, 60, 36} + the two
  authorization cuts, tie key (M_rcut, onset rank, M_auth)); I06 episode-correlated avoidance (SC_AVOID_CUT30,
  SC_AVOID_IDX_SUSPEND36_CUT30: eps_av 0.9, h_dom 0.002 from t = 36); I07 deadweight on L_t = tau + s_t;
- I08 tau sizing (anchors T02/T03 at the iter_009 tau*, T06/T07 bisected from the Tier A0 shadow, at most 3 evaluations);
- I09 policy set R10 (T01-T11: SQ, the F = 30 anchors, the F = 35 members and their funded/MoE variants); RG-REUSE10;
- I10 ACT10 (20 scenarios) and the 43-scenario list (SC_SNS06 diagnostic); I11 surcharge sizing (Tier S, two evaluations,
  closed-form shadow); I12 gates (K3s and TRP for every member with I_idx = 1 or rg = 1); I13 diagnostics (K4 companions,
  CLAIM-12 replacement-price sensitivity, deadweight); I14 claims; I15 run plan (3379 + 64 sum n_eval + 320 sum n_s, bound
  7,603, 75 min guard); I16 outputs; I17 edge cases.
The iter_009 docstring follows.

iter_009 (Agent 3):

iter_009: started from a copy of domains/elder_care_raas/pipelines/sim/sim_iter_008.py (kept unchanged) and changed only
where domains/elder_care_raas/runs/iter_009/02_mechanism_spec.yaml (change list H01-H20, sections E.0-E.19) says so; every
change is tagged [Hnn]:
- H01 policy set R9 = R8 minus M03, M10 plus RV9 (funded rate-gap variants M24-M31); Combo index 13 = moe, 14 = s; RG-REUSE9;
- H02 payer-menu scenarios (cut 0.7, suspension onset 36, 0.8/0.7 with onset 60) and the 0.6 stress; ACT9; PAIR;
- H03 state payer as a follower solved by enumeration (MB36, acc36; analysis only); H04 MoE rule gp^M;
- H05 contingency surcharge s (combined levy, ring-fenced balance, joint cap tau + s <= 0.05); H06 gate K3s;
- H07 Tier S surcharge bisection (closed-form shadow, engine.solvers.bisection.interior_point);
- H08 two seed sets and the K4 seed count with a paired_ci bootstrap; H09 gates/leader; H10 cut-depth cliff;
- H11 frontier K3 fields from the twin (no 1e9 sentinel); H12 pair-cache writers restricted to SC_CENTRAL result runs;
- H13 claims; H14 one tau evaluation; H15 run plan (bound 10,989); H16 outputs; H17 edge cases; H20 padding measurement.
The iter_008 docstring follows.

iter_008 (Agent 3):

iter_008: started from a copy of pipelines/sim/sim_iter_007.py (kept unchanged) and changed only where
runs/iter_008/02_mechanism_spec.yaml (change list G01-G20, sections D.0-D.16) says so; every change is tagged [Gnn]:
- G01 J with O2 as a ratio to the same-seed status quo, 0.20*O2/max(O2_SQ, 1.0) (J(SQ) = 1.00);
- G02 informal replacement charge RC at p_r = 23.18 USD/h on informal, gray and private-pay hours above the t = 23 level
  (family-IP hours net of their wage); O2 = O2_pub + O2_shadow + O2_repl;
- G03/G12 post-death charge from the household's own paired SC_CENTRAL path (pair cache), matched cohort as fallback;
- G04 lever suspension_rate_gap_credit (combo index 12): a fund-paid rate gap per agency Medicaid hour while the rate is cut
  or the index suspended, against r_ref = rbu (I_idx = 0) or max(rbu, r_sh) (I_idx = 1), own cap 0.30*rbu;
- G05 sensitivity over (p_u, p_r) and break-even prices; G06-G07 policy set R8 (R7 + 7 rate-gap members), C12;
- G08 warm starts at iter_007 tau*, n_eval <= 2; G09-G10 gates, informational lines, CLAIM-48; G11/G20 run plan and V7-V9;
- G13 outputs; G14 edge cases; G19 [IMPL] text correction.
The iter_007 docstring follows.

iter_007 (Agent 3):

iter_007: started from a copy of pipelines/sim/sim_iter_006.py (kept unchanged) and changed only where
runs/iter_007/02_mechanism_spec.yaml (change list F01-F20, sections C.0-C.16) says so; every change is tagged [Fnn]:
- F01/F04 objective J: unmet need charged at the replacement shadow price p_u = 45.24 USD/h (SU in O2; O2_pub reported);
- F02 post-death rule: matched-survivor-cohort forward mean charges (PD2, PD2pub, AEbar) replace the iter_006 D30 terms;
- F03 SC_AUTH_CUT95 (M_auth = 0.95 for t >= 60); G38 evaluated in SC_AUTH_CUT and SC_AUTH_CUT95;
- F05 interior K3 bisection target P* = 1.25 (band [1.15, 1.40]); F06 tiered K8 floors (K8c 0.75);
- F07 hard 8.00 USD/h realized credit cap; F08 CLAIM-45(a) on absolute gaps; F09 bandit reward on c_f (E-RNG decoupled);
- F10/F11 launch reserve member M16 (H1 with Rm = 2); F12-F20 feasibility, claims, outputs and the run plan.
The iter_006 docstring follows.

iter_006 (Agent 3):

iter_006: started from a copy of pipelines/sim/sim_iter_005.py (kept unchanged) and changed only where
runs/iter_006/02_mechanism_spec.yaml (change list E01-E14, sections B.3-B.12) says so:
- E01/E10 levers: V = 0, Rm = 0, one fixed policy set R6 (15 members), lever k appended to the combo (index 11);
- E02/E03 case-cost-adjusted credit c_f*(1 + k*z_h) on agency hours (outlay, a_h,t, agency margin) and the acceptance test
  written on the gross case cost (k = 1: iter_005's test, unchanged arithmetic);
- E04 earmark sizing by bisection on realized p25 FA (Tier A0 shadow start, Tier B rounds); E05 K8; E06/E07 no relaxation,
  K1 sweep, frontiers and shadow prices; E08/E09 release blockers and claim lines; E11 head-to-head and k twins;
  E12 run plan; E13 outputs; E14 edge cases (SC_MCD_CUT_SIG20, SC_SIG0_CHECK).
The iter_005 docstring follows.

iter_005 (Agent 3):

Started from a copy of pipelines/sim/sim_iter_004.py (kept unchanged) and changed to implement
runs/iter_005/02_mechanism_spec.yaml (changes D22-D42 of its change log, section A.1). Main changes against iter_004:
- vendor fraud valuation: survival-weighted gain and detection, hold timing, expected legitimate base nLexp (D22);
- launch reserve lever Rm and the fill phase (levers at SQ until T_launch, tau collected) (D23);
- credit scope lever sco (u^M / u^P agency costs, family-IP credit cF) (D24); two-stage Tier A grid A1/A2 (D25);
- SC_MCD_CUT20 and smooth Medicaid acceptance with the case-cost factor z_h (D26); authorization multiplier (D27);
- need-based K1 access metric (D28); p25 earmark sizing (D29); mortality-monotone O2/O4 (D30); SC_COLLUSION (D31);
- billing inflation bandit, billing audits and InflCB, SC_BILL_INFLATE (D32); wage-elastic conversion (D33);
- SC_PLANNING (D34); ExtPub in O2 (D35); iter_005 dataset (D36); LHS appends and streams 22-24 (D37);
- leader rule with x16L, reserve step (8) and constraint shadow costs (9) (D38); run count (D39); claims and checks (D40);
- outputs (D41); edge cases (D42).
[CODE] invariants are evaluated per run and recorded (never aborting the sweep); [CLAIM] invariants are evaluated
after the sweep. Every RNG is seeded from sweep_grid.seeds through the named streams of spec section 12.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mesa
import numpy as np
import pandas as pd
import yaml
from scipy.stats import beta as beta_dist
from scipy.stats import norm, poisson, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[4]
DOMAIN_ROOT = REPO_ROOT / "domains" / "elder_care_raas"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.c3_sim_results import PolicyCandidate, SimResultsContract

ITER = "iter_010"
SPEC_PATH = DOMAIN_ROOT / "runs" / ITER / "02_mechanism_spec.yaml"
# C.0: runs/iter_007/01_dataset.parquet is a byte copy of runs/iter_006/01_dataset.parquet (same table).
DATASET_PATH = DOMAIN_ROOT / "runs" / ITER / "01_dataset.parquet"
WORLD_STATE_PATH = DOMAIN_ROOT / "runs" / ITER / "01_world_state.json"
OUTPUT_PATH = DOMAIN_ROOT / "runs" / ITER / "03_sim_results.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_spec() -> dict[str, Any]:
    with SPEC_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


_SPEC = _load_spec()
SEEDS_ALL: list[int] = [int(s) for s in _SPEC["sweep_grid"]["seeds"]]
STEPS: int = int(_SPEC["sweep_grid"]["steps"])
assert SEEDS_ALL == list(range(101, 165)) and STEPS == 144
SEED_BLOCKS: list[list[int]] = [SEEDS_ALL[16 * b: 16 * (b + 1)] for b in range(4)]
SEEDS_A: list[int] = SEED_BLOCKS[0]  # 101..116
SEEDS_B: list[int] = SEEDS_ALL[16:]  # 117..164

LEVER_KEYS = [
    "raas_means_tested_voucher_usd_per_month",
    "estate_transfer_care_earmark_pct",
    "human_caregiver_wage_floor_usd_per_hour",
    "r_mcd_index",
    "formal_hour_credit_usd",
    "voucher_payment_lag_months",
    "voucher_price_reference_cap",
    "voucher_vendor_screening_ban",
    "formal_hour_credit_scope",  # [D24]
    "care_fund_launch_reserve_months",  # [D23]
    "formal_hour_credit_case_cost_adjustment",  # [E02] k
    "suspension_rate_gap_credit",  # [G04] rg (combo index 12)
    "rate_gap_credit_maintenance_of_effort",  # [H01] moe (combo index 13)
    "rate_gap_contingency_surcharge_pct",  # [H01] s (combo index 14)
]
assert set(LEVER_KEYS) == set(_SPEC["lever_grid"])
TAU_INTERVAL = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[1]]]
assert TAU_INTERVAL == [0.0, 0.05]  # [E04] interval end points, not grid points (B.3)
F_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[2]]]
assert F_GRID == [20.0, 30.0, 35.0]  # [I09] F = 35 added (R10)
I_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[3]]]
CF_GRID = [0.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0]  # [D25] iter_008 credit grid (CC, LABS and R6 keep their iter_008 structure)
# [I09] the iter_010 lever_grid keeps c_f in {0, 7, 8} (R10); the iter_009 sets stay defined (parity tests) but are never executed.
assert [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[4]]] == [0.0, 7.0, 8.0]
RM_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[9]]]
assert RM_GRID == [0.0]  # [I09] M16 retired
K_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[10]]]
assert K_GRID == [0.0, 1.0]  # [E02] binary (A118)
RG_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[11]]]
assert RG_GRID == [0.0, 1.0]  # [G04] binary switch
assert [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[12]]] == [0.0, 1.0]  # [H04] moe binary
assert [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[13]]] == [0.0, 0.05]  # [H07] s interval end points (bisected)
assert [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[0]]] == [0.0]  # [E01] V = 0 only
# Voucher set VS = {(V, L, cap, SB)} (spec section 0) [D13]: 12 entries; VS+ = VS minus the V = 0 entry (11).
VS: list[tuple[float, float, float, float]] = (
    [(0.0, 0.0, 2.0, 0.0), (250.0, 0.0, 2.0, 0.0), (250.0, 0.0, 2.0, 1.0), (250.0, 1.0, 1.0, 1.0)]
    + [(500.0, float(L), float(cap), 1.0) for L in (0, 1, 2) for cap in (1.0, 2.0)]
    + [(500.0, 0.0, 2.0, 0.0), (500.0, 1.0, 1.0, 0.0)]
)
assert len(VS) == 12 and len(set(VS)) == 12
V0_VS: tuple[float, float, float, float] = (0.0, 0.0, 2.0, 0.0)
VS_PLUS = [v for v in VS if v != V0_VS]
assert len(VS_PLUS) == 11
# Credit configurations CC = {(0, 0)} u {(c, s) : c in {2, 4, 5, 6, 7, 8}, s in {0, 1}} (13) [D25]
CC: list[tuple[float, float]] = [(0.0, 0.0)] + [(c, s) for c in CF_GRID if c > 0 for s in (0.0, 1.0)]
assert len(CC) == 13
# A combo is (V, tau, F, I_idx, c_f, L, cap, SB, nocap, sco, Rm, k) [D23, D24, E02]: the iter_005 11-tuple with the
# case-cost adjustment k appended at index 11 (so every iter_005 position is unchanged); nocap = 0 and Rm = 0 in iter_006.
# [G06] iter_008: the rate-gap switch rg is appended at index 12 (every iter_007 position unchanged).
# [H01] iter_009: moe at index 13 and the surcharge s at index 14 (every iter_008 position unchanged).
Combo = tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float, float]
Lab = tuple[float, float, float, float]  # labour configuration (F, I_idx, c_f, sco) [D25]
LABS: list[Lab] = [(f, i, cf, sc) for f in (20.0, 30.0) for i in I_GRID for (cf, sc) in CC]
assert len(LABS) == 52 and len(set(LABS)) == 52  # iter_009 structure (F in {20, 30}); R10 adds F = 35 members directly [I09]


def mk_combo(lab: Lab, vs: tuple[float, float, float, float], tau: float = 0.0, nocap: float = 0.0,
             rm: float = 0.0, k: float = 0.0, rg: float = 0.0, moe: float = 0.0, s: float = 0.0) -> Combo:
    """Combo from a labour configuration (F, I_idx, c_f, sco), a voucher configuration (V, L, cap, SB), k and rg [D25, E02, G06]."""
    return (float(vs[0]), float(tau), float(lab[0]), float(lab[1]), float(lab[2]), float(vs[1]), float(vs[2]),
            float(vs[3]), float(nocap), float(lab[3]), float(rm), float(k), float(rg), float(moe), float(s))  # [H01]


def lab_of(c: Combo) -> Lab:
    return (c[2], c[3], c[4], c[9])


def lexkey(c: Combo) -> tuple[float, ...]:
    """Lexicographic tie key (V, tau, F, I_idx, c_f, sco, k, L, cap, SB, Rm, rg, moe, s) (B.7 step (5)) [E06, G06, H01]."""
    return (c[0], c[1], c[2], c[3], c[4], c[9], c[11], c[5], c[6], c[7], c[10], c[12], c[13], c[14])


SQ: Combo = (0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)  # [H01] 15 entries
LAB_SQ: Lab = (20.0, 0.0, 0.0, 0.0)
assert lab_of(SQ) == LAB_SQ


def r6_member(F: float, I_idx: float, cf: float) -> Combo:
    """R6 member at tau = 0: sco = k = 1 when c_f > 0, the canonical 0 when c_f = 0 (B.3) [E01]."""
    on = 1.0 if cf > 0 else 0.0
    return mk_combo((float(F), float(I_idx), float(cf), on), V0_VS, k=on)


# Policy set R6 in the B.3 order (first-appearance order of every tie rule) [E01]
R6: list[Combo] = ([SQ, r6_member(30, 1, 0)] + [r6_member(30, 1, c) for c in (2, 4, 5, 6, 7, 8)]
                   + [r6_member(30, 0, 0)] + [r6_member(30, 0, c) for c in (2, 4, 5, 6, 7, 8)])
assert len(R6) == 15 and len(set(R6)) == 15 and R6[0] == SQ
# [F10] M16 = F30_I1_cf4_sc1_k1_rm2: H1 with launch reserve Rm = 2; its tau is tau*(M04) (not bisected)
M16: Combo = mk_combo((30.0, 1.0, 4.0, 1.0), V0_VS, rm=2.0, k=1.0)
R7: list[Combo] = R6 + [M16]
assert len(R7) == 16 and len(set(R7)) == 16
M_IDS = [f"M{i + 1:02d}" for i in range(16)]
H1: Combo = R6[3]  # M04 F30_I1_cf4_sc1_k1
H1R: Combo = M16  # [F11] C5 member H1R
H2: Combo = R6[14]  # M15 F30_I0_cf8_sc1_k1
M05: Combo = R6[4]
M09: Combo = R6[8]
R6_I1: list[Combo] = [c for c in R6 if c[3] == 1.0]
R6_CFP: list[Combo] = [c for c in R6 if c[4] > 0]
assert len(R6_I1) == 7 and len(R6_CFP) == 12 and R6_I1 == R6[1:8]
R7_I1: list[Combo] = R6_I1 + [M16]  # [F11] 8 members
R7_CFP: list[Combo] = R6_CFP + [M16]  # [F11] 13 members
assert len(R7_I1) == 8 and len(R7_CFP) == 13
C5: list[Combo] = [SQ, H1, M16, M05, R6[14]]  # [F11] SQ, H1, H1R, M05, H2
TWIN_BASES: list[Combo] = [H1, M05, H2]  # TW(y) for y in {M04, M05, M15} (B.9)


def with_rg(y: Combo, rg: float, moe: float = 0.0, s: float = 0.0) -> Combo:
    return y[:12] + (float(rg), float(moe), float(s))  # type: ignore[return-value]  # [H01]


def twin_rg0(y: Combo) -> Combo:
    """[G06, H01] base(x) = x with rg = moe = s = 0: the rg = 0 twin."""
    return with_rg(y, 0.0)


def with_s(y: Combo, s: float) -> Combo:
    """[H07] the combo at surcharge s (index 14)."""
    return y[:14] + (float(s),)  # type: ignore[return-value]


def s_zero(y: Combo) -> Combo:
    """[H01] the member key of a run combo: tau = 0 and s -> FUNDED for RV9 (rg = 1 with s > 0 or moe = 1), else 0."""
    funded = y[12] == 1.0 and (y[14] != 0.0 or y[13] == 1.0)
    return y[:1] + (0.0,) + y[2:14] + ((FUNDED if funded else 0.0),)  # type: ignore[return-value]


# [G06] D.6 RG1 (rg = 1, every other lever as the twin) and R8 = R7 + RG1 (23 members, iter_008 ids M17-M23)
RG1_BASES: list[Combo] = [R6[0], R6[3], R6[4], R6[5], R6[6], R6[7], R6[14]]  # M01, M04, M05, M06, M07, M08, M15
RG1: list[Combo] = [with_rg(y, 1.0) for y in RG1_BASES]
R8: list[Combo] = R7 + RG1
assert len(R8) == 23 and len(set(R8)) == 23
M_IDS8 = [f"M{i + 1:02d}" for i in range(23)]
RG1_I1: list[Combo] = [c for c in RG1 if c[3] == 1.0]
RG1_I0: list[Combo] = [c for c in RG1 if c[3] == 0.0]
assert len(RG1_I1) == 5 and len(RG1_I0) == 2
SQg: Combo = RG1[0]  # M17
H1g: Combo = RG1[1]  # M18
H2g: Combo = RG1[6]  # M23
C12: list[Combo] = [SQ, SQg, H1, H1g, R6[4], RG1[2], R6[5], RG1[3], R6[6], RG1[4], H2, H2g]  # [G07] the owner's 12
# [H01] E.3 R9 = R8 minus M03 (F30_I1_cf2) and M10 (F30_I0_cf2), then RV9 = funded variants of Y9 = {M06, M07, M08, M15}:
#   y^F = (rg 1, moe 0, s*), y^M = (rg 1, moe 1, s*). Members are keyed at s = 0 (s_zero); s* is set by Tier S.
M03: Combo = R6[2]
M10: Combo = R6[9]
Y9: list[Combo] = [R6[5], R6[6], R6[7], R6[14]]  # M06, M07, M08, M15
FUNDED = -1.0  # [H01] member-key marker at index 14 for RV9 (s = s* is substituted by ex(); never run with s < 0)
RV9: list[Combo] = [with_rg(y, 1.0, m, FUNDED) for y in Y9 for m in (0.0, 1.0)]  # M24..M31
R9: list[Combo] = [c for c in R8 if c not in (M03, M10)] + RV9
assert len(R9) == 29 and len(set(R9)) == 29
R9_KEYS = set(R9) | {M03, M10}  # [H01] lever-discipline key set (M03/M10 kept only so iter_008-parity tests can run them)
M_IDS9: dict[Combo, str] = {c: M_IDS8[R8.index(c)] for c in R8 if c in R9}
M_IDS9.update({c: f"M{24 + i:02d}" for i, c in enumerate(RV9)})
RV9_I1: list[Combo] = [c for c in RV9 if c[3] == 1.0]
RV9_I0: list[Combo] = [c for c in RV9 if c[3] == 0.0]
assert len(RV9_I1) == 6 and len(RV9_I0) == 2
P9: list[Combo] = [SQ] + Y9 + [RG1[3], RG1[4], RG1[5], RG1[6]] + RV9  # [H03] payer enumeration set (17)
Q9: list[Combo] = P9[1:]  # [H10] cut-depth cliff set (16)
K9: list[Combo] = [RG1[0], RG1[1], RG1[2]]  # M17, M18, M19 (rg = 1 outside P9) [H06]
assert len(P9) == 17 and len(Q9) == 16
# [I09] F.6 policy set R10 (11 members T01-T11): SQ; F30 regression anchors T02 = M07, T03 = M08 (single tau evaluation at the
#   iter_009 tau*); funded F30 anchors T04 = T02^F, T05 = T02^M; F35 members T06 = F35_I1_cf7, T07 = F35_I1_cf8 (tau bisected, I08)
#   and their funded variants T08 = T06^F, T09 = T06^M, T10 = T07^F, T11 = T07^M. Members are keyed at tau = 0 and s -> FUNDED.
T02: Combo = R6[6]
T03: Combo = R6[7]
T06: Combo = r6_member(35, 1, 7)
T07: Combo = r6_member(35, 1, 8)
T04, T05 = with_rg(T02, 1.0, 0.0, FUNDED), with_rg(T02, 1.0, 1.0, FUNDED)
T08, T09 = with_rg(T06, 1.0, 0.0, FUNDED), with_rg(T06, 1.0, 1.0, FUNDED)
T10, T11 = with_rg(T07, 1.0, 0.0, FUNDED), with_rg(T07, 1.0, 1.0, FUNDED)
R10: list[Combo] = [SQ, T02, T03, T04, T05, T06, T07, T08, T09, T10, T11]
assert len(R10) == 11 and len(set(R10)) == 11
T_IDS: dict[Combo, str] = {c: f"T{i + 1:02d}" for i, c in enumerate(R10)}
RV10: list[Combo] = [T04, T05, T08, T09, T10, T11]
R10c: list[Combo] = [SQ, T02, T03, T06, T07]
R10_KEYS = set(R10) | {c[:14] + (0.0,) for c in RV10}  # [I09] lever-discipline key set
R10c_I1: list[Combo] = [T02, T03, T06, T07]
P10: list[Combo] = R10c_I1 + RV10  # [I05] payer enumeration set (10)
Y10: list[Combo] = [T02, T06, T07]  # CLAIM-49/50 subjects
VF10: dict[Combo, Combo] = {T02: T04, T06: T08, T07: T10}
VM10: dict[Combo, Combo] = {T02: T05, T06: T09, T07: T11}
W10: dict[Combo, float] = {T02: 0.0135063, T03: 0.0146535}  # [I08] iter_009 tau* of the regression anchors (n_eval = 1)
P10_REF: dict[Combo, str] = {T02: "1.3068", T03: "1.1515"}  # iter_009 printed P(tau*) the anchors must reproduce
TAU_BISECT10: list[Combo] = [T06, T07]
ACT_SCS = ("SC_MCD_CUT", "SC_MCD_CUT20", "SC_IDX_SUSPEND", "SC_IDX_SUSPEND_CUT", "SC_MCD_CUT_SIG20")  # [G04] activating
# [H02] E.4 payer menu Omega = {1.0, 0.9, 0.8, 0.7} x {none, 36, 60} -> scenario; the 0.6 stress beyond the menu
MENU: dict[tuple[float, int], str] = {
    (1.0, -1): "SC_CENTRAL", (0.9, -1): "SC_MCD_CUT", (0.8, -1): "SC_MCD_CUT20", (0.7, -1): "SC_MCD_CUT30",
    (1.0, 60): "SC_IDX_SUSPEND", (0.9, 60): "SC_IDX_SUSPEND_CUT", (0.8, 60): "SC_IDX_SUSPEND_CUT20", (0.7, 60): "SC_IDX_SUSPEND_CUT30",
    (1.0, 36): "SC_IDX_SUSPEND36", (0.9, 36): "SC_IDX_SUSPEND36_CUT", (0.8, 36): "SC_IDX_SUSPEND36_CUT20",
    (0.7, 36): "SC_IDX_SUSPEND36_CUT30",
}
MENU_SC = {v: k for k, v in MENU.items()}
STRESS40 = "SC_IDX_SUSPEND36_CUT40"  # (0.6, 36)
NEW_MENU_SCS = ("SC_MCD_CUT30", "SC_IDX_SUSPEND36", "SC_IDX_SUSPEND36_CUT", "SC_IDX_SUSPEND36_CUT20", "SC_IDX_SUSPEND36_CUT30",
                "SC_IDX_SUSPEND_CUT20", "SC_IDX_SUSPEND_CUT30")
SC_CUT_SUSP: dict[str, tuple[float, int]] = dict(MENU_SC)
SC_CUT_SUSP.update({"SC_MCD_CUT_SIG20": (0.9, -1), STRESS40: (0.6, 36)})
ACT9 = tuple(v for k, v in MENU.items() if v != "SC_CENTRAL") + ("SC_MCD_CUT_SIG20",)  # [H02] K3s set (12)
assert len(ACT9) == 12
ACT_ALL9 = ACT9 + (STRESS40,)  # scenarios in which the credit can activate
# [I05] iter_010 payer menu Omega10 = {1.0, 0.9, 0.8, 0.7, 0.6, 0.5} x {none, 60, 36} (18 rate options) plus the two
#   authorization cuts SC_AUTH_CUT (0.85) and SC_AUTH_CUT95 (0.95) at t = 60 (20 options). The 0.6 and 0.5 rate options are new
#   scenarios except (0.6, 36), which keeps iter_009's name SC_IDX_SUSPEND36_CUT40.
MENU10: dict[tuple[float, int], str] = dict(MENU)
MENU10.update({
    (0.6, -1): "SC_MCD_CUT40", (0.5, -1): "SC_MCD_CUT50", (0.6, 60): "SC_IDX_SUSPEND_CUT40", (0.5, 60): "SC_IDX_SUSPEND_CUT50",
    (0.6, 36): STRESS40, (0.5, 36): "SC_IDX_SUSPEND36_CUT50",
})
assert len(MENU10) == 18
MENU10_SC = {v: k for k, v in MENU10.items()}
NEW_MENU10_SCS = ("SC_MCD_CUT40", "SC_MCD_CUT50", "SC_IDX_SUSPEND_CUT40", "SC_IDX_SUSPEND_CUT50", "SC_IDX_SUSPEND36_CUT50")
AUTH_MENU = ("SC_AUTH_CUT", "SC_AUTH_CUT95")  # [I05] hour-cut options (onset 60): the credit does not activate there
# [I06] episode-correlated avoidance: eps_av = 0.9 and h_dom = 0.002 from t = 36, with the 0.7 cut (no suspension / suspended at 36)
AVOID_EP_SCS = ("SC_AVOID_CUT30", "SC_AVOID_IDX_SUSPEND36_CUT30")
AVOID_EP_MENU = {"SC_AVOID_CUT30": (0.7, -1), "SC_AVOID_IDX_SUSPEND36_CUT30": (0.7, 36)}
# [I05, I06] ACT10 (the K3s and TRP set) = the 17 rate options other than SC_CENTRAL, SC_MCD_CUT_SIG20 and the two
#   episode-correlated avoidance scenarios (20 scenarios); the credit activates in every one of them and in no other scenario.
ACT10 = tuple(v for k, v in MENU10.items() if v != "SC_CENTRAL") + ("SC_MCD_CUT_SIG20",) + AVOID_EP_SCS
assert len(ACT10) == 20 and len(set(ACT10)) == 20
LEVY_CAP = 0.05 / (2.0 * 0.9)  # [I04] joint cap tau + s <= 0.05/(2*0.9) = 0.02777..., the revenue-maximising levy at eps_av = 0.9
SC_CUT_SUSP.update(MENU10_SC)  # [I05] (iter_009 values unchanged; new options added)
SC_CUT_SUSP.update(AVOID_EP_MENU)  # [I06]
# [H02] I_idx = 0 reuse: a suspension option equals the option with the same cut and no suspension
I0_SUSP_REUSE = {"SC_IDX_SUSPEND36": "SC_CENTRAL", "SC_IDX_SUSPEND36_CUT": "SC_MCD_CUT", "SC_IDX_SUSPEND36_CUT20": "SC_MCD_CUT20",
                 "SC_IDX_SUSPEND36_CUT30": "SC_MCD_CUT30", "SC_IDX_SUSPEND_CUT20": "SC_MCD_CUT20",
                 "SC_IDX_SUSPEND_CUT30": "SC_MCD_CUT30"}
TRCAP = 0.50  # [H04] MoE transfer-ratio cap on the credit's cut part
TIER_G_ALL = ("SC_MCD_CUT", "SC_MCD_CUT20", "SC_MCD_CUT_SIG20")  # [G06] RG1 executed here
TIER_G_I1 = ("SC_IDX_SUSPEND", "SC_IDX_SUSPEND_CUT")  # [G06] RG1_I1 executed here
# [G03] D.4 pairable scenarios (only differences from SC_CENTRAL start at an onset step >= 24)
PAIR_SCS = ("SC_PAD30", "SC_NO_BACKSTOP", "SC_REPEAL", "SC_PLANNING", "SC_PANDEMIC", "SC_MCD_CUT", "SC_MCD_CUT20",
            "SC_IDX_SUSPEND_CUT", "SC_GRAY_SHOCK", "SC_OUTSIDE", "SC_GRAY_PLATFORM", "SC_IP_OUTAGE", "SC_ASSET",
            "SC_IDX_SUSPEND", "SC_AUTH_CUT", "SC_AUTH_CUT95") + NEW_MENU_SCS + (STRESS40,)  # [H02] the eight new are pairable
PAIR_SCS = PAIR_SCS + NEW_MENU10_SCS + AVOID_EP_SCS  # [I05, I06] PAIR10 (31 scenarios)
assert len(PAIR_SCS) == 31

BURN_IN_STEPS = 24
N_H = 2000
H_A = 140.0
N_MONTHS_EVAL = STEPS - BURN_IN_STEPS  # 120

# Hard invariants (spec section 1); checked against the dataset at load time ([CODE hard constants]).
R_BASE_0 = 45.24
R_IPB_0 = 39.64
MW = 21.30
B_MED = 23.18
OCC_MED = np.array([18.82, 21.26, 25.00])
OCC_EMP = np.array([49190.0, 30470.0, 16530.0])
P_GRAY_LO = 0.8 * B_MED  # 18.544
P_GRAY_HI = 2.4 * B_MED  # 55.632 [C13]
INDEX_GROWTH_CAP = 1.05
PU0 = 45.24  # [F01] objective_unmet_need_shadow_price_usd_per_hour (t = 0 value, indexed by (1 + d_r)^floor(t/12))
K8_FLOOR = {"K8a": 0.80, "K8b": 0.80, "K8c": 0.75}  # [F06] tiered agency-only access floors
AUTH_SCS = ("SC_AUTH_CUT", "SC_AUTH_CUT95")  # [F03] CLAIM-38 / G38 scenarios
CREDIT_CAP = 8.00  # [F07] hard cap on the realized credit per credited agency hour (USD/h)
PR_REPL = 23.18  # [G02] objective_informal_replacement_opportunity_cost_usd_per_hour (flat over t)
RG_CAP_FRAC = 0.30  # [G04] own cap GC_t = 0.30*rbu_t

# Tier C scenarios on R (spec section 14, 17 scenarios) [D15, D26, D27, D34]
TIER_C_R = [
    "SC_VENDOR", "SC_CH2", "SC_CH3", "SC_GRAY_HIGH", "SC_GRAY_SHOCK", "SC_ASSET", "SC_AVOID", "SC_PANDEMIC", "SC_MCD_CUT",
    "SC_OUTSIDE", "SC_CHURN_HIGH", "SC_GRAY_PLATFORM", "SC_IP_OUTAGE", "SC_NO_EFFICACY",
    "SC_MCD_CUT20", "SC_AUTH_CUT", "SC_AUTH_CUT95", "SC_PLANNING",
]
assert len(TIER_C_R) == 18  # [F03] SC_AUTH_CUT95 added
TIER_C_I1 = ["SC_IDX_SUSPEND", "SC_IDX_SUSPEND_CUT", "SC_PAD30"]
TIER_C_RP = ["SC_NO_BACKSTOP", "SC_REPEAL"]  # run on R+ (members with tau* > 0) [D10, D11]
REUSE_I0 = {"SC_IDX_SUSPEND": "SC_CENTRAL", "SC_IDX_SUSPEND_CUT": "SC_MCD_CUT", "SC_PAD30": "SC_CENTRAL"}
ALL_SCENARIOS = (["SC_CENTRAL"] + TIER_C_R + TIER_C_I1 + TIER_C_RP
                 + ["SC_COLLUSION", "SC_MCD_CUT_SIG20", "SC_SIG0_CHECK"] + list(NEW_MENU_SCS) + [STRESS40]  # [H02]
                 + list(NEW_MENU10_SCS) + list(AVOID_EP_SCS) + ["SC_SNS06"])  # [I05, I06, I13]  # [E14] (SC_CAP_GAMING, SC_CH3_COPAY0, SC_BILL_INFLATE retired)
assert set(ALL_SCENARIOS) == {s["name"] for s in _SPEC["scenarios"]}, sorted({s["name"] for s in _SPEC["scenarios"]})
# Scenarios without an SQ run: only J_ref is reported [D10, D31, D32].
NO_SQ_SCENARIOS = {"SC_NO_BACKSTOP", "SC_REPEAL", "SC_COLLUSION", "SC_SIG0_CHECK"}
# Calibration status taken from SC_CENTRAL (spec section 9); SC_COLLUSION has its own (applies from t = 0).
CAL_FROM_CENTRAL = (("SC_AVOID", "SC_NO_BACKSTOP", "SC_REPEAL") + NEW_MENU_SCS + (STRESS40,) + NEW_MENU10_SCS
                    + AVOID_EP_SCS)  # [H02, I05, I06] menu and episode-avoidance scenarios inherit SC_CENTRAL's flags

VENDOR_PRICE_ARMS = np.arange(100.0, 1000.0 + 1e-9, 50.0)  # 19 arms
VENDOR_FR_ARMS = np.array([0.0, 0.25, 0.5, 1.0])
VENDOR_REBATE_ARMS = np.array([0.0, 0.5, 1.0])
VENDOR_ADDON_ARMS = np.array([0.0, 50.0, 100.0])  # [C25]
VENDOR_SCREEN_ARMS = np.array([0.0, 1.0])  # [C25]
AGENCY_ARMS = np.round(np.arange(0.05, 0.401, 0.05), 4)  # 8 markup arms
PAD_ARMS = np.array([0.0, 0.1, 0.2, 0.3])  # [C06]
WH_ARMS = np.array([0.0, 0.10, 0.20])  # [C24]
BI_ARMS = np.array([0.0, 0.05, 0.10, 0.20])  # billing-inflation arms (A111) [D32]

# Care modes
MODE_AG, MODE_AG_R, MODE_INF, MODE_INF_R, MODE_GRAY, MODE_MCD, MODE_NONE = range(7)
N_MODES = 7
# Aide sectors
SEC_AGENCY, SEC_IP, SEC_GRAY, SEC_OUTSIDE = 0, 1, 2, 3
SEC_GONE = -1  # separated or removed (never returns)

STREAMS = [
    "population", "aides", "demography", "aide_choice", "hh_choice", "pooling", "matching", "settlement",
    "raas", "shocks", "vendor_bandit", "agency_bandit", "fraud", "audit", "gifting", "domicile",
]

SHAPLEY_W: dict[int, np.ndarray] = {}
for _n in range(2, 5):
    SHAPLEY_W[_n] = np.array(
        [math.factorial(_k) * math.factorial(_n - _k - 1) / math.factorial(_n) for _k in range(_n)]
    )


def stream_rngs(seed: int) -> dict[str, np.random.Generator]:
    """Named common-random-number streams numpy.random.default_rng([seed, k]), k = 0..15 (spec section 12).

    The appended streams 16..20 [C20] are created where they are used: aide_exit [seed, 16, t], aide_entry [seed, 17, t],
    entrant_attr [seed, 18, e], agency_audit [seed, 19] and verification [seed, 20]; [D19] adds 21 hh_traits [seed, 21]
    (sequential: u_conv then u_sd per created household); [D37] adds 22 hh_traits2 [seed, 22] (u_acc then u_gift2 per created
    household), 23 agency_infl_bandit [seed, 23] (explore then arm uniform per agency or zone and decision month) and
    24 billing_audit [seed, 24] (one uniform per agency and audit month)."""
    out = {name: np.random.default_rng([int(seed), k]) for k, name in enumerate(STREAMS)}
    out["agency_audit"] = np.random.default_rng([int(seed), 19])
    out["verification"] = np.random.default_rng([int(seed), 20])
    out["hh_traits"] = np.random.default_rng([int(seed), 21])
    out["hh_traits2"] = np.random.default_rng([int(seed), 22])
    out["agency_infl_bandit"] = np.random.default_rng([int(seed), 23])
    out["billing_audit"] = np.random.default_rng([int(seed), 24])
    return out




# =====================================================================================================
# Geometry and data
# =====================================================================================================
def haversine_km_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def haversine_km_matrix(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0
    p1 = np.radians(lat1)[:, None]
    p2 = np.radians(lat2)[None, :]
    dp = p2 - p1
    dl = np.radians(lon2)[None, :] - np.radians(lon1)[:, None]
    a = np.sin(dp * 0.5) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl * 0.5) ** 2
    return 2.0 * r * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def jitter_lat_lon(lat: np.ndarray, lon: np.ndarray, sd_km: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    dy_km = rng.normal(0.0, sd_km, size=len(lat))
    dx_km = rng.normal(0.0, sd_km, size=len(lon))
    return lat + dy_km / 111.32, lon + dx_km / (111.32 * np.cos(np.radians(lat)))


def compute_territories(lat: np.ndarray, lon: np.ndarray, z_count: int = 5) -> np.ndarray:
    """Equirectangular projection at lat 47.5 and k-means (k-means++ init, RNG seed 0), unchanged from iter_001."""
    r = 6371.0
    x = r * np.radians(lon) * math.cos(math.radians(47.5))
    y = r * np.radians(lat)
    pts = np.column_stack([x, y])
    rng = np.random.default_rng(0)
    n = len(pts)
    centers = np.empty((z_count, 2))
    centers[0] = pts[int(rng.integers(0, n))]
    for k in range(1, z_count):
        d2 = np.min(np.sum((pts[:, None, :] - centers[None, :k, :]) ** 2, axis=2), axis=1)
        centers[k] = pts[int(rng.choice(n, p=d2 / d2.sum()))]
    labels = np.full(n, -1, dtype=np.int64)
    for _ in range(100):
        d2 = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(z_count):
            mask = labels == k
            if mask.any():
                centers[k] = pts[mask].mean(axis=0)
    return labels


@dataclass(frozen=True)
class TractData:
    n_all: int
    lat_all: np.ndarray
    lon_all: np.ndarray
    income_all: np.ndarray
    zone_all: np.ndarray
    city_all: np.ndarray
    income65_valid: np.ndarray
    lat65_valid: np.ndarray
    lon65_valid: np.ndarray
    zone65_valid: np.ndarray
    city65_valid: np.ndarray  # Seattle flag of the household tract (family-IP wage floor city_h) [D05]


def load_tract_data() -> TractData:
    """Load tracts and assert [CODE H1 fidelity] and [CODE hard constants] against the dataset columns."""
    df = pd.read_parquet(DATASET_PATH)
    lat_all = df["lat"].to_numpy(dtype=np.float64)
    lon_all = df["lon"].to_numpy(dtype=np.float64)
    income_all = df["median_hh_income_all_usd"].to_numpy(dtype=np.float64)
    inc65 = df["median_hh_income_65plus_usd"].to_numpy(dtype=np.float64)
    zone_all = compute_territories(lat_all, lon_all, 5)
    tract_num = df["geoid"].astype(str).str[5:].astype(int).to_numpy() / 100.0
    city_all = (tract_num < 122.0).astype(np.int64)
    assert int(city_all.sum()) == 177, f"[CODE H1 fidelity] Seattle flag selects {int(city_all.sum())} tracts"
    valid = ~np.isnan(inc65)
    inc_v = inc65[valid]
    assert len(inc_v) == 431, "[CODE H1 fidelity] expected 431 non-null tracts"
    assert abs(float(np.median(inc_v)) - 80938.0) <= 1.0, "[CODE H1 fidelity] median"
    assert abs(float(np.percentile(inc_v, 90)) - 131198.0) <= 1.0, "[CODE H1 fidelity] p90"
    # [CODE hard constants]: the dataset carries the hard invariants used as constants here.
    for col, val in [
        ("wa_hca_personal_care_rate_usd_per_hour", R_BASE_0),
        ("wa_ip_cde_personal_care_rate_usd_per_hour", R_IPB_0),
        ("seattle_min_wage_2026_usd_per_hour", MW),
        ("oews2025_hhpca_31_1120_median_usd_per_hour", B_MED),
        ("oews2025_fast_food_35_3023_median_usd_per_hour", OCC_MED[0]),
        ("oews2025_cashiers_41_2011_median_usd_per_hour", OCC_MED[1]),
        ("oews2025_nursing_assistants_31_1131_median_usd_per_hour", OCC_MED[2]),
    ]:
        assert np.allclose(df[col].to_numpy(dtype=np.float64), val, atol=0.0), f"[CODE hard constants] {col}"
    return TractData(
        n_all=len(df), lat_all=lat_all, lon_all=lon_all, income_all=income_all, zone_all=zone_all,
        city_all=city_all, income65_valid=inc_v, lat65_valid=lat_all[valid], lon65_valid=lon_all[valid],
        zone65_valid=zone_all[valid], city65_valid=city_all[valid].astype(np.float64),
    )


# =====================================================================================================
# Priors and assumption register
# =====================================================================================================
def p1_c_care(u: float | np.ndarray) -> float | np.ndarray:
    """P1 inverse CDF through (0, 63333.33), (0.5, 102960), (0.9, 113000), (1, 172500)."""
    return np.interp(u, [0.0, 0.5, 0.9, 1.0], [63333.33, 102960.0, 113000.0, 172500.0])


_P2_MU = math.log(250.0)
_P2_SIGMA = 0.45865
_P2_LO = norm.cdf((math.log(50.0) - _P2_MU) / _P2_SIGMA)
_P2_HI = norm.cdf((math.log(1000.0) - _P2_MU) / _P2_SIGMA)


def p2_p_r0(u: float | np.ndarray) -> float | np.ndarray:
    """P2 lognormal(ln 250, 0.45865) truncated to [50, 1000] (inverse CDF of the truncated law = resampling law)."""
    uu = _P2_LO + np.asarray(u, dtype=np.float64) * (_P2_HI - _P2_LO)
    out = np.exp(_P2_MU + _P2_SIGMA * norm.ppf(uu))
    return float(out) if np.ndim(u) == 0 else out


def p4_aide_wage(u: np.ndarray) -> np.ndarray:
    return np.interp(u, [0.0, 0.5, 0.9, 1.0], [19.32, 23.18, 25.82, 25.82])


# Seed-level continuous quantities in the order of spec sections 2 and 12 for iter_002 (LHS stratified, one u per seed),
# then the iter_003 quantities APPENDED in the order A78..A85 [C20].
LHS_QUANTITIES_002: list[str] = [
    "C_care", "p_R0", "s_tgt",  # section 2: P1, P2, P6
    "sigma_w", "jitter_sd_km", "x_a04", "M_W", "rho_yw", "heq_prob", "init_need_prob", "f_adl_1", "f_adl_2",
    "fam_prob", "q_inf", "chi_fam", "theta_med", "theta_inc_n2", "review_prob", "slack", "onset_haz", "prog_haz",
    "m0", "eta", "beta_ben", "mu_g", "pi_det", "pen_h", "pen_w", "c_full", "psi", "kappa_alert", "q_sub", "a0",
    "a1", "a2", "pf", "y_lo", "ex", "eps_av", "a_lim", "pna", "m_min", "v_km", "r_pool", "r_max", "w_nat90",
    "c_live", "alpha_q", "lambda_a", "o_hr_bar", "d_r", "sh_ip", "q_gray", "p_gift", "h_dom",
]
LHS_QUANTITIES_NEW: list[str] = ["p_aud", "sns", "h_avg", "nh_mult", "gamma_ret", "gamma_ent", "q_ver", "q_reb"]
# iter_004 appends A93 phi_conv, A94 sdir, A95 kc, A96 e_sp (in this order), then the ell_cert permutation [D19].
LHS_QUANTITIES_004: list[str] = ["phi_conv", "sdir", "kc", "e_sp"]
# iter_005 appends A105 sig_acc, A106 e_conv, A107 b_up, A108 s_pub (in this order) after the ell_cert permutation [D37].
LHS_QUANTITIES_005: list[str] = ["sig_acc", "e_conv", "b_up", "s_pub"]


def build_lhs_table(include_new: bool = True, include_004: bool = True, include_005: bool = True) -> dict[int, dict[str, float]]:
    """4 LHS blocks of 16 seeds; block b uses numpy.random.default_rng(20260 + b) (spec section 12).

    Draw order per block: the iter_002 quantities, the iter_002 D_mcd permutation, the appended iter_003 quantities
    A78..A85, then [D19] the appended iter_004 quantities A93..A96 and the ell_cert permutation, then [D37] the appended
    iter_005 quantities A105..A108, so every earlier draw (D_mcd and ell_cert included) keeps its value (append-only LHS)."""
    table: dict[int, dict[str, float]] = {}
    for b, block in enumerate(SEED_BLOCKS, start=1):
        rng = np.random.default_rng(20260 + b)
        cols: dict[str, np.ndarray] = {}
        for q in LHS_QUANTITIES_002:
            perm = rng.permutation(16)
            cols[q] = (perm + rng.random(16)) / 16.0
        d_mcd = np.array([1] * 5 + [2] * 6 + [3] * 5, dtype=np.int64)
        d_mcd = rng.permutation(d_mcd)
        ell = None
        if include_new:
            for q in LHS_QUANTITIES_NEW:
                perm = rng.permutation(16)
                cols[q] = (perm + rng.random(16)) / 16.0
            if include_004:
                for q in LHS_QUANTITIES_004:
                    perm = rng.permutation(16)
                    cols[q] = (perm + rng.random(16)) / 16.0
                ell = rng.permutation(np.array([1] * 4 + [2] * 4 + [3] * 4 + [4] * 4, dtype=np.int64))
                if include_005:
                    for q in LHS_QUANTITIES_005:
                        perm = rng.permutation(16)
                        cols[q] = (perm + rng.random(16)) / 16.0
        for i, seed in enumerate(block):
            row = {q: float(cols[q][i]) for q in cols}
            row["d_mcd"] = float(d_mcd[i])
            if ell is not None:
                row["ell_cert"] = float(ell[i])
            table[seed] = row
    return table


def _lin(u: float, lo: float, hi: float) -> float:
    return lo + u * (hi - lo)


@dataclass(frozen=True)
class Params:
    seed: int
    scenario: str
    C_care: float
    p_R0: float
    s_tgt: float
    sigma_w: float
    jitter_sd_km: float
    x_a04: float
    M_W: float
    rho_yw: float
    heq_prob: float
    init_need_prob: float
    f_adl_1: float
    f_adl_2: float
    fam_prob: float
    q_inf: float
    chi_fam: float
    theta_med: float
    theta_inc_n2: float
    review_prob: float
    slack: float
    onset_haz: float
    prog_haz: float
    m0: float
    eta: float
    beta_ben: float
    mu_g: float
    pi_det: float
    pen_h: float
    pen_w: float
    c_full: float
    psi: float
    kappa_alert: float
    q_sub: float
    a0: float
    a1: float
    a2: float
    pf: float
    y_lo: float
    ex: float
    eps_av: float
    a_lim: float
    d_mcd: int
    pna: float
    m_min: float
    v_km: float
    r_pool: float
    r_max: float
    w_nat90: float
    c_live: float
    alpha_q: float
    lambda_a: float
    o_hr_bar: float
    d_r: float
    sh_ip: float
    q_gray: float
    p_gift: float
    h_dom: float
    copay: float
    s_h_alt_beta: bool
    # iter_003 appended assumption-register quantities (A78-A85)
    p_aud: float
    sns: float
    h_avg: float
    nh_mult: float
    gamma_ret: float
    gamma_ent: float
    q_ver: float
    q_reb: float
    # iter_004 appended assumption-register quantities (A93-A97) [D19]
    phi_conv: float
    sdir: float
    kc: float
    e_sp: float
    ell_cert: int
    # iter_005 appended assumption-register quantities (A105-A108) [D37]
    sig_acc: float = 0.0
    sig_acc_lhs: float = 0.0  # [E14] the seed's LHS draw of sig_acc (differs from sig_acc only in SC_MCD_CUT_SIG20 / SC_SIG0_CHECK)
    e_conv: float = 0.0
    b_up: float = 0.0
    s_pub: float = 0.0
    # scenario shocks
    collusion: bool = False
    mcd_cut_mult: float = 1.0  # M_rcut for t >= mcd_cut_onset: 0.9 (SC_MCD_CUT, SC_IDX_SUSPEND_CUT), 0.8 (SC_MCD_CUT20) [D26]
    auth_cut_onset: int = -1  # SC_AUTH_CUT: M_auth_t = 0.85 for t >= 60 [D27]
    auth_cut_mult: float = 1.0  # [F03] 0.85 (SC_AUTH_CUT) or 0.95 (SC_AUTH_CUT95) from onset
    planning: bool = False  # SC_PLANNING [D34]
    bill_inflate: bool = False  # SC_BILL_INFLATE: bi = 0.10*act [D32]
    pi_det_mult_onset: int = -1
    gray_removal_step: int = -1
    asset_step: int = -1
    eps_av_shock: float = -1.0
    avoid_onset: int = -1
    h_dom_shock: float = -1.0  # [I06] episode-correlated domicile-exit hazard (0.002 from h_dom_onset); -1 = the seed's h_dom
    h_dom_onset: int = -1
    pandemic: bool = False
    c_full_shock_onset: int = -1
    mcd_cut_onset: int = -1
    outside_onset: int = -1
    idx_suspend_onset: int = -1
    pad_forced: bool = False
    gray_platform_onset: int = -1
    cap_gaming: bool = False
    ip_outage: bool = False  # SC_IP_OUTAGE: M_ip_t = 0.5 for t = 48..53 [D07]
    backstop_off_onset: int = -1  # SC_NO_BACKSTOP / SC_REPEAL: bs = 0 for t >= 24 [D10]
    repeal_onset: int = -1  # SC_REPEAL: tau_t = 0 for t >= 60 [D11]
    # constants (spec section 12)
    y_hi: float = 80938.0
    c_floor: float = 500.0
    t_rem: float = 120.0
    switching_cost_aide: float = 300.0
    c_km: float = 0.67
    trips_per_month: float = 20.0
    lambda_p: float = 10.0
    bandit_eps: float = 0.10
    bandit_lr: float = 0.30
    omega: float = 0.75
    audit_p: float = 0.10


def get_params(seed: int, scenario: str, lhs: dict[int, dict[str, float]]) -> Params:
    """Map LHS unit quantiles to the seed's parameters; scenario-fixed values replace LHS draws (spec 9, 12)."""
    u = lhs[seed]
    sc = scenario
    vendor_like = sc == "SC_VENDOR"
    ch3_like = sc in ("SC_CH3", "SC_CH3_COPAY0")
    if vendor_like:
        theta_med, c_full, psi, kappa_alert, pf = 0.2, _lin(u["c_full"], 100.0, 250.0), 1.0, 0.0, 0.02
    elif sc == "SC_CH2":
        theta_med = _lin(u["theta_med"], 0.1, 2.0)
        c_full = _lin(u["c_full"], 150.0, 700.0)
        psi, kappa_alert = 0.0, _lin(u["kappa_alert"], 1.0, 6.0)
        pf = _lin(u["pf"], 0.02, 0.08)
    elif ch3_like:
        theta_med, c_full, pf = 2.0, _lin(u["c_full"], 400.0, 900.0), 0.08
        psi, kappa_alert = _lin(u["psi"], 0.0, 1.0), _lin(u["kappa_alert"], 0.0, 4.0)
    else:
        theta_med = _lin(u["theta_med"], 0.1, 2.0)
        c_full = _lin(u["c_full"], 150.0, 700.0)
        psi, kappa_alert = _lin(u["psi"], 0.0, 1.0), _lin(u["kappa_alert"], 0.0, 4.0)
        pf = _lin(u["pf"], 0.02, 0.08)
    no_eff = sc == "SC_NO_EFFICACY"  # a2 = 0 and q_sub = 0.6 for every seed [D14]
    s_tgt = _lin(u["s_tgt"], 0.40, 0.60) if sc == "SC_GRAY_HIGH" else _lin(u["s_tgt"], 0.2187, 0.40)
    h_dom = 0.002 if sc == "SC_AVOID" else _lin(u["h_dom"], 0.0, 0.002)
    return Params(
        seed=seed, scenario=sc,
        C_care=float(p1_c_care(u["C_care"])), p_R0=float(p2_p_r0(u["p_R0"])), s_tgt=s_tgt,
        sigma_w=_lin(u["sigma_w"], 0.5, 0.8), jitter_sd_km=_lin(u["jitter_sd_km"], 0.3, 0.8),
        x_a04=_lin(u["x_a04"], 0.5, 1.5), M_W=_lin(u["M_W"], 250000.0, 450000.0), rho_yw=_lin(u["rho_yw"], 0.4, 0.7),
        heq_prob=_lin(u["heq_prob"], 0.1, 0.4), init_need_prob=_lin(u["init_need_prob"], 0.10, 0.20),
        f_adl_1=_lin(u["f_adl_1"], 0.15, 0.40), f_adl_2=_lin(u["f_adl_2"], 0.60, 0.90),
        fam_prob=_lin(u["fam_prob"], 0.3, 0.6), q_inf=_lin(u["q_inf"], 0.7, 1.0), chi_fam=_lin(u["chi_fam"], 0.2, 1.0),
        theta_med=theta_med, theta_inc_n2=_lin(u["theta_inc_n2"], 0.0, 1.0),
        review_prob=_lin(u["review_prob"], 0.05, 0.30), slack=_lin(u["slack"], -0.15, 0.10),
        onset_haz=_lin(u["onset_haz"], 0.0015, 0.0030), prog_haz=_lin(u["prog_haz"], 0.01, 0.03),
        m0=_lin(u["m0"], 0.003, 0.005), eta=_lin(u["eta"], 0.01, 0.05), beta_ben=_lin(u["beta_ben"], 0.15, 0.30),
        mu_g=_lin(u["mu_g"], 0.10, 0.40), pi_det=_lin(u["pi_det"], 0.002, 0.02),
        pen_h=_lin(u["pen_h"], 2000.0, 10000.0), pen_w=_lin(u["pen_w"], 1000.0, 5000.0),
        c_full=c_full, psi=psi, kappa_alert=kappa_alert, q_sub=0.6 if no_eff else _lin(u["q_sub"], 0.6, 1.0),
        a0=_lin(u["a0"], 0.01, 0.03), a1=_lin(u["a1"], 1.0, 3.0), a2=0.0 if no_eff else _lin(u["a2"], 0.0, 0.2), pf=pf,
        y_lo=_lin(u["y_lo"], 30000.0, 50000.0), ex=_lin(u["ex"], 2.0e6, 3.0e6), eps_av=_lin(u["eps_av"], 0.0, 0.5),
        a_lim=_lin(u["a_lim"], 2000.0, 3000.0), d_mcd=int(u["d_mcd"]), pna=_lin(u["pna"], 1500.0, 2900.0),
        m_min=_lin(u["m_min"], 2.0, 4.0), v_km=_lin(u["v_km"], 20.0, 35.0), r_pool=_lin(u["r_pool"], 1.0, 3.0),
        r_max=_lin(u["r_max"], 10.0, 25.0), w_nat90=_lin(u["w_nat90"], 1.6e6, 2.2e6),
        c_live=_lin(u["c_live"], 2000.0, 3000.0), alpha_q=_lin(u["alpha_q"], 1.0, 3.0),
        lambda_a=_lin(u["lambda_a"], 1.0, 5.0), o_hr_bar=_lin(u["o_hr_bar"], 6.0, 14.0),
        d_r=_lin(u["d_r"], -0.01, 0.01), sh_ip=_lin(u["sh_ip"], 0.5, 0.8), q_gray=_lin(u["q_gray"], 0.6, 0.9),
        p_gift=_lin(u["p_gift"], 0.0, 0.30), h_dom=h_dom,
        copay=0.0 if sc == "SC_CH3_COPAY0" else 0.10,
        s_h_alt_beta=vendor_like,
        p_aud=_lin(u["p_aud"], 0.05, 0.25),
        sns=0.6 if sc == "SC_SNS06" else _lin(u["sns"], 0.5, 1.0),  # [I13] Tier N diagnostic
        h_avg=0.06 if sc == "SC_CHURN_HIGH" else _lin(u["h_avg"], 0.025, 0.035),
        nh_mult=_lin(u["nh_mult"], 1.5, 3.0), gamma_ret=_lin(u["gamma_ret"], 0.0, 3.0),
        gamma_ent=_lin(u["gamma_ent"], 0.5, 3.0), q_ver=_lin(u["q_ver"], 0.5, 0.95), q_reb=_lin(u["q_reb"], 0.2, 0.6),
        phi_conv=_lin(u["phi_conv"], 0.25, 0.75), sdir=_lin(u["sdir"], 0.525, 0.90), kc=_lin(u["kc"], 0.0, 0.4804),
        e_sp=_lin(u["e_sp"], 0.0, 0.5928), ell_cert=int(u["ell_cert"]),
        sig_acc=(0.20 if sc == "SC_MCD_CUT_SIG20" else (0.0 if sc == "SC_SIG0_CHECK" else _lin(u["sig_acc"], 0.0, 0.20))),
        sig_acc_lhs=_lin(u["sig_acc"], 0.0, 0.20), e_conv=_lin(u["e_conv"], 0.0, 1.5), b_up=_lin(u["b_up"], 0.02, 0.20),
        s_pub=_lin(u["s_pub"], 0.25, 0.65),
        collusion=(sc == "SC_COLLUSION"),
        mcd_cut_mult=SC_CUT_SUSP.get(sc, (1.0, -1))[0],  # [H02] E.4 menu and stress (iter_008 values unchanged)
        auth_cut_onset=60 if sc in ("SC_AUTH_CUT", "SC_AUTH_CUT95") else -1,
        auth_cut_mult={"SC_AUTH_CUT": 0.85, "SC_AUTH_CUT95": 0.95}.get(sc, 1.0),  # [F03]
        planning=(sc == "SC_PLANNING"),
        bill_inflate=(sc == "SC_BILL_INFLATE"),
        pi_det_mult_onset=48 if sc == "SC_GRAY_SHOCK" else -1,
        gray_removal_step=48 if sc == "SC_GRAY_SHOCK" else -1,
        asset_step=60 if sc == "SC_ASSET" else -1,
        eps_av_shock=0.9 if sc in ("SC_AVOID",) + AVOID_EP_SCS else -1.0,  # [I06]
        avoid_onset=12 if sc == "SC_AVOID" else (36 if sc in AVOID_EP_SCS else -1),  # [I06] episode-correlated: from t = 36
        h_dom_shock=0.002 if sc in AVOID_EP_SCS else -1.0,  # [I06]
        h_dom_onset=36 if sc in AVOID_EP_SCS else -1,
        pandemic=(sc == "SC_PANDEMIC"),
        c_full_shock_onset=-1,  # SC_VENDOR_COST dropped [D15]
        mcd_cut_onset=36 if SC_CUT_SUSP.get(sc, (1.0, -1))[0] < 1.0 else -1,  # [H02] every cut starts at t = 36
        outside_onset=48 if sc == "SC_OUTSIDE" else -1,
        idx_suspend_onset=SC_CUT_SUSP.get(sc, (1.0, -1))[1],  # [H02] suspension onset 36, 60 or none (-1)
        pad_forced=(sc == "SC_PAD30"),
        gray_platform_onset=48 if sc == "SC_GRAY_PLATFORM" else -1,
        cap_gaming=(sc == "SC_CAP_GAMING"),
        ip_outage=(sc == "SC_IP_OUTAGE"),
        backstop_off_onset=24 if sc in ("SC_NO_BACKSTOP", "SC_REPEAL") else -1,
        repeal_onset=60 if sc == "SC_REPEAL" else -1,
    )


A_RANGES = {"p_aud": (0.05, 0.25), "sns": (0.5, 1.0), "h_avg": (0.025, 0.06), "nh_mult": (1.5, 3.0),
            "gamma_ret": (0.0, 3.0), "gamma_ent": (0.5, 3.0), "q_ver": (0.5, 0.95), "q_reb": (0.2, 0.6),
            "phi_conv": (0.25, 0.75), "sdir": (0.525, 0.90), "kc": (0.0, 0.4804), "e_sp": (0.0, 0.5928),
            "sig_acc": (0.0, 0.20), "e_conv": (0.0, 1.5), "b_up": (0.02, 0.20), "s_pub": (0.25, 0.65)}  # [D37]
A_RANGES_005 = {"sig_acc": (0.0, 0.20), "e_conv": (0.0, 1.5), "b_up": (0.02, 0.20), "s_pub": (0.25, 0.65)}


def check_prior_sampling() -> list[str]:
    """[CODE prior sampling] auxiliary 1e5-draw checks (one fixed RNG, independent of the sweep streams), every A78-A85 draw in
    range, s_tgt in its scenario range, and the iter_002 LHS quantities of each seed unchanged (append-only LHS)."""
    errs: list[str] = []
    # Stratified auxiliary draws u_i = (i + U_i)/n (one per 1/n stratum), seeded from the first sweep seed (iter_002 rule).
    rng = np.random.default_rng(SEEDS_ALL[0])
    n_aux = 100000
    u = (np.arange(n_aux) + rng.random(n_aux)) / n_aux
    cc = p1_c_care(u)
    if not (abs(np.median(cc) / 102960.0 - 1) <= 0.01 and abs(np.percentile(cc, 90) / 113000.0 - 1) <= 0.01):
        errs.append(f"C_care aux median {np.median(cc):.0f} p90 {np.percentile(cc, 90):.0f}")
    pr = p2_p_r0(u)
    if not (abs(np.median(pr) / 250.0 - 1) <= 0.02 and abs(np.percentile(pr, 90) / 450.0 - 1) <= 0.02):
        errs.append(f"p_R0 aux median {np.median(pr):.1f} p90 {np.percentile(pr, 90):.1f}")
    sh = 0.9 * beta_dist.ppf(u, 2.6020, 7.3716)
    if not (abs(np.median(sh) - 0.22) <= 0.01 and abs(np.percentile(sh, 90) - 0.40) <= 0.01):
        errs.append(f"s_h aux median {np.median(sh):.3f} p90 {np.percentile(sh, 90):.3f}")
    if sh.min() < 0 or sh.max() > 0.9:
        errs.append("s_h outside [0, 0.9]")
    new = build_lhs_table(True, True, True)
    old = build_lhs_table(False)
    old3 = build_lhs_table(True, False)
    old4 = build_lhs_table(True, True, False)
    for seed in SEEDS_ALL:
        for q, v in old[seed].items():
            if new[seed][q] != v:
                errs.append(f"seed {seed}: iter_002 LHS quantity {q} changed")
        for q, v in old3[seed].items():
            if new[seed][q] != v:
                errs.append(f"seed {seed}: iter_003 LHS quantity {q} changed")
        for q, v in old4[seed].items():  # [D37] every iter_004 quantity (ell_cert included) keeps its value
            if new[seed][q] != v:
                errs.append(f"seed {seed}: iter_004 LHS quantity {q} changed")
    for block in SEED_BLOCKS:
        ells = sorted(int(new[s_]["ell_cert"]) for s_ in block)
        if ells != [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4:
            errs.append(f"block {block[0]}..{block[-1]}: ell_cert values {ells}")
        for q in LHS_QUANTITIES_005:  # [D37] exactly one seed per stratum of 16 in each block
            strata = sorted(math.floor(new[s_][q] * 16.0) for s_ in block)
            if strata != list(range(16)):
                errs.append(f"block {block[0]}..{block[-1]}: {q} strata {strata}")
        for seed in block:  # [IMPL] every seed of the block (iter_004 checked only the block's last seed here)
            for sc in ALL_SCENARIOS:
                prm = get_params(seed, sc, new)
                for q, (lo, hi) in A_RANGES.items():
                    v = getattr(prm, q)
                    if not (lo - 1e-12 <= v <= hi + 1e-12):
                        errs.append(f"seed {seed} {sc}: {q} = {v} outside [{lo}, {hi}]")
                lo_s, hi_s = (0.40, 0.60) if sc == "SC_GRAY_HIGH" else (0.2187, 0.40)
                if not (lo_s <= prm.s_tgt <= hi_s and 63333.33 <= prm.C_care <= 172500 and 50 <= prm.p_R0 <= 1000):
                    errs.append(f"seed {seed} {sc}: s_tgt/C_care/p_R0 out of range")
                if sc == "SC_CENTRAL" and not (prm.h_avg <= 0.035 and prm.sns >= 0.5):
                    errs.append(f"seed {seed}: SC_CENTRAL h_avg / sns range")
                if prm.ell_cert not in (1, 2, 3, 4):
                    errs.append(f"seed {seed} {sc}: ell_cert {prm.ell_cert}")
                if sc == "SC_NO_EFFICACY" and not (prm.a2 == 0.0 and prm.q_sub == 0.6):
                    errs.append(f"seed {seed}: SC_NO_EFFICACY a2/q_sub")
                # [E14] sig_acc equals its LHS draw except 0.20 in SC_MCD_CUT_SIG20 and 0 in SC_SIG0_CHECK
                want = 0.20 if sc == "SC_MCD_CUT_SIG20" else (0.0 if sc == "SC_SIG0_CHECK" else prm.sig_acc_lhs)
                if prm.sig_acc != want or prm.sig_acc_lhs != _lin(new[seed]["sig_acc"], 0.0, 0.20):
                    errs.append(f"seed {seed} {sc}: sig_acc {prm.sig_acc} != {want}")
    return errs


# =====================================================================================================
# Tier-1 agents
# =====================================================================================================
class EpsGreedyBandit:
    """Quarterly epsilon-greedy bandit over sorted arms; ties -> lowest arm value; Q starts at 0."""

    def __init__(self, arms: np.ndarray, init_idx: int, start_t: int = 0) -> None:
        self.arms = arms
        self.q = np.zeros(len(arms))
        self.idx = int(init_idx)
        self.start_t = start_t  # the bandit learns from start_t on (padding: t = 24); draws are consumed before it
        self.rewards: list[float] = []
        self.played: list[int] = []

    @property
    def value(self) -> float:
        return float(self.arms[self.idx])

    def decide(self, t: int, rng: np.random.Generator, eps: float, lr: float, forced: int | None = None) -> None:
        u_explore = float(rng.random())
        u_arm = int(rng.integers(0, len(self.arms)))  # always drawn: fixed stream consumption
        if forced is not None:
            # [D13] forced arm: the uniforms are consumed (CRN), the Q table is not updated, the quarter's rewards are dropped.
            self.rewards.clear()
            self.idx = int(forced)
            self.played.append(self.idx)
            return
        tt = t - self.start_t
        if tt > 0 and self.rewards:
            self.q[self.idx] += lr * (float(np.mean(self.rewards)) - self.q[self.idx])
            self.rewards.clear()
        if tt > 0:
            if u_explore < eps:
                self.idx = u_arm
            else:
                self.idx = int(np.flatnonzero(self.q >= float(self.q.max()) - 1e-12)[0])
        self.played.append(self.idx)


class PlannerLeaderAgent(mesa.Agent):
    """Stackelberg leader: commits x = (V, tau, F, I_idx, c_f, sco, L, cap, SB, Rm) at t=24; SQ before. [D23] tau applies
    from t = 24; every other lever keeps its SQ value until the launch month T_launch (first t in 24..60 with
    Fund_t >= Res = Rm*Ohat, else 60; T_launch = 24 when Rm = 0)."""

    def __init__(self, model: ElderCareModel, combo: Combo) -> None:
        super().__init__(model)
        self.combo: Combo = tuple(float(c) for c in combo)  # type: ignore[assignment]
        self.fund = 0.0
        self.res = 0.0  # Res(y) = Rm*Ohat(y) [D23]
        self.t_launch = -1

    def launched(self, t: int) -> bool:
        return self.t_launch >= 0 and t >= self.t_launch

    def levers(self, t: int) -> Combo:
        if t < BURN_IN_STEPS:
            return SQ
        if not self.launched(t):
            # fill phase [D23]: SQ levers with the committed tau (Rm is a commitment, not a monthly lever value)
            return (SQ[0], self.combo[1]) + SQ[2:]  # type: ignore[return-value]
        return self.combo


class RaaSVendorAgent(mesa.Agent):
    """Tier-1 vendor with five factored bandits (price, fraud rate, rebate, add-on, screening), exit and debarment."""

    def __init__(self, model: ElderCareModel, p_r0: float, enabled: bool) -> None:
        super().__init__(model)
        self.enabled = enabled
        self.exited = not enabled
        self.exit_month = -1
        self.debarred = False
        self.debar_month = -1
        self.price = EpsGreedyBandit(VENDOR_PRICE_ARMS, int(np.argmin(np.abs(VENDOR_PRICE_ARMS - p_r0))))
        self.fraud = EpsGreedyBandit(VENDOR_FR_ARMS, 0)
        self.rebate = EpsGreedyBandit(VENDOR_REBATE_ARMS, 0)
        self.addon = EpsGreedyBandit(VENDOR_ADDON_ARMS, 0)
        self.screen = EpsGreedyBandit(VENDOR_SCREEN_ARMS, 0)
        self.profit_history: list[float] = []
        self.pi_cum = 0.0  # PiCum: cumulative profit before clawbacks [D04]
        self.ev_log: list[dict[str, Any]] = []  # D22 decision inputs and EV (Gain, Pdet, Claw, Dloss) of each arm [D20, D41]

    @property
    def bandits(self) -> tuple[EpsGreedyBandit, ...]:
        return (self.price, self.fraud, self.rebate, self.addon, self.screen)

    def decide(self, t: int, rng: np.random.Generator, eps: float, lr: float, screen_forced: bool = False) -> None:
        """Draw (explore, arm) for every bandit in the fixed order price, fr, rebate, add-on, screening (spec 12). The fr arm and
        the post-commitment rebate arm are then overridden by the D03 rules in the model step; with SB = 1 and t >= 24 the
        screening arm is forced to 0 without a Q update [D13]."""
        for b in self.bandits:
            b.decide(t, rng, eps, lr, forced=0 if (screen_forced and b is self.screen) else None)

    def record_profit(self, t: int, pi: float) -> bool:
        if self.exited:
            return False
        for b in self.bandits:
            b.rewards.append(pi)
        self.profit_history.append(pi)
        if t >= 36 and len(self.profit_history) >= 12 and sum(self.profit_history[-12:]) < 0.0:
            self.exited = True
            self.exit_month = t
            return True
        return False


class HomeCareAgencyAgent(mesa.Agent):
    """Tier-1 agency k (zone k // 2) with markup, padding and withholding bandits (zone-shared in SC_COLLUSION)."""

    def __init__(self, model: ElderCareModel, k: int, o_hr: float) -> None:
        super().__init__(model)
        self.k = k
        self.zone = k // 2
        self.o_hr = o_hr
        self.markup: EpsGreedyBandit | None = None
        self.pad: EpsGreedyBandit | None = None
        self.wh: EpsGreedyBandit | None = None
        self.target = 0.0
        self.c_care_clip = False
        self.verified = False
        self.detect_month = -1
        self.ex_cum = 0.0  # EX_k: sum over t' >= 24 of ex_t' x delivered accepted Medicaid hours of k
        # [D32] billing inflation: fourth bandit, billing-verified flag, inflated credit received, recent bi values
        self.bi: EpsGreedyBandit | None = None
        self.bverified = False
        self.bdetect_month = -1
        self.ic_cum = 0.0  # sum of IC_k,t' over t' = T_launch..t-1
        self.bi_recent: list[float] = []  # bi_k,t' of the last three months (detection test)
        self.act_q = 0  # months of the current quarter with act_k,t = 1




def nearest_arm_lower(arms: np.ndarray, target: float) -> int:
    d = np.abs(arms - target)
    return int(np.flatnonzero(d <= d.min() + 1e-12)[0])


def d22_components(x: dict[str, float]) -> list[dict[str, float]]:
    """[D22] per-arm Gain, Pdet, Claw, Dloss and EV from the logged inputs x (agent_classes.raas_vendor):
    nm = a*nF, ng = floor(a*nE), nf = nm + ng; pa = 1 - 0.9^nf; pv = [L >= 1]*(1 - (1 - q_ver)^ng);
    S_1 = 1, S_{i+1} = S_i*(1 - pa)*(1 - pv*[i = L]) (i = 1, 2, 3), Pdet = 1 - S_4; Gm = nm*cbar*(S_1 + S_2 + S_3);
    Gg = ng*cbar*(S_1 + S_2 + S_3) if L = 0 else ng*cbar*(L*S_{L+1} + sum_{i=L+1..3} S_i); Gain = Gm + Gg;
    frhat = max(1, 0.10*nf)/max(30, 1.2*(nf + nL)); Claw = min(kc*2*frhat*(VPcum + 3*cbar*nL + Gain), max(0, PiCum));
    nLexp = max(nL, PT0*b_up*NE); vleg' = max(vleg, cbar*nLexp); Dloss = min(36, 143 - t)*vleg';
    EV = Gain - Pdet*(Claw + Dloss); EV(0) = 0."""
    L = round(x["L"])
    dloss = d22_dloss(x)
    out = []
    for a in VENDOR_FR_ARMS.tolist():
        nm = a * x["nF"]
        ng = float(math.floor(a * x["nE"]))
        nf = nm + ng
        pa = 1.0 - 0.9 ** nf
        pv = (1.0 - (1.0 - x["q_ver"]) ** ng) if L >= 1 else 0.0
        S = [1.0]
        for i in (1, 2, 3):
            S.append(S[-1] * (1.0 - pa) * (1.0 - (pv if i == L else 0.0)))
        pdet = 1.0 - S[3]
        gm = nm * x["cbar"] * (S[0] + S[1] + S[2])
        if L == 0:
            gg = ng * x["cbar"] * (S[0] + S[1] + S[2])
        else:
            gg = ng * x["cbar"] * (L * S[L] + sum(S[i - 1] for i in range(L + 1, 4)))
        gain = gm + gg
        frhat = max(1.0, 0.10 * nf) / max(30.0, 1.2 * (nf + x["nL"]))
        claw = min(x["kc"] * 2.0 * frhat * (x["VPcum"] + 3.0 * x["cbar"] * x["nL"] + gain), max(0.0, x["PiCum"]))
        ev = 0.0 if a == 0.0 else gain - pdet * (claw + dloss)
        out.append({"gain": gain, "pdet": pdet, "claw": claw, "dloss": dloss, "ev": ev})
    return out


def d22_dloss(x: dict[str, float]) -> float:
    """[D22] Dloss = min(36, 143 - t)*max(vleg, cbar*max(nL, PT0*b_up*NE_{t-1}))."""
    nlexp = max(x["nL"], x["PT0"] * x["b_up"] * x["NE"])
    return min(36.0, 143.0 - x["t"]) * max(x["vleg"], x["cbar"] * nlexp)


def d22_fraud_ev(x: dict[str, float]) -> list[float]:
    """[D22] EV(a) for a in VENDOR_FR_ARMS (see d22_components)."""
    return [c["ev"] for c in d22_components(x)]


def argmax_strict(v: list[float], tol: float = 1e-9) -> int:
    """[D22, E2] arms visited in ascending order; arm a replaces the incumbent best only if v[a] > v[best] + 1e-9."""
    best = 0
    for i in range(1, len(v)):
        if v[i] > v[best] + tol:
            best = i
    return best


def d22_rebate_score(x: dict[str, float], q: np.ndarray) -> list[float]:
    """[D03, D22] S(r) = 3*Q(r) - [r > 0]*PdetR*(ClawR + Dloss), Dloss of the D22 rule; PdetR = 1 - (1 - 0.10*q_reb)^(3*nL),
    frhatR = max(1, 0.10*q_reb*nL)/max(30, 1.2*nL), ClawR = min(kc*2*frhatR*(VPcum + 3*cbar*nL), max(0, PiCum))."""
    dloss = d22_dloss(x)
    nL = x["nL"]
    pdet = 1.0 - (1.0 - 0.10 * x["q_reb"]) ** (3.0 * nL)
    frhat = max(1.0, 0.10 * x["q_reb"] * nL) / max(30.0, 1.2 * nL)
    claw = min(x["kc"] * 2.0 * frhat * (x["VPcum"] + 3.0 * x["cbar"] * nL), max(0.0, x["PiCum"]))
    return [3.0 * float(q[i]) - (pdet * (claw + dloss) if r > 0.0 else 0.0) for i, r in enumerate(VENDOR_REBATE_ARMS.tolist())]


def d21_clawback(vp_paid_prev: float, vdue: float, hhpay: float, cost_v: float, picum_prev: float, fr_hat: float,
                 kc: float) -> dict[str, float]:
    """[D04, D21] steps (b)-(c) of the detection month t: VPcum_t = VPpaid_{t-1} + VPdue_t; PiCum_t = PiCum_{t-1} + HHpay_t +
    VPdue_t - c_full_t*(subscribed units); month t at its pre-pro-rating DUE value, prior months at paid values;
    CB_t = 2*fr_hat*VPcum_t, CBc_t = min(kc*CB_t, max(0, PiCum_t)), CBu_t = CB_t - CBc_t."""
    vpcum = vp_paid_prev + vdue
    picum = picum_prev + hhpay + vdue - cost_v
    cb = 2.0 * fr_hat * vpcum
    cbc = min(kc * cb, max(0.0, picum))
    return {"vpcum": vpcum, "picum": picum, "cb": cb, "cbc": cbc, "cbu": cb - cbc}


def d21_prorate(b_rem: float, cbc: float, padcb: float, d_prime: float, bs0: bool, inflcb: float = 0.0) -> tuple[float, float]:
    """[D10, D21, D32] step (d): B'_t = Brem + CBc_t + PadCB_t + InflCB_t; pr_t = min(1, B'_t/D'_t) (1 if D'_t = 0) with
    bs = 0, else 1. D'_t carries the voucher payments at their due value. Returns (B'_t, pr_t); step (e) pays pr_t x due."""
    b_prime = b_rem + cbc + padcb + inflcb
    if bs0:
        pr = min(1.0, b_prime / d_prime) if d_prime > 0.0 else 1.0
        return b_prime, max(0.0, pr)
    return b_prime, 1.0


def argmax_lower(v: list[float]) -> int:
    """argmax with ties -> the lower arm (arms are sorted ascending)."""
    m = max(v)
    return int(next(i for i, x in enumerate(v) if x >= m - 1e-12))


# =====================================================================================================
# Cooperative stage (spec section 7)
# =====================================================================================================
def master_order(lat_s: np.ndarray, lon_s: np.ndarray, ids_s: np.ndarray, dmat: np.ndarray) -> list[int]:
    m = len(ids_s)
    c_lat, c_lon = float(lat_s.mean()), float(lon_s.mean())
    c_d = [haversine_km_scalar(c_lat, c_lon, float(lat_s[i]), float(lon_s[i])) for i in range(m)]
    start = min(range(m), key=lambda i: (c_d[i], int(ids_s[i])))
    order = [start]
    rem = set(range(m)) - {start}
    cur = start
    while rem:
        nxt = min(rem, key=lambda i: (float(dmat[cur, i]), int(ids_s[i])))
        order.append(nxt)
        rem.remove(nxt)
        cur = nxt
    return order


def coalition_hours(pi: list[int], dmat: np.ndarray, nv: np.ndarray, ll: np.ndarray, mask: int,
                    m_min: float, v_km: float) -> float:
    """Billed hours of subset `mask` under the fixed order pi; math.inf if a pooled day exceeds 10 h."""
    pos = [p for p in pi if (mask >> p) & 1]
    if not pos:
        return 0.0
    if len(pos) == 1:
        return float(nv[pos[0]]) * max(float(ll[pos[0]]), m_min)
    total = 0.0
    prev = 0
    for cut in sorted({int(nv[p]) for p in pos}):
        days = cut - prev
        prev = cut
        act = [p for p in pos if int(nv[p]) >= cut]
        if len(act) == 1:
            day = max(float(ll[act[0]]), m_min)
        else:
            km = 0.0
            for a in range(len(act) - 1):
                km += float(dmat[act[a], act[a + 1]])
            raw = sum(float(ll[p]) for p in act) + km / v_km
            if raw > 10.0 + 1e-12:
                return math.inf
            day = max(raw, m_min)
        total += days * day
    return total


def shapley_game(lat: np.ndarray, lon: np.ndarray, ids: np.ndarray, nv: np.ndarray, ll: np.ndarray, p_k: float,
                 m_min: float, v_km: float, dmat: np.ndarray) -> dict[str, Any]:
    m = len(ids)
    pi = master_order(lat, lon, ids, dmat)
    solo = p_k * nv * np.maximum(ll, m_min)
    v_tab = [0.0] * (1 << m)
    c_tab = [0.0] * (1 << m)
    for mask in range(1, 1 << m):
        if mask & (mask - 1) == 0:
            c = float(solo[mask.bit_length() - 1])
        else:
            c = p_k * coalition_hours(pi, dmat, nv, ll, mask, m_min, v_km)
        c_tab[mask] = c
        v_tab[mask] = sum(float(solo[i]) for i in range(m) if (mask >> i) & 1) - c
    phi = np.zeros(m)
    w = SHAPLEY_W[m]
    for i in range(m):
        bit = 1 << i
        acc = 0.0
        for tm in range(1 << m):
            if tm & bit:
                continue
            acc += w[tm.bit_count()] * (v_tab[tm | bit] - v_tab[tm])
        phi[i] = acc
    full = (1 << m) - 1
    return {"phi": phi, "v": v_tab, "c": c_tab, "v_full": v_tab[full], "c_full": c_tab[full], "solo": solo}


def run_pooling_for_agency(cands: np.ndarray, hh_id: np.ndarray, lat: np.ndarray, lon: np.ndarray, nv: np.ndarray,
                           ll: np.ndarray, m_res: np.ndarray, lam: np.ndarray, c_coord: np.ndarray, u_acc: np.ndarray,
                           p_k: float, prm: Params, rng: np.random.Generator) -> dict[str, Any]:
    """Greedy formation, exit loop and core check with blocking-coalition splits for one agency's candidates."""
    out: dict[str, Any] = {"coalitions": [], "proto": 0, "proto_split": 0, "split_events": 0, "infeasible_resplit": 0,
                           "code_fail": []}
    n_c = len(cands)
    if n_c < 2:
        return out
    dmat = haversine_km_matrix(lat[cands], lon[cands], lat[cands], lon[cands])
    solo = p_k * nv[cands] * np.maximum(ll[cands], prm.m_min)
    order = rng.permutation(n_c)
    assigned = np.zeros(n_c, dtype=bool)
    protos: list[list[int]] = []
    for i0 in order:
        i0 = int(i0)
        if assigned[i0]:
            continue
        s = [i0]
        assigned[i0] = True
        cur_v = 0.0
        dist_i = dmat[i0]
        sorted_j = np.argsort(dist_i, kind="stable").tolist()
        while len(s) < 4:
            added = False
            for j in sorted_j:
                if assigned[j]:
                    continue
                if dist_i[j] > prm.r_pool:
                    break
                if any(dmat[a, j] > prm.r_pool for a in s):
                    continue
                trial = s + [j]
                sub = dmat[np.ix_(trial, trial)]
                gidx = cands[trial]
                pi = master_order(lat[gidx], lon[gidx], hh_id[gidx], sub)
                hrs = coalition_hours(pi, sub, nv[gidx], ll[gidx], (1 << len(trial)) - 1, prm.m_min, prm.v_km)
                if not math.isfinite(hrs):
                    continue
                tv = float(solo[trial].sum()) - p_k * hrs
                if tv - cur_v > 0.0:
                    s = trial
                    assigned[j] = True
                    cur_v = tv
                    added = True
                    break
            if not added:
                break
        if len(s) >= 2:
            protos.append(s)
    out["proto"] = len(protos)

    def accepts(loc: int, phi_i: float) -> bool:
        h = int(cands[loc])
        arg = float(lam[h]) * (10.0 * phi_i / max(float(m_res[h]), 1e-9) - float(c_coord[h]))
        arg = max(-500.0, min(500.0, arg))
        return float(u_acc[h]) < 1.0 / (1.0 + math.exp(-arg))

    for proto in protos:
        had_split = False
        queue = [list(proto)]
        while queue:
            s = queue.pop()
            game = None
            while len(s) >= 2:  # (i) exit loop
                sub = dmat[np.ix_(s, s)]
                gidx = cands[s]
                game = shapley_game(lat[gidx], lon[gidx], hh_id[gidx], nv[gidx], ll[gidx], p_k, prm.m_min, prm.v_km, sub)
                if not math.isfinite(game["c_full"]):
                    out["infeasible_resplit"] += 1
                    s = []
                    break
                x = [pos for pos in range(len(s)) if game["phi"][pos] < 0.0 or not accepts(s[pos], float(game["phi"][pos]))]
                if not x:
                    break
                xs = set(x)
                s = [s[pos] for pos in range(len(s)) if pos not in xs]
            if len(s) < 2 or game is None:
                continue
            m = len(s)
            phi = game["phi"]
            v = game["v"]
            full = (1 << m) - 1
            best_viol, best_t = -math.inf, None
            best_key: tuple[int, list[int]] | None = None
            for tm in range(1, full):
                ps = sum(float(phi[b]) for b in range(m) if (tm >> b) & 1)
                viol = v[tm] - ps
                key = (tm.bit_count(), sorted(int(hh_id[cands[s[b]]]) for b in range(m) if (tm >> b) & 1))
                if viol > best_viol + 1e-12 or (abs(viol - best_viol) <= 1e-12 and best_key is not None and key < best_key):
                    best_viol, best_t, best_key = viol, tm, key
            if best_viol <= 1e-6:
                # finalize; [CODE pooling rule]
                sub = dmat[np.ix_(s, s)]
                cs = game["solo"] - phi
                if float(sub.max()) > prm.r_pool + 1e-9:
                    out["code_fail"].append("pooling: r_pool")
                if float(phi.min()) < -1e-9 or np.any(cs > game["solo"] + 1e-6):
                    out["code_fail"].append("pooling: individual rationality")
                if abs(float(phi.sum()) - game["v_full"]) > 1e-6 * max(1.0, abs(game["v_full"])):
                    out["code_fail"].append("pooling: Shapley efficiency")
                if not all(math.isfinite(c) for c in game["c"]):
                    out["code_fail"].append("pooling: infinite c_S(T)")
                gidx = cands[s]
                out["coalitions"].append({
                    "hh": gidx, "cs": cs, "phi": phi.copy(), "solo": game["solo"].copy(),
                    "hours": game["c_full"] / p_k, "lat": float(lat[gidx].mean()), "lon": float(lon[gidx].mean()),
                })
            else:
                had_split = True
                out["split_events"] += 1
                t_part = [s[b] for b in range(m) if (best_t >> b) & 1]
                r_part = [s[b] for b in range(m) if not (best_t >> b) & 1]
                for part in (t_part, r_part):
                    if len(part) >= 2:
                        queue.append(part)
        if had_split:
            out["proto_split"] += 1
    return out


# =====================================================================================================
# Spatial matching (spec section 8)
# =====================================================================================================
def match_units(u_lat: np.ndarray, u_lon: np.ndarray, u_hours: np.ndarray, u_order: list[int], aides: np.ndarray,
                a_lat: np.ndarray, a_lon: np.ndarray, rem_cap: np.ndarray, r_max: float,
                a_hours: np.ndarray, a_distw: np.ndarray, k_cost: np.ndarray | None = None,
                budget: list[float] | None = None) -> tuple[np.ndarray, list[list[tuple[int, float]]], float, float]:
    """Nearest-aide rule. Updates rem_cap / a_hours / a_distw in place (global aide indices).

    With a fund budget (bs = 0, [D10]) each assignment (aide a, planned hours q) that the rule makes, in its order, is truncated
    to min(q, Brem/k_a) when k_a = k_cost[a] > 0 and Brem decreases by k_a x the hours assigned; the unassigned hours stay with
    the unit. Returns delivered hours per unit, the (aide, hours) assignments per unit, the max match distance used and the
    rationed hours (planned minus assigned)."""
    n_u = len(u_hours)
    delivered = np.zeros(n_u)
    assign: list[list[tuple[int, float]]] = [[] for _ in range(n_u)]
    rationed = 0.0
    if n_u == 0 or len(aides) == 0:
        return delivered, assign, 0.0, rationed
    d = haversine_km_matrix(u_lat, u_lon, a_lat[aides], a_lon[aides])
    srt = np.argsort(d, axis=1, kind="stable")
    d_sorted = np.take_along_axis(d, srt, axis=1)
    n_within = (d_sorted <= r_max).sum(axis=1).tolist()
    srt_l = srt.tolist()
    d_l = d_sorted.tolist()
    aides_l = aides.tolist()
    cap = rem_cap  # numpy array indexed by global aide id

    def trunc(a: int, take: float) -> float:
        nonlocal rationed
        if budget is None or k_cost is None:
            return take
        k = float(k_cost[a])
        if k <= 0.0:
            return take
        eff = min(take, max(0.0, budget[0]) / k)
        budget[0] -= k * eff
        rationed += take - eff
        return eff

    max_d = 0.0
    for ui in u_order:
        q = float(u_hours[ui])
        nw = n_within[ui]
        if nw == 0 or q <= 0.0:
            continue
        row = srt_l[ui]
        drow = d_l[ui]
        chosen = -1
        for c in range(nw):
            a = aides_l[row[c]]
            if cap[a] >= q - 1e-12:
                chosen = c
                break
        if chosen >= 0:
            a = aides_l[row[chosen]]
            take = trunc(a, min(q, float(cap[a])))
            if take > 0.0:
                cap[a] -= take
                a_hours[a] += take
                a_distw[a] += drow[chosen] * take
                delivered[ui] = take
                assign[ui].append((a, take))
                max_d = max(max_d, drow[chosen])
        else:
            got_plan = 0.0
            got = 0.0
            used = 0
            for c in range(nw):
                if used == 2 or got_plan >= q - 1e-12:
                    break
                a = aides_l[row[c]]
                if cap[a] > 1e-9:
                    plan = min(q - got_plan, float(cap[a]))
                    got_plan += plan
                    used += 1
                    take = trunc(a, plan)
                    if take > 0.0:
                        cap[a] -= take
                        a_hours[a] += take
                        a_distw[a] += drow[c] * take
                        got += take
                        assign[ui].append((a, take))
                        max_d = max(max_d, drow[c])
            delivered[ui] = got
    return delivered, assign, max_d, rationed


# =====================================================================================================
# Synthetic population (spec section 3)
# =====================================================================================================
def sample_households(rng: np.random.Generator, count: int, prm: Params, tr: TractData, t0: bool,
                      w_mult: float = 1.0) -> dict[str, np.ndarray]:
    """Fresh 65+ households. t=0 uses the iter_001 Gaussian-copula rank stratification of z_W ([IMPL] keeps H4 exact)."""
    ti = rng.integers(0, len(tr.income65_valid), size=count)
    m_i = tr.income65_valid[ti]
    lat, lon = jitter_lat_lon(tr.lat65_valid[ti], tr.lon65_valid[ti], prm.jitter_sd_km, rng)
    zone = tr.zone65_valid[ti].astype(np.int64)
    city = tr.city65_valid[ti].astype(np.float64)
    z = rng.standard_normal(count)
    y = m_i * np.exp(prm.sigma_w * z)
    e = rng.standard_normal(count)
    z_w = prm.rho_yw * z + math.sqrt(1.0 - prm.rho_yw ** 2) * e
    h4 = (math.nan, math.nan)
    if t0:
        ranks = np.argsort(np.argsort(z_w, kind="stable"), kind="stable")
        z_w = norm.ppf((ranks + 0.5) / count)
    w = prm.M_W * (np.exp(1.71 * z_w) - 0.18) / 0.82
    if t0:
        pos = np.maximum(w, 0.0)
        srt = np.argsort(w, kind="stable")
        h4 = (float(pos[srt[int(0.9 * count):]].sum() / pos.sum()), float(w[srt[: int(0.5 * count)]].sum() / w.sum()))
    w = w * w_mult
    phi_l = rng.uniform(0.10, 0.25, size=count)
    phi_e = rng.uniform(0.45, 0.65, size=count)
    pos = np.maximum(w, 0.0)
    heq = rng.random(count) < prm.heq_prob
    if t0:
        has = rng.random(count) < prm.init_need_prob
        n2 = rng.random(count) < 0.4
        n = np.where(has, np.where(n2, 2, 1), 0).astype(np.int64)
    else:
        n = np.zeros(count, dtype=np.int64)
    u_hw = rng.random(count)
    hw = np.where(n == 1, 8.0 + 12.0 * u_hw, np.where(n == 2, 30.0 + 26.0 * u_hw, 0.0))
    fam = rng.random(count) < prm.fam_prob
    theta = prm.theta_med * np.exp(0.75 * rng.standard_normal(count))
    theta = theta + np.where(n == 2, prm.theta_inc_n2, 0.0)
    lam = rng.uniform(1.0, 10.0, size=count)
    c_coord = rng.uniform(0.0, 0.5, size=count)
    if prm.s_h_alt_beta:
        s_h = 0.9 * rng.beta(1.3018, 3.3847, size=count)
    else:
        s_h = 0.9 * rng.beta(2.6020, 7.3716, size=count)
    gift = rng.random(count) < prm.p_gift
    gfrac = rng.uniform(0.5, 1.0, size=count)
    return {
        "y": y, "W0": w, "L": phi_l * pos, "E": phi_e * pos, "R": (1.0 - phi_l - phi_e) * pos,
        "Dbt": -np.minimum(w, 0.0), "heq": heq, "lat": lat, "lon": lon, "zone": zone, "n": n, "hw": hw, "fam": fam,
        "theta": theta, "lam": lam, "c_coord": c_coord, "s_h": s_h, "gift": gift, "gfrac": gfrac, "h4": np.array(h4),
        "city": city,
    }


HH_DRAWN = ["y", "W0", "L", "E", "R", "Dbt", "heq", "lat", "lon", "zone", "n", "hw", "fam", "theta", "lam", "c_coord",
            "s_h", "gift", "gfrac", "city"]


def draw_hh_traits(rng: np.random.Generator, count: int, prm: Params) -> tuple[np.ndarray, np.ndarray]:
    """[D05, D06, D33] Two uniforms per created household from the hh_traits stream [seed, 21], sequentially u_conv then u_sd
    (households in the order given: slot order at t = 0 and within a month). Returns the raw u_conv (the conversion indicator
    is re-evaluated monthly against the wage-elastic threshold [D33]) and sd_h = [u_sd < sdir]."""
    u = rng.random(2 * count).reshape(count, 2)
    return u[:, 0], u[:, 1] < prm.sdir


def draw_hh_traits2(rng: np.random.Generator, count: int) -> tuple[np.ndarray, np.ndarray]:
    """[D26, D34, D37] Two uniforms per created household from stream 22 hh_traits2 [seed, 22], sequentially u_acc then
    u_gift2, in the same creation order as draw_hh_traits (drawn in every scenario and combo)."""
    u = rng.random(2 * count).reshape(count, 2)
    return u[:, 0], u[:, 1]


def conv_threshold(prm: Params, w_fip: np.ndarray) -> np.ndarray:
    """[D33] phi_conv_h,t = min(0.95, phi_conv*(w_fip_h,t/22.63)^e_conv)."""
    return np.minimum(0.95, prm.phi_conv * (w_fip / 22.63) ** prm.e_conv)
NEVER = 10 ** 9


# =====================================================================================================
# Model
# =====================================================================================================
class ElderCareModel(mesa.Model):
    """iter_003 Stackelberg ABM. Households and aides are vectorized arrays; tier-1 actors are Mesa agents.

    Aide arrays are indexed by person id (ids are assigned sequentially and never reused [C09]); a separated or removed
    person keeps its row with sector SEC_GONE."""

    def __init__(self, prm: Params, tr: TractData, combo: Combo, raas_enabled: bool = True) -> None:
        super().__init__(seed=prm.seed)
        self.prm = prm
        self.tr = tr
        self.rng_s = stream_rngs(prm.seed)
        self.t = 0
        self.raas_enabled = raas_enabled
        self.twin = False  # [E11] Tier T k twin flag (k = 0 with c_f > 0 allowed only when set)
        self.pair_cache: dict[str, np.ndarray] | None = None  # [G12] SC_CENTRAL pair cache arrays (written by the worker)
        self.code_fail: dict[str, int] = {}
        self.planner = PlannerLeaderAgent(self, combo)
        self.vendor = RaaSVendorAgent(self, prm.p_R0, raas_enabled)
        self.twin_track: dict[int, int] = {}
        self.twin_out: dict[int, list[float]] = {}
        self.p_R23: float | None = None
        self.a23: float | None = None  # add-on of month 23 (SB = 1 all-in cap reference) [D13]
        self.c_full23 = self.c_full_t(23)

        # ---- households
        pop = self.rng_s["population"]
        hh = sample_households(pop, N_H, prm, tr, True)
        self.h4 = (float(hh["h4"][0]), float(hh["h4"][1]))
        if not (0.674 <= self.h4[0] <= 0.704 and 0.013 <= self.h4[1] <= 0.033):
            self._fail("H4 calibration")
        self.next_id = N_H
        self.hid = np.arange(N_H, dtype=np.int64)
        for k in HH_DRAWN:
            setattr(self, "h_" + k, hh[k].copy())
        # family-IP and self-direction traits from the hh_traits stream [D05, D06]
        self.n_traits = 0
        self.h_uconv, self.h_sd = draw_hh_traits(self.rng_s["hh_traits"], N_H, prm)
        self.n_traits += N_H
        # [D26, D34, D37] case-cost and planning traits from stream 22 (same creation order)
        self.h_uacc, self.h_ugift2 = draw_hh_traits2(self.rng_s["hh_traits2"], N_H)
        self.n_traits2 = N_H
        # [D33] conversion indicator at t = 0 (w_fip_h,0 = 22.63, so it equals the iter_004 trait)
        self.h_conv = self.h_uconv < conv_threshold(prm, np.full(N_H, 22.63))
        self._reset_state(np.arange(N_H), entry_t=0)
        lr = self.h_L + self.h_R
        pre = lr <= prm.a_lim
        self.h_trig[pre] = True
        self.h_trig_t[pre] = 0
        self.h_elig[pre] = 0

        # ---- aides (t = 0 stock) [C08]
        ra = self.rng_s["aides"]
        n_need = self.h_n > 0
        H0 = 4.33 * self.h_hw
        d0 = prm.sns * float(H0[n_need].sum())
        N_a0 = math.ceil(d0 * (1.0 + prm.slack) / (0.8 * H_A))
        self.N_a0 = N_a0
        self.aide_w = tr.income_all ** (-prm.x_a04)
        self.aide_w = self.aide_w / self.aide_w.sum()
        at = ra.choice(tr.n_all, size=N_a0, p=self.aide_w)
        self.a_lat, self.a_lon = jitter_lat_lon(tr.lat_all[at], tr.lon_all[at], prm.jitter_sd_km, ra)
        self.a_zone = tr.zone_all[at].astype(np.int64)
        self.a_city = tr.city_all[at].astype(np.float64)
        self.a_b = p4_aide_wage(ra.random(N_a0))
        self.a_ipw = ra.uniform(22.63, 27.44, size=N_a0)
        self.a_beta_val = ra.uniform(0.0, 0.15, size=N_a0)
        self.a_occ = ra.choice(3, size=N_a0, p=OCC_EMP / OCC_EMP.sum())
        self.a_oraw = OCC_MED[self.a_occ] * self.a_b / B_MED
        perm = ra.permutation(N_a0)
        n_g0 = round(prm.s_tgt * N_a0)
        # D_mcd0 = sum over t=0 eligible households with n > 0 and sd = 1 of (min(H, 200) - CV*min(H, 200, 60)) [D05, D06]
        elig0 = (self.h_elig == 0) & n_need & self.h_sd
        cv0 = (self.h_fam & self.h_conv & self.h_sd).astype(np.float64)
        A0 = np.minimum(H0, 200.0)
        d_mcd0 = float((A0 - cv0 * np.minimum(A0, 60.0))[elig0].sum())
        n_ip0 = min(N_a0 - n_g0, round(prm.sh_ip * d_mcd0 / (0.8 * H_A)))
        self.a_sec = np.full(N_a0, SEC_AGENCY, dtype=np.int64)
        self.a_sec[perm[:n_g0]] = SEC_GRAY
        self.a_sec[perm[n_g0:n_g0 + n_ip0]] = SEC_IP
        u_ag = ra.random(N_a0)
        self.a_agency = np.where(self.a_sec == SEC_AGENCY, 2 * self.a_zone + (u_ag < 0.5).astype(np.int64), -1)
        g_draw = ra.geometric(prm.h_avg, size=N_a0) - 1  # Geometric on {0, 1, 2, ...} (A91), drawn last
        self.a_ten = np.minimum(240, g_draw).astype(np.int64)
        self.a_b0 = self.a_b.copy()
        self.a_ipw0 = self.a_ipw.copy()
        self.a_util = np.full(N_a0, 0.8)
        self.a_lowcnt = np.zeros(N_a0, dtype=np.int64)
        self.a_dbar = np.full(N_a0, 8.0)
        self.a_entry_t = np.zeros(N_a0, dtype=np.int64)
        self.n_entrants = 0
        self.sec_util_prev = {SEC_AGENCY: 0.8, SEC_IP: 0.8, SEC_GRAY: 0.8}

        # ---- market state
        self.g = 0.0
        self.g_hist = np.zeros(STEPS + 1)
        self.kappa = 0.0
        self.kappa_hist: list[float] = []
        self.kappa_star: float | None = None
        self.fund = 0.0
        self.debarred = False
        self.debar_month = -1
        self.zone_mcd_fill = np.ones((5, 2))  # fill_z,sd: zone x sd group, non-family Medicaid hours [D05, D06]
        self.ne_prev = 0  # [D22] NE_{t-1}: households with taper > 0 and n > 0 at step 7 of t-1
        # [D30] post-death charge state: dead C24 members (chat, class index 2*n_last + e_last), pooled class sums
        self.d_chat: list[float] = []
        self.d_cls: list[int] = []
        self.cls_sum = np.zeros(6)
        self.cls_cnt = np.zeros(6)
        self.deaths_c24: list[tuple[int, int, float]] = []  # (t_d, n_last, m0_{t_d}) for the O4 death weights [D30]
        # [F02] C.4 matched-survivor post-death charge: deaths (slot, t_d) in d_chat order, each death's iter_006 cf_h,t sum
        # (the [PD-FALLBACK-006] rule), and the per member-month store pd (C24 slots x months 23..143), created at t = 23
        self.pd_deaths: list[tuple[int, int]] = []
        self.d_cfsum = np.zeros(0)
        self.pd: dict[str, np.ndarray] | None = None
        self.pd_b = np.zeros(N_H, dtype=bool)
        self.pd_sd = np.zeros(N_H, dtype=bool)
        # family-IP state: last month's family-IP wage per household slot and IP capacity multiplier [D05, D07]
        self.h_wfip_prev = np.maximum(np.maximum(20.0, MW * self.h_city), 22.63)
        self.m_ip_prev = 1.0
        # fund pro-rating of last month (pr_{t-1} = 1 for t <= 24) [D10]
        self.pr_prev = 1.0
        # strategic vendor quarter records [D03]: per month (nF, nL, claim sum, claim count, legit payments received)
        self.vq: dict[int, tuple[float, float, float, float, float]] = {}
        self.n_elig_prev = 0
        self.nsub_tp_prev = 0  # [D21] real subscribers (active or failed) in step 7 of t-1 with taper(y_h) > 0
        self.checks_hist = np.zeros(STEPS)  # claims audited + verification checks per month [D04]

        # ---- agencies
        rb = self.rng_s["agency_bandit"]
        o_mult = rb.uniform(0.9, 1.1, size=10)
        u_tgt = rb.uniform(0.9, 1.1, size=10)
        self.agencies = [HomeCareAgencyAgent(self, k, prm.o_hr_bar * float(o_mult[k])) for k in range(10)]
        self.o_hr = np.array([a.o_hr for a in self.agencies])
        srt = np.sort(self.o_hr)
        self.o_hr_med = float(0.5 * (srt[4] + srt[5]))
        wbar0 = self._wbar(F_lev=20.0)
        u0 = wbar0 * (1.0 + prm.beta_ben) + self.o_hr
        for k, ag in enumerate(self.agencies):
            ag.target = (prm.C_care / 2288.0) * float(u_tgt[k]) / float(u0[k]) - 1.0
            ag.c_care_clip = ag.target < 0.025 or ag.target > 0.425
            if not prm.collusion:
                ag.markup = EpsGreedyBandit(AGENCY_ARMS, nearest_arm_lower(AGENCY_ARMS, ag.target))
                ag.pad = EpsGreedyBandit(PAD_ARMS, 0, start_t=BURN_IN_STEPS)
                ag.wh = EpsGreedyBandit(WH_ARMS, 0)
                ag.bi = EpsGreedyBandit(BI_ARMS, 0)  # [D32] first-quarter arm 0
        self.zone_bandits: list[tuple[EpsGreedyBandit, EpsGreedyBandit, EpsGreedyBandit]] = []
        self.zone_bi: list[EpsGreedyBandit] = []  # [D31, D32] zone-joint billing-inflation bandits
        if prm.collusion:
            for z in range(5):
                tg = 0.5 * (self.agencies[2 * z].target + self.agencies[2 * z + 1].target)
                self.zone_bandits.append((EpsGreedyBandit(AGENCY_ARMS, nearest_arm_lower(AGENCY_ARMS, tg)),
                                          EpsGreedyBandit(PAD_ARMS, 0, start_t=BURN_IN_STEPS),
                                          EpsGreedyBandit(WH_ARMS, 0)))
                self.zone_bi.append(EpsGreedyBandit(BI_ARMS, 0))
        self.zone_act_q = np.zeros(5, dtype=np.int64)  # months of the quarter with act = 1 for both zone agencies
        self.bi_t = np.zeros(10)  # bi_k,t of the current month [D32]
        self.n_draw23 = 0  # stream 23 draw pairs consumed [CODE billing inflation]
        self.n_draw24 = 0  # stream 24 draws consumed
        self.inflcb_due = np.zeros(10)  # InflCB_k to collect in step 7 of the detection month [D32]
        self.p_gray = (1.0 + prm.mu_g) * float(wbar0.mean())
        self.u_M = u0.copy()  # agency Medicaid cost u^M_kt [D24]
        self.u_P = u0.copy()  # agency private cost u^P_kt [D24]
        self.p_k = u0 * (1.0 + self._markups())
        # Medicaid index state [C06]
        self.r_mcd = R_BASE_0
        self.r_idx_q: float | None = None
        self.r_true_q: float | None = None
        self.r_mcd_hist = np.zeros(STEPS)
        self.r_true_hist = np.zeros(STEPS)
        self.r_idxref_hist = np.zeros(STEPS)  # [I01] indexed rate on the uncut base, max(rbu_t, r_idx_q) (r_mcd_t when M_rcut_t = 1)
        self.r_trueref_hist = np.zeros(STEPS)  # [I01] true-cost analogue
        self.cb_t = 0.0  # [I02] payer-facing MoE clawback billed this month
        self.gcut_cb = 0.0  # [I02] cut part of the fund-paid backfill this month (per delivered agency Medicaid hour)
        self.r_sh_q: float | None = None  # [G04] shadow index (I_idx = 1; updated through a suspension)
        self.r_ref_hist = np.zeros(STEPS)  # [G04] reference rate r_ref_t
        self.gp_t = 0.0  # [G04] rate-gap payment per delivered agency Medicaid hour of the current month
        self.rf = 0.0  # [H05] ring-fenced surcharge balance RF_t (RF_24 = 0)
        self.s_t = 0.0  # [H05] surcharge collected this month
        self.e_t = False  # [H05] episode indicator
        self.gp_raw = 0.0
        self.gpm_sh = 0.0
        self.gp_gcut = 0.0
        self.cut_ph = 0.0
        self.cov_ph = 0.0
        self.r_sh_aud: float | None = None  # [H20] audited shadow index (o_hr_med instead of reported overhead; logged only)
        self.r_ref_aud_hist = np.zeros(STEPS)  # [H20] audited reference rate
        self.pd_B = np.zeros(N_H)  # [G02] baseline weighted replacement hours B_h (month 23)
        self.pd_key: dict[str, np.ndarray] | None = None  # [G03] C24 identity key (slot, entry month, y, sd, u_acc)
        self.o_rep_med_q = math.nan
        self.padcb_due = np.zeros(10)
        # aide hazard calibration (once per run at t = 0, identical across combos) [C09]
        o0 = np.maximum(self.a_oraw, MW * self.a_city)
        w_ag0 = np.maximum(np.maximum(20.0, MW * self.a_city), self.a_b)
        w_ip0 = np.maximum(np.maximum(20.0, MW * self.a_city), self.a_ipw)
        pay0 = np.where(self.a_sec == SEC_AGENCY, w_ag0, np.where(self.a_sec == SEC_IP, w_ip0, self.p_gray - 0.0))
        rel0 = (pay0 - o0) / o0
        fac0 = np.where(self.a_ten < 12, prm.nh_mult, 1.0) * np.exp(-prm.gamma_ret * rel0)
        self.h_base = prm.h_avg / float(fac0.mean())
        h0 = np.minimum(0.5, self.h_base * fac0)
        if not (self.h_base > 0 and abs(float(h0.mean()) - prm.h_avg) <= 1e-9):
            self._fail("aide pool")
        self.E0 = float(h0.sum())
        self.relE: list[float] = []  # relE_t on expected formal earnings, evaluated at the end of month t [D09]
        self._init_metrics()

    # -------------------------------------------------------------------------------------------------
    def _fail(self, key: str) -> None:
        self.code_fail[key] = self.code_fail.get(key, 0) + 1

    def _reset_state(self, slots: np.ndarray, entry_t: int) -> None:
        """Per-slot dynamic state for new households (t=0 or replacement entrants)."""
        if not hasattr(self, "h_mode"):
            z_i = lambda dt: np.zeros(N_H, dtype=dt)
            self.h_gifted = z_i(bool)
            self.h_gift_t = np.full(N_H, -1, dtype=np.int64)
            self.h_gift_amt = z_i(np.float64)
            self.h_trig = z_i(bool)
            self.h_trig_t = np.full(N_H, -1, dtype=np.int64)
            self.h_elig = np.full(N_H, NEVER, dtype=np.int64)
            self.h_pen = z_i(np.int64)
            self.h_mode = np.full(N_H, -1, dtype=np.int64)
            self.h_agency = np.full(N_H, -1, dtype=np.int64)
            self.h_sub = z_i(bool)
            self.h_failed = z_i(bool)
            self.h_fill = np.ones((N_H, N_MODES))
            self.h_cs = z_i(np.float64)
            self.h_pooled = z_i(bool)
            self.h_forced = z_i(bool)
            self.h_ae_last = z_i(bool)
            self.h_ae_n2 = z_i(bool)
            self.h_cohort = z_i(bool)
            self.h_p23 = z_i(bool)
            self.h_lr24 = z_i(np.float64)
            self.h_first_oop = np.full(N_H, -1, dtype=np.int64)
            self.h_MO = z_i(np.float64)
            self.h_gray_aide = np.full((N_H, 2), -1, dtype=np.int64)
            self.h_adopt_t = np.full(N_H, -1, dtype=np.int64)
            self.h_adopt_ok = z_i(bool)
            self.h_paid12 = z_i(np.float64)
            self.h_ae12 = z_i(np.int64)
            self.h_entry = z_i(np.int64)
            self.h_need_change = z_i(bool)
            # voucher ledger [C11]: real subscription (rs_*) and ghost subscription (gs_*) per slot
            self.rs_ver = z_i(bool)
            self.rs_vcnt = z_i(np.int64)
            self.rs_held = z_i(np.float64)
            self.rs_heldf = z_i(bool)
            self.rs_heldfa = z_i(np.float64)
            self.gs_on = z_i(bool)
            self.gs_ver = z_i(bool)
            self.gs_vcnt = z_i(np.int64)
            self.gs_held = z_i(np.float64)
            # Medicaid waitlist [C04]
            self.h_wl = z_i(bool)
            self.h_mcd_unmet = z_i(bool)
            # last alive month values for cohort accounting [C05]
            self.h_last_adl = z_i(np.float64)
            self.h_last_oth = z_i(np.float64)
            self.h_last_n = z_i(np.int64)
            self.h_last_e = z_i(bool)  # [D30] eligible (past its eligibility start) in the last alive month
            self.h_s59 = z_i(bool)  # [D27] CH11 fixed set S59
            self.h_a_hist = np.zeros((N_H, 3))
            self.h_a_cnt = z_i(np.int64)
            self.h_tu12 = z_i(bool)
            self.h_tu_base = z_i(bool)
            # iter_004: CH9 accumulators (paid Medicaid, total delivered, family-IP, all-IP hours), ever-eligible flag in
            # 24..143, CH10 subscription start month of base-set members [D16]
            self.h_ch9 = np.zeros((N_H, 4))
            self.h_ever_elig = z_i(bool)
            self.h_bsub_t = np.full(N_H, -1, dtype=np.int64)
        s = slots
        self.h_gifted[s] = False
        self.h_gift_t[s] = -1
        self.h_gift_amt[s] = 0.0
        self.h_trig[s] = False
        self.h_trig_t[s] = -1
        self.h_elig[s] = NEVER
        self.h_pen[s] = 0
        self.h_mode[s] = -1
        self.h_agency[s] = -1
        self.h_sub[s] = False
        self.h_failed[s] = False
        self.h_fill[s] = 1.0
        self.h_cs[s] = 0.0
        self.h_pooled[s] = False
        self.h_forced[s] = False
        self.h_ae_last[s] = False
        self.h_ae_n2[s] = False
        self.h_cohort[s] = False
        self.h_p23[s] = False
        self.h_lr24[s] = 0.0
        self.h_first_oop[s] = -1
        self.h_MO[s] = 0.0
        self.h_gray_aide[s] = -1
        self.h_adopt_t[s] = -1
        self.h_adopt_ok[s] = False
        self.h_paid12[s] = 0.0
        self.h_ae12[s] = 0
        self.h_entry[s] = entry_t
        self.h_need_change[s] = False
        self.rs_ver[s] = False
        self.rs_vcnt[s] = 0
        self.rs_held[s] = 0.0
        self.rs_heldf[s] = False
        self.rs_heldfa[s] = 0.0
        self.gs_on[s] = False
        self.gs_ver[s] = False
        self.gs_vcnt[s] = 0
        self.gs_held[s] = 0.0
        self.h_wl[s] = False
        self.h_mcd_unmet[s] = False
        self.h_last_adl[s] = 0.0
        self.h_last_oth[s] = 0.0
        self.h_last_n[s] = 0
        self.h_last_e[s] = False
        self.h_s59[s] = False
        self.h_a_hist[s] = 0.0
        self.h_a_cnt[s] = 0
        self.h_tu12[s] = False
        self.h_tu_base[s] = False
        self.h_ch9[s] = 0.0
        self.h_ever_elig[s] = False
        self.h_bsub_t[s] = -1

    def _init_metrics(self) -> None:
        z = lambda: np.zeros(STEPS)
        self.m: dict[str, Any] = {
            # cohort accounting (alive and post-death parts per month) [C05]
            "o1_num": z(), "o1_den": z(), "pd_w": z(), "p23_num": z(), "p23_den": z(), "p23_pd": z(),
            "o1_all_num": z(), "o1_all_den": z(),
            "o3_num": 0.0, "o3_den": 0.0, "o3_pd": 0.0, "o4_events": 0, "c24_deaths": 0, "censored_mm": 0,
            "pd_chat": 0.0, "c24_size": 0,
            "vout": 0.0, "sup": 0.0, "credit": 0.0, "medbase": 0.0, "rev": 0.0, "medrec": 0.0, "g_backstop": 0.0,
            "out_t": z(), "a_identity_max": 0.0, "chat_neg": 0,
            # earmark shadow [C03]
            "sh_S0": 0.0, "sh_S1": 0.0, "dw_avoid": 0.0, "dw_exit": 0.0,
            # Medicaid metrics [C04]
            "req_ag_mcd": 0.0, "acc_ag_mcd": 0.0, "auth_mcd": 0.0, "deliv_mcd": 0.0, "auth_wl": 0.0,
            "acc_num_t": z(), "acc_den_t": z(), "auth_num_t": z(), "auth_den_t": z(),
            "h_agency": 0.0, "h_ip": 0.0, "h_gray": 0.0, "h_inf": 0.0,
            "imb": [], "sg": np.full(STEPS, np.nan), "mcd_share_burn": [],
            # voucher [C10-C12]
            "leak_gross": 0.0, "claw": 0.0, "vp_ghost": 0.0, "forfeit": 0.0, "vp_total": 0.0,
            "raas_oop_sum": 0.0, "raas_units": 0, "vc_legit_sum": 0.0, "vc_legit_n": 0,
            "to_num": 0.0, "addon_rev36": 0.0, "vend_rev36": 0.0, "fr_hat": math.nan, "det_kind": "",
            "pooled_mm": 0, "ag_mm": 0, "pool_phi": 0.0, "pool_solo": 0.0, "nb_num": 0, "nb_den": 0,
            "proto": 0, "proto_split": 0, "coalitions": 0,
            "price_mean": [], "markups": [], "p_gray": [], "clip_hi": 0, "clip_lo": 0,
            "formal_head": z(), "formal_wage": np.full(STEPS, np.nan), "outside_wage": z(), "gray_head": z(),
            "pool": z(), "seps": z(), "ents": z(),
            "vendor_price": [], "fr_play": np.zeros(4), "rb_play": np.zeros(3), "ao_play": np.zeros(3),
            "sc_play": np.zeros(2), "vend_rev": 0.0, "vend_prof": 0.0,
            "pad_play": np.zeros(4), "wh_play": np.zeros(3), "pad_det": 0, "padcb": 0.0, "pad_ex_gross": 0.0,
            "exits_dom": 0, "gifts": 0, "pen_months": [], "rev_top": 0.0, "lags": [], "onset_n": 0, "onset_liq": 0,
            "ch3_n": 0, "ch3_ret": 0, "debar": -1, "exit": -1, "waived": 0.0, "fund_min": 0.0,
            "g": z(), "rmcd": z(),
            # CH7 [C18]
            "f_seps": 0, "f_ents": 0, "f_aide_months": 0,
            "tu_den": 0, "tu_num": 0,
            "sup_t": z(),
            "wf": [], "hours_offered_ag": 0.0, "hours_dag": 0.0, "gray_removed": 0, "cb_check": None, "d21_step7": None,
            # iter_004 [D01-D20]
            "cb": 0.0, "cbc": 0.0, "cbu": 0.0, "fr_path": [], "rb_path": [], "rb_play_d03": np.zeros(3),
            "fip": 0.0, "fampay": 0.0, "deliv_mcd_ex": 0.0, "auth_fip": 0.0,
            "acc_sd_num": np.zeros(2), "acc_sd_den": np.zeros(2),
            # iter_006 [E02, E05] case-cost credit diagnostics and the top z_h quintile access (reported, not enforced)
            "cr_hours": 0.0, "cr_w1kz": 0.0, "cr_gt8": 0.0, "cpay_max": 0.0, "cr_atcap": 0.0, "credit_paid": 0.0,
            "pi_R": 0.0, "pi_cash": 0.0, "su": 0.0, "un_sum": 0.0, "acc_ztop_num": 0.0, "acc_ztop_den": 0.0,
            "acc_chk": 0, "margin_chk_max": 0.0,
            "rg": 0.0, "rg_hours": 0.0, "rg_atcap": 0.0, "rg_act_m": 0, "rg_gp_sum": 0.0, "unpaid_rg": 0.0,  # [G04]
            "rg_t": np.zeros(STEPS), "gp_path": np.zeros(STEPS), "rref_path": np.zeros(STEPS),
            # [H03-H05, H20] iter_009 accumulators (no random numbers; enter no agent decision)
            "medbase_t": np.zeros(STEPS), "gpraw_path": np.zeros(STEPS), "cut_sum": 0.0, "cov_sum": 0.0, "gcut_paid": 0.0,
            "trp_num": 0.0, "cbm": 0.0, "cb_t": np.zeros(STEPS), "rev_path": np.zeros(STEPS), "s0_t": np.zeros(STEPS),
            "s1_t": np.zeros(STEPS), "e_path": np.zeros(STEPS), "dw_avoid_tau": 0.0, "dw_exit_tau": 0.0,  # [I02, I07, I08]
            "moe_withheld": 0.0, "moe_withheld_sh": 0.0, "revS": 0.0, "supcut": 0.0, "rf_u": 0.0, "rf_max": 0.0,
            "S0a": 0.0, "S1a": 0.0, "e_m": 0, "rgpad": 0.0, "exits_top_e": 0, "surch_max": 0.0,
            "pr_t": np.ones(STEPS), "rationed": 0.0, "rationed_t": z(), "auth_ip": 0.0,
            "unpaid_sup": 0.0, "unpaid_credit": 0.0, "unpaid_v": 0.0, "ip_cost_budget_viol": 0,
            "msp_t": np.ones(STEPS), "ext": 0.0, "relE_t": np.full(STEPS, np.nan), "uf_t": np.full(STEPS, np.nan),
            "ip_head": z(),
            "a_min": math.inf, "a_max": -math.inf, "a_vals": [], "chat_vals": [],
            "ch9": np.zeros(4), "ch9_modes": np.zeros((2, 3)), "fam_ip_num": 0.0, "fam_ip_den": 0.0,
            "signup_n": 0, "active_mm": 0, "ret_n": 0, "ret_k": 0,
            # iter_005 [D22-D42]
            "t_launch": 24, "infl_det": 0, "infl_det_months": [], "ph": 0.0, "ic": 0.0, "inflcb": 0.0,
            "bi_play": np.zeros(4), "bi_act_km": 0, "ph_cap_viol": 0, "cph_max_excess": 0.0,
            "k1_num": 0.0, "k1_den": 0.0, "k1_num_t": z(), "k1_den_t": z(), "auth_sum": 0.0, "authn_sum": 0.0,
            "ext_na": 0.0, "cf_post": 0.0, "cf_fb_pool": 0, "cf_fb_chat": 0, "ae_n": np.zeros(3), "mm_n": np.zeros(3),
            "conv_share": [], "acc_z": np.zeros((2, 10)), "planning_g2": 0, "planning_band": 0,
            "ne_t": z(), "pr_min_launch": 1.0,
            "s59_auth": 0.0, "s59_tot": 0.0, "s59_ae": 0.0, "s59_mm": 0,
            "cf_min": math.inf, "cf_max": -math.inf, "cf_meds": [],
        }

    # -------------------------------------------------------------------------------------------------
    def levers(self) -> Combo:
        return self.planner.levers(self.t)

    def idx_suspended(self, t: int) -> bool:
        return self.prm.idx_suspend_onset >= 0 and t >= self.prm.idx_suspend_onset

    def r_base(self, t: int) -> float:
        cut = self.prm.mcd_cut_mult if (self.prm.mcd_cut_onset >= 0 and t >= self.prm.mcd_cut_onset) else 1.0
        return R_BASE_0 * (1.0 + self.prm.d_r) ** (t // 12) * cut

    def r_ipb(self, t: int) -> float:
        return R_IPB_0 * (1.0 + self.prm.d_r) ** (t // 12)

    def pi_det_t(self, t: int) -> float:
        p = self.prm
        if p.pi_det_mult_onset >= 0 and t >= p.pi_det_mult_onset:
            return min(10.0 * p.pi_det, 0.20)
        return p.pi_det

    def c_full_t(self, t: int) -> float:
        p = self.prm
        return p.c_full * (1.5 if (p.c_full_shock_onset >= 0 and t >= p.c_full_shock_onset) else 1.0)

    def m_out(self, t: int) -> float:
        return 1.15 if (self.prm.outside_onset >= 0 and t >= self.prm.outside_onset) else 1.0

    def m_sp(self, t: int, F_lev: float) -> float:
        """[D08] floor spillover M_sp_t = 1 + e_sp*max(0, F_t - 25)/25 for t >= 36, else 1."""
        return 1.0 + self.prm.e_sp * max(0.0, F_lev - 25.0) / 25.0 if t >= 36 else 1.0

    def m_o(self, t: int, F_lev: float) -> float:
        """M_o_t = M_out_t * M_sp_t (section 3) [D08]."""
        return self.m_out(t) * self.m_sp(t, F_lev)

    def m_ip(self, t: int) -> float:
        """[D07] IP capacity multiplier: 0.5 for t = 48..53 in SC_IP_OUTAGE, else 1."""
        return 0.5 if (self.prm.ip_outage and 48 <= t <= 53) else 1.0

    def bs_off(self, t: int) -> bool:
        """[D10] backstop share bs = 0 (SC_NO_BACKSTOP, SC_REPEAL, t >= 24)."""
        return self.prm.backstop_off_onset >= 0 and t >= self.prm.backstop_off_onset

    def tau_eff(self, t: int, tau: float) -> float:
        """[D11] tau_t = 0 for t >= 60 in SC_REPEAL, else the committed tau."""
        return 0.0 if (self.prm.repeal_onset >= 0 and t >= self.prm.repeal_onset) else tau

    def eps_av_t(self, t: int) -> float:
        p = self.prm
        return p.eps_av_shock if (p.eps_av_shock >= 0 and t >= p.avoid_onset) else p.eps_av

    def kappa_t(self, t: int) -> float:
        if t <= 23:
            return self.kappa
        assert self.kappa_star is not None
        if self.prm.gray_platform_onset >= 0 and t >= self.prm.gray_platform_onset:
            return 0.5 * self.kappa_star
        return self.kappa_star

    def capref_t(self, t: int, cap_lev: float, SB: float, nocap: float) -> float:
        """Payable-test reference of model_type section 6: SB = 0: capref_t = cap*p_R,23*c_full_t/c_full_23; SB = 1: capA_t =
        cap*(p_R,23 + a_23)*c_full_t/c_full_23 (all-in) [D13]; Tier G no-cap variants: +inf."""
        if nocap != 0.0:
            return math.inf
        base = float(self.p_R23) + (float(self.a23) if SB == 1.0 else 0.0)
        return cap_lev * base * self.c_full_t(t) / self.c_full23

    def payable(self, t: int, p_R: float, addon: float, cap_lev: float, SB: float, nocap: float) -> bool:
        """Payable test (SB = 0: p_Rt <= capref_t; SB = 1: p_Rt + a_t <= capA_t; no-cap: always)."""
        return (p_R + (addon if SB == 1.0 else 0.0)) <= self.capref_t(t, cap_lev, SB, nocap) + 1e-12

    def taper(self, y: np.ndarray) -> np.ndarray:
        p = self.prm
        return np.clip((p.y_hi - y) / (p.y_hi - p.y_lo), 0.0, 1.0)

    def _markups(self) -> np.ndarray:
        if self.prm.collusion:
            return np.array([self.zone_bandits[k // 2][0].value for k in range(10)])
        return np.array([a.markup.value for a in self.agencies])

    def _withhold(self) -> np.ndarray:
        if self.prm.collusion:
            return np.array([self.zone_bandits[k // 2][2].value for k in range(10)])
        return np.array([a.wh.value for a in self.agencies])

    def _pad_arm(self, k: int) -> float:
        if self.prm.collusion:
            return self.zone_bandits[k // 2][1].value
        return self.agencies[k].pad.value

    def _ff(self, F_lev: float) -> np.ndarray:
        return np.maximum(F_lev, MW * self.a_city)

    def _w_agency(self, F_lev: float) -> np.ndarray:
        return np.maximum(self._ff(F_lev), self.a_b * (1.0 + self.g))

    def _w_ip(self, F_lev: float, cf: float) -> np.ndarray:
        return np.maximum(self._ff(F_lev), self.a_ipw + cf)

    def _wbar(self, F_lev: float) -> np.ndarray:
        w = self._w_agency(F_lev)
        out = np.empty(10)
        for k in range(10):
            msk = (self.a_sec == SEC_AGENCY) & (self.a_agency == k)
            out[k] = float(w[msk].mean()) if msk.any() else max(F_lev, B_MED * (1.0 + self.g))
        return out

    def hours(self) -> dict[str, np.ndarray]:
        p = self.prm
        n = self.h_n
        H = np.where(n > 0, 4.33 * self.h_hw, 0.0)
        f = np.where(n == 2, p.f_adl_2, np.where(n == 1, p.f_adl_1, 0.0))
        H_adl = f * H
        H_oth = H - H_adl
        nv = np.where(n == 2, 30.0, np.where(n == 1, np.minimum(30.0, np.maximum(4.0, np.floor(H / 2.0 + 0.5))), 1.0))
        dH = self.h_s_h * (H_oth + p.psi * H_adl) - p.kappa_alert
        dH = np.where(n > 0, dH, 0.0)
        den = H_oth + p.psi * H_adl
        sub_adl_frac = np.where(den > 0, p.psi * H_adl / np.where(den > 0, den, 1.0), 0.0)
        return {"H": H, "f": f, "H_adl": H_adl, "H_oth": H_oth, "nv": nv, "dH": dH, "sub_adl_frac": sub_adl_frac}

    # -------------------------------------------------------------------------------------------------
    def snapshot(self) -> ElderCareModel:
        return copy.deepcopy(self)

    def set_combo(self, combo: Combo, res: float = 0.0) -> None:
        """Commit the combo at t = 24 with its launch reserve Res = Rm*Ohat (0 when Rm = 0) [D23]."""
        self.planner.combo = tuple(float(c) for c in combo)  # type: ignore[assignment]
        self.planner.res = float(res) if combo[10] > 0 else 0.0

    # -------------------------------------------------------------------------------------------------
    def _forfeit_real(self, mask: np.ndarray) -> None:
        """A real subscription ended before verification: its held claims are forfeited (never paid) [C11]."""
        if mask.any():
            self.m["forfeit"] += float(self.rs_held[mask].sum()) if self.t >= 24 else 0.0
            self.rs_held[mask] = 0.0
            self.rs_heldf[mask] = False
            self.rs_heldfa[mask] = 0.0
            self.rs_vcnt[mask] = 0
            self.rs_ver[mask] = False

    def _end_ghost(self, mask: np.ndarray) -> None:
        if mask.any():
            self.m["forfeit"] += float(self.gs_held[mask].sum()) if self.t >= 24 else 0.0
            self.gs_on[mask] = False
            self.gs_held[mask] = 0.0
            self.gs_vcnt[mask] = 0
            self.gs_ver[mask] = False

    def _add_entrants(self, count: int, t: int, F_lev: float, cf: float, kap: float, pid: float,
                      wbar: np.ndarray) -> np.ndarray:
        """Section 3A step 3b: entrant attributes from default_rng([seed, 18, e]) and the initial sector logit."""
        p = self.prm
        tr = self.tr
        if count <= 0:
            return np.zeros(0, dtype=np.int64)
        lat = np.empty(count)
        lon = np.empty(count)
        zone = np.empty(count, dtype=np.int64)
        city = np.empty(count)
        b = np.empty(count)
        ipw = np.empty(count)
        bv = np.empty(count)
        occ = np.empty(count, dtype=np.int64)
        u_sec = np.empty(count)
        for i in range(count):
            e = self.n_entrants + i
            r = np.random.default_rng([int(p.seed), 18, int(e)])
            ti = int(r.choice(tr.n_all, p=self.aide_w))
            la, lo = jitter_lat_lon(tr.lat_all[ti:ti + 1], tr.lon_all[ti:ti + 1], p.jitter_sd_km, r)
            lat[i], lon[i] = float(la[0]), float(lo[0])
            zone[i] = int(tr.zone_all[ti])
            city[i] = float(tr.city_all[ti])
            b[i] = float(p4_aide_wage(r.random(1))[0])
            ipw[i] = float(r.uniform(22.63, 27.44))
            bv[i] = float(r.uniform(0.0, 0.15))
            occ[i] = int(r.choice(3, p=OCC_EMP / OCC_EMP.sum()))
            u_sec[i] = float(r.random())
        self.n_entrants += count
        oraw = OCC_MED[occ] * b / B_MED
        o = np.maximum(self.m_o(t, F_lev) * oraw, MW * city)
        ff = np.maximum(F_lev, MW * city)
        w_ag = np.maximum(ff, b * (1.0 + self.g))
        w_ip = np.maximum(ff, ipw + cf)
        travel = p.c_km * 8.0 * p.trips_per_month
        U = np.empty((count, 4))
        U[:, 0] = (1.0 + bv) * w_ag * H_A * self.sec_util_prev[SEC_AGENCY] - travel
        U[:, 1] = (1.0 + bv) * w_ip * H_A * self.sec_util_prev[SEC_IP] - travel
        U[:, 2] = (self.p_gray - kap) * H_A * self.sec_util_prev[SEC_GRAY] - pid * p.pen_w - travel
        U[:, 3] = o * H_A
        zz = p.lambda_a * U / 1000.0
        zz -= zz.max(axis=1, keepdims=True)
        P = np.exp(zz)
        P /= P.sum(axis=1, keepdims=True)
        if np.any(np.abs(P.sum(axis=1) - 1.0) > 1e-9):
            self._fail("choice twin reuse")
        sec = np.minimum((np.cumsum(P, axis=1) < u_sec[:, None]).sum(axis=1), 3).astype(np.int64)
        wa = wbar[2 * zone]
        wb = wbar[2 * zone + 1]
        agency = np.where(sec == SEC_AGENCY, 2 * zone + (wb > wa).astype(np.int64), -1)
        start = len(self.a_sec)
        ids = np.arange(start, start + count, dtype=np.int64)
        cat = lambda a, v: np.concatenate([a, v])
        self.a_lat = cat(self.a_lat, lat)
        self.a_lon = cat(self.a_lon, lon)
        self.a_zone = cat(self.a_zone, zone)
        self.a_city = cat(self.a_city, city)
        self.a_b = cat(self.a_b, b)
        self.a_b0 = cat(self.a_b0, b.copy())
        self.a_ipw = cat(self.a_ipw, ipw)
        self.a_ipw0 = cat(self.a_ipw0, ipw.copy())
        self.a_beta_val = cat(self.a_beta_val, bv)
        self.a_occ = cat(self.a_occ, occ)
        self.a_oraw = cat(self.a_oraw, oraw)
        self.a_sec = cat(self.a_sec, sec)
        self.a_agency = cat(self.a_agency, agency)
        self.a_ten = cat(self.a_ten, np.zeros(count, dtype=np.int64))
        self.a_util = cat(self.a_util, np.full(count, 0.8))
        self.a_lowcnt = cat(self.a_lowcnt, np.zeros(count, dtype=np.int64))
        self.a_dbar = cat(self.a_dbar, np.full(count, 8.0))
        self.a_entry_t = cat(self.a_entry_t, np.full(count, t, dtype=np.int64))
        return ids

    # -------------------------------------------------------------------------------------------------
    def step(self) -> None:
        p = self.prm
        t = self.t
        pl = self.planner
        comb = pl.combo  # committed combo (Rm, the committed F and I_idx for the fill-phase index) [D23]
        rm_c = float(comb[10])
        # [D23, E1] launch test at step (0), after the scenario shocks (none of which touches the fund) and before any lever
        # is used in month t: T_launch = first t in 24..60 with Fund_t >= Res(y) (start-of-month balance), else 60.
        if 24 <= t <= 60 and pl.t_launch < 0 and (self.fund >= pl.res or t == 60 or rm_c == 0.0):
            pl.t_launch = t
            if t > 24:
                self.h_forced[:] = True  # forced review at T_launch > 24 (the levers change) [D23, E1]
                if self.pr_prev != 1.0:  # E1: pr_{T_launch - 1} = 1 (no credit or index due in the fill phase)
                    self.m["pr_launch_fix"] = float(self.pr_prev)
                    self.pr_prev = 1.0
            self.m["t_launch"] = t
        launched = pl.launched(t)
        lev = self.levers()
        V, tau_c, F_lev, I_idx, cf, L_lag, cap_lev, SB, nocap, sco, _rm, k_adj, rg, _moe, _s = lev  # [G06, H01] rg 12, moe 13, s 14
        cF = (1.0 - sco) * cf  # credit on family-IP hours [D24]
        L_lag_i = round(L_lag)
        tau = self.tau_eff(t, tau_c)  # tau_t (0 from t = 60 in SC_REPEAL) [D11]
        bs0 = self.bs_off(t)  # backstop off [D10]
        m_ip_t = self.m_ip(t)  # IP capacity multiplier [D07]
        m_auth_t = p.auth_cut_mult if (p.auth_cut_onset >= 0 and t >= p.auth_cut_onset) else 1.0  # [D27, F03]
        # [CODE lever discipline] [D13, D23, D24, D25]
        if t < 24 and lev != SQ:
            self._fail("lever discipline")
        if t >= 24 and not launched and (lev[:1] + lev[2:] != SQ[:1] + SQ[2:] or tau_c != comb[1]):
            self._fail("lever discipline")
        if t >= 24 and launched and lev != comb:
            self._fail("lever discipline")
        if launched and (pl.t_launch < 24 or pl.t_launch > 60 or ((pl.t_launch == 24) != (rm_c == 0.0 or pl.res <= 0.0))):
            self._fail("lever discipline")
        if t >= 60 and not launched:
            self._fail("lever discipline")
        if not (0 <= V <= 500 and 0 <= tau_c <= 0.05 and 20 <= F_lev <= 35 and I_idx in (0.0, 1.0) and 0 <= cf <= 8
                and L_lag in (0.0, 1.0, 2.0) and 1.0 <= cap_lev <= 2.0 and (V, L_lag, cap_lev, SB) in VS
                and SB in (0.0, 1.0) and nocap in (0.0, 1.0) and sco in (0.0, 1.0) and (cf, sco) in CC
                and rm_c in (0.0, 2.0) and _rm in (0.0, rm_c)):  # [F10] Rm in {0, 2}
            self._fail("lever discipline")
        # [E01, E10, I09] lever discipline: V = L = SB = Rm = 0, cap = 2, F in {20, 30, 35}, k in {0, 1}; sco = k = 0 when
        # c_f = 0; sco = k = 1 for every policy member with c_f > 0; k = 0 with c_f > 0 only in a Tier T twin.
        # [F10] iter_007: Rm = 2 only in M16 runs (T_launch rule of D23); Rm = 0 everywhere else (T_launch = 24).
        if not (V == 0.0 and L_lag == 0.0 and cap_lev == 2.0 and SB == 0.0 and _rm in (0.0, rm_c) and rm_c in (0.0, 2.0)
                and nocap == 0.0 and F_lev in (20.0, 30.0, 35.0) and k_adj in (0.0, 1.0) and comb[11] in (0.0, 1.0)
                and (pl.t_launch < 0 if t < 24 else ((pl.t_launch == 24) if rm_c == 0.0 else (24 <= pl.t_launch <= 60 or not launched)))):
            self._fail("lever discipline")
        if rm_c == 2.0 and (comb[:1] + (0.0,) + comb[2:] != M16 or self.twin):
            self._fail("lever discipline")
        if cf == 0.0 and (sco != 0.0 or k_adj != 0.0):
            self._fail("lever discipline")
        if t == 24:
            base = comb[:1] + (0.0,) + comb[2:]
            if self.twin:
                if not (comb[4] > 0 and comb[11] == 0.0 and comb[12] == 0.0 and (base[:11] + (1.0,) + base[12:]) in R6):
                    self._fail("lever discipline")
            elif s_zero(comb) not in R10_KEYS:  # [I09] R10 (RV10 keyed by FUNDED; an RV10 run at s = 0, moe = 0 keyed by s = 0)
                self._fail("lever discipline")
        if comb[13] not in (0.0, 1.0) or (comb[13] == 1.0 and comb[12] != 1.0) or comb[14] < 0.0 or comb[1] + comb[14] > 0.05 + 1e-12:
            self._fail("lever discipline")  # [H01, H05] moe only with rg = 1; joint cap tau + s <= 0.05
        if rg not in (0.0, 1.0) or (rg == 1.0 and (not launched or comb[12] != 1.0)) or comb[12] not in (0.0, 1.0):
            self._fail("lever discipline")  # [G06] rg = 1 only as a committed RG1 lever, used from T_launch (= 24, Rm = 0)
        if p.repeal_onset >= 0 and t >= p.repeal_onset and tau != 0.0:
            self._fail("lever discipline")
        # [D33] conv_h,t re-evaluated at step (0) from month t's family-IP wage (F_t, MW, city_h, c_f_t, sco)
        self.h_conv = self.h_uconv < conv_threshold(p, np.maximum(np.maximum(F_lev, MW * self.h_city), 22.63 + cF))
        if t >= 24:
            self.m["conv_share"].append(float(self.h_conv.mean()))
        # [CODE scenario shocks] M_ip and bs schedules [D07, D10]
        if (m_ip_t != 1.0) != (p.ip_outage and 48 <= t <= 53) or (bs0 != (p.backstop_off_onset >= 0 and t >= 24)):
            self._fail("scenario shocks")
        rb_t = self.r_base(t)
        rip_t = self.r_ipb(t)
        cut = p.mcd_cut_mult if (p.mcd_cut_onset >= 0 and t >= p.mcd_cut_onset) else 1.0
        if abs(rb_t - 45.24 * (1 + p.d_r) ** (t // 12) * cut) > 1e-9 or abs(rip_t - 39.64 * (1 + p.d_r) ** (t // 12)) > 1e-9:
            self._fail("hard constants")
        # [D26, D27, D40] M_rcut_t in {1, 0.9, 0.8} (0.8 only in SC_MCD_CUT20, 0.9 only in SC_MCD_CUT / SC_IDX_SUSPEND_CUT /
        # SC_MCD_CUT_SIG20 [E11, E-SC],
        # each for t >= 36); M_auth_t in {1, 0.85} (0.85 only in SC_AUTH_CUT for t >= 60)
        exp_cut = SC_CUT_SUSP.get(p.scenario, (1.0, -1))[0] if t >= 36 else 1.0  # [H02] M_rcut_t in {1, 0.9, 0.8, 0.7, 0.6}
        exp_auth = ({"SC_AUTH_CUT": 0.85, "SC_AUTH_CUT95": 0.95}.get(p.scenario, 1.0) if t >= 60 else 1.0)  # [F03]
        if cut != exp_cut or m_auth_t != exp_auth:
            self._fail("hard constants")
        pid = self.pi_det_t(t)
        vend = self.vendor
        pool_start = int((self.a_sec >= 0).sum())
        gray_removed = 0
        self.g_hist[t] = self.g

        # ---------------- (0) scenario shocks
        if t == 24:
            self.h_p23[:] = (self.h_mode == MODE_AG) | (self.h_mode == MODE_AG_R)
            self.h_cohort[:] = True
            self.h_lr24[:] = self.h_L + self.h_R
            self.y_med24 = float(np.median(self.h_y))
            self.pd_b = self.h_y < self.y_med24  # [F02] b_h (O3's bottom-half indicator), fixed per C24 slot
            self.pd_sd = self.h_sd.copy()  # [F02] sd_h (D06 trait), fixed
            # [G03] C24 identity key (slot order; entry month, y, sd, u_acc) for the paired post-death rule
            self.pd_key = {"entry": self.h_entry.copy(), "y": self.h_y.copy(), "sd": self.h_sd.copy(), "uacc": self.h_uacc.copy()}
            self.h_forced[:] = True
            self.m["c24_size"] = N_H
            self.h_tu_base[:] = (self.h_y < self.y_med24) & (self.taper(self.h_y) > 0) & (self.h_n > 0)
            self.m["tu_den"] = int(self.h_tu_base.sum())
        if p.gray_removal_step == t:
            keys = self.rng_s["shocks"].random(len(self.a_sec))
            gray = np.flatnonzero(self.a_sec == SEC_GRAY)
            n_rm = round(0.30 * len(gray))
            rm = gray[np.argsort(keys[gray], kind="stable")[:n_rm]]
            self.a_sec[rm] = SEC_GONE
            self.a_agency[rm] = -1
            if int((self.a_sec == SEC_GRAY).sum()) != len(gray) - n_rm:
                self._fail("scenario shocks")
            lost = np.isin(self.h_gray_aide, rm).any(axis=1)
            self.h_forced[lost] = True
            self.m["gray_removed"] = n_rm
            gray_removed = n_rm
        if p.asset_step == t:
            self.h_L *= 0.70
            self.h_R *= 0.70
            self.h_E *= 0.80
            self.m["asset_applied"] = self.m.get("asset_applied", 0) + 1

        # ---------------- (1) tier-1 bandits, cost reports and the Medicaid index
        if t % 3 == 0:
            if self.raas_enabled:
                sb_forced = SB == 1.0 and launched  # sc forced to 0 when SB = 1 and t >= T_launch [D13, D23]
                p_prev = vend.price.value  # p_R,t-1 (the arm played in month t-1)
                vend.decide(t, self.rng_s["vendor_bandit"], p.bandit_eps, p.bandit_lr, screen_forced=sb_forced)
                if p.cap_gaming and t == 21:
                    tgt = min(1000.0, 1.5 * vend.price.value)
                    vend.price.idx = int(np.flatnonzero(VENDOR_PRICE_ARMS >= tgt - 1e-9)[0])
                    vend.price.played[-1] = vend.price.idx
                strategic = launched and V > 0.0 and not self.debarred and not vend.exited  # [D22, D23]
                if strategic:
                    # Step 1 order [D21]: all vendor bandit draws above (section 12 order), then the D22 fr rule, then the D03
                    # rebate rule. [D03] previous-quarter inputs (months t-3..t-1)
                    recs = [self.vq.get(tt, (0.0, 0.0, 0.0, 0.0, 0.0)) for tt in range(t - 3, t)]
                    nF = float(np.mean([r_[0] for r_ in recs]))
                    nL = float(np.mean([r_[1] for r_ in recs]))
                    # [D21] nL fallback (no legitimate claim in t-3..t-1, t = 24 included): nL0_t = PT0_t * #{h : real
                    # subscription in t-1 (active or failed) and taper(y_h) > 0}, PT0_t = payable test at month t's price and
                    # add-on (the arms just drawn) against the committed levers; the same nL enters vleg and the rebate rule.
                    pt0 = 1.0 if self.payable(t, vend.price.value, vend.addon.value, cap_lev, SB, nocap) else 0.0
                    nL_fb = nL == 0.0
                    if nL_fb:
                        nL = pt0 * float(self.nsub_tp_prev)
                    csum, cnum = sum(r_[2] for r_ in recs), sum(r_[3] for r_ in recs)
                    cbar = csum / cnum if cnum > 0 else min(V, (1.0 - p.copay) * p_prev)
                    vleg = float(np.mean([r_[4] for r_ in recs]))
                    if vleg == 0.0:
                        vleg = cbar * nL
                    x_in = {"t": float(t), "nF": nF, "nE": float(self.n_elig_prev), "nL": nL, "cbar": cbar, "vleg": vleg,
                            "VPcum": float(self.m["vp_total"]), "PiCum": float(vend.pi_cum), "q_ver": p.q_ver,
                            "q_reb": p.q_reb, "kc": p.kc, "L": float(L_lag_i), "PT0": pt0, "b_up": p.b_up,
                            "NE": float(self.ne_prev)}
                    comps = d22_components(x_in)
                    ev = [c_["ev"] for c_ in comps]
                    vend.fraud.idx = argmax_strict(ev)
                    vend.fraud.played[-1] = vend.fraud.idx
                    sr = d22_rebate_score(x_in, vend.rebate.q)
                    vend.rebate.idx = argmax_lower(sr)
                    vend.rebate.played[-1] = vend.rebate.idx
                    vend.ev_log.append({"t": t, "x": x_in, "ev": ev, "fr": int(vend.fraud.idx), "s_reb": sr,
                                        "rb": int(vend.rebate.idx), "nL_fallback": bool(nL_fb), "pt0": pt0,
                                        "nsub_tp": int(self.nsub_tp_prev), "rb_q": vend.rebate.q.tolist(),
                                        "gain": [c_["gain"] for c_ in comps], "pdet": [c_["pdet"] for c_ in comps],
                                        "claw": [c_["claw"] for c_ in comps], "dloss": comps[0]["dloss"], "b_up": p.b_up})
                    # [CODE voucher and fraud] fr equals the D22 argmax recomputed from the logged inputs (strict 1e-9 rule, E2)
                    if argmax_strict(d22_fraud_ev(dict(x_in))) != vend.fraud.idx:
                        self._fail("voucher and fraud")
                    self.m["fr_play"][vend.fraud.idx] += 1
                    self.m["rb_play_d03"][vend.rebate.idx] += 1
                else:
                    vend.fraud.idx = 0  # fr_t = 0 outside the D22 rule [D22, D23]
                    vend.fraud.played[-1] = 0
                if not vend.exited and t >= 24:
                    self.m["fr_path"].append(float(vend.fraud.value))
                    self.m["rb_path"].append(float(vend.rebate.value))
                    self.m["rb_play"][vend.rebate.idx] += 1
                    self.m["ao_play"][vend.addon.idx] += 1
                    self.m["sc_play"][vend.screen.idx] += 1
                if sb_forced and vend.screen.idx != 0:
                    self._fail("voucher and fraud")
            rab = self.rng_s["agency_bandit"]
            if p.collusion:
                for zb in self.zone_bandits:
                    for bnd in zb:
                        bnd.decide(t, rab, p.bandit_eps, p.bandit_lr)
            else:
                for ag in self.agencies:
                    for bnd in (ag.markup, ag.pad, ag.wh):
                        bnd.decide(t, rab, p.bandit_eps, p.bandit_lr)
            # [D32] billing-inflation bandits (stream 23; k = 1..10, or zones 1..5 under SC_COLLUSION; one explore and one arm
            # draw each, every decision month t = 0..141). Q is updated only if act = 1 in all three months of the quarter;
            # SC_BILL_INFLATE forces arm 0.10 (draws consumed, no Q update).
            r23 = self.rng_s["agency_infl_bandit"]
            forced_bi = 2 if p.bill_inflate else None
            if p.collusion:
                for z, bnd in enumerate(self.zone_bi):
                    if self.zone_act_q[z] < 3:
                        bnd.rewards.clear()
                    self.zone_act_q[z] = 0
                    bnd.decide(t, r23, p.bandit_eps, p.bandit_lr, forced=forced_bi)
                    self.n_draw23 += 1
            else:
                for ag in self.agencies:
                    if ag.act_q < 3:
                        ag.bi.rewards.clear()
                    ag.act_q = 0
                    ag.bi.decide(t, r23, p.bandit_eps, p.bandit_lr, forced=forced_bi)
                    self.n_draw23 += 1
            if t >= 24:
                whv = self._withhold()
                for k in range(10):
                    self.m["wh_play"][int(np.argmin(np.abs(WH_ARMS - whv[k])))] += 1
        if t >= 24 and t % 3 == 0:
            u_aud = self.rng_s["agency_audit"].random(10)
            reps = np.empty(10)
            for k, ag in enumerate(self.agencies):
                if ag.verified:
                    pad = 0.0
                elif p.pad_forced:
                    pad = 0.3
                else:
                    pad = self._pad_arm(k)
                if pad not in (0.0, 0.1, 0.2, 0.3) or (p.pad_forced and not ag.verified and pad != 0.3):
                    self._fail("cost reports")
                self.m["pad_play"][int(np.argmin(np.abs(PAD_ARMS - pad)))] += 1
                reps[k] = ag.o_hr * (1.0 + pad)
                if u_aud[k] < p.p_aud and pad > 0.0:
                    reps[k] = ag.o_hr
                    ag.verified = True
                    ag.detect_month = t
                    self.padcb_due[k] = 2.0 * ag.ex_cum
                    self.m["pad_det"] += 1
            srt = np.sort(reps)
            self.o_rep_med_q = float(0.5 * (srt[4] + srt[5]))
            # [D23] the index is computed from t = 24 with the COMMITTED F and I_idx; it is paid only from T_launch
            if comb[3] == 1.0 and not self.idx_suspended(t):
                gbar = float(np.mean(self.g_hist[t - 3:t]))
                core = (1.0 + p.beta_ben) * max(float(comb[2]), B_MED * (1.0 + gbar))
                # [I01] the 1.05 growth cap runs on the uncut indexed rate (equal to r_mcd_hist wherever M_rcut = 1)
                self.r_idx_q = min(core + self.o_rep_med_q, INDEX_GROWTH_CAP * float(self.r_idxref_hist[t - 12]))
                self.r_true_q = min(core + self.o_hr_med, INDEX_GROWTH_CAP * float(self.r_trueref_hist[t - 12]))
            if comb[3] == 1.0:
                # [G04] D.5 shadow index r_sh_q = min(core_q + o_rep_med_q, 1.05*r_ref_{t_q - 12}) at every index month, suspended
                # or not (the same core and median reported overhead the index uses; no random numbers)
                gbar_s = float(np.mean(self.g_hist[t - 3:t]))
                core_s = (1.0 + p.beta_ben) * max(float(comb[2]), B_MED * (1.0 + gbar_s))
                self.r_sh_q = min(core_s + self.o_rep_med_q, INDEX_GROWTH_CAP * float(self.r_ref_hist[t - 12]))
                # [H20] E.19 audited shadow r_sh^aud on the true median overhead (measurement only; no agent reads it)
                self.r_sh_aud = min(core_s + self.o_hr_med, INDEX_GROWTH_CAP * float(self.r_ref_aud_hist[t - 12]))
            if t >= 27:
                # [D32] billing audits (stream 24, one uniform per agency, k = 1..10) and detection flags
                u_b = self.rng_s["billing_audit"].random(10)
                self.n_draw24 += 10
                for k, ag in enumerate(self.agencies):
                    if u_b[k] < p.p_aud and not ag.bverified and any(b_ > 0.0 for b_ in ag.bi_recent):
                        ag.bverified = True
                        ag.bdetect_month = t
                        self.inflcb_due[k] = 2.0 * ag.ic_cum
                        self.m["infl_det"] += 1
                        self.m["infl_det_months"].append(t)
        # [I01] medicaid_index_supplement_cut_backfill_rule: the fund's index supplement is paid against the uncut base,
        #   sup_ph = max(0, r_idx_q - rbu_t), so r_mcd_t = r_base_t + max(0, r_idx_q - rbu_t). With M_rcut_t = 1 (r_base_t = rbu_t
        #   exactly) this is iter_009's max(r_base_t, r_idx_q), computed by the same expression (bitwise parity); with a cut the
        #   payer's base saving passes to the provider rate and only the rate-gap credit (rg = 1) can backfill it.
        rbu_i = 45.24 * (1.0 + p.d_r) ** (t // 12)
        if I_idx == 1.0 and launched and not self.idx_suspended(t) and self.r_idx_q is not None:
            if cut == 1.0:
                self.r_mcd = max(rb_t, self.r_idx_q)
                r_true = max(rb_t, float(self.r_true_q))
            else:
                self.r_mcd = rb_t + max(0.0, self.r_idx_q - rbu_i)
                r_true = rb_t + max(0.0, float(self.r_true_q) - rbu_i)
            self.r_idxref_hist[t] = max(rbu_i, self.r_idx_q)
            self.r_trueref_hist[t] = max(rbu_i, float(self.r_true_q))
        else:
            self.r_mcd = rb_t
            r_true = rb_t
            self.r_idxref_hist[t] = rbu_i
            self.r_trueref_hist[t] = rbu_i
        if self.idx_suspended(t) and (self.r_mcd != rb_t or r_true != rb_t):
            self._fail("scenario shocks")
        if cut == 1.0 and (self.r_idxref_hist[t] != self.r_mcd or self.r_trueref_hist[t] != r_true):
            self._fail("medicaid rate rule")  # [I01] uncut chain equals the paid chain without a cut
        self.r_mcd_hist[t] = self.r_mcd
        self.r_true_hist[t] = r_true
        ex_t = self.r_mcd - r_true
        if ex_t < -1e-9:
            self._fail("medicaid rate rule")
        self.m["rmcd"][t] = self.r_mcd
        # [G04] D.5 reference rate and rate-gap payment (no random numbers): rbu_t = 45.24*(1 + d_r)^floor(t/12) (uncut);
        #   r_ref_t = rbu_t (I_idx = 0, t < T_launch or no r_sh yet), else max(rbu_t, r_sh_q); act_t = rg*[t >= T_launch]*
        #   [M_rcut_t < 1 or suspended]; gp_t = min(act_t*max(0, r_ref_t - r_mcd_t), 0.30*rbu_t).
        rbu_t = 45.24 * (1.0 + p.d_r) ** (t // 12)
        r_ref = rbu_t if (I_idx != 1.0 or not launched or self.r_sh_q is None) else max(rbu_t, float(self.r_sh_q))
        self.r_ref_hist[t] = r_ref
        self.m["rref_path"][t] = r_ref
        self.r_ref_aud_hist[t] = (rbu_t if (I_idx != 1.0 or not launched or self.r_sh_aud is None)
                                  else max(rbu_t, float(self.r_sh_aud)))  # [H20]
        susp_t = self.idx_suspended(t)
        if cut == 1.0 and not susp_t and abs(r_ref - self.r_mcd) > 1e-9:
            self._fail("rate gap")  # without a cut or a suspension r_ref_t = r_mcd_t exactly (D.5 induction)
        if r_ref < self.r_mcd - 1e-9:
            self._fail("rate gap")
        act_g = rg == 1.0 and launched and (cut < 1.0 or susp_t)
        gap_raw = max(0.0, r_ref - self.r_mcd) if act_g else 0.0
        gp_t = min(gap_raw, RG_CAP_FRAC * rbu_t) if act_g else 0.0
        if (not act_g and gp_t != 0.0) or gp_t < 0.0 or self.r_mcd + gp_t > r_ref + 1e-9 or gp_t > RG_CAP_FRAC * rbu_t + 1e-12:
            self._fail("rate gap")
        if act_g and p.scenario not in ACT10:  # [I05] the credit activates only in ACT10
            self._fail("rate gap")
        # [I02] payer-facing MoE (lever rate_gap_credit_maintenance_of_effort, moe in {0, 1}); replaces iter_009's withholding rule.
        #   cut_t = max(0, rbu_t - r_base_t) (payer's per-hour base saving); cov_t = index-supplement cover of the cut =
        #   max(0, (r_mcd_t - r_base_t) - max(0, r_idx_q - rbu_t)) (0 under I01 wherever the index is paid; 0 without an index);
        #   gcut_t = min(gp_t, cut_t) (credit's cut part), gidx_t = gp_t - gcut_t (index part). The credit is paid in full
        #   (gp^M_t = gp_t: delivered care is never withheld); with moe = 1 the payer is billed the clawback
        #   CB_t = 0.50*pr_t*(gp_t + cov_t)*AGM_tot_t (the fund-paid backfill, credit plus index part), which refills the
        #   ring-fence and is added to the payer's base outlay (MB36). With moe = 0, CB_t = 0.
        moe_c = float(lev[13])
        s_lev = float(lev[14])
        cut_ph = max(0.0, rbu_t - rb_t)
        idxpart = (max(0.0, float(self.r_idx_q) - rbu_t) if (I_idx == 1.0 and launched and not susp_t and self.r_idx_q is not None)
                   else 0.0)
        cov_ph = min(cut_ph, max(0.0, (self.r_mcd - rb_t) - idxpart)) if cut < 1.0 else 0.0
        if cov_ph > 1e-9:
            self._fail("medicaid rate rule")  # [I01] the index supplement never backfills a cut
        cov_ph = 0.0
        gp_raw = gp_t
        gpm_sh = gp_t
        gcut_ph = min(gp_t, cut_ph) if gp_t > 0.0 else 0.0
        if gp_t < -1e-15 or gcut_ph > gp_t + 1e-15:
            self._fail("rate gap")
        self.gp_gcut = gcut_ph
        self.gcut_cb = gcut_ph
        self.gpm_sh = gpm_sh
        self.gp_raw = gp_raw
        self.cut_ph = cut_ph
        self.cov_ph = cov_ph
        # [H05] E.6 episode indicator e_t = rg*[t >= T_launch]*[M_rcut_t < 1 or (I_idx = 1 and suspended)]; s_t = s*e_t
        e_t = rg == 1.0 and launched and (cut < 1.0 or (I_idx == 1.0 and susp_t))
        s_t = s_lev if e_t else 0.0
        if s_lev < 0.0 or tau_c + s_lev > LEVY_CAP + 1e-12 or (s_lev > 0.0 and rg != 1.0 and launched):
            self._fail("lever discipline")  # [I04] joint cap tau + s <= 0.05/1.8
        if (e_t and not act_g) or (act_g and not e_t and not (I_idx == 0.0 and susp_t and cut == 1.0)):
            self._fail("rate gap")
        self.s_t = s_t
        self.e_t = e_t
        if t >= 24:
            self.m["e_m"] += int(e_t)
            self.m["gpraw_path"][t] = gp_raw
        self.gp_t = gp_t
        self.m["gp_path"][t] = gp_t
        gp_atcap = act_g and gap_raw > RG_CAP_FRAC * rbu_t
        vendor_on = self.raas_enabled and not vend.exited
        p_R = vend.price.value
        fr = vend.fraud.value
        r_reb = vend.rebate.value
        addon = vend.addon.value
        screen = vend.screen.value
        if t == 23 and self.raas_enabled:
            self.p_R23 = p_R
            self.a23 = addon

        # ---------------- (2) demography
        rd = self.rng_s["demography"]
        u_mort = rd.random(N_H)
        u_dom = self.rng_s["domicile"].random(N_H)
        u_on = rd.random(N_H)
        u_hw = rd.random(N_H)
        m0_t = p.m0 * (3.0 if (p.pandemic and 36 <= t <= 41) else 1.0)
        mort = m0_t * (1.0 + 2.0 * (self.h_n == 2)) * (1.0 + 1.5 * self.h_ae_last)
        died = u_mort < mort
        rev_t = 0.0
        medrec_t = 0.0
        eps_t = self.eps_av_t(t)
        if died.any():
            d = np.flatnonzero(died)
            X = np.maximum(0.0, self.h_L[d] + self.h_R[d] + self.h_E[d] - self.h_Dbt[d])
            medrec = np.maximum(np.minimum(self.h_MO[d], X), 0.0)
            Xp = X - medrec
            B0 = np.maximum(0.0, Xp - p.ex)
            tau_rev = tau if t >= 24 else 0.0
            if self.s_t > 0.0 and t >= 24:  # [H05] combined levy L_t = tau_t + s_t on base and avoidance (branch: s = 0 is iter_008's)
                tau_rev = tau + self.s_t
            rev_each = tau_rev * B0 * (1.0 - eps_t * tau_rev / 0.05)
            rev_t = float(rev_each.sum())
            if t >= 24 and self.e_t:
                self.m["S0a"] += float(B0.sum())  # [H07] shadow sums over episode deaths
                self.m["S1a"] += float(B0.sum()) * eps_t
                self.m["s0_t"][t] = float(B0.sum())  # [I08] monthly episode-death sums for the Tier S shadow
                self.m["s1_t"][t] = float(B0.sum()) * eps_t
            medrec_t = float(medrec.sum())
            if tau_rev == 0.0 and rev_t != 0.0:
                self._fail("fund and earmark")
            if rev_t > tau_rev * float(B0.sum()) + 1e-6:
                self._fail("fund and earmark")
            if np.any(medrec > np.maximum(self.h_MO[d], 0.0) + 1e-6):
                self._fail("fund and earmark")
            if t >= 24:
                self.m["sh_S0"] += float(B0.sum())
                self.m["sh_S1"] += float(B0.sum()) * eps_t
                # [I07] deadweight on the combined levy L_t = tau_t + s_t (tau-only figure kept beside it)
                self.m["dw_avoid"] += float((tau_rev * B0 * eps_t * tau_rev / 0.05).sum())
                self.m["dw_avoid_tau"] += float((tau * B0 * eps_t * tau / 0.05).sum())
                self.m["rev_top"] += float(rev_each[self.h_W0[d] >= p.w_nat90].sum())
                coh_d = d[self.h_cohort[d]]
                if len(coh_d):
                    self._cohort_death(coh_d, t)
                fo = self.h_first_oop[coh_d]
                self.m["lags"].extend((t - fo[fo >= 0]).tolist())
        exited = np.zeros(N_H, dtype=bool)
        tau_exit = tau if t >= 24 else (float(self.planner.combo[1]) if (p.avoid_onset >= 0 and t >= p.avoid_onset) else 0.0)
        if self.s_t > 0.0 and t >= 24:
            tau_exit = tau + self.s_t  # [H05] the exit hazard acts on the levy in force
        if tau_exit > 0.0:
            h_dom_t = p.h_dom_shock if (p.h_dom_shock >= 0.0 and t >= p.h_dom_onset) else p.h_dom  # [I06]
            exited = (~died) & (self.h_W0 >= p.w_nat90) & (u_dom < h_dom_t * tau_exit / 0.05)
            if t >= 24:
                self.m["exits_dom"] += int(exited.sum())
                if self.e_t:
                    self.m["exits_top_e"] += int(exited.sum())
                ex_i = np.flatnonzero(exited)
                w_ex = self.h_L[ex_i] + self.h_R[ex_i] + self.h_E[ex_i] - self.h_Dbt[ex_i]
                self.m["dw_exit"] += float(tau_exit * np.maximum(0.0, w_ex - p.ex).sum())  # [I07] on L_t
                self.m["dw_exit_tau"] += float(tau * np.maximum(0.0, w_ex - p.ex).sum())
                coh_e = ex_i[self.h_cohort[ex_i]]
                self.m["censored_mm"] += int(len(coh_e) * (STEPS - t))
        gone = np.flatnonzero(died | exited)
        if len(gone):
            gm = np.zeros(N_H, dtype=bool)
            gm[gone] = True
            self._forfeit_real(gm & self.h_sub)
            self._end_ghost(gm & self.gs_on)
            w_mult = 0.75 if (p.asset_step >= 0 and t >= p.asset_step) else 1.0
            new = sample_households(self.rng_s["population"], len(gone), p, self.tr, False, w_mult)
            # flush CH9 accumulators of leaving cohort members that were ever eligible in 24..143 [D16]
            fl = gone[self.h_cohort[gone] & self.h_ever_elig[gone]]
            if len(fl):
                self.m["ch9"] += self.h_ch9[fl].sum(axis=0)
            for k in HH_DRAWN:
                getattr(self, "h_" + k)[gone] = new[k]
            cv_, sd_ = draw_hh_traits(self.rng_s["hh_traits"], len(gone), p)
            self.h_uconv[gone] = cv_
            self.h_sd[gone] = sd_
            self.n_traits += len(gone)
            ua_, ug_ = draw_hh_traits2(self.rng_s["hh_traits2"], len(gone))  # [D26, D34] stream 22, same creation order
            self.h_uacc[gone] = ua_
            self.h_ugift2[gone] = ug_
            self.n_traits2 += len(gone)
            self.hid[gone] = np.arange(self.next_id, self.next_id + len(gone))
            self.next_id += len(gone)
            self._reset_state(gone, entry_t=t)
            # [D33] month t's conversion indicator of the new households (same month-t wage as at step 0)
            self.h_conv[gone] = self.h_uconv[gone] < conv_threshold(
                p, np.maximum(np.maximum(F_lev, MW * self.h_city[gone]), 22.63 + cF))
            lrg = self.h_L[gone] + self.h_R[gone]
            trg = gone[lrg <= p.a_lim]
            self.h_trig[trg] = True
            self.h_trig_t[trg] = t
            self.h_elig[trg] = t + p.d_mcd
        # need transitions
        n_old = self.h_n.copy()
        on = (self.h_n == 0) & (u_on < p.onset_haz)
        pg = (self.h_n == 1) & (u_on < p.prog_haz)
        new_n = self.h_n.copy()
        new_n[on] = 1
        new_n[pg] = 2
        new_n[self.h_ae_n2 & (new_n > 0)] = 2
        self.h_ae_n2[:] = False
        chg = new_n != n_old
        if len(gone):
            chg[gone] = False
        self.h_n = new_n
        if chg.any():
            c = np.flatnonzero(chg)
            self.h_hw[c] = np.where(new_n[c] == 1, 8.0 + 12.0 * u_hw[c], 30.0 + 26.0 * u_hw[c])
            became2 = c[(new_n[c] == 2) & (n_old[c] != 2)]
            self.h_theta[became2] += p.theta_inc_n2
            self.h_forced[c] = True
            if t >= 24:
                ons = c[(n_old[c] == 0) & self.h_cohort[c]]
                if len(ons):
                    pref = self.p_k.reshape(5, 2).mean(axis=1)[self.h_zone[ons]]
                    self.m["onset_n"] += len(ons)
                    self.m["onset_liq"] += int((self.h_L[ons] >= 12.0 * pref * 4.33 * self.h_hw[ons]).sum())
        self.h_need_change = chg
        if len(self.h_n) != N_H:
            self._fail("cohort accounting")

        # ---------------- (3) aides: separations, entry, sector choice [C09]
        if t == 24 and self.kappa_star is None:
            self.kappa_star = float(np.mean(self.kappa_hist[18:24]))
        kap = self.kappa_t(t)
        n_ids = len(self.a_sec)
        sec_start = self.a_sec.copy()
        w_ag = self._w_agency(F_lev)
        w_ip = self._w_ip(F_lev, cf)
        m_sp_t = self.m_sp(t, F_lev)
        exp_sp = 1.0 if (t < 36 or F_lev <= 25.0) else 1.0 + p.e_sp * (F_lev - 25.0) / 25.0
        if abs(m_sp_t - exp_sp) > 1e-12:
            self._fail("aide pool")
        self.m["msp_t"][t] = m_sp_t
        o_j = np.maximum(self.m_o(t, F_lev) * self.a_oraw, MW * self.a_city)
        seps = 0
        if t >= 1:
            u_sep = np.random.default_rng([int(p.seed), 16, t]).random(n_ids)
            pool = self.a_sec >= 0
            pay = np.where(self.a_sec == SEC_AGENCY, w_ag, np.where(self.a_sec == SEC_IP, w_ip, self.p_gray - kap))
            rel = (pay - o_j) / o_j
            hz = np.where(self.a_sec == SEC_OUTSIDE, p.h_avg,
                          np.minimum(0.5, self.h_base * np.where(self.a_ten < 12, p.nh_mult, 1.0) * np.exp(-p.gamma_ret * rel)))
            if np.any(pool & ((hz < 0.0) | (hz > 0.5 + 1e-12))):
                self._fail("aide pool")
            sep = pool & (u_sep < hz)
            seps = int(sep.sum())
            if t >= 24:
                self.m["f_seps"] += int((sep & ((self.a_sec == SEC_AGENCY) | (self.a_sec == SEC_IP))).sum())
            self.a_sec[sep] = SEC_GONE
            self.a_agency[sep] = -1
        n_ent = 0
        ent_ids = np.zeros(0, dtype=np.int64)
        if t >= 1:
            # [D09] lambda_t = E0*exp(gamma_ent*(relE_{t-ell} - relE_0)), relE_s = relE_0 for s <= 0
            s_lag = t - p.ell_cert
            rel_lag = self.relE[s_lag] if s_lag > 0 else self.relE[0]
            lam_t = self.E0 * math.exp(p.gamma_ent * (rel_lag - self.relE[0]))
            u_e = float(np.random.default_rng([int(p.seed), 17, t]).random())
            n_ent = max(0, int(poisson.ppf(u_e, lam_t)))
            if poisson.cdf(n_ent, lam_t) < u_e - 1e-12 or (n_ent > 0 and poisson.cdf(n_ent - 1, lam_t) >= u_e):
                self._fail("aide pool")
            ent_ids = self._add_entrants(n_ent, t, F_lev, cf, kap, pid, self._wbar(F_lev))
            if t >= 24:
                self.m["f_ents"] += int(((self.a_sec[ent_ids] == SEC_AGENCY) | (self.a_sec[ent_ids] == SEC_IP)).sum())
            w_ag = self._w_agency(F_lev)
            w_ip = self._w_ip(F_lev, cf)
            o_j = np.maximum(self.m_o(t, F_lev) * self.a_oraw, MW * self.a_city)
        if int((self.a_sec >= 0).sum()) != pool_start - seps - gray_removed + n_ent:
            self._fail("aide pool")
        if np.any(o_j < MW * self.a_city - 1e-9):
            self._fail("capacity and floors")
        ra = self.rng_s["aide_choice"]
        u_re = ra.random(n_ids)
        u_ch = ra.random(n_ids)
        u_tie = ra.random(n_ids)
        wbar = self._wbar(F_lev)
        inc = np.zeros(len(self.a_sec), dtype=bool)
        inc[:n_ids] = self.a_sec[:n_ids] >= 0
        forced_a = (self.a_lowcnt[:n_ids] >= 2) | (p.outside_onset == t)
        re_ = np.zeros(len(self.a_sec), dtype=bool)
        re_[:n_ids] = inc[:n_ids] & ((u_re < 0.15) | forced_a)
        if re_.any():
            j = np.flatnonzero(re_)
            fs = np.empty((len(j), 3))
            for si, s in enumerate((SEC_AGENCY, SEC_IP, SEC_GRAY)):
                own = self.a_sec[j] == s
                fs[:, si] = np.where(own, self.a_util[j], self.sec_util_prev[s])
            travel = p.c_km * self.a_dbar[j] * p.trips_per_month
            U = np.empty((len(j), 4))
            U[:, 0] = (1.0 + self.a_beta_val[j]) * w_ag[j] * H_A * fs[:, 0] - travel
            U[:, 1] = (1.0 + self.a_beta_val[j]) * w_ip[j] * H_A * fs[:, 1] - travel
            U[:, 2] = (self.p_gray - kap) * H_A * fs[:, 2] - pid * p.pen_w - travel
            U[:, 3] = o_j[j] * H_A
            cur = self.a_sec[j]
            U -= p.switching_cost_aide * (np.arange(4)[None, :] != cur[:, None])
            z = p.lambda_a * U / 1000.0
            z -= z.max(axis=1, keepdims=True)
            P = np.exp(z)
            P /= P.sum(axis=1, keepdims=True)
            if np.any(np.abs(P.sum(axis=1) - 1.0) > 1e-9):
                self._fail("choice twin reuse")
            ch = np.minimum((np.cumsum(P, axis=1) < u_ch[j][:, None]).sum(axis=1), 3)
            movers = (ch == SEC_AGENCY) & (cur != SEC_AGENCY)
            new_sec = ch.astype(np.int64)
            self.a_sec[j] = new_sec
            zj = self.a_zone[j]
            wa = wbar[2 * zj]
            wb = wbar[2 * zj + 1]
            pick = np.where(wa > wb, 0, np.where(wb > wa, 1, (u_tie[j] < 0.5).astype(np.int64)))
            self.a_agency[j] = np.where(new_sec == SEC_AGENCY, np.where(movers, 2 * zj + pick, self.a_agency[j]), -1)
        # sector tenure for t+1 (entrants: their entry sector counts as the start-of-month sector)
        start_sec = np.concatenate([sec_start, self.a_sec[n_ids:]])
        self.a_ten = np.where(self.a_sec == start_sec, self.a_ten + 1, 0)
        pool_now = self.a_sec >= 0
        n_ag = int((self.a_sec == SEC_AGENCY).sum())
        n_ip = int((self.a_sec == SEC_IP).sum())
        n_gr = int((self.a_sec == SEC_GRAY).sum())
        sg_t = n_gr / max(n_ag + n_ip + n_gr, 1)
        self.m["sg"][t] = sg_t
        self.m["formal_head"][t] = n_ag + n_ip
        self.m["ip_head"][t] = n_ip
        # [D08] competing-employer externality ext_t over OUTSIDE pool persons (after the month's sector choices)
        outs = self.a_sec == SEC_OUTSIDE
        ext_t = float(((o_j - np.maximum(self.m_out(t) * self.a_oraw, MW * self.a_city)) * H_A)[outs].sum())
        if ext_t < -1e-9:
            self._fail("aide pool")
        # [D35] nursing-assistant part ext_NA_t (occ = nursing_assistant, index 2); ExtPub_t = s_pub*ext_NA_t enters O2
        ext_na_t = float(((o_j - np.maximum(self.m_out(t) * self.a_oraw, MW * self.a_city)) * H_A)[outs & (self.a_occ == 2)].sum())
        if ext_na_t < -1e-9 or ext_na_t > ext_t + 1e-6:
            self._fail("aide pool")
        if t >= 24:
            self.m["ext"] += ext_t
            self.m["ext_na"] += ext_na_t
        self.m["gray_head"][t] = n_gr
        self.m["pool"][t] = int(pool_now.sum())
        self.m["seps"][t] = seps
        self.m["ents"][t] = n_ent
        if t >= 24:
            self.m["f_aide_months"] += n_ag + n_ip
        fm = (self.a_sec == SEC_AGENCY) | (self.a_sec == SEC_IP)
        w_formal = np.where(self.a_sec == SEC_AGENCY, w_ag, w_ip)
        if fm.any():
            self.m["formal_wage"][t] = float(w_formal[fm].mean())
        self.m["outside_wage"][t] = float(o_j[pool_now].mean()) if pool_now.any() else math.nan

        # ---- prices after sector choice
        wbar = self._wbar(F_lev)
        u0_k = wbar * (1.0 + p.beta_ben) + self.o_hr
        self.u0_k = u0_k  # gross unit cost u0_kt (E03 acceptance test, E02 margin check)
        self.u_M = u0_k - self.pr_prev * cf  # [D10, D24] Medicaid hours: net of pr_{t-1}*c_f
        self.u_P = u0_k - (1.0 - sco) * self.pr_prev * cf  # [D24] private hours: credit only under sco = 0
        mk = self._markups()
        self.p_k = self.u_P * (1.0 + mk)  # p_kt = u^P_kt*(1 + m_kt) [D24]
        wh = self._withhold()
        if t >= 24:
            self.m["price_mean"].append(float(self.p_k.mean()))
            self.m["markups"].extend(mk.tolist())
            self.m["p_gray"].append(self.p_gray)
            self.m["clip_hi"] += int(self.p_gray >= P_GRAY_HI - 1e-9)
            self.m["clip_lo"] += int(self.p_gray <= P_GRAY_LO + 1e-9)
            if vendor_on:
                self.m["vendor_price"].append(p_R)
        if not (P_GRAY_LO - 1e-9 <= self.p_gray <= P_GRAY_HI + 1e-9):
            self._fail("capacity and floors")

        # ---------------- (4) household mode choice
        hrs = self.hours()
        H = hrs["H"]
        f = hrs["f"]
        nv = hrs["nv"]
        dH = hrs["dH"]
        H_hum_R = H - dH
        H_sub_R = np.maximum(dH, 0.0)
        need = self.h_n > 0
        M = self.h_y / 12.0 + (self.h_L + self.h_R) / p.t_rem
        D = np.maximum(0.0, self.h_y / 12.0 - p.c_live)
        budget = D + self.h_L + self.h_R + 0.5 * self.h_E * self.h_heq
        claims_on = vendor_on and launched and V > 0.0 and not self.debarred  # vouchers paid from T_launch [D23]
        tp = self.taper(self.h_y)
        capref = self.capref_t(t, cap_lev, SB, nocap) if claims_on else math.inf  # SB = 1: all-in reference [D13]
        in_cap = (p_R + (addon if SB == 1.0 else 0.0)) <= capref + 1e-12
        vc = np.maximum(np.minimum(V * tp, (1.0 - p.copay) * p_R), 0.0) if (claims_on and in_cap) else np.zeros(N_H)
        rh = self.rng_s["hh_choice"]
        u_rev = rh.random(N_H)
        u_mode = rh.random(N_H)
        u_agc = rh.random(N_H)
        elig = self.t >= self.h_elig
        An_h = np.minimum(H, 200.0)  # pre-cut authorization [D27, D28]
        A_h = m_auth_t * An_h  # A_h,t = M_auth_t*min(H, 200) [D27]
        cv_h = self.h_fam & self.h_conv & self.h_sd  # CV_h = fam*conv*sd [D05, D06]
        # expected family-IP hours and pay (last month's M_ip and w_fip) [D05]
        fipx = np.where(cv_h, np.minimum(A_h, 60.0) * self.m_ip_prev, 0.0)
        fp_h = self.h_wfip_prev * fipx
        if t >= 24:
            self.h_ever_elig |= self.h_cohort & elig
        cur = self.h_mode
        cur_ok = need & (cur >= 0)
        cur_ok &= ~((cur == MODE_AG_R) | (cur == MODE_INF_R)) | vendor_on
        cur_ok &= ~((cur == MODE_INF) | (cur == MODE_INF_R)) | self.h_fam
        cur_ok &= (cur != MODE_MCD) | elig
        review = need & ((u_rev < p.review_prob) | self.h_forced | ~cur_ok)
        self.h_forced[:] = False
        screened = np.zeros(N_H, dtype=bool)
        if vendor_on and screen == 1.0 and V > 0.0 and launched:
            screened = (self.h_n == 2) & (vc > 0) & ~self.h_sub  # cannot START a subscription [C25]
        idx = np.flatnonzero(review)
        if len(idx):
            zk = self.h_zone[idx]
            pa = self.p_k[2 * zk]
            pb = self.p_k[2 * zk + 1]
            mn = np.minimum(pa, pb)
            wa = np.exp(-p.lambda_p * (pa - mn) / mn)
            wb = np.exp(-p.lambda_p * (pb - mn) / mn)
            pick = (u_agc[idx] >= wa / (wa + wb)).astype(np.int64)
            k_new = 2 * zk + pick
            pk = self.p_k[k_new]
            Hh = H[idx]
            nvh = nv[idx]
            same_pool = self.h_pooled[idx] & (self.h_agency[idx] == k_new)
            oop_ag = np.where(same_pool, self.h_cs[idx], pk * nvh * np.maximum(Hh / nvh, p.m_min))
            hR = np.maximum(H_hum_R[idx], 0.0)
            raas_oop_c = (1.0 - r_reb) * (p_R + addon - vc[idx])
            oop_agr = np.where(same_pool, self.h_cs[idx], pk * nvh * np.maximum(hR / nvh, p.m_min)) + raas_oop_c
            oop = np.zeros((len(idx), N_MODES))
            oop[:, MODE_AG] = oop_ag
            oop[:, MODE_AG_R] = oop_agr
            oop[:, MODE_INF_R] = raas_oop_c
            oop[:, MODE_GRAY] = self.p_gray * Hh
            fz = self.zone_mcd_fill[zk, self.h_sd[idx].astype(np.int64)]  # fill_z,sd [D05, D06]
            fx = fipx[idx]
            Ai = A_h[idx]
            oop[:, MODE_MCD] = np.minimum(np.maximum(0.0, self.h_y[idx] / 12.0 - p.pna),
                                          self.r_ipb(max(t - 1, 0)) * (fx + fz * (Ai - fx)))  # expected capped contribution [D01]
            Q = np.zeros((len(idx), N_MODES))
            Hs = np.maximum(Hh, 1e-9)
            Q[:, MODE_AG] = 1.0
            Q[:, MODE_AG_R] = 1.0 - (1.0 - p.q_sub) * H_sub_R[idx] / Hs
            Q[:, MODE_INF] = p.q_inf * np.minimum(Hh, 60.0) / Hs
            Q[:, MODE_INF_R] = (p.q_inf * np.minimum(hR, 60.0) + p.q_sub * H_sub_R[idx]) / Hs
            Q[:, MODE_GRAY] = p.q_gray
            Q[:, MODE_MCD] = (p.q_inf * fx + fz * (Ai - fx)) / Hs  # Qexp(MCD) [D05]
            fill = self.h_fill[idx].copy()
            fill[:, MODE_MCD] = 1.0  # Qexp(MCD) already carries fill_z,sd
            feas = np.ones((len(idx), N_MODES), dtype=bool)
            feas &= oop <= budget[idx][:, None]
            feas[:, MODE_MCD] = elig[idx]
            feas[:, MODE_NONE] = True
            if not vendor_on:
                feas[:, MODE_AG_R] = False
                feas[:, MODE_INF_R] = False
            scr = screened[idx]
            feas[scr, MODE_AG_R] = False
            feas[scr, MODE_INF_R] = False
            nf = ~self.h_fam[idx]
            feas[nf, MODE_INF] = False
            feas[nf, MODE_INF_R] = False
            Mi = M[idx]
            fpm = np.zeros((len(idx), N_MODES))
            fpm[:, MODE_MCD] = fp_h[idx]  # family pay counted as resources in MCD only [D05]
            U = p.alpha_q * Q * fill + np.log(np.maximum(p.c_floor, Mi[:, None] - oop + fpm))
            U[:, MODE_AG_R] -= self.h_theta[idx]
            U[:, MODE_INF_R] -= self.h_theta[idx]
            fam_cost = p.chi_fam * np.minimum(Hh, 60.0) / 60.0
            U[:, MODE_INF] -= fam_cost
            U[:, MODE_INF_R] -= fam_cost
            U[:, MODE_MCD] -= p.chi_fam * fx / 60.0  # family-IP burden [D05]
            U -= 0.5 * (np.arange(N_MODES)[None, :] != cur[idx][:, None])
            U[:, MODE_GRAY] -= pid * p.pen_h / np.maximum(Mi, 1e-9)
            z = self.h_lam[idx][:, None] * U
            z = np.where(feas, z, -np.inf)
            z -= z.max(axis=1, keepdims=True)
            Pm = np.where(feas, np.exp(z), 0.0)
            Pm /= Pm.sum(axis=1, keepdims=True)
            if np.any(np.abs(Pm.sum(axis=1) - 1.0) > 1e-9):
                self._fail("choice twin reuse")
            choice = np.minimum((np.cumsum(Pm, axis=1) < u_mode[idx][:, None]).sum(axis=1), N_MODES - 1)
            bad = ~feas[np.arange(len(idx)), choice]
            if bad.any():
                choice[bad] = np.argmax(Pm[bad], axis=1)
            if np.any(elig[idx] & ~feas[:, MODE_MCD]):
                self._fail("assets medicaid lookback")
            self.h_mode[idx] = choice
            uses_ag = (choice == MODE_AG) | (choice == MODE_AG_R)
            self.h_agency[idx] = np.where(uses_ag, k_new, -1)
        self.h_mode[~need] = -1
        self.h_agency[~need] = -1
        mode = self.h_mode
        isR = (mode == MODE_AG_R) | (mode == MODE_INF_R)
        if np.any(isR & screened & ~self.h_sub):
            self._fail("voucher and fraud")
        ended = self.h_sub & ~isR
        self._forfeit_real(ended)
        new_sub = isR & ~self.h_sub
        if new_sub.any():
            ns = np.flatnonzero(new_sub)
            self.h_sub[ns] = True
            self.h_failed[ns] = False
            self.rs_ver[ns] = False
            self.rs_vcnt[ns] = 0
            self.rs_held[ns] = 0.0
            self.rs_heldf[ns] = False
            self.rs_heldfa[ns] = 0.0
            if t >= 24:
                first = ns[self.h_adopt_t[ns] < 0]
                self.h_adopt_t[first] = t
                self.h_adopt_ok[first] = (tp[first] > 0) & ((1.0 - r_reb) * (p_R + addon - vc[first]) <= 50.0)
                # CH10 [D16]: base-set sign-ups (voucher-claiming start in 24..35) and first start in 24..131
                nb = ns[self.h_tu_base[ns]]
                if t <= 35:
                    self.m["signup_n"] += int((vc[nb] > 0).sum())
                if t <= 131:
                    fb = nb[self.h_bsub_t[nb] < 0]
                    self.h_bsub_t[fb] = t
        self.h_sub &= isR
        self.h_failed &= self.h_sub
        if not vendor_on and self.h_sub.any():
            self._fail("choice twin reuse")
        active_R = self.h_sub & ~self.h_failed
        H_sub = np.where(active_R, H_sub_R, 0.0)
        H_ind = np.where(active_R, np.maximum(-dH, 0.0), 0.0)
        H_eff = np.where(active_R, H_hum_R, H)  # human hours wanted in R modes (failed unit -> all human)
        # Medicaid waitlist leavers [C04]
        in_mcd = (mode == MODE_MCD) & elig
        self.h_wl |= self.h_mcd_unmet & ~in_mcd & elig & need
        self.h_wl &= ~in_mcd
        self.h_wl &= need & elig

        # ---------------- (5) cooperative stage
        rp = self.rng_s["pooling"]
        u_acc = rp.random(N_H)
        coalitions: list[dict[str, Any]] = []
        pooled = np.zeros(N_H, dtype=bool)
        cs_new = np.zeros(N_H)
        l_vis = H_eff / nv
        for k in range(10):
            cands = np.flatnonzero(((mode == MODE_AG) | (mode == MODE_AG_R)) & (self.h_agency == k))
            if len(cands) == 0:
                continue
            if t >= 24 and len(cands) >= 2:
                dm = haversine_km_matrix(self.h_lat[cands], self.h_lon[cands], self.h_lat[cands], self.h_lon[cands])
                np.fill_diagonal(dm, np.inf)
                self.m["nb_num"] += int((dm.min(axis=1) <= p.r_pool).sum())
            if t >= 24:
                self.m["nb_den"] += len(cands)
            res = run_pooling_for_agency(cands, self.hid, self.h_lat, self.h_lon, nv, l_vis, M, self.h_lam,
                                         self.h_c_coord, u_acc, float(self.p_k[k]), p, rp)
            for msg in res["code_fail"]:
                self._fail(msg)
            if t >= 24:
                self.m["proto"] += res["proto"]
                self.m["proto_split"] += res["proto_split"]
            for co in res["coalitions"]:
                co["k"] = k
                coalitions.append(co)
                pooled[co["hh"]] = True
                cs_new[co["hh"]] = co["cs"]
                if np.any(self.h_agency[co["hh"]] != k) or len(set(self.h_zone[co["hh"]].tolist())) != 1:
                    self._fail("pooling rule")

        # ---------------- (6) matching (offered agency capacity [C24])
        rm = self.rng_s["matching"]
        n_all = len(self.a_sec)
        ag_mask = self.a_sec == SEC_AGENCY
        ipa_mask = self.a_sec == SEC_IP
        cap = np.where(ipa_mask, H_A * m_ip_t, np.where(self.a_sec == SEC_GRAY, H_A, 0.0))  # IP x M_ip_t [D07]
        cap = np.where(ag_mask, H_A * (1.0 - wh[np.maximum(self.a_agency, 0)]), cap)
        offered = cap.copy()
        sag = float(cap[ag_mask].sum())
        a_hours = np.zeros(n_all)
        a_distw = np.zeros(n_all)
        max_d = 0.0
        hum_ag = np.zeros(N_H)
        pay_ag = np.zeros(N_H)
        agp_h = np.zeros(N_H)
        agp_k = np.full(N_H, -1, dtype=np.int64)  # agency serving h's private hours this month [D32]
        ip_h = np.zeros(N_H)
        fip_h = np.zeros(N_H)
        tu_ip_h = np.zeros(N_H)
        ag_mcd_h = np.zeros(N_H)
        gray_h = np.zeros(N_H)
        inf_h = np.zeros(N_H)
        req = np.zeros(N_H)
        is_n2 = self.h_n == 2
        tu = w_ip - (self.a_ipw + cf)
        # family-IP wage and floor top-up [D05, D24]: the family-IP credit is cF = (1 - sco)*c_f
        w_fip = np.maximum(np.maximum(F_lev, MW * self.h_city), 22.63 + cF)
        tu_fip = w_fip - (22.63 + cF)
        # fund budget for IP hours when bs = 0 [D10]: B_t = Fund_t + Rev_t, fixed at the start of step 6
        budget: list[float] | None = [self.fund + rev_t] if bs0 else None
        b_start = self.fund + rev_t
        rationed_t = 0.0
        mcd = np.flatnonzero(in_mcd)
        req[mcd] = A_h[mcd]
        # 8a0 family IP, in household-slot order [D05]
        conv_m = in_mcd & cv_h & need
        for h in np.flatnonzero(conv_m).tolist():
            qf = min(float(A_h[h]), 60.0) * m_ip_t
            kf = (1.0 + p.beta_ben) * float(tu_fip[h]) + cF  # [D24]
            if budget is not None and kf > 0.0:
                eff = min(qf, max(0.0, budget[0]) / kf)
                budget[0] -= kf * eff
                rationed_t += qf - eff
                qf = eff
            fip_h[h] = qf
        if np.any(fip_h > np.minimum(A_h, 60.0) * m_ip_t + 1e-9) or np.any((fip_h > 0) & ~conv_m) or np.any(fip_h < 0):
            self._fail("family IP self-direction")
        if not bs0 and np.any(np.abs(fip_h[conv_m] - np.minimum(A_h[conv_m], 60.0) * m_ip_t) > 1e-9):
            self._fail("family IP self-direction")
        # 8a pool IP: sd_h = 1 households only, hours A_h - fip [D06]
        mcd1 = np.flatnonzero(in_mcd & self.h_sd)
        ip_aides = np.flatnonzero(ipa_mask)
        k_ip = (1.0 + p.beta_ben) * tu + cf
        if len(mcd1):
            order = np.lexsort((rm.random(len(mcd1)), -is_n2[mcd1].astype(np.int64))).tolist()
            dlv, asg, md, rat = match_units(self.h_lat[mcd1], self.h_lon[mcd1], A_h[mcd1] - fip_h[mcd1], order, ip_aides,
                                            self.a_lat, self.a_lon, cap, p.r_max, a_hours, a_distw, k_cost=k_ip, budget=budget)
            rationed_t += rat
            ip_h[mcd1] = dlv
            for ui, lst in enumerate(asg):
                if lst:
                    tu_ip_h[mcd1[ui]] = float(sum(tu[a] * hh_ for a, hh_ in lst))
            max_d = max(max_d, md)
        if np.any((ip_h + fip_h > 0) & ~self.h_sd):
            self._fail("family IP self-direction")
        ip_fund_cost = float(((1.0 + p.beta_ben) * tu_fip + cF)[conv_m] @ fip_h[conv_m]) + float((k_ip * a_hours)[ipa_mask].sum())
        if bs0 and ip_fund_cost > b_start + 1e-6:
            self._fail("fund and earmark")
        b_rem = (budget[0] if budget is not None else 0.0)
        # 8b agency requests (sd_h = 0 households send all A_h here [D06]); acceptance on r_eff = r_base + pr_{t-1}(r_mcd - r_base) [D10]
        r_eff = rb_t + self.pr_prev * (self.r_mcd - rb_t)
        # [G04] the agency expects the gap payment: accept iff r_eff + pr_{t-1}*(cpay_h + gp_t) >= u0*(1 + z_h); with gp_t = 0
        #   the threshold object is r_eff itself (iter_007 arithmetic bitwise)
        r_eff_a = (r_eff + self.pr_prev * gp_t) if gp_t > 0.0 else r_eff
        q_rem = np.where(in_mcd, A_h - fip_h - ip_h, 0.0)
        acc_k = np.full(N_H, -1, dtype=np.int64)
        req_mcd_ag = 0.0
        acc_mcd_ag = 0.0
        z_h = p.sig_acc * (2.0 * self.h_uacc - 1.0)  # case-cost factor z_h in [-sig_acc, sig_acc] [D26]
        # [E03] accept iff r_eff + pr_{t-1}*c_f*(1 + k*z_h) >= u0*(1 + z_h), evaluated as the equivalent
        #   r_eff >= u^M*(1 + z_h) + (1 - k)*pr_{t-1}*c_f*z_h, so k = 1 is iter_005's D26 arithmetic exactly (bitwise).
        kz_add = (1.0 - k_adj) * self.pr_prev * cf * z_h
        # [F07] realized credit per credited agency hour cpay_h,t = min(c_f*(1 + k*z_h), 8.00); the agency expects the capped
        #   credit: accept iff r_eff + pr_{t-1}*cpay_h >= u0*(1 + z_h). The cap term pr_{t-1}*(c_f*(1 + k*z_h) - cpay_h) is
        #   exactly 0.0 where the cap is slack, so those requests keep the iter_006 (k = 1: iter_005 D26) arithmetic bitwise.
        cpay_raw = cf * (1.0 + k_adj * z_h)
        cpay_h = np.minimum(cpay_raw, CREDIT_CAP)
        kz_add = kz_add + self.pr_prev * (cpay_raw - cpay_h)
        req_hs = mcd[q_rem[mcd] > 1e-12]
        for h in req_hs.tolist():
            z = int(self.h_zone[h])
            ks = sorted((2 * z, 2 * z + 1), key=lambda kk: (float(self.u_M[kk]), kk))
            req_mcd_ag += float(q_rem[h])
            zb = min(9, int((z_h[h] + p.sig_acc) / (2.0 * p.sig_acc) * 10.0)) if p.sig_acc > 0.0 else 0
            if t >= 24:
                self.m["acc_z"][0, zb] += float(q_rem[h])
            for kk in ks:
                if r_eff_a >= self.u_M[kk] * (1.0 + z_h[h]) + kz_add[h]:  # [D26, E03, G04]
                    acc_k[h] = kk
                    acc_mcd_ag += float(q_rem[h])
                    if t >= 24:
                        self.m["acc_z"][1, zb] += float(q_rem[h])
                    break
        # [CODE Medicaid rate rule] [E03] gross-cost form of the test for every request (h, both zone agencies): an accepting
        # agency has gross margin >= -1e-9; an agency that refused h (tried before the acceptor, or both) has margin < 1e-9;
        # with k = 1 the gross margin equals r_eff - u^M*(1 + z_h) within 1e-9.
        if len(req_hs):
            zr = z_h[req_hs]
            for off in (0, 1):
                kk_ = 2 * self.h_zone[req_hs] + off
                gross = r_eff_a + self.pr_prev * cpay_h[req_hs] - self.u0_k[kk_] * (1.0 + zr)  # [F07, G04] capped credit, gap
                acc_here = acc_k[req_hs] == kk_
                other = 2 * self.h_zone[req_hs] + (1 - off)
                tried_first = (self.u_M[kk_] < self.u_M[other]) | ((self.u_M[kk_] == self.u_M[other]) & (kk_ < other))
                refused = (acc_k[req_hs] < 0) | ((acc_k[req_hs] == other) & tried_first)
                if np.any(gross[acc_here] < -1e-9) or np.any(gross[refused] >= 1e-9):
                    self._fail("medicaid rate rule")
                if np.any(np.abs(gross - (r_eff_a - self.u_M[kk_] * (1.0 + zr) - kz_add[req_hs])) > 1e-9):
                    self._fail("medicaid rate rule")  # [F07] implemented form == gross capped form (any k)
            self.m["acc_chk"] += int(len(req_hs))
        # 8c agency matching
        dag = 0.0
        priv_billed = np.zeros(10)
        mcd_billed = np.zeros(10)
        solo_mask = ((mode == MODE_AG) | (mode == MODE_AG_R)) & ~pooled
        solo_q = nv * np.maximum(l_vis, p.m_min)
        agmode = (mode == MODE_AG) | (mode == MODE_AG_R)
        req[agmode] = H_eff[agmode]
        for k in range(10):
            cos = [co for co in coalitions if co["k"] == k]
            solo = np.flatnonzero(solo_mask & (self.h_agency == k))
            accm = np.flatnonzero(acc_k == k)
            if not (cos or len(solo) or len(accm)):
                continue
            u_lat = np.concatenate([[co["lat"] for co in cos], self.h_lat[solo], self.h_lat[accm]])
            u_lon = np.concatenate([[co["lon"] for co in cos], self.h_lon[solo], self.h_lon[accm]])
            u_q = np.concatenate([[co["hours"] for co in cos], solo_q[solo], q_rem[accm]])
            u_n2 = np.concatenate([[bool(is_n2[co["hh"]].any()) for co in cos], is_n2[solo], is_n2[accm]]).astype(np.int64)
            dag += float(u_q.sum())
            order = np.lexsort((rm.random(len(u_q)), -u_n2)).tolist()
            aides_k = np.flatnonzero(ag_mask & (self.a_agency == k))
            dlv, asg, md, _ = match_units(u_lat, u_lon, u_q, order, aides_k, self.a_lat, self.a_lon, cap, p.r_max,
                                          a_hours, a_distw)
            max_d = max(max_d, md)
            nc = len(cos)
            for ci, co in enumerate(cos):
                frac = dlv[ci] / co["hours"] if co["hours"] > 0 else 0.0
                hh = co["hh"]
                hum_ag[hh] = frac * H_eff[hh]
                pay_ag[hh] = frac * co["cs"]
                agp_h[hh] = frac * co["cs"] / float(self.p_k[k])
                agp_k[hh] = k
                if t >= 24:
                    self.m["pool_phi"] += float(co["phi"].sum())
                    self.m["pool_solo"] += float(co["solo"].sum())
            ns = len(solo)
            if ns:
                ds = dlv[nc:nc + ns]
                fr_s = ds / np.maximum(solo_q[solo], 1e-12)
                hum_ag[solo] = fr_s * H_eff[solo]
                pay_ag[solo] = self.p_k[k] * ds
                agp_h[solo] = ds
                agp_k[solo] = k
            if len(accm):
                ag_mcd_h[accm] = dlv[nc + ns:]
            priv_billed[k] = float(dlv[: nc + ns].sum())
            mcd_billed[k] = float(dlv[nc + ns:].sum())
            if len(accm) and np.any(r_eff_a < self.u_M[k] * (1.0 + z_h[accm]) + kz_add[accm] - 1e-12):
                self._fail("medicaid rate rule")
        # 8d GRAY
        grh = np.flatnonzero(mode == MODE_GRAY)
        req[grh] = H[grh]
        gray_aides = np.flatnonzero(self.a_sec == SEC_GRAY)
        self.h_gray_aide[:] = -1
        if len(grh):
            order = np.lexsort((rm.random(len(grh)), -is_n2[grh].astype(np.int64))).tolist()
            dlv, asg, md, _ = match_units(self.h_lat[grh], self.h_lon[grh], H[grh], order, gray_aides, self.a_lat,
                                          self.a_lon, cap, p.r_max, a_hours, a_distw)
            gray_h[grh] = dlv
            max_d = max(max_d, md)
            for ui, lst in enumerate(asg):
                for si, (a, _) in enumerate(lst[:2]):
                    self.h_gray_aide[grh[ui], si] = a
        # 8e informal
        infm = (mode == MODE_INF) | (mode == MODE_INF_R)
        inf_h[infm] = np.minimum(H_eff[infm], 60.0)
        if max_d > p.r_max + 1e-9:
            self._fail("pooling rule")
        if np.any(a_hours > offered + 1e-6) or np.any(offered[ag_mask] > H_A * (1.0 - wh[self.a_agency[ag_mask]]) + 1e-9):
            self._fail("capacity and floors")
        if abs(sag - float(offered[ag_mask].sum())) > 1e-6:
            self._fail("capacity and floors")

        # ---------------- (7) settlement
        rs = self.rng_s["settlement"]
        u_det = rs.random(N_H)
        D_hum = hum_ag + ip_h + fip_h + ag_mcd_h + gray_h + inf_h  # family-IP hours are delivered human hours [D05]
        demand = np.where(need, H + H_ind, 0.0)
        unmet = demand - D_hum - H_sub
        if np.any(need & (unmet < -1e-6)) or np.any(D_hum < -1e-9) or np.any(H_sub < -1e-9):
            self._fail("hours conservation")
        if np.any((fip_h > 0) & (inf_h > 0)):
            self._fail("hours conservation")  # a converting household in MCD has informal hours 0 [D05]
        unmet = np.maximum(unmet, 0.0)
        mcd_del = ip_h + ag_mcd_h + fip_h
        fill_mode = np.where(req > 1e-12, np.where(mode == MODE_MCD, mcd_del, np.where(mode == MODE_GRAY, gray_h, hum_ag)) / np.maximum(req, 1e-12), 1.0)
        fill_mode = np.where(infm, 1.0, fill_mode)
        has_mode = need & (mode >= 0)
        hm = np.flatnonzero(has_mode)
        self.h_fill[hm, mode[hm]] = np.minimum(fill_mode[hm], 1.0)
        self.h_forced |= has_mode & (fill_mode < 1.0 - 1e-9) & (mode != MODE_NONE)
        # fill_z,sd: delivered / authorized NON-FAMILY Medicaid hours of the zone's MCD households with the same sd_h [D05, D06]
        nonfam_del = ip_h + ag_mcd_h
        nonfam_auth = A_h - fip_h
        for z in range(5):
            for sdv in (0, 1):
                zm = in_mcd & (self.h_zone == z) & (self.h_sd == bool(sdv))
                auth = float(nonfam_auth[zm].sum())
                self.zone_mcd_fill[z, sdv] = float(nonfam_del[zm].sum()) / auth if auth > 1e-12 else 1.0
        # ---- voucher claims, holds, verification, audits [C10-C12]; amounts here are DUE (before pro-rating by pr_t) [D10]
        rf = self.rng_s["fraud"]
        u_fb = rf.random(N_H)
        u_gh = rf.random(N_H)
        ra_ = self.rng_s["audit"]
        u_au = ra_.random(N_H)  # one audit uniform per household slot (a slot holds a real OR a ghost subscription)
        u_reb = ra_.random(N_H)  # second audit-stream uniform: rebate reveal [C12]
        vpay = np.zeros(N_H)
        vpay_fraud = np.zeros(N_H)
        vpay_legit = np.zeros(N_H)
        vpay_ghost = 0.0
        legit = np.zeros(N_H, dtype=bool)
        mis = np.zeros(N_H, dtype=bool)
        ghost = np.zeros(N_H, dtype=bool)
        found = 0
        n_aud = 0
        n_ver = 0
        n_elig_ct = int((need & (tp > 0) & ~self.h_sub).sum())  # |N_elig_t| (D03 input nE for the next decision)
        if claims_on:
            n_elig = need & (tp > 0) & ~self.h_sub
            self._end_ghost(self.gs_on & ~n_elig)
            G_t = math.floor(fr * int(n_elig.sum()))
            cur_g = np.flatnonzero(self.gs_on)
            if len(cur_g) > G_t:
                drop = cur_g[np.argsort(-u_gh[cur_g], kind="stable")[: len(cur_g) - G_t]]
                dm_ = np.zeros(N_H, dtype=bool)
                dm_[drop] = True
                self._end_ghost(dm_)
            elif len(cur_g) < G_t:
                cand = np.flatnonzero(n_elig & ~self.gs_on)
                add = cand[np.argsort(u_gh[cand], kind="stable")[: G_t - len(cur_g)]]
                self.gs_on[add] = True
                self.gs_ver[add] = False
                self.gs_vcnt[add] = 0
                self.gs_held[add] = 0.0
            if int(self.gs_on.sum()) != G_t or np.any(self.gs_on & ~n_elig):
                self._fail("voucher and fraud")
            legit = active_R & need & (vc > 0)
            failed_c = self.h_sub & self.h_failed & need & (vc > 0)
            mis = failed_c & (u_fb < fr)
            nomis = failed_c & ~mis
            ghost = self.gs_on & (vc > 0)
            claim_r = legit | mis
            if L_lag_i == 0:
                ver_r = np.ones(N_H, dtype=bool)
                ver_g = np.ones(N_H, dtype=bool)
            else:
                ver_r = self.rs_ver.copy()
                ver_g = self.gs_ver.copy()
                self.rs_vcnt[nomis & ~ver_r] = 0
            pay_r = claim_r & ver_r
            vpay[pay_r] += vc[pay_r]
            vpay_fraud[pay_r & mis] += vc[pay_r & mis]
            vpay_legit[pay_r & legit] += vc[pay_r & legit]
            pay_g = ghost & ver_g
            vpay[pay_g] += vc[pay_g]
            vpay_fraud[pay_g] += vc[pay_g]
            vpay_ghost += float(vc[pay_g].sum())
            held_r = claim_r & ~ver_r
            self.rs_held[held_r] += vc[held_r]
            self.rs_vcnt[held_r] += 1
            self.rs_heldf[held_r & mis] = True
            self.rs_heldfa[held_r & mis] += vc[held_r & mis]
            held_g = ghost & ~ver_g
            self.gs_held[held_g] += vc[held_g]
            self.gs_vcnt[held_g] += 1
            cmax = np.minimum(V * tp, (1.0 - p.copay) * p_R) + 1e-9
            if np.any(vc[claim_r | ghost] > cmax[claim_r | ghost]) or np.any((claim_r | ghost) & (self.h_y >= p.y_hi)):
                self._fail("voucher and fraud")
            if (claim_r | ghost).any() and (not in_cap or (nocap == 0.0 and SB == 1.0 and p_R + addon > capref + 1e-9)):
                self._fail("voucher and fraud")
            aud_r = claim_r & (u_au < p.audit_p)
            aud_g = ghost & (u_au < p.audit_p)
            reb = aud_r & legit & (r_reb > 0.0) & (u_reb < p.q_reb)
            found = int(((aud_r & mis) | aud_g | reb).sum())
            n_aud = int(aud_r.sum() + aud_g.sum())
            # verification checks at the end of step 7, in household-slot order [C11]
            if L_lag_i >= 1:
                need_r = self.h_sub & ~self.rs_ver & (self.rs_vcnt >= L_lag_i)
                need_g = self.gs_on & ~self.gs_ver & (self.gs_vcnt >= L_lag_i)
                vslots = np.flatnonzero(need_r | need_g)
                n_ver = len(vslots)
                if n_ver:
                    u_v = self.rng_s["verification"].random(n_ver)
                    for h, uv in zip(vslots.tolist(), u_v.tolist()):
                        if need_r[h]:
                            if self.rs_heldf[h] and uv < p.q_ver:
                                found += 1
                                continue
                            vpay[h] += self.rs_held[h]
                            vpay_fraud[h] += self.rs_heldfa[h]
                            vpay_legit[h] += self.rs_held[h] - self.rs_heldfa[h]
                            self.rs_held[h] = 0.0
                            self.rs_heldf[h] = False
                            self.rs_heldfa[h] = 0.0
                            self.rs_ver[h] = True
                        else:
                            if uv < p.q_ver:
                                found += 1
                                continue
                            vpay[h] += self.gs_held[h]
                            vpay_fraud[h] += self.gs_held[h]
                            vpay_ghost += float(self.gs_held[h])
                            self.gs_held[h] = 0.0
                            self.gs_ver[h] = True
            self.checks_hist[t] = n_aud + n_ver
            if t >= 24 and (t - 24) < 12:
                new_tu = self.h_tu_base & self.h_sub & claim_r & ~self.h_tu12
                self.m["tu_num"] += int(new_tu.sum())
                self.h_tu12 |= new_tu
            # D03 quarter records: nF, nL, claim amount sum and count, legitimate payments (scaled by pr_t below)
            allc = claim_r | ghost
            self.vq[t] = (float(failed_c.sum()), float(legit.sum()), float(vc[allc].sum()), float(allc.sum()), 0.0)
        elif t >= 24 and (vc.any() or self.gs_on.any()):
            self._fail("voucher and fraud")
        self.nsub_tp_prev = int((self.h_sub & (tp > 0)).sum())  # [D21] nL0 count, same units as cost_v below
        self.n_elig_prev = n_elig_ct
        vdue_t = float(vpay.sum())
        # household RaaS OOP (computed before the clawback: it enters the vendor's PiCum)
        claimed = legit  # households with a (legitimate) claim this month pay (1 - r)(p + a - vc)
        raas_oop = np.zeros(N_H)
        raas_oop[active_R] = (1.0 - r_reb) * (p_R + addon - np.where(claimed, vc, 0.0)[active_R])
        hhpay = float(raas_oop.sum())
        cost_v = self.c_full_t(t) * int(self.h_sub.sum())
        # ---- detection event and clawback [D04]: trailing 12-month estimator, collected CBc only. Evaluation order [D21]:
        # (a) VPdue_t = vdue_t fixed above (claims, holds, verification, audits); (b) VPcum_t, PiCum_t with month t at its due
        # value and months < t at paid values; (c) CB_t, CBc_t, CBu_t; (d) B'_t, D'_t, pr_t below; (e) payments pr_t x due.
        cb_t = 0.0
        cbc_t = 0.0
        d21_rec: dict[str, float] | None = None
        if claims_on and found > 0 and self.debar_month < 0:
            w0 = max(24, t - 11)
            n_chk = float(self.checks_hist[w0:t + 1].sum())
            fr_hat = found / max(30.0, n_chk)
            d21_rec = d21_clawback(float(self.m["vp_total"]), vdue_t, hhpay, cost_v, float(vend.pi_cum), fr_hat, p.kc)
            d21_rec.update({"t": float(t), "vp_paid_prev": float(self.m["vp_total"]), "vdue": vdue_t, "hhpay": hhpay,
                            "cost_v": cost_v, "picum_prev": float(vend.pi_cum), "fr_hat": fr_hat, "kc": p.kc})
            vpcum, picum_t = d21_rec["vpcum"], d21_rec["picum"]
            cb_t, cbc_t = d21_rec["cb"], d21_rec["cbc"]
            self.debar_month = t
            self.m["debar"] = t
            self.m["fr_hat"] = fr_hat
            self.m["cb_check"] = (cb_t, fr_hat, vpcum, cbc_t, p.kc, picum_t, found, n_chk)
            if fr_hat > 1.0 + 1e-12 or cbc_t < -1e-12 or cbc_t > cb_t + 1e-6:
                self._fail("voucher and fraud")
            # debarred from t+1: every held claim is forfeited and ghost subscriptions end [C10, C11]
            self._forfeit_real(self.h_sub.copy())
            self.rs_ver[:] = False
            self._end_ghost(self.gs_on.copy())
        # ---- Medicaid base outside the fund, capped contribution [D01, D05]
        MB = rb_t * ag_mcd_h + rip_t * (ip_h + fip_h)
        contrib = np.where(MB > 0.0, np.minimum(np.maximum(0.0, self.h_y / 12.0 - p.pna), MB), 0.0)
        if (np.any(np.abs(contrib - np.minimum(np.maximum(0.0, self.h_y / 12.0 - p.pna), MB)) > 1e-9)
                or np.any(contrib < 0.0) or np.any(contrib > MB + 1e-9)):
            self._fail("assets medicaid lookback")
        self.h_MO += MB - contrib
        medbase_t = float((MB - contrib).sum())
        if np.any(tu < -1e-9) or np.any(tu_fip < -1e-9):
            self._fail("capacity and floors")
        ipa = self.a_sec == SEC_IP
        if np.any(w_ip[ipa] < np.maximum(self._ff(F_lev), self.a_ipw + cf)[ipa] - 1e-9):
            self._fail("capacity and floors")
        if np.any(w_ag < self._ff(F_lev) - 1e-9):
            self._fail("capacity and floors")
        if np.any(np.abs(w_fip - np.maximum(np.maximum(F_lev, MW * self.h_city), 22.63 + cF)) > 1e-9):
            self._fail("capacity and floors")
        if np.any(a_hours[ipa] > H_A * m_ip_t + 1e-6):
            self._fail("capacity and floors")
        ip_hours_tot = float(a_hours[ipa].sum())
        if abs(ip_hours_tot - float(ip_h.sum())) > 1e-6:
            self._fail("hours conservation")
        fip_tot = float(fip_h.sum())
        ag_mcd_tot = float(ag_mcd_h.sum())
        # padding clawbacks collected in the detection month [C06]
        padcb_k = np.zeros(10)
        if t >= 24 and t % 3 == 0:
            padcb_k = self.padcb_due.copy()
            for k, ag in enumerate(self.agencies):
                if ag.detect_month == t and abs(padcb_k[k] - 2.0 * ag.ex_cum) > 1e-6:
                    self._fail("cost reports")
            self.padcb_due[:] = 0.0
        padcb_t = float(padcb_k.sum())
        # ---- billing inflation of credit-eligible private hours (section 4B) [D32]
        act_k = np.array([(sco == 0.0 and cf > 0.0 and launched and not ag.bverified) for ag in self.agencies])
        if p.collusion:
            bq = np.array([self.zone_bi[k // 2].value for k in range(10)])
        else:
            bq = np.array([ag.bi.value for ag in self.agencies])
        bi_k = bq * act_k
        if np.any(~np.isin(bi_k, BI_ARMS)) or np.any((~act_k) & (bi_k != 0.0)):
            self._fail("billing inflation")
        if p.bill_inflate and np.any(act_k & (bi_k != 0.10)):
            self._fail("billing inflation")
        self.bi_t = bi_k
        bi_h = np.where(agp_k >= 0, bi_k[np.maximum(agp_k, 0)], 0.0)
        cph_h = agp_h + np.minimum(bi_h * agp_h, np.maximum(0.0, H - agp_h))  # CPH_h,t (capped at need)
        ph_h = cph_h - agp_h
        if np.any(ph_h < -1e-12) or np.any(cph_h > np.maximum(agp_h, H) + 1e-9):
            self._fail("billing inflation")
        ph_k = np.bincount(np.maximum(agp_k, 0), weights=np.where(agp_k >= 0, ph_h, 0.0), minlength=10)
        cph_tot = float(cph_h.sum())
        inflcb_k = self.inflcb_due.copy()  # InflCB_k collected in step 7 of the detection month
        for k, ag in enumerate(self.agencies):
            if inflcb_k[k] != 0.0 and (ag.bdetect_month != t or abs(inflcb_k[k] - 2.0 * ag.ic_cum) > 1e-6):
                self._fail("billing inflation")
        self.inflcb_due[:] = 0.0
        inflcb_t = float(inflcb_k.sum())
        # ---- pro-rating pr_t [D10] (bs = 1: pr_t = 1)
        supp_due = ag_mcd_tot * (self.r_mcd - rb_t)
        cr_hours_h = (1.0 - sco) * cph_h + ag_mcd_h  # credited agency hours of h (CPH under sco = 0, AGM always)
        # [F07] D'_t credit item = sum_h cpay_h*((1 - sco)*CPH_h + AGM_h) = iter_005's flat term + sum_h (cpay_h - c_f)*hours
        #   (the added term is exactly 0 for k = 0, where cpay_h = c_f)
        cred_ag_due = cf * ((1.0 - sco) * cph_tot + ag_mcd_tot) + float((cpay_h - cf) @ cr_hours_h)  # [D24, D32, E02, F07]
        rg_due = gp_t * ag_mcd_tot  # [G04] D'_t gains gp_t*AGM_tot_t (pro-rated with the other fund items)
        d_prime = (supp_due + cred_ag_due + rg_due + vdue_t) if gp_t > 0.0 else (supp_due + cred_ag_due + vdue_t)
        b_prime, pr_t = d21_prorate(b_rem, cbc_t, padcb_t, d_prime, bs0, inflcb_t)  # (d) [D10, D21, D32]
        if (not bs0 or t <= 23) and pr_t != 1.0:
            self._fail("fund and earmark")
        if not (0.0 <= pr_t <= 1.0):
            self._fail("fund and earmark")
        self.m["pr_t"][t] = pr_t
        vpay = pr_t * vpay
        vpay_fraud = pr_t * vpay_fraud
        vpay_legit = pr_t * vpay_legit
        vpay_ghost *= pr_t
        vp_paid = float(vpay.sum())
        if claims_on:
            r0 = self.vq[t]
            self.vq[t] = (r0[0], r0[1], r0[2], r0[3], float(vpay_legit.sum()))
            self.m["leak_gross"] += float(vpay_fraud.sum())
            self.m["vp_ghost"] += vpay_ghost
        self.m["vp_total"] += vp_paid
        if d21_rec is not None:  # [D21] detection-month evaluation record (tests recompute (a)-(e) from it)
            d21_rec.update({"b_rem": b_rem, "padcb": padcb_t, "b_prime": b_prime, "d_prime": d_prime, "pr": pr_t,
                            "bs0": float(bs0), "vp_paid": vp_paid, "vp_total_after": float(self.m["vp_total"])})
            self.m["d21_step7"] = d21_rec
        if self.m["cb_check"] is not None and self.debar_month == t:
            self.m["cb"] += cb_t
            self.m["cbc"] += cbc_t
            self.m["cbu"] += cb_t - cbc_t
        vout_t = vp_paid - cbc_t
        if t >= 36 and active_R.any():
            self.m["raas_oop_sum"] += float(raas_oop[active_R].sum())
            self.m["raas_units"] += int(active_R.sum())
            self.m["to_num"] += float(raas_oop[active_R].sum()) + float(vc[legit].sum())
            self.m["addon_rev36"] += float(((1.0 - r_reb) * addon) * active_R.sum())
        if t >= 36 and legit.any():
            self.m["vc_legit_sum"] += float(vc[legit].sum())
            self.m["vc_legit_n"] += int(legit.sum())
        # vendor profit (VPrec after pro-rating; only CBc is collected) [D04, D10]
        if vendor_on:
            rev_v = hhpay + vp_paid
            pi_v = rev_v - cost_v - cbc_t
            vend.pi_cum += rev_v - cost_v
            if d21_rec is not None:
                d21_rec["picum_after"] = float(vend.pi_cum)  # month t at its paid value [D21]
            if t >= 24:
                self.m["vend_rev"] += rev_v
                self.m["vend_prof"] += pi_v
            if t >= 36:
                self.m["vend_rev36"] += rev_v
            if vend.record_profit(t, pi_v):
                self.m["exit"] = t
        # ---- fund items: supplement, credit, fund [D05, D10]
        tu_cost = float(((1.0 + p.beta_ben) * tu * a_hours)[ipa].sum())
        fip_tu_cost = float(((1.0 + p.beta_ben) * tu_fip * fip_h).sum())
        sup_t = pr_t * supp_due + tu_cost + fip_tu_cost - padcb_t
        if t >= 24:
            self.m["pad_ex_gross"] += ex_t * ag_mcd_tot
            self.m["padcb"] += padcb_t
            for k, ag in enumerate(self.agencies):
                ag.ex_cum += ex_t * float(mcd_billed[k])
        # [D32] inflated credit received this month; ic_cum = sum over t' = T_launch..t of IC_k,t'
        ic_k = pr_t * cf * ph_k
        if k_adj != 0.0:  # [E02, F07] phantom private hours are credited at cpay_h too (never active in R7: sco = 1)
            ic_k = pr_t * np.bincount(np.maximum(agp_k, 0), weights=np.where(agp_k >= 0, ph_h * cpay_h, 0.0), minlength=10)
        for k, ag in enumerate(self.agencies):
            ag.ic_cum += float(ic_k[k])
            ag.bi_recent = (ag.bi_recent + [float(bi_k[k])])[-3:]
            ag.act_q += int(act_k[k])
        if p.collusion:
            for z in range(5):
                self.zone_act_q[z] += int(act_k[2 * z] and act_k[2 * z + 1])
        credit_t = pr_t * cred_ag_due + cf * ip_hours_tot + cF * fip_tot - inflcb_t  # [D05, D24, D32]
        # cpay_h = min(c_f*(1 + k*z_h), 8.00): paid credit per credited agency hour before pro-rating [E02, F07]
        if abs(credit_t - (pr_t * float(cpay_h @ cr_hours_h) + cf * float(ip_h.sum()) + cF * fip_tot - inflcb_t)) > 1e-6:
            self._fail("fund and earmark")
        crd = cr_hours_h > 0
        if crd.any():
            if k_adj == 1.0:
                if (np.any(cpay_h[crd] < cf * (1.0 - p.sig_acc) - 1e-12)
                        or np.any(cpay_h[crd] > min(cf * (1.0 + p.sig_acc), CREDIT_CAP) + 1e-12)):
                    self._fail("credit cap")
            elif np.any(cpay_h[crd] != min(cf, CREDIT_CAP)):
                self._fail("credit cap")
            if np.any(cpay_h[crd] > CREDIT_CAP) or pr_t * float(cpay_h[crd].max()) > CREDIT_CAP:
                self._fail("credit cap")  # [F07] realized credit never above 8.00 USD/h
            if t >= 24 and cf > 0.0:
                crh = cr_hours_h[crd]
                self.m["cr_hours"] += float(crh.sum())
                self.m["cr_w1kz"] += float((cpay_h[crd] / cf * crh).sum())  # [F07] mean cpay/c_f (credited-hour weighted)
                self.m["cr_gt8"] += float(crh[cpay_h[crd] > CREDIT_CAP].sum())  # paid above 8: must stay 0 [F07]
                self.m["cr_atcap"] += float(crh[cpay_raw[crd] > CREDIT_CAP].sum())  # [F07] hours where the cap binds
                self.m["credit_paid"] += pr_t * float(cpay_h @ cr_hours_h)
                self.m["cpay_max"] = max(self.m["cpay_max"], float(cpay_h[crd].max()))
        if t >= 24:
            self.m["ph"] += float(ph_h.sum())
            self.m["ic"] += float(ic_k.sum())
            self.m["inflcb"] += inflcb_t
            self.m["bi_act_km"] += int(act_k.sum())
            for k in range(10):
                if act_k[k]:
                    self.m["bi_play"][int(np.argmin(np.abs(BI_ARMS - bi_k[k])))] += 1
        rg_t = pr_t * rg_due if gp_t > 0.0 else 0.0  # [G04] RG_t = pr_t*gp_t*AGM_tot_t (fund item, in Out_t)
        # [I02] payer-facing MoE clawback CB_t = 0.50*(RG_t + pr_t*cov_t*AGM_tot_t) when moe = 1 (0 otherwise; exactly 0.0 when gp = 0)
        cb_t = TRCAP * (rg_t + pr_t * self.cov_ph * ag_mcd_tot) if (float(lev[13]) == 1.0 and gp_t > 0.0 and t >= 24) else 0.0
        self.cb_t = cb_t
        if cb_t > 0.0 and bs0:
            self._fail("fund and earmark")  # bs = 0 never coincides with an episode
        # [H05] RevS_t = (s_t/L_t)*Rev_t (exactly 0 when s_t = 0)
        rev_s_t = (self.s_t / (tau + self.s_t)) * rev_t if (self.s_t > 0.0 and t >= 24) else 0.0
        if rev_s_t > 0.0 and bs0:
            self._fail("fund and earmark")  # bs = 0 never coincides with an episode in this spec
        if t >= 24:
            self.m["revS"] += rev_s_t
            self.m["surch_max"] = max(self.m["surch_max"], self.s_t)
            if self.gp_raw > 0.0:
                self.m["moe_withheld_sh"] += pr_t * (self.gp_raw - self.gpm_sh) * ag_mcd_tot  # W of the Tier S shadow
                self.m["moe_withheld"] += pr_t * (self.gp_raw - gp_t) * ag_mcd_tot
                self.m["gcut_paid"] += pr_t * self.gp_gcut * ag_mcd_tot
                # [I02] fund-paid cut backfill net of the clawback's cut share (TR_pay numerator; cov_t = 0 under I01)
                self.m["trp_num"] += (pr_t * (self.gcut_cb + self.cov_ph) * ag_mcd_tot
                                      - (TRCAP * pr_t * (self.gcut_cb + self.cov_ph) * ag_mcd_tot if cb_t > 0.0 else 0.0))
            self.m["cbm"] += cb_t
            self.m["cb_t"][t] = cb_t
            self.m["cut_sum"] += self.cut_ph * ag_mcd_tot
            self.m["cov_sum"] += self.cov_ph * ag_mcd_tot
            if gp_t > 0.0:
                gc_ = RG_CAP_FRAC * 45.24 * (1.0 + p.d_r) ** (t // 12)
                self.m["rgpad"] += pr_t * max(0.0, gp_t - min(gc_, max(0.0, float(self.r_ref_aud_hist[t]) - self.r_mcd))) * ag_mcd_tot
        out_f = (vout_t + sup_t + credit_t + rg_t) if gp_t > 0.0 else (vout_t + sup_t + credit_t)
        if t >= 24 and gp_t > 0.0:
            self.m["rg"] += rg_t
            self.m["rg_t"][t] = rg_t
            self.m["rg_hours"] += ag_mcd_tot
            self.m["rg_act_m"] += 1
            self.m["rg_gp_sum"] += gp_t
            if gp_atcap:
                self.m["rg_atcap"] += ag_mcd_tot
        if bs0:
            G_t = 0.0
            fund_next = b_prime - pr_t * d_prime
            if abs(fund_next - (self.fund + rev_t - out_f)) > 1e-6:
                self._fail("fund and earmark")
            if t >= 24:
                self.m["unpaid_sup"] += (1.0 - pr_t) * supp_due
                self.m["unpaid_credit"] += (1.0 - pr_t) * cred_ag_due
                self.m["unpaid_v"] += (1.0 - pr_t) * vdue_t
                self.m["unpaid_rg"] += (1.0 - pr_t) * rg_due
        elif self.rf + rev_s_t + cb_t > 0.0:
            # [I03] ring-fence: U_t = min(RF_t + RevS_t + CB_t, RG_t) (the credit only, never SupCut_t); the backstop sees the
            #   general account only; the clawback CB_t refills the ring-fence
            supcut_t = pr_t * self.cov_ph * ag_mcd_tot
            u_t = min(self.rf + rev_s_t + cb_t, rg_t)
            G_t = max(0.0, (out_f - u_t) - (self.fund - self.rf + (rev_t - rev_s_t)))
            fund_next = self.fund + rev_t + cb_t + G_t - out_f
            rf_next = self.rf + rev_s_t + cb_t - u_t
            if rf_next < -1e-9 or u_t < -1e-12 or u_t > rg_t + 1e-9:
                self._fail("fund and earmark")
            if t >= 24:
                self.m["supcut"] += supcut_t
                self.m["rf_u"] += u_t
            self.rf = max(0.0, rf_next)
            self.m["rf_max"] = max(self.m["rf_max"], self.rf)
        else:
            G_t = max(0.0, out_f - self.fund - rev_t)
            fund_next = self.fund + rev_t + G_t - out_f
        if fund_next < -1e-6 or G_t < 0:
            self._fail("fund and earmark")
        if self.fund < -1e-6:
            self._fail("fund and earmark")
        self.fund = fund_next
        out_t = out_f + medbase_t
        # attributable public outlay per household: a sum of non-negative terms [D01, D05, D10]
        terms = (MB - contrib, pr_t * (self.r_mcd - rb_t) * ag_mcd_h, (1.0 + p.beta_ben) * (tu_ip_h + tu_fip * fip_h),
                 pr_t * cpay_h * ((1.0 - sco) * cph_h + ag_mcd_h) + cf * ip_h + cF * fip_h, vpay)  # [D24, D32, E02, F07]
        a_h = terms[0] + terms[1] + terms[2] + terms[3] + terms[4]
        if gp_t > 0.0:  # [G04] sixth term pr_t*gp_t*AGM_h,t (skipped when 0, so rg = 0 runs keep the iter_007 arithmetic)
            a_h = a_h + pr_t * gp_t * ag_mcd_h
        if any(float(np.min(x_)) < -1e-9 for x_ in terms) or float(a_h.min()) < -1e-9:
            self._fail("cohort accounting")
        ident = abs(float(a_h.sum()) - (out_t + cbc_t + padcb_t + inflcb_t))  # [D32]
        self.m["a_identity_max"] = max(self.m["a_identity_max"], ident)
        if ident > 1e-6:
            self._fail("cohort accounting")
        if t >= 24:
            self.m["a_min"] = min(self.m["a_min"], float(a_h.min()))
            self.m["a_max"] = max(self.m["a_max"], float(a_h.max()))
            self.m["a_vals"].append(float(np.median(a_h)))
        # household OOP waterfall
        gray_pay = self.p_gray * gray_h
        oop_wf = np.where(need, pay_ag + raas_oop + gray_pay, 0.0)
        unpaid = self._waterfall(oop_wf, D, use_income=True)
        oop = oop_wf + contrib  # the capped Medicaid contribution is paid from income only (spec section 6) [D01]
        if t >= 24:
            self.m["waived"] += float(unpaid.sum())
        first = (oop > 0) & (self.h_first_oop < 0)
        self.h_first_oop[first] = t
        det_g = (mode == MODE_GRAY) & (gray_h > 0) & (u_det < pid)
        if det_g.any():
            pen = np.where(det_g, p.pen_h, 0.0)
            self._waterfall(pen, np.zeros(N_H), use_income=False)
        if np.any(self.h_L < -1e-6) or np.any(self.h_R < -1e-6) or np.any(self.h_E < -1e-6):
            self._fail("assets medicaid lookback")
        # gifting and eligibility triggers
        lr = self.h_L + self.h_R
        zprice = self.p_k.reshape(5, 2).mean(axis=1)[self.h_zone]
        plan_on = p.planning and t >= 24 and (comb[2] > 20.0 or comb[3] == 1.0 or comb[4] > 0.0)  # [D34] committed levers
        if plan_on:
            g2 = self.h_ugift2 < p.p_gift / (1.0 - p.p_gift)
            giver = self.h_gift | g2
            gifter = need & giver & ~self.h_gifted & ~self.h_trig & (lr > p.a_lim)
            if t >= 24:
                base_ = need & self.h_gift & ~self.h_gifted & ~self.h_trig & (lr > p.a_lim) & (lr <= 12.0 * H * zprice)
                self.m["planning_g2"] += int((gifter & ~self.h_gift).sum())
                self.m["planning_band"] += int((gifter & ~base_).sum())
        else:
            gifter = need & self.h_gift & ~self.h_gifted & ~self.h_trig & (lr > p.a_lim) & (lr <= 12.0 * H * zprice)
        if gifter.any():
            gi = np.flatnonzero(gifter)
            gf = self.h_gfrac[gi] * (lr[gi] - p.a_lim)
            fromL = np.minimum(gf, self.h_L[gi])
            self.h_L[gi] -= fromL
            self.h_R[gi] -= gf - fromL
            self.h_gifted[gi] = True
            self.h_gift_t[gi] = t
            self.h_gift_amt[gi] = gf
            if t >= 24:
                self.m["gifts"] += len(gi)
        lr = self.h_L + self.h_R
        trig = (~self.h_trig) & (lr <= p.a_lim)
        if trig.any():
            ti = np.flatnonzero(trig)
            g60 = np.where((self.h_gift_t[ti] >= t - 60) & (self.h_gift_t[ti] >= 0), self.h_gift_amt[ti], 0.0)
            pen_m = np.maximum(np.ceil(g60 / (p.C_care / 12.0) - 1e-12).astype(np.int64), 0)
            self.h_trig[ti] = True
            self.h_trig_t[ti] = t
            self.h_pen[ti] = pen_m
            self.h_elig[ti] = t + p.d_mcd + pen_m
            if t >= 24:
                self.m["pen_months"].extend(pen_m.tolist())
        # waitlist-leaver flag for next month and Medicaid access this month [C04]
        self.h_mcd_unmet = in_mcd & (mcd_del < A_h - 1e-9)
        if np.any(mcd_del[in_mcd] > A_h[in_mcd] + 1e-6):
            self._fail("assets medicaid lookback")
        wl_now = self.h_wl & need & elig
        # [D28] K1 metric: delivered agency-Medicaid + pool-IP hours / (sum max(0, An - FIP) over eligible MCD household-months
        # + sum An over waitlist-leaver months); family-IP hours in neither part
        k1_den_h = np.where(in_mcd, np.maximum(0.0, An_h - fip_h), 0.0) + np.where(wl_now, An_h, 0.0)
        acc_num = float(nonfam_del[in_mcd].sum())
        acc_den = float(k1_den_h.sum())
        self.m["acc_num_t"][t] = acc_num
        self.m["acc_den_t"][t] = acc_den
        # [D27] access_auth (the iter_004 rate) and authorization drift, same household-months
        self.m["auth_num_t"][t] = float(mcd_del[in_mcd].sum())
        self.m["auth_den_t"][t] = float(A_h[in_mcd].sum()) + float(A_h[wl_now].sum())
        if t >= 24:
            self.m["auth_sum"] += float(A_h[in_mcd].sum()) + float(A_h[wl_now].sum())
            self.m["authn_sum"] += float(An_h[in_mcd].sum()) + float(An_h[wl_now].sum())
        if t >= 24:
            # [D05, D06, D10] access net of family hours, access by self-direction group, family-IP and rationing diagnostics
            self.m["deliv_mcd_ex"] += float(nonfam_del[in_mcd].sum())
            self.m["auth_fip"] += fip_tot
            for sdv in (0, 1):
                gm_ = self.h_sd == bool(sdv)
                self.m["acc_sd_num"][sdv] += float(nonfam_del[in_mcd & gm_].sum())  # K1 metric by sd group [D06, D28]
                self.m["acc_sd_den"][sdv] += float(k1_den_h[gm_].sum())
            ztop = self.h_uacc >= 0.8  # [E05] top z_h quintile (u_acc >= 0.8), reported not enforced
            self.m["acc_ztop_num"] += float(nonfam_del[in_mcd & ztop].sum())
            self.m["acc_ztop_den"] += float(k1_den_h[ztop].sum())
            self.m["fip"] += fip_tot
            self.m["fampay"] += float((w_fip * fip_h).sum())
            self.m["rationed"] += rationed_t
            self.m["rationed_t"][t] = rationed_t
            # [D21] CLAIM-33 authorized IP hours: A_h of households in mode MCD past their eligibility start with n_h > 0 and
            # sd_h = 1 (the hours sent to steps 8a0 and 8a); rationed IP hours = rationed_t (8a0 and 8a truncations)
            self.m["auth_ip"] += float(A_h[in_mcd & need & self.h_sd].sum())
            # CH9 per-slot accumulators of cohort members (paid Medicaid, total delivered, family IP, all IP) [D16]
            cm = self.h_cohort
            self.h_ch9[cm, 0] += (ag_mcd_h + ip_h + fip_h)[cm]
            self.h_ch9[cm, 1] += D_hum[cm]
            self.h_ch9[cm, 2] += fip_h[cm]
            self.h_ch9[cm, 3] += (ip_h + fip_h)[cm]
            fe = self.h_fam & elig & need
            for cvv in (0, 1):
                g_ = fe & (cv_h == bool(cvv))
                self.m["ch9_modes"][cvv, 0] += int((g_ & ((mode == MODE_INF) | (mode == MODE_INF_R))).sum())
                self.m["ch9_modes"][cvv, 1] += int((g_ & (mode == MODE_MCD)).sum())
                self.m["ch9_modes"][cvv, 2] += int(g_.sum())
            # CH10 active voucher-claiming unit-months of base-set members
            self.m["active_mm"] += int((self.h_tu_base & legit).sum())
        if 12 <= t <= 23:
            nf_ = int((fip_h > 0).sum())
            self.m["fam_ip_num"] += nf_
            self.m["fam_ip_den"] += nf_ + int((ipa & (a_hours > 0)).sum())
        self.h_wfip_prev = w_fip
        self.m_ip_prev = m_ip_t

        # ---------------- (8) RaaS failures and churn, adverse events, objectives, market updates
        rr = self.rng_s["raas"]
        u_fail = rr.random(N_H)
        u_cancel = rr.random(N_H)
        u_churn = rr.random(N_H)
        if vendor_on:
            churn = active_R & self.h_need_change & (u_churn < 0.3)
            newfail = active_R & ~churn & (u_fail < p.pf)
            cancel = newfail & (u_cancel < 0.5)
            repaired = self.h_sub & self.h_failed
            self.h_failed[repaired] = False
            self.h_failed[newfail & ~cancel] = True
            self._forfeit_real(churn | cancel)
            self.h_sub[churn | cancel] = False
            self.h_forced |= churn | newfail
        if vend.exited and (self.h_sub.any() or self.gs_on.any()):
            self._forfeit_real(self.h_sub.copy())
            self._end_ghost(self.gs_on.copy())
            self.h_forced |= self.h_sub
            self.h_sub[:] = False
            self.h_failed[:] = False
        # effective unmet and objectives (ALIVE months of the cohort) [C05]
        sub_adl = H_sub * hrs["sub_adl_frac"]
        H_adl = hrs["H_adl"]
        H_oth = hrs["H_oth"]
        ph_adl = np.clip(H_adl - f * D_hum - sub_adl, 0.0, unmet)
        ph_oth = unmet - ph_adl
        # family-IP hours enter at quality q_inf, like informal hours [D05]
        eff_adl = ph_adl + (1 - p.q_sub) * sub_adl + (1 - p.q_gray) * gray_h * f + (1 - p.q_inf) * (inf_h + fip_h) * f
        eff_oth = (ph_oth + (1 - p.q_sub) * (H_sub - sub_adl) + (1 - p.q_gray) * gray_h * (1 - f)
                   + (1 - p.q_inf) * (inf_h + fip_h) * (1 - f))
        num = np.where(need, p.omega * eff_adl + (1 - p.omega) * eff_oth, 0.0)
        den = np.where(need, p.omega * H_adl + (1 - p.omega) * H_oth, 0.0)
        coh = self.h_cohort
        self.m["o1_num"][t] = float(num[coh].sum())
        self.m["o1_den"][t] = float(den[coh].sum())
        p23 = coh & self.h_p23
        self.m["p23_num"][t] = float(num[p23].sum())
        self.m["p23_den"][t] = float(den[p23].sum())
        self.m["o1_all_num"][t] = float(num.sum())
        self.m["o1_all_den"][t] = float(den.sum())
        uadl = np.minimum(1.0, eff_adl / np.maximum(H_adl, 1.0))
        p_ae = np.where(need, np.clip(p.a0 * (1 + p.a1 * uadl) * (1 - p.a2 * active_R), 0, 1), 0.0)
        u_ae = rd.random(N_H)
        u_ae2 = rd.random(N_H)
        ae = u_ae < p_ae
        self.h_ae_last = ae
        self.h_ae_n2 = ae & (u_ae2 < 0.5)
        offered_sag = sag
        if t >= 24:
            self.m["o4_events"] += int((ae & coh).sum())
            # [D30] ae(n): adverse events per alive C24 member-month with need n (O4 death weights)
            for nn in (0, 1, 2):
                cn = coh & (self.h_n == nn)
                self.m["ae_n"][nn] += int((ae & cn).sum())
                self.m["mm_n"][nn] += int(cn.sum())
            # [D30] abar_t(n, e): mean a_h,t over alive C24 members of the class (n, eligibility); post-death charges
            # cf_h,t = max(chat_h, abar_t(class of h's last alive month)), fallbacks: pooled class mean over 24..t, then chat_h
            cls = (2 * self.h_n + elig.astype(np.int64))[coh]
            c_sum = np.bincount(cls, weights=a_h[coh], minlength=6)
            c_cnt = np.bincount(cls, minlength=6).astype(np.float64)
            self.cls_sum += c_sum
            self.cls_cnt += c_cnt
            if self.d_chat:
                chv_ = np.asarray(self.d_chat)
                dcl = np.asarray(self.d_cls, dtype=np.int64)
                cur_ = c_cnt[dcl] > 0
                pool_ = (~cur_) & (self.cls_cnt[dcl] > 0)
                ab = np.where(cur_, c_sum[dcl] / np.maximum(c_cnt[dcl], 1.0),
                              np.where(pool_, self.cls_sum[dcl] / np.maximum(self.cls_cnt[dcl], 1.0), chv_))
                cfv = np.maximum(chv_, ab)
                if np.any(cfv < -1e-9) or np.any(cfv < chv_ - 1e-12):
                    self._fail("cohort accounting")
                self.m["cf_post"] += float(cfv.sum())
                self.d_cfsum += cfv  # [F02] per-death iter_006 charge (used only by a [PD-FALLBACK-006] death)
                self.m["cf_min"] = min(self.m["cf_min"], float(cfv.min()))
                self.m["cf_max"] = max(self.m["cf_max"], float(cfv.max()))
                self.m["cf_meds"].append(float(np.median(cfv)))
                self.m["cf_fb_pool"] += int(pool_.sum())
                self.m["cf_fb_chat"] += int(((~cur_) & ~pool_).sum())
            # [D22] NE_t: households with taper > 0 and n > 0 at step 7 of month t (input of the next decision)
            self.m["ne_t"][t] = int(((self.taper(self.h_y) > 0) & (self.h_n > 0)).sum())
            # [D35] CH11 fixed set S59 and its alive member-months over t = 60..143
            if t == 59:
                self.h_s59[:] = coh & in_mcd
            if t >= 60:
                s59 = self.h_s59 & coh
                self.m["s59_auth"] += float(A_h[s59].sum())
                self.m["s59_tot"] += float(D_hum[s59].sum())
                self.m["s59_ae"] += int((ae & s59).sum())
                self.m["s59_mm"] += int(s59.sum())
            fill_all = np.where(H > 0, (D_hum + H_sub) / np.maximum(H, 1e-12), 0.0)
            fill_all = np.where(mode == MODE_NONE, 0.0, fill_all)
            first_elig = (t == self.h_elig) & (self.h_lr24 > p.a_lim)
            catas = (oop > 0.40 * self.h_y / 12.0) | first_elig | (fill_all < 0.5)
            bh = coh & need & (self.h_y < self.y_med24)
            self.m["o3_den"] += int(bh.sum())
            self.m["o3_num"] += int((bh & catas).sum())
            self.m["vout"] += vout_t
            self.m["sup"] += sup_t
            self.m["credit"] += credit_t
            self.m["medbase"] += medbase_t + self.cb_t  # [I02] the payer's base outlay includes the MoE clawback
            self.m["medbase_t"][t] = medbase_t + self.cb_t  # [H03] MB36 [I02]
            self.m["rev"] += rev_t
            self.m["rev_path"][t] = rev_t  # [I08]
            self.m["e_path"][t] = float(self.e_t)
            self.m["medrec"] += medrec_t
            self.m["g_backstop"] += G_t
            self.m["out_t"][t] = out_t
            self.m["sup_t"][t] = sup_t
            self.m["req_ag_mcd"] += req_mcd_ag
            self.m["acc_ag_mcd"] += acc_mcd_ag
            self.m["auth_mcd"] += float(A_h[in_mcd].sum())
            self.m["auth_wl"] += float(A_h[wl_now].sum())
            self.m["deliv_mcd"] += float(mcd_del[in_mcd].sum())
            self.m["h_agency"] += float(priv_billed.sum()) + ag_mcd_tot
            self.m["h_ip"] += ip_hours_tot
            self.m["h_gray"] += float(gray_h.sum())
            self.m["h_inf"] += float(inf_h.sum())
            self.m["claw"] += cbc_t  # collected voucher clawback CBc [D04]
            agm = (mode == MODE_AG) | (mode == MODE_AG_R)
            self.m["ag_mm"] += int(agm.sum())
            self.m["pooled_mm"] += int(pooled.sum())
            self.m["coalitions"] += len(coalitions)
            self.m["fund_min"] = min(self.m["fund_min"], self.fund)
            paid = hum_ag + ip_h + fip_h + ag_mcd_h + gray_h
            inw = (self.h_adopt_t >= 0) & (t >= self.h_adopt_t) & (t < self.h_adopt_t + 12)
            self.h_paid12[inw] += paid[inw]
            self.h_ae12[inw] += ae[inw]
            ret = (self.h_adopt_t >= 0) & (t == self.h_adopt_t + 12) & self.h_adopt_ok
            self.m["ch3_n"] += int(ret.sum())
            self.m["ch3_ret"] += int((ret & self.h_sub).sum())
            # CH10 [D16]: 12-month retention of base-set members whose first subscription started in 24..131 (CH3 convention)
            r10 = (self.h_bsub_t >= 0) & (t == self.h_bsub_t + 12)
            self.m["ret_n"] += int(r10.sum())
            self.m["ret_k"] += int((r10 & self.h_sub).sum())
            if self.twin_track:
                self._track_twin(paid, ae)
        else:
            if t >= 12:
                self.m["imb"].append(abs(dag - offered_sag) / max(offered_sag, 1e-9))
                self.m["mcd_share_burn"].append(float((mode[need] == MODE_MCD).mean()) if need.any() else 0.0)
        # agency profits (net of padding clawbacks) and bandit rewards [C06, D10]
        # [D10, D24, D32] pi_k = (p - u^P)*priv + (r_base + pr*(r_mcd - r_base) - u^M)*mcd
        #   + (pr_t - pr_{t-1})*c_f*((1 - sco)*priv + mcd) + IC_k - PadCB_k - InflCB_k
        pi_k = ((self.p_k - self.u_P) * priv_billed + (rb_t + pr_t * (self.r_mcd - rb_t) - self.u_M) * mcd_billed
                + (pr_t - self.pr_prev) * cf * ((1.0 - sco) * priv_billed + mcd_billed) + ic_k - padcb_k - inflcb_k)
        if gp_t > 0.0:  # [G04] pi^R and pi^cash gain the flat gap component pr_t*gp_t*mcd_billed (no k, no z_h)
            pi_k = pi_k + pr_t * gp_t * mcd_billed
        # [F09] the bandit reward pi^R is iter_005's flat-credit margin (iter_006's added term pr_t*c_f*k*sum z_h*AGM removed:
        # B.12 E-RNG decoupling); the agency's cash profit pi^cash = pi^R + pr_t*sum over its credited agency hours of
        # (cpay_h - c_f) is reported and enters no rule.
        accd = acc_k >= 0
        cash_add_k = pr_t * (np.bincount(acc_k[accd], weights=((cpay_h - cf) * ag_mcd_h)[accd], minlength=10)
                             + (1.0 - sco) * np.bincount(np.maximum(agp_k, 0), weights=np.where(agp_k >= 0, (cpay_h - cf) * cph_h, 0.0),
                                                         minlength=10))
        if t >= 24:
            self.m["pi_R"] += float(pi_k.sum())
            self.m["pi_cash"] += float(pi_k.sum() + cash_add_k.sum())
        if mcd_billed.sum() > 0:
            # [CODE case-cost credit] [F09] reward margin per Medicaid hour = r_base + pr(r_mcd - r_base) + pr*c_f - u0 and cash
            # margin = r_base + pr(r_mcd - r_base) + pr*cpay - u0, both within 1e-9 per billed hour
            impl = (rb_t + pr_t * (self.r_mcd - rb_t) - self.u_M) * mcd_billed + (pr_t - self.pr_prev) * cf * mcd_billed
            u0a = self.u0_k[np.maximum(acc_k, 0)]
            form = np.bincount(acc_k[accd], weights=((rb_t + pr_t * (self.r_mcd - rb_t) + pr_t * cf - u0a) * ag_mcd_h)[accd],
                               minlength=10)
            if gp_t > 0.0:  # [G04] both margins include pr_t*gp_t per billed Medicaid hour
                impl = impl + pr_t * gp_t * mcd_billed
                form = form + np.bincount(acc_k[accd], weights=(pr_t * gp_t * ag_mcd_h)[accd], minlength=10)
            cash_impl = impl + pr_t * np.bincount(acc_k[accd], weights=((cpay_h - cf) * ag_mcd_h)[accd], minlength=10)
            cash_form = np.bincount(acc_k[accd], weights=((rb_t + pr_t * (self.r_mcd - rb_t) + pr_t * cpay_h - u0a)
                                                          * ag_mcd_h)[accd], minlength=10)
            if gp_t > 0.0:
                cash_form = cash_form + np.bincount(acc_k[accd], weights=(pr_t * gp_t * ag_mcd_h)[accd], minlength=10)
            dev = max(float(np.max(np.abs(impl - form) / np.maximum(mcd_billed, 1.0))),
                      float(np.max(np.abs(cash_impl - cash_form) / np.maximum(mcd_billed, 1.0))))
            self.m["margin_chk_max"] = max(self.m["margin_chk_max"], dev)
            if dev > 1e-9:
                self._fail("case-cost credit")
        if p.collusion:
            for z, zb in enumerate(self.zone_bandits):
                for bnd in zb + (self.zone_bi[z],):
                    bnd.rewards.append(float(pi_k[2 * z] + pi_k[2 * z + 1]))
        else:
            for k, ag in enumerate(self.agencies):
                for bnd in (ag.markup, ag.pad, ag.wh, ag.bi):
                    bnd.rewards.append(float(pi_k[k]))
        # labour market updates (offered agency capacity [C24])
        self.g = min(0.50, max(-0.10, self.g + p.eta * (dag - offered_sag) / max(offered_sag, 1.0)))
        self.m["g"][t] = self.g
        if not (-0.10 - 1e-12 <= self.g <= 0.50 + 1e-12):
            self._fail("calibration sanity")
        DG = float(H[mode == MODE_GRAY].sum())
        SG = H_A * n_gr
        self.p_gray = min(P_GRAY_HI, max(P_GRAY_LO, self.p_gray * (1.0 + p.eta * (DG - SG) / max(SG, 1.0))))
        if t <= 23:
            self.kappa_hist.append(self.kappa)
            self.kappa = min(15.0, max(-5.0, self.kappa + 10.0 * (sg_t - p.s_tgt)))
        # aide utilization (agency aides against 140 h, so withheld capacity lowers it) and distances
        util = a_hours / H_A
        self.a_util = util
        live = self.a_sec >= 0
        low = live & (self.a_sec != SEC_OUTSIDE) & (util < 0.25)
        self.a_lowcnt = np.where(low, self.a_lowcnt + 1, 0)
        hasd = a_hours > 0
        self.a_dbar = np.where(hasd, a_distw / np.maximum(a_hours, 1e-12), self.a_dbar)
        for s in (SEC_AGENCY, SEC_IP, SEC_GRAY):
            ms = self.a_sec == s
            self.sec_util_prev[s] = float(util[ms].mean()) if ms.any() else 0.8
        # expected relative formal earnings relE_t = (wf*uf - of)/of for entry at t + ell_cert [D09]
        agh = (self.a_sec == SEC_AGENCY) & (a_hours > 0)
        iph = (self.a_sec == SEC_IP) & (a_hours > 0)
        hw = float(a_hours[agh].sum() + a_hours[iph].sum())
        if hw > 0:
            wf = float((w_ag[agh] * a_hours[agh]).sum() + (w_ip[iph] * a_hours[iph]).sum()) / hw
        else:
            fm = (self.a_sec == SEC_AGENCY) | (self.a_sec == SEC_IP)
            wf = float(np.where(self.a_sec == SEC_AGENCY, w_ag, w_ip)[fm].mean()) if fm.any() else max(F_lev, B_MED)
        of = float(o_j[live].mean()) if live.any() else MW
        uf_den = offered_sag + H_A * m_ip_t * int((self.a_sec == SEC_IP).sum())
        uf_t = float(a_hours[ag_mask].sum() + a_hours[self.a_sec == SEC_IP].sum()) / uf_den if uf_den > 0 else 0.8
        if not (-1e-12 <= uf_t <= 1.0 + 1e-9):
            self._fail("aide pool")
        rel_e = (wf * uf_t - of) / of
        self.relE.append(rel_e)
        self.m["uf_t"][t] = uf_t
        self.m["relE_t"][t] = rel_e
        self.pr_prev = pr_t
        if t >= 24:
            self.m["wf"].append(wf)
            self.m["hours_offered_ag"] += offered_sag
            self.m["hours_dag"] += dag
        if self.debar_month == t:
            self.debarred = True
            vend.debarred = True
            vend.debar_month = t
        self.h_pooled = pooled
        self.h_cs = cs_new
        # last alive month (post-death weights) and attributable outlay ring (chat) [C05, A87]
        self.h_last_adl = np.where(need, H_adl, 0.0)
        self.h_last_oth = np.where(need, H_oth, 0.0)
        self.h_last_n = self.h_n.copy()
        self.h_last_e = elig.copy()  # [D30] eligibility in the last alive month
        self.ne_prev = int(((self.taper(self.h_y) > 0) & (self.h_n > 0)).sum())  # [D22] NE_t for the decision at t + 1
        self.h_a_hist[np.arange(N_H), self.h_a_cnt % 3] = a_h
        self.h_a_cnt += 1
        # [F01, F02] C.3/C.4 objective accounting (no random numbers). UN_h,t = max(0, An_h,t - MH_h,t) for n_h,t > 0, An before
        #   M_auth, MH = AGM + AGP + IP + FIP + GRAY + INF + H_sub (= D_hum + H_sub, the [CODE hours conservation] terms; phantom
        #   billed hours excluded); SU = sum over ALIVE C24 member-months of p_u,t*UN, p_u,t = 45.24*(1 + d_r)^floor(t/12) (no M_rcut).
        if t >= 23:
            un_h = np.where(need, np.maximum(0.0, An_h - (D_hum + H_sub)), 0.0)
            if np.any(un_h > An_h + 1e-9) or np.any(un_h < 0.0):
                self._fail("objective accounting")
            if self.pd is None:
                nm = STEPS - 23
                self.pd = {"alive": np.zeros((nm, N_H), dtype=bool), "n": np.zeros((nm, N_H), dtype=np.int8),
                           "e": np.zeros((nm, N_H), dtype=np.int8), "a": np.zeros((nm, N_H)), "un": np.zeros((nm, N_H)),
                           "ae": np.zeros((nm, N_H)), "rhw": np.zeros((nm, N_H))}  # [G02] weighted replacement hours
            i_ = t - 23
            pd_ = self.pd
            pd_["alive"][i_] = True if t == 23 else self.h_cohort  # month 23: every slot is a C24 member-to-be
            pd_["n"][i_] = self.h_n
            pd_["e"][i_] = elig
            pd_["a"][i_] = a_h
            pd_["un"][i_] = un_h
            pd_["ae"][i_] = ae
            # [G02] RHw_h,t = INF + GRAY + AGP + phi*FIP (delivered hours; AGP = agency private hours delivered to h, the
            #   [CODE hours conservation] term), phi = max(0, p_r - w_fip)/p_r; month 23 fixes the baseline B_h (0 if h entered
            #   at t = 23 or had no need then)
            phi_f = np.maximum(0.0, PR_REPL - w_fip) / PR_REPL
            rhw = np.where(need, inf_h + gray_h + hum_ag + phi_f * fip_h, 0.0)
            if np.any(rhw < 0.0) or np.any(rhw > D_hum + 1e-6):  # RHw is a part of the delivered human hours
                self._fail("objective accounting")
            pd_["rhw"][i_] = rhw
            if t == 23:
                self.pd_B = np.where((self.h_n > 0) & (self.h_entry < 23), rhw, 0.0)
            if t >= 24:
                coh_ = self.h_cohort
                pu_t = PU0 * (1.0 + p.d_r) ** (t // 12)
                un_c = float(un_h[coh_].sum())
                self.m["su"] += pu_t * un_c
                self.m["un_sum"] += un_c
        if not np.array_equal(self.a_b, self.a_b0) or not np.array_equal(self.a_ipw, self.a_ipw0):
            self._fail("H3 P4 fidelity")
        self.t += 1

    # -------------------------------------------------------------------------------------------------
    def _cohort_death(self, slots: np.ndarray, t: int) -> None:
        """A C24 member dies in month t (step 2): its months t..143 are POST-DEATH [C05]."""
        p = self.prm
        self.m["c24_deaths"] += len(slots)
        self.m["o4_events"] += len(slots)
        for h in slots.tolist():
            w_last = p.omega * float(self.h_last_adl[h]) + (1.0 - p.omega) * float(self.h_last_oth[h])
            self.m["pd_w"][t:] += w_last
            if self.h_p23[h]:
                self.m["p23_pd"][t:] += w_last
            # [A87, D30] chat_h = mean a_h over h's last min(3, alive months in 24..t_d-1) alive months; t_d = 24: a_h,23
            cnt = int(self.h_a_cnt[h])
            c = min(3, max(t - 24, 1), cnt)
            chat = float(np.mean([self.h_a_hist[h, (cnt - 1 - i) % 3] for i in range(c)])) if c > 0 else 0.0
            if chat < -1e-9:
                self.m["chat_neg"] += 1
            self.m["chat_vals"].append(chat)
            self.m["pd_chat"] += chat * (STEPS - t)
            n_last = int(self.h_last_n[h])
            self.d_chat.append(chat)
            self.pd_deaths.append((int(h), int(t)))  # [F02]
            self.d_cfsum = np.append(self.d_cfsum, 0.0)
            self.d_cls.append(2 * n_last + int(bool(self.h_last_e[h])))
            m0_td = p.m0 * (3.0 if (p.pandemic and 36 <= t <= 41) else 1.0)
            self.deaths_c24.append((t, n_last, m0_td))
            if self.h_y[h] < self.y_med24 and self.h_last_n[h] > 0:
                self.m["o3_pd"] += STEPS - t

    # -------------------------------------------------------------------------------------------------
    def _waterfall(self, amt: np.ndarray, D: np.ndarray, use_income: bool) -> np.ndarray:
        """Pay amt from D (income), then L, then R, then E at a 50% haircut if heq. Returns unpaid remainder."""
        rem = np.maximum(amt, 0.0)
        if use_income:
            rem = np.maximum(rem - D, 0.0)
        take = np.minimum(rem, self.h_L)
        self.h_L -= take
        rem -= take
        take = np.minimum(rem, self.h_R)
        self.h_R -= take
        rem -= take
        cap_e = np.where(self.h_heq, 0.5 * self.h_E, 0.0)
        take = np.minimum(rem, cap_e)
        self.h_E -= 2.0 * take
        self.h_E = np.maximum(self.h_E, 0.0)
        rem -= take
        return rem

    def _track_twin(self, paid: np.ndarray, ae: np.ndarray) -> None:
        for slot in np.flatnonzero(self.h_cohort).tolist():
            hid = int(self.hid[slot])
            a = self.twin_track.get(hid)
            if a is not None and a <= self.t < a + 12:
                rec = self.twin_out.setdefault(hid, [0.0, 0])
                rec[0] += float(paid[slot])
                rec[1] += int(ae[slot])

    # -------------------------------------------------------------------------------------------------
    def run_burn_in(self) -> None:
        while self.t < BURN_IN_STEPS:
            self.step()
        p = self.prm
        imb = float(np.mean(self.m["imb"])) if self.m["imb"] else math.inf
        sg_gap = abs(float(np.nanmean(self.m["sg"][18:24])) - p.s_tgt)
        kst = float(np.mean(self.kappa_hist[18:24]))
        failed = []
        if not imb <= 0.25:
            failed.append("imbalance")
        if not sg_gap <= 0.05:
            failed.append("gray_share")
        if not (-5.0 < kst < 15.0):
            failed.append("kappa_star")
        self.calib = {"imbalance": imb, "sg_gap": sg_gap, "kappa_star": kst, "calibrated": not failed,
                      "failed": failed,
                      "o1_burn": float(self.m["o1_all_num"][12:24].sum() / max(self.m["o1_all_den"][12:24].sum(), 1e-9)),
                      "mcd_share_burn": float(np.mean(self.m["mcd_share_burn"])) if self.m["mcd_share_burn"] else 0.0,
                      "pool_drift": float(abs(self.m["pool"][23] / max(self.N_a0, 1) - 1.0))}

    def run_to_end(self) -> None:
        while self.t < STEPS:
            self.step()
            if self.t > 24 and self.kappa_star is not None and abs(self.kappa_star - float(np.mean(self.kappa_hist[18:24]))) > 1e-12:
                self._fail("capacity and floors")



# =====================================================================================================
# Run summary
# =====================================================================================================
def _nanmean(x: list[float] | np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64)
    return float(np.nanmean(a)) if a.size and not np.all(np.isnan(a)) else math.nan


def pd_post_death(model: ElderCareModel) -> dict[str, Any]:
    """[F02] C.4 matched_survivor_cohort_forward_mean over the run's C24 deaths (no random numbers, exact float64).

    Key at month t_d - 1: kappa4 = (n, e, b, sd) -> kappa3 (n, e, b) -> kappa2 (n, e) -> kappa1 (n) -> kappa0 (); the cohort S_h is
    the pool P(t_d) (C24 members alive in month t_d, h excluded) restricted to the finest key with |S_h| >= 5. Forward sets A_t =
    members of S_h alive in t (carry-forward of the latest non-empty set). Deaths with |P(t_d)| < 5 take the iter_006 rule."""
    pd_ = model.pd
    deaths = model.pd_deaths
    out: dict[str, Any] = {"pd2": 0.0, "pd2pub": 0.0, "aebar": 0.0, "n_matched": 0, "fallback": [], "lvl": [0, 0, 0, 0, 0],
                           "min_S": -1, "carry": 0, "pd_bad": 0, "vec": {}}
    if not deaths or pd_ is None:
        return out
    p = model.prm
    alive, nA, eA, aA, unA, aeA = pd_["alive"], pd_["n"], pd_["e"], pd_["a"], pd_["un"], pd_["ae"]
    tt = np.arange(23, STEPS)
    pu = PU0 * (1.0 + p.d_r) ** (tt // 12)
    xr_all = pd_xr(model)  # [G02] XR_h,t = max(0, RHw_h,t - B_h) on need-months (rows t = 23..143)
    b = model.pd_b
    sd = model.pd_sd
    groups: dict[tuple[int, ...], tuple[np.ndarray, list[int]]] = {}
    for j, (h, td) in enumerate(deaths):
        i0 = td - 1 - 23
        pool = alive[td - 23].copy()
        pool[h] = False
        if int(pool.sum()) < 5:
            out["fallback"].append(j)
            continue
        n_, e_ = nA[i0], eA[i0]
        conds = [n_ == n_[h], e_ == e_[h], b == b[h], sd == sd[h]]
        lvl = 4
        while True:
            msk = pool.copy()
            for c_ in conds[:lvl]:
                msk &= c_
            if int(msk.sum()) >= 5 or lvl == 0:
                break
            lvl -= 1
        key = (td, lvl) + tuple(int(x) for x in (n_[h], e_[h], b[h], sd[h])[:lvl])
        if key not in groups:
            groups[key] = (msk, [])
        groups[key][1].append(j)
    min_s = None
    for key, (msk, js) in groups.items():
        td, lvl = key[0], key[1]
        r0 = td - 23
        cols = np.flatnonzero(msk)  # only the cohort's columns (sums over the same members; summation order is numpy's)
        am = alive[r0:, cols]
        cnt = am.sum(axis=1)
        if cnt[0] <= 0:
            out["pd_bad"] += 1
        w = am.astype(np.float64)
        a_sub = aA[r0:, cols]
        s_a = (a_sub * w).sum(axis=1)
        s_2 = ((a_sub + pu[r0:, None] * unA[r0:, cols]) * w).sum(axis=1)
        s_e = (aeA[r0:, cols] * w).sum(axis=1)
        s_sh = ((pu[r0:, None] * unA[r0:, cols]) * w).sum(axis=1)  # [G03] (F) forward means split by component
        s_rc = ((PR_REPL * xr_all[r0:, cols]) * w).sum(axis=1)
        pos = cnt > 0
        out["carry"] += len(js) * int((~pos).sum())
        last = np.maximum.accumulate(np.where(pos, np.arange(len(cnt)), 0))  # carry-forward of the latest non-empty month
        cl = np.where(cnt[last] > 0, cnt[last], 1)
        m_a = s_a[last] / cl
        m_2 = s_2[last] / cl
        m_e = s_e[last] / cl
        if np.any(m_2 < m_a - 1e-9) or np.any(m_a < -1e-9):
            out["pd_bad"] += 1  # E-PD: PD2 >= PD2pub >= 0
        vecs = (m_a, s_sh[last] / cl, s_rc[last] / cl, m_e)  # [G03] per-month (F) charges for t = t_d..143
        if np.any(vecs[1] < -1e-12) or np.any(vecs[2] < -1e-12) or np.any(m_e < -1e-12):
            out["pd_bad"] += 1  # E-PD8: PD8pub, PD8sh, PD8rc, AE8 >= 0
        for j in js:
            out["vec"][j] = vecs
        k_ = len(js)
        out["pd2"] += k_ * float(m_2.sum())
        out["pd2pub"] += k_ * float(m_a.sum())
        out["aebar"] += k_ * float(m_e.sum())
        out["n_matched"] += k_
        out["lvl"][lvl] += k_
        s0 = int(msk.sum())
        min_s = s0 if min_s is None else min(min_s, s0)
    out["min_S"] = -1 if min_s is None else int(min_s)
    return out


def pd_xr(model: ElderCareModel) -> np.ndarray:
    """[G02] XR_h,t = max(0, RHw_h,t - B_h) for need-months (n_h,t > 0), rows t = 23..143 (no random numbers)."""
    pd_ = model.pd
    assert pd_ is not None
    return np.where(pd_["n"] > 0, np.maximum(0.0, pd_["rhw"] - model.pd_B[None, :]), 0.0)


def pd8_paired(model: ElderCareModel, pdr: dict[str, Any], dws: list[float], pair: dict[str, np.ndarray] | None,
               write_cache: bool) -> dict[str, Any]:
    """[G03, G12] D.4 paired_sc_central_same_seed_counterfactual: post-death charges PD8 (pub, sh, rc) and AE8 per death.

    pair is the SC_CENTRAL pair cache of the same member (rg = 0 twin) and seed, or None (SC_CENTRAL itself, non-pairable runs
    and runs without an executed pair: every death takes the fallback (F) = iter_007 C.4 with the replacement term). With a pair,
    each post-death month of h takes rho^C's own month-t charge for h when h is ALIVE (P1) or POST-DEATH (P2) there, and the
    fallback when h is CENSORED there (P3). Returns totals, month counts and (write_cache) the run's own cache arrays."""
    pd_ = model.pd
    p = model.prm
    assert pd_ is not None
    out: dict[str, Any] = {"pub": 0.0, "sh": 0.0, "rc": 0.0, "ae": 0.0, "dw_legacy": 0.0, "pub_legacy": 0.0, "n8": 0,
                           "months": [0, 0, 0, 0], "id_bad": 0, "legacy": 0, "cache": None, "dec": None}
    alive = pd_["alive"][1:]  # t = 24..143
    tt = np.arange(24, STEPS)
    pu = PU0 * (1.0 + p.d_r) ** (tt // 12)
    xr = pd_xr(model)[1:]
    own = {"pub": np.where(alive, pd_["a"][1:], 0.0), "sh": np.where(alive, pu[:, None] * pd_["un"][1:], 0.0),
           "rc": np.where(alive, PR_REPL * xr, 0.0), "ae": np.where(alive, pd_["ae"][1:], 0.0)}
    st = np.where(alive, 0, 2).astype(np.int8)
    for h, td in model.pd_deaths:
        st[td - 24:, h] = 1
    if np.any(alive & (st != 0)):
        out["id_bad"] += 1
    out["rc_alive"] = float(own["rc"].sum())
    if pair is not None and model.pd_key is not None:
        for k_ in ("entry", "y", "sd", "uacc"):
            if not np.array_equal(pair[k_], model.pd_key[k_]):
                out["id_bad"] += 1  # [CODE paired post-death] identity mismatch (not a fallback)
    booked = {k_: v.copy() for k_, v in own.items()}  # the run's own month charges, post-death months filled below
    for j, (h, td) in enumerate(model.pd_deaths):
        r0 = td - 24
        vec = pdr["vec"].get(j)
        if vec is None:  # [PD-FALLBACK-006] (pool < 5; expected never): iter_006 total, no monthly split
            out["legacy"] += 1
            out["pub_legacy"] += float(model.d_cfsum[j])
            out["dw_legacy"] += dws[j]
            out["months"][3] += STEPS - td
            continue
        fb = {"pub": vec[0], "sh": vec[1], "rc": vec[2], "ae": vec[3]}
        if pair is None:
            for k_ in fb:
                booked[k_][r0:, h] = fb[k_]
            out["months"][3] += STEPS - td
        else:
            stc = pair["st"][r0:, h]
            use_p = stc != 2
            for k_ in fb:
                booked[k_][r0:, h] = np.where(use_p, pair[k_][r0:, h], fb[k_])
            out["months"][0] += int((stc == 0).sum())
            out["months"][1] += int((stc == 1).sum())
            out["months"][2] += int((stc == 2).sum())
        out["n8"] += 1
        out["pub"] += float(booked["pub"][r0:, h].sum())
        out["sh"] += float(booked["sh"][r0:, h].sum())
        out["rc"] += float(booked["rc"][r0:, h].sum())
        out["ae"] += float(booked["ae"][r0:, h].sum())
    if write_cache:
        out["cache"] = {"st": st, "pub": booked["pub"], "sh": booked["sh"], "rc": booked["rc"], "ae": booked["ae"]}
    if pair is not None and p.scenario == "SC_PANDEMIC":
        # [G03] CLAIM-12 decomposition over C24 members (per household-month of N_h*120); residual = the part of the O2 difference
        #   outside members' month charges (ExtPub, clawbacks) plus censored months
        pst = pair["st"]
        dd = {}
        for k_ in ("pub", "sh", "rc"):
            diff = booked[k_] - pair[k_]
            dd[f"surv_{k_}"] = float(diff[(st == 0) & (pst == 0)].sum())
            dd[f"avert_{k_}"] = float(diff[(st == 0) & (pst == 1)].sum())
            dd[f"excess_{k_}"] = float(diff[(st == 1) & (pst != 1)].sum())
            dd[f"bothdead_{k_}"] = float(diff[(st == 1) & (pst == 1)].sum())
            dd[f"cens_{k_}"] = float(diff[st == 2].sum())
        out["dec"] = dd
    return out


def summarize(model: ElderCareModel, pair: dict[str, np.ndarray] | None = None, write_cache: bool = False) -> dict[str, Any]:
    m = model.m
    p = model.prm
    n_mm = N_H * N_MONTHS_EVAL
    ev = slice(24, STEPS)
    # cohort-accounted objectives [C05]
    pdw = float(m["pd_w"][ev].sum())
    o1 = float((m["o1_num"][ev].sum() + pdw) / max(m["o1_den"][ev].sum() + pdw, 1e-12))
    p23pd = float(m["p23_pd"][ev].sum())
    p23_den = float(m["p23_den"][ev].sum()) + p23pd
    o1_p23 = float((m["p23_num"][ev].sum() + p23pd) / p23_den) if p23_den > 0 else math.nan
    out_sum = float(m["out_t"][ev].sum())
    ext_pub = p.s_pub * m["ext_na"]  # ExtPub = s_pub*ext_NA summed over t = 24..143 [D35]
    o2_006 = (out_sum + ext_pub + m["cf_post"]) / n_mm  # [D30, D35] iter_006 O2 (reported as O2_006; enters J_006 only)
    # [F01, F02] iter_007 O2 = [Out + ExtPub + SU + sum PD2]/(N_h*120); O2_pub = [Out + ExtPub + sum PD2pub]/(N_h*120)
    pdr = pd_post_death(model)
    fb_cf = float(sum(model.d_cfsum[j] for j in pdr["fallback"]))  # [PD-FALLBACK-006] deaths keep the iter_006 cf_h,t
    o2 = (out_sum + ext_pub + m["su"] + pdr["pd2"] + fb_cf) / n_mm
    o2_pub = (out_sum + ext_pub + pdr["pd2pub"] + fb_cf) / n_mm
    o2_shadow = o2 - o2_pub
    o2_noext = (out_sum + m["su"] + pdr["pd2"] + fb_cf) / n_mm
    o2_chat = (out_sum + m["pd_chat"]) / n_mm  # iter_004 accounting (chat_h, no ExtPub)
    o2_alive = out_sum / n_mm
    o3 = (m["o3_num"] + m["o3_pd"]) / max(m["o3_den"] + m["o3_pd"], 1)
    d4 = m["c24_size"] * N_MONTHS_EVAL - m["censored_mm"]
    o4_unw = 1000.0 * m["o4_events"] / max(d4, 1)  # iter_004 definition (dw_h = 1)
    # [D30] death weights dw_h = 1 + ae(n_last)*rl_h, rl_h = min(144 - t_d, 1/(m0_{t_d}*(1 + 2*[n_last = 2])))
    ae_rate = [0.0] + [float(m["ae_n"][nn] / m["mm_n"][nn]) if m["mm_n"][nn] > 0 else 0.0 for nn in (1, 2)]
    dws = [1.0 + ae_rate[nl] * min(144.0 - td, 1.0 / (m0d * (1.0 + 2.0 * (nl == 2)))) for td, nl, m0d in model.deaths_c24]
    ae_alive = m["o4_events"] - m["c24_deaths"]
    o4_006 = 1000.0 * (ae_alive + float(sum(dws))) / max(d4, 1)  # iter_006 O4 (D30 dw_h) [reported]
    # [F02] O4 = 1000*(AE + sum dw7_h)/D4, dw7_h = 1 + sum_{t_d..143} AEbar_h,t; fallback deaths keep dw_h
    dw7_sum = pdr["n_matched"] + pdr["aebar"] + float(sum(dws[j] for j in pdr["fallback"]))
    o4 = 1000.0 * (ae_alive + dw7_sum) / max(d4, 1)
    o2_007, o4_007 = o2, o4  # [G03] iter_007 O2 and O4 (matched-cohort PD2_h,t and dw7_h, no RC): O2_007, O4_007
    o2pub_007 = o2_pub
    # [G01-G03] iter_008 O2 = [Out + ExtPub + SU + RC + sum PD8]/(N_h*120), O2 = O2_pub + O2_shadow + O2_repl; O4 with dw8_h
    p8 = pd8_paired(model, pdr, dws, pair, write_cache)
    rc_tot = p8["rc_alive"]
    o2_pub = (out_sum + ext_pub + p8["pub"] + p8["pub_legacy"]) / n_mm
    o2_shadow = (m["su"] + p8["sh"]) / n_mm
    o2_repl = (rc_tot + p8["rc"]) / n_mm
    o2 = o2_pub + o2_shadow + o2_repl
    dw8_sum = p8["n8"] + p8["ae"] + p8["dw_legacy"]
    o4 = 1000.0 * (ae_alive + dw8_sum) / max(d4, 1)
    o2_noext = o2 - ext_pub / n_mm
    if p8["cache"] is not None:
        model.pair_cache = dict(p8["cache"], tot=np.array([o2, o2_pub, o2_shadow, o2_repl]), **(model.pd_key or {}))
    fund_out = m["vout"] + m["sup"] + m["credit"] + m["rg"]  # [G04] the gap is a fund item (exactly +0.0 when rg = 0)
    # [I03] FA counts the surcharge only as used: FA = (Rev - RevS + U)/fund_out, U = sum of ring-fence draws (RevS and the MoE
    #   clawback actually spent on RG). Without an episode RevS = U = 0.0 and this is iter_009's Rev/fund_out bitwise.
    fa = math.inf if fund_out <= 1e-9 else (m["rev"] - m["revS"] + m["rf_u"]) / fund_out
    acc_den = float(m["acc_den_t"][ev].sum())
    access = float(m["acc_num_t"][ev].sum() / acc_den) if acc_den > 0 else math.nan
    acc_path = np.where(m["acc_den_t"] > 0, m["acc_num_t"] / np.maximum(m["acc_den_t"], 1e-12), np.nan)
    agacc = (m["acc_ag_mcd"] / m["req_ag_mcd"]) if m["req_ag_mcd"] > 0 else math.nan
    paid = m["h_agency"] + m["h_ip"] + m["h_gray"]
    o1m = np.where(m["o1_den"] > 0, m["o1_num"] / np.maximum(m["o1_den"], 1e-12), 0.0)
    adopters = []
    coh = model.h_cohort
    for slot in np.flatnonzero(coh & (model.h_adopt_t >= 24) & (model.h_adopt_t <= STEPS - 12)).tolist():
        adopters.append((int(model.hid[slot]), int(model.h_adopt_t[slot]), float(model.h_paid12[slot]),
                         int(model.h_ae12[slot])))
    late = slice(120, 144)
    vr = m["vend_rev"]
    o1s = np.where(np.arange(STEPS) >= 24, o1m, np.where(m["o1_all_den"] > 0, m["o1_all_num"] / np.maximum(m["o1_all_den"], 1e-12), 0.0))
    conv = float(STEPS - 1)
    for tt in range(30, STEPS):
        if (abs(float(m["g"][tt - 5:tt + 1].mean() - m["g"][tt - 11:tt - 5].mean())) < 0.002
                and abs(float(o1s[tt - 5:tt + 1].mean() - o1s[tt - 11:tt - 5].mean())) < 0.005):
            conv = float(tt)
            break
    n_qtr = len(m["p_gray"])
    pad_n = float(m["pad_play"].sum())
    wh_n = float(m["wh_play"].sum())
    leak_net = m["leak_gross"] - m["claw"]
    sup_sum = m["sup"]
    pad_net = m["pad_ex_gross"] - m["padcb"]
    cb = m["cb_check"]
    # [D12] O1 over ALIVE member-months only
    o1_alive_den = float(m["o1_den"][ev].sum())
    o1_alive = float(m["o1_num"][ev].sum()) / o1_alive_den if o1_alive_den > 0 else math.nan
    # [D27, D28] access_auth (iter_004 rate), access_ex_fip_auth, authorization drift; access = the K1 metric
    auth_den = float(m["auth_den_t"][ev].sum())
    access_auth = float(m["auth_num_t"][ev].sum()) / auth_den if auth_den > 0 else math.nan
    ex_den = auth_den - m["auth_fip"]
    access_ex_fip = m["deliv_mcd_ex"] / ex_den if ex_den > 1e-12 else math.nan
    a36 = slice(24, 60)
    acc36_den = float(m["acc_den_t"][a36].sum())
    acc36 = float(m["acc_num_t"][a36].sum()) / acc36_den if acc36_den > 0 else math.nan
    tl = int(m["t_launch"])
    pr_launch = m["pr_t"][tl:STEPS]
    bi_n = float(m["bi_play"].sum())
    accz = m["acc_z"]
    d22 = [e for e in model.vendor.ev_log]
    first_d = d22[0] if d22 else None
    acc_sd = [float(m["acc_sd_num"][k] / m["acc_sd_den"][k]) if m["acc_sd_den"][k] > 0 else math.nan for k in (0, 1)]
    ip_all = m["h_ip"] + m["fip"]
    mcd_all = m["deliv_mcd"]
    # [D16] CH9 accumulators: flushed leavers plus cohort members still present at t = 143 that were ever eligible
    still = model.h_cohort & model.h_ever_elig
    ch9 = m["ch9"] + model.h_ch9[still].sum(axis=0)
    # [D10] pro-rating path and rationing
    pr_ev = m["pr_t"][ev]
    acc_path48 = acc_path[48:57]
    a_vals = m["a_vals"]
    chv = m["chat_vals"]
    ev_log = model.vendor.ev_log
    relE = np.asarray(model.relE, dtype=np.float64)
    return {
        "O1": o1, "O1_alive": o1_alive, "O2": o2, "O2_alive": o2_alive, "O3": o3, "O4": o4, "O1_P23": o1_p23,
        "O2_pub": o2_pub, "O2_shadow": o2_shadow, "O2_006": o2_006, "O4_006": o4_006,  # [F01, F02]
        "O2_repl": o2_repl, "O2_007": o2_007, "O4_007": o4_007, "O2_pub007": o2pub_007,  # [G01-G03]
        "RHphm": float((pd_xr(model)[1:] * model.pd["alive"][1:]).sum()) / n_mm if model.pd is not None else 0.0,
        "RC_phm": rc_tot / n_mm, "O2_pd8": (p8["pub"] + p8["pub_legacy"] + p8["sh"] + p8["rc"]) / n_mm,
        "O4_death8": 1000.0 * dw8_sum / max(d4, 1), "pd8_months": list(p8["months"]), "pd8_idbad": int(p8["id_bad"]),
        "pd8_legacy": int(p8["legacy"]), "pd8_n": int(p8["n8"]), "pd8_paired": int(pair is not None),
        "dec12": None if p8["dec"] is None else {k_: v / n_mm for k_, v in p8["dec"].items()},
        "o2sq_floor": int(o2 < 1.0),
        "rg_phm": m["rg"] / n_mm, "rg_hours": float(m["rg_hours"]), "rg_atcap_share": m["rg_atcap"] / m["rg_hours"] if m["rg_hours"] > 0 else 0.0,
        "rg_act_m": int(m["rg_act_m"]), "gp_mean_active": m["rg_gp_sum"] / m["rg_act_m"] if m["rg_act_m"] > 0 else 0.0,
        "unpaid_rg_phm": m["unpaid_rg"] / n_mm, "medbase_sum": float(m["medbase"]), "rg_sum": float(m["rg"]),
        "rg_key": int(model.planner.combo[12]),
        # [H03-H05, H20] iter_009 per-run metrics (deterministic; enter no agent decision)
        "moe_key": int(model.planner.combo[13]), "s_key": float(model.planner.combo[14]),
        "MB36": float(m["medbase_t"][36:STEPS].sum()) / (N_H * 108),
        "acc36P": (float(m["acc_num_t"][36:STEPS].sum()) / float(m["acc_den_t"][36:STEPS].sum())
                   if float(m["acc_den_t"][36:STEPS].sum()) > 0 else math.nan),
        "revS_phm": m["revS"] / n_mm, "revS_sum": float(m["revS"]), "supcut_phm": m["supcut"] / n_mm, "rf_u_phm": m["rf_u"] / n_mm,
        "rf_end": float(model.rf), "rf_max": float(m["rf_max"]), "S0a": float(m["S0a"]), "S1a": float(m["S1a"]),
        "e_m": int(m["e_m"]), "moe_withheld_phm": m["moe_withheld"] / n_mm, "moe_withheld_sh": float(m["moe_withheld_sh"]),
        "gcut_paid": float(m["gcut_paid"]), "cut_sum": float(m["cut_sum"]), "cov_sum": float(m["cov_sum"]),
        "rgpad_sum": float(m["rgpad"]), "exits_top_e": int(m["exits_top_e"]), "surch_max": float(m["surch_max"]),
        "gpraw_mean_active": (float(m["gpraw_path"][m["gpraw_path"] > 0].mean()) if np.any(m["gpraw_path"] > 0) else 0.0),
        "FA_E": (math.inf if fund_out <= 1e-9 else (m["rev"] - m["revS"]) / fund_out), "rev_sum": float(m["rev"]),
        # [I02, I03, I07, I08] iter_010 per-run metrics (deterministic; enter no agent decision)
        "FA_all": (math.inf if fund_out <= 1e-9 else (m["rev"] + m["cb"]) / fund_out),  # iter_009-style (idle RF counted)
        "cbm_phm": m["cbm"] / n_mm, "cbm_sum": float(m["cbm"]), "trp_num": float(m["trp_num"]),
        "TR_pay": (float(m["trp_num"]) / float(m["cut_sum"]) if m["cut_sum"] > 0 else 0.0),
        "rf_u_sum": float(m["rf_u"]), "revS_idle_end": float(model.rf),
        "dw_phm_tau": (m["dw_avoid_tau"] + m["dw_exit_tau"]) / n_mm,
        "ser_rg": m["rg_t"].tolist(), "ser_cb": m["cb_t"].tolist(), "ser_rev": m["rev_path"].tolist(), "ser_s0": m["s0_t"].tolist(),
        "ser_s1": m["s1_t"].tolist(), "ser_e": m["e_path"].tolist(),
        "UNphm": m["un_sum"] / n_mm, "SU_phm": m["su"] / n_mm,
        "O2_pd7": (pdr["pd2"] + fb_cf) / n_mm, "O2_pd7pub": (pdr["pd2pub"] + fb_cf) / n_mm,  # [F02] post-death O2 term
        "O4_death7": 1000.0 * dw7_sum / max(d4, 1),  # [F02] O4 death term (sum dw7_h)
        "pd_lvl": list(pdr["lvl"]), "pd_min_S": pdr["min_S"], "pd_carry": int(pdr["carry"]),
        "pd_fallback": len(pdr["fallback"]), "pd_bad": int(pdr["pd_bad"]), "pd_n": len(model.pd_deaths),
        "pi_R_pm": m["pi_R"] / N_MONTHS_EVAL, "pi_cash_pm": m["pi_cash"] / N_MONTHS_EVAL,  # [F09] all agencies, per month
        "cr_atcap_share": m["cr_atcap"] / m["cr_hours"] if m["cr_hours"] > 0 else 0.0,  # [F07]
        "c24_deaths": int(m["c24_deaths"]), "D4": int(d4), "censored_mm": int(m["censored_mm"]),
        "FA": fa, "fund_out": fund_out, "fund_out_phm": fund_out / n_mm, "fa_no_outlay": int(fund_out <= 1e-9),
        "sh_S0": float(m["sh_S0"]), "sh_S1": float(m["sh_S1"]),
        "g_backstop_phm": m["g_backstop"] / n_mm, "idle_fund_phm": float(model.fund) / n_mm,
        "dw_phm": (m["dw_avoid"] + m["dw_exit"]) / n_mm,
        "conv_step": conv,
        "access": access, "access_undefined": int(acc_den <= 0),
        "access_pre60": float(np.nanmean(acc_path[24:60])) if np.any(~np.isnan(acc_path[24:60])) else math.nan,
        "access_post60": float(np.nanmean(acc_path[60:])) if np.any(~np.isnan(acc_path[60:])) else math.nan,
        "acc": float(agacc), "acc_undefined": int(m["req_ag_mcd"] <= 0),
        "auth_wl_share": m["auth_wl"] / auth_den if auth_den > 0 else 0.0,
        "gray_hour_share": float(m["h_gray"] / paid) if paid > 0 else 0.0,
        "ip_hour_share": float(m["h_ip"] / paid) if paid > 0 else 0.0,
        "sg_mean": float(np.nanmean(m["sg"][24:])),
        "sg_late": float(np.nanmean(m["sg"][late])),
        "p_gray_mean": float(np.mean(m["p_gray"])) if m["p_gray"] else math.nan,
        "p_gray_clip_hi_share": m["clip_hi"] / n_qtr if n_qtr else 0.0,
        "p_gray_clip_lo_share": m["clip_lo"] / n_qtr if n_qtr else 0.0,
        "formal_head_60": float(m["formal_head"][60]),
        "formal_head_late": float(np.mean(m["formal_head"][late])),
        "formal_wage_late": float(np.nanmean(m["formal_wage"][late])),
        "outside_wage_late": float(np.mean(m["outside_wage"][late])),
        "pool_late": float(np.mean(m["pool"][late])),
        "seps_per_month": float(np.mean(m["seps"][ev])), "ents_per_month": float(np.mean(m["ents"][ev])),
        "f_seps": int(m["f_seps"]), "f_ents": int(m["f_ents"]), "f_aide_months": int(m["f_aide_months"]),
        "ch7_formal_sep_annual": 12.0 * m["f_seps"] / m["f_aide_months"] if m["f_aide_months"] else math.nan,
        "price_med": float(np.median(m["price_mean"])) if m["price_mean"] else math.nan,
        "markup_med": float(np.median(m["markups"])) if m["markups"] else math.nan,
        "g_med": float(np.median(m["g"][ev])),
        "c_care_clip": float(np.mean([a.c_care_clip for a in model.agencies])),
        "vendor_price_mean": float(np.mean(m["vendor_price"])) if m["vendor_price"] else math.nan,
        "fr_play": m["fr_play"].tolist(), "rb_play": m["rb_play"].tolist(), "ao_play": m["ao_play"].tolist(),
        "sc_play": m["sc_play"].tolist(),
        "pad_share": (m["pad_play"] / pad_n).tolist() if pad_n else [0.0] * 4,
        "wh_share": (m["wh_play"] / wh_n).tolist() if wh_n else [0.0] * 3,
        "wh_pos_share": float(m["wh_play"][1:].sum() / wh_n) if wh_n else 0.0,
        "pad_det": int(m["pad_det"]),
        "pad_excess_gross_phm": m["pad_ex_gross"] / n_mm, "pad_excess_net_phm": pad_net / n_mm,
        "pad_net_sup_share": pad_net / sup_sum if sup_sum > 1e-9 else 0.0,
        "debar_month": int(m["debar"]), "exit_month": int(m["exit"]),
        "fr_hat": float(m["fr_hat"]), "claw_phm": m["claw"] / n_mm,
        "cb_ok": int(cb is None or (abs(cb[0] - 2.0 * cb[1] * cb[2]) <= 1e-6
                                   and abs(cb[3] - min(cb[4] * cb[0], max(0.0, cb[5]))) <= 1e-6 and -1e-12 <= cb[3] <= cb[0] + 1e-6)),
        "cb_phm": m["cb"] / n_mm, "cbc_phm": m["cbc"] / n_mm, "cbu_phm": m["cbu"] / n_mm,
        "debarred": int(m["debar"] >= 0),
        "fr_path": [float(x) for x in m["fr_path"]], "rb_path": [float(x) for x in m["rb_path"]],
        "fr_mean": float(np.mean(m["fr_path"])) if m["fr_path"] else 0.0,
        "fr_pos_share": float(np.mean(np.asarray(m["fr_path"]) > 0)) if m["fr_path"] else 0.0,
        "rb_play_d03": m["rb_play_d03"].tolist(),
        "ev_log": [{"t": int(e["t"]), "ev": [float(v) for v in e["ev"]], "fr": int(e["fr"]), "rb": int(e["rb"])} for e in ev_log],
        "fip_phm": m["fip"] / n_mm, "fampay_phm": m["fampay"] / n_mm,
        "fip_share_ip": m["fip"] / ip_all if ip_all > 0 else 0.0,
        "fip_share_mcd": m["fip"] / mcd_all if mcd_all > 0 else 0.0,
        "access_ex_fip": access_ex_fip, "access_sd0": acc_sd[0], "access_sd1": acc_sd[1],
        "access_48_56": float(np.nanmean(acc_path48)) if np.any(~np.isnan(acc_path48)) else math.nan,
        "access_path_44_60": [float(x) for x in acc_path[44:61]],
        "ip_head_47": float(m["ip_head"][47]), "ip_head_60": float(m["ip_head"][60]),
        "pr_min": float(pr_ev.min()), "pr_mean": float(pr_ev.mean()), "pr_lt1_months": int((pr_ev < 1.0 - 1e-12).sum()),
        "rationed_phm": m["rationed"] / n_mm,
        "rationed_ip_share": m["rationed"] / m["auth_ip"] if m["auth_ip"] > 0 else 0.0,
        "unpaid_sup_phm": m["unpaid_sup"] / n_mm, "unpaid_credit_phm": m["unpaid_credit"] / n_mm,
        "unpaid_v_phm": m["unpaid_v"] / n_mm,
        "msp_max": float(m["msp_t"].max()), "ext_phm": m["ext"] / n_mm,
        "uf_mean": float(np.nanmean(m["uf_t"][ev])), "relE_mean": float(np.nanmean(m["relE_t"][ev])),
        "relE_0": float(relE[0]) if relE.size else math.nan,
        "a_min": float(m["a_min"]), "a_max": float(m["a_max"]),
        "a_med": float(np.median(a_vals)) if a_vals else math.nan,
        "chat_min": float(np.min(chv)) if chv else math.nan, "chat_med": float(np.median(chv)) if chv else math.nan,
        "chat_max": float(np.max(chv)) if chv else math.nan,
        "ch9_paid": float(ch9[0]), "ch9_total": float(ch9[1]), "ch9_fip": float(ch9[2]), "ch9_ip": float(ch9[3]),
        "ch9_modes": m["ch9_modes"].tolist(),
        "fam_ip_share_sq": m["fam_ip_num"] / m["fam_ip_den"] if m["fam_ip_den"] > 0 else math.nan,
        "ch10_signup": int(m["signup_n"]),
        "ch10_active_pm": m["active_mm"] / m["tu_den"] if m["tu_den"] else math.nan,
        "ch10_ret12": m["ret_k"] / m["ret_n"] if m["ret_n"] else math.nan, "ch10_ret_n": int(m["ret_n"]),
        "e_sp": float(p.e_sp), "gamma_ent": float(p.gamma_ent), "ell_cert": int(p.ell_cert), "sdir": float(p.sdir),
        "kc": float(p.kc), "phi_conv": float(p.phi_conv),
        "leak_gross": m["leak_gross"] / n_mm, "leak_net": leak_net / n_mm,
        "forfeit_phm": m["forfeit"] / n_mm, "gpg": m["vp_ghost"] / n_mm,
        "raas_oop_per_unit": (m["raas_oop_sum"] / m["raas_units"]) if m["raas_units"] else math.nan,
        "raas_units_36": int(m["raas_units"]),
        "vpl": (m["vc_legit_sum"] / m["vc_legit_n"]) if m["vc_legit_n"] else math.nan,
        "to_per_unit": (m["to_num"] / m["raas_units"]) if m["raas_units"] else math.nan,
        "addon_rev36": m["addon_rev36"], "vend_rev36": m["vend_rev36"],
        "addon_share": m["addon_rev36"] / m["vend_rev36"] if m["vend_rev36"] > 0 else 0.0,
        "tu12": m["tu_num"] / m["tu_den"] if m["tu_den"] else math.nan,
        "pooled_share": m["pooled_mm"] / m["ag_mm"] if m["ag_mm"] else 0.0,
        "pooled_saving_rate": m["pool_phi"] / m["pool_solo"] if m["pool_solo"] > 0 else 0.0,
        "neighbour_rate": m["nb_num"] / m["nb_den"] if m["nb_den"] else 0.0,
        "split_rate": m["proto_split"] / m["proto"] if m["proto"] else 0.0,
        "coalitions_per_month": m["coalitions"] / N_MONTHS_EVAL,
        "rev_phm": m["rev"] / n_mm, "medrec_phm": m["medrec"] / n_mm,
        "exits_dom": int(m["exits_dom"]), "gifts": int(m["gifts"]),
        "pen_months_mean": float(np.mean(m["pen_months"])) if m["pen_months"] else 0.0,
        "ch1_liquid12": m["onset_liq"] / m["onset_n"] if m["onset_n"] else math.nan,
        "ch1_topdecile_rev_share": m["rev_top"] / m["rev"] if m["rev"] > 0 else math.nan,
        "ch1_lag_months": float(np.median(m["lags"])) if m["lags"] else math.nan,
        "ch3_retention12": m["ch3_ret"] / m["ch3_n"] if m["ch3_n"] else math.nan,
        "ch3_vendor_margin": m["vend_prof"] / vr if vr > 0 else math.nan,
        "waived_phm": m["waived"] / n_mm,
        "a_identity_max": float(m["a_identity_max"]), "chat_neg": int(m["chat_neg"]), "O2_pd": float(m["pd_chat"]) / n_mm,
        # ---- iter_005 [D22-D42]
        "O2_chat": o2_chat, "O2_noext": o2_noext, "O4_unw": o4_unw, "O2_cf": m["cf_post"] / n_mm,
        "extpub_phm": ext_pub / n_mm, "ext_na_phm": m["ext_na"] / n_mm,
        "ae_rate_n1": ae_rate[1], "ae_rate_n2": ae_rate[2], "dw_mean": float(np.mean(dws)) if dws else math.nan,
        "cf_min": float(m["cf_min"]) if m["cf_meds"] else math.nan, "cf_max": float(m["cf_max"]) if m["cf_meds"] else math.nan,
        "cf_med": float(np.median(m["cf_meds"])) if m["cf_meds"] else math.nan,
        "cf_fb_pool": int(m["cf_fb_pool"]), "cf_fb_chat": int(m["cf_fb_chat"]),
        "access_auth": access_auth, "access_ex_fip_auth": access_ex_fip,
        "auth_drift": m["auth_sum"] / m["authn_sum"] if m["authn_sum"] > 0 else math.nan,
        "acc36": acc36, "t_launch": tl, "FT": tl - 24, "res": float(model.planner.res),
        "pr_min_launch": float(pr_launch.min()) if len(pr_launch) else 1.0,
        "pr_path": [float(x) for x in m["pr_t"][24:]],
        "rationed_t": [float(x) for x in m["rationed_t"][24:]],
        "pr_launch_fix": m.get("pr_launch_fix"),
        "ph_phm": m["ph"] / n_mm, "ic_phm": m["ic"] / n_mm, "inflcb_phm": m["inflcb"] / n_mm,
        "ic_net_phm": (m["ic"] - m["inflcb"]) / n_mm,
        "infl_det": int(m["infl_det"]), "infl_det_months": [int(x) for x in m["infl_det_months"]],
        "bi_share": (m["bi_play"] / bi_n).tolist() if bi_n else [0.0] * 4, "bi_act_km": int(m["bi_act_km"]),
        "n_draw23": int(model.n_draw23), "n_draw24": int(model.n_draw24),
        "conv_share_mean": float(np.mean(m["conv_share"])) if m["conv_share"] else math.nan,
        "conv_share_24": float(m["conv_share"][0]) if m["conv_share"] else math.nan,
        "conv_share_143": float(m["conv_share"][-1]) if m["conv_share"] else math.nan,
        "acc_z_req": accz[0].tolist(), "acc_z_acc": accz[1].tolist(),
        "planning_g2": int(m["planning_g2"]), "planning_band": int(m["planning_band"]),
        "s59_auth": m["s59_auth"] / m["s59_mm"] if m["s59_mm"] else math.nan,
        "s59_tot": m["s59_tot"] / m["s59_mm"] if m["s59_mm"] else math.nan,
        "s59_ae": m["s59_ae"] / m["s59_mm"] if m["s59_mm"] else math.nan, "s59_mm": int(m["s59_mm"]),
        "b_up": float(p.b_up), "sig_acc": float(p.sig_acc), "e_conv": float(p.e_conv), "s_pub": float(p.s_pub),
        "d22_first": None if first_d is None else {"t": int(first_d["t"]), "fr": int(first_d["fr"]),
                                                    "ev": [float(v) for v in first_d["ev"]]},
        "d22_log": [{"t": int(e["t"]), "fr": int(e["fr"]), "gain": [float(v) for v in e["gain"]],
                     "pdet": [float(v) for v in e["pdet"]], "claw": [float(v) for v in e["claw"]], "dloss": float(e["dloss"]),
                     "x": {k: float(v) for k, v in e["x"].items()}} for e in d22],
        "o1_month": o1m[24:].round(10).tolist(),
        "adopters": adopters,
        "code_fail": dict(model.code_fail),
        "calib": dict(model.calib),
        "h4": model.h4,
        "n_a0": int(model.N_a0),
        "gray_removed": int(m.get("gray_removed", 0)),
        "asset_applied": int(m.get("asset_applied", 0)),
        "price_21_23": [float(x) for x in model.vendor.price.played[7:8]],
        "c_full": float(p.c_full), "sns": float(p.sns), "gamma_ret": float(p.gamma_ret),
        # ---- iter_006 [E02, E05, E08, E11]
        "k": float(model.planner.combo[11]), "twin": int(model.twin), "sig_acc_lhs": float(p.sig_acc_lhs),
        "credit_phm": m["credit"] / n_mm, "cr_hours": float(m["cr_hours"]),
        "cr_mean_1kz": m["cr_w1kz"] / m["cr_hours"] if m["cr_hours"] > 0 else math.nan,
        "cr_gt8_share": m["cr_gt8"] / m["cr_hours"] if m["cr_hours"] > 0 else 0.0, "cpay_max": float(m["cpay_max"]),
        "access_ztop": m["acc_ztop_num"] / m["acc_ztop_den"] if m["acc_ztop_den"] > 0 else math.nan,
        "O4_death": 1000.0 * float(sum(dws)) / max(d4, 1), "acc_chk": int(m["acc_chk"]),
        "margin_chk_max": float(m["margin_chk_max"]),
    }





# =====================================================================================================
# Sweep orchestration (B.10) with a /tmp checkpoint of completed tasks
# =====================================================================================================
_TR: TractData | None = None
_LHS: dict[int, dict[str, float]] | None = None


def _init_worker() -> None:
    global _TR, _LHS
    _TR = load_tract_data()
    _LHS = build_lhs_table()


def writes_pair_cache(tier: str, sc: str, seed: int, raas: bool, combo: Combo, vname: bool = False) -> bool:
    """[H12] E.11: caches come only from SC_CENTRAL result runs at seeds 101..116 (SQ's Tier A0 runs, A0c, B, B16, Tier T)."""
    return (sc == "SC_CENTRAL" and raas and seed in SEEDS_A and not vname
            and (tier in PAIR_WRITE_TIERS or (tier == "A0" and tuple(combo) == SQ)))


def p25_fa(v: Any) -> float:
    """[H06] numpy.quantile(FA, 0.25, method='linear'); FA = +inf (no fund outlay) counts as passing (never a sentinel)."""
    a = np.asarray(v, dtype=np.float64)
    if a.size == 0:
        return math.nan
    if np.all(np.isinf(a)):
        return math.inf
    return float(np.quantile(np.where(np.isinf(a), 1e300, a), 0.25, method="linear"))


def k3s_rule(p25_by_sc: dict[str, float]) -> tuple[bool, float, str]:
    """[H06] K3s on one seed set: PASS iff min over the executed ACT9 scenarios of the p25 FA >= 1.0 (no scenario -> FAIL)."""
    if not p25_by_sc:
        return False, math.nan, "-"
    b = min(p25_by_sc, key=lambda k: p25_by_sc[k])
    return p25_by_sc[b] >= 1.0, p25_by_sc[b], b


SC_MENU_RANK = {-1: 2, 60: 1, 36: 0}  # [H03] onset order none > 60 > 36


def payer_br(lines: dict[str, tuple[float, float]], lam: float) -> str:
    """[H03] E.4 BR(x; lambda') = argmin over the menu of a + lambda'*b; ties -> higher M_rcut, then later onset."""
    return min(lines, key=lambda sc: (lines[sc][0] + lam * lines[sc][1], -MENU_SC[sc][0], -SC_MENU_RANK[MENU_SC[sc][1]]))


def clean_metrics(met: dict[str, float]) -> dict[str, float]:
    """[H11] an undefined value (inf, NaN) or a sentinel-sized value is omitted from a pareto_frontier row, never replaced."""
    return {k: float(v) for k, v in met.items() if math.isfinite(float(v)) and abs(float(v)) < 1e8}


PAIR_WRITE_TIERS = ("A0c", "B", "B16", "T")  # [H12] SC_CENTRAL result runs; Tier A0 writes only for SQ (never E, F, V, ...)


def pair_path(pdir: str, combo: Combo, seed: int, twin: bool) -> Path:
    """[G12] cache file of the SC_CENTRAL run (x0, seed): x0 = the combo with rg = 0 (exact repr of every lever) and the twin flag."""
    key = json.dumps([[repr(float(v)) for v in twin_rg0(tuple(combo))], int(seed), bool(twin)])
    return Path(pdir) / (hashlib.sha1(key.encode()).hexdigest() + ".npz")


def load_pair(pdir: str | None, sc: str, combo: Combo, seed: int, twin: bool, raas: bool) -> tuple[dict[str, np.ndarray] | None, bool]:
    """Returns (pair arrays, pairable): pairable runs (D.4 PAIR, RaaS on, seeds 101..116) read their SC_CENTRAL pair's cache."""
    if pdir is None or sc not in PAIR_SCS or not raas or seed not in SEEDS_A:
        return None, False
    fp = pair_path(pdir, combo, seed, twin)
    if not fp.exists():
        return None, True  # [PD-NOPAIR]
    with np.load(fp) as z:
        return {k: z[k] for k in z.files}, True


def _run_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    """One (scenario, seed, raas[, tau in SC_AVOID]) burn-in shared by a chunk of combos (levers are SQ for t < 24; in SC_AVOID
    the announced tau drives domicile exits from t = 12, so its burn-in is shared only within one tau). Combos listed in
    task['twins'] run with the Tier T twin flag (k = 0 with c_f > 0 allowed) [E11]."""
    assert _TR is not None and _LHS is not None
    prm = get_params(task["seed"], task["sc"], _LHS)
    base = ElderCareModel(prm, _TR, task["combos"][0], raas_enabled=task["raas"])
    base.run_burn_in()
    twins = {tuple(c) for c in task.get("twins", [])}
    out = []
    for combo in task["combos"]:
        mm = base.snapshot()
        mm.set_combo(combo, float(task.get("res", {}).get(tuple(combo), 0.0)))  # [F10] Res = 2*Ohat(M04) for M16
        mm.twin = tuple(combo) in twins
        track = task.get("track", {}).get(combo)
        if track:
            mm.twin_track = dict(track)
        mm.run_to_end()
        pdir = task.get("pair_dir")
        pair, pairable = load_pair(pdir, task["sc"], tuple(combo), task["seed"], mm.twin, task["raas"])
        write = pdir is not None and writes_pair_cache(task["tier"], task["sc"], task["seed"], task["raas"], tuple(combo),
                                                       "vname" in task)  # [H12] a non-SQ Tier A0 run is a tau = 0 probe: never writes
        s = summarize(mm, pair=pair, write_cache=write)
        s["pd8_nopair"] = int(pairable and pair is None)
        s["cache_written"] = int(bool(write and mm.pair_cache is not None))  # [H12] logged writer (checked in [CODE paired post-death])
        if write and mm.pair_cache is not None:
            fp = pair_path(pdir, tuple(combo), task["seed"], mm.twin)
            tmp = fp.with_name(fp.stem + f".{os.getpid()}.tmp.npz")
            np.savez_compressed(tmp, **mm.pair_cache)
            os.replace(tmp, fp)  # atomic: a reader never sees a torn file
        s.update({"tier": task["tier"], "sc": task["sc"], "seed": task["seed"], "raas": task["raas"], "combo": tuple(combo)})
        if not task["raas"]:
            s["twin_out"] = {int(k): v for k, v in mm.twin_out.items()}
        if task["sc"] == "SC_CENTRAL" and tuple(combo) == SQ and task["raas"]:
            s["a_b"] = mm.a_b.tolist()
            s["a_ipw"] = mm.a_ipw.tolist()
        out.append(s)
    return out


def _chunks(lst: list[Any], n: int) -> list[list[Any]]:
    return [lst[i:i + n] for i in range(0, len(lst), n)]


def task_key(t: dict[str, Any]) -> str:
    """Checkpoint key of a task (tier, scenario, seed, raas, combos, twins); float64 values written with repr (exact)."""
    return json.dumps([t["tier"], t["sc"], int(t["seed"]), bool(t["raas"]), [[repr(float(v)) for v in c] for c in t["combos"]],
                       [[repr(float(v)) for v in c] for c in t.get("twins", [])], t.get("vname", ""),
                       sorted([[repr(float(v)) for v in c], repr(float(r))] for c, r in t.get("res", {}).items())])


class Checkpoint:
    """Append-only pickle log of completed task results under a /tmp directory, so a crash loses no completed run.

    A resumed sweep serves a task whose key is in the log from the log (the runs were executed by the earlier process and are
    counted once); meta.json carries the benchmark and the wall time of earlier processes for the B.10 runtime guards."""

    def __init__(self, directory: Path | None, resume: bool, spec_sha: str) -> None:
        self.dir = directory
        self.cache: dict[str, list[dict[str, Any]]] = {}
        self.meta: dict[str, Any] = {"spec_sha256": spec_sha, "wall_before": 0.0, "bench_per_run": None}
        if directory is None:
            return
        directory.mkdir(parents=True, exist_ok=True)
        log = directory / "runs.pkl"
        meta = directory / "meta.json"
        if resume and meta.exists():
            m = json.loads(meta.read_text())
            if m.get("spec_sha256") != spec_sha:
                raise RuntimeError(f"checkpoint {directory} was written for another spec; use a new --checkpoint-dir")
            self.meta.update(m)
            if log.exists():
                import pickle
                with log.open("rb") as f:
                    while True:
                        try:
                            k, v = pickle.load(f)
                        except EOFError:
                            break
                        except Exception:  # noqa: BLE001 - a torn last record (crash during write) is dropped
                            break
                        self.cache[k] = v
        elif not resume:
            for p_ in (log, meta):
                if p_.exists():
                    p_.unlink()
        self._f = log.open("ab")
        self.save_meta()

    def save_meta(self) -> None:
        if self.dir is not None:
            (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1))

    def put(self, key: str, val: list[dict[str, Any]]) -> None:
        if self.dir is None:
            return
        import pickle
        pickle.dump((key, val), self._f, protocol=pickle.HIGHEST_PROTOCOL)
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self) -> None:
        if self.dir is not None:
            self._f.close()


class Sweep:
    def __init__(self, workers: int, ckpt: Checkpoint | None = None) -> None:
        self.workers = workers
        self.res: dict[tuple[str, bool, Combo, int], dict[str, Any]] = {}
        self.calib: dict[tuple[str, bool, int], dict[str, Any]] = {}
        self.n_runs = 0
        self.n_cached = 0  # runs served from the checkpoint (executed by an earlier process)
        self.by_tier: dict[str, int] = {}
        self.ckpt = ckpt or Checkpoint(None, False, "")
        self.pool = mp.get_context("fork").Pool(workers, initializer=_init_worker)
        self.t_exec = 0.0  # wall time spent executing (not cached) tasks in this process
        self.n_exec = 0
        self.res_rm: dict[float, float] = {}  # [F10] Rm -> Res (USD); set after Tier A0 (Res = 2*Ohat(M04))
        self.pair_dir: str | None = None  # [G12] SC_CENTRAL pair caches (written by workers, deleted after the sweep)

    def run(self, tasks: list[dict[str, Any]], keep: bool = True, tier_count: str | None = None) -> list[dict[str, Any]]:
        tasks = sorted(tasks, key=lambda t: -len(t["combos"]))
        for t in tasks:  # [F10] launch reserve of every Rm > 0 combo (M16) travels with its task
            rmc = [tuple(c) for c in t["combos"] if c[10] > 0.0]
            if rmc:
                if any(c[10] not in self.res_rm for c in rmc):
                    raise RuntimeError("Rm > 0 combo scheduled before Res(Rm) was computed")
                t["res"] = {c: self.res_rm[c[10]] for c in rmc}
        out: list[dict[str, Any]] = []
        todo, done = [], []
        for t in tasks:
            if self.pair_dir is not None:
                t["pair_dir"] = self.pair_dir  # [G12] not part of the task key
            k = task_key(t)
            if k in self.ckpt.cache:
                done.append(self.ckpt.cache[k])
            else:
                todo.append(t)
        t0 = time.time()

        def take(lst: list[dict[str, Any]], cached: bool) -> None:
            for s in lst:
                self.n_runs += 1
                self.n_cached += int(cached)
                tier = tier_count or s["tier"]
                self.by_tier[tier] = self.by_tier.get(tier, 0) + 1
                if keep:
                    key = (s["sc"], s["raas"], s["combo"], s["seed"])
                    if key in self.res:
                        raise RuntimeError(f"duplicate run {key}")
                    self.res[key] = s
                    self.calib.setdefault((s["sc"], s["raas"], s["seed"]), s["calib"])
                out.append(s)

        for lst in done:
            take(lst, True)
        n0 = len(out)
        for t, lst in zip(todo, self.pool.imap(_run_task, todo)):
            self.ckpt.put(task_key(t), lst)
            take(lst, False)
        if todo:
            self.t_exec += time.time() - t0
            self.n_exec += len(out) - n0
        return out

    def close(self) -> None:
        self.pool.close()
        self.pool.join()
        self.ckpt.close()


def make_tasks(tier: str, sc: str, seeds: list[int], combos: list[Combo], raas: bool = True, chunk: int = 27,
               track: dict[tuple[Combo, int], dict[int, int]] | None = None,
               twins: list[Combo] | None = None) -> list[dict[str, Any]]:
    groups: dict[float, list[Combo]] = {}
    for c in combos:
        groups.setdefault(c[1] if sc == "SC_AVOID" else 0.0, []).append(c)
    tasks = []
    for seed in seeds:
        for grp in groups.values():
            for ch in _chunks(grp, chunk):
                t: dict[str, Any] = {"tier": tier, "sc": sc, "seed": seed, "raas": raas, "combos": ch}
                if twins:
                    t["twins"] = [c for c in ch if c in twins]
                if track is not None:
                    t["track"] = {c: track.get((c, seed), {}) for c in ch}
                tasks.append(t)
    return tasks


# ---------------------------------------------------------------------------------------------------
def bootstrap_ci(d: np.ndarray) -> tuple[float, float, float]:
    """Paired bootstrap of the median of d: B = 2000, numpy.random.default_rng(7) fresh per comparison, 5th/95th percentiles."""
    d = np.asarray(d, dtype=np.float64)
    if len(d) == 0 or np.any(np.isnan(d)):
        return (math.nan, math.nan, math.nan)
    rng = np.random.default_rng(7)
    idx = rng.integers(0, len(d), size=(2000, len(d)))
    stats = np.median(d[idx], axis=1)
    lo, hi = np.percentile(stats, [5, 95])
    return float(np.median(d)), float(lo), float(hi)


def base_of(c: Combo) -> Combo:
    """The member (tau = 0, k = 1 restored for a twin is NOT done here): tau set to 0 and [H01] s mapped to the RV9 key."""
    return s_zero(c)


def cfg_id(c: Combo) -> str:
    """Configuration id without tau, e.g. F30_I1_cf4_sc1_k1 (B.3)."""
    return (f"F{c[2]:g}_I{int(c[3])}_cf{c[4]:g}_sc{int(c[9])}_k{int(c[11])}" + (f"_rm{int(c[10])}" if c[10] else "")  # [F10]
            + ("_rg1" if c[12] else "") + (("_M" if c[13] else "_F") if (c[12] and (c[14] != 0.0 or c[13])) else ""))  # [G06, H01]


def pid_of(c: Combo, twin: bool = False) -> str:
    """V0_tau{tau}_F{F}_I{I}_cf{c_f}_sc{sco}_k{k}_L0_cap2_sb0_rm0, tau written as format(tau, '.6g') (B.3); twins + '_twin'."""
    s = (f"V{c[0]:g}_tau{format(float(c[1]), '.6g')}_F{c[2]:g}_I{int(c[3])}_cf{c[4]:g}_sc{int(c[9])}_k{int(c[11])}"
         f"_L{int(c[5])}_cap{c[6]:g}_sb{int(c[7])}_rm{int(c[10])}_rg{int(c[12])}"  # [G06]
         + (f"_moe{int(c[13])}_s{repr(float(c[14]))}" if (c[13], c[14]) != (0.0, 0.0) else ""))  # [H01]
    return s + ("_twin" if twin else "")


def fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, (float, np.floating)) and math.isnan(float(x)):
        return "undefined"
    if isinstance(x, (float, np.floating)) and math.isinf(float(x)):
        return "inf"
    return f"{float(x):.{nd}f}"


def with_tau(y: Combo, tau: float) -> Combo:
    return y[:1] + (float(tau),) + y[2:]  # type: ignore[return-value]


def with_k(y: Combo, k: float) -> Combo:
    return y[:11] + (float(k),) + y[12:]  # type: ignore[return-value]


def shrev(s: dict[str, Any], tau: float) -> float:
    """iter_005 shadow revenue tau*S1 - (tau^2/0.05)*S2 (S1 = sh_S0, S2 = sh_S1) [C03, E04]."""
    return tau * s["sh_S0"] - tau * tau * s["sh_S1"] / 0.05


W_BASE = (0.40, 0.20, 0.20, 0.20)


def weights_o2(w2: float) -> tuple[float, float, float, float]:
    scale = (1.0 - w2) / 0.80
    return (0.40 * scale, w2, 0.20 * scale, 0.20 * scale)


def safe_num(x: float) -> float:
    """JSON-safe value: +inf (FA with no outlay) -> 1e9; undefined (nan) -> -1 (documented sentinels)."""
    x = float(x)
    if math.isinf(x):
        return 1e9 if x > 0 else -1e9
    if math.isnan(x):
        return -1.0
    return x


def pareto_idx(pts: np.ndarray) -> list[int]:
    keep = []
    for i in range(len(pts)):
        dom = np.all(pts <= pts[i], axis=1) & np.any(pts < pts[i], axis=1)
        if not dom.any():
            keep.append(i)
    return keep


def q_fa(v: Any, q: float) -> float:
    """numpy.quantile(method='linear') with +inf replaced by the sentinel 1e9 [D29, E04]."""
    a = np.asarray(v, dtype=np.float64)
    a = np.where(np.isinf(a), 1e9, a)
    return float(np.quantile(a, q, method="linear"))


# ---------------------------------------------------------------------------------------------------
# B.6 earmark sizing: closed-form shadow start and the deterministic realized-FA bisection point rule [E04]
TAU_MAX = 0.05
SH_GRID = [1e-6 * (0.05 / 1e-6) ** (i / 2000.0) for i in range(2001)]


def shfa(tau: float, S1: np.ndarray, S2: np.ndarray, FO: np.ndarray) -> np.ndarray:
    """ShFA_s(tau') = (tau'*S1_s - (tau'^2/0.05)*S2_s)/FundOut_s (+inf if FundOut_s <= 1e-9) (B.6)."""
    num = tau * S1 - (tau * tau / 0.05) * S2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(FO > 1e-9, num / np.where(FO > 1e-9, FO, 1.0), math.inf)


def tau_shadow_start(S1: np.ndarray, S2: np.ndarray, FO: np.ndarray) -> tuple[float, int]:
    """B.6 shadow start: first grid point tau'_i with p25 ShFA >= 1, then linear bisection on (tau'_{i-1} or 0, tau'_i] to width
    <= 1e-9, upper end; 0.05 if no grid point qualifies. Returns (tau_sh, i) with i = -1 when none qualifies."""
    def ok(t: float) -> bool:
        return q_fa(shfa(t, S1, S2, FO), 0.25) >= 1.0

    for i, t in enumerate(SH_GRID):
        if ok(t):
            lo, hi = (SH_GRID[i - 1] if i > 0 else 0.0), t
            while hi - lo > 1e-9:
                mid = 0.5 * (lo + hi)
                if ok(mid):
                    hi = mid
                else:
                    lo = mid
            return hi, i
    return TAU_MAX, -1


# [F05] C.6 interior bisection: target P* = 1.25, acceptance band [1.15, 1.40], warm starts W(y), at most 8 evaluations
P_TARGET = 1.25
AB_LO, AB_HI = 1.15, 1.40
W_START: dict[str, float] = {
    "M02": 0.00898708, "M03": 0.00967202, "M04": 0.00992907, "M05": 0.0110822, "M06": 0.0128162, "M07": 0.0135063,
    "M08": 0.0146535, "M09": 0.00839201, "M10": 0.0083258, "M11": 0.009054, "M12": 0.00946807, "M13": 0.0101251,
    "M14": 0.011707, "M15": 0.0137184,
}


def bisect_state(trace: list[tuple[float, float]]) -> tuple[float, float, float | None, float | None]:
    """(a, Pa, b, Pb) after the C.6 update rule over the trace in order: P < 1.15 -> a; P > 1.40 -> b (a = 0, P(0) = 0 at start)."""
    a, pa, b, pb = 0.0, 0.0, None, None
    for tau, P in trace:
        if P < AB_LO:
            a, pa = tau, P
        elif P > AB_HI:
            b, pb = tau, P
    return a, pa, b, pb


def bisect_fallback(trace: list[tuple[float, float]]) -> tuple[float, str]:
    """C.6 fallback: the evaluated tau with P in [1.0, 1.5] minimizing |P - 1.25| (ties -> lower tau) [K3-NOT-INTERIOR], else the
    evaluated tau minimizing |P - 1.25| [K3-OUT-OF-BAND]."""
    inb = [(abs(P - P_TARGET), t) for t, P in trace if 1.0 <= P <= 1.5]
    if inb:
        return min(inb)[1], "[K3-NOT-INTERIOR]"
    return min((abs(P - P_TARGET), t) for t, P in trace)[1], "[K3-OUT-OF-BAND]"


def bisect_next(trace: list[tuple[float, float]], tau_start: float, max_eval: int = 8) -> tuple[str, float, str]:
    """C.6 point rule. Returns ('eval', tau_next, '') or ('stop', tau_star, flags); flags '[IN-BAND]' for an accepted point, else
    the stop reason ([TAU-CAP], [FA-JUMP], [MAX-EVAL]) followed by the fallback flag ([K3-NOT-INTERIOR] or [K3-OUT-OF-BAND])."""
    if not trace:
        return ("eval", float(tau_start), "")
    for t_, P_ in trace:
        if AB_LO <= P_ <= AB_HI:
            return ("stop", t_, "[IN-BAND]")

    def fb(reason: str) -> tuple[str, float, str]:
        t_, f_ = bisect_fallback(trace)
        return ("stop", t_, f"{reason} {f_}")

    if len(trace) >= max_eval:
        return fb("[MAX-EVAL]")
    a, pa, b, pb = bisect_state(trace)
    tau_i, p_i = trace[-1]
    if b is None:
        if tau_i == TAU_MAX:
            return fb("[TAU-CAP]")
        nxt = min(TAU_MAX, tau_i * P_TARGET / p_i) if p_i > 0.0 else min(TAU_MAX, 4.0 * tau_i)
    elif a == 0.0:
        nxt = b * P_TARGET / pb
    else:
        if b / a <= 1.01:
            return fb("[FA-JUMP]")
        nxt = math.exp(math.log(a) + (P_TARGET - pa) / (pb - pa) * (math.log(b) - math.log(a)))
        nxt = min(max(nxt, a * (b / a) ** 0.2), a * (b / a) ** 0.8)
    if any(abs(nxt - t_) <= 1e-12 * max(abs(t_), 1e-300) for t_, _ in trace):
        return fb("[FA-JUMP]")
    return ("eval", float(nxt), "")


def n_runs_formula(nA: int, nAll: int, n6: int, n7: int, n_r0: int, n_rp7: int, n_i1: int, n_cfp: int, sum_eval: int,
                   n_twin_i1: int, n_twin_i0: int, nF: int, n_b16: int, n_rg1: int = 0, n_rg1_i1: int = 0, n_v: int = 6) -> int:
    """C.12 exact count for general seed-set sizes (nA = |101..116|, nAll = |101..164|): 16|R6| + 48|R6_0| + 64*sum n_eval + 64 [B16]
    + 288|R7| + 48|R7_I1| + 32|R7+| + 16|R7_cf+| + 16(|R7_cf+| + 1) + 16|R7| + 224 + 16 + 6 [F15]; with |R6| = 15, |R7| = 16,
    |R7_I1| = 8, |R7_cf+| = 13 it is 6230 + 48|R6_0| + 32|R7+| + 64*sum n_eval."""
    return (nA * n6 + (nAll - nA) * n_r0 + nAll * sum_eval + nAll * n_b16 + 18 * nA * n7 + 3 * nA * n_i1 + 2 * nA * n_rp7
            + nA * n_cfp + nA * (n_cfp + 1) + nA * n7 + nA * (5 * n_twin_i1 + 4 * n_twin_i0) + 2 * nF + n_v
            + 3 * nA * n_rg1 + 2 * nA * n_rg1_i1)  # [G11] + 48|RG1| + 32|RG1_I1| (Tier G) and 9 Tier V runs


def n_runs_formula9(nA: int, nAll: int, n6: int, n7: int, n_r0: int, n_rp7: int, n_i1: int, n_cfp: int, sum_eval: int,
                    n_twin_i1: int, n_twin_i0: int, nF: int, n_b16: int, n_rg1: int, n_rg1_i1: int, n_v: int,
                    n_p_i1: int, n_p_i0: int, sum_ns_i1: int, sum_ns_i0: int, n_q: int, k_i1: int, k_i0: int) -> int:
    """[H15] E.13 exact count: the iter_008 formula (R9b, R9c sets) + 16(|R9_0| - 1) [A0c] + 7*16*|P_I1| + 16*|P_I0| [P]
    + 192*sum_{RV9_I1} n_s + 64*sum_{RV9_I0} n_s [S] + 16|Q9| [Q] + 16*(7*k_I1 + k_I0) [K]; V has 13 runs."""
    return (n_runs_formula(nA, nAll, n6, n7, n_r0, n_rp7, n_i1, n_cfp, sum_eval, n_twin_i1, n_twin_i0, nF, n_b16, n_rg1, n_rg1_i1,
                           n_v)
            + nA * (n_r0 - 1) + nA * (7 * n_p_i1 + n_p_i0) + nA * (12 * sum_ns_i1 + 4 * sum_ns_i0) + nA * n_q
            + nA * (7 * k_i1 + k_i0))


assert n_runs_formula9(16, 64, 13, 14, 1, 13, 7, 11, 12, 2, 1, 8, 1, 7, 5, 13, 6, 3, 12, 4, 16, 2, 1) == 10989  # E.13 bound
assert n_runs_formula9(16, 64, 13, 14, 1, 13, 7, 11, 12, 2, 1, 8, 1, 7, 5, 13, 6, 3, 6, 2, 16, 0, 0) == 9469  # E.13 expected
assert n_runs_formula(16, 64, 15, 16, 1, 15, 8, 13, 14 * 2, 2, 1, 8, 1, 7, 5, 9) == 9049  # iter_008 D.10 upper bound
assert n_runs_formula(16, 64, 15, 16, 1, 15, 8, 13, 14, 2, 1, 8, 1, 7, 5, 9) == 8153  # D.10 expected
assert n_runs_formula(16, 64, 15, 16, 0, 0, 8, 13, 0, 2, 1, 8, 1, 7, 5, 9) == 6729  # the D.10 constant


class Analysis:
    """Leader statistics over a finished set of runs (B.7)."""

    def __init__(self, sw: Sweep) -> None:
        self.sw = sw
        self.res = sw.res
        self.reuse = dict(REUSE_I0)  # a reuse rule whose Tier V run differs is removed [D02]

    def _sc(self, sc: str, c: Combo) -> str:
        # Reuse rules: I_idx = 0 members in SC_IDX_SUSPEND / SC_PAD30 = SC_CENTRAL, SC_IDX_SUSPEND_CUT = SC_MCD_CUT.
        return self.reuse[sc] if (sc in self.reuse and c[3] == 0.0) else sc

    def key(self, sc: str, c: Combo) -> tuple[str, Combo]:
        """[G06] RG-REUSE: an RG1 result outside ACT is the rg = 0 twin's; RG1_I0 in SC_IDX_SUSPEND is the twin's SC_CENTRAL
        result and in SC_IDX_SUSPEND_CUT its own SC_MCD_CUT result; then the iter_007 I_idx = 0 reuse rules."""
        c = tuple(c)
        if c[12] == 1.0:  # [I09] RG-REUSE10: outside ACT10 an rg = 1 result is base(x)'s
            if sc not in ACT10:
                c = twin_rg0(c)
            elif c[3] == 0.0 and sc in ("SC_IDX_SUSPEND", "SC_IDX_SUSPEND36"):
                return "SC_CENTRAL", twin_rg0(c)
            elif c[3] == 0.0 and sc == "SC_IDX_SUSPEND_CUT":
                return "SC_MCD_CUT", c
            elif c[3] == 0.0 and sc in I0_SUSP_REUSE:
                return I0_SUSP_REUSE[sc], c
            else:
                return sc, c
        if c[3] == 0.0 and sc in I0_SUSP_REUSE:  # [H01] (c) I_idx = 0: suspension option = same cut without suspension
            return I0_SUSP_REUSE[sc], c
        return self._sc(sc, c), c

    def r(self, sc: str, c: Combo, s: int, raas: bool = True) -> dict[str, Any]:
        sc_, c_ = self.key(sc, c)
        return self.res[(sc_, raas, c_, s)]

    def has(self, sc: str, c: Combo, s: int, raas: bool = True) -> bool:
        sc_, c_ = self.key(sc, c)
        return (sc_, raas, c_, s) in self.res

    def cal_status(self, sc: str, s: int) -> dict[str, Any] | None:
        sc_c = "SC_CENTRAL" if sc in CAL_FROM_CENTRAL else sc
        st = self.sw.calib.get((sc_c, True, s))
        if st is None and sc in REUSE_I0:
            st = self.sw.calib.get((REUSE_I0[sc], True, s))
        return st

    def calibrated(self, sc: str, seeds: list[int]) -> tuple[list[int], list[int], bool]:
        cal = [s for s in seeds if (self.cal_status(sc, s) or {}).get("calibrated", False)]
        unc = [s for s in seeds if s not in cal]
        untrusted = len(cal) < 0.5 * len(seeds)
        return (list(seeds) if untrusted else cal), unc, untrusted

    def J(self, sc: str, c: Combo, s: int, w: tuple[float, float, float, float] = W_BASE, ref_sc: str | None = None,
          o2key: str = "O2", o4key: str = "O4") -> float:
        x = self.r(sc, c, s)
        q = self.r(ref_sc or sc, SQ, s)
        # [G01] D.3: J = 0.40*O1/O1_SQ + 0.20*O2/max(O2_SQ, 1.0) + 0.20*O3/max(O3_SQ, 0.01) + 0.20*O4/max(O4_SQ, 1e-6)
        return (w[0] * x["O1"] / q["O1"] + w[1] * x[o2key] / max(q[o2key], 1.0)
                + w[2] * x["O3"] / max(q["O3"], 0.01) + w[3] * x[o4key] / max(q[o4key], 1e-6))

    def Js(self, sc: str, c: Combo, seeds: list[int], **kw: Any) -> np.ndarray:
        return np.array([self.J(sc, c, s, **kw) for s in seeds])

    @staticmethod
    def o2p(x: dict[str, Any], pu: float, pr: float) -> float:
        """[G05] O2(p_u, p_r) = O2_pub + (p_u/45.24)*O2_shadow + (p_r/23.18)*O2_repl (exact: no path depends on the prices)."""
        return x["O2_pub"] + (pu / PU0) * x["O2_shadow"] + (pr / PR_REPL) * x["O2_repl"]

    def Jp(self, sc: str, c: Combo, s: int, pu: float, pr: float = PR_REPL, ref_sc: str | None = None) -> float:
        """[G05] J at (p_u, p_r) with O2_SQ taken at the same pair (O4 unchanged)."""
        x = self.r(sc, c, s)
        q = self.r(ref_sc or sc, SQ, s)
        return (0.40 * x["O1"] / q["O1"] + 0.20 * self.o2p(x, pu, pr) / max(self.o2p(q, pu, pr), 1.0)
                + 0.20 * x["O3"] / max(q["O3"], 0.01) + 0.20 * x["O4"] / max(q["O4"], 1e-6))

    def J007(self, sc: str, c: Combo, s: int, ref_sc: str | None = None) -> float:
        """[G01] the iter_007 objective J_007 (O2_007 difference over 50, O4_007), reported beside J and deciding nothing."""
        x = self.r(sc, c, s)
        q = self.r(ref_sc or sc, SQ, s)
        return (0.40 * x["O1"] / q["O1"] + 0.20 * (x["O2_007"] - q["O2_007"]) / 50.0
                + 0.20 * x["O3"] / max(q["O3"], 0.01) + 0.20 * x["O4_007"] / max(q["O4_007"], 1e-6))

    def vals(self, sc: str, c: Combo, seeds: list[int], key: str) -> np.ndarray:
        return np.array([float(self.r(sc, c, s)[key]) for s in seeds])

    def med(self, sc: str, c: Combo, seeds: list[int], key: str) -> float:
        v = self.vals(sc, c, seeds, key)
        return float(np.nanmedian(v)) if len(v) and not np.all(np.isnan(v)) else math.nan


def git_ref() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# Tier V comparator [D02]: run labels and the arrays stored only for the SC_CENTRAL SQ runs are not metrics
REUSE_CMP_EXCLUDE = ("tier", "sc", "a_b", "a_ipw", "pd8_paired", "pd8_nopair", "pd8_months", "cache_written")  # [G03, H12] labels
PAD_DIAG_KEYS = ("pad_share", "pad_det", "pad_excess_gross_phm", "pad_excess_net_phm", "pad_net_sup_share")
RUN_BOUND = 7603  # [I15] F.12 upper bound (3379 + 64*(3 + 3) + 320*12)
RUN_CONST = 3379  # [I15] fixed tiers
GUARD_MIN = 75.0  # [I15] benchmark and runtime guard (minutes)
ACT10_P = tuple(sc for sc in ACT10 if sc not in ("SC_MCD_CUT", "SC_MCD_CUT20", "SC_IDX_SUSPEND_CUT", "SC_IDX_SUSPEND",
                                                 "SC_MCD_CUT_SIG20"))  # [I15] Tier P scenarios (15)
assert len(ACT10_P) == 15


def n_runs_formula10(n_eval6: int, n_eval7: int, sum_ns: int) -> int:
    """[I15] F.12: n_runs = 3379 + 64*(n_eval(T06) + n_eval(T07)) + 320*sum_{RV10} n_s."""
    return RUN_CONST + 64 * (n_eval6 + n_eval7) + 320 * sum_ns


def tau_shadow10(S1: np.ndarray, S2: np.ndarray, FO: np.ndarray) -> float:
    """[I08] smallest tau in [0, LEVY_CAP] with p25 ShFA >= 1.25 (bisection to width 1e-12, upper end); LEVY_CAP if none."""
    def ok(t: float) -> bool:
        return q_fa(shfa(t, S1, S2, FO), 0.25) >= P_TARGET

    if not ok(LEVY_CAP):
        return LEVY_CAP
    lo, hi = 0.0, LEVY_CAP
    while hi - lo > 1e-12:
        mid = 0.5 * (lo + hi)
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


def bisect_next10(trace: list[tuple[float, float]], tau_start: float, max_eval: int = 3) -> tuple[str, float, str]:
    """[I08] F.7 point rule: tau_1 = tau_sh; stop IN-BAND in [1.15, 1.40]; unbracketed -> min(LEVY_CAP, tau_k*1.25/P_k); bracketed
    (a = largest tau with P < 1.15, b = smallest tau with P > 1.40) -> interior_point(a, b); n_eval <= 3; [TAU-CAP]; C.6 fallback."""
    from engine.solvers.bisection import interior_point
    if not trace:
        return ("eval", float(tau_start), "")
    for t_, P_ in trace:
        if AB_LO <= P_ <= AB_HI:
            return ("stop", t_, "[IN-BAND]")

    def fb(reason: str) -> tuple[str, float, str]:
        t_, f_ = bisect_fallback(trace)
        return ("stop", t_, f"{reason} {f_}")

    tau_k, p_k = trace[-1]
    if tau_k >= LEVY_CAP and p_k < AB_LO:
        return fb("[TAU-CAP]")
    if len(trace) >= max_eval:
        return fb("[MAX-EVAL]")
    lows = [t_ for t_, P_ in trace if P_ < AB_LO]
    highs = [t_ for t_, P_ in trace if P_ > AB_HI]
    if lows and highs:
        nxt = float(interior_point(max(lows), min(highs)))
    else:
        nxt = min(LEVY_CAP, tau_k * P_TARGET / p_k) if p_k > 0.0 else LEVY_CAP
    if any(abs(nxt - t_) <= 1e-12 * max(abs(t_), 1e-300) for t_, _ in trace):
        return fb("[FA-JUMP]")
    return ("eval", float(nxt), "")


def fa_shadow(x: dict[str, Any], tau: float, s: float) -> float:
    """[I11] F.8 closed-form FA of an RV10 run at surcharge s from its logged monthly series (behaviour held fixed)."""
    fo = float(x["fund_out"])
    if fo <= 1e-9:
        return math.inf
    L = tau + s
    rf = 0.0
    reve = 0.0
    usum = 0.0
    rev, e_, s0, s1, rg, cb = (x["ser_rev"], x["ser_e"], x["ser_s0"], x["ser_s1"], x["ser_rg"], x["ser_cb"])
    for t in range(24, STEPS):
        if e_[t] > 0.0:
            re_t = tau * s0[t] - tau * L * s1[t] / 0.05
            rs_t = s * s0[t] - s * L * s1[t] / 0.05
        else:
            re_t, rs_t = rev[t], 0.0
        u_t = min(rf + rs_t + cb[t], rg[t])
        rf = rf + rs_t + cb[t] - u_t
        reve += re_t
        usum += u_t
    return (reve + usum) / fo
LEVER_IDX = (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14)  # [H01] combo index of each LEVER_KEYS entry (nocap at 8 is not a lever) [E02, G06]
assert len(LEVER_IDX) == len(LEVER_KEYS)
DIAG_KEYS = ("O2_alive", "O1_P23", "c24_deaths", "access", "acc", "gray_hour_share", "ip_hour_share", "sg_mean", "sg_late",
             "p_gray_mean", "p_gray_clip_hi_share", "formal_head_late", "formal_wage_late", "outside_wage_late", "pool_late",
             "seps_per_month", "ents_per_month", "ch7_formal_sep_annual", "price_med", "markup_med", "g_med", "c_care_clip",
             "wh_pos_share", "pad_det", "pad_excess_gross_phm", "pad_excess_net_phm", "pooled_share",
             "pooled_saving_rate", "neighbour_rate", "split_rate", "coalitions_per_month", "rev_phm", "medrec_phm",
             "g_backstop_phm", "idle_fund_phm", "dw_phm", "exits_dom", "gifts", "pen_months_mean", "ch1_liquid12",
             "ch1_topdecile_rev_share", "ch1_lag_months", "ch3_vendor_margin", "waived_phm", "conv_step",
             "O1_alive", "fip_phm", "fampay_phm", "fip_share_ip", "fip_share_mcd", "access_ex_fip", "access_sd0", "access_sd1",
             "pr_min", "rationed_phm", "rationed_ip_share", "unpaid_sup_phm", "unpaid_credit_phm", "msp_max", "ext_phm",
             "uf_mean", "relE_mean", "a_min", "a_med", "a_max", "chat_min", "chat_med", "chat_max",
             # iter_005 / iter_006
             "O2_chat", "O2_noext", "O4_unw", "O2_cf", "extpub_phm", "access_auth", "auth_drift", "credit_phm", "cr_mean_1kz",
             "cr_gt8_share", "cpay_max", "access_ztop", "O4_death",
             # iter_007 [F01, F02, F07, F09]
             "O2_pub", "O2_shadow", "O2_006", "O4_006", "UNphm", "SU_phm", "O2_pd7", "O4_death7", "cr_atcap_share",
             "pi_R_pm", "pi_cash_pm", "pd_fallback", "pd_carry")
THETAS = (0.85, 0.875, 0.90, 0.925)


@dataclass(frozen=True)
class Plan:
    """Seed sets and members of one execution. FULL = B.10; SMOKE = a small structural test (never written to runs/)."""
    seeds_a: tuple[int, ...]
    seeds_all: tuple[int, ...]
    members: tuple[Combo, ...]
    max_eval: int
    f_seeds: tuple[int, ...]
    smoke: bool


FULL_PLAN = Plan(tuple(SEEDS_A), tuple(SEEDS_ALL), tuple(R10), 3, tuple(SEEDS_A[:8]), False)  # [I08, I09] R10, n_eval <= 3
SMOKE_PLAN = Plan((101, 102), (101, 102, 117, 118), tuple(R10), 2, (101,), True)


IMPL_NOTES = [
    "[IMPL] [I01] under a cut r_mcd_t = rb_t + max(0, r_idx_q - rbu_t) with r_idx_q from an uncut index chain; when no cut is "
    "active the iter_009 expression is kept, so rg = 0 runs outside the cut options equal iter_009 bitwise (checked in "
    "tests/test_sim_iter_010.py against sim_iter_009.py).",
    "[IMPL] [I02, I03] CB_t is booked into the payer's medbase and into the ring-fenced balance; U_t = min(RF + RevS + CB, RG_t); "
    "TR_pay = (fund-paid cut backfill - the clawback's cut share)/(cut hours x rate cut), 0 where no cut occurs.",
    "[IMPL] [I08] T02 and T03 are evaluated once at their iter_009 tau* on all 64 seeds; T06 and T07 start from the closed-form "
    "shadow tau_sh (16 Tier A0 runs, P* = 1.25) and follow bisect_next10 (interior_point midpoints, at most 3 evaluations).",
    "[IMPL] [I11] Tier S: evaluation 1 at s_max = LEVY_CAP - tau*; the shadow Qsh(s) replays the logged monthly levy base, "
    "RG, CB and Out series on a 1e-5 grid and reproduces the realized Q(s_max) ([CODE fund and earmark]); evaluation 2 at "
    "interior_point(s_lo, s_hi) when it differs from s_max.",
    "[IMPL] [I13] CLAIM-12 replacement-price sensitivity uses the exact affine form of J_ref(PANDEMIC) - J_ref(CENTRAL) in p_r "
    "(numerator a + b*p_r over a positive SQ normaliser) on the grid 0..23.18 step 0.01, checked against the direct J at 23.18.",
    "[IMPL] [I15] the smoke plan (--smoke) uses seeds 101, 102 (A) and 101, 102, 117, 118 (B), all 11 members and at most 2 "
    "evaluations; it writes only under /tmp and is a structural test, not a result.",
    "[IMPL] [G19] [F01] UN_h,t = max(0, An_h,t - MH_h,t) on An_h,t = min(H_h,t, 200), before M_auth (the authorization "
    "multiplier is not applied to the unmet-need base); MH = AGM + AGP + IP + FIP + GRAY + INF + H_sub (phantom billed hours "
    "excluded). SU = sum over C24 alive need-months of p_u,t*UN_h,t, p_u,t = 45.24*(1 + d_r)^floor(t/12).",
    "[IMPL] [G01] J = 0.40*O1/O1_SQ + 0.20*O2/max(O2_SQ, 1.0) + 0.20*O3/max(O3_SQ, 0.01) + 0.20*O4/max(O4_SQ, 1e-6) with the "
    "same-seed SQ run of the scenario (J) or of SC_CENTRAL (J_ref); J_007 keeps the iter_007 formula on O2_007 and O4_007.",
    "[IMPL] [G02] RHw_h,t = INF + GRAY + AGP + phi*FIP is stored per slot and month t = 23..143 (AGP = the agency private hours "
    "delivered to h, hum_ag, the hours-conservation term); B_h = RHw_h,23 when n_h,23 > 0 and the household entered before "
    "month 23, else 0; XR = max(0, RHw - B_h) on need-months; RC = sum over alive C24 member-months t = 24..143 of 23.18*XR.",
    "[IMPL] [G03, G12] every SC_CENTRAL run of Tiers A0, B, B16 and T at seeds 101..116 writes its pair cache (status, the month's "
    "pub/sh/rc charges and AE per C24 slot and t = 24..143, the C24 identity key, its O2 components) as an npz file named by "
    "the rg = 0 lever vector, the seed and the twin flag, under <checkpoint-dir>/pairs (written atomically, deleted after the "
    "sweep). Non-accepted bisection evaluations and A0 runs of bisected members also write caches (never read). A pairable "
    "run reads its pair's file after its own accounting; P1/P2 months take the cache values, P3 months the run's own (F) "
    "vector. Deaths with a pool below 5 keep the iter_006 total ([PD-FALLBACK-006], expected never).",
    "[IMPL] [G04] gp_t is computed in step (1) right after r_mcd_t; when gp_t = 0 every added term is skipped (not added as 0.0), "
    "so rg = 0 runs keep the iter_007 arithmetic bitwise (checked in tests/test_sim_iter_008.py against sim_iter_007.py). The "
    "shadow index r_sh_q uses the same core and median reported overhead as the index in that quarter, also while suspended.",
    "[IMPL] [G06] RG-REUSE is a lookup rule in Analysis.key: RG1 results outside ACT are the twin's (same tau), RG1_I0 in "
    "SC_IDX_SUSPEND is the twin's SC_CENTRAL run and in SC_IDX_SUSPEND_CUT its own SC_MCD_CUT run; V7-V9 verify it bitwise.",
    "[IMPL] [F05, G08] the interior bisection is the pure function bisect_next(trace, W(y), 2); M16 and RG1 are not bisected.",
    "[IMPL] [F07] the 8.00 USD/h cap applies to cpay = c_f*(1 + k*z_h); the rate-gap payment is a separate item with its own cap "
    "0.30*rbu_t and is not scaled by k or z_h.",
    "[IMPL] [F10] Res = 2*Ohat(M04) from M04's calibrated Tier A0 seeds, passed to every M16 task.",
    "[IMPL] [E12] checkpoint: completed tasks are appended to <checkpoint-dir>/runs.pkl (default /tmp/sim_iter_008_ckpt); a resumed "
    "run (--resume) serves them from the log and counts them once; the guards use the wall time of all processes.",
    "[IMPL] [E09] calibration: statistics use the calibrated seeds of the scenario (all seeds if fewer than half are calibrated, the "
    "UNTRUSTED rule); NO_BACKSTOP and REPEAL take SC_CENTRAL's status; J_ref in a scenario without an SQ run uses the seeds "
    "calibrated in both SC_CENTRAL and that scenario (all 16 if none).",
    "[IMPL] [E12] the smoke plan (--smoke) uses 2 + 2 seeds, 9 members (SQ, M04, M05, M09, M15, M16, M17, M18, M23) and at most 2 "
    "bisection evaluations, writes only under /tmp and is labelled [SMOKE]; it is a structural test, not a result.",
]

# Implementer questions (spec ambiguities; the literal reading is implemented and reported in the results) [Agent 3]
IMPLEMENTER_QUESTIONS = [
    "[IMPLEMENTER QUESTION 1] D.3 break-even prices: the clause is evaluated exactly at each candidate q (J at (q, 23.18)); at a "
    "root the seed's difference is 0 up to rounding, so d_s(q) >= 0 is tested with a 1e-12 tolerance (reported only).",
    "[IMPLEMENTER QUESTION 2] D.3 baseline: 'the household that is C24 member h occupied the same slot in month 23' is read as "
    "the slot's month-23 household with entry month < 23 (h_entry); a household that entered at t = 23 has B_h = 0.",
    "[IMPLEMENTER QUESTION 3] D.4 CLAIM-12 decomposition: categories (i)-(iv) are computed over members' month charges; the O2 "
    "difference outside them (ExtPub, clawbacks) and censored months are reported as a residual and a censored term, so the "
    "parts sum to the O2 difference.",
    "[IMPLEMENTER QUESTION 4] [CODE iter_007 regression] compares the SQ and H1 aggregates printed in runs/iter_007/03_sim_results.json "
    "and each member's first-evaluation P(tau*) at their printed precision; the bitwise per-run comparison against "
    "pipelines/sim/sim_iter_007.py is a unit test (tests/test_sim_iter_008.py).",
    "[IMPLEMENTER QUESTION 5] 'no [CODE] invariant failed in any run of x' counts every executed run whose lever vector with tau set "
    "to 0 equals x, not the k twins; for an RG1 member its twin's count is added (D.8).",
    "[IMPLEMENTER QUESTION 6] '[INVALID-INVARIANTS] blocks every decision' is implemented as reporting the decision rule's outcome "
    "marked BLOCKED and CLAIM-47 FAIL.",
    "[IMPLEMENTER QUESTION 7] D.5 act_t for an I_idx = 0 RG1 member in a suspension without a cut is 1 but its gap is "
    "rbu_t - r_mcd_t = 0, so gp_t = 0.0 (no payment, no month counted as active).",
]

def _same(a: dict[str, Any], b: dict[str, Any], excl: tuple[str, ...] | set[str]) -> bool:
    ja = json.dumps({k: x for k, x in a.items() if k not in excl}, sort_keys=True, default=str)
    jb = json.dumps({k: x for k, x in b.items() if k not in excl}, sort_keys=True, default=str)
    return ja == jb


def claim_names() -> dict[str, str]:
    """CLAIM-NN -> name as written in invariants_to_assert, in spec order."""
    import re
    out: dict[str, str] = {}
    for inv in _SPEC["invariants_to_assert"]:
        m = re.match(r"^\[(CLAIM-\d+) ([^\]]+)\]", inv)
        if m:
            out[m.group(1)] = m.group(2)
    return out


CLAIM_NAMES = claim_names()
NA_CLAIMS = ("CLAIM-5", "CLAIM-6", "CLAIM-7", "CLAIM-13", "CLAIM-29", "CLAIM-30", "CLAIM-36", "CLAIM-39", "CLAIM-40", "CLAIM-41", "CLAIM-44", "CLAIM-45", "CLAIM-46")
assert all(c in CLAIM_NAMES for c in NA_CLAIMS) and "CLAIM-14" not in CLAIM_NAMES and len(CLAIM_NAMES) == 49  # [F12, F13, G10, H13]


def run_full(workers: int, out_path: Path = OUTPUT_PATH, plan: Plan = FULL_PLAN, ckpt_dir: Path | None = None,
             resume: bool = False, owner_budget_ok: bool = False) -> SimResultsContract | None:
    if str(REPO_ROOT / "contracts") not in sys.path:  # contracts/lineage.py imports its siblings as top-level modules
        sys.path.append(str(REPO_ROOT / "contracts"))
    from contracts.lineage import UNVERIFIED_CLAUSE_RE

    t_start = time.time()
    out_path = Path(out_path).resolve()
    runs_dir = (DOMAIN_ROOT / "runs").resolve()
    if plan.smoke and runs_dir in out_path.parents:
        raise SystemExit("--smoke output must not be written under runs/ (use a /tmp path)")
    if not plan.smoke and runs_dir in out_path.parents and out_path != OUTPUT_PATH.resolve():
        raise SystemExit(f"a full run writes only {OUTPUT_PATH} under runs/")
    spec_sha = sha256_file(SPEC_PATH)
    ckpt = Checkpoint(ckpt_dir, resume, spec_sha + ("|smoke" if plan.smoke else "|full"))
    wall_prev = float(ckpt.meta.get("wall_total", 0.0))
    exec_wall_prev = float(ckpt.meta.get("exec_wall", 0.0))
    exec_n_prev = int(ckpt.meta.get("exec_n", 0))
    prior_errs = check_prior_sampling()
    sw = Sweep(workers, ckpt)
    # [G12] pair caches live under the checkpoint directory (or a /tmp directory without one); never committed, deleted after
    pair_dir = Path(ckpt_dir if ckpt_dir is not None else Path("/tmp") / f"sim_iter_010_pairs_{os.getpid()}") / "pairs"
    pair_dir.mkdir(parents=True, exist_ok=True)
    sw.pair_dir = str(pair_dir)
    peak_disk = [0]

    def dir_bytes(d: Path) -> int:
        return sum(f.stat().st_size for f in d.glob("*.npz")) if d.exists() else 0

    an = Analysis(sw)
    sA, sAll = list(plan.seeds_a), list(plan.seeds_all)
    sBx = [s for s in sAll if s not in sA]
    members: list[Combo] = list(plan.members)
    MI = {c: T_IDS[c] for c in members}  # [I09] R10 ids T01-T11
    R7m = [c for c in members if c[12] == 0.0]  # [I09] the rg = 0 configurations (R10c)
    RGm: list[Combo] = []  # [I09] no unfunded rg = 1 member in R10
    RVm = [c for c in members if c[14] == FUNDED]  # [I09] RV10 (funded variants, s = s* from Tier S)
    RVm_I1 = [c for c in RVm if c[3] == 1.0]
    assert all(twin_rg0(c) in R7m for c in RVm)
    s_star: dict[Combo, float] = {}  # [I11] accepted surcharge per RV10 member
    members6 = list(R7m)
    has16 = False  # [I09] M16 retired
    I1 = [c for c in R7m if c[3] == 1.0]
    CFP = [c for c in R7m if c[4] > 0.0]
    RGm_I1: list[Combo] = []
    assert SQ in members
    anomalies: list[str] = []
    code_fail: dict[str, list[tuple[int, str, str]]] = {}
    smoke_tag = "[SMOKE] " if plan.smoke else ""

    def cf_add(k: str, seed: int, what: str, sc: str) -> None:
        code_fail.setdefault(k, []).append((seed, what, sc))

    def elapsed() -> float:
        return wall_prev + (time.time() - t_start)

    def per_run_measured() -> float:
        n = exec_n_prev + sw.n_exec
        return (exec_wall_prev + sw.t_exec) / n if n else math.nan

    def save_meta() -> None:
        ckpt.meta.update({"wall_total": elapsed(), "exec_wall": exec_wall_prev + sw.t_exec, "exec_n": exec_n_prev + sw.n_exec})
        ckpt.save_meta()

    guard_log: list[str] = []

    n_ck_total = sum(len(v) for v in ckpt.cache.values())  # runs a resumed process serves from the checkpoint (no execution)

    def guard(stage: str) -> bool:
        save_meta()
        pr = per_run_measured()
        pending_cached = max(0, n_ck_total - sw.n_cached)  # still to be served from the checkpoint, not executed
        proj = elapsed() + max(0, RUN_BOUND - sw.n_runs - pending_cached) * pr
        msg = (f"[guard {stage}] executed {sw.n_runs} runs ({sw.n_cached} from checkpoint); elapsed {elapsed() / 60:.1f} min; "
               f"measured {pr:.3f} s/run; projected total {proj / 60:.1f} min (stop above {GUARD_MIN:.0f})")
        print(msg, flush=True)
        guard_log.append(f"{stage} {proj / 60:.1f}")
        peak_disk[0] = max(peak_disk[0], dir_bytes(pair_dir))
        if not plan.smoke and proj > GUARD_MIN * 60.0 and not owner_budget_ok:
            print(f"[STOP] F.12 runtime guard after {stage}: elapsed + ({RUN_BOUND:,} - executed) x measured = {proj / 60:.1f} min > "
                  f"{GUARD_MIN:.0f} min; "
                  "nothing written (completed runs are kept in the checkpoint).", flush=True)
            sw.close()
            return True
        return False

    def ex_of(tau_star: dict[Combo, float]) -> Any:
        # [H01] RV9 members run at tau*(base) and their accepted surcharge s*
        return lambda y: (with_s(with_tau(y, tau_star[y]), s_star[y]) if y[14] == FUNDED else with_tau(y, tau_star[y]))

    # =================================================================== Tier A0 (benchmark-first) [I15]
    # [I15] F.12: A0 = T01, T06, T07 at tau = 0 (seeds 101..116); the first 48 runs are the benchmark (all of A0)
    a0_c = [c for c in (SQ, T06, T07) if c in members]
    nb0 = sw.n_runs
    t_b = time.time()
    sw.run(make_tasks("A0", "SC_CENTRAL", sA, a0_c, chunk=3))
    n_bench = sw.n_runs - nb0
    if ckpt.meta.get("bench_per_run") is None or sw.n_exec >= n_bench > 0:
        ckpt.meta["bench_per_run"] = (time.time() - t_b) / max(n_bench, 1)
    t_bench = float(ckpt.meta["bench_per_run"])
    proj_bench = RUN_BOUND * t_bench * 1.15 / 60.0
    free_gb = shutil.disk_usage(pair_dir).free / 1e9
    bench_txt = (f"[RUN BUDGET benchmark] first {n_bench} Tier A0 runs (T01, T06, T07 at tau = 0, seeds {sA[0]}..{sA[-1]}) took "
                 f"{t_bench:.3f} s wall per run on {workers} workers (objective accounting and SQ pair-cache writes included); "
                 f"projected {RUN_BOUND:,} x t_bench x 1.15 = {proj_bench:.1f} min (stop above {GUARD_MIN:.0f} min); free disk in "
                 f"the checkpoint directory {free_gb:.1f} GB [I15].")
    print(bench_txt, flush=True)
    if owner_budget_ok:
        bench_txt += (" The benchmark projection exceeded 75 min in the first attempt (0.559 s/run, 81.4 min); the project owner "
                      "approved on 2026-12-20 running the full plan with no runs, seeds, scenarios or evaluations dropped and no "
                      "further budget pauses (--owner-approved-budget). The 7,603-run bound and the 12,000 cap still apply.")
    if not plan.smoke and proj_bench > GUARD_MIN and not owner_budget_ok:
        print(f"[STOP] F.12 benchmark projection exceeds {GUARD_MIN:.0f} min; nothing written.", flush=True)
        save_meta()
        sw.close()
        return None
    if guard("Tier A0"):
        return None

    # ---- [I08] de minimis and shadow start
    seedsA0, _, untA0 = an.calibrated("SC_CENTRAL", sA)
    tau_star: dict[Combo, float] = {}
    tau_sh: dict[Combo, float] = {}
    sh_idx: dict[Combo, int] = {}
    demin_val: dict[Combo, float] = {}
    sh_arrays: dict[Combo, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    R6_0: list[Combo] = []
    Rp: list[Combo] = []
    for y in a0_c:
        rr = [an.r("SC_CENTRAL", y, s) for s in sA]  # [I08] the shadow uses all 16 A0 runs
        S1 = np.array([x["sh_S0"] for x in rr])
        S2 = np.array([x["sh_S1"] for x in rr])
        FO = np.array([x["fund_out"] for x in rr])
        sh_arrays[y] = (S1, S2, FO)
        demin_val[y] = float(np.median(FO / (N_H * N_MONTHS_EVAL)))
        for s in sA:  # [CODE fund and earmark] closed form vs the run's shadow revenue at a test point (1e-9 relative)
            x = an.r("SC_CENTRAL", y, s)
            for tt in (0.001, 0.01, 0.05):
                cf_ = float(shfa(tt, np.array([x["sh_S0"]]), np.array([x["sh_S1"]]), np.array([x["fund_out"]]))[0])
                ref = shrev(x, tt) / x["fund_out"] if x["fund_out"] > 1e-9 else math.inf
                if not (cf_ == ref or abs(cf_ - ref) <= 1e-9 * max(1.0, abs(ref))):
                    cf_add("fund and earmark", s, f"{cfg_id(y)} ShFA closed form", "SC_CENTRAL")
        if demin_val[y] < 0.01:
            tau_star[y] = 0.0
            R6_0.append(y)
        else:
            tau_sh[y] = tau_shadow10(S1, S2, FO)
            Rp.append(y)
    if SQ not in R6_0:
        raise RuntimeError("SQ is not de minimis: SQ's Tier B seeds 117..164 and every J would be undefined")
    if any(y not in Rp for y in TAU_BISECT10 if y in members):
        raise RuntimeError("a bisected F35 member is de minimis (no fund outlay)")
    anchors = [y for y in (T02, T03) if y in members]
    for y in anchors:
        tau_sh[y] = W10[y]
    Rp = anchors + [y for y in Rp if y not in anchors]

    # =================================================================== Tier B [I08]: anchors n_eval = 1; T06, T07 bisected
    traces: dict[Combo, list[tuple[float, float]]] = {y: [] for y in Rp}
    tr_info: dict[Combo, list[dict[str, Any]]] = {y: [] for y in Rp}
    flags: dict[Combo, list[str]] = {y: [] for y in Rp}
    active = list(Rp)
    S_B: list[int] | None = None
    untB = False
    round_no = 0
    while active or round_no == 0:
        round_no += 1
        pts: dict[Combo, float] = {}
        for y in list(active):
            if y in anchors:
                st, tt, fl = (("eval", W10[y], "") if not traces[y] else ("stop", traces[y][0][0], "[IN-BAND]"
                              if AB_LO <= traces[y][0][1] <= AB_HI else "[ANCHOR-OUT-OF-BAND]"))
            else:
                st, tt, fl = bisect_next10(traces[y], tau_sh[y], plan.max_eval)
            if st == "stop":
                tau_star[y] = tt
                flags[y].extend(fl.split())
                active.remove(y)
            else:
                pts[y] = tt
        if not pts and round_no > 1:
            break
        tasks = []
        for s in sAll:
            cs = [with_tau(y, pts[y]) for y in Rp if y in pts]
            if round_no == 1 and s in sBx:
                cs += list(R6_0)
            if cs:
                tasks.append({"tier": "B", "sc": "SC_CENTRAL", "seed": s, "raas": True, "combos": cs})
        sw.run(tasks)
        if S_B is None:
            S_B, _, untB = an.calibrated("SC_CENTRAL", sAll)
        for y, tt in pts.items():
            fa = an.vals("SC_CENTRAL", with_tau(y, tt), S_B, "FA")
            P = q_fa(fa, 0.25)
            traces[y].append((tt, P))
            jj = np.array([an.J("SC_CENTRAL", with_tau(y, tt), s) for s in S_B])
            tr_info[y].append({"tau": tt, "P": P, "p10": q_fa(fa, 0.10), "med": q_fa(fa, 0.50), "J": float(np.median(jj))})
        if pts:
            print(f"[tier B round {round_no}] " + "; ".join(f"{cfg_id(y)} tau {format(t_, '.6g')} P {traces[y][-1][1]:.4f}"
                                                         for y, t_ in pts.items()), flush=True)
        if guard(f"bisection round {round_no}"):
            return None
    assert S_B is not None
    seeds64 = S_B
    ex = ex_of(tau_star)
    n_eval = {y: len(traces.get(y, [])) for y in members}
    sum_eval = sum(n_eval[y] for y in Rp if y not in anchors)
    # [CODE bisection] recompute the points from the logged (tau, P) pairs [I08]
    for y in Rp:
        tr = traces[y]
        if y in anchors:
            if len(tr) != 1 or tr[0][0] != W10[y]:
                cf_add("bisection", -1, f"{cfg_id(y)} anchor not evaluated once at W(y)", "SC_CENTRAL")
            continue
        for i in range(len(tr)):
            st, tt, _ = bisect_next10(tr[:i], tau_sh[y], plan.max_eval)
            if st != "eval" or abs(tt - tr[i][0]) > 1e-12 * max(abs(tt), 1e-300):
                cf_add("bisection", -1, f"{cfg_id(y)} point {i + 1} not the I08 rule's", "SC_CENTRAL")
        st, tt, _ = bisect_next10(tr, tau_sh[y], plan.max_eval)
        if st != "stop" or tt != tau_star[y]:
            cf_add("bisection", -1, f"{cfg_id(y)} tau* not the rule's accepted point", "SC_CENTRAL")
        if tau_star[y] not in [t_ for t_, _ in tr] or not (0.0 < tau_star[y] <= LEVY_CAP) or not (1 <= len(tr) <= plan.max_eval):
            cf_add("bisection", -1, f"{cfg_id(y)} tau* {tau_star[y]!r} / n_eval {len(tr)}", "SC_CENTRAL")
    for y in Rp:
        tr = traces[y]
        for t_, _ in tr:
            if sum(1 for s in sAll if an.has("SC_CENTRAL", with_tau(y, t_), s)) != len(sAll):
                cf_add("bisection", -1, f"{cfg_id(y)} evaluation at {t_!r} without {len(sAll)} runs", "SC_CENTRAL")
        if any(tr[i][0] < tr[j][0] and tr[i][1] > tr[j][1] for i in range(len(tr)) for j in range(len(tr))):
            flags[y].append("[FA-NONMONOTONE]")
    members6 = [c for c in R7m]
    P_star = {y: (dict(traces[y])[tau_star[y]] if y in Rp else math.inf) for y in R7m}
    A0c_m: list[Combo] = []
    n_A0c = 0
    a0c_runs: list[dict[str, Any]] = []
    Rp7: list[Combo] = list(Rp)
    for yg in RGm + RVm:  # [I09] RV10: not bisected, tau*(x) = tau*(base(x)) exactly; K3 from the base's Tier B
        tau_star[yg] = tau_star[twin_rg0(yg)]
        P_star[yg] = P_star[twin_rg0(yg)]
        n_eval[yg] = 0
        flags[yg] = []

    # =================================================================== Tiers C, CI, CR, CC, H, E at tau* [I15]
    tC = []
    for sc in TIER_C_R:
        tC += make_tasks("C", sc, sA, [ex(c) for c in R7m], chunk=16)
    for sc in TIER_C_I1:
        tC += make_tasks("CI", sc, sA, [ex(c) for c in I1], chunk=15)
    for sc in TIER_C_RP:
        tC += make_tasks("CR", sc, sA, [ex(c) for c in Rp7], chunk=15)
    tC += make_tasks("CC", "SC_COLLUSION", sA, [ex(c) for c in CFP], chunk=15)
    sw.run(tC)
    if guard("Tier C"):
        return None
    sw.run(make_tasks("H", "SC_MCD_CUT_SIG20", sA, [ex(c) for c in CFP] + [SQ], chunk=15))
    track = {}
    for c in R7m:
        for s in sA:
            track[(ex(c), s)] = {a[0]: a[1] for a in an.r("SC_CENTRAL", ex(c), s)["adopters"]}
    sw.run(make_tasks("E", "SC_CENTRAL", sA, [ex(c) for c in R7m], raas=False, chunk=16, track=track))
    twin_bases: list[Combo] = []
    TW: dict[Combo, Combo] = {}
    print(f"[tiers C/H/E] {sw.n_runs} runs, {elapsed():.0f}s", flush=True)
    if guard("Tier H/E"):
        return None
    # =================================================================== Tier P [I15]: ACT10 minus the five executed above, on R10c_I1
    P10m = [c for c in P10 if c in members]
    tP = []
    for sc in ACT10_P:
        tP += make_tasks("P", sc, sA, [ex(c) for c in I1], chunk=16)
    sw.run(tP)
    if guard("Tier P"):
        return None
    # =================================================================== Tier S [I11]: surcharge sizing for RV10
    from engine.solvers.bisection import interior_point
    cal9 = {sc: an.calibrated(sc, sA)[0] for sc in ACT10}

    p25f = p25_fa

    def k3s_stat(x: Combo, scs: tuple[str, ...] = ACT10, key: str = "FA") -> dict[str, Any]:
        """[I12] min over the ACT10 scenarios of the p25 FA on A (calibrated) and B (all 16); only executed results enter."""
        out: dict[str, Any] = {"A": {}, "B": {}}
        for sc in scs:
            if not all(an.has(sc, x, s) for s in sA):
                continue
            out["A"][sc] = p25f(an.vals(sc, x, cal9.get(sc, an.calibrated(sc, sA)[0]), key))
            out["B"][sc] = p25f(an.vals(sc, x, sA, key))
        for k_ in ("A", "B"):
            _, out["min_" + k_], out["bind_" + k_] = k3s_rule(out[k_])
        out["Q"] = min(out["min_A"], out["min_B"])
        out["n_sc"] = len(out["A"])
        return out

    s_info: dict[Combo, dict[str, Any]] = {}
    s_trace: dict[Combo, list[tuple[float, float, str]]] = {z: [] for z in RVm}
    s_eval1: dict[Combo, float] = {}
    for z in RVm:
        tau_z = tau_star[twin_rg0(z)]
        s_max = max(0.0, LEVY_CAP - tau_z)
        s_info[z] = {"s_max": s_max, "flags": [], "status": "", "tau": tau_z}
        s_eval1[z] = s_max
        if s_max <= 0.0:
            s_info[z]["flags"].append("[SURCH-CAP]")
    # round 1: every RV10 member at s_max in all 20 ACT10 scenarios (one burn-in per (scenario, seed))
    tS = []
    for sc in ACT10:
        cs_ = [with_s(with_tau(z, tau_star[z]), s_eval1[z]) for z in RVm]
        if cs_:
            tS += make_tasks("S", sc, sA, cs_, chunk=16)
    sw.run(tS)
    pts2: dict[Combo, float] = {}
    for z in RVm:
        xz1 = with_s(with_tau(z, tau_star[z]), s_eval1[z])
        st_ = k3s_stat(xz1)
        s_trace[z].append((s_eval1[z], st_["Q"], st_["bind_A"] if st_["min_A"] <= st_["min_B"] else st_["bind_B"]))
        # [I11] closed-form shadow Qsh(s) from evaluation 1's monthly logs
        grid = np.concatenate([np.arange(0, int(math.floor(s_info[z]["s_max"] / 1e-5 + 1e-9)) + 1) * 1e-5,
                               [s_info[z]["s_max"]]])
        grid = np.unique(grid[grid <= s_info[z]["s_max"] + 1e-15])
        Qsh = np.full(len(grid), np.inf)
        for sc in ACT10:
            fsh = np.array([[fa_shadow(an.r(sc, xz1, s), s_info[z]["tau"], sv) for s in sA] for sv in grid])
            for sig in (cal9[sc], sA):
                idx = [sA.index(s) for s in sig]
                sub = np.where(np.isinf(fsh[:, idx]), 1e300, fsh[:, idx])
                Qsh = np.minimum(Qsh, np.quantile(sub, 0.25, axis=1, method="linear"))
        # [CODE iter_010 rules] the shadow reproduces the realized K3s statistic at s_1 (same runs, same s)
        if abs(float(Qsh[-1]) - st_["Q"]) > 1e-6 * max(1.0, abs(st_["Q"])) and math.isfinite(st_["Q"]):
            cf_add("fund and earmark", -1, f"{cfg_id(z)} Tier S shadow at s_1 {float(Qsh[-1])!r} vs realized {st_['Q']!r}", "ACT10")
        lo_i = np.flatnonzero(Qsh <= 1.00)
        hi_i = np.flatnonzero(Qsh >= 1.25)
        s_lo = float(grid[lo_i.max()]) if len(lo_i) else 0.0
        s_hi = float(grid[hi_i.min()]) if len(hi_i) else s_info[z]["s_max"]
        if s_lo > s_hi:
            s_info[z]["flags"].append("[Q-NONMONOTONE]")
        s2 = float(interior_point(min(s_lo, s_hi), max(s_lo, s_hi))) if s_lo != s_hi else float(s_lo)
        s_info[z].update({"Qsh0": float(Qsh[0]), "Qsh_max": float(Qsh[-1]), "s_lo0": s_lo, "s_hi0": s_hi, "s2": s2,
                          "Qsh_best": float(Qsh.max()), "s_best": float(grid[int(np.argmax(Qsh))])})
        if abs(s2 - s_eval1[z]) > 1e-12:
            pts2[z] = s2
    print(f"[tier S round 1] " + "; ".join(f"{T_IDS.get(z, cfg_id(z))} s {format(s_eval1[z], '.6g')} Q {s_trace[z][-1][1]:.4f}"
                                           for z in RVm), flush=True)
    if guard("Tier S round 1"):
        return None
    if pts2:
        tS = []
        for sc in ACT10:
            cs_ = [with_s(with_tau(z, tau_star[z]), sk) for z, sk in pts2.items()]
            tS += make_tasks("S", sc, sA, cs_, chunk=16)
        sw.run(tS)
        for z, sk in pts2.items():
            st_ = k3s_stat(with_s(with_tau(z, tau_star[z]), sk))
            s_trace[z].append((sk, st_["Q"], st_["bind_A"] if st_["min_A"] <= st_["min_B"] else st_["bind_B"]))
        print(f"[tier S round 2] " + "; ".join(f"{T_IDS.get(z, cfg_id(z))} s {format(sk, '.6g')} Q {s_trace[z][-1][1]:.4f}"
                                               for z, sk in pts2.items()), flush=True)
        if guard("Tier S round 2"):
            return None
    for z in RVm:  # [I11] acceptance
        tr_ = s_trace[z]
        last_s, last_q, _ = tr_[-1]
        if 1.03 <= last_q <= 1.25:
            s_star[z] = last_s
            s_info[z]["status"] = "IN-BAND"
        else:
            ok_ = [(sk, q_) for sk, q_, _ in tr_ if q_ >= 1.0]
            if ok_:
                s_star[z] = min(ok_)[0]
                s_info[z]["status"] = "[K3s-NOT-INTERIOR]"
            else:
                s_star[z] = max(tr_, key=lambda r_: (r_[1], -r_[0]))[0]
                s_info[z]["status"] = "[K3s-UNFUNDED]"
        if s_star[z] >= s_info[z]["s_max"] - 1e-15 and "[SURCH-CAP]" not in s_info[z]["flags"]:
            s_info[z]["flags"].append("[SURCH-CAP]")
        trs = sorted(tr_)
        if any(trs[i][1] > trs[j][1] for i in range(len(trs)) for j in range(i + 1, len(trs))):
            if "[Q-NONMONOTONE]" not in s_info[z]["flags"]:
                s_info[z]["flags"].append("[Q-NONMONOTONE]")
    n_s = {z: len(s_trace[z]) for z in RVm}
    Q9m: list[Combo] = []
    q_dup = 0
    K9m: list[Combo] = []
    k_pass: dict[Combo, bool] = {}
    k_I1 = k_I0 = 0
    # =================================================================== Tier N [I13]: SC_SNS06 on T01, T06, T07, seeds 101..164
    N_m = [c for c in (SQ, T06, T07) if c in members]
    sw.run(make_tasks("N", "SC_SNS06", sAll, [ex(c) for c in N_m], chunk=3))
    if guard("Tier N"):
        return None
    # ---- Tier F reproducibility (full re-runs, burn-in included) [I15]: T02 SC_CENTRAL and T01 SC_GRAY_SHOCK at plan.f_seeds
    nF0 = sw.n_runs
    fF = T02 if T02 in members else R7m[1]
    tF = (make_tasks("F", "SC_CENTRAL", list(plan.f_seeds), [ex(fF)], chunk=1)
          + make_tasks("F", "SC_GRAY_SHOCK", list(plan.f_seeds), [SQ], chunk=1))
    reruns = sw.run(tF, keep=False)
    n_F = sw.n_runs - nF0
    repro_fail = []
    for s in reruns:
        o = an.r(s["sc"], s["combo"], s["seed"])
        if not _same(s, o, ("tier", "cache_written")):  # [H12] the writer label is not a metric
            repro_fail.append((s["seed"], pid_of(s["combo"]), s["sc"]))
    # ---- Tier V [I15]: V1 = T04 SC_CENTRAL (= T02 Tier B run), V2 = T01 SC_IDX_SUSPEND36 (= T01 SC_CENTRAL), V3 = T08 SC_PANDEMIC
    s0 = sA[0]
    v_specs = []
    if T04 in members:
        v_specs.append(("V1", "SC_CENTRAL", "V", ex(T04), ("SC_CENTRAL", ex(T02)), "T04 vs T02 Tier B run"))
    v_specs.append(("V2", "SC_IDX_SUSPEND36", "V", SQ, ("SC_CENTRAL", SQ), "T01 SC_IDX_SUSPEND36 vs T01 SC_CENTRAL (I_idx = 0)"))
    if T08 in members:
        v_specs.append(("V3", "SC_PANDEMIC", "V", ex(T08), ("SC_PANDEMIC", ex(T06)),
                        "T08 vs T06 SC_PANDEMIC (objective accounting included)"))
    tV = [{"tier": tier, "sc": sc_v, "seed": s0, "raas": True, "combos": [c], "vname": nm} for nm, sc_v, tier, c, _, _ in v_specs]
    nV0 = sw.n_runs
    vruns = sw.run(tV, keep=False, tier_count="V")
    n_V = sw.n_runs - nV0
    vmap = {}
    for t_, nm in zip(tV, [v[0] for v in v_specs]):
        vmap[nm] = next(x for x in vruns if x["sc"] == t_["sc"] and x["combo"] == tuple(t_["combos"][0]))
    reuse_txt, v_fail = [], []
    lab_ex = set(REUSE_CMP_EXCLUDE) | {"combo", "rg_key", "pd8_paired", "pd8_nopair", "pd8_months", "moe_key", "s_key"}
    for nm, sc_v, _, c, (sc_r, c_r), rule in v_specs:
        same = _same(vmap[nm], sw.res[(sc_r, True, c_r, s0)], lab_ex)
        reuse_txt.append(f"{nm} {rule} (seed {s0}; RG-REUSE10 / REUSE_I0, lever and pairing labels excluded): "
                         f"{'bitwise identical' if same else 'DIFFERENT'}")
        if not same:
            v_fail.append(nm)
            cf_add("rate gap" if nm != "V2" else "choice twin reuse", s0, f"{nm} reuse rule", sc_v)
    save_meta()
    sw.close()
    peak_disk[0] = max(peak_disk[0], dir_bytes(pair_dir))
    n_pair_files = len(list(pair_dir.glob("*.npz")))
    if pair_dir.name == "pairs" and str(pair_dir).startswith("/tmp/"):
        shutil.rmtree(pair_dir)  # [G12] caches are deleted after the sweep (never committed)
    t_elapsed = elapsed()
    print(f"[done] {sw.n_runs} runs, {t_elapsed:.0f}s", flush=True)

    # =================================================================== per-run [CODE] invariants
    all_runs = list(sw.res.values())
    code_by_member: dict[Combo, int] = {c: 0 for c in members}
    eval_taus = {y: {t_ for t_, _ in traces.get(y, [])} | {tau_star[y]} for y in members}
    pd_tot = {"lvl": [0, 0, 0, 0, 0], "min_S": None, "carry": 0, "fallback": 0, "n": 0}  # [F02] [PD MATCH] over all runs

    def member_of(c: Combo) -> tuple[Combo, bool]:
        b = base_of(c)
        if b[4] > 0.0 and b[11] == 0.0:
            return with_k(b, 1.0), True
        return b, False

    n_writes = [0]
    for s in all_runs + reruns + vruns + a0c_runs:
        mem, is_tw = member_of(s["combo"])
        lab = pid_of(s["combo"], is_tw) + ("" if s["raas"] else "_raas_off")
        nfail = 0
        for k in s["code_fail"]:
            cf_add(k, s["seed"], lab, s["sc"])
            nfail += 1

        def bad(k: str, why: str) -> None:
            nonlocal nfail
            cf_add(k, s["seed"], f"{lab} {why}", s["sc"])
            nfail += 1

        if s["sc"] == "SC_ASSET" and s["asset_applied"] != 1:
            bad("scenario shocks", "asset shock")
        if not s["cb_ok"]:
            bad("voucher and fraud", "clawback")
        if s["chat_neg"] > 0:
            bad("cohort accounting", f"chat<0 x{s['chat_neg']}")
        tier = s["tier"]
        if mem not in tau_star:
            bad("lever discipline", "lever vector not in R10")
        elif mem[12] == 1.0 and not (tier == "S" or (tier == "V" and s["sc"] in ("SC_CENTRAL", "SC_PANDEMIC"))):
            bad("lever discipline", "rg = 1 outside Tier S and V1/V3")  # [I15]
        elif mem in RVm and not ((tier == "S" and s["combo"][14] in [sk for sk, _, _ in s_trace[mem]])
                                 or (tier == "V" and s["combo"][14] == s_star[mem])):
            bad("lever discipline", "RV10 surcharge not an evaluation point or s*")  # [I11]
        elif mem not in RVm and s["combo"][14] != 0.0:
            bad("lever discipline", "s > 0 outside RV10")
        elif mem[12] == 1.0 and (s["combo"][1] != tau_star[twin_rg0(mem)] or is_tw):
            bad("lever discipline", "RV10 tau differs from the base's tau*")
        elif mem[12] == 1.0 and s["combo"][1] + s["combo"][14] > LEVY_CAP + 1e-12:
            bad("lever discipline", "tau + s above LEVY_CAP")  # [I04]
        elif tier == "A0" and s["combo"][1] != 0.0:
            bad("lever discipline", "tau != 0 in Tier A0")
        elif tier == "B" and s["combo"][1] not in eval_taus[mem]:
            bad("lever discipline", "tau not an evaluation point")
        elif tier in ("C", "CI", "CR", "CC", "H", "E", "F", "V", "P", "S", "N") and s["combo"][1] != tau_star[mem]:
            bad("lever discipline", f"tau {s['combo'][1]!r} != tau* {tau_star[mem]!r}")
        if is_tw:
            bad("lever discipline", "k = 0 with c_f > 0 (no twin in iter_010)")
        if s["combo"][10] == 0.0 and s["t_launch"] != 24:
            bad("lever discipline", f"T_launch {s['t_launch']}")
        if s["combo"][10] != 0.0:
            bad("lever discipline", "Rm > 0 (M16 retired)")
        n23 = 48 * (5 if s["sc"] == "SC_COLLUSION" else 10)
        if s["n_draw23"] != n23 or s["n_draw24"] != 390:
            bad("billing inflation", f"draws {s['n_draw23']}/{s['n_draw24']}")
        if s["bi_act_km"] != 0 or s["ph_phm"] != 0.0 or s["infl_det"] != 0:
            bad("billing inflation", "inflation active (sco = 1 or c_f = 0 in every R7 run)")
        if s["cr_gt8_share"] != 0.0 or s["cpay_max"] > CREDIT_CAP:
            bad("credit cap", f"paid credit above 8 USD/h (max {s['cpay_max']!r})")  # [F07]
        if (s["k"] == 0.0 or s["combo"][4] * (1.0 + s["sig_acc"]) <= CREDIT_CAP) and s["cr_atcap_share"] != 0.0:
            bad("credit cap", "share at the cap > 0 with k = 0 or c_f(1 + sig) <= 8")
        # [F01, F02] objective accounting and post-death matching
        if (s["O2_shadow"] < -1e-12 or s["SU_phm"] < 0.0 or s["UNphm"] < 0.0 or s["O2_repl"] < -1e-12 or s["O2_pub"] < -1e-12
                or abs(s["O2"] - (s["O2_pub"] + s["O2_shadow"] + s["O2_repl"])) > 1e-9 * max(1.0, abs(s["O2"]))):
            bad("objective accounting", "O2 decomposition")  # [G01, G02]
        if s["o2sq_floor"] and s["combo"] == SQ:
            bad("objective accounting", "[O2SQ-FLOOR] O2_SQ < 1.0 USD")
        # [G03, G12] paired post-death: identity keys, month counts, pair present for pairable runs
        if s["pd8_idbad"] > 0:
            bad("paired post-death", f"identity or status mismatch ({s['pd8_idbad']})")
        if s["pd8_nopair"]:
            bad("paired post-death", "[PD-NOPAIR] pairable run without its pair's cache")
        if s.get("cache_written"):  # [I15] writers: SQ's A0 runs and the Tier B SC_CENTRAL runs at seeds 101..116 (any evaluation)
            n_writes[0] += 1
            ok_w = (s["sc"] == "SC_CENTRAL" and s["seed"] in SEEDS_A and s["raas"]
                    and (tier == "B" or (tier == "A0" and s["combo"] == SQ))
                    and mem in tau_star and s["combo"][1] in eval_taus[mem])
            if not ok_w:
                bad("paired post-death", f"pair cache written by a non-result run (tier {tier})")
        if s["rf_end"] != 0.0 and s["combo"][14] == 0.0 and s["combo"][13] == 0.0:
            bad("fund and earmark", "RF > 0 with s = 0 and moe = 0")  # [I03]
        if s["rg_key"] == 0 and (s["cbm_sum"] != 0.0 or s["rf_u_sum"] != 0.0 or s["revS_sum"] != 0.0):
            bad("fund and earmark", "clawback, ring-fence draw or surcharge with rg = 0")  # [I02, I03]
        if s["moe_key"] == 0 and s["cbm_sum"] != 0.0:
            bad("fund and earmark", "clawback with moe = 0")  # [I02]
        if s["cov_sum"] != 0.0:
            bad("medicaid rate rule", "index supplement covered a cut")  # [I01]
        if s["moe_key"] == 1 and s["cut_sum"] > 0.0 and s["TR_pay"] > 0.5 + 1e-9:
            bad("rate gap", f"TR_pay {s['TR_pay']!r} > 0.50 with moe = 1")  # [I02]
        if s["sc"] not in ACT10 and (s["rg_phm"] != 0.0 or s["e_m"] != 0):
            bad("rate gap", "credit or episode outside ACT10")  # [I10]
        if s["moe_key"] == 1 and s["rg_key"] != 1:
            bad("lever discipline", "moe = 1 with rg = 0")
        if s["pd8_paired"] and not (s["sc"] in PAIR_SCS and s["raas"] and s["seed"] in SEEDS_A):
            bad("paired post-death", "paired outside PAIR")
        if s["pd8_n"] + s["pd8_legacy"] != s["pd_n"]:
            bad("paired post-death", "death count")
        # [G04] rate gap: rg = 0 runs never pay a gap; the at-cap share is in [0, 1]
        if (s["rg_key"] == 0 and (s["rg_phm"] != 0.0 or s["rg_act_m"] != 0)) or not (0.0 <= s["rg_atcap_share"] <= 1.0):
            bad("rate gap", "gap paid with rg = 0 or at-cap share outside [0, 1]")
        if s["rg_key"] == 1 and s["sc"] not in ACT10 and s["rg_phm"] != 0.0:
            bad("rate gap", "gap paid outside ACT")
        if s["pd_bad"] > 0 or sum(s["pd_lvl"]) + s["pd_fallback"] != s["pd_n"] or s["pd_n"] != s["c24_deaths"]:
            bad("cohort accounting", f"post-death matching ({s['pd_bad']} bad groups)")
        if s["tier"] != "V":
            pd_tot["n"] += s["pd_n"]
            pd_tot["carry"] += s["pd_carry"]
            pd_tot["fallback"] += s["pd_fallback"]
            for j_ in range(5):
                pd_tot["lvl"][j_] += s["pd_lvl"][j_]
            if s["pd_min_S"] >= 0:
                pd_tot["min_S"] = s["pd_min_S"] if pd_tot["min_S"] is None else min(pd_tot["min_S"], s["pd_min_S"])
        want_sig = 0.20 if s["sc"] == "SC_MCD_CUT_SIG20" else (0.0 if s["sc"] == "SC_SIG0_CHECK" else s["sig_acc_lhs"])
        if s["sig_acc"] != want_sig:
            bad("scenario shocks", f"sig_acc {s['sig_acc']}")
        if s["margin_chk_max"] > 1e-9:
            bad("case-cost credit", f"margin deviation {s['margin_chk_max']:.3g}")
        if not is_tw and mem in code_by_member:
            code_by_member[mem] += nfail
    if n_writes[0] > 144:
        cf_add("paired post-death", -1, f"{n_writes[0]} pair-cache files written (> 144)", "SC_CENTRAL")
    for yg in RGm + RVm:  # [G09, H01] an RG1/RV9 member's [CODE] count covers its executed runs and its twin's reused runs
        code_by_member[yg] += code_by_member[twin_rg0(yg)]
    plan_same = 0
    for s_ in sA:
        if _same(an.r("SC_PLANNING", SQ, s_), an.r("SC_CENTRAL", SQ, s_),
                 set(REUSE_CMP_EXCLUDE) | {"pd8_paired", "pd8_nopair", "pd8_months"}):
            plan_same += 1
        else:
            cf_add("choice twin reuse", s_, "SQ SC_PLANNING differs from SC_CENTRAL", "SC_PLANNING")
            code_by_member[SQ] += 1
    if repro_fail:
        code_fail["choice twin reuse (Tier F reproducibility)"] = repro_fail
    # [I15] F.12 exact count (general seed-set sizes so the smoke plan checks the same formula)
    nA_, nAll_, nB_ = len(sA), len(sAll), len(sBx)
    n_formula = (nA_ * len(a0_c) + nB_ * len(R6_0) + nAll_ * sum(n_eval[y] for y in Rp) + 18 * nA_ * len(R7m)
                 + 3 * nA_ * len(I1) + 2 * nA_ * len(Rp7) + nA_ * len(CFP) + nA_ * (len(CFP) + 1) + nA_ * len(R7m)
                 + 15 * nA_ * len(I1) + 20 * nA_ * sum(n_s[z] for z in RVm) + nAll_ * len(N_m) + 2 * len(plan.f_seeds)
                 + len(v_specs))
    if not plan.smoke and n_formula != n_runs_formula10(n_eval.get(T06, 0), n_eval.get(T07, 0), sum(n_s.values())):
        cf_add("run budget", -1, "general formula differs from F.12's closed form", "-")
    if (sw.n_runs != n_formula or n_V != len(v_specs) or sw.n_runs > 12000 or any(not (1 <= n_eval[y] <= plan.max_eval) for y in Rp)
            or any(not (1 <= n_s[z] <= 2) for z in RVm)
            or (not plan.smoke and (sw.n_runs > RUN_BOUND or (t_elapsed > GUARD_MIN * 60.0 and not owner_budget_ok)))):
        code_fail["run budget"] = [(-1, f"executed {sw.n_runs} vs formula {n_formula}; Tier V {n_V}; elapsed {t_elapsed:.0f} s", "-")]
    if prior_errs:
        code_fail["prior sampling"] = [(-1, e, "-") for e in prior_errs]
    blocks = [sA] + ([[s for s in sAll if s not in sA]] if sBx else [])
    for b, block in enumerate(blocks, start=1):
        bb = np.concatenate([np.array(an.r("SC_CENTRAL", SQ, s)["a_b"]) for s in block])
        ii = np.concatenate([np.array(an.r("SC_CENTRAL", SQ, s)["a_ipw"]) for s in block])
        ok = bb.min() >= 19.32 and bb.max() <= 25.82 and 23.08 <= np.median(bb) <= 23.28 and ii.min() >= 22.63 and ii.max() <= 27.44
        if not ok and not plan.smoke:
            cf_add("H3 P4 fidelity", -1, f"seed set {b}", "SC_CENTRAL")
        anomalies_h3 = (f"[CODE H3 and P4 fidelity] seed set {b} ({len(block)} seeds; SQ SC_CENTRAL aides and entrants): b_j min "
                        f"{bb.min():.3f} max {bb.max():.3f} median {np.median(bb):.3f}; ipw in [{ii.min():.2f}, {ii.max():.2f}] -> "
                        f"{'PASS' if ok else ('FAIL' if not plan.smoke else 'outside band on the smoke subset (blocks pool 16 seeds)')}.")
        code_fail.setdefault("_h3_lines", []).append((0, anomalies_h3, ""))
    h3_lines = [x[1] for x in code_fail.pop("_h3_lines", [])]
    # [CODE iter_009 regression] [I09, F.0 parity] rg = 0 SC_CENTRAL runs reproduce iter_009: SQ and T02 (= iter_009 M07) aggregates
    # against runs/iter_009/03_sim_results.json at its printed precision, and the anchors' single evaluation P(tau*) (F.7)
    cal_cut = {sc: an.calibrated(sc, sA)[0] for sc in ("SC_CENTRAL", "SC_MCD_CUT", "SC_MCD_CUT20")}
    sq_curve = [an.med(sc, SQ, cal_cut[sc], "access") for sc in ("SC_CENTRAL", "SC_MCD_CUT", "SC_MCD_CUT20")]
    reg_obs = {"SQ O1": fmt(an.med("SC_CENTRAL", SQ, seeds64, "O1"), 4), "SQ O2": fmt(an.med("SC_CENTRAL", SQ, seeds64, "O2"), 4),
               "SQ O2_007": fmt(an.med("SC_CENTRAL", SQ, seeds64, "O2_007"), 4),
               "SQ O4": fmt(an.med("SC_CENTRAL", SQ, seeds64, "O4"), 4),
               "SQ J": fmt(float(np.median([an.J("SC_CENTRAL", SQ, s) for s in seeds64])), 4),
               "SQ J_007": fmt(float(np.median([an.J007("SC_CENTRAL", SQ, s) for s in seeds64])), 4),
               "SQ medicaid_access_rate": fmt(an.med("SC_CENTRAL", SQ, seeds64, "access"), 4)}
    reg_ref = {"SQ O1": "0.8106", "SQ O2": "1441.2313", "SQ O2_007": "1310.2652", "SQ O4": "15.3145", "SQ J": "1.0000",
               "SQ J_007": "0.8000", "SQ medicaid_access_rate": "0.7301"}
    if T02 in members:
        reg_obs.update({"T02 O2": fmt(an.med("SC_CENTRAL", ex(T02), seeds64, "O2"), 4),
                        "T02 J": fmt(float(np.median(an.Js("SC_CENTRAL", ex(T02), seeds64))), 4)})
        reg_ref.update({"T02 O2": "1471.5941", "T02 J": "0.9689"})
    p7_repro = {y: (f"{traces[y][0][1]:.4f}" == P10_REF[y]) for y in Rp if y in P10_REF and traces.get(y)}
    reg_diff = [k for k in reg_ref if reg_obs[k] != reg_ref[k]]
    p7_diff = [cfg_id(y) for y, ok_ in p7_repro.items() if not ok_]
    if plan.smoke:
        reg_txt = (f"[CODE iter_009 regression] smoke seed sets differ from iter_009's, so the aggregate comparison does not apply "
                   f"to this run (observed {reg_obs}); the bitwise per-run comparison is in tests/test_sim_iter_010.py.")
    else:
        if reg_diff or p7_diff:
            cf_add("iter_009 regression", -1, f"aggregates differ: {reg_diff}; P(tau*) not reproduced: {p7_diff}", "SC_CENTRAL")
            code_by_member[SQ] += int(bool(reg_diff))
        reg_txt = (f"[CODE iter_009 regression] rg = 0 SC_CENTRAL aggregates vs runs/iter_009/03_sim_results.json at its printed "
                   f"precision: observed {reg_obs}, iter_009 {reg_ref}; the anchors' single evaluation reproduces iter_009's "
                   f"P(tau*) for {sum(p7_repro.values())}/{len(p7_repro)} anchors (T02 1.3068, T03 1.1515)"
                   f"{' (not: ' + str(p7_diff) + ')' if p7_diff else ''} -> {'PASS' if not (reg_diff or p7_diff) else 'FAIL'} "
                   f"(bitwise per-run comparison against sim_iter_009.py in tests/test_sim_iter_010.py).")
    invariants_passed = not code_fail
    inv = "" if invariants_passed else "[INVALID-INVARIANTS] "

    # =================================================================== gates per member [E05, E06, E08]
    cal: dict[str, list[int]] = {}
    for sc in ALL_SCENARIOS:
        if sc in ("SC_CENTRAL", "SC_SIG0_CHECK"):
            continue
        cal[sc] = an.calibrated(sc, sA)[0]
    calA = an.calibrated("SC_CENTRAL", sA)[0]

    def both(sc: str, all_seed: bool = False) -> tuple[list[int], bool]:
        if all_seed:
            return list(sA), True
        c1 = set(an.calibrated("SC_CENTRAL", sA)[0] if not an.calibrated("SC_CENTRAL", sA)[2] else
                 [s for s in sA if (an.cal_status("SC_CENTRAL", s) or {}).get("calibrated", False)])
        c2 = set(s for s in sA if (an.cal_status(sc, s) or {}).get("calibrated", False))
        common = [s for s in sA if s in c1 and s in c2]
        if len(common) < 0.5 * len(sA):
            return list(sA), True
        return common, False

    def k4_rule(xc: Combo, seeds: list[int], key: str) -> tuple[bool, float, float]:
        ratio = an.vals("SC_CENTRAL", xc, seeds, key) / an.vals("SC_CENTRAL", SQ, seeds, key)
        share = float(np.mean(ratio <= 0.95)) if len(ratio) else 0.0
        # [H08] K4 as a seed count: PASS iff c4 >= ceil(0.80*n) + 2 (n = 49: 42; n = 64: 54)
        c4 = int(np.sum(ratio <= 0.95)) if len(ratio) else 0
        return (len(ratio) > 0 and c4 >= math.ceil(0.80 * len(ratio)) + 2), share, (float(np.median(ratio)) if len(ratio) else math.nan)

    def k4_count(xc: Combo, seeds: list[int]) -> dict[str, Any]:
        """[H08] c4/n, margin c4 - ceil(0.80 n) and paired_ci(d, 0.90, bootstrap, 2000, seed 0) on d_s = 1[ratio_s <= 0.95] - 0.80."""
        from engine.solvers.paired_ci import paired_ci
        ratio = an.vals("SC_CENTRAL", xc, seeds, "O1_alive") / an.vals("SC_CENTRAL", SQ, seeds, "O1_alive")
        ind = (ratio <= 0.95).astype(np.float64)
        n_ = len(ratio)
        c4 = int(ind.sum())
        ci = paired_ci(ind - 0.80, level=0.90, method="bootstrap", n_boot=2000, seed=0)
        return {"c4": c4, "n": n_, "need": math.ceil(0.80 * n_) + 2, "margin": c4 - math.ceil(0.80 * n_),
                "ci": (0.80 + ci.lower, 0.80 + ci.upper), "pass": c4 >= math.ceil(0.80 * n_) + 2}

    def gates_of(y: Combo, all_seed: bool = False) -> dict[str, Any]:
        x = ex(y)
        SB = list(sAll) if all_seed else seeds64

        def scs(sc: str) -> list[int]:
            return list(sA) if all_seed else cal[sc]

        g: dict[str, Any] = {}
        acc = an.vals("SC_CENTRAL", x, SB, "access")
        g["K1a_val"] = math.nan if np.any(np.isnan(acc)) else float(np.median(acc))
        _, lo1, _ = bootstrap_ci(an.vals("SC_CENTRAL", x, SB, "O1_P23") - an.vals("SC_CENTRAL", SQ, SB, "O1_P23"))
        g["K1b_lo"], g["K1b"] = lo1, bool(not math.isnan(lo1) and lo1 <= 0.0)
        for th in THETAS:
            g[f"K1a_{th}"] = bool(not math.isnan(g["K1a_val"]) and g["K1a_val"] >= th)
            g[f"K1_{th}"] = g[f"K1a_{th}"] and g["K1b"]
        a1s = an.vals("SC_IDX_SUSPEND_CUT", x, scs("SC_IDX_SUSPEND_CUT"), "access")
        g["K1s_val"] = math.nan if np.any(np.isnan(a1s)) else float(np.median(a1s))
        g["K1s"] = bool(not math.isnan(g["K1s_val"]) and g["K1s_val"] >= 0.90)
        _, lo4, _ = bootstrap_ci(an.vals("SC_CENTRAL", x, SB, "O4") - an.vals("SC_CENTRAL", SQ, SB, "O4"))
        g["K2_lo"], g["K2"] = lo4, bool(not math.isnan(lo4) and lo4 <= 0.0)
        if tau_star[y] == 0.0:
            g["K3_P"], g["K3"], g["K3_m"] = math.inf, True, math.inf
        else:
            Pv = q_fa(an.vals("SC_CENTRAL", x, SB, "FA"), 0.25)
            g["K3_P"] = Pv
            g["K3"] = bool(1.0 <= Pv <= 1.5)  # [F05] K3 unchanged: 1.0 <= P(tau*) <= 1.5 (fallback tau* in [1.0, 1.5] passes)
            g["K3_m"] = min(Pv - 1.0, 1.5 - Pv)
        g["K4"], g["K4_share"], g["K4_ratio"] = k4_rule(x, SB, "O1_alive")
        _, g["K4_share_O1"], g["K4_ratio_O1"] = k4_rule(x, SB, "O1")
        _, lo5, _ = bootstrap_ci(an.vals("SC_CENTRAL", x, SB, "c24_deaths") - an.vals("SC_CENTRAL", SQ, SB, "c24_deaths"))
        g["K5_lo"], g["K5"] = lo5, bool(not math.isnan(lo5) and lo5 <= 0.0)
        g["K6"], g["K7"] = True, True  # V = 0 (B.5): pass by their iter_005 definitions
        for nm, sc in (("K8a", "SC_MCD_CUT"), ("K8b", "SC_MCD_CUT20"), ("K8c", "SC_IDX_SUSPEND_CUT")):
            v = an.vals(sc, x, scs(sc), "access_sd0")
            g[nm + "_val"] = math.nan if (len(v) == 0 or np.any(np.isnan(v))) else float(np.median(v))
            g[nm] = bool(not math.isnan(g[nm + "_val"]) and g[nm + "_val"] >= K8_FLOOR[nm])  # [F06] tiered floors
        g["K8"] = g["K8a"] and g["K8b"] and g["K8c"]
        S12, u12 = both("SC_PANDEMIC", all_seed)
        d12 = np.array([an.J("SC_PANDEMIC", x, s, ref_sc="SC_CENTRAL") - an.J("SC_CENTRAL", x, s) for s in S12])
        viol = [(s, float(d)) for s, d in zip(S12, d12) if an.J("SC_PANDEMIC", x, s, ref_sc="SC_CENTRAL") < an.J("SC_CENTRAL", x, s)]
        g.update({"G12": not viol, "G12_viol": viol, "G12_n": len(S12), "G12_min": float(d12.min()), "S12": S12, "S12_unt": u12})
        # [F03] G38 = K1 clause and J clause in SC_AUTH_CUT AND in SC_AUTH_CUT95 (four clauses)
        g["G38_sc"] = {}
        for sc38 in AUTH_SCS:
            S38, u38 = both(sc38, all_seed)
            ma, mc = an.med(sc38, x, S38, "access"), an.med("SC_CENTRAL", x, S38, "access")
            jd = [an.J(sc38, x, s, ref_sc="SC_CENTRAL") >= an.J("SC_CENTRAL", x, s) for s in S38]
            cnt = int(sum(jd))
            g["G38_sc"][sc38] = {
                "K1": bool(not (math.isnan(ma) or math.isnan(mc)) and ma <= mc + 0.005), "K1_m": 0.005 - (ma - mc), "acc": (mc, ma),
                "c": cnt, "n": len(S38), "J": cnt >= len(S38) // 2 + 1, "J_m": cnt - (len(S38) // 2 + 1),
                "Jmed": float(np.median([an.J(sc38, x, s, ref_sc="SC_CENTRAL") - an.J("SC_CENTRAL", x, s) for s in S38])),
                "S": S38, "unt": u38}
        g0 = g["G38_sc"]["SC_AUTH_CUT"]
        g["G38_K1"] = all(v["K1"] for v in g["G38_sc"].values())
        g["G38_J"] = all(v["J"] for v in g["G38_sc"].values())
        g["G38_K1_m"], g["G38_acc"], g["G38_c"], g["G38_n"] = g0["K1_m"], g0["acc"], g0["c"], g0["n"]
        g["G38_J_m"], g["G38_Jmed"] = g0["J_m"], g0["Jmed"]
        g["G38"] = g["G38_K1"] and g["G38_J"]
        g["S38"], g["S38_unt"] = g0["S"], g0["unt"]
        g["CODE_n"] = code_by_member[y]
        g["CODE"] = code_by_member[y] == 0
        return g

    G = {y: gates_of(y) for y in members}
    Gall = {y: gates_of(y, all_seed=True) for y in members}
    # [H06, H08] K3s (rg = 1 members; executed ACT9 results only) and the K4 counts on seed sets A and B
    K3S: dict[Combo, dict[str, Any]] = {}
    K4C: dict[Combo, dict[str, Any]] = {}
    TRPS: dict[Combo, dict[str, Any]] = {}

    def trp_stat(x: Combo) -> dict[str, Any]:
        """[I12] TRP: max over ACT10 of the median TR_pay on A (calibrated) and B (all 16); PASS iff <= 0.50 + 1e-9 on both."""
        out: dict[str, Any] = {"A": {}, "B": {}}
        for sc in ACT10:
            if not all(an.has(sc, x, s) for s in sA):
                continue
            out["A"][sc] = float(np.median(an.vals(sc, x, cal9.get(sc, an.calibrated(sc, sA)[0]), "TR_pay")))
            out["B"][sc] = float(np.median(an.vals(sc, x, sA, "TR_pay")))
        for k_ in ("A", "B"):
            if out[k_]:
                b_ = max(out[k_], key=lambda k: out[k_][k])
                out["max_" + k_], out["bind_" + k_] = out[k_][b_], b_
            else:
                out["max_" + k_], out["bind_" + k_] = math.nan, "-"
        out["n_sc"] = len(out["A"])
        out["pass_A"] = bool(out["n_sc"] == len(ACT10) and out["max_A"] <= 0.50 + 1e-9)
        out["pass_B"] = bool(out["n_sc"] == len(ACT10) and out["max_B"] <= 0.50 + 1e-9)
        return out

    for y in members:
        K4C[y] = {"A": k4_count(ex(y), seeds64), "B": k4_count(ex(y), list(sAll))}
        if y[12] == 1.0 or y[3] == 1.0:  # [I12] K3s and TRP scope: I_idx = 1 or rg = 1 (every member except SQ)
            K3S[y] = k3s_stat(ex(y))
            full = K3S[y]["n_sc"] == len(ACT10)
            G[y]["K3s"] = bool(full and K3S[y]["min_A"] >= 1.0)
            Gall[y]["K3s"] = bool(full and K3S[y]["min_B"] >= 1.0)
            TRPS[y] = trp_stat(ex(y))
            G[y]["TRP"] = TRPS[y]["pass_A"]
            Gall[y]["TRP"] = TRPS[y]["pass_B"]
        else:
            G[y]["K3s"] = Gall[y]["K3s"] = True  # no index, no credit: no fund-borne backfill (scope, F.9)
            G[y]["TRP"] = Gall[y]["TRP"] = True
        if G[y]["K4"] != K4C[y]["A"]["pass"] or Gall[y]["K4"] != K4C[y]["B"]["pass"]:
            cf_add("seed-set rule", -1, f"{cfg_id(y)} K4 count rule recomputation differs", "SC_CENTRAL")
    GA, GB = G, Gall
    # [H08] Feas(theta) requires every gate on A AND on B: G now holds the conjunction (margins and values from A)
    G = {}
    for y in members:
        g_ = dict(GA[y])
        for k_, v_ in GA[y].items():
            if isinstance(v_, bool) and isinstance(GB[y].get(k_), bool):
                g_[k_] = v_ and GB[y][k_]
        g_["K4cA"], g_["K4cB"] = K4C[y]["A"], K4C[y]["B"]
        if y in K3S:
            g_["K3s_mA"], g_["K3s_mB"] = K3S[y]["min_A"], K3S[y]["min_B"]
            g_["K3s_bind"] = (K3S[y]["bind_A"], K3S[y]["bind_B"])
            g_["K3s_nsc"] = K3S[y]["n_sc"]
        if y in TRPS:
            g_["TRP_mA"], g_["TRP_mB"] = TRPS[y]["max_A"], TRPS[y]["max_B"]
            g_["TRP_bind"] = (TRPS[y]["bind_A"], TRPS[y]["bind_B"])
        G[y] = g_
    for y in Rp7:  # K3 statistic equals the accepted evaluation's P (F.7)
        if G[y]["K3_P"] != P_star[y]:
            cf_add("bisection", -1, f"{cfg_id(y)} K3 P {G[y]['K3_P']} != accepted P {P_star[y]}", "SC_CENTRAL")
    GATE_NAMES = ["K1", "K1s", "K2", "K3", "K3s", "K4", "K5", "K6", "K7", "K8", "TRP", "G12", "G38", "CODE"]  # [I12] TRP

    def gate_pass(g: dict[str, Any], name: str, th: float) -> bool:
        return g[f"K1_{th}"] if name == "K1" else bool(g[name])

    def failing(g: dict[str, Any], th: float) -> list[str]:
        return [n for n in GATE_NAMES if not gate_pass(g, n, th)]

    def feas(Gd: dict[Combo, dict[str, Any]], th: float, drop: str | None = None) -> list[Combo]:
        return [y for y in members if all(gate_pass(Gd[y], n, th) for n in GATE_NAMES if n != drop)]

    def margin(g: dict[str, Any], name: str, th: float) -> str:
        if name == "K1":
            return (f"K1({th:.3f}) {'PASS' if g[f'K1_{th}'] else 'FAIL'} [a: {fmt(g['K1a_val'] - th if not math.isnan(g['K1a_val']) else math.nan)}"
                    f" (access {fmt(g['K1a_val'])}); b: {fmt(-g['K1b_lo'] if not math.isnan(g['K1b_lo']) else math.nan)}]")
        if name == "K1s":
            return f"K1s {'PASS' if g['K1s'] else 'FAIL'} {fmt(g['K1s_val'] - 0.90 if not math.isnan(g['K1s_val']) else math.nan)}"
        if name == "K2":
            return f"K2 {'PASS' if g['K2'] else 'FAIL'} {fmt(-g['K2_lo'] if not math.isnan(g['K2_lo']) else math.nan, 3)}"
        if name == "K3":
            m_ = "de minimis (tau* = 0)" if math.isinf(g["K3_m"]) else f"{fmt(g['K3_m'])} (P {fmt(g['K3_P'])})"
            return f"K3 {'PASS' if g['K3'] else 'FAIL'} {m_}"
        if name == "K4":
            ka, kb = g.get("K4cA"), g.get("K4cB")
            cnt = (f"; A {ka['c4']}/{ka['n']} (need {ka['need']}, margin over 0.80 {ka['margin']:+d}), "
                   f"B {kb['c4']}/{kb['n']} (need {kb['need']}, margin {kb['margin']:+d})") if ka else ""
            return (f"K4 {'PASS' if g['K4'] else 'FAIL'} {fmt(g['K4_share'] - 0.80, 3)} (median O1_alive ratio - 0.95 "
                    f"{fmt(g['K4_ratio'] - 0.95)}{cnt})")
        if name == "K3s":  # [I12]
            if "K3s_mA" not in g:
                return "K3s PASS (I_idx = 0, rg = 0: no fund-borne backfill, scope F.9)"
            return (f"K3s {'PASS' if g['K3s'] else 'FAIL'} [A {fmt(g['K3s_mA'] - 1.0, 3)} binding {g['K3s_bind'][0]}; B "
                    f"{fmt(g['K3s_mB'] - 1.0, 3)} binding {g['K3s_bind'][1]}; {g['K3s_nsc']}/20 ACT10 scenarios executed]")
        if name == "TRP":  # [I12]
            if "TRP_mA" not in g:
                return "TRP PASS (I_idx = 0, rg = 0: no fund-borne backfill, scope F.9)"
            return (f"TRP {'PASS' if g['TRP'] else 'FAIL'} [max median TR_pay A {fmt(g['TRP_mA'], 3)} ({g['TRP_bind'][0]}), B "
                    f"{fmt(g['TRP_mB'], 3)} ({g['TRP_bind'][1]}); cap 0.50]")
        if name == "K5":
            return f"K5 {'PASS' if g['K5'] else 'FAIL'} {fmt(-g['K5_lo'] if not math.isnan(g['K5_lo']) else math.nan, 2)}"
        if name in ("K6", "K7"):
            return f"{name} PASS pass (V = 0)"
        if name == "K8":
            k8c_80 = fmt(g["K8c_val"] - 0.80) if not math.isnan(g["K8c_val"]) else "undefined"
            return ("K8 " + ("PASS" if g["K8"] else "FAIL") + " [" + ", ".join(
                f"{s_} {fmt(g[s_ + '_val'] - K8_FLOOR[s_]) if not math.isnan(g[s_ + '_val']) else 'undefined'}"
                for s_ in ("K8a", "K8b", "K8c")) + f"; K8c vs 0.80 {k8c_80}]")
        if name == "G12":
            return (f"G12 {'PASS' if g['G12'] else 'FAIL'} {fmt(g['G12_min'])} (violations {len(g['G12_viol'])}/{g['G12_n']}"
                    f"{', UNTRUSTED S12' if g['S12_unt'] else ''})")
        if name == "G38":
            return (f"G38 {'PASS' if g['G38'] else 'FAIL'} [" + "; ".join(
                f"{sc38}: K1 clause {fmt(v['K1_m'])} ({'PASS' if v['K1'] else 'FAIL'}), J clause {v['J_m']} ({v['c']}/{v['n']}, "
                f"median J_ref difference {fmt(v['Jmed'])}; {'PASS' if v['J'] else 'FAIL'})" for sc38, v in g["G38_sc"].items()) + "]")
        return f"CODE {'PASS' if g['CODE'] else 'FAIL'} {g['CODE_n']} failed checks"

    # =================================================================== leader per theta [E06, E07]
    Jd = {y: an.Js("SC_CENTRAL", ex(y), seeds64) for y in members}
    mJ = {y: float(np.median(Jd[y])) for y in members}
    mO = {y: {o: an.med("SC_CENTRAL", ex(y), seeds64, o) for o in ("O1", "O2", "O3", "O4")} for y in members}

    def verdict_of(lo: float, hi: float) -> str:
        if hi < 0.0:
            return "IMPROVEMENT"
        if lo > 0.0:
            return "[SQ-PREFERRED]"
        return "[NO-SIGNIFICANT-GAIN]"

    def argmin(cands: list[Combo], score: dict[Combo, float]) -> Combo:
        return min(cands, key=lambda c: (score[c], lexkey(ex(c))))

    def leader(Gd: dict[Combo, dict[str, Any]], th: float, Jv: dict[Combo, np.ndarray]) -> dict[str, Any]:
        mj = {y: float(np.median(Jv[y])) for y in members}
        F_ = feas(Gd, th)
        out: dict[str, Any] = {"feas": F_}
        if not F_:
            out.update({"decision": "NO FEASIBLE POLICY", "x_star": None, "x_rec": None, "I": [], "verdict": None, "ci": None})
            return out
        xs_ = argmin(F_, mj)
        I_ = []
        for c in F_:
            _, lo_, hi_ = bootstrap_ci(Jv[c] - Jv[xs_])
            if lo_ <= 0.0 <= hi_:
                I_.append(c)
        mo2 = {c: an.med("SC_CENTRAL", ex(c), seeds64 if Jv is Jd else list(sAll), "O2") for c in I_}
        xr_ = min(I_, key=lambda c: (c[0], tau_star[c], mo2[c], lexkey(ex(c))))
        d_, lo_, hi_ = bootstrap_ci(Jv[xr_] - Jv[SQ])
        vd = verdict_of(lo_, hi_)
        out.update({"x_star": xs_, "I": I_, "x_rec": xr_, "verdict": vd, "ci": (d_, lo_, hi_),
                    "decision": pid_of(ex(xr_)) if vd == "IMPROVEMENT" else pid_of(SQ)})
        return out

    L = {th: leader(G, th, Jd) for th in THETAS}
    Jall = {y: an.Js("SC_CENTRAL", ex(y), list(sAll)) for y in members}
    Lall = {th: leader(Gall, th, Jall) for th in THETAS}

    def front_of(cands: list[Combo]) -> list[Combo]:
        if not cands:
            return []
        pts = np.array([[mO[c][o] for o in ("O1", "O2", "O3", "O4")] for c in cands])
        return [cands[i] for i in pareto_idx(pts)]

    PF = {th: front_of(L[th]["feas"]) for th in THETAS}
    PF_K1 = {th: front_of([y for y in members if G[y][f"K1_{th}"]]) for th in THETAS}
    PF_all = front_of(members)
    # ---- (7) K1 shadow prices
    Feas_mK1 = feas(G, 0.90, drop="K1")  # independent of theta
    sp: dict[float, dict[str, Any]] = {}
    for th in THETAS:
        F_ = L[th]["feas"]
        d: dict[str, Any] = {}
        if F_ and Feas_mK1:
            xs_, xm = argmin(F_, mJ), argmin(Feas_mK1, mJ)
            _, lo_, hi_ = bootstrap_ci(Jd[xm] - Jd[xs_])
            d["lam"] = (mJ[xs_] - mJ[xm], xs_, xm, lo_, hi_, xs_ != xm)
        else:
            d["lam"] = None
            d["lam_why"] = "Feas(theta) is empty" if not F_ else "Feas_-K1 is empty"
        k1set = [y for y in members if G[y][f"K1_{th}"]]
        if k1set:
            xa, xb = argmin(k1set, mJ), argmin(members, mJ)
            _, lo_, hi_ = bootstrap_ci(Jd[xb] - Jd[xa])
            d["lam0"] = (mJ[xa] - mJ[xb], xa, xb, lo_, hi_)
        else:
            d["lam0"] = None
        d["Jstar"] = mJ[argmin(F_, mJ)] if F_ else math.nan
        d["J0"] = mJ[argmin(k1set, mJ)] if k1set else math.nan
        sp[th] = d

    # =================================================================== robustness ranks [E07 (10)]
    def run_set(sc: str) -> list[Combo]:
        if sc in TIER_C_I1:
            return I1
        if sc in TIER_C_RP:
            return Rp7  # [F11] R7+
        if sc == "SC_COLLUSION":
            return CFP
        if sc == "SC_MCD_CUT_SIG20":
            return CFP + [SQ]
        return R7m  # [G06] ranks are over the R7 configurations

    RUNSET_NAME = {"SC_COLLUSION": "R7_cf+", "SC_MCD_CUT_SIG20": "H-set (R7_cf+ and SQ)"}

    def jref_seeds(sc: str) -> list[int]:
        return both(sc)[0]

    def scen_J(sc: str, y: Combo) -> np.ndarray:
        if sc in NO_SQ_SCENARIOS:
            return an.Js(sc, ex(y), jref_seeds(sc), ref_sc="SC_CENTRAL")
        return an.Js(sc, ex(y), cal[sc] if sc != "SC_CENTRAL" else seeds64)

    rank_cache: dict[tuple[str, Combo | None], dict[Combo, int]] = {}

    def rank(sc: str, y: Combo) -> tuple[int, int]:
        """[G06] rank over the R7 configurations of the scenario's run set, an RG1 member substituted for its rg = 0 twin."""
        rs = run_set(sc)
        sub = y if (y[12] == 1.0 and twin_rg0(y) in rs) else None
        if sub is not None:
            rs = [y if c == twin_rg0(y) else c for c in rs]
        ck = (sc, sub)
        if ck not in rank_cache:
            mj_ = {c: float(np.median(scen_J(sc, c))) for c in rs}
            order = sorted(rs, key=lambda c: (mj_[c], lexkey(ex(c))))
            rank_cache[ck] = {c: i + 1 for i, c in enumerate(order)}
        return rank_cache[ck].get(y, -1), len(rs)

    def robust(sc: str, y: Combo) -> bool:
        rk, n = rank(sc, y)
        return 0 < rk <= math.floor(0.25 * n)  # [H01] S-H11: 'top 25%' of 14 = rank <= 3 (never more lenient than 25%)

    RANK_SC = TIER_C_R + TIER_C_I1 + TIER_C_RP + ["SC_COLLUSION", "SC_MCD_CUT_SIG20"]

    # =================================================================== [DECISION], [K1 SWEEP], [K1 SHADOW PRICE]
    d90 = L[0.90]
    x_ref: list[Combo] = [d90["x_rec"]] if d90["feas"] else [T06, T07]  # [I14] fallback pair {T06, T07}
    sq_fail90 = failing(G[SQ], 0.90)
    if d90["feas"]:
        dtxt = (f"decision(0.90) = {d90['decision']} (x_rec(0.90) = {pid_of(ex(d90['x_rec']))}, verdict {d90['verdict']}, paired median "
                f"J(x_rec) - J(SQ) {fmt(d90['ci'][0])}, 90% CI [{fmt(d90['ci'][1])}, {fmt(d90['ci'][2])}])")
    else:
        dtxt = "decision(0.90) = NO FEASIBLE POLICY (Feas(0.90) is empty)"
    k4_sole = sq_fail90 == ["K4"]
    anomalies.append(smoke_tag + inv + f"[DECISION] {dtxt}{'; BLOCKED by [INVALID-INVARIANTS] (a [CODE] invariant failed)' if inv else ''}; "
                     f"SQ is {'feasible' if not sq_fail90 else 'not feasible (fails ' + ', '.join(sq_fail90) + ')'}"
                     f"{' [K4-SOLE-DRIVER]' if k4_sole else ''}; "
                     + ("the pareto_frontier entries are PF(0.90), the feasible non-dominated members."
                        if PF[0.90] else
                        "PF(0.90) is empty, so the pareto_frontier entries (PF_all over R10) are NOT feasible policies and NOT "
                        "recommended policies; they carry feasible_k1_0900 = 0.") + " No constraint or gate was dropped or relaxed."
                     + (" CLAIM-47 (release blocker) PASSES: Feas(0.90) is non-empty." if (d90["feas"] and not inv) else
                        " CLAIM-47 (release blocker) FAILS: Feas(0.90) is empty or [INVALID-INVARIANTS] is set, so iter_010 is left "
                        "UNSEALED (project owner's rule); the [INFEASIBILITY BOUNDARY] line is the diagnostic summary."))
    for th in THETAS:
        l_ = L[th]
        if l_["feas"]:
            body = (f"Feas = {[cfg_id(c) for c in l_['feas']]}; x* = {cfg_id(l_['x_star'])} (J~ {mJ[l_['x_star']]:.4f}); I = "
                    f"{[cfg_id(c) + ' ' + format(mJ[c], '.4f') for c in l_['I']]}; x_rec = {cfg_id(l_['x_rec'])} (J~ {mJ[l_['x_rec']]:.4f}); "
                    f"J(x_rec) - J(SQ) median {fmt(l_['ci'][0])} CI [{fmt(l_['ci'][1])}, {fmt(l_['ci'][2])}] -> {l_['verdict']}; "
                    f"decision {l_['decision']}{' (BLOCKED by [INVALID-INVARIANTS])' if inv else ''}")
        else:
            body = "Feas = empty; x*, I and x_rec undefined; decision NO FEASIBLE POLICY"
        anomalies.append(inv + f"[K1 SWEEP theta={th:.3f}] {body}; PF = {[cfg_id(c) for c in PF[th]] or 'empty'}; PF_K1 (NOT a "
                         f"feasible-policy frontier) = " + ("; ".join(f"{cfg_id(c)} (J~ {mJ[c]:.4f}; failing {failing(G[c], th)})"
                                                                     for c in PF_K1[th]) or "empty")
                         + f"; members passing K1(theta): {sum(G[y][f'K1_{th}'] for y in members)}/{len(members)}.")
    sp_parts = []
    for th in THETAS:
        d = sp[th]
        if d["lam"] is None:
            s1 = f"lambda_K1({th:.3f}) undefined ({d['lam_why']})"
        else:
            v_, xs_, xm, lo_, hi_, bnd = d["lam"]
            s1 = (f"lambda_K1({th:.3f}) = {v_:.4f} (USD {250 * v_:.1f}/hh-month; x* {cfg_id(xs_)}, x*_-K1 {cfg_id(xm)}, CI of "
                  f"J(x*_-K1) - J(x*) [{fmt(lo_)}, {fmt(hi_)}], {'BINDING' if bnd else 'not binding'})")
        if d["lam0"] is None:
            s2 = f"lambda0_K1({th:.3f}) undefined (no member passes K1({th:.3f}))"
        else:
            v_, xa, xb, lo_, hi_ = d["lam0"]
            s2 = (f"lambda0_K1({th:.3f}) = {v_:.4f} (USD {250 * v_:.1f}; argmin over K1 set {cfg_id(xa)}, over R10 {cfg_id(xb)}, CI of "
                  f"J({cfg_id(xb)}) - J({cfg_id(xa)}) [{fmt(lo_)}, {fmt(hi_)}])")
        sp_parts.append(s1 + "; " + s2)
    mu_parts = []
    for a_, b_ in zip(THETAS[:-1], THETAS[1:]):
        mu = (sp[b_]["Jstar"] - sp[a_]["Jstar"]) / (100.0 * (b_ - a_))
        mu0 = (sp[b_]["J0"] - sp[a_]["J0"]) / (100.0 * (b_ - a_))
        mu_parts.append(f"mu({a_:.3f}, {b_:.3f}) {fmt(mu) if not math.isnan(mu) else 'undefined (a J* is undefined)'}"
                        f"{'' if math.isnan(mu) else f' (USD {250 * mu:.2f})'}; mu0 {fmt(mu0) if not math.isnan(mu0) else 'undefined'}"
                        f"{'' if math.isnan(mu0) else f' (USD {250 * mu0:.2f})'} J per access point")
    anomalies.append(inv + "[K1 SHADOW PRICE] Feas_-K1 = " + str([cfg_id(c) for c in Feas_mK1] or "empty") + "; " + " | ".join(sp_parts)
                     + " | " + "; ".join(mu_parts) + "; iter_005 value for comparison: 0.4081 (K1 at 0.90, after relaxation, x*_-K1 = SQ).")

    # =================================================================== [INFEASIBILITY BOUNDARY]
    fails90 = {y: failing(G[y], 0.90) for y in members}
    mincnt = min(len(v) for v in fails90.values())
    single = {n: [cfg_id(y) for y in members if fails90[y] == [n]] for n in GATE_NAMES}
    per_gate = {n: sum(1 for y in members if n in fails90[y]) for n in GATE_NAMES}
    only_k1 = {th: [cfg_id(y) for y in members if failing(G[y], th) == ["K1"]] for th in THETAS}
    blockers = [n for n in GATE_NAMES if per_gate[n] == len(members)]
    summary = (f"every member fails {', '.join(blockers)}" if blockers else
               "no single gate blocks every member; each member fails the gates listed in (i)")
    anomalies.append(inv + "[INFEASIBILITY BOUNDARY] (i) per member at theta 0.90: " + " | ".join(
        f"{cfg_id(y)}: {len(fails90[y])} failing [" + "; ".join(margin(G[y], n, 0.90) for n in fails90[y]) + "]" for y in members)
        + f" (ii) minimum count of failing gates {mincnt}, attained by {[cfg_id(y) for y in members if len(fails90[y]) == mincnt]}"
        + " (iii) single-gate blockers: " + ("; ".join(f"{n}: {v} ({'; '.join(margin(G[y], n, 0.90) for y in members if cfg_id(y) in v)})"
                                                     for n, v in single.items() if v) or "none")
        + " (iv) members failing each gate: " + ", ".join(f"{n} {per_gate[n]}/{len(members)}" for n in GATE_NAMES)
        + " (v) members failing only K1(theta): " + "; ".join(f"{th:.3f}: {only_k1[th] or 'none'}" for th in THETAS)
        + f" (vi) summary: {summary}" + ("; Feas(theta) is empty at every theta" if all(not L[th]["feas"] for th in THETAS) else "")
        + " (vii) per member, gates failing at theta 0.90 apart from G12 and G38: " + "; ".join(
            f"{cfg_id(y)} {[n for n in fails90[y] if n not in ('G12', 'G38')] or 'none'}" for y in members)
        + f"; members failing only G12 and/or G38: {[cfg_id(y) for y in members if fails90[y] and set(fails90[y]) <= {'G12', 'G38'}] or 'none'}"
        # [G13] (viii) gate movability: ranges of the G12 and K1s margins over R8, whether any member differs from SQ, and each RG1
        #   member's K1s/K8 margins beside its twin's
        + "; (viii) gate movability: G12 margin (min J_ref(PANDEMIC) - J_ref(CENTRAL)) range ["
        + f"{fmt(min(G[y]['G12_min'] for y in members))}, {fmt(max(G[y]['G12_min'] for y in members))}] (SQ {fmt(G[SQ]['G12_min'])}; "
        + f"members differing from SQ: {sum(1 for y in members if G[y]['G12_min'] != G[SQ]['G12_min'])}/{len(members)}), K1s margin range ["
        + f"{fmt(min(G[y]['K1s_val'] for y in members) - 0.90)}, {fmt(max(G[y]['K1s_val'] for y in members) - 0.90)}] (SQ "
        + f"{fmt(G[SQ]['K1s_val'] - 0.90)}; members differing from SQ: "
        + f"{sum(1 for y in members if G[y]['K1s_val'] != G[SQ]['K1s_val'])}/{len(members)}); RV10 vs base: " + ("; ".join(
            f"{cfg_id(yg)} K1s {fmt(G[yg]['K1s_val'] - 0.90)} vs {fmt(G[twin_rg0(yg)]['K1s_val'] - 0.90)}, "
            + ", ".join(f"{n_} {fmt(G[yg][n_ + '_val'] - K8_FLOOR[n_])} vs {fmt(G[twin_rg0(yg)][n_ + '_val'] - K8_FLOOR[n_])}"
                        for n_ in ("K8a", "K8b", "K8c")) for yg in RVm) or "none")
        + "; (ix) K3s and TRP per member in scope: " + "; ".join(
            f"{cfg_id(y)} K3s min p25 A/B {fmt(G[y].get('K3s_mA', math.nan), 3)}/{fmt(G[y].get('K3s_mB', math.nan), 3)} binding "
            f"{G[y].get('K3s_bind', ('-', '-'))[0]}, TRP max median A/B {fmt(G[y].get('TRP_mA', math.nan), 3)}/"
            f"{fmt(G[y].get('TRP_mB', math.nan), 3)}" for y in members if y in K3S)
        + "; open exposures of the DEFERRED keys (F.19; their exposure is not part of any gate in iter_010): need-based access floor, "
          "credit ramp-in, cash-profit bandit, case-mix upcoding, additionality, vendor hold-up, shadow-index padding.")
    # [G09] informational lines (decide nothing; read by no gate, claim verdict, leader rule or the seal)
    st_gates = [n for n in GATE_NAMES if n not in ("K1s", "K8")]
    st_pass = [y for y in members if all(gate_pass(G[y], n, 0.90) for n in st_gates) and G[y]["K8a"] and G[y]["K8b"]]
    st_block = {y: [n for n in st_gates if not gate_pass(G[y], n, 0.90)] + [n for n in ("K8a", "K8b") if not G[y][n]]
                for y in members if y not in st_pass}
    anomalies.append("[STRESS READING K1s/K8c] informational only; K1s and K8c remain feasibility gates in iter_010. Members that "
                     "would pass every Feas(0.90) gate if K1s and K8c were reported stress results (K8a and K8b still required): "
                     + ("; ".join(f"{cfg_id(y)} (K1s margin {fmt(G[y]['K1s_val'] - 0.90)}, K8c margin {fmt(G[y]['K8c_val'] - 0.75)})"
                                  for y in st_pass) or "none")
                     + "; members that would remain blocked, by gate: "
                     + "; ".join(f"{cfg_id(y)} {v}" for y, v in st_block.items()) + ".")
    pre_parts = []
    improves_sq: dict[Combo, bool] = {}
    for y in members:
        d_, lo_, hi_ = bootstrap_ci(Jd[y] - Jd[SQ]) if y != SQ else (0.0, 0.0, 0.0)
        improves_sq[y] = bool(y != SQ and hi_ < 0.0)
        pre_parts.append(f"{cfg_id(y)} {fmt(d_)} [{fmt(lo_)}, {fmt(hi_)}] improves on SQ {'yes' if improves_sq[y] else 'no'}, "
                         f"Feas(0.90) {'yes' if y in L[0.90]['feas'] else 'no'}")
    anomalies.append("[SQ PRECONDITION] informational only (red team iter_007 finding 1): paired median and 90% CI of J(x) - J(SQ) in "
                     f"SC_CENTRAL over S_B ({len(seeds64)} seeds) per member: " + "; ".join(pre_parts) + ".")
    for y in members:
        anomalies.append(inv + f"[MEMBER-GATES {cfg_id(y)}] {MI[y]} tau* {format(tau_star[y], '.6g')}: "
                         + "; ".join(margin(G[y], n, 0.90) for n in GATE_NAMES)
                         + "; K1 by theta " + ", ".join(f"{th:.3f} {'PASS' if G[y][f'K1_{th}'] else 'FAIL'}" for th in THETAS)
                         + "; passes every gate: " + ", ".join(f"{th:.3f} {'yes' if not failing(G[y], th) else 'no'}" for th in THETAS)
                         + f"; access_sd0 SC_CENTRAL {fmt(an.med('SC_CENTRAL', ex(y), seeds64, 'access_sd0'))} (CLAIM-35, not part of K8); "
                         f"top z_h quintile access SC_MCD_CUT {fmt(an.med('SC_MCD_CUT', ex(y), cal['SC_MCD_CUT'], 'access_ztop'))} "
                         f"(reported, not enforced).")

    # =================================================================== [TAU BISECTION] [F05]
    sh_p25_at = {}

    def p25_ci(fa: np.ndarray) -> tuple[float, float]:
        """Bootstrap 90% CI of the p25 FA over S_B (B = 2000, numpy.random.default_rng(7))."""
        a_ = np.where(np.isinf(np.asarray(fa, dtype=np.float64)), 1e9, np.asarray(fa, dtype=np.float64))
        rng = np.random.default_rng(7)
        idx = rng.integers(0, len(a_), size=(2000, len(a_)))
        st_ = np.quantile(a_[idx], 0.25, axis=1, method="linear")
        lo_, hi_ = np.percentile(st_, [5, 95])
        return float(lo_), float(hi_)

    p_all: dict[Combo, float] = {}
    p_ci: dict[Combo, tuple[float, float]] = {}
    for y in Rp7:
        xs = with_tau(y, tau_star[y])
        p_ci[y] = p25_ci(an.vals("SC_CENTRAL", xs, seeds64, "FA"))
        p_all[y] = q_fa(an.vals("SC_CENTRAL", xs, list(sAll), "FA"), 0.25)
        if not (1.0 <= p_all[y] <= 1.5):
            flags[y].append("[K3-CALIBRATION-SENSITIVE]")
    for y in members:
        if y in Rp:
            if y in sh_arrays:  # anchors (T02, T03) have no Tier A0 runs, so no shadow
                S1, S2, FO = sh_arrays[y]
                sh_p25_at[y] = q_fa(shfa(tau_star[y], S1, S2, FO), 0.25)
            else:
                sh_p25_at[y] = math.nan
            tr = tr_info[y]
            pst = P_star[y]
            info = next(e for e in tr if e["tau"] == tau_star[y])
            k3s = "PASS" if G[y]["K3"] else "FAIL"
            stop = "IN-BAND" if "[IN-BAND]" in flags[y] else "fallback"
            anomalies.append(f"[TAU BISECTION {cfg_id(y)}] {MI[y]} "
                             + (f"anchor, single evaluation at W(y) = iter_009 tau* {format(W10[y], '.6g')}" if y in W10 else
                                f"I08 rule from tau_sh {format(tau_sh[y], '.6g')} (closed-form shadow for P* = 1.25 on its 16 Tier A0 runs)")
                             + "; trace "
                             + "; ".join(f"{i + 1}: tau {format(e['tau'], '.6g')} P {e['P']:.4f} (p10 {fmt(e['p10'], 3)}, median "
                                         f"{fmt(e['med'], 3)}, median J {e['J']:.4f})" for i, e in enumerate(tr))
                             + f"; n_eval {len(tr)}; stop status {stop}; tau* {format(tau_star[y], '.6g')}, P(tau*) {pst:.4f} "
                             f"(bootstrap 90% CI [{p_ci[y][0]:.4f}, {p_ci[y][1]:.4f}]; p10 {fmt(info['p10'], 3)}, median "
                             f"{fmt(info['med'], 3)}); all-seed P (101..164) {fmt(p_all[y])}; interior band [1.15, 1.40] "
                             f"{'yes' if AB_LO <= pst <= AB_HI else 'no'}; K3 {k3s}, margin {fmt(G[y]['K3_m'])}; shadow p25 at tau* "
                             f"{fmt(sh_p25_at[y], 3)}, shadow/realized {fmt(sh_p25_at[y] / pst if pst > 0 else math.nan, 3)}; flags "
                             f"{' '.join(flags[y]) or 'none'}; S_B {len(seeds64)} seeds{' (UNTRUSTED: all)' if untB else ''}; "
                             + (f"iter_009 P(tau*) {P10_REF[y]}, reproduced {'yes' if p7_repro.get(y) else 'no'} [I08]." if y in P10_REF
                                else "[I08]."))
        elif y in RGm or y in RVm:
            continue  # [I09] one line for RV10 below
        else:
            anomalies.append(f"[TAU BISECTION {cfg_id(y)}] de minimis: median FundOut/(N_h x 120) over the {len(seedsA0)} calibrated A0 "
                             f"seeds = {demin_val[y]:.6g} < 0.01 USD per household-month -> tau* = 0, n_eval = 0 (de minimis; seeds 101..116 "
                             f"reuse Tier A0).")

    # =================================================================== iter_008 objective and comparison reports [G01-G13]
    new7: list[str] = []
    if RGm:
        new7.append("[TAU BISECTION RG1] " + "; ".join(f"{cfg_id(yg)}: tau* = twin's tau* {format(tau_star[yg], '.6g')}, not bisected"
                                                       for yg in RGm) + " (D.5, D.7; K3 from the twin's Tier B).")
    if RVm:
        new7.append("[TAU BISECTION RV10] " + "; ".join(f"{MI[z]} {cfg_id(z)} tau* = base's tau* {format(tau_star[z], '.6g')}, not "
                                                        f"bisected; s* = {format(s_star[z], '.6g')} (Tier S)" for z in RVm)
                    + " (F.6, F.8; K3 from the base's Tier B; CLAIM-24 does not cover RV10).")
    PAIRS8 = [(pu_, pr_) for pu_ in (0.0, 23.18, 39.64, PU0) for pr_ in (0.0, PR_REPL)]  # [G05]

    def jfun(pp: tuple[float, float] | None) -> Any:
        """J at (p_u, p_r) (None = J_007; (45.24, 23.18) = the deciding J)."""
        if pp is None:
            return lambda sc, c, s, ref_sc=None: an.J007(sc, c, s, ref_sc=ref_sc)
        if pp == (PU0, PR_REPL):
            return lambda sc, c, s, ref_sc=None: an.J(sc, c, s, ref_sc=ref_sc)
        return lambda sc, c, s, ref_sc=None, pp=pp: an.Jp(sc, c, s, pp[0], pp[1], ref_sc=ref_sc)

    nonp_ok = {y: all(gate_pass(G[y], n, 0.90) for n in GATE_NAMES if n not in ("G12", "G38")) for y in members}

    def sens_of(pp: tuple[float, float] | None) -> dict[str, Any]:
        jf = jfun(pp)
        v12 = {y: sum(1 for s in G[y]["S12"] if jf("SC_PANDEMIC", ex(y), s, "SC_CENTRAL") < jf("SC_CENTRAL", ex(y), s))
               for y in members}
        j38ok = {sc38: {y: sum(1 for s in G[y]["G38_sc"][sc38]["S"] if jf(sc38, ex(y), s, "SC_CENTRAL") >= jf("SC_CENTRAL", ex(y), s))
                        >= G[y]["G38_sc"][sc38]["n"] // 2 + 1 for y in members} for sc38 in AUTH_SCS}
        g12 = {y: v12[y] == 0 for y in members}
        g38 = {y: G[y]["G38_K1"] and all(j38ok[sc38][y] for sc38 in AUTH_SCS) for y in members}
        fz = [y for y in members if nonp_ok[y] and g12[y] and g38[y]]
        mj_ = {y: float(np.median([jf("SC_CENTRAL", ex(y), s) for s in seeds64])) for y in members}
        order = sorted(R7m, key=lambda c: (mj_[c], lexkey(ex(c))))
        return {"v12": v12, "j38": {sc38: sum(j38ok[sc38].values()) for sc38 in AUTH_SCS}, "g12": sum(g12.values()),
                "g38": sum(g38.values()), "feas": fz, "mj": mj_, "order": order,
                "argmin": min(members, key=lambda c: (mj_[c], lexkey(ex(c)))),
                "argmin_feas": min(fz, key=lambda c: (mj_[c], lexkey(ex(c)))) if fz else None}

    SENS = {pp: sens_of(pp) for pp in PAIRS8}
    sens007 = sens_of(None)

    def ab_of(sc: str, y: Combo, s: int) -> tuple[float, float]:
        """[G05] affine numerator N_s(p) = a + b*p of d_s(p) = J_ref(x, sc, s; p) - J_ref(x, SC_CENTRAL, s; p) at p_r = 23.18."""
        x_, c_, q_ = an.r(sc, ex(y), s), an.r("SC_CENTRAL", ex(y), s), an.r("SC_CENTRAL", SQ, s)
        A = (0.40 * (x_["O1"] - c_["O1"]) / q_["O1"] + 0.20 * (x_["O3"] - c_["O3"]) / max(q_["O3"], 0.01)
             + 0.20 * (x_["O4"] - c_["O4"]) / max(q_["O4"], 1e-6))
        q0, q1 = q_["O2_pub"] + q_["O2_repl"], q_["O2_shadow"] / PU0
        e0 = (x_["O2_pub"] + x_["O2_repl"]) - (c_["O2_pub"] + c_["O2_repl"])
        e1 = (x_["O2_shadow"] - c_["O2_shadow"]) / PU0
        return A * q0 + 0.20 * e0, A * q1 + 0.20 * e1

    def p_be(sc: str, y: Combo, seeds: list[int], need: int) -> str:
        abl = [ab_of(sc, y, s) for s in seeds]
        Q = {0.0} | {-a_ / b_ for a_, b_ in abl if b_ != 0.0 and 0.0 <= -a_ / b_ <= PU0}
        for q_ in sorted(Q):  # the clause evaluated exactly at q (J at (q, 23.18)); 1e-12 tolerance at a root (question 1)
            cnt = sum(1 for s in seeds if an.Jp(sc, ex(y), s, q_, ref_sc="SC_CENTRAL") - an.Jp("SC_CENTRAL", ex(y), s, q_) >= -1e-12)
            if cnt >= need:
                return f"{q_:.2f}"
        return "none in [0, 45.24]"

    pbe12 = {y: p_be("SC_PANDEMIC", y, G[y]["S12"], len(G[y]["S12"])) for y in members}
    pbe38 = {sc38: {y: p_be(sc38, y, G[y]["G38_sc"][sc38]["S"], G[y]["G38_sc"][sc38]["n"] // 2 + 1) for y in members}
             for sc38 in AUTH_SCS}
    # ---- [J COMPONENTS] and [J SEED VARIANCE]
    JC_KEYS = ("O1", "O2", "O2_pub", "O2_shadow", "O2_repl", "UNphm", "RHphm", "O2_alive", "O2_007", "O3", "O4", "O4_007")
    sv_parts = []
    for y in members:
        x = ex(y)
        jj, j7 = an.Js("SC_CENTRAL", x, seeds64), np.array([an.J007("SC_CENTRAL", x, s) for s in seeds64])
        new7.append(f"[J COMPONENTS {cfg_id(y)}] SC_CENTRAL ({len(seeds64)} seeds) median|p90: "
                    + ", ".join(f"{k_} {fmt(an.med('SC_CENTRAL', x, seeds64, k_))}|"
                                f"{fmt(float(np.nanpercentile(an.vals('SC_CENTRAL', x, seeds64, k_), 90)))}" for k_ in JC_KEYS)
                    + f", J {np.median(jj):.4f}|{np.percentile(jj, 90):.4f}, J_007 {np.median(j7):.4f}|{np.percentile(j7, 90):.4f}.")
        terms = []
        for s in seeds64:
            x_, q_ = an.r("SC_CENTRAL", x, s), an.r("SC_CENTRAL", SQ, s)
            terms.append((0.40 * x_["O1"] / q_["O1"], 0.20 * x_["O2"] / max(q_["O2"], 1.0), 0.20 * x_["O3"] / max(q_["O3"], 0.01),
                          0.20 * x_["O4"] / max(q_["O4"], 1e-6)))
        tm = np.array(terms)
        spr = np.percentile(tm, 90, axis=0) - np.median(tm, axis=0)
        sv_parts.append(f"{cfg_id(y)} O1 {spr[0]:.4f}, O2 {spr[1]:.4f}, O3 {spr[2]:.4f}, O4 {spr[3]:.4f}, J "
                        f"{np.percentile(jj, 90) - np.median(jj):.4f}")
    new7.append("[J SEED VARIANCE] p90 - median over S_B (SC_CENTRAL) of 0.40*O1/O1_SQ, 0.20*O2/O2_SQ, 0.20*O3/O3_SQ, 0.20*O4/O4_SQ "
                "and J per member: " + "; ".join(sv_parts) + ".")
    # ---- [PD MATCH] (fallback statistics over all runs) and [PD PAIR] per run set
    nd_ = max(pd_tot["n"], 1)
    new7.append(f"[PD MATCH] all counted runs (the D.4 fallback (F) statistics): {pd_tot['n']} cohort deaths; share matched at level "
                "j=4..0 " + ", ".join(f"{j_}: {pd_tot['lvl'][j_] / nd_:.4f}" for j_ in (4, 3, 2, 1, 0))
                + f"; minimum |S_h| {pd_tot['min_S']}; carry-forward months {pd_tot['carry']}; [PD-FALLBACK-006] count {pd_tot['fallback']}.")
    pp_parts = []
    for lab_, filt in (("SC_CENTRAL runs", lambda r_: r_["sc"] == "SC_CENTRAL"),
                       ("pairable runs (seeds 101..116)", lambda r_: r_["sc"] in PAIR_SCS and r_["raas"] and r_["seed"] in SEEDS_A),
                       ("other runs", lambda r_: r_["sc"] != "SC_CENTRAL" and not (r_["sc"] in PAIR_SCS and r_["raas"] and r_["seed"] in SEEDS_A))):
        rr_ = [r_ for r_ in all_runs if filt(r_)]
        mo = np.sum([r_["pd8_months"] for r_ in rr_], axis=0) if rr_ else np.zeros(4)
        tot_ = max(float(mo.sum()), 1.0)
        pp_parts.append(f"{lab_} ({len(rr_)} runs): post-death months P1 {int(mo[0])} ({mo[0] / tot_:.4f}), P2 {int(mo[1])} "
                        f"({mo[1] / tot_:.4f}), P3 {int(mo[2])} ({mo[2] / tot_:.4f}), (F) {int(mo[3])} ({mo[3] / tot_:.4f}); "
                        f"[PD-NOPAIR] {sum(r_['pd8_nopair'] for r_ in rr_)}")
    new7.append("[PD PAIR] " + " | ".join(pp_parts) + f"; peak pair-cache disk use {peak_disk[0] / 1e9:.2f} GB.")
    # ---- [CLAIM-12 DECOMPOSITION <config id>] for each R7 configuration (medians over S12, USD per household-month)
    DEC_KEYS = ("excess_pub", "excess_sh", "excess_rc", "surv_pub", "surv_sh", "surv_rc", "avert_pub", "avert_sh", "avert_rc",
                "bothdead_pub", "bothdead_sh", "bothdead_rc", "cens_pub", "cens_sh", "cens_rc")
    for y in R7m:
        x = ex(y)
        S12 = G[y]["S12"]
        dvals = {k_: [] for k_ in DEC_KEYS}
        jc, resid = [], []
        for s in S12:
            a_, b_, q_ = an.r("SC_PANDEMIC", x, s), an.r("SC_CENTRAL", x, s), an.r("SC_CENTRAL", SQ, s)
            dd = a_.get("dec12") or {}
            for k_ in DEC_KEYS:
                dvals[k_].append(dd.get(k_, math.nan))
            resid.append((a_["O2"] - b_["O2"]) - sum(dd.get(k_, 0.0) for k_ in DEC_KEYS))
            jc.append((0.40 * (a_["O1"] - b_["O1"]) / q_["O1"], 0.20 * (a_["O2"] - b_["O2"]) / max(q_["O2"], 1.0),
                       0.20 * (a_["O3"] - b_["O3"]) / max(q_["O3"], 0.01), 0.20 * (a_["O4"] - b_["O4"]) / max(q_["O4"], 1e-6)))
        med = {k_: float(np.nanmedian(v)) if not np.all(np.isnan(v)) else math.nan for k_, v in dvals.items()}
        jm = np.median(np.array(jc), axis=0)
        new7.append(f"[CLAIM-12 DECOMPOSITION {cfg_id(y)}] SC_PANDEMIC - SC_CENTRAL over S12 ({len(S12)} seeds), medians in USD per "
                    f"household-month: (i) excess-death months (P3 only) pub/sh/rc {fmt(med['excess_pub'], 2)}/{fmt(med['excess_sh'], 2)}/"
                    f"{fmt(med['excess_rc'], 2)}; (ii) survivors alive in both: outlay {fmt(med['surv_pub'], 2)}, unmet shadow "
                    f"{fmt(med['surv_sh'], 2)}, replacement {fmt(med['surv_rc'], 2)}; (iii) averted deaths pub/sh/rc "
                    f"{fmt(med['avert_pub'], 2)}/{fmt(med['avert_sh'], 2)}/{fmt(med['avert_rc'], 2)}; (iv) both dead "
                    f"{fmt(med['bothdead_pub'] + med['bothdead_sh'] + med['bothdead_rc'], 2)} (0 by construction); censored months "
                    f"{fmt(med['cens_pub'] + med['cens_sh'] + med['cens_rc'], 2)}; residual outside member charges (ExtPub, clawbacks) "
                    f"{fmt(float(np.median(resid)), 2)}; J contributions 0.40*dO1/O1_SQ {jm[0]:+.4f}, 0.20*dO2/O2_SQ {jm[1]:+.4f}, "
                    f"0.20*dO3/O3_SQ {jm[2]:+.4f}, 0.20*dO4/O4_SQ {jm[3]:+.4f}; violations {len(G[y]['G12_viol'])}/{G[y]['G12_n']}.")
    # ---- [SHADOW PRICE SENSITIVITY]
    rk_ref = {c: i for i, c in enumerate(SENS[(PU0, PR_REPL)]["order"])}
    for pp in PAIRS8:
        d_ = SENS[pp]
        rkp = [d_["order"].index(c) for c in R7m]
        rho = float(spearmanr(rkp, [rk_ref[c] for c in R7m]).correlation) if len(R7m) > 2 else math.nan
        new7.append(f"[SHADOW PRICE SENSITIVITY p_u={pp[0]:g} p_r={pp[1]:g}] CLAIM-12 violations {sum(d_['v12'].values())} (members "
                    f"passing {d_['g12']}/{len(members)}); CLAIM-38 J clause members passing "
                    + ", ".join(f"{sc38} {d_['j38'][sc38]}/{len(members)}" for sc38 in AUTH_SCS)
                    + f"; G12 {d_['g12']}, G38 {d_['g38']}, Feas(0.90) {len(d_['feas'])} {[cfg_id(c) for c in d_['feas']] or ''}; argmin "
                    f"median J over R10 {cfg_id(d_['argmin'])} ({d_['mj'][d_['argmin']]:.4f}); argmin over Feas "
                    f"{cfg_id(d_['argmin_feas']) if d_['argmin_feas'] else 'undefined (Feas empty)'}; rank order of the R7 "
                    f"configurations {[cfg_id(c) for c in d_['order']]}; Spearman vs (45.24, 23.18) {fmt(rho)}.")
    new7.append("[SHADOW PRICE SENSITIVITY break-even] p_u at p_r = 23.18: p_be12 / p_be38(SC_AUTH_CUT) / p_be38(SC_AUTH_CUT95) per "
                "member: " + "; ".join(f"{cfg_id(y)} {pbe12[y]} / {pbe38['SC_AUTH_CUT'][y]} / {pbe38['SC_AUTH_CUT95'][y]}" for y in members)
                + f"; J_007 (iter_007 objective): CLAIM-12 violations {sum(sens007['v12'].values())}, CLAIM-38 J clause "
                + ", ".join(f"{sc38} {sens007['j38'][sc38]}/{len(members)}" for sc38 in AUTH_SCS) + ".")
    # ---- [AUTH CUT <scenario>]
    for sc38 in AUTH_SCS:
        parts = []
        for y in members:
            x = ex(y)
            S_ = G[y]["G38_sc"][sc38]["S"]
            dj = np.array([an.J(sc38, x, s, ref_sc="SC_CENTRAL") - an.J("SC_CENTRAL", x, s) for s in S_])
            comp = []
            for s in S_:
                a_, b_, q_ = an.r(sc38, x, s), an.r("SC_CENTRAL", x, s), an.r("SC_CENTRAL", SQ, s)
                o2q = max(q_["O2"], 1.0)
                comp.append((0.40 * (a_["O1"] - b_["O1"]) / q_["O1"], 0.20 * (a_["O2_pub"] - b_["O2_pub"]) / o2q,
                             0.20 * (a_["O2_shadow"] - b_["O2_shadow"]) / o2q, 0.20 * (a_["O2_repl"] - b_["O2_repl"]) / o2q,
                             0.20 * (a_["O3"] - b_["O3"]) / max(q_["O3"], 0.01), 0.20 * (a_["O4"] - b_["O4"]) / max(q_["O4"], 1e-6)))
            cm = np.median(np.array(comp), axis=0)
            parts.append(f"{cfg_id(y)}: access {fmt(an.med(sc38, x, S_, 'access'))} (CENTRAL {fmt(an.med('SC_CENTRAL', x, S_, 'access'))}), "
                         f"access_auth {fmt(an.med(sc38, x, S_, 'access_auth'))} ({fmt(an.med('SC_CENTRAL', x, S_, 'access_auth'))}), "
                         f"drift {fmt(an.med(sc38, x, S_, 'auth_drift'), 3)}; median J_ref diff {fmt(float(np.median(dj)))} = dO1 "
                         f"{cm[0]:+.4f}, dO2_pub {cm[1]:+.4f}, dO2_shadow {cm[2]:+.4f}, dO2_repl {cm[3]:+.4f}, dO3 {cm[4]:+.4f}, dO4 "
                         f"{cm[5]:+.4f} (component medians, SC_CENTRAL SQ normalizers); UNphm {fmt(an.med(sc38, x, S_, 'UNphm'), 3)} vs "
                         f"{fmt(an.med('SC_CENTRAL', x, S_, 'UNphm'), 3)}; RHphm {fmt(an.med(sc38, x, S_, 'RHphm'), 3)} vs "
                         f"{fmt(an.med('SC_CENTRAL', x, S_, 'RHphm'), 3)}")
        new7.append(f"[AUTH CUT {sc38}] M_auth {'0.85' if sc38 == 'SC_AUTH_CUT' else '0.95'} from t = 60; seeds S38 "
                    f"({G[SQ]['G38_sc'][sc38]['n']}): " + " | ".join(parts) + ".")
    # ---- [RATE GAP <config id>] for each RG1 and RV9 member and every executed activating scenario [G04, G13, H16]
    rg_lines: dict[Combo, dict[str, dict[str, Any]]] = {}
    for yg in RGm + RVm:
        y0 = twin_rg0(yg)
        xg, x0 = ex(yg), ex(y0)
        parts = []
        rg_lines[yg] = {}
        for sc in ACT10:
            ss = cal[sc]
            if not all(an.has(sc, xg, s) and an.has(sc, x0, s) for s in ss):
                continue
            ref_ = None if all(an.has(sc, SQ, s) for s in ss) else "SC_CENTRAL"  # J_ref where SQ has no run in sc
            jg, j0 = an.Js(sc, xg, ss, ref_sc=ref_), an.Js(sc, x0, ss, ref_sc=ref_)
            d_, lo_, hi_ = bootstrap_ci(jg - j0)
            trs = []
            for s in ss:
                saving = an.r("SC_CENTRAL", x0, s)["medbase_sum"] - an.r(sc, x0, s)["medbase_sum"]
                trs.append(an.r(sc, xg, s)["rg_sum"] / saving if saving > 0 else math.nan)
            tr_ok = [v for v in trs if not math.isnan(v)]
            tr_txt = fmt(float(np.median(tr_ok)), 3) if tr_ok else "undefined (saving <= 0)"

            def mp9(c_: Combo, k_: str, ss: list[int] = ss, sc: str = sc) -> str:
                v = an.vals(sc, c_, ss, k_)
                return f"{fmt(float(np.nanmedian(v)))}|{fmt(float(np.nanpercentile(v, 90)))}"

            rg_lines[yg][sc] = {"dJ": (d_, lo_, hi_), "TR": tr_txt}
            path = ""
            if sc == "SC_IDX_SUSPEND_CUT":
                path = (f"; access before/after t = 60 member {fmt(an.med(sc, xg, ss, 'access_pre60'))}/"
                        f"{fmt(an.med(sc, xg, ss, 'access_post60'))}, twin {fmt(an.med(sc, x0, ss, 'access_pre60'))}/"
                        f"{fmt(an.med(sc, x0, ss, 'access_post60'))}")
            parts.append(f"{sc} ({len(ss)} seeds{'; RG-REUSE' if (yg[3] == 0.0 and sc in TIER_G_I1) else ''}): access {mp9(xg, 'access')} vs "
                         f"twin {mp9(x0, 'access')}, access_sd0 {mp9(xg, 'access_sd0')} vs {mp9(x0, 'access_sd0')}, J "
                         f"{fmt(float(np.median(jg)))}|{fmt(float(np.percentile(jg, 90)))} vs {fmt(float(np.median(j0)))}|"
                         f"{fmt(float(np.percentile(j0, 90)))}; paired J(y^g) - J(y) {fmt(d_)} [{fmt(lo_)}, {fmt(hi_)}]; median gp_t over "
                         f"active months {fmt(an.med(sc, xg, ss, 'gp_mean_active'), 3)} USD/h; share of active agency Medicaid hours at "
                         f"0.30*rbu {fmt(an.med(sc, xg, ss, 'rg_atcap_share'))}; RG {fmt(an.med(sc, xg, ss, 'rg_phm'), 3)} USD/hh-month; "
                         f"p25 FA {fmt(q_fa(an.vals(sc, xg, ss, 'FA'), 0.25), 3)} (twin {fmt(q_fa(an.vals(sc, x0, ss, 'FA'), 0.25), 3)}); "
                         f"backstop G {fmt(an.med(sc, xg, ss, 'g_backstop_phm'), 3)} USD/hh-month; TR {tr_txt}{path}")
        new7.append(f"[RATE GAP {cfg_id(yg)}] {pid_of(xg)} vs twin {pid_of(x0)}: " + " | ".join(parts)
                    + ". TR > 1 means the fund backfills more than the payer saves (CH15 proxy; payer exogenous, decides nothing).")
    # ---- [COMPARISON C12 <scenario>] [G07]
    C12m = list(members)  # [I16] [COMPARISON R10] replaces [COMPARISON C12] (C12's members are retired)
    c12_sc = ["SC_CENTRAL"] + TIER_C_R + TIER_C_I1 + TIER_C_RP + ["SC_COLLUSION", "SC_MCD_CUT_SIG20"]
    c12_rank: dict[str, dict[Combo, str]] = {}
    for sc in c12_sc:
        nosq = sc in NO_SQ_SCENARIOS
        ss = jref_seeds(sc) if nosq else (seeds64 if sc == "SC_CENTRAL" else cal[sc])
        cs12 = [c for c in C12m if all(an.has(sc, ex(c), s) for s in ss)]
        if not cs12:
            continue
        jv = {c: (an.Js(sc, ex(c), ss, ref_sc="SC_CENTRAL") if nosq else an.Js(sc, ex(c), ss)) for c in cs12}
        jl = "J_ref" if nosq else "J"
        st12 = []
        for c in cs12:
            x = ex(c)
            o = ", ".join(f"{k_} {fmt(an.med(sc, x, ss, k_))}|{fmt(float(np.nanpercentile(an.vals(sc, x, ss, k_), 90)))}"
                          for k_ in ("O1", "O2", "O2_pub", "O2_repl", "O3", "O4"))
            st12.append(f"{cfg_id(c)}: {o}, {jl} {np.median(jv[c]):.4f}|{np.percentile(jv[c], 90):.4f}, access "
                        f"{fmt(an.med(sc, x, ss, 'access'))}, access_sd0 {fmt(an.med(sc, x, ss, 'access_sd0'))}, FA "
                        f"{fmt(q_fa(an.vals(sc, x, ss, 'FA'), 0.5), 3)}, Credit {fmt(an.med(sc, x, ss, 'credit_phm'), 3)}, RG "
                        f"{fmt(an.med(sc, x, ss, 'rg_phm'), 3)}")
        pairs = []
        if SQ in cs12 and not nosq:
            for c in cs12:
                if c != SQ:
                    d_, lo_, hi_ = bootstrap_ci(jv[c] - jv[SQ])
                    pairs.append(f"J({cfg_id(c)}) - J(SQ) {fmt(d_)} [{fmt(lo_)}, {fmt(hi_)}]")
        for c in cs12:
            if c[12] == 1.0 and twin_rg0(c) in cs12:
                d_, lo_, hi_ = bootstrap_ci(jv[c] - jv[twin_rg0(c)])
                pairs.append(f"{jl}(y^g) - {jl}(y) {cfg_id(twin_rg0(c))} {fmt(d_)} [{fmt(lo_)}, {fmt(hi_)}]")
        c12_rank[sc] = {c: f"{rank(sc, c)[0]}/{rank(sc, c)[1]}" for c in cs12 if rank(sc, c)[0] > 0}
        new7.append(f"[COMPARISON R10 {sc}] ({len(ss)} seeds{'; I_idx = 0 members use their reuse runs' if sc in TIER_C_I1 else ''}"
                    f"{'; RV10 members outside ACT10 use their bases results (RG-REUSE10)' if sc not in ACT10 else ''}"
                    f"{'; SQ not run, J_ref with SC_CENTRAL SQ normalizers' if nosq else ''}) medians|p90: "
                    + " | ".join(st12) + "; paired medians with 90% CI: " + ("; ".join(pairs) or "none") + ".")
    new7.append("[COMPARISON R10 SUMMARY] " + " | ".join(
        f"{cfg_id(c)} ({pid_of(ex(c))}): failing gates at 0.90 {failing(G[c], 0.90) or 'none'} ({len(failing(G[c], 0.90))}); ranks "
        f"among the R10c configurations " + ", ".join(f"{sc} {v[c]}" for sc, v in c12_rank.items() if c in v) for c in C12m) + ".")

    # [I14] CLAIM-44 (launch reserve M16) is Not evaluable in iter_010: M16 is retired by the pruning (F.6).
    c44 = (False, "not evaluable")
    # ---- [CREDIT CAP] per member with c_f > 0 [F07]
    for y in members:
        if y[4] <= 0.0:
            continue
        x = ex(y)
        rr_ = [s for s in all_runs if s["combo"] == x and not s.get("twin")]
        new7.append(f"[CREDIT CAP {cfg_id(y)}] over its {len(rr_)} runs: max paid credit per agency hour "
                    f"{max(s['cpay_max'] for s in rr_):.3f} USD (<= 8.00), share of credited agency hours at the cap (SC_CENTRAL median) "
                    f"{fmt(an.med('SC_CENTRAL', x, seeds64, 'cr_atcap_share'))}, credited-hour weighted mean cpay/c_f "
                    f"{fmt(an.med('SC_CENTRAL', x, seeds64, 'cr_mean_1kz'))}, Credit {fmt(an.med('SC_CENTRAL', x, seeds64, 'credit_phm'), 3)} "
                    f"USD/hh-month; agency cash profit minus bandit reward per month (median) "
                    f"{fmt(an.med('SC_CENTRAL', x, seeds64, 'pi_cash_pm') - an.med('SC_CENTRAL', x, seeds64, 'pi_R_pm'), 2)}.")

    # =================================================================== claims (per member) [E08, E09]
    def most75(flags_: list[bool]) -> tuple[bool, int, int]:
        n = len(flags_)
        k = int(sum(flags_))
        return (n > 0 and k >= 0.75 * n, k, n)

    def best_cfp() -> Combo | None:
        return argmin(CFP, mJ) if CFP else None

    def o1win(sc: str, c: Combo, s: int, a: int, b: int) -> float:
        return float(np.mean(an.r(sc, c, s)["o1_month"][a - 24:b - 24 + 1]))

    NOEX = "no exercising run, so B.11 allows no PASS"

    def per_member(cid: str, y: Combo) -> tuple[bool, str]:
        x = ex(y)
        if cid == "CLAIM-1":
            ok, sh, rt = k4_rule(x, seeds64, "O1_alive")
            _, sh1, rt1 = k4_rule(x, seeds64, "O1")
            return ok, (f"O1_alive ratio <= 0.95 in share {sh:.3f} of {len(seeds64)} seeds (median ratio {fmt(rt)}); on O1 share "
                        f"{sh1:.3f}, median ratio {fmt(rt1)}")
        if cid == "CLAIM-2":
            ok, k, n = most75(list(an.vals("SC_CENTRAL", x, seeds64, "O3") <= an.vals("SC_CENTRAL", SQ, seeds64, "O3") + 0.005))
            return ok, f"O3 <= O3(SQ) + 0.005 in {k}/{n} seeds (75% rule)"
        if cid == "CLAIM-3":
            d2 = an.vals("SC_CENTRAL", x, seeds64, "O2_pub") - an.vals("SC_CENTRAL", SQ, seeds64, "O2_pub")  # [F01] fiscal reading
            ok, k, n = most75(list(d2 <= 150.0))
            return ok, f"O2_pub - O2_pub(SQ) <= 150 in {k}/{n} seeds (median {np.median(d2):.2f})"
        if cid == "CLAIM-4":
            parts, ok = [], True
            for sc in ("SC_CH2", "SC_CH3"):
                jj = an.Js(sc, x, cal[sc])
                okm, k, n = most75(list(jj <= 1.00))  # [G01] J(SQ) = 1.00
                rk, nn = rank(sc, y)
                ok = ok and okm and robust(sc, y)
                parts.append(f"{sc} J <= 1.00 in {k}/{n} seeds (median {np.median(jj):.4f}), rank {rk}/{nn}")
            return ok, "; ".join(parts)
        if cid == "CLAIM-8":
            ps, psr = an.med("SC_CENTRAL", x, seeds64, "pooled_share"), an.med("SC_CENTRAL", x, seeds64, "pooled_saving_rate")
            return ps >= 0.15 and psr >= 0.05, f"pooled_share {ps:.4f}, pooled_saving_rate {psr:.4f}"
        if cid == "CLAIM-9":
            rr = [s for s in all_runs if s["sc"] == "SC_CENTRAL" and s["raas"] and member_of(s["combo"]) == (twin_rg0(y), False)]  # [G06] RG1: the twin's runs
            bad_ = [s["seed"] for s in rr if s["split_rate"] > 0.10]
            return (not bad_ and len(rr) > 0), (f"{len(bad_)}/{len(rr)} SC_CENTRAL runs above 0.10 (max "
                                                f"{max(s['split_rate'] for s in rr):.4f})")
        if cid == "CLAIM-10":
            parts, ok = [], True
            for sc in ("SC_ASSET", "SC_AVOID"):
                fa = an.vals(sc, x, cal[sc], "FA")
                p25 = q_fa(fa, 0.25)
                ok = ok and p25 >= 1.0
                parts.append(f"{sc} FA p10/p25/median {fmt(q_fa(fa, 0.10), 3)}/{fmt(p25, 3)}/{fmt(q_fa(fa, 0.5), 3)} (band [1.0, 1.5]), "
                             f"G_t {an.med(sc, x, cal[sc], 'g_backstop_phm'):.3f}")
            if tau_star[y] > 0.0:
                cs_ = jref_seeds("SC_NO_BACKSTOP")
                parts.append(f"SC_NO_BACKSTOP median min pr_t {fmt(an.med('SC_NO_BACKSTOP', x, cs_, 'pr_min'))}, rationed IP share "
                             f"{fmt(an.med('SC_NO_BACKSTOP', x, cs_, 'rationed_ip_share'))}")
            return ok, "; ".join(parts)
        if cid == "CLAIM-11":
            g_ = float(np.percentile([o1win("SC_GRAY_SHOCK", x, s, 48, 60) for s in sA], 90))
            c_ = float(np.percentile([o1win("SC_CENTRAL", x, s, 48, 60) for s in sA], 90))
            return g_ <= 1.10 * c_, f"p90 mean O1 48..60 SC_GRAY_SHOCK {g_:.4f} vs SC_CENTRAL {c_:.4f} (ratio {g_ / max(c_, 1e-12):.4f})"
        if cid == "CLAIM-15":
            n_ex, ok, parts = 0, True, []
            for s in seeds64:
                rr = an.r("SC_CENTRAL", x, s)
                e = rr["exit_month"]
                if e >= 0:
                    n_ex += 1
                    om = rr["o1_month"]
                    bef, aft = om[max(0, e - 12 - 24):e - 24], om[e + 1 - 24:e + 13 - 24]
                    if len(bef) and len(aft):
                        dd = float(np.mean(aft) - np.mean(bef))
                        ok = ok and dd <= 0.02
                        parts.append(f"seed {s} t={e} {dd:+.4f}")
            if n_ex == 0:
                return False, f"exit rate 0/{len(seeds64)}: {NOEX} (the claim's 'not exercised' case)"
            return ok, f"exit rate {n_ex}/{len(seeds64)}; " + "; ".join(parts)
        if cid == "CLAIM-16":
            a_ = an.med("SC_MCD_CUT", x, cal["SC_MCD_CUT"], "access")
            return a_ >= 0.90, f"SC_MCD_CUT access {fmt(a_)}"
        if cid == "CLAIM-17":
            rt = [an.r("SC_OUTSIDE", x, s)["formal_head_60"] / max(an.r("SC_CENTRAL", x, s)["formal_head_60"], 1e-9) for s in sA]
            return float(np.median(rt)) >= 0.90, f"median formal headcount ratio t=60 {np.median(rt):.4f}"
        if cid == "CLAIM-18":
            pr_ = [an.J(sc, x, s, ref_sc="SC_CENTRAL") > an.J(sc, SQ, s, ref_sc="SC_CENTRAL") for sc in ("SC_ASSET", "SC_AVOID") for s in sA]
            return float(np.mean(pr_)) <= 0.10, f"share J_ref > J_ref(SQ) {np.mean(pr_):.4f} ({sum(pr_)}/{len(pr_)} pairs)"
        if cid == "CLAIM-19":
            a_ = an.med("SC_IDX_SUSPEND_CUT", x, cal["SC_IDX_SUSPEND_CUT"], "access")
            okm, k, n = most75([an.J("SC_IDX_SUSPEND", x, s, ref_sc="SC_CENTRAL") <= an.J("SC_IDX_SUSPEND", SQ, s, ref_sc="SC_CENTRAL")
                                for s in cal["SC_IDX_SUSPEND"]])
            pth = [fmt(an.med("SC_IDX_SUSPEND_CUT", c, cal["SC_IDX_SUSPEND_CUT"], k_)) for c in (x, SQ) for k_ in ("access_pre60", "access_post60")]
            return a_ >= 0.90 and okm, (f"SC_IDX_SUSPEND_CUT access {fmt(a_)}; SC_IDX_SUSPEND J_ref <= J_ref(SQ) in {k}/{n} seeds; access "
                                        f"before/after t=60 member {pth[0]}/{pth[1]}, SQ {pth[2]}/{pth[3]}")
        if cid == "CLAIM-20":
            if y[3] != 1.0:
                return False, f"I_idx = 0: the conditional clause has {NOEX}"
            pn = an.med("SC_PAD30", x, cal["SC_PAD30"], "pad_excess_net_phm")
            psh = an.med("SC_PAD30", x, cal["SC_PAD30"], "pad_net_sup_share")
            padc = np.sum([np.array(an.r("SC_CENTRAL", x, s)["pad_share"]) for s in seeds64], axis=0)
            return pn <= 0.5 and psh <= 0.10, (f"SC_PAD30 padded excess net {pn:.4f} USD/hh-month, {psh:.4f} of Sup; SC_CENTRAL pad arm "
                                               f"shares {np.round(padc / max(padc.sum(), 1e-9), 3).tolist()}, detections "
                                               f"{int(sum(an.r('SC_CENTRAL', x, s)['pad_det'] for s in seeds64))}")
        if cid == "CLAIM-21":
            gx, gq = an.med("SC_CENTRAL", x, seeds64, "g_med"), an.med("SC_CENTRAL", SQ, seeds64, "g_med")
            return gx - gq <= 0.05, (f"median g_t {gx:.4f} vs SQ {gq:.4f}; wh > 0 share {fmt(an.med('SC_CENTRAL', x, seeds64, 'wh_pos_share'))}"
                                     f" vs SQ {fmt(an.med('SC_CENTRAL', SQ, seeds64, 'wh_pos_share'))}")
        if cid == "CLAIM-22":
            sns = [an.r("SC_CENTRAL", SQ, s)["sns"] for s in seeds64]
            rho = float(spearmanr(sns, an.vals("SC_CENTRAL", SQ, seeds64, "O1")).correlation)
            return rho < 0, f"at SQ: Spearman(sns, O1(SQ)) = {rho:.4f} over {len(seeds64)} seeds (member-independent)"
        if cid == "CLAIM-23":
            a_ = an.med("SC_CHURN_HIGH", x, cal["SC_CHURN_HIGH"], "access")
            rk, nn = rank("SC_CHURN_HIGH", y)
            return a_ >= 0.90 and robust("SC_CHURN_HIGH", y), f"access {fmt(a_)}, rank {rk}/{nn}"
        if cid == "CLAIM-25":
            clip = an.med("SC_CENTRAL", x, seeds64, "p_gray_clip_hi_share")
            sgl = an.med("SC_CENTRAL", SQ, seeds64, "sg_late")
            return clip <= 0.10 and 0.1687 <= sgl <= 0.45, f"clip share {clip:.4f}; SQ gray share t=120..143 {sgl:.4f} (band [0.1687, 0.45])"
        if cid == "CLAIM-26":
            rk, nn = rank("SC_GRAY_PLATFORM", y)
            return robust("SC_GRAY_PLATFORM", y), f"rank {rk}/{nn}"
        if cid == "CLAIM-27":
            c27 = cal["SC_IP_OUTAGE"]
            a_, aw = an.med("SC_IP_OUTAGE", x, c27, "access"), an.med("SC_IP_OUTAGE", x, c27, "access_48_56")
            pth = np.nanmedian(np.array([an.r("SC_IP_OUTAGE", x, s)["access_path_44_60"] for s in c27]), axis=0)
            return a_ >= 0.90 and aw >= 0.75, (f"access t=24..143 {fmt(a_)}, t=48..56 {fmt(aw)}; path 44..60 "
                                               f"{[round(float(v), 4) for v in pth]}; IP heads t=47/60 "
                                               f"{an.med('SC_IP_OUTAGE', x, c27, 'ip_head_47'):.1f}/{an.med('SC_IP_OUTAGE', x, c27, 'ip_head_60'):.1f}")
        if cid == "CLAIM-28":
            a_ = an.med("SC_CENTRAL", x, seeds64, "access")
            dd = float(np.median(an.vals("SC_CENTRAL", x, seeds64, "access_auth") - an.vals("SC_CENTRAL", x, seeds64, "access")))
            return a_ >= 0.90 and dd <= 0.05, (f"access {fmt(a_)}, median access_auth - access {fmt(dd)}; family-IP share of Medicaid "
                                               f"hours {fmt(an.med('SC_CENTRAL', x, seeds64, 'fip_share_mcd'))} (SQ "
                                               f"{fmt(an.med('SC_CENTRAL', SQ, seeds64, 'fip_share_mcd'))})")
        if cid == "CLAIM-31":
            ext31 = an.med("SC_CENTRAL", x, seeds64, "ext_phm")
            if y[2] <= 25.0:
                return False, f"F = {y[2]:g} <= 25, spillover 0 by construction: {NOEX}; ext_t {fmt(ext31)}"
            s31 = [s for s in seeds64 if an.r("SC_CENTRAL", SQ, s)["e_sp"] >= 0.30]
            k31 = k4_rule(x, s31, "O1_alive") if s31 else (False, 0.0, math.nan)
            return k31[0], f"{len(s31)} seeds with e_sp >= 0.30: share {k31[1]:.3f} (median ratio {fmt(k31[2])}); ext_t {fmt(ext31)}"
        if cid == "CLAIM-32":
            sa_ = [s for s in seeds64 if an.r("SC_CENTRAL", SQ, s)["gamma_ent"] <= 1.75]
            sb_ = [s for s in seeds64 if an.r("SC_CENTRAL", SQ, s)["ell_cert"] >= 3]
            ka = k4_rule(x, sa_, "O1_alive") if sa_ else (False, 0.0, math.nan)
            kb = k4_rule(x, sb_, "O1_alive") if sb_ else (False, 0.0, math.nan)
            return ka[0] and kb[0], (f"gamma_ent <= 1.75: {len(sa_)} seeds share {ka[1]:.3f}; ell_cert >= 3: {len(sb_)} seeds share "
                                     f"{kb[1]:.3f}; uf_t {fmt(an.med('SC_CENTRAL', x, seeds64, 'uf_mean'))} (SQ "
                                     f"{fmt(an.med('SC_CENTRAL', SQ, seeds64, 'uf_mean'))})")
        if cid == "CLAIM-33":
            if tau_star[y] == 0.0:
                return False, f"tau* = 0 (not in R10c+): {NOEX}"
            parts, ok = [], True
            for sc in TIER_C_RP:
                cs_ = jref_seeds(sc)
                a_, r_ = an.med(sc, x, cs_, "access"), an.med(sc, x, cs_, "rationed_ip_share")
                ok = ok and a_ >= 0.90 and r_ <= 0.05
                rk, nn = rank(sc, y)
                parts.append(f"{sc} access {fmt(a_)}, rationed IP share {fmt(r_)}, rank {rk}/{nn} in R10c+")
            return ok, "; ".join(parts)
        if cid == "CLAIM-34":
            rk, nn = rank("SC_NO_EFFICACY", y)
            return robust("SC_NO_EFFICACY", y), f"rank {rk}/{nn}"
        if cid == "CLAIM-35":
            v = an.med("SC_CENTRAL", x, seeds64, "access_sd0")
            return (not math.isnan(v)) and v >= 0.80, (f"access_sd0 {fmt(v)}, access_sd1 {fmt(an.med('SC_CENTRAL', x, seeds64, 'access_sd1'))};"
                                                        f" SQ {fmt(an.med('SC_CENTRAL', SQ, seeds64, 'access_sd0'))}/"
                                                        f"{fmt(an.med('SC_CENTRAL', SQ, seeds64, 'access_sd1'))}")
        if cid == "CLAIM-37":
            cx = [an.med(sc, x, cal_cut[sc], "access") for sc in ("SC_CENTRAL", "SC_MCD_CUT", "SC_MCD_CUT20")]
            mono = all(cx[i + 1] <= cx[i] for i in range(2)) and all(sq_curve[i + 1] <= sq_curve[i] for i in range(2))
            zr = np.sum([an.r("SC_MCD_CUT20", x, s)["acc_z_req"] for s in cal_cut["SC_MCD_CUT20"]], axis=0)
            za = np.sum([an.r("SC_MCD_CUT20", x, s)["acc_z_acc"] for s in cal_cut["SC_MCD_CUT20"]], axis=0)
            zsh = [round(float(a_ / r_), 3) if r_ > 0 else None for a_, r_ in zip(za, zr)]
            low = [an.r("SC_MCD_CUT20", x, s)["sig_acc"] for s in cal_cut["SC_MCD_CUT20"] if an.r("SC_MCD_CUT20", x, s)["access"] < 0.80]
            return mono and cx[2] >= 0.80, (f"curve M_rcut 1/0.9/0.8 member {[fmt(v) for v in cx]}, SQ {[fmt(v) for v in sq_curve]} "
                                            f"({'non-increasing' if mono else 'RISES with the cut'}); acceptance by z_h decile "
                                            f"(SC_MCD_CUT20) {zsh}; median sig_acc of seeds below 0.80 "
                                            f"{fmt(float(np.median(low))) if low else 'none below'}")
        if cid == "CLAIM-42":
            if not CFP:
                return False, f"R10c_cf+ is empty: {NOEX}"
            yy = y if y[4] > 0.0 else best_cfp()
            assert yy is not None
            cs_ = jref_seeds("SC_COLLUSION")
            rk, nn = rank("SC_COLLUSION", yy)
            dj = (float(np.median(an.Js("SC_COLLUSION", ex(yy), cs_, ref_sc="SC_CENTRAL")))
                  - float(np.median(an.Js("SC_CENTRAL", ex(yy), cs_))))
            return robust("SC_COLLUSION", yy) and dj <= 0.02, (
                f"{'member' if yy == y else 'best R10c_cf+ member ' + cfg_id(yy)}: rank {rk}/{nn} by median J_ref, J_ref change {fmt(dj)}; "
                f"zone-joint pad/wh shares {np.round(np.median([an.r('SC_COLLUSION', ex(yy), s)['pad_share'] for s in cs_], axis=0), 3).tolist()}/"
                f"{np.round(np.median([an.r('SC_COLLUSION', ex(yy), s)['wh_share'] for s in cs_], axis=0), 3).tolist()}; agency price "
                f"{fmt(an.med('SC_COLLUSION', ex(yy), cs_, 'price_med'), 2)} vs SC_CENTRAL {fmt(an.med('SC_CENTRAL', ex(yy), cs_, 'price_med'), 2)}")
        if cid == "CLAIM-43":
            cp = cal["SC_PLANNING"]
            a_ = an.med("SC_PLANNING", x, cp, "access")
            d_ = an.med("SC_PLANNING", x, cp, "O2_pub") - an.med("SC_CENTRAL", x, cp, "O2_pub")  # [F01] fiscal reading
            rk, nn = rank("SC_PLANNING", y)
            return a_ >= 0.90 and d_ <= 10.0 and robust("SC_PLANNING", y), (
                f"access {fmt(a_)}, O2_pub change {fmt(d_, 2)}, rank {rk}/{nn}; extra gifts g2/band "
                f"{an.med('SC_PLANNING', x, cp, 'planning_g2'):.0f}/{an.med('SC_PLANNING', x, cp, 'planning_band'):.0f}, look-back months "
                f"{fmt(an.med('SC_PLANNING', x, cp, 'pen_months_mean'), 2)}, MedRec {fmt(an.med('SC_PLANNING', x, cp, 'medrec_phm'), 3)}")
        raise KeyError(cid)

    XREC_CLAIMS = ["CLAIM-1", "CLAIM-2", "CLAIM-3", "CLAIM-4", "CLAIM-8", "CLAIM-9", "CLAIM-10", "CLAIM-11", "CLAIM-15", "CLAIM-16",
                   "CLAIM-17", "CLAIM-18", "CLAIM-19", "CLAIM-20", "CLAIM-21", "CLAIM-22", "CLAIM-23", "CLAIM-25", "CLAIM-26",
                   "CLAIM-27", "CLAIM-28", "CLAIM-31", "CLAIM-32", "CLAIM-33", "CLAIM-34", "CLAIM-35", "CLAIM-37", "CLAIM-42",
                   "CLAIM-43"]
    claim_lines: list[str] = []
    member_verdicts: dict[str, dict[Combo, bool]] = {}


    # =================================================================== iter_010 lines [I05, I11-I13, I16]
    NMM = float(N_H * N_MONTHS_EVAL)
    S_P = calA if len(calA) >= 8 else list(sA)
    M_AUTH = {"SC_AUTH_CUT": 0.85, "SC_AUTH_CUT95": 0.95}
    OMEGA10 = list(MENU10.values()) + list(AUTH_MENU)  # [I05] 18 rate options + 2 authorization options

    def okey(sc: str) -> tuple[float, int, float]:
        """[I05] strictness key (M_rcut, onset rank none 2 > 60 1 > 36 0, M_auth); ties -> the larger key."""
        if sc in M_AUTH:
            return (1.0, 2, M_AUTH[sc])
        m_, o_ = MENU10_SC[sc]
        return (float(m_), SC_MENU_RANK[o_], 1.0)

    def br10(lines: dict[str, tuple[float, float]], lam: float) -> str:
        return min(lines, key=lambda sc: (lines[sc][0] + lam * lines[sc][1], tuple(-v for v in okey(sc))))

    def br10_inf(lines: dict[str, tuple[float, float]]) -> str:
        return min(lines, key=lambda sc: (lines[sc][1], lines[sc][0], tuple(-v for v in okey(sc))))

    def opt_ab(x: Combo, sc: str, seeds: list[int]) -> tuple[float, float]:
        a_ = float(np.median([an.r(sc, x, s)["MB36"] - an.r("SC_CENTRAL", x, s)["MB36"] for s in seeds]))
        b_ = 100.0 * float(np.median([an.r("SC_CENTRAL", x, s)["acc36P"] - an.r(sc, x, s)["acc36P"] for s in seeds]))
        return a_, b_

    def envelope(lines: dict[str, tuple[float, float]]) -> list[tuple[float, str]]:
        """Exact breakpoints of the lower envelope on [0, inf): [(lambda'_k, BR on [lambda'_k, next))]."""
        cands = {0.0}
        ks = list(lines)
        for i_ in range(len(ks)):
            for j_ in range(i_ + 1, len(ks)):
                (ai, bi), (aj, bj) = lines[ks[i_]], lines[ks[j_]]
                if bi != bj:
                    l_ = (aj - ai) / (bi - bj)
                    if l_ > 0.0 and math.isfinite(l_):
                        cands.add(float(l_))
        cs_ = sorted(cands)
        out_: list[tuple[float, str]] = []
        for k_, l_ in enumerate(cs_):
            b_here = br10(lines, l_)
            nxt = cs_[k_ + 1] if k_ + 1 < len(cs_) else None
            b_after = br10(lines, 0.5 * (l_ + nxt)) if nxt is not None else br10_inf(lines)
            for lam_, b_ in ((l_, b_here), (l_, b_after)):
                if not out_ or out_[-1][1] != b_:
                    out_.append((lam_, b_))
        return out_

    def trp_med(sc: str, x: Combo, ss: list[int]) -> float:
        cs_ = an.vals(sc, x, ss, "cut_sum")
        return float(np.median(an.vals(sc, x, ss, "TR_pay"))) if np.any(cs_ > 0) else 0.0

    LAMS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0)
    BR: dict[Combo, dict[float, str]] = {}
    AB: dict[Combo, dict[str, tuple[float, float]]] = {}
    ENV: dict[Combo, list[tuple[float, str]]] = {}
    payer_lines: list[str] = []
    payer_fail: list[str] = []
    for y in [c for c in P10 if c in members]:
        x = ex(y)
        lines_ = {sc: opt_ab(x, sc, S_P) for sc in OMEGA10}
        lines16 = {sc: opt_ab(x, sc, list(sA)) for sc in OMEGA10}
        AB[y] = lines_
        BR[y] = {l_: br10(lines_, l_) for l_ in LAMS}
        env = envelope(lines_)
        ENV[y] = env
        for l_ in LAMS:  # [CODE payer best response] BR on the grid equals the envelope's BR on its interval
            seg = [b_ for lam_, b_ in env if lam_ <= l_]
            if seg and seg[-1] != BR[y][l_] and not any(lam_ == l_ for lam_, _ in env):
                payer_fail.append(f"{MI[y]} lambda' {l_}")
        trunc = [l_ for l_ in LAMS if okey(BR[y][l_])[0] == 0.5]
        n_auth = sum(1 for l_ in LAMS if BR[y][l_] in M_AUTH)
        at_br = []
        for l_ in (0.0, 1.0, 25.0):
            sc_b = BR[y][l_]
            ssb = an.calibrated(sc_b, sA)[0]
            at_br.append(f"lambda' {l_:g}: {sc_b} access {fmt(an.med(sc_b, x, ssb, 'access'))}, access_sd0 "
                         f"{fmt(an.med(sc_b, x, ssb, 'access_sd0'))}, acc36 {fmt(an.med(sc_b, x, S_P, 'acc36P'))}, p25 FA "
                         f"{fmt(q_fa(an.vals(sc_b, x, ssb, 'FA'), 0.25), 3)}, TR_pay {fmt(trp_med(sc_b, x, ssb), 3)}, J_ref "
                         f"{fmt(float(np.median([an.J(sc_b, x, s, ref_sc='SC_CENTRAL') for s in S_P])))}")

        def onm(sc: str) -> str:
            k_ = okey(sc)
            return (f"auth {k_[2]:g}" if sc in M_AUTH else f"{k_[0]:g}/{'none' if MENU10_SC[sc][1] < 0 else MENU10_SC[sc][1]}")
        payer_lines.append(
            f"[PAYER BR {cfg_id(y)}] {MI[y]} (S_P {len(S_P)} seeds; a = median paired MB36 change in USD/hh-month incl. CB_t, b = "
            f"access points lost, both against SC_CENTRAL; Omega10 = 20 options): "
            + ", ".join(f"{onm(sc)} a {fmt(v[0], 2)} b {fmt(v[1], 2)} (all 16: {fmt(lines16[sc][0], 2)}, {fmt(lines16[sc][1], 2)})"
                        for sc, v in lines_.items())
            + "; envelope breakpoints lambda' -> BR: " + ", ".join(f"{fmt(l_, 4)} -> {b_}" for l_, b_ in env)
            + "; BR on Lambda': " + ", ".join(f"{l_:g} {BR[y][l_]} (lambda at f = 0/0.50/0.65: {l_:g}/{0.5 * l_:g}/{0.35 * l_:g})"
                                              for l_ in LAMS)
            + f"; [MENU-TRUNCATED] (M_rcut 0.5) at lambda' {trunc or 'none'}; BRs at an authorization option {n_auth}/{len(LAMS)}"
            + "; at the BR: " + "; ".join(at_br)
            + ". Menu-truncated BRs are menu-set outcomes, not equilibrium findings; the BR enters no run and no gate (F.5).")
    if payer_fail:
        cf_add("payer best response", -1, f"grid BR differs from the envelope: {payer_fail}", "-")
    # ---- [K3s], [TRP], [SURCHARGE BISECTION], [MOE], [INDEX BACKFILL], [CUT-DEPTH CLIFF], [GAP PADDING SHARE], [K4 COUNT]
    k3s_lines: list[str] = []
    for y in [c for c in members if c in K3S]:
        st_ = K3S[y]
        bsc = st_["bind_A"] if st_["min_A"] <= st_["min_B"] else st_["bind_B"]
        x = ex(y)
        extra = ""
        if bsc in ACT10:
            extra = (f"; in {bsc} (medians over 16 seeds, USD/hh-month): RevS {fmt(an.med(bsc, x, sA, 'revS_phm'), 3)}, U "
                     f"{fmt(an.med(bsc, x, sA, 'rf_u_sum') / NMM, 3)}, CB {fmt(an.med(bsc, x, sA, 'cbm_phm'), 3)}, RG "
                     f"{fmt(an.med(bsc, x, sA, 'rg_phm'), 3)}, SupCut {fmt(an.med(bsc, x, sA, 'supcut_phm'), 3)}, backstop G "
                     f"{fmt(an.med(bsc, x, sA, 'g_backstop_phm'), 3)}; p25 FA_E {fmt(q_fa(an.vals(bsc, x, sA, 'FA_E'), 0.25), 3)}, p25 "
                     f"FA_all {fmt(q_fa(an.vals(bsc, x, sA, 'FA_all'), 0.25), 3)}; RF at t = 143 {fmt(an.med(bsc, x, sA, 'rf_end'), 0)} "
                     f"USD, max {fmt(an.med(bsc, x, sA, 'rf_max'), 0)} USD")
        k3s_lines.append(f"[K3s {cfg_id(y)}] {MI[y]} {'PASS' if G[y]['K3s'] else 'FAIL'} (A and B): P3s A/B per ACT10 scenario: "
                         + ", ".join(f"{sc} {fmt(st_['A'][sc], 3)}/{fmt(st_['B'][sc], 3)}" for sc in st_["A"])
                         + f"; min A {fmt(st_['min_A'], 3)} ({st_['bind_A']}), min B {fmt(st_['min_B'], 3)} ({st_['bind_B']}); "
                         f"{st_['n_sc']}/{len(ACT10)} scenarios executed"
                         + (f"; s* {format(s_star[y], '.6g')}" if y in RVm else "; s = 0 (unfunded)") + extra + ".")
    for y in [c for c in members if c in TRPS]:
        tp = TRPS[y]
        k3s_lines.append(f"[TRP {cfg_id(y)}] {MI[y]} {'PASS' if G[y]['TRP'] else 'FAIL'} (A and B): median TR_pay A/B per ACT10 "
                         f"scenario: " + ", ".join(f"{sc} {fmt(tp['A'][sc], 3)}/{fmt(tp['B'][sc], 3)}" for sc in tp["A"])
                         + f"; max A {fmt(tp['max_A'], 3)} ({tp['bind_A']}), max B {fmt(tp['max_B'], 3)} ({tp['bind_B']}); "
                         f"{tp['n_sc']}/{len(ACT10)} scenarios executed; limit 0.50.")
    for z in RVm:
        si = s_info[z]
        bsc = "SC_AVOID_CUT30"
        xz, xb = ex(z), ex(twin_rg0(z))
        k3s_lines.append(f"[SURCHARGE BISECTION {cfg_id(z)}] {MI[z]} tau* {format(si['tau'], '.6g')}, s_max {format(si['s_max'], '.6g')}, "
                         f"Qsh(0) {fmt(si.get('Qsh0', math.nan), 4)}, Qsh(s_max) {fmt(si.get('Qsh_max', math.nan), 4)}, max Qsh "
                         f"{fmt(si.get('Qsh_best', math.nan), 4)} at s {format(si.get('s_best', math.nan), '.6g')}, s_lo "
                         f"{format(si.get('s_lo0', math.nan), '.6g')}, s_hi {format(si.get('s_hi0', math.nan), '.6g')}; evaluations "
                         + ", ".join(f"(s {format(sk, '.6g')}, Q {fmt(q_, 4)}, {b_})" for sk, q_, b_ in s_trace[z])
                         + f"; status {si['status']}; flags {' '.join(si['flags']) or 'none'}; s* {format(s_star[z], '.6g')} (n_s "
                         f"{n_s[z]}); top-wealth domicile exits in episode months ({bsc}, median per run) "
                         f"{fmt(an.med(bsc, xz, sA, 'exits_top_e'), 1)} vs base {fmt(an.med(bsc, xb, sA, 'exits_top_e'), 1)}; FA_E "
                         f"({bsc}) p25 {fmt(q_fa(an.vals(bsc, xz, sA, 'FA_E'), 0.25), 3)}; band [1.03, 1.25].")
    for z in [c for c in RVm if c[13] == 1.0]:
        xz = ex(z)
        parts = []
        for sc in ACT10:
            tr_m = trp_med(sc, xz, sA)
            parts.append(f"{sc}: TR_pay {fmt(tr_m, 3)}, CB {fmt(an.med(sc, xz, sA, 'cbm_phm'), 3)}, gcut "
                         f"{fmt(an.med(sc, xz, sA, 'gcut_paid') / NMM, 3)}, gidx {fmt(an.med(sc, xz, sA, 'cov_sum') / NMM, 3)} "
                         f"USD/hh-month, TR_state (f 0.50/0.65) {fmt(tr_m / 0.5, 3)}/{fmt(tr_m / 0.35, 3)}")
        k3s_lines.append(f"[MOE {cfg_id(z)}] {MI[z]} (medians over seeds 101..116; payer-facing clawback CB_t = 0.50*(RG_t + "
                         f"pr_t*cov_t*AGM_tot_t)): " + "; ".join(parts) + ".")
    for y in [c for c in P10 if c in members and c[3] == 1.0]:
        x = ex(y)
        parts = []
        for sc in list(MENU10.values()) + list(AUTH_MENU):
            if okey(sc)[0] < 1.0:
                cs_ = an.vals(sc, x, S_P, "cut_sum")
                parts.append(f"{sc} {fmt(float(np.median(an.vals(sc, x, S_P, 'cov_sum') / np.maximum(cs_, 1e-12))), 3)}")
        k3s_lines.append(f"[INDEX BACKFILL {cfg_id(y)}] {MI[y]} TR_idx = sum cov*AGM / sum cut*AGM (median over S_P) per cut option "
                         f"(0 by I01): " + ", ".join(parts) + ".")
    cliff_scs = [(MENU10[(d_, 36)], d_) for d_ in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)]
    cliff: dict[Combo, dict[str, str]] = {}
    for y in [c for c in P10 if c in members]:
        x = ex(y)
        curve, res_ = [], {}
        for setn in ("A", "B"):
            prev_k1, prev_k8, c_k1, c_k8 = 1.0, 1.0, None, None
            for sc, d_ in cliff_scs:
                ss = an.calibrated(sc, sA)[0] if setn == "A" else list(sA)
                acc_, sd0_ = an.med(sc, x, ss, "access"), an.med(sc, x, ss, "access_sd0")
                if setn == "A":
                    curve.append(f"{d_:g}: access {fmt(acc_)}, access_sd0 {fmt(sd0_)}, p25 FA {fmt(q_fa(an.vals(sc, x, ss, 'FA'), 0.25), 3)}, "
                                 f"gp {fmt(an.med(sc, x, ss, 'gp_mean_active'), 3)}, at-cap share {fmt(an.med(sc, x, ss, 'rg_atcap_share'), 3)}")
                if d_ < 1.0:
                    if c_k1 is None and acc_ < 0.90:
                        c_k1 = f"[{prev_k1:g}, {d_:g}]"
                    if c_k8 is None and sd0_ < 0.75:
                        c_k8 = f"[{prev_k8:g}, {d_:g}]"
                    if c_k1 is None:
                        prev_k1 = d_
                    if c_k8 is None:
                        prev_k8 = d_
            res_[setn] = (c_k1 or "none down to 0.5", c_k8 or "none down to 0.5")
        cliff[y] = {"K1s": res_["A"][0], "K8c": res_["A"][1]}
        k3s_lines.append(f"[CUT-DEPTH CLIFF {cfg_id(y)}] {MI[y]} suspension from 36: " + "; ".join(curve)
                         + f"; cliff K1s (access < 0.90) A {res_['A'][0]}, B {res_['B'][0]}; cliff K8c (access_sd0 < 0.75) A "
                         f"{res_['A'][1]}, B {res_['B'][1]} (bracket [last passing depth, cliff depth]; the 40% and 50% cuts exceed the "
                         f"0.30*rbu cap; report only).")
    for y in RVm:
        x = ex(y)
        parts = []
        for sc in ACT10:
            if all(an.has(sc, x, s) for s in sA):
                rg_ = an.vals(sc, x, sA, "rg_sum")
                pad_ = an.vals(sc, x, sA, "rgpad_sum")
                parts.append(f"{sc} {fmt(float(np.median(np.where(rg_ > 0, pad_ / np.maximum(rg_, 1e-12), 0.0))), 3)}")
        k3s_lines.append(f"[GAP PADDING SHARE {cfg_id(y)}] {MI[y]} RGpad/RG (median over 16 seeds; audited shadow r_sh^aud; measurement "
                         f"only): " + ", ".join(parts) + ".")
    # ---- K4 companions [I13]: (a) K4 on O1, (b) low-sns stratum, (c) Tier N (SC_SNS06)
    sns_of = {s: an.r("SC_CENTRAL", SQ, s)["sns"] for s in sAll}
    sig_low = [s for s in sAll if sns_of[s] <= 0.6 + 1e-12]
    sig_low_B = [s for s in sig_low if s in seeds64]

    def c4_of(xc: Combo, seeds: list[int], key: str, sc: str = "SC_CENTRAL") -> tuple[int, int]:
        if not seeds:
            return 0, 0
        ratio = an.vals(sc, xc, seeds, key) / an.vals(sc, SQ, seeds, key)
        return int(np.sum(ratio <= 0.95)), len(ratio)

    def need(n_: int) -> int:
        return math.ceil(0.80 * n_) + 2

    K4X: dict[Combo, dict[str, Any]] = {}
    calN = an.calibrated("SC_SNS06", list(sAll))[0] if N_m else []
    for y in R7m:
        x = ex(y)
        o1A, o1B = c4_of(x, seeds64, "O1"), c4_of(x, list(sAll), "O1")
        lw, lwB = c4_of(x, sig_low, "O1_alive"), c4_of(x, sig_low_B, "O1_alive")
        k_ = {"O1_A": o1A, "O1_B": o1B, "low": lw, "lowB": lwB,
              "low_acc": an.med("SC_CENTRAL", x, sig_low, "access") if sig_low else math.nan,
              "lowB_acc": an.med("SC_CENTRAL", x, sig_low_B, "access") if sig_low_B else math.nan}
        if y in N_m:
            k_["N"] = c4_of(x, list(sAll), "O1_alive", "SC_SNS06")
            k_["Ncal"] = c4_of(x, calN, "O1_alive", "SC_SNS06")
            k_["N_acc"] = an.med("SC_SNS06", x, list(sAll), "access")
            k_["Ncal_acc"] = an.med("SC_SNS06", x, calN, "access") if calN else math.nan
        K4X[y] = k_
        ka, kb = K4C[y]["A"], K4C[y]["B"]
        comp = (f"; companions (decide nothing): (a) K4 on O1 A {o1A[0]}/{o1A[1]} (need {need(o1A[1])}), B {o1B[0]}/{o1B[1]} (need "
                f"{need(o1B[1])}); (b) low-sns stratum (sns <= 0.6): {lw[0]}/{lw[1]} on all 64, {lwB[0]}/{lwB[1]} on S_B, K1 statistic "
                f"{fmt(k_['low_acc'])}/{fmt(k_['lowB_acc'])}")
        if "N" in k_:
            comp += (f"; (c) SC_SNS06 (sns = 0.6 for every seed) {k_['N'][0]}/{k_['N'][1]} on all 64 (need {need(k_['N'][1])}), "
                     f"{k_['Ncal'][0]}/{k_['Ncal'][1]} on its calibrated seeds, median access {fmt(k_['N_acc'])}/{fmt(k_['Ncal_acc'])}")
        k3s_lines.append(f"[K4 COUNT {cfg_id(y)}] {MI[y]} A: c4/n {ka['c4']}/{ka['n']} (share {fmt(ka['c4'] / max(ka['n'], 1), 3)}, need "
                         f"{ka['need']}, margin over ceil(0.80 n) {ka['margin']:+d}, bootstrap 90% CI of the share "
                         f"[{fmt(ka['ci'][0], 3)}, {fmt(ka['ci'][1], 3)}]) {'PASS' if ka['pass'] else 'FAIL'}; B: {kb['c4']}/{kb['n']} (share "
                         f"{fmt(kb['c4'] / max(kb['n'], 1), 3)}, need {kb['need']}, margin {kb['margin']:+d}, CI [{fmt(kb['ci'][0], 3)}, "
                         f"{fmt(kb['ci'][1], 3)}]) {'PASS' if kb['pass'] else 'FAIL'}; the CI decides nothing" + comp + ".")
    # ---- [CLAIM-12 PRICE SENSITIVITY] [I13]: viol(x, p_r) at p_u = 45.24 from stored components (zero runs)
    PR_GRID = np.arange(0, 2319) * 0.01

    def ab_r(sc: str, y: Combo, s: int) -> tuple[float, float]:
        """numerator N_s(p_r) = a + b*p_r of J_ref(x, sc, s) - J_ref(x, SC_CENTRAL, s) at p_u = 45.24 (SQ normalizer at p_r)."""
        x_, c_, q_ = an.r(sc, ex(y), s), an.r("SC_CENTRAL", ex(y), s), an.r("SC_CENTRAL", SQ, s)
        A = (0.40 * (x_["O1"] - c_["O1"]) / q_["O1"] + 0.20 * (x_["O3"] - c_["O3"]) / max(q_["O3"], 0.01)
             + 0.20 * (x_["O4"] - c_["O4"]) / max(q_["O4"], 1e-6))
        q0, q1 = q_["O2_pub"] + q_["O2_shadow"], q_["O2_repl"] / PR_REPL
        e0 = (x_["O2_pub"] + x_["O2_shadow"]) - (c_["O2_pub"] + c_["O2_shadow"])
        e1 = (x_["O2_repl"] - c_["O2_repl"]) / PR_REPL
        return A * q0 + 0.20 * e0, A * q1 + 0.20 * e1

    def viol_grid(y: Combo, seeds: list[int]) -> np.ndarray:
        ab_ = np.array([ab_r("SC_PANDEMIC", y, s) for s in seeds]).reshape(-1, 2)
        num = ab_[:, :1] + ab_[:, 1:] * PR_GRID[None, :]
        den = np.array([an.r("SC_CENTRAL", SQ, s)["O2_pub"] + an.r("SC_CENTRAL", SQ, s)["O2_shadow"] for s in seeds])[:, None] \
            + np.array([an.r("SC_CENTRAL", SQ, s)["O2_repl"] / PR_REPL for s in seeds])[:, None] * PR_GRID[None, :]
        return np.sum(num / den < -1e-12, axis=0)

    pse_lines: list[str] = []
    for y in members:
        out_ = []
        for lab, ss in (("S12", G[y]["S12"]), ("all 16", list(sA))):
            vg = viol_grid(y, ss)
            z_ = np.flatnonzero(vg == 0)
            pbe = f"{PR_GRID[z_[0]]:.2f}" if len(z_) else "none on the grid"
            i_lo = int(round(18.544 / 0.01))
            v_lo = int(np.sum(np.array([an.Jp("SC_PANDEMIC", ex(y), s, PU0, 18.544, ref_sc="SC_CENTRAL")
                                        - an.Jp("SC_CENTRAL", ex(y), s, PU0, 18.544) < -1e-12 for s in ss])))
            v_hi = int(np.sum(np.array([an.J("SC_PANDEMIC", ex(y), s, ref_sc="SC_CENTRAL") - an.J("SC_CENTRAL", ex(y), s) < -1e-12
                                        for s in ss])))
            # [CODE objective accounting] the affine form reproduces the direct J at p_r = 23.18
            if v_hi != int(vg[-1]):
                cf_add("objective accounting", -1, f"{cfg_id(y)} price-sensitivity form {int(vg[-1])} vs direct {v_hi} at 23.18", "SC_PANDEMIC")
            out_.append(f"{lab} ({len(ss)} seeds): viol at p_r 23.18 {v_hi}, at 18.544 {v_lo} (grid {int(vg[i_lo])}), at 0 {int(vg[0])}; "
                        f"break-even p_be12^r {pbe}")
        pse_lines.append(f"[CLAIM-12 PRICE SENSITIVITY {cfg_id(y)}] {MI[y]} (p_u = 45.24; O2 = O2_pub + O2_shadow + (p_r/23.18)*O2_repl; "
                         f"decides nothing): " + "; ".join(out_) + ".")
    # ---- [DEADWEIGHT] [I07]
    dw_lines: list[str] = []
    for y in members:
        x = ex(y)
        parts = [f"SC_CENTRAL dw_phm {fmt(an.med('SC_CENTRAL', x, seeds64, 'dw_phm'), 3)}, dw_phm_tau "
                 f"{fmt(an.med('SC_CENTRAL', x, seeds64, 'dw_phm_tau'), 3)}"]
        for sc in ACT10:
            if all(an.has(sc, x, s) for s in sA):
                parts.append(f"{sc} {fmt(an.med(sc, x, sA, 'dw_phm'), 3)}/{fmt(an.med(sc, x, sA, 'dw_phm_tau'), 3)}")
        dw_lines.append(f"[DEADWEIGHT {cfg_id(y)}] {MI[y]} USD/hh-month, avoidance and exit deadweight on the joint levy L_t = tau + s_t "
                        f"(dw_phm) and on tau alone (dw_phm_tau): " + "; ".join(parts) + ".")
    fA = {y: [n for n in GATE_NAMES if not gate_pass(GA[y], n, 0.90)] for y in members}
    fB = {y: [n for n in GATE_NAMES if not gate_pass(GB[y], n, 0.90)] for y in members}
    k3s_lines.append("[SEED-SET RULE] Feas(0.90) needs every gate on seed set A (S_B / calibrated scenario seeds) AND on B (all 64 / all "
                     "16 scenario seeds): " + "; ".join(f"{MI[y]} {cfg_id(y)} A {fA[y] or 'none'}, B {fB[y] or 'none'}" for y in members)
                     + f"; members passing on A {sum(1 for y in members if not fA[y])}, on B {sum(1 for y in members if not fB[y])}, on "
                     f"both {sum(1 for y in members if not fA[y] and not fB[y])}.")
    new7.extend(k3s_lines)
    new7.extend(payer_lines)
    new7.extend(pse_lines)
    new7.extend(dw_lines)

    def claim_line(cid: str, tag: str, txt: str) -> None:
        line = f"[{cid} {CLAIM_NAMES[cid]}] {tag}: {txt}"
        if tag == "PASS" and UNVERIFIED_CLAUSE_RE.search(txt):
            raise RuntimeError(f"internal error: PASS line for {cid} carries an unverified/0-of-N phrase: {txt[:200]}")
        claim_lines.append(line)

    xref_txt = ("x_ref = x_rec(0.90) " + cfg_id(x_ref[0])) if d90["feas"] else \
        f"x_ref = {{T06 {cfg_id(T06)}, T07 {cfg_id(T07)}}} (Feas(0.90) is empty)"
    NA_REASON = {"CLAIM-5": "V = 0 only: no voucher is paid, so pass-through is undefined",
                 "CLAIM-6": "the x16L comparison set is retired (the F = 35 members of R10 are T06-T11, not the x16L set)",
                 "CLAIM-7": "the Tier A1 top-floor combos are retired (no Tier A screen)",
                 "CLAIM-13": "no V = 500 combo is run", "CLAIM-29": "V = 0 only",
                 "CLAIM-30": "no V > 0 member exists",
                 "CLAIM-36": "the CH10 screening-ban pairs are voucher pairs and are retired",
                 "CLAIM-39": "no V > 0 combo is run",
                 "CLAIM-40": "the sco-flipped A1 pairs are retired (every R10 member with c_f > 0 has sco = 1)",
                 "CLAIM-41": "SC_BILL_INFLATE is retired (no R10 member has sco = 0 with c_f > 0)",
                 "CLAIM-44": "M16 and its launch reserve are retired by the R10 pruning",
                 "CLAIM-45": "Tier T (the k-twin pairs) is retired by the R10 pruning",
                 "CLAIM-46": "Tier T (the k-twin pairs) is retired by the R10 pruning"}
    for cid in CLAIM_NAMES:
        if cid in NA_CLAIMS:
            claim_lines.append(f"[{cid} {CLAIM_NAMES[cid]}] N/A: not evaluable in iter_010: {NA_REASON[cid]}. It enters no decision.")
            continue
        if cid in XREC_CLAIMS:
            res_ = {y: per_member(cid, y) for y in members}
            member_verdicts[cid] = {y: r_[0] for y, r_ in res_.items()}
            okref = all(res_[y][0] for y in x_ref)
            npass = sum(r_[0] for r_ in res_.values())
            ref_parts = "; ".join(f"{'x_rec' if d90['feas'] else MI[y]} {cfg_id(y)} {'PASS' if res_[y][0] else 'FAIL'} ({res_[y][1]})"
                                  for y in x_ref)
            claim_line(cid, "PASS" if okref else "FAIL", f"{xref_txt}: {ref_parts}; members passing over R10: {npass}/{len(members)}.")
            for y in members:
                claim_lines.append(f"[DETAIL {cid}] {cfg_id(y)}: {'PASS' if res_[y][0] else 'FAIL'}: {res_[y][1]}.")
            continue
        if cid == "CLAIM-12":
            fail12 = [(y, G[y]["G12_viol"]) for y in members if not G[y]["G12"]]
            nn = G[SQ]["G12_n"]
            nm_ = len(members)
            side12 = (f" Beside it, deciding nothing: violations under J_007 {sum(sens007['v12'].values())} (members passing "
                      f"{sum(1 for v in sens007['v12'].values() if v == 0)}/{nm_}); at (p_u, p_r) "
                      + ", ".join(f"({pp[0]:g}, {pp[1]:g}): {sum(SENS[pp]['v12'].values())} violations, members passing "
                                  f"{sum(1 for v in SENS[pp]['v12'].values() if v == 0)}/{nm_}" for pp in PAIRS8)
                      + "; iter_007 result: members passing 0/16, 83 violations; decomposition on the [CLAIM-12 DECOMPOSITION] lines.")
            if not fail12:
                claim_line(cid, "PASS", f"members passing {nm_}/{nm_}, violations 0 over {nm_} x {nn} checks "
                                        f"(S12 {nn} seeds{' UNTRUSTED: all 16' if G[SQ]['S12_unt'] else ''})." + side12)
            else:
                tot = sum(len(v) for _, v in fail12)
                claim_line(cid, "FAIL", f"members passing {nm_ - len(fail12)}/{nm_}, violations {tot} over "
                                        f"{nm_} x {nn} checks; failing members: "
                                        + ", ".join(f"{cfg_id(y)} ({len(v)} violations)" for y, v in fail12) + "." + side12)
            for y in members:
                claim_lines.append(f"[DETAIL CLAIM-12] {cfg_id(y)}: G12 {'PASS' if G[y]['G12'] else 'FAIL'}, violations "
                                   f"{len(G[y]['G12_viol'])}/{G[y]['G12_n']}, min J_ref(PANDEMIC) - J_ref(CENTRAL) {fmt(G[y]['G12_min'])}; "
                                   f"J_007 violations {sens007['v12'][y]}/{G[y]['G12_n']}; at (p_u, p_r) "
                                   + ", ".join(f"({pp[0]:g}, {pp[1]:g}) {SENS[pp]['v12'][y]}" for pp in PAIRS8)
                                   + f"; break-even p_be12 {pbe12[y]} (reported, not deciding)"
                                   + ("; results are the twin's (RG-REUSE)" if y[12] == 1.0 else "") + ".")
                if y[12] == 1.0:
                    continue  # [G06] an RG1 member's violations are its twin's (listed there)
                for s, dlt in G[y]["G12_viol"]:
                    a_, b_ = an.r("SC_PANDEMIC", ex(y), s), an.r("SC_CENTRAL", ex(y), s)
                    claim_lines.append(
                        f"[PERVERSE-MORTALITY] ({s}, {cfg_id(y)}) J_ref(PANDEMIC) - J_ref(CENTRAL) {dlt:.6f}; O1 {a_['O1']:.4f}/{b_['O1']:.4f}, "
                        f"O2 {a_['O2']:.2f}/{b_['O2']:.2f} (O2_pub {a_['O2_pub']:.2f}/{b_['O2_pub']:.2f}, O2_shadow "
                        f"{a_['O2_shadow']:.2f}/{b_['O2_shadow']:.2f}, O2_repl {a_['O2_repl']:.2f}/{b_['O2_repl']:.2f}, post-death term "
                        f"{a_['O2_pd8']:.2f}/{b_['O2_pd8']:.2f}), O3 {a_['O3']:.4f}/{b_['O3']:.4f}, O4 {a_['O4']:.3f}/{b_['O4']:.3f} "
                        f"(death term {a_['O4_death8']:.3f}/{b_['O4_death8']:.3f}); post-death months P1/P2/P3/(F) "
                        f"{'/'.join(str(v) for v in a_['pd8_months'])}; beside it J_007 difference "
                        f"{an.J007('SC_PANDEMIC', ex(y), s, ref_sc='SC_CENTRAL') - an.J007('SC_CENTRAL', ex(y), s):.6f}.")
            continue
        if cid == "CLAIM-38":
            nm_ = len(members)
            fk = {sc38: [cfg_id(y) for y in members if not G[y]["G38_sc"][sc38]["K1"]] for sc38 in AUTH_SCS}
            fj = {sc38: [cfg_id(y) for y in members if not G[y]["G38_sc"][sc38]["J"]] for sc38 in AUTH_SCS}
            body38 = "; ".join(f"{sc38}: K1 clause {nm_ - len(fk[sc38])}/{nm_} members, J clause {nm_ - len(fj[sc38])}/{nm_} members"
                               for sc38 in AUTH_SCS)
            all16 = {sc38: sum(1 for y in members if sum(1 for s in sA if an.J(sc38, ex(y), s, ref_sc="SC_CENTRAL")
                                                         >= an.J("SC_CENTRAL", ex(y), s)) >= len(sA) // 2 + 1) for sc38 in AUTH_SCS}
            side38 = (" Beside it, deciding nothing: J clause members passing under J_007 "
                      + ", ".join(f"{sc38} {sens007['j38'][sc38]}/{nm_}" for sc38 in AUTH_SCS) + "; at (p_u, p_r) "
                      + "; ".join(f"({pp[0]:g}, {pp[1]:g}): " + ", ".join(f"{sc38} {SENS[pp]['j38'][sc38]}/{nm_}" for sc38 in AUTH_SCS)
                                  for pp in PAIRS8)
                      + "; on all 16 seeds 101..116 (paired sign count): " + ", ".join(f"{sc38} {all16[sc38]}/{nm_}" for sc38 in AUTH_SCS)
                      + "; iter_007: K1 clause 16/16 and J clause 9/16 members in each scenario.")
            if not any(fk.values()) and not any(fj.values()):
                claim_line(cid, "PASS", body38 + f" (S38 {G[SQ]['G38_sc']['SC_AUTH_CUT']['n']}/"
                                        f"{G[SQ]['G38_sc']['SC_AUTH_CUT95']['n']} seeds)." + side38)
            else:
                claim_line(cid, "FAIL", body38 + "; failing ids: " + "; ".join(
                    f"{sc38} K1 {fk[sc38] or 'none'}, J {fj[sc38] or 'none'}" for sc38 in AUTH_SCS)
                    + f"; S38 {G[SQ]['G38_sc']['SC_AUTH_CUT']['n']}/{G[SQ]['G38_sc']['SC_AUTH_CUT95']['n']} seeds"
                    + f"{' (UNTRUSTED: all 16)' if G[SQ]['S38_unt'] else ''}." + side38)
            for y in members:
                g = G[y]
                parts38 = []
                for sc38 in AUTH_SCS:
                    v = g["G38_sc"][sc38]
                    parts38.append(f"{sc38}: K1 clause median access {fmt(v['acc'][1])} - SC_CENTRAL {fmt(v['acc'][0])} = "
                                   f"{fmt(v['acc'][1] - v['acc'][0])} (<= 0.005: {'PASS' if v['K1'] else 'FAIL'}); J clause "
                                   f"{v['c']}/{v['n']} (needs {v['n'] // 2 + 1}: {'PASS' if v['J'] else 'FAIL'}); access_auth "
                                   f"{fmt(an.med(sc38, ex(y), v['S'], 'access_auth'))} (SC_CENTRAL "
                                   f"{fmt(an.med('SC_CENTRAL', ex(y), v['S'], 'access_auth'))}); p_be38 {pbe38[sc38][y]}")
                claim_lines.append(f"[DETAIL CLAIM-38] {cfg_id(y)}: G38 {'PASS' if g['G38'] else 'FAIL'}; " + " | ".join(parts38) + ".")
            continue
        if cid == "CLAIM-48":
            # [I14] rate-gap credit restores access under the payer's cut (reporting claim; enters no gate or the seal)
            if not RVm:
                claim_line(cid, "FAIL", f"RV10 is empty: {NOEX}.")
                continue
            res48, ok_i = [], True
            for yg in RVm:
                y0 = twin_rg0(yg)
                sc48 = "SC_IDX_SUSPEND_CUT" if yg[3] == 1.0 else "SC_MCD_CUT"
                ss = cal[sc48]
                da = float(np.median(an.vals(sc48, ex(yg), ss, "access") - an.vals(sc48, ex(y0), ss, "access")))
                ds = float(np.nanmedian(an.vals(sc48, ex(yg), ss, "access_sd0") - an.vals(sc48, ex(y0), ss, "access_sd0")))
                ok_ = da >= 0.0 and ds >= 0.0
                ok_i = ok_i and ok_
                dJ = rg_lines.get(yg, {}).get(sc48, {}).get("dJ", (math.nan,) * 3)
                res48.append(f"{MI[yg]} {cfg_id(yg)} vs {MI[y0]} in {sc48} ({len(ss)} seeds): paired median d access {fmt(da)}, d "
                             f"access_sd0 {fmt(ds)} -> {'yes' if ok_ else 'no'}; K1s {fmt(G[yg]['K1s_val'])} (margin "
                             f"{fmt(G[yg]['K1s_val'] - 0.90)}) vs base {fmt(G[y0]['K1s_val'])}; K8c {fmt(G[yg]['K8c_val'])} (margin "
                             f"{fmt(G[yg]['K8c_val'] - 0.75)}) vs base {fmt(G[y0]['K8c_val'])}; K8a/K8b {fmt(G[yg]['K8a_val'])}/"
                             f"{fmt(G[yg]['K8b_val'])} vs {fmt(G[y0]['K8a_val'])}/{fmt(G[y0]['K8b_val'])}; RG/CB/U/RevS "
                             f"{fmt(an.med(sc48, ex(yg), ss, 'rg_phm'), 3)}/{fmt(an.med(sc48, ex(yg), ss, 'cbm_phm'), 3)}/"
                             f"{fmt(an.med(sc48, ex(yg), ss, 'rf_u_sum') / NMM, 3)}/{fmt(an.med(sc48, ex(yg), ss, 'revS_phm'), 3)} "
                             f"USD/hh-month; TR_pay {fmt(trp_med(sc48, ex(yg), ss), 3)}; paired J(x) - J(base) {fmt(dJ[0])} "
                             f"[{fmt(dJ[1])}, {fmt(dJ[2])}]")
            ok_ii = not any(k_ == "rate gap" or k_.startswith("rate gap ") for k_ in code_fail)
            ok_iii = all(nm in vmap and nm not in v_fail for nm in ("V1", "V3"))
            claim_line(cid, "PASS" if (ok_i and ok_ii and ok_iii) else "FAIL",
                       f"(i) access and access_sd0 not lower than base(x): {sum(1 for r_ in res48 if '-> yes' in r_)}/{len(RVm)} "
                       f"members ({'; '.join(res48)}); (ii) gp_t rule (I01, I02: gp^M = gp, CB_t = 0.50*(RG_t + pr_t*cov_t*AGM_tot_t)) "
                       f"and r_mcd + gp <= r_ref in every executed rg = 1 run: {'yes' if ok_ii else 'no ([CODE rate gap] failed)'}; "
                       f"(iii) V1 and V3 bitwise: {'yes' if ok_iii else 'no'}. A PASS says the lever restores access under an exogenous "
                       f"cut, not how the payer responds (CLAIM-49, CLAIM-50); reporting claim outside the seal condition. Detail on the "
                       f"[RATE GAP] lines.")
            continue
        if cid == "CLAIM-24":
            subj = [y for y in (T02, T03, T06, T07) if y in Rp]
            ok24 = {}
            for y in subj:
                bad_fl = [f for f in flags[y] if f in ("[K3-NOT-INTERIOR]", "[K3-OUT-OF-BAND]", "[TAU-CAP]", "[FA-JUMP]", "[MAX-EVAL]",
                                                       "[ANCHOR-OUT-OF-BAND]")]
                repro = (f"{P_star[y]:.4f}" == P10_REF[y]) if y in P10_REF else True
                ok24[y] = ("[IN-BAND]" in flags[y] and not bad_fl and n_eval[y] <= plan.max_eval and AB_LO <= P_star[y] <= AB_HI
                           and repro)
            nin = sum(ok24.values())
            claim_line(cid, "PASS" if (subj and all(ok24.values())) else "FAIL",
                       f"subjects in band {nin}/{len(subj)} (T02, T03 at the iter_009 tau*, T06, T07 by I08; interior band [1.15, 1.40]); "
                       f"failing {[MI[y] for y in subj if not ok24[y]] or 'none'}; traces on the [TAU BISECTION] lines.")
            for y in subj:
                claim_lines.append(f"[DETAIL CLAIM-24] {MI[y]} {cfg_id(y)}: {'PASS' if ok24[y] else 'FAIL'}: tau_sh "
                                   f"{format(tau_sh.get(y, math.nan), '.6g')}, evaluations "
                                   + ", ".join(f"({format(t_, '.6g')}, {p_:.4f})" for t_, p_ in traces[y])
                                   + f", n_eval {n_eval[y]}, tau* {format(tau_star[y], '.6g')}, P(tau*) {P_star[y]:.4f} (90% CI "
                                   f"[{p_ci[y][0]:.4f}, {p_ci[y][1]:.4f}]), all-seed P {fmt(p_all[y])}"
                                   + (f", iter_009 P(tau*) {P10_REF[y]} {'reproduced' if f'{P_star[y]:.4f}' == P10_REF[y] else 'NOT reproduced'}"
                                      if y in P10_REF else "")
                                   + f", K3 margin {fmt(G[y]['K3_m'])}, flags {' '.join(flags[y]) or 'none'}.")
            continue
        if cid == "CLAIM-47":
            f90 = L[0.90]["feas"]
            if f90 and not inv:
                claim_line(cid, "PASS", f"feasible members {len(f90)}/{len(members)} at theta = 0.90 on both seed sets: "
                                        f"{[cfg_id(c) for c in f90]}; x_rec(0.90) = {cfg_id(L[0.90]['x_rec'])}.")
            else:
                gA_n = {n: sum(1 for y in members if n in fA[y]) for n in GATE_NAMES}
                gB_n = {n: sum(1 for y in members if n in fB[y]) for n in GATE_NAMES}
                claim_line(cid, "FAIL", f"feasible members {len(f90)}/{len(members)} at theta = 0.90 on both seed sets"
                                        f"{' (and [INVALID-INVARIANTS] is set)' if inv else ''}; members failing each gate on A: "
                           + ", ".join(f"{n} {gA_n[n]}/{len(members)}" for n in GATE_NAMES) + "; on B: "
                           + ", ".join(f"{n} {gB_n[n]}/{len(members)}" for n in GATE_NAMES) + "; failing gates per member (A | B): "
                           + "; ".join(f"{MI[y]} {cfg_id(y)} {fA[y]} | {fB[y]}" for y in members)
                           + "; margins on the [INFEASIBILITY BOUNDARY] and [K4 COUNT] lines; iter_010 is left unsealed.")
            continue
        if cid == "CLAIM-49":
            ok_i, ok_ii, rows, n_tr, n_au = True, True, [], 0, 0
            npair = 0
            for y in [c for c in Y10 if c in members]:
                yF = VF10[y]
                if yF not in members:
                    continue
                for l_ in LAMS:
                    npair += 1
                    b0, bF = BR[y][l_], BR[yF][l_]
                    i_ok = okey(bF) >= okey(b0)
                    xF = ex(yF)
                    vals_ = []
                    ii_ok = True
                    for ss in (an.calibrated(bF, sA)[0], list(sA)):
                        a_, d_, f_ = an.med(bF, xF, ss, "access"), an.med(bF, xF, ss, "access_sd0"), q_fa(an.vals(bF, xF, ss, "FA"), 0.25)
                        ii_ok = ii_ok and a_ >= 0.90 and d_ >= 0.75 and f_ >= 1.0
                        vals_.append(f"{fmt(a_)}/{fmt(d_)}/{fmt(f_, 3)}")
                    trunc2 = okey(b0)[0] == 0.5 and okey(bF)[0] == 0.5
                    n_tr += int(trunc2)
                    n_au += int(b0 in M_AUTH) + int(bF in M_AUTH)
                    ok_i, ok_ii = ok_i and i_ok, ok_ii and ii_ok
                    if l_ in (0.0, 1.0, 25.0) or not (i_ok and ii_ok):
                        rows.append(f"{MI[y]}/{MI[yF]} lambda' {l_:g} (lambda at f 0.50/0.65 {0.5 * l_:g}/{0.35 * l_:g}): BR(y) {b0}, "
                                    f"BR(y^F) {bF}, BR(y^M) {BR.get(VM10[y], {}).get(l_, 'n/a')}; (i) {'yes' if i_ok else 'no'}; (ii) "
                                    f"access/access_sd0/p25 FA at BR(y^F) A {vals_[0]}, B {vals_[1]} -> {'yes' if ii_ok else 'no'}"
                                    f"{'; both menu-truncated' if trunc2 else ''}")
            if npair == 0:
                claim_line(cid, "FAIL", f"no (y, y^F) pair in the plan: {NOEX}.")
                continue
            exo = "; ".join(f"{MI[VF10[y]]} in SC_IDX_SUSPEND_CUT: K1s {fmt(G[VF10[y]]['K1s_val'])}, K8c {fmt(G[VF10[y]]['K8c_val'])}, "
                            f"p25 FA {fmt(q_fa(an.vals('SC_IDX_SUSPEND_CUT', ex(VF10[y]), cal['SC_IDX_SUSPEND_CUT'], 'FA'), 0.25), 3)}"
                            for y in Y10 if y in members and VF10[y] in members)
            claim_line(cid, "PASS" if (ok_i and ok_ii) else "FAIL",
                       f"(i) the credit does not tighten the payer's choice: {'yes' if ok_i else 'no (supports CH15)'}; (ii) access >= 0.90, "
                       f"access_sd0 >= 0.75 and p25 FA >= 1.0 at BR(y^F) on A and B: {'yes' if ok_ii else 'no'}; over {npair} pairs (y, "
                       f"lambda'); pairs with both BRs menu-truncated (M_rcut 0.5) {n_tr}/{npair}; BRs at an authorization option {n_au}; "
                       f"exogenous comparison: {exo}: " + " | ".join(rows) + ". Reporting claim outside the seal condition; enters no gate.")
            continue
        if cid == "CLAIM-50":
            ok_i, ok_ii, ok_iii, rows = True, False, True, []
            n50 = 0
            for y in [c for c in Y10 if c in members]:
                yF, yM = VF10[y], VM10[y]
                if yF not in members or yM not in members:
                    continue
                for l_ in LAMS:
                    n50 += 1
                    cM, cFv = okey(BR[yM][l_])[0], okey(BR[yF][l_])[0]
                    accM = an.med(BR[yM][l_], ex(yM), S_P, "acc36P")
                    acc0 = an.med(BR[y][l_], ex(y), S_P, "acc36P")
                    ok_i = ok_i and cM >= cFv
                    ok_ii = ok_ii or cM > cFv
                    iii_ = accM >= acc0 - 0.005
                    ok_iii = ok_iii and iii_
                    if l_ in (0.0, 1.0, 25.0) or not (cM >= cFv and iii_):
                        trm = trp_med(BR[yM][l_], ex(yM), S_P)
                        rows.append(f"{MI[y]} lambda' {l_:g}: BR(y^M) {BR[yM][l_]} (M_auth {okey(BR[yM][l_])[2]:g}) vs BR(y^F) "
                                    f"{BR[yF][l_]}; M_rcut {cM:g} vs {cFv:g}; acc36 at BR(y^M) {fmt(accM)} vs at BR(y) {fmt(acc0)} -> (iii) "
                                    f"{'yes' if iii_ else 'no'}; at BR(y^M) TR_pay {fmt(trm, 3)}, CB "
                                    f"{fmt(an.med(BR[yM][l_], ex(yM), S_P, 'cbm_phm'), 3)} USD/hh-month, TR_state (f 0.50/0.65) "
                                    f"{fmt(trm / 0.5, 3)}/{fmt(trm / 0.35, 3)}")
            if n50 == 0:
                claim_line(cid, "FAIL", f"no (y, y^F, y^M) triple in the plan: {NOEX}.")
                continue
            kv = "; ".join(f"{MI[VM10[y]]} vs {MI[VF10[y]]}: K1s {fmt(G[VM10[y]]['K1s_val'])}/{fmt(G[VF10[y]]['K1s_val'])}, K8c "
                           f"{fmt(G[VM10[y]]['K8c_val'])}/{fmt(G[VF10[y]]['K8c_val'])}, TRP max A "
                           f"{fmt(G[VM10[y]].get('TRP_mA', math.nan), 3)}/{fmt(G[VF10[y]].get('TRP_mA', math.nan), 3)}"
                           for y in Y10 if y in members and VM10[y] in members and VF10[y] in members)
            claim_line(cid, "PASS" if (ok_i and ok_ii and ok_iii) else "FAIL",
                       f"(i) M_rcut(BR(y^M)) >= M_rcut(BR(y^F)) for every pair: {'yes' if ok_i else 'no'}; (ii) strictly greater for at "
                       f"least one: {'yes' if ok_ii else 'no'}; (iii) acc36 at BR(y^M) >= acc36 at BR(y) - 0.005: {'yes' if ok_iii else 'no'}; "
                       f"over {n50} pairs; {kv}: " + " | ".join(rows) + ". Reporting claim outside the seal condition; enters no gate.")
            continue
        raise RuntimeError(f"claim {cid} has no implementation")
    h2h: list[str] = []

    # =================================================================== CODE section and calibration lists
    code_lines = []
    code_names = ["H1 fidelity (asserted at load)", "H3 P4 fidelity", "hard constants", "H4 calibration", "prior sampling",
                  "lever discipline", "hours conservation", "capacity and floors", "aide pool", "medicaid rate rule", "cost reports",
                  "fund and earmark", "voucher and fraud", "assets medicaid lookback", "pooling rule", "cohort accounting",
                  "choice twin reuse", "scenario shocks", "calibration sanity", "billing inflation", "run budget", "case-cost credit",
                  "bisection", "objective accounting", "credit cap", "iter_009 regression", "no relaxation",
                  "paired post-death", "rate gap", "seed-set rule", "payer best response", "frontier fields"]  # [F01-G04, H08, H03, H11]
    invariants_passed = not code_fail  # [H08, H03] analysis-stage checks (seed-set rule, payer best response) included
    n_all = len(all_runs) + len(reruns) + len(vruns)
    passed_names = [n for n in code_names if not any(k == n or k.startswith(n + " ") for k in code_fail)
                    and not (plan.smoke and n == "iter_009 regression")]  # the aggregate comparison needs the full seed sets
    code_lines.append((f"[CODE] ALL CODE INVARIANTS PASSED in every run ({len(all_runs)} stored + {n_F} Tier F re-runs + {n_V} Tier V "
                       f"runs): " if invariants_passed else "[INVALID-INVARIANTS] [CODE] Some CODE invariants FAILED (per run below); "
                       "passed: ") + "; ".join(passed_names) + f" ({n_all} runs checked).")
    for k, lst in sorted(code_fail.items()):
        code_lines.append(f"[CODE {k}] FAIL in {len(lst)} runs: " + ", ".join(f"({a}, {b}, {c})" for a, b, c in lst[:60])
                          + (" ..." if len(lst) > 60 else ""))
    code_lines.extend(h3_lines)
    code_lines.append(reg_txt)
    code_lines.append(f"[CODE choice twin reuse] Tier V ({n_V} counted runs, compared bitwise; labels and the SQ H3 arrays excluded): "
                      + "; ".join(reuse_txt) + f". Tier F: {len(reruns) - len(repro_fail)}/{len(reruns)} re-runs bitwise identical. "
                      f"SQ SC_PLANNING equals SC_CENTRAL bitwise in {plan_same}/{len(sA)} seeds.")
    a_lo = min(s["a_min"] for s in all_runs)
    a_hi = max(s["a_max"] for s in all_runs)
    id_max = max(s["a_identity_max"] for s in all_runs)
    acc_ck = sum(s["acc_chk"] for s in all_runs)
    mg = max(s["margin_chk_max"] for s in all_runs)
    code_lines.append(f"[CODE case-cost credit] gross-cost acceptance re-checked on {acc_ck} household-month requests; max agency margin "
                      f"deviation {mg:.3g} USD/h (tolerance 1e-9); max |sum a_h - (Out + CBc + PadCB + InflCB)| {id_max:.3g}; a_h,t min "
                      f"{a_lo:.6g}, max {a_hi:.4f}.")
    code_lines.append("[CODE no relaxation] no constraint dropped: Feas(theta) uses every gate of B.5 at every theta; there is no relaxation "
                      "step and no dropped-constraint list in iter_010 (G12, G38 and CLAIM-47 are release blockers; K3s, TRP and the K4 "
                      "seed count are gates, never relaxed).")
    cal_lines = []
    for sc in ["SC_CENTRAL"] + [s_ for s_ in ALL_SCENARIOS if s_ not in ("SC_CENTRAL", "SC_SIG0_CHECK")]:
        seeds_sc = sAll if sc == "SC_CENTRAL" else sA
        if all(an.cal_status(sc, s) is None for s in seeds_sc):
            continue
        _, _, unt = an.calibrated(sc, seeds_sc)
        fl_ = [f"{s}:{'/'.join((an.cal_status(sc, s) or {}).get('failed', ['missing']))}" for s in seeds_sc
               if not (an.cal_status(sc, s) or {}).get("calibrated", False)]
        sts = [an.cal_status(sc, s) for s in seeds_sc if an.cal_status(sc, s)]
        src = " (status from SC_CENTRAL)" if sc in CAL_FROM_CENTRAL else (" (own calibration, sig_acc = 0.20)" if sc == "SC_MCD_CUT_SIG20" else "")
        cal_lines.append(f"[CALIBRATION {sc}]{src} calibrated {len(seeds_sc) - len(fl_)}/{len(seeds_sc)}; excluded with failing criterion "
                         f"{fl_ or 'none'}{' -> UNTRUSTED, statistics over all seeds' if unt else ''}; kappa_G* median "
                         f"{np.median([x['kappa_star'] for x in sts]):.2f}; O1 burn-in median {np.median([x['o1_burn'] for x in sts]):.4f}; "
                         f"MCD share t=12..23 median {np.median([x['mcd_share_burn'] for x in sts]):.4f}; pool drift median "
                         f"{np.median([x['pool_drift'] for x in sts]):.4f}.")

    # =================================================================== iter_005 sec 15 items that still apply
    diag: list[str] = []
    base_set = L[0.90]["feas"] or members
    base_lab = "Feas(0.90)" if L[0.90]["feas"] else "R10 (Feas(0.90) is empty; stated)"
    w_arg = {w2: argmin(base_set, {c: float(np.median(an.Js("SC_CENTRAL", ex(c), seeds64, w=weights_o2(w2)))) for c in base_set})
             for w2 in (0.10, 0.30)}
    x_star_b = argmin(base_set, mJ)
    x_alive = argmin(base_set, {c: float(np.median(an.Js("SC_CENTRAL", ex(c), seeds64, o2key="O2_alive"))) for c in base_set})
    x_old = argmin(base_set, {c: float(np.median(an.Js("SC_CENTRAL", ex(c), seeds64, o2key="O2_chat", o4key="O4_unw"))) for c in base_set})
    x_noext = argmin(base_set, {c: float(np.median(an.Js("SC_CENTRAL", ex(c), seeds64, o2key="O2_noext"))) for c in base_set})

    def jref_med(sc: str, c: Combo) -> float:
        return float(np.median(an.Js(sc, ex(c), both(sc)[0] if sc != "SC_CENTRAL" else calA, ref_sc="SC_CENTRAL")))

    Jw = {c: 0.60 * jref_med("SC_CENTRAL", c) + 0.10 * jref_med("SC_GRAY_SHOCK", c) + 0.10 * jref_med("SC_ASSET", c)
          + 0.10 * jref_med("SC_MCD_CUT", c) + 0.10 * jref_med("SC_IDX_SUSPEND_CUT", c) for c in members}
    x_w = argmin(base_set, Jw)
    diag.append(inv + f"[LEADER weight sensitivity] over {base_lab}: argmin J~ {cfg_id(x_star_b)}; O2 weight 0.10 {cfg_id(w_arg[0.10])}, "
                f"0.30 {cfg_id(w_arg[0.30])}.")
    diag.append(inv + f"[LEADER mortality accounting] over {base_lab}: argmin with O2_alive {cfg_id(x_alive)}"
                f"{' [MORTALITY-ACCOUNTING-SENSITIVE]' if x_alive != x_star_b else ' (same)'}; with O2_chat and O4_unw {cfg_id(x_old)}"
                f"{' [MORTALITY-ACCOUNTING-SENSITIVE]' if x_old != x_star_b else ' (same)'}; without ExtPub {cfg_id(x_noext)}"
                f"{' [SPILLOVER-SENSITIVE]' if x_noext != x_star_b else ' (same)'}.")
    diag.append(inv + f"[LEADER scenario-weighted] over {base_lab}: x*_w = {cfg_id(x_w)} (J_w {Jw[x_w]:.4f}); J_w per member "
                + ", ".join(f"{cfg_id(c)} {Jw[c]:.4f}" for c in members) + ".")
    cs_flags = []
    for th in THETAS:
        a_, b_ = L[th], Lall[th]
        if [cfg_id(c) for c in a_["feas"]] != [cfg_id(c) for c in b_["feas"]] or a_["decision"] != b_["decision"]:
            cs_flags.append(f"theta {th:.3f}: Feas {[cfg_id(c) for c in b_['feas']] or 'empty'}, decision {b_['decision']}")
    gate_chg = [f"{cfg_id(y)} {n}" for y in members for n in GATE_NAMES if gate_pass(G[y], n, 0.90) != gate_pass(Gall[y], n, 0.90)]
    diag.append(inv + f"[LEADER all seeds] every decision recomputed on all seeds (S_B -> {len(sAll)}, scenario sets -> {len(sA)}): "
                + ("[CALIBRATION-SENSITIVE] " + "; ".join(cs_flags) if cs_flags else "no decision changes")
                + f"; gate results that change at 0.90: {gate_chg or 'none'}.")
    rank_txt = []
    rank_subj = [("T06", T06), ("T07", T07)] + [(f"decision({th:.3f})", L[th]["x_rec"]) for th in THETAS
                                             if L[th]["feas"] and L[th]["verdict"] == "IMPROVEMENT"]
    for sc in RANK_SC:
        rs = run_set(sc)
        if not rs:
            rank_txt.append(f"{sc} run set empty")
            continue
        top = math.floor(0.25 * len(rs))  # [H01] S-H11
        rank_txt.append(f"{sc} ({'R10c_I1' if sc in TIER_C_I1 else ('R10c+' if sc in TIER_C_RP else 'R10c')}, top {top}): "
                        + ", ".join(f"{lab} {rank(sc, c)[0]}/{len(rs)}" + (" robust" if robust(sc, c) else (" not in set" if rank(sc, c)[0] < 0 else " NOT robust"))
                                    for lab, c in rank_subj))
    diag.append("[DECISION ROBUSTNESS] ranks by median J within each scenario's run set (J_ref where no SQ run exists; top 25% = rank "
                "<= floor(0.25 x set size), E.3 S-H11): " + "; ".join(rank_txt) + ".")
    for lab, c in (("T06", T06), ("T07", T07), ("SQ", SQ)):
        js = Jd[c]
        exm = np.array([an.r("SC_CENTRAL", ex(c), s)["exit_month"] >= 0 for s in seeds64])
        diag.append(f"[VENDOR SURVIVAL {lab}] median J with the vendor surviving to t=143 "
                    f"{fmt(float(np.median(js[~exm])) if (~exm).any() else math.nan)} ({int((~exm).sum())} seeds), with exit "
                    f"{fmt(float(np.median(js[exm])) if exm.any() else math.nan)} ({int(exm.sum())} seeds).")

    def ch2(sc: str, c: Combo) -> tuple[float, float, int]:
        per_seed, ae_r, ae_t, n_ad = [], 0, 0, 0
        for s in sA:
            main = an.r(sc, c, s)["adopters"]
            tw_ = an.res[(sc, False, c, s)]["twin_out"]
            rat = []
            for hid, at, paid, aen in main:
                tr_ = tw_.get(hid)
                if tr_ is None:
                    continue
                n_ad += 1
                ae_r += aen
                ae_t += tr_[1]
                if tr_[0] > 0:
                    rat.append(paid / tr_[0] - 1.0)
            if rat:
                per_seed.append(float(np.mean(rat)))
        return (float(np.median(per_seed)) if per_seed else math.nan, (ae_r / ae_t) if ae_t else math.nan, n_ad)

    ch_lines = []
    ch_lines.append("[CH1] per member (SC_CENTRAL, S_B): " + "; ".join(
        f"{cfg_id(c)} liquid12 {fmt(an.med('SC_CENTRAL', ex(c), seeds64, 'ch1_liquid12'))}, top-decile Rev share "
        f"{fmt(an.med('SC_CENTRAL', ex(c), seeds64, 'ch1_topdecile_rev_share'))}, FA median {fmt(q_fa(an.vals('SC_CENTRAL', ex(c), seeds64, 'FA'), 0.5), 3)}"
        for c in members) + ".")
    c2p = []
    for c in R7m:  # [G06] Tier E twins exist for the R7 configurations only
        v = ch2("SC_CENTRAL", ex(c))
        vv = ("supported in-sim" if (not math.isnan(v[0]) and v[0] > -0.05) else
              ("falsified in-sim" if (not math.isnan(v[0]) and v[0] <= -0.10 and not math.isnan(v[1]) and v[1] <= 1.0) else "inconclusive"))
        c2p.append(f"{cfg_id(c)} paid-hours change {fmt(v[0])}, AE ratio {fmt(v[1])} ({v[2]} adopters) -> {vv}")
    ch_lines.append("[CH2] Tier E RaaS-disabled twins (SC_CENTRAL, 101..116): " + "; ".join(c2p) + ".")
    ch_lines.append("[CH3] per member: " + "; ".join(
        f"{cfg_id(c)} vendor margin {fmt(an.med('SC_CENTRAL', ex(c), seeds64, 'ch3_vendor_margin'))}, exit share "
        f"{np.mean([an.r('SC_CENTRAL', ex(c), s)['exit_month'] >= 0 for s in seeds64]):.3f}, median exit month "
        f"{fmt(float(np.median([an.r('SC_CENTRAL', ex(c), s)['exit_month'] for s in seeds64 if an.r('SC_CENTRAL', ex(c), s)['exit_month'] >= 0])) if any(an.r('SC_CENTRAL', ex(c), s)['exit_month'] >= 0 for s in seeds64) else math.nan, 1)}"
        for c in members) + f"; c_full median {np.median([an.r('SC_CENTRAL', SQ, s)['c_full'] for s in seeds64]):.1f}; the retention "
        "falsifier needs SC_CH3_COPAY0, which is retired in iter_006: that part is not run.")
    xF, x20 = ex(M09) if M09 in members else None, SQ
    if xF is not None:
        fe_c = float(np.median(an.vals("SC_CENTRAL", xF, sA, "O1") - an.vals("SC_CENTRAL", x20, sA, "O1")))
        fe_h = float(np.median(an.vals("SC_GRAY_HIGH", xF, sA, "O1") - an.vals("SC_GRAY_HIGH", x20, sA, "O1")))
        ch_lines.append(f"[CH4] floor pair (M09 {cfg_id(M09)}, SQ): O1 difference SC_CENTRAL {fe_c:.4f}, SC_GRAY_HIGH {fe_h:.4f} -> "
                        f"{'supported in-sim' if abs(fe_c) >= 2.0 * abs(fe_h) else 'not supported in-sim'} (the pair also differs in tau*).")
    a5 = {sc: (an.med(sc, SQ, sA if sc != "SC_CENTRAL" else seeds64, "acc"), an.med(sc, SQ, sA if sc != "SC_CENTRAL" else seeds64, "access"))
          for sc in ("SC_CENTRAL", "SC_MCD_CUT", "SC_IDX_SUSPEND_CUT")}
    ch_lines.append("[CH5] SQ agency acceptance / access: " + "; ".join(f"{k} {fmt(v[0])} / {fmt(v[1])}" for k, v in a5.items())
                    + f" -> {'falsified in-sim' if a5['SC_CENTRAL'][0] < 0.5 else 'not falsified'} (acceptance < 0.50 falsifies).")
    if M09 in members:
        for sc in ("SC_CENTRAL", "SC_OUTSIDE"):
            c8, c0 = ex(H2), ex(M09)
            dh, dr = [], []
            for s in sA:
                a8, a0 = an.r(sc, c8, s), an.r(sc, c0, s)
                dh.append(a8["formal_head_late"] / max(a0["formal_head_late"], 1e-9) - 1.0)
                dr.append((a8["formal_wage_late"] / a8["outside_wage_late"]) / (a0["formal_wage_late"] / a0["outside_wage_late"]) - 1.0)
            mh, mr = float(np.median(dh)), float(np.median(dr))
            v6 = ("falsified in-sim" if (mh >= 0.05 and abs(mr) < 0.02) else
                  ("supported in-sim" if (mh < 0.01 or (mh >= 0.05 and mr >= 0.02)) else "inconclusive"))
            ch_lines.append(f"[CH6 {sc}] credit pair (M15 {cfg_id(H2)}, M09 {cfg_id(M09)}; also differs in sco, k and tau*) t=120..143: "
                            f"d_head {mh:.4f}, d_ratio {mr:.4f} -> {v6}.")
        for sc in ("SC_CENTRAL", "SC_CHURN_HIGH"):
            rets, ents, shr, drs, gam = [], [], [], [], []
            for s in sA:
                aF, a20 = an.r(sc, xF, s), an.r(sc, x20, s)
                r_ = a20["f_seps"] - aF["f_seps"]
                e_ = aF["f_ents"] - a20["f_ents"]
                rets.append(r_)
                ents.append(e_)
                if r_ + e_ > 0:
                    shr.append(r_ / (r_ + e_))
                    gam.append(aF["gamma_ret"])
                drs.append((aF["formal_wage_late"] / aF["outside_wage_late"]) / (a20["formal_wage_late"] / a20["outside_wage_late"]) - 1.0)
            msr = float(np.median(shr)) if shr else math.nan
            sep_sq = an.med(sc, SQ, sA, "ch7_formal_sep_annual")
            fals = (float(np.median(rets)) <= 0 and float(np.median(drs)) > 0.02) or sep_sq < 0.15
            rho = float(spearmanr(shr, gam).correlation) if len(shr) >= 3 else math.nan
            v7 = "falsified in-sim" if fals else ("supported in-sim" if (not math.isnan(msr) and msr >= 0.5) else "not supported in-sim")
            ch_lines.append(f"[CH7 {sc}] floor pair (M09, SQ): median Ret {np.median(rets):.1f}, Ent {np.median(ents):.1f}, share_ret "
                            f"{fmt(msr)}, d_ratio {np.median(drs):.4f}; SQ annual formal separation rate {fmt(sep_sq)}; "
                            f"Spearman(share_ret, gamma_ret) {fmt(rho)} -> {v7}.")
        r9, f9, d9 = [], [], []
        for s in sA:
            aF, a20 = an.r("SC_CENTRAL", xF, s), an.r("SC_CENTRAL", x20, s)
            dp, dt_, dfi, dip = (aF["ch9_paid"] - a20["ch9_paid"], aF["ch9_total"] - a20["ch9_total"], aF["ch9_fip"] - a20["ch9_fip"],
                                 aF["ch9_ip"] - a20["ch9_ip"])
            d9.append((dp, dt_, dfi, dip))
            if dp > 0:
                r9.append(dt_ / dp)
            if dip > 0:
                f9.append(dfi / dip)
        m9 = float(np.median(r9)) if r9 else math.nan
        mf9 = float(np.median(f9)) if f9 else math.nan
        if (not math.isnan(m9) and m9 >= 0.8) or (not math.isnan(mf9) and mf9 < 0.20):
            v9 = "falsified in-sim"
        elif not math.isnan(m9) and m9 <= 0.5:
            v9 = "supported in-sim"
        else:
            v9 = "inconclusive" if not math.isnan(m9) else "undefined (d_paid <= 0 in every seed)"
        md9 = np.median(np.array(d9), axis=0)
        ch_lines.append(f"[CH9] floor pair (M09, SQ), SC_CENTRAL 101..116: median d_paid {md9[0]:.1f}, d_total {md9[1]:.1f}, d_fip "
                        f"{md9[2]:.1f}, d_ip {md9[3]:.1f} hours; ch9_ratio {fmt(m9)} ({len(r9)} seeds), d_fip/d_ip {fmt(mf9)} -> {v9}.")
    ch11 = []
    for lab, c in (("T06", ex(T06)), ("T07", ex(T07)), ("SQ", SQ)):
        dd_: dict[str, list[float]] = {"s59_auth": [], "s59_tot": [], "s59_ae": []}
        for s in sA:
            a_, b_ = an.r("SC_AUTH_CUT", c, s), an.r("SC_CENTRAL", c, s)
            if b_["s59_mm"] == 0:
                continue
            for k_ in dd_:
                if b_[k_] and not math.isnan(b_[k_]) and b_[k_] != 0.0:
                    dd_[k_].append((a_[k_] - b_[k_]) / b_[k_])
        md = {k_: (float(np.median(v)) if v else math.nan) for k_, v in dd_.items()}
        ver = ("falsified in-sim" if (md["s59_tot"] > -0.05 or md["s59_ae"] <= 0.0) else "supported in-sim") \
            if not (math.isnan(md["s59_tot"]) or math.isnan(md["s59_ae"])) else "not testable (empty S59)"
        ch11.append(f"{lab} {cfg_id(c)}: median d_auth {fmt(md['s59_auth'])}, d_tot {fmt(md['s59_tot'])}, d_ae {fmt(md['s59_ae'])} -> {ver}; "
                    f"change in access_auth {fmt(an.med('SC_AUTH_CUT', c, sA, 'access_auth') - an.med('SC_CENTRAL', c, sA, 'access_auth'))}")
    ch_lines.append("[CH11] paired SC_AUTH_CUT vs SC_CENTRAL, seeds 101..116, fixed set S59: " + "; ".join(ch11) + ".")
    ch_lines.append("[CH13] the k-twin pairs (Tier T) are retired in iter_010 (R10 pruning): not run.")
    if M09 not in members:
        ch_lines.append("[CH4, CH6, CH7, CH9] the M09 floor pair is retired in R10 (no member differs from another in the floor alone "
                        "with the same tau*): not evaluated; the F = 35 vs F = 30 contrast is on the [COMPARISON R10] lines.")
    d20 = []
    for lab, c in (("T06", ex(T06)), ("T07", ex(T07)), ("SQ", SQ)):
        def g_(k_: str, c: Combo = c) -> str:
            return fmt(an.med("SC_CENTRAL", c, seeds64, k_))
        d20.append(f"{lab} {cfg_id(c)}: family-IP hours {g_('fip_phm')} per hh-month (share of IP {g_('fip_share_ip')}, of Medicaid "
                   f"{g_('fip_share_mcd')}), FamPay {g_('fampay_phm')}; access_sd0 {g_('access_sd0')}, access_sd1 {g_('access_sd1')}, "
                   f"access_ex_fip {g_('access_ex_fip')}; M_sp max {g_('msp_max')}, ext {g_('ext_phm')}; relE {g_('relE_mean')}, uf "
                   f"{g_('uf_mean')}, entrants/month {g_('ents_per_month')}; Credit {g_('credit_phm')} USD/hh-month, mean (1 + k z_h) "
                   f"{g_('cr_mean_1kz')}, share paid above 8 {g_('cr_gt8_share')}; O2 {g_('O2')}, O2_chat {g_('O2_chat')}, O2_noext "
                   f"{g_('O2_noext')}, O4 {g_('O4')}, O4_unw {g_('O4_unw')}, ExtPub {g_('extpub_phm')}; conversion share t=24/143 "
                   f"{g_('conv_share_24')}/{g_('conv_share_143')}; authorization drift {g_('auth_drift')}, access_auth {g_('access_auth')}")
    diag.append("[D20/D41 DIAGNOSTICS] (SC_CENTRAL, S_B; voucher, b_up and reserve items retired) " + " | ".join(d20) + ".")
    nb_txt = []
    for sc in TIER_C_RP:
        for c in Rp7:
            cs_ = jref_seeds(sc)
            rr_ = [an.r(sc, ex(c), s) for s in cs_]
            pp = np.median(np.array([x["pr_path"] for x in rr_]), axis=0)
            nb_txt.append(f"{sc} {cfg_id(c)}: median min pr_t {float(np.median([x['pr_min'] for x in rr_])):.4f}, months with pr < 1 "
                          f"{float(np.median([x['pr_lt1_months'] for x in rr_])):.1f}, median pr_t path at t=24,36,...,132 "
                          f"{[round(float(v), 3) for v in pp[::12]]}, rationed IP hours {float(np.median([x['rationed_phm'] for x in rr_])):.3f} "
                          f"per hh-month (share {float(np.median([x['rationed_ip_share'] for x in rr_])):.4f})")
    diag.append("[D20 NO-BACKSTOP AND REPEAL] " + ("; ".join(nb_txt) if nb_txt else "R10c+ is empty: not run") + ".")
    cfl = [s["cf_min"] for s in all_runs if not math.isnan(s["cf_min"])]
    diag.append(f"[D41 a_h, chat_h, cf_h] over all stored runs: a_h,t min {a_lo:.6g}, median of run medians "
                f"{float(np.nanmedian([s['a_med'] for s in all_runs])):.4f}, max {a_hi:.4f}; chat_h min "
                f"{fmt(float(np.nanmin([s['chat_min'] for s in all_runs])), 6)}, median {fmt(float(np.nanmedian([s['chat_med'] for s in all_runs])))}, "
                f"max {fmt(float(np.nanmax([s['chat_max'] for s in all_runs])))}; cf_h,t min {fmt(min(cfl)) if cfl else 'n/a'}, median of run "
                f"medians {fmt(float(np.nanmedian([s['cf_med'] for s in all_runs])), 3)}, max "
                f"{fmt(max(s['cf_max'] for s in all_runs if not math.isnan(s['cf_max'])), 3) if cfl else 'n/a'}.")
    diag.append("[K1 METRIC AT M_rcut 1/0.9/0.8] median access per member (calibrated seeds of 101..116): " + "; ".join(
        f"{cfg_id(c)} " + "/".join(fmt(an.med(sc, ex(c), cal_cut[sc], 'access')) for sc in ("SC_CENTRAL", "SC_MCD_CUT", "SC_MCD_CUT20"))
        for c in members) + ".")
    diag.append("[AUTHORIZATION DRIFT] median auth_drift SC_CENTRAL / SC_AUTH_CUT per member: " + "; ".join(
        f"{cfg_id(c)} {fmt(an.med('SC_CENTRAL', ex(c), calA, 'auth_drift'), 3)}/{fmt(an.med('SC_AUTH_CUT', ex(c), cal['SC_AUTH_CUT'], 'auth_drift'), 3)}"
        for c in members) + "; CH11 on the [CH11] line.")
    diag.append("[TIER V] " + "; ".join(reuse_txt) + ".")
    diag.append("no constraint dropped: iter_010 has no relaxation step (B.5, E06, D.8); every gate is enforced at every theta; K1s and K8c "
                "remain feasibility gates.")

    # =================================================================== Pareto frontier entries [E13]
    obj_names = [o["name"] for o in _SPEC["planner_objectives"]]
    objs = ["O1", "O2", "O3", "O4"]
    if PF[0.90]:
        front = list(PF[0.90])
        front.sort(key=lambda c: (c != L[0.90]["x_rec"], mJ[c], lexkey(ex(c))))
    else:
        front = list(PF_all)  # [I16] PF_all over R10

    def policy(c: Combo) -> PolicyCandidate:
        xc = ex(c)
        b_ = twin_rg0(c)  # [H11] base(c): its accepted Tier B (M16: Tier B16) result carries the K3 fields

        def sn(v: Any) -> float:
            return float(v)  # [H11] raw value; undefined (inf, NaN) values are omitted below, never replaced by a sentinel
        met: dict[str, float] = {}
        p90: dict[str, float] = {}
        for o, nm in zip(objs, obj_names):
            v = an.vals("SC_CENTRAL", xc, seeds64, o)
            met[nm] = float(np.median(v))
            p90[nm] = float(np.percentile(v, 90))
        met["J"] = float(np.median(Jd[c]))
        p90["J"] = float(np.percentile(Jd[c], 90))
        met["J_ref"] = met["J"]
        g = G[c]
        for th in THETAS:
            met[f"K1_{int(round(th * 1000)):04d}_pass"] = 1.0 if g[f"K1_{th}"] else 0.0
        for n in ("K1s", "K2", "K3", "K4", "K5", "K6", "K7", "K8", "K8a", "K8b", "K8c", "G12", "G38"):
            met[n + "_pass"] = 1.0 if g[n] else 0.0
        met["feasible_k1_0900"] = 1.0 if c in L[0.90]["feas"] else 0.0
        met["nondominated_all"] = 1.0 if c in PF_all else 0.0
        met["K1_median_access"] = sn(g["K1a_val"])
        met["K1_p23_ci_lower"] = sn(g["K1b_lo"])
        met["K1s_median_access"] = sn(g["K1s_val"])
        met["K2_ci_lower_O4_diff"] = sn(g["K2_lo"])
        met["K3_P_tau_star"] = sn(P_star[c])
        met["K4_seed_share_O1_alive"] = sn(g["K4_share"])
        met["K4_median_O1_ratio"] = sn(g["K4_ratio"])
        met["K5_ci_lower_death_diff"] = sn(g["K5_lo"])
        for n in ("K8a", "K8b", "K8c"):
            met[n + "_median_access_sd0"] = sn(g[n + "_val"])
        met["G12_violations"] = float(len(g["G12_viol"]))
        met["G38_J_clause_count"] = float(g["G38_c"])
        met["code_failures"] = float(g["CODE_n"])
        met["tau_star"] = float(tau_star[c])
        met["tau_sh"] = float(tau_sh.get(c, 0.0))
        met["n_eval"] = float(n_eval[c])
        met["invalid_invariants"] = 0.0 if invariants_passed else 1.0
        met["J_w"] = float(Jw[c])
        met["J_007"] = float(np.median([an.J007("SC_CENTRAL", xc, s) for s in seeds64]))  # [G01] reported
        for k_ in ("O2_pub", "O2_shadow", "O2_repl", "O2_007", "O4_007", "UNphm", "RHphm", "rg_phm"):  # [G13]
            met[k_] = sn(an.med("SC_CENTRAL", xc, seeds64, k_))
        met["improves_on_sq"] = 1.0 if improves_sq.get(c, False) else 0.0
        met["K1s_margin"] = sn(g["K1s_val"] - 0.90)
        for n_ in ("K8a", "K8b", "K8c"):
            met[n_ + "_margin"] = sn(g[n_ + "_val"] - K8_FLOOR[n_])
        met["P_tau_star"] = sn(P_star[c])
        met["suspension_rate_gap_credit"] = float(c[12])
        met["G38_J_clause_count_cut95"] = float(g["G38_sc"]["SC_AUTH_CUT95"]["c"])
        if tau_star[b_] > 0.0:  # [H11] from base(c), no 1e9 sentinel; de minimis bases omit both fields
            met["K3_P_all_seeds"] = float(p_all[b_])
            met["K3_interior_band"] = 1.0 if AB_LO <= P_star[b_] <= AB_HI else 0.0
            if abs(met["K3_P_all_seeds"] - q_fa(an.vals("SC_CENTRAL", ex(b_), list(sAll), "FA"), 0.25)) > 1e-12:
                cf_add("frontier fields", -1, f"{cfg_id(c)} K3_P_all_seeds", "SC_CENTRAL")
        else:
            met["K3_de_minimis"] = 1.0
        # [H16] iter_009 fields
        met["K3s_pass"] = 1.0 if g["K3s"] else 0.0
        if c in K3S:  # [I16] every member in the K3s scope
            met["K3s_min_p25_A"], met["K3s_min_p25_B"] = float(K3S[c]["min_A"]), float(K3S[c]["min_B"])
            met["FA_E_min_p25_A"] = float(k3s_stat(xc, key="FA_E")["min_A"])
        met["TRP_pass"] = 1.0 if g["TRP"] else 0.0
        if c in TRPS:
            met["TRP_max_median_A"], met["TRP_max_median_B"] = float(TRPS[c]["max_A"]), float(TRPS[c]["max_B"])
        kx = K4X.get(twin_rg0(c))
        if kx is not None:
            met["K4_O1_count_A"], met["K4_O1_count_B"] = float(kx["O1_A"][0]), float(kx["O1_B"][0])
            met["K4_lowsns_count"], met["K4_lowsns_n"] = float(kx["low"][0]), float(kx["low"][1])
            if "N" in kx and c in R7m:
                met["K4_sns06_count"], met["K4_sns06_n"] = float(kx["N"][0]), float(kx["N"][1])
        met["dw_phm"] = sn(an.med("SC_CENTRAL", xc, seeds64, "dw_phm"))
        met["dw_phm_tau"] = sn(an.med("SC_CENTRAL", xc, seeds64, "dw_phm_tau"))
        for set_, kk in (("A", K4C[c]["A"]), ("B", K4C[c]["B"])):
            met[f"K4_count_{set_}"] = float(kk["c4"])
            met[f"K4_margin_{set_}"] = float(kk["margin"])
            met[f"K4_ci_lo_{set_}"], met[f"K4_ci_hi_{set_}"] = float(kk["ci"][0]), float(kk["ci"][1])
        met["gates_pass_A"] = 1.0 if not fA[c] else 0.0
        met["gates_pass_B"] = 1.0 if not fB[c] else 0.0
        met["K3s_pass_both"] = 1.0 if g["K3s"] else 0.0
        if c in RVm:
            met["s_star"] = float(s_star[c])
            met["n_s"] = float(n_s[c])
        met["claim47_feasible"] = 1.0 if c in L[0.90]["feas"] else 0.0
        for key in DIAG_KEYS:
            met[key] = sn(an.med("SC_CENTRAL", xc, seeds64, key))
        met["FA_median"] = sn(q_fa(an.vals("SC_CENTRAL", xc, seeds64, "FA"), 0.5))
        met["n_seeds"] = float(len(seeds64))
        met = clean_metrics(met)
        p90 = {k_: v_ for k_, v_ in p90.items() if k_ in met and math.isfinite(v_) and abs(v_) < 1e8}
        return PolicyCandidate(policy_id=pid_of(xc), levers=dict(zip(LEVER_KEYS, [float(xc[i]) for i in LEVER_IDX])),
                               metrics=met, metrics_p90=p90, scenario="SC_CENTRAL")

    front = [c for k_, c in enumerate(front) if pid_of(ex(c)) not in [pid_of(ex(d)) for d in front[:k_]]]  # E.7-edge dedupe
    frontier = [policy(c) for c in front]
    for row in frontier:  # [CODE frontier fields] no 1e9, inf or NaN in any row
        if any((not math.isfinite(v)) or abs(v) >= 1e8 for v in list(row.metrics.values()) + list(row.metrics_p90.values())):
            cf_add("frontier fields", -1, f"{row.policy_id} carries a sentinel or non-finite value", "SC_CENTRAL")
    sq_med = {o: an.med("SC_CENTRAL", SQ, seeds64, o) for o in objs}
    pf_line = (f"[PARETO] pareto_frontier = {'PF(0.90) (feasible)' if PF[0.90] else 'PF_all over R10 (NOT feasible or recommended policies; feasible_k1_0900 = 0)'}: "
               f"{[cfg_id(c) for c in front]}; PF_all = {[cfg_id(c) for c in PF_all]}; SQ reference row O1 {sq_med['O1']:.4f}, O2 "
               f"{sq_med['O2']:.2f}, O3 {sq_med['O3']:.4f}, O4 {sq_med['O4']:.3f}, J 1.0000.")

    # =================================================================== assemble anomalies in the B.11 order
    anomalies.extend(new7)
    anomalies.extend(h2h)
    anomalies.extend(claim_lines)
    anomalies.extend(code_lines)
    anomalies.extend(cal_lines)
    anomalies.extend(diag)
    anomalies.extend(ch_lines)
    anomalies.append(pf_line)
    anomalies.append(bench_txt)
    by_tier = dict(sw.by_tier)
    anomalies.append(f"[RUNS] executed {sw.n_runs} runs ({sw.n_cached} served from the checkpoint of an earlier process); F.12 formula "
                     f"16|A0| A0 + 48|R10_0| + 64 sum n_eval B + 18*16|R10c| C + 3*16|I1| CI + 2*16|R10c+| CR + 16|R10c_cf+| CC + "
                     f"16(|R10c_cf+| + 1) H + 16|R10c| E + 15*16|I1| P + 20*16 sum n_s S + 64|N| N + 2|F seeds| F + |V| V (seed sets "
                     f"{len(sA)}/{len(sAll)}) = {n_formula} with |A0| {len(a0_c)}, |R10_0| {len(R6_0)}, |R10c| {len(R7m)}, |I1| {len(I1)}, "
                     f"|R10c+| {len(Rp7)}, |R10c_cf+| {len(CFP)}, |RV10| {len(RVm)}, |N| {len(N_m)}, |V| {len(v_specs)}; n_eval "
                     f"{', '.join(f'{MI[y]} {n_eval[y]}' for y in Rp)} (sum {sum(n_eval[y] for y in Rp)}), n_s "
                     f"{', '.join(f'{MI[z]} {n_s[z]}' for z in RVm)} (sum {sum(n_s.values())}); closed form 3379 + 64(n_eval(T06) + "
                     f"n_eval(T07)) + 320 sum n_s (bound 7,603) -> {'match' if sw.n_runs == n_formula else 'MISMATCH'}; by tier "
                     f"{dict(sorted(by_tier.items()))}; pair-cache files written {n_writes[0]} (<= 144); benchmark {t_bench:.3f} s wall "
                     f"per run; measured {per_run_measured():.3f} s per executed run; elapsed {t_elapsed:.0f} s on {workers} worker "
                     f"processes (guard {GUARD_MIN:.0f} min); runtime-guard projections (min) {guard_log}; peak pair-cache disk use "
                     f"{peak_disk[0] / 1e9:.2f} GB in {n_pair_files} files (deleted after the sweep).")
    anomalies.extend(IMPL_NOTES)
    anomalies.extend(IMPLEMENTER_QUESTIONS)
    conv = float(np.median([s["conv_step"] for s in all_runs if s["raas"]]))
    result = SimResultsContract(
        run_id=ITER, invariants_passed=invariants_passed, convergence_step_median=conv, pareto_frontier=frontier,
        anomalies=anomalies, spec_sha256=spec_sha, seeds_run=sorted(set(sAll)), n_runs=sw.n_runs,
        code_ref=f"domains/elder_care_raas/pipelines/sim/sim_iter_010.py@{git_ref()}",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result.model_dump(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def run_benchmark(workers: int) -> None:
    """F.12 benchmark step alone: the 48 Tier A0 runs (T01, T06, T07 at tau = 0, seeds 101..116), projection RUN_BOUND x t."""
    sw = Sweep(workers)
    t0 = time.time()
    sw.run(make_tasks("A0", "SC_CENTRAL", SEEDS_A, [SQ, T06, T07], chunk=3), keep=False)
    sw.close()
    dt = time.time() - t0
    per = dt / sw.n_runs
    proj = per * RUN_BOUND / 60
    print(f"benchmark: {sw.n_runs} Tier A0 runs (T01, T06, T07, seeds 101..116) in {dt:.1f}s on {workers} workers -> "
          f"{per:.3f}s wall per run; {RUN_BOUND} x {per:.3f} = {proj:.1f} min (STOP above {GUARD_MIN:.0f}) -> "
          f"{'STOP' if proj > GUARD_MIN else 'go'} [I15]")


def main() -> None:
    ap = argparse.ArgumentParser(description="iter_010 simulation (Agent 3). The full sweep writes runs/iter_010/03_sim_results.json.")
    ap.add_argument("--benchmark", action="store_true", help="run only the B.10 benchmark step (32 runs) and print the projection")
    ap.add_argument("--smoke", action="store_true", help="small structural run (2+2 seeds, 5 members); output under /tmp only")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--out", type=Path, default=None, help="output path (default runs/iter_010/03_sim_results.json; "
                                                           "/tmp/sim_iter_010_smoke.json with --smoke)")
    ap.add_argument("--checkpoint-dir", type=Path, default=None,
                    help="checkpoint directory (default /tmp/sim_iter_010_ckpt, /tmp/sim_iter_010_smoke_ckpt with --smoke)")
    ap.add_argument("--resume", action="store_true", help="reuse completed tasks from the checkpoint directory")
    ap.add_argument("--owner-approved-budget", action="store_true",
                    help="the project owner approved running past the 75-min projection (no stop at the benchmark or the guards; "
                         "the run bound still applies); recorded on the [RUN BUDGET benchmark] line")
    ap.add_argument("--no-checkpoint", action="store_true")
    a = ap.parse_args()
    if a.benchmark:
        run_benchmark(a.workers)
        return
    plan = SMOKE_PLAN if a.smoke else FULL_PLAN
    out = a.out or (Path("/tmp/sim_iter_010_smoke.json") if a.smoke else OUTPUT_PATH)
    ck = None if a.no_checkpoint else (a.checkpoint_dir or Path("/tmp/sim_iter_010_smoke_ckpt" if a.smoke else "/tmp/sim_iter_010_ckpt"))
    res = run_full(a.workers, out, plan=plan, ckpt_dir=ck, resume=a.resume, owner_budget_ok=a.owner_approved_budget)
    if res is None:
        sys.exit(2)
    print(f"wrote {out} with {len(res.pareto_frontier)} frontier entries; invariants_passed={res.invariants_passed}; n_runs={res.n_runs}")


if __name__ == "__main__":
    main()
