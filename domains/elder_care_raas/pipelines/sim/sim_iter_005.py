"""Deterministic Mesa/NumPy Stackelberg ABM simulation for iter_005 (Agent 3).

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

ITER = "iter_005"
SPEC_PATH = DOMAIN_ROOT / "runs" / ITER / "02_mechanism_spec.yaml"
# Spec H1 names runs/iter_005/01_dataset.parquet [D36] (tract table identical to iter_003/iter_004).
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
]
assert set(LEVER_KEYS) == set(_SPEC["lever_grid"])
TAU_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[1]]]
assert len(TAU_GRID) == 32 and TAU_GRID[0] == 0.0
TG_NZ = TAU_GRID[1:]
assert all(TG_NZ[i + 1] / TG_NZ[i] <= 1.5 + 1e-12 for i in range(len(TG_NZ) - 1))
F_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[2]]]
I_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[3]]]
CF_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[4]]]
assert CF_GRID == [0.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0]  # [D25]
RM_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[9]]]
assert RM_GRID == [0.0, 3.0, 6.0, 12.0]  # [D23]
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
# A combo is (V, tau, F, I_idx, c_f, L, cap, SB, nocap, sco, Rm) [D23, D24]: the iter_004 9-tuple with the credit scope
# sco and the launch-reserve months Rm appended (so every iter_004 position is unchanged); nocap = 1 only for the Tier G
# comparator nc(y) (never selectable); Rm > 0 only in the Tier RS reserve variants.
Combo = tuple[float, float, float, float, float, float, float, float, float, float, float]
Lab = tuple[float, float, float, float]  # labour configuration (F, I_idx, c_f, sco) [D25]
LABS: list[Lab] = [(f, i, cf, sc) for f in F_GRID for i in I_GRID for (cf, sc) in CC]
assert len(LABS) == 104 and len(set(LABS)) == 104


def mk_combo(lab: Lab, vs: tuple[float, float, float, float], tau: float = 0.0, nocap: float = 0.0,
             rm: float = 0.0) -> Combo:
    """Combo from a labour configuration (F, I_idx, c_f, sco) and a voucher configuration (V, L, cap, SB) [D25]."""
    return (float(vs[0]), float(tau), float(lab[0]), float(lab[1]), float(lab[2]), float(vs[1]), float(vs[2]),
            float(vs[3]), float(nocap), float(lab[3]), float(rm))


def lab_of(c: Combo) -> Lab:
    return (c[2], c[3], c[4], c[9])


def lexkey(c: Combo) -> tuple[float, ...]:
    """Lexicographic tie key (V, F, I_idx, c_f, sco, L, cap, SB) (spec section 11 step (2)) [D24]."""
    return (c[0], c[2], c[3], c[4], c[9], c[5], c[6], c[7])


A1_COMBOS: list[Combo] = [mk_combo(lab, V0_VS) for lab in LABS]  # Tier A1 [D25]
assert len(A1_COMBOS) == 104 and len(set(A1_COMBOS)) == 104
# every admissible member of G (A2 is a subset of the V > 0 part, chosen after A1 is ranked)
G_UNIVERSE: set[Combo] = set(A1_COMBOS) | {mk_combo(lab, v) for lab in LABS for v in VS_PLUS}
SQ: Combo = (0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0)
LAB_SQ: Lab = (20.0, 0.0, 0.0, 0.0)
assert SQ in A1_COMBOS and lab_of(SQ) == LAB_SQ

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

# Tier C scenarios on R (spec section 14, 17 scenarios) [D15, D26, D27, D34]
TIER_C_R = [
    "SC_VENDOR", "SC_CH2", "SC_CH3", "SC_GRAY_HIGH", "SC_GRAY_SHOCK", "SC_ASSET", "SC_AVOID", "SC_PANDEMIC", "SC_MCD_CUT",
    "SC_OUTSIDE", "SC_CHURN_HIGH", "SC_GRAY_PLATFORM", "SC_IP_OUTAGE", "SC_NO_EFFICACY",
    "SC_MCD_CUT20", "SC_AUTH_CUT", "SC_PLANNING",
]
assert len(TIER_C_R) == 17
TIER_C_I1 = ["SC_IDX_SUSPEND", "SC_IDX_SUSPEND_CUT", "SC_PAD30"]
TIER_C_RP = ["SC_NO_BACKSTOP", "SC_REPEAL"]  # run on R+ (members with tau* > 0) [D10, D11]
REUSE_I0 = {"SC_IDX_SUSPEND": "SC_CENTRAL", "SC_IDX_SUSPEND_CUT": "SC_MCD_CUT", "SC_PAD30": "SC_CENTRAL"}
ALL_SCENARIOS = (["SC_CENTRAL"] + TIER_C_R + TIER_C_I1 + TIER_C_RP
                 + ["SC_CAP_GAMING", "SC_CH3_COPAY0", "SC_COLLUSION", "SC_BILL_INFLATE"])
assert set(ALL_SCENARIOS) == {s["name"] for s in _SPEC["scenarios"]}, sorted({s["name"] for s in _SPEC["scenarios"]})
# Scenarios without an SQ run: only J_ref is reported [D10, D31, D32].
NO_SQ_SCENARIOS = {"SC_CH3_COPAY0", "SC_CAP_GAMING", "SC_NO_BACKSTOP", "SC_REPEAL", "SC_COLLUSION", "SC_BILL_INFLATE"}
# Calibration status taken from SC_CENTRAL (spec section 9); SC_COLLUSION has its own (applies from t = 0).
CAL_FROM_CENTRAL = ("SC_AVOID", "SC_NO_BACKSTOP", "SC_REPEAL")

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
    e_conv: float = 0.0
    b_up: float = 0.0
    s_pub: float = 0.0
    # scenario shocks
    collusion: bool = False
    mcd_cut_mult: float = 1.0  # M_rcut for t >= mcd_cut_onset: 0.9 (SC_MCD_CUT, SC_IDX_SUSPEND_CUT), 0.8 (SC_MCD_CUT20) [D26]
    auth_cut_onset: int = -1  # SC_AUTH_CUT: M_auth_t = 0.85 for t >= 60 [D27]
    planning: bool = False  # SC_PLANNING [D34]
    bill_inflate: bool = False  # SC_BILL_INFLATE: bi = 0.10*act [D32]
    pi_det_mult_onset: int = -1
    gray_removal_step: int = -1
    asset_step: int = -1
    eps_av_shock: float = -1.0
    avoid_onset: int = -1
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
        sns=_lin(u["sns"], 0.5, 1.0),
        h_avg=0.06 if sc == "SC_CHURN_HIGH" else _lin(u["h_avg"], 0.025, 0.035),
        nh_mult=_lin(u["nh_mult"], 1.5, 3.0), gamma_ret=_lin(u["gamma_ret"], 0.0, 3.0),
        gamma_ent=_lin(u["gamma_ent"], 0.5, 3.0), q_ver=_lin(u["q_ver"], 0.5, 0.95), q_reb=_lin(u["q_reb"], 0.2, 0.6),
        phi_conv=_lin(u["phi_conv"], 0.25, 0.75), sdir=_lin(u["sdir"], 0.525, 0.90), kc=_lin(u["kc"], 0.0, 0.4804),
        e_sp=_lin(u["e_sp"], 0.0, 0.5928), ell_cert=int(u["ell_cert"]),
        sig_acc=_lin(u["sig_acc"], 0.0, 0.20), e_conv=_lin(u["e_conv"], 0.0, 1.5), b_up=_lin(u["b_up"], 0.02, 0.20),
        s_pub=_lin(u["s_pub"], 0.25, 0.65),
        collusion=(sc == "SC_COLLUSION"),
        mcd_cut_mult=0.8 if sc == "SC_MCD_CUT20" else (0.9 if sc in ("SC_MCD_CUT", "SC_IDX_SUSPEND_CUT") else 1.0),
        auth_cut_onset=60 if sc == "SC_AUTH_CUT" else -1,
        planning=(sc == "SC_PLANNING"),
        bill_inflate=(sc == "SC_BILL_INFLATE"),
        pi_det_mult_onset=48 if sc == "SC_GRAY_SHOCK" else -1,
        gray_removal_step=48 if sc == "SC_GRAY_SHOCK" else -1,
        asset_step=60 if sc == "SC_ASSET" else -1,
        eps_av_shock=0.9 if sc == "SC_AVOID" else -1.0,
        avoid_onset=12 if sc == "SC_AVOID" else -1,
        pandemic=(sc == "SC_PANDEMIC"),
        c_full_shock_onset=-1,  # SC_VENDOR_COST dropped [D15]
        mcd_cut_onset=36 if sc in ("SC_MCD_CUT", "SC_IDX_SUSPEND_CUT", "SC_MCD_CUT20") else -1,
        outside_onset=48 if sc == "SC_OUTSIDE" else -1,
        idx_suspend_onset=60 if sc in ("SC_IDX_SUSPEND", "SC_IDX_SUSPEND_CUT") else -1,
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
        V, tau_c, F_lev, I_idx, cf, L_lag, cap_lev, SB, nocap, sco, _rm = lev
        cF = (1.0 - sco) * cf  # credit on family-IP hours [D24]
        L_lag_i = round(L_lag)
        tau = self.tau_eff(t, tau_c)  # tau_t (0 from t = 60 in SC_REPEAL) [D11]
        bs0 = self.bs_off(t)  # backstop off [D10]
        m_ip_t = self.m_ip(t)  # IP capacity multiplier [D07]
        m_auth_t = 0.85 if (p.auth_cut_onset >= 0 and t >= p.auth_cut_onset) else 1.0  # [D27]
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
                and rm_c in (0.0, 3.0, 6.0, 12.0) and _rm in (0.0, rm_c)):
            self._fail("lever discipline")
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
        # [D26, D27, D40] M_rcut_t in {1, 0.9, 0.8} (0.8 only in SC_MCD_CUT20, 0.9 only in SC_MCD_CUT / SC_IDX_SUSPEND_CUT,
        # each for t >= 36); M_auth_t in {1, 0.85} (0.85 only in SC_AUTH_CUT for t >= 60)
        exp_cut = (0.8 if p.scenario == "SC_MCD_CUT20" else 0.9 if p.scenario in ("SC_MCD_CUT", "SC_IDX_SUSPEND_CUT") else 1.0) \
            if t >= 36 else 1.0
        exp_auth = 0.85 if (p.scenario == "SC_AUTH_CUT" and t >= 60) else 1.0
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
                self.r_idx_q = min(core + self.o_rep_med_q, INDEX_GROWTH_CAP * float(self.r_mcd_hist[t - 12]))
                self.r_true_q = min(core + self.o_hr_med, INDEX_GROWTH_CAP * float(self.r_true_hist[t - 12]))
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
        if I_idx == 1.0 and launched and not self.idx_suspended(t) and self.r_idx_q is not None:
            self.r_mcd = max(rb_t, self.r_idx_q)
            r_true = max(rb_t, float(self.r_true_q))
        else:
            self.r_mcd = rb_t
            r_true = rb_t
        if self.idx_suspended(t) and (self.r_mcd != rb_t or r_true != rb_t):
            self._fail("scenario shocks")
        self.r_mcd_hist[t] = self.r_mcd
        self.r_true_hist[t] = r_true
        ex_t = self.r_mcd - r_true
        if ex_t < -1e-9:
            self._fail("medicaid rate rule")
        self.m["rmcd"][t] = self.r_mcd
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
            rev_each = tau_rev * B0 * (1.0 - eps_t * tau_rev / 0.05)
            rev_t = float(rev_each.sum())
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
                self.m["dw_avoid"] += float((tau * B0 * eps_t * tau / 0.05).sum())
                self.m["rev_top"] += float(rev_each[self.h_W0[d] >= p.w_nat90].sum())
                coh_d = d[self.h_cohort[d]]
                if len(coh_d):
                    self._cohort_death(coh_d, t)
                fo = self.h_first_oop[coh_d]
                self.m["lags"].extend((t - fo[fo >= 0]).tolist())
        exited = np.zeros(N_H, dtype=bool)
        tau_exit = tau if t >= 24 else (float(self.planner.combo[1]) if (p.avoid_onset >= 0 and t >= p.avoid_onset) else 0.0)
        if tau_exit > 0.0:
            exited = (~died) & (self.h_W0 >= p.w_nat90) & (u_dom < p.h_dom * tau_exit / 0.05)
            if t >= 24:
                self.m["exits_dom"] += int(exited.sum())
                ex_i = np.flatnonzero(exited)
                w_ex = self.h_L[ex_i] + self.h_R[ex_i] + self.h_E[ex_i] - self.h_Dbt[ex_i]
                self.m["dw_exit"] += float(tau * np.maximum(0.0, w_ex - p.ex).sum())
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
        q_rem = np.where(in_mcd, A_h - fip_h - ip_h, 0.0)
        acc_k = np.full(N_H, -1, dtype=np.int64)
        req_mcd_ag = 0.0
        acc_mcd_ag = 0.0
        z_h = p.sig_acc * (2.0 * self.h_uacc - 1.0)  # case-cost factor z_h in [-sig_acc, sig_acc] [D26]
        for h in mcd[q_rem[mcd] > 1e-12].tolist():
            z = int(self.h_zone[h])
            ks = sorted((2 * z, 2 * z + 1), key=lambda kk: (float(self.u_M[kk]), kk))
            req_mcd_ag += float(q_rem[h])
            zb = min(9, int((z_h[h] + p.sig_acc) / (2.0 * p.sig_acc) * 10.0)) if p.sig_acc > 0.0 else 0
            if t >= 24:
                self.m["acc_z"][0, zb] += float(q_rem[h])
            for kk in ks:
                if r_eff >= self.u_M[kk] * (1.0 + z_h[h]):  # [D26]
                    acc_k[h] = kk
                    acc_mcd_ag += float(q_rem[h])
                    if t >= 24:
                        self.m["acc_z"][1, zb] += float(q_rem[h])
                    break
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
            if len(accm) and np.any(r_eff < self.u_M[k] * (1.0 + z_h[accm]) - 1e-12):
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
        cred_ag_due = cf * ((1.0 - sco) * cph_tot + ag_mcd_tot)  # [D24, D32]
        d_prime = supp_due + cred_ag_due + vdue_t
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
        for k, ag in enumerate(self.agencies):
            ag.ic_cum += float(ic_k[k])
            ag.bi_recent = (ag.bi_recent + [float(bi_k[k])])[-3:]
            ag.act_q += int(act_k[k])
        if p.collusion:
            for z in range(5):
                self.zone_act_q[z] += int(act_k[2 * z] and act_k[2 * z + 1])
        credit_t = pr_t * cred_ag_due + cf * ip_hours_tot + cF * fip_tot - inflcb_t  # [D05, D24, D32]
        if abs(credit_t - (pr_t * cf * ((1.0 - sco) * cph_tot + ag_mcd_tot) + cf * float(ip_h.sum()) + cF * fip_tot
                           - inflcb_t)) > 1e-6:
            self._fail("fund and earmark")
        if t >= 24:
            self.m["ph"] += float(ph_h.sum())
            self.m["ic"] += float(ic_k.sum())
            self.m["inflcb"] += inflcb_t
            self.m["bi_act_km"] += int(act_k.sum())
            for k in range(10):
                if act_k[k]:
                    self.m["bi_play"][int(np.argmin(np.abs(BI_ARMS - bi_k[k])))] += 1
        out_f = vout_t + sup_t + credit_t
        if bs0:
            G_t = 0.0
            fund_next = b_prime - pr_t * d_prime
            if abs(fund_next - (self.fund + rev_t - out_f)) > 1e-6:
                self._fail("fund and earmark")
            if t >= 24:
                self.m["unpaid_sup"] += (1.0 - pr_t) * supp_due
                self.m["unpaid_credit"] += (1.0 - pr_t) * cred_ag_due
                self.m["unpaid_v"] += (1.0 - pr_t) * vdue_t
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
                 cf * pr_t * ((1.0 - sco) * cph_h + ag_mcd_h) + cf * ip_h + cF * fip_h, vpay)  # [D24, D32]
        a_h = terms[0] + terms[1] + terms[2] + terms[3] + terms[4]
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
            self.m["medbase"] += medbase_t
            self.m["rev"] += rev_t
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


def summarize(model: ElderCareModel) -> dict[str, Any]:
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
    o2 = (out_sum + ext_pub + m["cf_post"]) / n_mm  # [D30, D35]
    o2_noext = (out_sum + m["cf_post"]) / n_mm
    o2_chat = (out_sum + m["pd_chat"]) / n_mm  # iter_004 accounting (chat_h, no ExtPub)
    o2_alive = out_sum / n_mm
    o3 = (m["o3_num"] + m["o3_pd"]) / max(m["o3_den"] + m["o3_pd"], 1)
    d4 = m["c24_size"] * N_MONTHS_EVAL - m["censored_mm"]
    o4_unw = 1000.0 * m["o4_events"] / max(d4, 1)  # iter_004 definition (dw_h = 1)
    # [D30] death weights dw_h = 1 + ae(n_last)*rl_h, rl_h = min(144 - t_d, 1/(m0_{t_d}*(1 + 2*[n_last = 2])))
    ae_rate = [0.0] + [float(m["ae_n"][nn] / m["mm_n"][nn]) if m["mm_n"][nn] > 0 else 0.0 for nn in (1, 2)]
    dws = [1.0 + ae_rate[nl] * min(144.0 - td, 1.0 / (m0d * (1.0 + 2.0 * (nl == 2)))) for td, nl, m0d in model.deaths_c24]
    ae_alive = m["o4_events"] - m["c24_deaths"]
    o4 = 1000.0 * (ae_alive + float(sum(dws))) / max(d4, 1)
    fund_out = m["vout"] + m["sup"] + m["credit"]
    fa = math.inf if fund_out <= 1e-9 else m["rev"] / fund_out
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
    }


# =====================================================================================================
# Sweep orchestration (spec sections 11 and 14)
# =====================================================================================================
_TR: TractData | None = None
_LHS: dict[int, dict[str, float]] | None = None


def _init_worker() -> None:
    global _TR, _LHS
    _TR = load_tract_data()
    _LHS = build_lhs_table()


def _run_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    """One (scenario, seed, raas[, tau in SC_AVOID]) burn-in shared by a chunk of combos (levers are SQ for t < 24; in SC_AVOID
    the announced tau drives domicile exits from t = 12, so its burn-in is shared only within one tau)."""
    assert _TR is not None and _LHS is not None
    prm = get_params(task["seed"], task["sc"], _LHS)
    base = ElderCareModel(prm, _TR, task["combos"][0], raas_enabled=task["raas"])
    base.run_burn_in()
    out = []
    for combo in task["combos"]:
        mm = base.snapshot()
        mm.set_combo(combo, task.get("res", {}).get(tuple(combo), 0.0))
        track = task.get("track", {}).get(combo)
        if track:
            mm.twin_track = dict(track)
        mm.run_to_end()
        s = summarize(mm)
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


class Sweep:
    def __init__(self, workers: int) -> None:
        self.workers = workers
        self.res: dict[tuple[str, bool, Combo, int], dict[str, Any]] = {}
        self.calib: dict[tuple[str, bool, int], dict[str, Any]] = {}
        self.n_runs = 0
        self.by_tier: dict[str, int] = {}
        self.pool = mp.get_context("fork").Pool(workers, initializer=_init_worker)

    def run(self, tasks: list[dict[str, Any]], keep: bool = True) -> list[dict[str, Any]]:
        tasks = sorted(tasks, key=lambda t: -len(t["combos"]))
        out: list[dict[str, Any]] = []
        for lst in self.pool.imap_unordered(_run_task, tasks):
            for s in lst:
                self.n_runs += 1
                self.by_tier[s["tier"]] = self.by_tier.get(s["tier"], 0) + 1
                if keep:
                    key = (s["sc"], s["raas"], s["combo"], s["seed"])
                    if key in self.res:
                        raise RuntimeError(f"duplicate run {key}")
                    self.res[key] = s
                    self.calib.setdefault((s["sc"], s["raas"], s["seed"]), s["calib"])
                out.append(s)
        return out

    def close(self) -> None:
        self.pool.close()
        self.pool.join()


def make_tasks(tier: str, sc: str, seeds: list[int], combos: list[Combo], raas: bool = True, chunk: int = 27,
               track: dict[tuple[Combo, int], dict[int, int]] | None = None,
               res: dict[Combo, float] | None = None) -> list[dict[str, Any]]:
    groups: dict[float, list[Combo]] = {}
    for c in combos:
        groups.setdefault(c[1] if sc == "SC_AVOID" else 0.0, []).append(c)
    tasks = []
    for seed in seeds:
        for grp in groups.values():
            for ch in _chunks(grp, chunk):
                t = {"tier": tier, "sc": sc, "seed": seed, "raas": raas, "combos": ch}
                if res:
                    t["res"] = {c: float(res[c]) for c in ch if c in res}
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


def pid_of(c: Combo) -> str:
    """V{V}_tau{tau}_F{F}_I{I}_cf{c_f}_sc{sco}_L{L}_cap{cap}_sb{SB}_rm{Rm} [D23, D24] (+ _nocap for Tier G variants)."""
    s = (f"V{c[0]:g}_tau{c[1]:g}_F{c[2]:g}_I{int(c[3])}_cf{c[4]:g}_sc{int(c[9])}_L{int(c[5])}_cap{c[6]:g}_sb{int(c[7])}"
         f"_rm{int(c[10])}")
    return s + ("_nocap" if c[8] else "")


def fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float) and math.isnan(x):
        return "undefined"
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    return f"{x:.{nd}f}"


def with_tau(y: Combo, tau: float) -> Combo:
    return y[:1] + (float(tau),) + y[2:]  # type: ignore[return-value]


def with_lab(y: Combo, F: float | None = None, I: float | None = None, cf: float | None = None,
             sco: float | None = None) -> Combo:
    """Replace labour levers; c_f = 0 forces sco = 0 (sco is canonical 0 when c_f = 0) [D24, D25]."""
    cf_ = y[4] if cf is None else float(cf)
    sco_ = y[9] if sco is None else float(sco)
    if cf_ == 0.0:
        sco_ = 0.0
    return (y[0], y[1], y[2] if F is None else float(F), y[3] if I is None else float(I), cf_, y[5], y[6], y[7], y[8],
            sco_, y[10])


def with_vs(y: Combo, v: tuple[float, float, float, float]) -> Combo:
    """Replace the voucher-security block (V, L, cap, SB) [D13]."""
    return (v[0], y[1], y[2], y[3], y[4], v[1], v[2], v[3], y[8], y[9], y[10])


def with_rm(y: Combo, rm: float) -> Combo:
    return y[:10] + (float(rm),)  # type: ignore[return-value]


def with_nocap(y: Combo, nocap: float) -> Combo:
    return y[:8] + (float(nocap),) + y[9:]  # type: ignore[return-value]


def vs_of(y: Combo) -> tuple[float, float, float, float]:
    return (y[0], y[5], y[6], y[7])


def shrev(s: dict[str, Any], tau: float) -> float:
    return tau * s["sh_S0"] - tau * tau * s["sh_S1"] / 0.05


W_BASE = (0.40, 0.20, 0.20, 0.20)


def weights_o2(w2: float) -> tuple[float, float, float, float]:
    scale = (1.0 - w2) / 0.80
    return (0.40 * scale, w2, 0.20 * scale, 0.20 * scale)


def safe_num(x: float) -> float:
    """JSON-safe value: +inf (FA with no outlay) -> 1e9; undefined (nan) -> -1 (documented sentinels)."""
    if isinstance(x, float) and math.isinf(x):
        return 1e9 if x > 0 else -1e9
    if isinstance(x, float) and math.isnan(x):
        return -1.0
    return float(x)


def pareto_idx(pts: np.ndarray) -> list[int]:
    keep = []
    for i in range(len(pts)):
        dom = np.all(pts <= pts[i], axis=1) & np.any(pts < pts[i], axis=1)
        if not dom.any():
            keep.append(i)
    return keep


def relax(cons: dict[Combo, dict[str, Any]], keys: list[str], order: list[str]) -> tuple[list[str], list[str]]:
    retained = list(keys)
    dropped: list[str] = []
    for k in order:
        if any(all(cc[r] for r in retained) for cc in cons.values()):
            break
        retained.remove(k)
        dropped.append(k)
    return retained, dropped


def feasible(cc: dict[str, Any], retained: list[str]) -> bool:
    return all(cc[k] for k in retained)


class Analysis:
    """Leader statistics over a finished set of runs (spec section 11)."""

    def __init__(self, sw: Sweep) -> None:
        self.sw = sw
        self.res = sw.res
        self.reuse = dict(REUSE_I0)  # a reuse rule whose Tier V run differs is removed and replaced by executed runs [D02]

    def _sc(self, sc: str, c: Combo) -> str:
        # Reuse rules (section 14): I_idx = 0 members in SC_IDX_SUSPEND / SC_PAD30 = SC_CENTRAL, SC_IDX_SUSPEND_CUT = SC_MCD_CUT.
        return self.reuse[sc] if (sc in self.reuse and c[3] == 0.0) else sc

    def r(self, sc: str, c: Combo, s: int, raas: bool = True) -> dict[str, Any]:
        return self.res[(self._sc(sc, c), raas, tuple(c), s)]

    def has(self, sc: str, c: Combo, s: int, raas: bool = True) -> bool:
        return (self._sc(sc, c), raas, tuple(c), s) in self.res

    def cal_status(self, sc: str, s: int) -> dict[str, Any] | None:
        sc_c = "SC_CENTRAL" if sc in CAL_FROM_CENTRAL else sc  # no SQ burn-in of their own at the levers [D11]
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
        return (w[0] * x["O1"] / q["O1"] + w[1] * (x[o2key] - q[o2key]) / 50.0
                + w[2] * x["O3"] / max(q["O3"], 0.01) + w[3] * x[o4key] / max(q[o4key], 1e-6))

    def Js(self, sc: str, c: Combo, seeds: list[int], **kw: Any) -> np.ndarray:
        return np.array([self.J(sc, c, s, **kw) for s in seeds])

    def vals(self, sc: str, c: Combo, seeds: list[int], key: str) -> np.ndarray:
        return np.array([float(self.r(sc, c, s)[key]) for s in seeds])

    def med(self, sc: str, c: Combo, seeds: list[int], key: str) -> float:
        v = self.vals(sc, c, seeds, key)
        return float(np.nanmedian(v)) if not np.all(np.isnan(v)) else math.nan


IMPL_NOTES = [
    "[IMPL] t=0 households keep the iter_001 Gaussian-copula rank stratification of z_W so H4 holds in every run; replacements use raw draws.",
    "[IMPL] Aide arrays are indexed by person id and grow with entrants; separated persons get sector GONE and are never reused. The aide_choice stream draws n_ids(t) uniforms per use (ids existing before month t); entrants do not re-choose in their entry month and their tenure at t+1 is 1.",
    "[IMPL] SC_AVOID burn-ins are shared only among combos with the same tau (exits from t = 12 use the announced tau); its calibration status is SC_CENTRAL's.",
    "[IMPL] Voucher ledger: one real slot and one ghost slot per household; a held claim's household OOP is computed as if paid (vendor fronts it). K6 vpl uses the claim amount vc of legitimate claim-months (paid or held).",
    "[IMPL] Verification events are processed at the end of step 7 in household-slot order (real slot before ghost slot of the same household cannot both exist). A detected subscription keeps its held claims until debarment forfeits them.",
    "[IMPL] Debarment: at the detection month every held claim is forfeited and every ghost subscription ends; no claim is paid or held from t+1.",
    "[IMPL] chat_h uses the slot's a_h,t over its last min(3, months alive) months; cohort post-death months add omega*H_ADL_last + (1-omega)*H_oth_last to both O1 numerator and denominator, count as catastrophic need-months in O3 when n_last > 0 and y below the t=24 median, and deaths count once in the O4 numerator.",
    "[IMPL] TU12 counts members of the t=24 base set (bottom-half income, taper > 0, n > 0) that make a voucher claim (legitimate or misreport, paid or held) on a real subscription in t = 24..35; members who die keep their count.",
    "[IMPL] CAP_GAMING: at the t = 21 vendor decision the price arm is replaced by the smallest arm >= 1.5 x the chosen arm (<= 1000) and credited to that arm; later decisions are the bandit's own.",
    "[IMPL] JSON sentinels: FA = +inf (no fund outlay) is written as 1e9; undefined metrics (nan) are written as -1 (undefined K1/K6 inputs still FAIL).",
    "[IMPL] [CODE prior sampling] auxiliary 1e5 draws are stratified uniforms (one per 1/n stratum) seeded from seed 101 (iter_002 convention).",
    "[IMPL] Robustness rank = rank by median J (J_ref where no SQ run exists) within the scenario's run set (R, R_I1, R+ or R_V+) [D15]; rank <= ceil(0.25*set size) is robust; a combo outside the set has no rank ('not in set').",
    "[IMPL] [D03, D21] The D03 inputs are the logged per-month records of t-3..t-1 (nF, nL, claim sum and count, legitimate payments after pro-rating); nE = |N_elig_{t-1}| is recorded every month. The nL0_t count (D21) is taken in step 7 of t-1 on the same real-subscription set that is charged c_full (active or failed), with taper(y_h) at that point; PT0_t uses the price and add-on arms drawn in step 1 of t. The debarred vendor's rebate (D21) and the D04/D10 step-7 order (a)-(e) (D21) follow the spec as written.",
    "[IMPL] [D16, D21] CH10 retention (as CH3): a base-set member whose slot is replaced (death or domicile exit) before s + 12 leaves both the numerator and the denominator of ret12.",
    "[IMPL] [D05] fill_z,sd and r_ipb_{t-1} use t-1 = 0 at t = 0; family-IP wage w_fip uses the household's own tract Seattle flag.",
    "[IMPL] [D30] chat_h averages only post-commit ring entries (the last min(3, t - 24, months alive) months, at least 1); iter_004 also averaged t < 24 months into a t = 24..26 death.",
    "[IMPL] [D23, E1] when T_launch > 24 and pr_{T_launch-1} < 1 (no backstop), pr is reset to 1 at launch so no credit or index falls due from the fill phase; the reset is logged (pr_launch_fix).",
    "[IMPL] [D23] Ohat(z) uses z's Tier A runs (tau = 0, Rm = 0, SC_CENTRAL, calibrated seeds of 101..116, all 16 if fewer than 8); R members are all in G, so these runs exist.",
    "[IMPL] [D23] in the fill phase the Medicaid index is still computed from t = 24 with the committed F and I_idx (so its state is continuous at launch) but paid only from T_launch.",
    "[IMPL] [D22] NE_t (taper > 0 and n > 0) is counted at the end of step 8 of month t and enters the decision at t + 1.",
    "[IMPL] [D33] replacement households draw u_conv in creation order; their conversion indicator is evaluated against the month's wage on entry.",
    "[IMPL] [D26] acceptance by z_h decile: deciles of z_h = sig_acc*(2u_acc - 1) are taken on u_acc (equal-width deciles of [-sig_acc, sig_acc]), weighted by the Medicaid agency hours requested and accepted (t >= 24).",
    "[IMPL] [D27] CH11 auth = A_h,t summed over alive S59 members whatever their mode; access_ex_fip_auth = iter_004 access_auth with family-IP hours removed from numerator and denominator.",
    "[IMPL] [D34] planning_band counts gifts made only because of the widened band; planning_g2 counts gifts made only because of g2_h.",
    "[IMPL] [CODE prior sampling] every seed of each block is range-checked in every scenario (iter_004 checked only the block's last seed through a loop-variable slip).",
    "[IMPL] [D25] Tier D and CH3 use the R500 image at tau* of its first preimage in R (R500_src), not the image's own Tier A tau*.",
]


def git_ref() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


BENCH_COMBO: Combo = mk_combo((35.0, 1.0, 8.0, 0.0), V0_VS)  # (V0, F35, I1, cf8, sco0) [D39]
assert BENCH_COMBO in A1_COMBOS
# Tier V comparator [D02]: run labels and the arrays stored only for the SC_CENTRAL SQ runs are not metrics
REUSE_CMP_EXCLUDE = ("tier", "sc", "a_b", "a_ipw")
PAD_DIAG_KEYS = ("pad_share", "pad_det", "pad_excess_gross_phm", "pad_excess_net_phm", "pad_net_sup_share")
RUN_BOUND = 12484  # spec section 14 upper bound [D39]
LEVER_IDX = (0, 1, 2, 3, 4, 5, 6, 7, 9, 10)  # combo index of each LEVER_KEYS entry (nocap at 8 is not a lever) [D23, D24]
DIAG_KEYS = ("O2_alive", "O1_P23", "c24_deaths", "access", "acc", "gray_hour_share", "ip_hour_share", "sg_mean", "sg_late",
             "p_gray_mean", "p_gray_clip_hi_share", "formal_head_late", "formal_wage_late", "outside_wage_late", "pool_late",
             "seps_per_month", "ents_per_month", "ch7_formal_sep_annual", "price_med", "markup_med", "g_med", "c_care_clip",
             "vendor_price_mean", "wh_pos_share", "pad_det", "pad_excess_gross_phm", "pad_excess_net_phm", "addon_share",
             "leak_gross", "leak_net", "forfeit_phm", "gpg", "claw_phm", "tu12", "to_per_unit", "pooled_share",
             "pooled_saving_rate", "neighbour_rate", "split_rate", "coalitions_per_month", "rev_phm", "medrec_phm",
             "g_backstop_phm", "idle_fund_phm", "dw_phm", "exits_dom", "gifts", "pen_months_mean", "ch1_liquid12",
             "ch1_topdecile_rev_share", "ch1_lag_months", "ch3_retention12", "ch3_vendor_margin", "waived_phm", "conv_step",
             # iter_004 [D20]
             "O1_alive", "cb_phm", "cbc_phm", "cbu_phm", "fr_mean", "fr_pos_share", "fip_phm", "fampay_phm", "fip_share_ip",
             "fip_share_mcd", "access_ex_fip", "access_sd0", "access_sd1", "pr_min", "rationed_phm", "rationed_ip_share",
             "unpaid_sup_phm", "unpaid_credit_phm", "unpaid_v_phm", "msp_max", "ext_phm", "uf_mean", "relE_mean", "a_min",
             "a_med", "a_max", "chat_min", "chat_med", "chat_max", "ch10_signup", "ch10_active_pm", "ch10_ret12")


def run_full(workers: int, out_path: Path = OUTPUT_PATH) -> SimResultsContract | None:
    t_start = time.time()
    prior_errs = check_prior_sampling()
    sw = Sweep(workers)
    an = Analysis(sw)
    anomalies: list[str] = []
    code_fail: dict[str, list[tuple[int, str, str]]] = {}

    def cf_add(k: str, seed: int, what: str, sc: str) -> None:
        code_fail.setdefault(k, []).append((seed, what, sc))

    # ---- benchmark-first: the first 32 Tier A1 runs (SQ and BENCH at seeds 101..116) [D39]
    t_runs0 = time.time()  # start of the Tier A runs (benchmark included)
    sw.run(make_tasks("A1", "SC_CENTRAL", SEEDS_A, [SQ, BENCH_COMBO], chunk=2))
    bench_dt = time.time() - t_start
    per_run = bench_dt / 32.0
    proj_min = per_run * RUN_BOUND * 1.15 / 60.0
    bench_txt = (f"[RUN BUDGET benchmark] first 32 Tier A1 runs (SQ and {pid_of(BENCH_COMBO)}, seeds 101..116) took {bench_dt:.1f} s "
                 f"on {workers} workers = {per_run:.3f} s wall per run (burn-in shared by 2 combos only, so conservative); "
                 f"projected {RUN_BOUND} runs (bound) x 1.15 = {proj_min:.1f} min (limit 105 min) [D39].")
    print(bench_txt, flush=True)
    if proj_min > 105.0:
        sw.close()
        print("[STOP] benchmark projection exceeds 105 min; nothing written.", flush=True)
        return None

    # ---- Tier A1 (shadow revenue at tau = 0, Rm = 0) [D25]
    restA1 = [c for c in A1_COMBOS if c not in (SQ, BENCH_COMBO)]
    sw.run(make_tasks("A1", "SC_CENTRAL", SEEDS_A, restA1, chunk=26))
    if sw.n_runs != 1664:
        raise RuntimeError(f"Tier A1 executed {sw.n_runs} runs, expected 1664")
    print(f"[tier A1] {sw.n_runs} runs, {time.time() - t_start:.0f}s", flush=True)
    seedsA, _, untA = an.calibrated("SC_CENTRAL", SEEDS_A)
    tau_star: dict[Combo, float] = {}
    tau_rule: dict[Combo, str] = {}
    shadow_fa: dict[Combo, float] = {}  # p25 of shadow FA at tau* (K3, Tier A) [D29]
    shadow_q: dict[Combo, tuple[float, float, float]] = {}  # (p10, p25, median) of shadow FA at tau*

    def q_fa(v: np.ndarray | list[float], q: float) -> float:
        """numpy.quantile(method='linear') with +inf replaced by the sentinel 1e9 [D29]."""
        a = np.asarray(v, dtype=np.float64)
        a = np.where(np.isinf(a), 1e9, a)
        return float(np.quantile(a, q, method="linear"))

    def size_tau(combos: list[Combo]) -> None:
        """[C03, D29] tau*(y): de minimis 0; else the smallest nonzero TG value whose p25 shadow FA >= 1; else 0.05."""
        for c in combos:
            for s in SEEDS_A:
                rr = an.r("SC_CENTRAL", c, s)
                sh = [shrev(rr, tt) for tt in TAU_GRID]
                if any(sh[i + 1] < sh[i] - 1e-6 for i in range(len(sh) - 1)):
                    cf_add("fund and earmark", s, pid_of(c) + " ShRev not monotone", "SC_CENTRAL")
            fo = np.array([an.r("SC_CENTRAL", c, s)["fund_out"] for s in seedsA])
            if float(np.median(fo / (N_H * N_MONTHS_EVAL))) < 0.01:
                tau_star[c], tau_rule[c], shadow_fa[c] = 0.0, "de minimis", math.inf
                shadow_q[c] = (math.inf, math.inf, math.inf)
                continue

            def fas(tt: float, c: Combo = c, fo: np.ndarray = fo) -> np.ndarray:
                return np.array([shrev(an.r("SC_CENTRAL", c, s), tt) / f if f > 1e-9 else math.inf for s, f in zip(seedsA, fo)])

            chosen = next((tt for tt in TG_NZ if q_fa(fas(tt), 0.25) >= 1.0), None)
            tt = 0.05 if chosen is None else chosen
            fa = fas(tt)
            tau_star[c] = tt
            tau_rule[c] = "none reaches p25 FA 1.0" if chosen is None else "smallest TG value with p25 FA >= 1"
            shadow_fa[c] = q_fa(fa, 0.25)
            shadow_q[c] = (q_fa(fa, 0.10), q_fa(fa, 0.25), q_fa(fa, 0.50))

    size_tau(A1_COMBOS)

    def ex(y: Combo) -> Combo:
        return with_tau(y, tau_star[y])

    def pt_seeds(y: Combo, seeds: list[int]) -> list[float]:
        y0 = with_vs(y, V0_VS)
        out = []
        for s in seeds:
            a, b = an.r("SC_CENTRAL", y, s), an.r("SC_CENTRAL", y0, s)
            if a["raas_units_36"] == 0 or b["raas_units_36"] == 0 or math.isnan(a["vpl"]) or a["vpl"] <= 0:
                continue
            out.append((b["raas_oop_per_unit"] - a["raas_oop_per_unit"]) / a["vpl"])
        return out

    def k6(y: Combo, seeds: list[int]) -> tuple[bool, float]:
        if y[0] == 0.0:
            return True, math.nan
        pts = pt_seeds(y, seeds)
        if not pts:
            return False, math.nan
        m_ = float(np.median(pts))
        return m_ >= 0.5, m_

    def k7(y: Combo, seeds: list[int]) -> tuple[bool, float]:
        """K7 reach [D13, D21]: median TU12 >= 0.05 (TU12-undefined seeds left out); V = 0 passes by definition."""
        if y[0] == 0.0:
            return True, math.nan
        v = np.array([float(an.r("SC_CENTRAL", y, s)["tu12"]) for s in seeds])
        if np.all(np.isnan(v)):
            return False, math.nan
        m_ = float(np.nanmedian(v))
        return m_ >= 0.05, m_

    K6: dict[Combo, tuple[bool, float]] = {}
    K7: dict[Combo, tuple[bool, float]] = {}
    K6all: dict[Combo, tuple[bool, float]] = {}
    K7all: dict[Combo, tuple[bool, float]] = {}

    def k67(combos: list[Combo]) -> None:
        for c in combos:
            K6[c], K7[c] = k6(c, seedsA), k7(c, seedsA)
            K6all[c], K7all[c] = k6(c, SEEDS_A), k7(c, SEEDS_A)

    k67(A1_COMBOS)

    def k4_rule(xc: Combo, seeds: list[int], key: str) -> tuple[bool, float, float]:
        """K4 [D12]: ratio key(x, s)/key(SQ, s) <= 0.95 in >= 80% of the seeds; returns (pass, seed share, median ratio)."""
        ratio = an.vals("SC_CENTRAL", xc, seeds, key) / an.vals("SC_CENTRAL", SQ, seeds, key)
        share = float(np.mean(ratio <= 0.95)) if len(ratio) else 0.0
        return share >= 0.80, share, float(np.median(ratio)) if len(ratio) else math.nan

    def cons(y: Combo, xc: Combo, seeds: list[int], tierA: bool, all_seed: bool = False, sc_k: str = "SC_CENTRAL",
             k67y: Combo | None = None) -> dict[str, Any]:
        """K1-K7 of combo y run as xc over the seeds (K3 on p25 FA [D29]; K6/K7 from Tier A of k67y or y)."""
        k6d, k7d = (K6all, K7all) if all_seed else (K6, K7)
        yk = k67y if k67y is not None else y
        acc = an.vals(sc_k, xc, seeds, "access")
        k1a = bool(not np.any(np.isnan(acc)) and np.median(acc) >= 0.90)
        _, lo1, _ = bootstrap_ci(an.vals(sc_k, xc, seeds, "O1_P23") - an.vals(sc_k, SQ, seeds, "O1_P23"))
        k1b = bool(not math.isnan(lo1) and lo1 <= 0.0)
        _, lo4, _ = bootstrap_ci(an.vals(sc_k, xc, seeds, "O4") - an.vals(sc_k, SQ, seeds, "O4"))
        _, lo5, _ = bootstrap_ci(an.vals(sc_k, xc, seeds, "c24_deaths") - an.vals(sc_k, SQ, seeds, "c24_deaths"))
        if tau_star[y] == 0.0:
            fa_q, k3 = math.inf, True
        elif tierA:
            fa_q = shadow_fa[y]
            k3 = 1.0 <= fa_q <= 1.5
        else:
            fa_q = q_fa(an.vals(sc_k, xc, seeds, "FA"), 0.25)
            k3 = 1.0 <= fa_q <= 1.5
        k4p, k4s, k4r = k4_rule(xc, seeds, "O1_alive")
        _, k4s_o1, k4r_o1 = k4_rule(xc, seeds, "O1")
        return {"K1": k1a and k1b, "K1_access": float(np.median(acc)) if not np.any(np.isnan(acc)) else math.nan,
                "K1_p23_lo": lo1, "K2": bool(lo4 <= 0.0), "K2_lo": lo4, "K3": bool(k3), "K3_FA": fa_q,
                "K4": bool(k4p), "K4_ratio": k4r, "K4_share": k4s, "K4_ratio_O1": k4r_o1, "K4_share_O1": k4s_o1,
                "K5": bool(lo5 <= 0.0), "K5_lo": lo5, "K6": k6d[yk][0], "K6_PT": k6d[yk][1], "K7": k7d[yk][0],
                "K7_TU12": k7d[yk][1]}

    KA = ["K1", "K2", "K3", "K4", "K5", "K6", "K7"]
    ORDER_A = ["K4", "K7", "K6", "K3", "K1", "K5", "K2"]  # [D12, D13]
    consA = {c: cons(c, c, seedsA, True) for c in A1_COMBOS}
    medJA = {c: float(np.median(an.Js("SC_CENTRAL", c, seedsA))) for c in A1_COMBOS}

    def rank_by(combos: list[Combo], cc_: dict[Combo, dict[str, Any]], ret_: list[str]) -> list[Combo]:
        """Section 11 step (2): feasible ascending by median J; others by (violations, median J); ties by lexkey [D24]."""
        def key(c: Combo) -> tuple:
            cc = cc_[c]
            if feasible(cc, ret_):
                return (0, 0, medJA[c], lexkey(c))
            return (1, sum(not cc[k] for k in ret_), medJA[c], lexkey(c))
        return sorted(combos, key=key)

    # (1a) rank A1 alone with the Tier A relaxation applied to A1 alone; LA2 [D25, D38]
    retA1, dropA1 = relax({c: consA[c] for c in A1_COMBOS}, KA, ORDER_A)
    rankedA1 = rank_by(A1_COMBOS, consA, retA1)
    LA2: list[Lab] = []
    for lab in [lab_of(c) for c in rankedA1[:4]] + [LAB_SQ]:
        if lab not in LA2:
            LA2.append(lab)
    A2_COMBOS = [mk_combo(lab, v) for lab in LA2 for v in VS_PLUS]
    print(f"[tier A1] retained {retA1}; LA2 = {LA2}", flush=True)
    # (1b) Tier A2
    sw.run(make_tasks("A2", "SC_CENTRAL", SEEDS_A, A2_COMBOS, chunk=11))
    n_tierA = 1664 + 176 * len(LA2)
    tierA_wall = time.time() - t_runs0
    if sw.n_runs != n_tierA:
        raise RuntimeError(f"Tier A executed {sw.n_runs} runs, expected {n_tierA}")
    per_run_A = tierA_wall / n_tierA  # measured time per run (Tier A wall incl. benchmark) [D39]
    print(f"[tier A2] {sw.n_runs} runs, {time.time() - t_start:.0f}s; Tier A {per_run_A:.3f} s wall per run", flush=True)
    G_COMBOS = A1_COMBOS + A2_COMBOS
    size_tau(A2_COMBOS)
    k67(A2_COMBOS)
    for c in A2_COMBOS:
        consA[c] = cons(c, c, seedsA, True)
        medJA[c] = float(np.median(an.Js("SC_CENTRAL", c, seedsA)))
    # (2) rank G with the Tier A relaxation recomputed on G
    retA, dropA = relax(consA, KA, ORDER_A)
    tierA1_txt = (f"[LEADER Tier A1] 104 combos x 16 seeds: retained {retA1}, dropped {dropA1 or 'none'}; first 4 ranked "
                  f"{[pid_of(c) for c in rankedA1[:4]]}; LA2 = {LA2}")
    k67_changed = [f"{pid_of(c)} {k} {'ok' if d1[c][0] else 'FAIL'}->{'ok' if d2[c][0] else 'FAIL'}"
                   for c in G_COMBOS for k, d1, d2 in (("K6", K6, K6all), ("K7", K7, K7all)) if d1[c][0] != d2[c][0]]
    consA_k67 = {c: {**consA[c], "K6": K6all[c][0], "K7": K7all[c][0]} for c in G_COMBOS}
    retA_k67, _ = relax(consA_k67, KA, ORDER_A)
    rankedA = rank_by(G_COMBOS, consA, retA)
    T10 = rankedA[:10]  # [D15]
    x16 = rankedA[0]
    T10_k67 = rank_by(G_COMBOS, consA_k67, retA_k67)[:10]
    x16L = mk_combo(lab_of(x16), V0_VS)  # x16L(x16) [D25]
    labV = lab_of(x16) if lab_of(x16) in LA2 else lab_of(rankedA1[0])  # [D25]
    # (3) R [D25, D38]
    variants = [with_lab(x16L, F=20.0), with_lab(x16L, F=35.0), with_lab(x16L, cf=0.0, sco=0.0),
                with_lab(x16L, cf=8.0, sco=x16L[9] if x16L[4] > 0 else 0.0), with_lab(x16L, I=1.0 - x16L[3])]
    if x16L[4] > 0.0:
        variants.append(with_lab(x16L, sco=1.0 - x16L[9]))
    if x16[0] > 0.0:  # x16 with SB flipped, if that combo is in G [D15]
        x16_sb = with_vs(x16, (x16[0], x16[5], x16[6], 1.0 - x16[7]))
        if x16_sb in G_COMBOS:
            variants.append(x16_sb)
    R: list[Combo] = []
    for c in T10 + [SQ, x16L] + variants:
        if c not in R:
            R.append(c)
    if any(c not in G_COMBOS for c in R):
        raise RuntimeError("R member outside G")

    def to500(c: Combo) -> Combo:
        """R500 image [D15, D25]: V = 500 kept; V = 250 keeps (L, cap, SB); V = 0 takes (L, cap, SB) = (0, 2.0, 0)."""
        if c[0] == 500.0:
            return c
        if c[0] == 250.0:
            return with_vs(c, (500.0, c[5], c[6], c[7]))
        return with_vs(c, (500.0, 0.0, 2.0, 0.0))

    R500: list[Combo] = []
    R500_src: dict[Combo, Combo] = {}
    for c in R:
        c5 = to500(c)
        if c5 not in R500:
            R500.append(c5)
            R500_src[c5] = c  # runs at tau* of the first preimage in R order [D25]
    R_I1 = [c for c in R if c[3] == 1.0]
    R_Vp = [c for c in R if c[0] > 0.0]
    R_p = [c for c in R if tau_star[c] > 0.0]
    R_cfp = [c for c in R if c[4] > 0.0]  # R_cf+ [D31]
    R_cfP = [c for c in R if c[4] > 0.0 and c[9] == 0.0]  # [D32]
    z_cap = mk_combo(labV, (500.0, 1.0, 1.0, 1.0))  # (V500, L1, cap1.0, SB1) at labV [D13, D25]
    G_nc_src = list(R_Vp) + ([z_cap] if z_cap not in R_Vp else [])
    G_nc = [with_nocap(c, 1.0) for c in G_nc_src]
    n_RS = 3 if R_p else 0
    n_formula = (1684 + 176 * len(LA2) + 336 * len(R) + 48 * len(R_p) + 48 * len(R_I1)
                 + 16 * (len(R_Vp) + len(R_cfp) + len(R_cfP) + len(R500) + len(G_nc)) + 112 * n_RS)  # [D39]
    sizes_txt = (f"|LA2|={len(LA2)} |R|={len(R)} |R+|={len(R_p)} |R_I1|={len(R_I1)} |R_V+|={len(R_Vp)} |R_cf+|={len(R_cfp)} "
                 f"|R_cfP|={len(R_cfP)} |R500|={len(R500)} |G_nc|={len(G_nc)} n_RS={n_RS}")
    print(f"[R] {sizes_txt} -> n_runs {n_formula}", flush=True)
    proj_rest = (time.time() - t_start) + (n_formula - sw.n_runs) * per_run_A  # [D39]
    if n_formula > 15000 or proj_rest > 115.0 * 60.0:
        sw.close()
        print(f"[STOP] after Tier A2: n_runs {n_formula} (limit 15000); projected total {proj_rest / 60.0:.1f} min (limit 115 min) "
              f"at Tier A's {per_run_A:.3f} s wall per run (benchmark {per_run:.3f}); nothing written.", flush=True)
        return None

    # ---- Tier B
    tB = make_tasks("B", "SC_CENTRAL", SEEDS_B, [ex(c) for c in R], chunk=7)
    tB += make_tasks("B", "SC_CENTRAL", SEEDS_A, [ex(c) for c in R_p], chunk=7)
    sw.run(tB)
    print(f"[tier B] {sw.n_runs} runs, {time.time() - t_start:.0f}s", flush=True)
    # ---- Tier C and D
    tC = []
    for sc in TIER_C_R:
        tC += make_tasks("C", sc, SEEDS_A, [ex(c) for c in R], chunk=11)
    for sc in TIER_C_I1:
        tC += make_tasks("C", sc, SEEDS_A, [ex(c) for c in R_I1], chunk=11)
    for sc in TIER_C_RP:  # [D10, D11] R+ only (tau* = 0 members excluded, not reused)
        tC += make_tasks("C", sc, SEEDS_A, [ex(c) for c in R_p], chunk=11)
    tC += make_tasks("C", "SC_CAP_GAMING", SEEDS_A, [ex(c) for c in R_Vp], chunk=11)
    tC += make_tasks("C", "SC_COLLUSION", SEEDS_A, [ex(c) for c in R_cfp], chunk=11)  # [D31]
    tC += make_tasks("C", "SC_BILL_INFLATE", SEEDS_A, [ex(c) for c in R_cfP], chunk=11)  # [D32]
    tC += make_tasks("D", "SC_CH3_COPAY0", SEEDS_A, [with_tau(c5, tau_star[R500_src[c5]]) for c5 in R500], chunk=11)
    sw.run(tC)
    print(f"[tier C+D] {sw.n_runs} runs, {time.time() - t_start:.0f}s", flush=True)
    # ---- Tier E twins in SC_CENTRAL only (paired with the main runs' cohort adopters) [D15]
    track = {}
    for c in R:
        for s in SEEDS_A:
            track[(ex(c), s)] = {a[0]: a[1] for a in an.r("SC_CENTRAL", ex(c), s)["adopters"]}
    sw.run(make_tasks("E", "SC_CENTRAL", SEEDS_A, [ex(c) for c in R], raas=False, chunk=11, track=track))
    print(f"[tier E] {sw.n_runs} runs, {time.time() - t_start:.0f}s", flush=True)
    # ---- Tier G no-cap comparators
    sw.run(make_tasks("G", "SC_CENTRAL", SEEDS_A, G_nc, chunk=11))
    print(f"[tier G] {sw.n_runs} runs, {time.time() - t_start:.0f}s", flush=True)

    # ---- (5) final selection (needed by the reserve step (8) before Tier RS runs) [D23, D38]
    seeds64, _, _ = an.calibrated("SC_CENTRAL", SEEDS_ALL)
    KF = ["K1", "K2", "K3", "K4", "K5", "K6", "K7", "K1s"]
    ORDER_F = ["K4", "K1s", "K7", "K6", "K3", "K1", "K5", "K2"]  # [D12, D13]

    def k1s_of(c: Combo, cx: Combo, sc_s: str = "SC_IDX_SUSPEND_CUT") -> tuple[bool, float]:
        acc_s = an.vals(sc_s, cx, an.calibrated(sc_s, SEEDS_A)[0], "access")
        ok_ = bool(not np.any(np.isnan(acc_s)) and np.median(acc_s) >= 0.90)
        return ok_, (float(np.median(acc_s)) if not np.any(np.isnan(acc_s)) else math.nan)

    def final_select(seeds: list[int], all_seed: bool = False) -> dict[str, Any]:
        cc_: dict[Combo, dict[str, Any]] = {}
        for c in R:
            cc = cons(c, ex(c), seeds, False, all_seed=all_seed)
            cc["K1s"], cc["K1s_access"] = k1s_of(c, ex(c))
            cc_[c] = cc
        ret_, drop_ = relax(cc_, KF, ORDER_F)
        Jd = {c: an.Js("SC_CENTRAL", ex(c), seeds) for c in R}
        mJ = {c: float(np.median(Jd[c])) for c in R}
        feas_ = [c for c in R if feasible(cc_[c], ret_)]
        xs_ = min(feas_, key=lambda c: (mJ[c], lexkey(c)))
        I_ = []
        for c in feas_:
            _, lo_, hi_ = bootstrap_ci(Jd[c] - Jd[xs_])
            if lo_ <= 0.0 <= hi_:
                I_.append(c)
        mO2 = {c: an.med("SC_CENTRAL", ex(c), seeds, "O2") for c in R}
        xr_ = min(I_, key=lambda c: (c[0], tau_star[c], mO2[c], lexkey(c)))
        order_ = sorted(R, key=lambda c: (0 if feasible(cc_[c], ret_) else 1, mJ[c], lexkey(c)))
        return {"cons": cc_, "ret": ret_, "drop": drop_, "J": Jd, "medJ": mJ, "feas": feas_, "x_star": xs_, "I": I_,
                "x_rec": xr_, "medO2": mO2, "order": order_}

    fs64 = final_select(seeds64)
    # ---- (8) Tier RS: launch reserve variants [D23, D38]
    z_rs: Combo | None = None
    rs_variants: list[Combo] = []
    ohat_z = math.nan
    ohat_untrusted = False
    stress_sc = ""
    if R_p:
        z_rs = fs64["x_rec"] if tau_star[fs64["x_rec"]] > 0.0 else next(c for c in fs64["order"] if tau_star[c] > 0.0)
        calz = [s for s in SEEDS_A if (an.cal_status("SC_CENTRAL", s) or {}).get("calibrated", False)]
        ohat_untrusted = len(calz) < 8
        seeds_oh = SEEDS_A if ohat_untrusted else calz
        ohat_z = float(np.median([an.r("SC_CENTRAL", z_rs, s)["fund_out"] / float(N_MONTHS_EVAL) for s in seeds_oh]))
        rs_variants = [with_rm(ex(z_rs), rm) for rm in (3.0, 6.0, 12.0)]
        res_map = {v: v[10] * ohat_z for v in rs_variants}
        stress_sc = "SC_IDX_SUSPEND_CUT" if z_rs[3] == 1.0 else "SC_MCD_CUT"
        tRS = make_tasks("RS", "SC_CENTRAL", SEEDS_ALL, rs_variants, chunk=3, res=res_map)
        for sc in ("SC_NO_BACKSTOP", "SC_REPEAL", stress_sc):
            tRS += make_tasks("RS", sc, SEEDS_A, rs_variants, chunk=3, res=res_map)
        sw.run(tRS)
        print(f"[tier RS] {sw.n_runs} runs, {time.time() - t_start:.0f}s", flush=True)
    # ---- Tier F reproducibility (full re-runs including burn-in)
    n_before_F = sw.n_runs
    tF = make_tasks("F", "SC_CENTRAL", SEEDS_A[:8], [x16], chunk=1) + make_tasks("F", "SC_GRAY_SHOCK", SEEDS_A[:8], [SQ], chunk=1)
    reruns = sw.run(tF, keep=False)
    n_F = sw.n_runs - n_before_F
    strip = ("tier",)
    repro_fail = []
    for s in reruns:
        o = an.r(s["sc"], s["combo"], s["seed"])
        a = json.dumps({k: v for k, v in s.items() if k not in strip}, sort_keys=True, default=str)
        b = json.dumps({k: v for k, v in o.items() if k not in strip}, sort_keys=True, default=str)
        if a != b:
            repro_fail.append((s["seed"], pid_of(s["combo"]), s["sc"]))
    # ---- Tier V: exactly 4 counted reuse-verification runs at seed 101 [D02]
    s0 = SEEDS_A[0]
    v_specs = [("V1", "SC_IDX_SUSPEND", "V", ("SC_CENTRAL", True, SQ, s0), "I_idx = 0 members reuse SC_CENTRAL", ()),
               ("V2", "SC_IDX_SUSPEND_CUT", "V", ("SC_MCD_CUT", True, SQ, s0), "I_idx = 0 members reuse SC_MCD_CUT", ()),
               ("V3", "SC_PAD30", "V", ("SC_CENTRAL", True, SQ, s0), "I_idx = 0 members reuse SC_CENTRAL (padding moves no payment)",
                PAD_DIAG_KEYS),
               ("V4", "SC_CENTRAL", "B", ("SC_CENTRAL", True, SQ, s0), "tau* = 0 members reuse Tier A for 101..116", ())]
    tV = [{"tier": tier, "sc": sc_v, "seed": s0, "raas": True, "combos": [SQ], "vname": nm} for nm, sc_v, tier, _, _, _ in v_specs]
    n_before_V = sw.n_runs
    vruns = sw.run(tV, keep=False)
    n_V = sw.n_runs - n_before_V
    # V4 runs under the Tier B label; it is counted as a Tier V run [D02]
    nb4 = sum(1 for v in vruns if v["tier"] == "B")
    sw.by_tier["B"] = sw.by_tier.get("B", 0) - nb4
    sw.by_tier["V"] = sw.by_tier.get("V", 0) + nb4
    reuse_txt = []
    v_fail: list[str] = []
    for nm, sc_v, tier, ref_key, rule, extra in v_specs:
        v = next(x for x in vruns if x["sc"] == sc_v and x["tier"] == tier)
        o = sw.res[ref_key]
        excl = set(REUSE_CMP_EXCLUDE) | set(extra)
        a = json.dumps({k: x for k, x in v.items() if k not in excl}, sort_keys=True, default=str)
        b = json.dumps({k: x for k, x in o.items() if k not in excl}, sort_keys=True, default=str)
        same = a == b
        reuse_txt.append(f"{nm} SQ {sc_v} (tier {tier} label) vs {ref_key[0]} (seed {s0}; rule: {rule}"
                         + ("; padding diagnostics excluded" if extra else "") + f"): {'bitwise identical' if same else 'DIFFERENT'}")
        if not same:
            v_fail.append(nm)
            cf_add("choice twin reuse", s0, f"{nm} reuse rule {sc_v} = {ref_key[0]}", sc_v)
    # a failed V run replaces the affected reuse by executed runs (reported separately, outside the formula) [D02]
    n_repl = 0
    repl_txt = []
    for nm, sc_v in (("V1", "SC_IDX_SUSPEND"), ("V2", "SC_IDX_SUSPEND_CUT"), ("V3", "SC_PAD30")):
        if nm in v_fail:
            an.reuse.pop(sc_v, None)
            r0 = [ex(c) for c in R if c[3] == 0.0]
            nb = sw.n_runs
            sw.run(make_tasks("V-REPL", sc_v, SEEDS_A, r0, chunk=11))
            n_repl += sw.n_runs - nb
            repl_txt.append(f"{sc_v}: {sw.n_runs - nb} replacement runs for the I_idx = 0 members of R")
    if "V4" in v_fail:
        repl_txt.append("V4: the tau* = 0 Tier B reuse cannot be replaced by a distinct run (same scenario, combo and seed as the "
                        "Tier A run); the Tier F and V4 differences are reported and every leader output carries [INVALID-INVARIANTS]")
    sw.close()
    elapsed = time.time() - t_start
    print(f"[done] {sw.n_runs} runs (formula {n_formula}; replacement runs {n_repl}), {elapsed:.0f}s", flush=True)

    # =================================================================== CODE invariants per run
    all_runs = list(sw.res.values())
    for s in all_runs:
        for k in s["code_fail"]:
            cf_add(k, s["seed"], pid_of(s["combo"]) + ("" if s["raas"] else "_twin"), s["sc"])
        if s["sc"] == "SC_ASSET" and s["asset_applied"] != 1:
            cf_add("scenario shocks", s["seed"], pid_of(s["combo"]), s["sc"])
        if not s["cb_ok"]:
            cf_add("voucher and fraud", s["seed"], pid_of(s["combo"]) + " clawback", s["sc"])
        if s["chat_neg"] > 0:
            cf_add("cohort accounting", s["seed"], pid_of(s["combo"]) + f" chat<0 x{s['chat_neg']}", s["sc"])
        base0 = with_rm(with_tau(s["combo"], 0.0), 0.0)
        if s["tier"] == "D":
            base0 = R500_src.get(base0, base0)
        exp_tau = 0.0 if s["tier"] in ("A1", "A2", "G") else tau_star.get(base0, -1.0)
        if s["tier"] in ("B", "C", "D", "E", "A1", "A2", "G", "RS", "V-REPL") and abs(s["combo"][1] - exp_tau) > 1e-15:
            cf_add("lever discipline", s["seed"], pid_of(s["combo"]) + f" tau {s['combo'][1]} expected {exp_tau}", s["sc"])
        if s["access_undefined"] and s["raas"]:
            pass  # reported through K1 (undefined access fails K1)
        # [CODE billing inflation] stream 23: 2 draws per agency (zone) per decision month t = 0..141 (48 months);
        # stream 24: 1 per agency per audit month (t mod 3 == 0, 27 <= t <= 141: 39 months) [D32]
        n23 = 48 * (5 if s["sc"] == "SC_COLLUSION" else 10)
        if s["n_draw23"] != n23 or s["n_draw24"] != 390:
            cf_add("billing inflation", s["seed"], pid_of(s["combo"]) + f" draws {s['n_draw23']}/{s['n_draw24']}", s["sc"])
        if s["infl_det"] > 10 or any(not (27 <= mm <= 141) for mm in s["infl_det_months"]):
            cf_add("billing inflation", s["seed"], pid_of(s["combo"]) + " detections", s["sc"])
        if s["tier"] in ("A1", "A2", "B", "C", "D", "E", "G") and s["t_launch"] != 24:
            cf_add("lever discipline", s["seed"], pid_of(s["combo"]) + f" T_launch {s['t_launch']} with Rm = 0", s["sc"])
    # [D34, E6] SQ's SC_PLANNING runs equal its SC_CENTRAL runs bitwise (labels and the stored H3 arrays excluded)
    plan_same = 0
    for s_ in SEEDS_A:
        a_ = json.dumps({k: x for k, x in an.r("SC_PLANNING", SQ, s_).items() if k not in REUSE_CMP_EXCLUDE}, sort_keys=True, default=str)
        b_ = json.dumps({k: x for k, x in an.r("SC_CENTRAL", SQ, s_).items() if k not in REUSE_CMP_EXCLUDE}, sort_keys=True, default=str)
        if a_ == b_:
            plan_same += 1
        else:
            cf_add("scenario shocks", s_, "SQ SC_PLANNING differs from SC_CENTRAL", "SC_PLANNING")
    if repro_fail:
        code_fail["choice twin reuse (Tier F reproducibility)"] = repro_fail
    if sw.n_runs - n_repl != n_formula or n_V != 4 or sw.n_runs > 15000 or elapsed > 7200:
        code_fail["run budget"] = [(-1, (f"executed {sw.n_runs} (of which {n_repl} replacement runs) vs formula {n_formula}; "
                                         f"Tier V {n_V}; elapsed {elapsed:.0f} s"), "-")]
    if prior_errs:
        code_fail["prior sampling"] = [(-1, e, "-") for e in prior_errs]
    for b, block in enumerate(SEED_BLOCKS, start=1):
        bb = np.concatenate([np.array(an.r("SC_CENTRAL", SQ, s)["a_b"]) for s in block])
        ii = np.concatenate([np.array(an.r("SC_CENTRAL", SQ, s)["a_ipw"]) for s in block])
        ok = bb.min() >= 19.32 and bb.max() <= 25.82 and 23.08 <= np.median(bb) <= 23.28 and ii.min() >= 22.63 and ii.max() <= 27.44
        anomalies.append(f"[CODE H3 and P4 fidelity] block {b} (all aides and entrants of the SQ SC_CENTRAL runs): b_j min "
                         f"{bb.min():.3f} max {bb.max():.3f} median {np.median(bb):.3f} (n={len(bb)}); ipw in [{ii.min():.2f}, "
                         f"{ii.max():.2f}] -> {'PASS' if ok else 'FAIL'}.")
        if not ok:
            cf_add("H3 P4 fidelity", -1, f"block {b}", "SC_CENTRAL")
    code_names = ["H1 fidelity (asserted at load)", "H3 P4 fidelity", "hard constants", "H4 calibration", "prior sampling",
                  "lever discipline", "hours conservation", "capacity and floors", "aide pool", "medicaid rate rule", "cost reports",
                  "fund and earmark", "voucher and fraud", "assets medicaid lookback", "pooling rule", "cohort accounting",
                  "choice twin reuse", "scenario shocks", "calibration sanity", "billing inflation", "run budget"]
    invariants_passed = not code_fail
    for k, lst in sorted(code_fail.items()):
        anomalies.append(f"[CODE {k}] FAIL in {len(lst)} runs: " + ", ".join(f"({a}, {b}, {c})" for a, b, c in lst[:60])
                         + (" ..." if len(lst) > 60 else ""))
    n_chat = sum(1 for s in all_runs if s["chat_neg"] > 0)
    a_lo = min(s["a_min"] for s in all_runs)
    a_hi = max(s["a_max"] for s in all_runs)
    a_md = float(np.nanmedian([s["a_med"] for s in all_runs]))
    ch_lo = float(np.nanmin([s["chat_min"] for s in all_runs]))
    ch_md = float(np.nanmedian([s["chat_med"] for s in all_runs]))
    ch_hi = float(np.nanmax([s["chat_max"] for s in all_runs]))
    id_max = max(s["a_identity_max"] for s in all_runs)
    anomalies.append(f"[CODE cohort accounting] [D01] a_h,t over all stored runs (t = 24..143): min {a_lo:.6g}, median of run medians "
                     f"{a_md:.4f}, max {a_hi:.4f}; chat_h over C24 deaths: min {fmt(ch_lo, 6)}, median {fmt(ch_md)}, max {fmt(ch_hi)}; "
                     f"runs with chat_h < -1e-9: {n_chat} -> {'PASS' if n_chat == 0 else 'FAIL'}; max |sum a - (Out + CBc + PadCB)| "
                     f"{id_max:.3g} (tolerance 1e-6).")
    passed_names = [n for n in code_names if not any(n.split(" ")[0] in k for k in code_fail)]
    head = (f"[CODE] ALL CODE INVARIANTS PASSED in every run ({len(all_runs)} stored + {n_F} Tier F re-runs bitwise identical + "
            f"{n_V} Tier V runs): " if invariants_passed else "[CODE] Some CODE invariants FAILED (listed per run below); passed: ")
    anomalies.insert(0, head + "; ".join(passed_names) + ".")
    anomalies.append("[CODE choice twin reuse] [D02] Tier V (4 counted runs, compared bitwise; run labels and the H3 wage arrays stored "
                     "only for SC_CENTRAL SQ are excluded): " + "; ".join(reuse_txt)
                     + (f"; replacements: {'; '.join(repl_txt)}" if repl_txt else "")
                     + f". Tier F: {len(reruns) - len(repro_fail)}/{len(reruns)} re-runs bitwise identical.")
    anomalies.append(bench_txt)

    # =================================================================== calibration lists
    cal_scen = ["SC_CENTRAL"] + TIER_C_R + ["SC_CAP_GAMING"] + TIER_C_I1 + TIER_C_RP + ["SC_CH3_COPAY0"]
    for sc in cal_scen:
        seeds_sc = SEEDS_ALL if sc == "SC_CENTRAL" else SEEDS_A
        if all(an.cal_status(sc, s) is None for s in seeds_sc):
            continue
        _, _, unt = an.calibrated(sc, seeds_sc)
        fails = [f"{s}:{'/'.join((an.cal_status(sc, s) or {}).get('failed', ['missing']))}" for s in seeds_sc
                 if not (an.cal_status(sc, s) or {}).get("calibrated", False)]
        sts = [an.cal_status(sc, s) for s in seeds_sc if an.cal_status(sc, s)]
        anomalies.append(f"[CALIBRATION {sc}] calibrated {len(seeds_sc) - len(fails)}/{len(seeds_sc)}; excluded seeds with failing "
                         f"criterion {fails or 'none'}{' -> UNTRUSTED, statistics over all seeds' if unt else ''}; kappa_G* median "
                         f"{np.median([x['kappa_star'] for x in sts]):.2f}; O1 burn-in median {np.median([x['o1_burn'] for x in sts]):.4f}; "
                         f"MCD share t=12..23 median {np.median([x['mcd_share_burn'] for x in sts]):.4f}; pool drift median "
                         f"{np.median([x['pool_drift'] for x in sts]):.4f}.")

    # =================================================================== final leader selection over R (64 seeds)
    calsc = {sc: an.calibrated(sc, SEEDS_A)[0] for sc in TIER_C_R + TIER_C_I1 + TIER_C_RP
             + ["SC_CAP_GAMING", "SC_CH3_COPAY0", "SC_COLLUSION", "SC_BILL_INFLATE"]}
    cons64 = fs64["cons"]
    ret64, drop64 = fs64["ret"], fs64["drop"]
    J64 = fs64["J"]
    medJ64 = fs64["medJ"]
    feasR = fs64["feas"]
    x_star = fs64["x_star"]
    I_set = fs64["I"]
    x_rec = fs64["x_rec"]
    xr = ex(x_rec)
    xs = ex(x_star)
    d_rec, lo_rec, hi_rec = bootstrap_ci(J64[x_rec] - J64[SQ])

    def verdict_of(lo: float, hi: float) -> str:
        """[D12] 90% CI of J(x_rec) - J(SQ): below 0 -> IMPROVEMENT; above 0 -> [SQ-PREFERRED]; else [NO-SIGNIFICANT-GAIN]."""
        if hi < 0.0:
            return "IMPROVEMENT"
        if lo > 0.0:
            return "[SQ-PREFERRED]"
        return "[NO-SIGNIFICANT-GAIN]"

    verdict = verdict_of(lo_rec, hi_rec)
    improvement = verdict == "IMPROVEMENT"
    decision = xr if improvement else SQ
    sq_feas = feasible(cons64[SQ], ret64)
    sq_viol = [k for k in ret64 if not cons64[SQ][k]]
    k4_sole = not [k for k in sq_viol if k != "K4"]
    # all-seed recomputation [C02]
    fs_all = final_select(SEEDS_ALL, all_seed=True)  # K6/K7 on all 16 Tier A seeds [D21]
    ret_all, Jall = fs_all["ret"], fs_all["J"]
    x_star_all, x_rec_all = fs_all["x_star"], fs_all["x_rec"]
    _, lo_all, hi_all = bootstrap_ci(Jall[x_rec_all] - Jall[SQ])
    verdict_all = verdict_of(lo_all, hi_all)
    # weight sensitivity and mortality accounting
    w_argmin = {w2: min(feasR, key=lambda c: (float(np.median(an.Js("SC_CENTRAL", ex(c), seeds64, w=weights_o2(w2)))), lexkey(c)))
                for w2 in (0.10, 0.30)}
    x_alive = min(feasR, key=lambda c: (float(np.median(an.Js("SC_CENTRAL", ex(c), seeds64, o2key="O2_alive"))), lexkey(c)))
    # [D30, D35] iter_004 accounting (O2_chat and O4_unw) and J without ExtPub
    x_old = min(feasR, key=lambda c: (float(np.median([an.J("SC_CENTRAL", ex(c), s_, o2key="O2_chat", o4key="O4_unw")
                                                        for s_ in seeds64])), lexkey(c)))
    x_noext = min(feasR, key=lambda c: (float(np.median(an.Js("SC_CENTRAL", ex(c), seeds64, o2key="O2_noext"))), lexkey(c)))

    def jref_med(sc: str, c: Combo, seeds: list[int] = SEEDS_A) -> float:
        calc = an.calibrated("SC_CENTRAL", seeds)[0]
        cals = an.calibrated(sc, seeds)[0]
        common = [s for s in seeds if s in calc and s in cals] or list(seeds)
        return float(np.median(an.Js(sc, ex(c), common, ref_sc="SC_CENTRAL")))

    Jw = {c: 0.60 * jref_med("SC_CENTRAL", c) + 0.10 * jref_med("SC_GRAY_SHOCK", c) + 0.10 * jref_med("SC_ASSET", c)
          + 0.10 * jref_med("SC_MCD_CUT", c) + 0.10 * jref_med("SC_IDX_SUSPEND_CUT", c) for c in R}
    x_w = min(feasR, key=lambda c: (Jw[c], lexkey(c)))

    def kstat(c: Combo, cc: dict[str, Any]) -> str:
        return ", ".join(f"{k} {'ok' if cc[k] else 'FAIL'}" for k in KF if k in cc)

    inv = "" if invariants_passed else "[INVALID-INVARIANTS] "
    anomalies.append(inv + "[LEADER tau*] tau*(y) per member of R (rule; shadow FA at tau*; realized median FA over 64 seeds): "
                     + "; ".join(f"{pid_of(c)}: tau* {tau_star[c]:g} ({tau_rule[c]}; shadow {fmt(shadow_fa[c], 3)}; realized "
                                 f"{fmt(an.med('SC_CENTRAL', ex(c), seeds64, 'FA'), 3)})" for c in R) + ".")
    anomalies.append(inv + tierA1_txt + ".")
    anomalies.append(inv + f"[LEADER Tier A] {len(G_COMBOS)} combos x 16 seeds ({len(seedsA)} calibrated); retained {retA}, dropped "
                     f"{dropA or 'none'} (order K4, K7, K6, K3, K1, K5, K2); feasible {sum(feasible(consA[c], retA) for c in G_COMBOS)}; "
                     f"x16 = {pid_of(x16)} (median J {medJA[x16]:.4f}); T10 = {[pid_of(c) for c in T10]}.")
    k67_cs = []
    if k67_changed:
        k67_cs.append(f"{len(k67_changed)} K6/K7 combo decisions change ({'; '.join(k67_changed[:20])}"
                      f"{'; ...' if len(k67_changed) > 20 else ''})")
    if retA_k67 != retA:
        k67_cs.append(f"Tier A retained constraints change to {retA_k67}")
    if T10_k67[0] != x16:
        k67_cs.append(f"x16 changes to {pid_of(T10_k67[0])}")
    if T10_k67 != T10:
        k67_cs.append("T10 changes to " + str([pid_of(c) for c in T10_k67]))
    anomalies.append(inv + f"[LEADER K6/K7 seeds] [D21] K6 and K7 use the {len(seedsA)} calibrated SC_CENTRAL seeds among 101..116"
                     f"{' (UNTRUSTED: all 16)' if untA else ''} for every combo (TU12-undefined seeds left "
                     "out; V = 0 combos pass K7); all-16-seed recomputation"
                     + (f" -> [CALIBRATION-SENSITIVE] {'; '.join(k67_cs)}." if k67_cs else " -> no decision changes."))
    anomalies.append(inv + f"[LEADER R] |R| = {len(R)}, |R+| = {len(R_p)}, |R_V+| = {len(R_Vp)}, |R_I1| = {len(R_I1)}, |R500| = "
                     f"{len(R500)}, |G_nc| = {len(G_nc)}; R = {[pid_of(c) for c in R]}; R500 = {[pid_of(c) for c in R500]}; "
                     f"z_cap = {pid_of(z_cap)}.")
    anomalies.append(inv + f"[LEADER final] 64 seeds ({len(seeds64)} calibrated); retained {ret64}, dropped {drop64 or 'none'} (order "
                     f"{', '.join(ORDER_F)}); feasible {len(feasR)}/{len(R)}. x* = {pid_of(xs)} (median J {medJ64[x_star]:.4f}); I = "
                     f"{[pid_of(ex(c)) for c in I_set]}; x_rec = {pid_of(xr)} (median J {medJ64[x_rec]:.4f}); J(x_rec) - J(SQ) paired "
                     f"median {fmt(d_rec)}, 90% CI [{fmt(lo_rec)}, {fmt(hi_rec)}] -> verdict {verdict}; decision "
                     f"{pid_of(decision)}{' (x_rec)' if improvement else ' (SQ)'}; SQ itself is {'feasible' if sq_feas else 'infeasible'} "
                     f"({kstat(SQ, cons64[SQ])}); SQ violates retained constraints {sq_viol or 'none'}"
                     f"{' -> [K4-SOLE-DRIVER]' if k4_sole else ''}.")
    anomalies.append(inv + "[LEADER constraints] per member of R over 64 seeds: " + "; ".join(
        f"{pid_of(ex(c))}: {kstat(c, cons64[c])} (access {fmt(cons64[c]['K1_access'], 3)}, P23 CI lo {fmt(cons64[c]['K1_p23_lo'], 4)}, "
        f"O4 CI lo {fmt(cons64[c]['K2_lo'], 3)}, FA {fmt(cons64[c]['K3_FA'], 3)}, K4 O1_alive share {fmt(cons64[c]['K4_share'], 3)} "
        f"median ratio {fmt(cons64[c]['K4_ratio'], 4)}, on O1 share {fmt(cons64[c]['K4_share_O1'], 3)} median ratio "
        f"{fmt(cons64[c]['K4_ratio_O1'], 4)}, deaths CI lo {fmt(cons64[c]['K5_lo'], 2)}, PT {fmt(cons64[c]['K6_PT'], 3)}, TU12 "
        f"{fmt(cons64[c]['K7_TU12'], 3)}, K1s access {fmt(cons64[c]['K1s_access'], 3)})" for c in R) + ".")
    cs_flag = []
    if x_star_all != x_star:
        cs_flag.append(f"x* changes to {pid_of(ex(x_star_all))}")
    if x_rec_all != x_rec:
        cs_flag.append(f"x_rec changes to {pid_of(ex(x_rec_all))}")
    if verdict_all != verdict:
        cs_flag.append(f"verdict changes to {verdict_all}")
    if ret_all != ret64:
        cs_flag.append(f"retained constraints change to {ret_all}")
    anomalies.append(inv + f"[LEADER all seeds] recomputed on all 64 seeds: x* {pid_of(ex(x_star_all))}, x_rec {pid_of(ex(x_rec_all))}, "
                     f"verdict {verdict_all}, retained {ret_all}"
                     + (f" -> [CALIBRATION-SENSITIVE] {'; '.join(cs_flag)}." if cs_flag else " -> no decision changes."))
    anomalies.append(inv + f"[LEADER weight sensitivity] argmin J with O2 weight 0.10: {pid_of(ex(w_argmin[0.10]))}; with 0.30: "
                     f"{pid_of(ex(w_argmin[0.30]))}.")
    anomalies.append(inv + f"[LEADER mortality accounting] argmin J with O2_alive in place of O2 = {pid_of(ex(x_alive))} vs x* = "
                     f"{pid_of(xs)}{' [MORTALITY-ACCOUNTING-SENSITIVE]' if x_alive != x_star else ' (same)'}.")
    anomalies.append(inv + f"[LEADER accounting D30/D35] argmin J with the iter_004 accounting (O2_chat, O4_unw) = {pid_of(ex(x_old))}"
                     f"{' [MORTALITY-ACCOUNTING-SENSITIVE]' if x_old != x_star else ' (same as x*)'}; argmin J without ExtPub "
                     f"(O2_noext) = {pid_of(ex(x_noext))}{' [SPILLOVER-SENSITIVE]' if x_noext != x_star else ' (same as x*)'}.")
    anomalies.append(inv + f"[LEADER scenario-weighted] x*_w = {pid_of(ex(x_w))} (J_w {Jw[x_w]:.4f}); J_w(x*) = {Jw[x_star]:.4f}; "
                     f"J_w(x_rec) = {Jw[x_rec]:.4f}.")

    # robustness ranks
    def run_set(sc: str) -> list[Combo]:
        """Scenarios run on R_I1, R+ or R_V+ rank within that set [D15]."""
        if sc == "SC_CAP_GAMING":
            return R_Vp
        if sc == "SC_COLLUSION":
            return R_cfp
        if sc == "SC_BILL_INFLATE":
            return R_cfP
        if sc in TIER_C_I1:
            return R_I1
        if sc in TIER_C_RP:
            return R_p
        return R

    def scen_rank(sc: str, c: Combo) -> tuple[int, int, dict[Combo, float]]:
        rs = run_set(sc)
        cal_sc = calsc[sc]
        if sc in NO_SQ_SCENARIOS:
            mj = {y: jref_med(sc, y) for y in rs}
        else:
            mj = {y: float(np.median(an.Js(sc, ex(y), cal_sc))) for y in rs}
        order = sorted(rs, key=lambda y: (mj[y], y))
        return (order.index(c) + 1 if c in order else -1), len(rs), mj

    rank_txt = []
    RUNSET_NAME = {"SC_CAP_GAMING": "R_V+", "SC_COLLUSION": "R_cf+", "SC_BILL_INFLATE": "R_cfP"}
    ranks: dict[str, tuple[int, int]] = {}
    for sc in TIER_C_R + TIER_C_I1 + TIER_C_RP + ["SC_CAP_GAMING", "SC_COLLUSION", "SC_BILL_INFLATE"]:
        if not run_set(sc):
            rank_txt.append(f"{sc} run set empty (not run)")
            continue
        rk, n, _ = scen_rank(sc, x_rec)
        rk2, _, _ = scen_rank(sc, x_star)
        top = math.ceil(0.25 * n)
        ranks[sc] = (rk, n)
        rank_txt.append(f"{sc} x_rec {rk}/{n}{' robust' if 0 < rk <= top else (' not in set' if rk < 0 else ' NOT robust')}, "
                        f"x* {rk2}/{n} (run set {RUNSET_NAME.get(sc, 'R_I1' if sc in TIER_C_I1 else ('R+' if sc in TIER_C_RP else 'R'))})")
    anomalies.append("[DECISION ROBUSTNESS] ranks by median J within each scenario's run set (J_ref for SC_CAP_GAMING, SC_NO_BACKSTOP "
                     "and SC_REPEAL; top 25% = rank <= ceil(0.25 x set size); 'not in set' = rank undefined): "
                     + "; ".join(rank_txt) + ".")

    def robust(sc: str) -> bool:
        rk, n = ranks.get(sc, (-1, 0))
        return 0 < rk <= math.ceil(0.25 * n)

    # =================================================================== claims
    def most(flags: list[bool]) -> tuple[bool, int, int]:
        n = len(flags)
        k = int(sum(flags))
        return (n > 0 and k >= 0.75 * n, k, n)

    x16V = mk_combo(labV, V0_VS)  # labV at V0: CH8, CH10 and CLAIM-36 vary the voucher block here [D25]

    def claim(name: str, ok: bool | None, txt: str) -> None:
        tag = "N/A" if ok is None else ("PASS" if ok else "FAIL")
        anomalies.append(f"[{name}] {tag}: {txt}")

    s64 = seeds64
    k4x = k4_rule(xr, s64, "O1_alive")
    k4x_o1 = k4_rule(xr, s64, "O1")
    o1x, o1q = an.vals("SC_CENTRAL", xr, s64, "O1_alive"), an.vals("SC_CENTRAL", SQ, s64, "O1_alive")
    txt1 = (f"O1_alive(x_rec)/O1_alive(SQ) <= 0.95 in {k4x[1]:.3f} of {len(s64)} calibrated seeds (median ratio {fmt(k4x[2])}; median "
            f"O1_alive x_rec {np.median(o1x):.4f}, SQ {np.median(o1q):.4f}); on O1 (post-death months included): share {k4x_o1[1]:.3f}, "
            f"median ratio {fmt(k4x_o1[2])}.")
    if "K4" in drop64:
        claim("CLAIM-1 coverage gain", False, "K4 was dropped, so the claim fails by construction; " + txt1)
    else:
        claim("CLAIM-1 coverage gain", k4x[0], txt1)
    o3x, o3q = an.vals("SC_CENTRAL", xr, s64, "O3"), an.vals("SC_CENTRAL", SQ, s64, "O3")
    ok, k, n = most(list(o3x <= o3q + 0.005))
    claim("CLAIM-2 no burden shift", ok, f"O3(x_rec) <= O3(SQ)+0.005 in {k}/{n} seeds (median O3 x_rec {np.median(o3x):.4f}, SQ "
          f"{np.median(o3q):.4f}).")
    d2 = an.vals("SC_CENTRAL", xr, s64, "O2") - an.vals("SC_CENTRAL", SQ, s64, "O2")
    ok, k, n = most(list(d2 <= 150.0))
    claim("CLAIM-3 fiscal ceiling", ok, f"O2(x_rec)-O2(SQ) <= 150 in {k}/{n} seeds (median difference {np.median(d2):.2f} USD per "
          f"household-month, mortality-neutral).")
    c4, ok4 = [], True
    for sc in ("SC_CH2", "SC_CH3"):
        jj = an.Js(sc, xr, calsc[sc])
        okm, k, n = most(list(jj <= 0.80))
        ok4 = ok4 and okm and robust(sc)
        c4.append(f"{sc}: J(x_rec) <= 0.80 in {k}/{n} seeds (median {np.median(jj):.4f}), rank {ranks[sc][0]}/{ranks[sc][1]}")
    claim("CLAIM-4 robustness to CH2 and CH3", ok4, "; ".join(c4) + ".")
    ch10_pairs = [((V_, L_, cap_, 1.0), (V_, L_, cap_, 0.0)) for V_, L_, cap_ in ((250.0, 0.0, 2.0), (500.0, 0.0, 2.0), (500.0, 1.0, 1.0))]
    pt_txt = "; ".join(f"{pid_of(ex(c))} PT {fmt(K6[c][1], 3)}" for c in R_Vp) or "no V > 0 member"
    pt10 = "; ".join(f"{pid_of(with_vs(x16V, v1))} PT {fmt(K6[with_vs(x16V, v1)][1], 3)} vs SB=0 {fmt(K6[with_vs(x16V, v0)][1], 3)}"
                     for v1, v0 in ch10_pairs)
    if x_rec[0] > 0:
        okp = None if math.isnan(K6[x_rec][1]) else K6[x_rec][1] >= 0.5
        claim("CLAIM-5 voucher incidence", okp, f"x_rec PT median {fmt(K6[x_rec][1], 3)}; all V > 0 members of R: {pt_txt}; CH10 pairs "
              f"(SB=1 vs SB=0): {pt10}.")
    else:
        claim("CLAIM-5 voucher incidence", None, f"V(x_rec) = 0, not applicable; V > 0 members of R: {pt_txt}; CH10 pairs (SB=1 vs SB=0): "
              f"{pt10}.")
    xF35, xF20 = ex(with_lab(x16L, F=35.0)), ex(with_lab(x16L, F=20.0))
    g6c = float(np.median(an.vals("SC_CENTRAL", xF35, SEEDS_A, "gray_hour_share") - an.vals("SC_CENTRAL", xF20, SEEDS_A, "gray_hour_share")))
    g6h = float(np.median(an.vals("SC_GRAY_HIGH", xF35, calsc["SC_GRAY_HIGH"], "gray_hour_share")
                          - an.vals("SC_GRAY_HIGH", xF20, calsc["SC_GRAY_HIGH"], "gray_hour_share")))
    claim("CLAIM-6 gray leakage", g6c <= 0.10, f"median gray hour share difference F=35 - F=20 at x16L: SC_CENTRAL {g6c:.4f}; "
          f"SC_GRAY_HIGH {g6h:.4f}.")
    c7 = with_lab(with_lab(x16L, F=35.0), I=1.0)  # A1 combo with x16L's c_f and sco, F = 35, I = 1 [D25]
    a7 = an.vals("SC_CENTRAL", c7, seedsA, "access")
    claim("CLAIM-7 Medicaid access at the top floor", bool(not np.any(np.isnan(a7)) and np.median(a7) >= 0.90),
          f"{pid_of(c7)} (Tier A) median medicaid_access_rate {fmt(float(np.median(a7)), 4)}.")
    ps, psr = an.med("SC_CENTRAL", xr, s64, "pooled_share"), an.med("SC_CENTRAL", xr, s64, "pooled_saving_rate")
    claim("CLAIM-8 pooling is material", ps >= 0.15 and psr >= 0.05, f"x_rec median pooled_share {ps:.4f}, pooled_saving_rate {psr:.4f}.")
    cen = [s for s in all_runs if s["sc"] == "SC_CENTRAL" and s["raas"]]
    bad9 = [(s["seed"], pid_of(s["combo"])) for s in cen if s["split_rate"] > 0.10]
    claim("CLAIM-9 split frequency", not bad9, f"{len(bad9)} of {len(cen)} SC_CENTRAL runs exceed 0.10; max split_rate "
          f"{max(s['split_rate'] for s in cen):.4f}" + (f"; violations {bad9[:20]}" if bad9 else "") + ".")
    c10, ok10 = [], True
    for sc in ("SC_ASSET", "SC_AVOID"):
        fa = an.vals(sc, xr, calsc[sc], "FA")
        mfa = float(np.median(fa))
        if tau_star[x_rec] == 0.0:
            c10.append(f"{sc}: tau*(x_rec) = 0 by de minimis (median FA {fmt(mfa, 3)})")
        else:
            ok10 = ok10 and mfa >= 1.0
            c10.append(f"{sc}: median FA {fmt(mfa, 3)} ({'inside' if 1.0 <= mfa <= 1.5 else 'outside'} [1.0, 1.5]), backstop G "
                       f"{an.med(sc, xr, calsc[sc], 'g_backstop_phm'):.3f} USD/hh-month")
    if tau_star[x_rec] > 0.0:
        c10.append(f"SC_NO_BACKSTOP: median min_t pr_t {fmt(an.med('SC_NO_BACKSTOP', xr, calsc['SC_NO_BACKSTOP'], 'pr_min'))}, "
                   f"rationed IP-hour share {fmt(an.med('SC_NO_BACKSTOP', xr, calsc['SC_NO_BACKSTOP'], 'rationed_ip_share'))}")
    claim("CLAIM-10 earmark adequacy under estate shocks", None if tau_star[x_rec] == 0.0 else ok10, "; ".join(c10) + ".")

    def o1win(sc: str, c: Combo, s: int, a: int, b: int) -> float:
        return float(np.mean(an.r(sc, c, s)["o1_month"][a - 24:b - 24 + 1]))

    p11g = float(np.percentile([o1win("SC_GRAY_SHOCK", xr, s, 48, 60) for s in SEEDS_A], 90))
    p11c = float(np.percentile([o1win("SC_CENTRAL", xr, s, 48, 60) for s in SEEDS_A], 90))
    claim("CLAIM-11 gray-shock resilience", p11g <= 1.10 * p11c, f"p90 mean O1 months 48..60: SC_GRAY_SHOCK {p11g:.4f}, SC_CENTRAL "
          f"{p11c:.4f} (ratio {p11g / max(p11c, 1e-12):.4f}).")
    viol12 = []
    common12 = [s for s in SEEDS_A if s in calsc["SC_PANDEMIC"] and s in an.calibrated("SC_CENTRAL", SEEDS_A)[0]]
    for c in R:
        for s in common12:
            jp, jc = an.J("SC_PANDEMIC", ex(c), s, ref_sc="SC_CENTRAL"), an.J("SC_CENTRAL", ex(c), s)
            if jp < jc - 1e-12:
                a, b = an.r("SC_PANDEMIC", ex(c), s), an.r("SC_CENTRAL", ex(c), s)
                viol12.append(f"[PERVERSE-MORTALITY] ({s}, {pid_of(ex(c))}) J_ref {jp:.4f} < {jc:.4f}; O1 {a['O1']:.4f}/{b['O1']:.4f} "
                              f"O2 {a['O2']:.2f}/{b['O2']:.2f} (post-death term {a['O2_pd']:.2f}/{b['O2_pd']:.2f}) O3 "
                              f"{a['O3']:.4f}/{b['O3']:.4f} O4 {a['O4']:.3f}/{b['O4']:.3f}")
    claim("CLAIM-12 no perverse mortality", not viol12, f"{len(viol12)} violations over {len(R)} members x {len(common12)} seeds "
          "(capped contributions, D01)" + (": " + "; ".join(viol12[:25]) if viol12 else "."))
    v5 = [c for c in G_COMBOS if c[0] == 500.0]
    leak5 = {c: an.med("SC_CENTRAL", c, seedsA, "leak_net") for c in v5}
    bad13 = [pid_of(c) for c in v5 if leak5[c] > 1.0]
    okx = True if x_rec[0] == 0 else an.med("SC_CENTRAL", xr, s64, "leak_net") <= 0.5
    frp = np.sum([np.array(an.r("SC_CENTRAL", c, s)["fr_play"]) for c in v5 for s in SEEDS_A], axis=0)
    deb5 = float(np.mean([an.r("SC_CENTRAL", c, s)["debar_month"] >= 0 for c in v5 for s in SEEDS_A]))
    byL = {(int(L), int(sb)): float(np.median([leak5[c] for c in v5 if c[5] == L and c[7] == sb]))
           for L in (0.0, 1.0, 2.0) for sb in (0.0, 1.0) if any(c[5] == L and c[7] == sb for c in v5)}
    claim("CLAIM-13 fraud containment", not bad13 and okx, f"V=500 combos with median leak_net > 1.0 (net of collected CBc): "
          f"{len(bad13)} {bad13[:10]}; x_rec leak_net {fmt(an.med('SC_CENTRAL', xr, s64, 'leak_net'))}; median leak by (L, SB) at V=500: "
          f"{ {f'L{k[0]}_SB{k[1]}': round(v, 4) for k, v in byL.items()} }; D03 fr arm shares (0, 0.25, 0.5, 1.0) "
          f"{np.round(frp / max(frp.sum(), 1), 3).tolist()}; debarment rate at V=500 {deb5:.3f}.")
    c15, n_exit, ok15 = [], 0, True
    for s in s64:
        rr = an.r("SC_CENTRAL", xr, s)
        e = rr["exit_month"]
        if e >= 0:
            n_exit += 1
            om = rr["o1_month"]
            bef = om[max(0, e - 12 - 24):e - 24]
            aft = om[e + 1 - 24:e + 13 - 24]
            if len(bef) and len(aft):
                dd = float(np.mean(aft) - np.mean(bef))
                if dd > 0.02:
                    ok15 = False
                c15.append(f"seed {s} exit t={e}: {dd:+.4f}")
    claim("CLAIM-15 vendor-exit resilience", ok15 if n_exit else None,
          f"SC_CENTRAL x_rec exit rate {n_exit}/{len(s64)}; " + ("; ".join(c15) if c15 else "not exercised (no vendor exit)") + ".")
    a16 = an.med("SC_MCD_CUT", xr, calsc["SC_MCD_CUT"], "access")
    claim("CLAIM-16 Medicaid cut", a16 >= 0.90, f"x_rec median medicaid_access_rate under SC_MCD_CUT {fmt(a16)}.")
    rat17 = [an.r("SC_OUTSIDE", xr, s)["formal_head_60"] / max(an.r("SC_CENTRAL", xr, s)["formal_head_60"], 1e-9) for s in SEEDS_A]
    claim("CLAIM-17 outside-option shock", float(np.median(rat17)) >= 0.90, f"median formal headcount ratio at t=60 OUTSIDE/CENTRAL "
          f"{np.median(rat17):.4f}.")
    pairs = []
    for sc in ("SC_ASSET", "SC_AVOID"):
        for s in SEEDS_A:
            pairs.append(an.J(sc, xr, s, ref_sc="SC_CENTRAL") > an.J(sc, SQ, s, ref_sc="SC_CENTRAL"))
    sh18 = float(np.mean(pairs))
    claim("CLAIM-18 estate-shock robustness", sh18 <= 0.10, f"share of (seed, scenario) pairs with J_ref(x_rec) > J_ref(SQ) = {sh18:.4f} "
          f"({sum(pairs)}/{len(pairs)}).")
    a19 = an.med("SC_IDX_SUSPEND_CUT", xr, calsc["SC_IDX_SUSPEND_CUT"], "access")
    j19 = [an.J("SC_IDX_SUSPEND", xr, s, ref_sc="SC_CENTRAL") <= an.J("SC_IDX_SUSPEND", SQ, s, ref_sc="SC_CENTRAL")
           for s in calsc["SC_IDX_SUSPEND"]]
    ok19m, k19, n19 = most(j19)
    path = {lab: (an.med("SC_IDX_SUSPEND_CUT", c, calsc["SC_IDX_SUSPEND_CUT"], "access_pre60"),
                  an.med("SC_IDX_SUSPEND_CUT", c, calsc["SC_IDX_SUSPEND_CUT"], "access_post60")) for lab, c in (("x_rec", xr), ("SQ", SQ))}
    claim("CLAIM-19 index suspension", a19 >= 0.90 and ok19m, f"SC_IDX_SUSPEND_CUT median access {fmt(a19)}; SC_IDX_SUSPEND "
          f"J_ref(x_rec) <= J_ref(SQ) in {k19}/{n19} seeds; access before/after t=60 (SC_IDX_SUSPEND_CUT): x_rec "
          f"{fmt(path['x_rec'][0])}/{fmt(path['x_rec'][1])}, SQ {fmt(path['SQ'][0])}/{fmt(path['SQ'][1])}.")
    padc = np.sum([np.array(an.r("SC_CENTRAL", ex(c), s)["pad_share"]) for c in R for s in SEEDS_A], axis=0)
    detc = int(sum(an.r("SC_CENTRAL", ex(c), s)["pad_det"] for c in R for s in SEEDS_A))
    if x_rec[3] == 1.0:
        pn = an.med("SC_PAD30", xr, calsc["SC_PAD30"], "pad_excess_net_phm")
        psh = an.med("SC_PAD30", xr, calsc["SC_PAD30"], "pad_net_sup_share")
        claim("CLAIM-20 padding containment", pn <= 0.5 and psh <= 0.10, f"SC_PAD30 x_rec median padded excess net {pn:.4f} USD/hh-month, "
              f"{psh:.4f} of Sup; SC_CENTRAL pad arm shares over R {np.round(padc / max(padc.sum(), 1e-9), 3).tolist()}, detections {detc}.")
    else:
        claim("CLAIM-20 padding containment", None, f"I_idx(x_rec) = 0, not applicable; SC_CENTRAL pad arm shares over R "
              f"{np.round(padc / max(padc.sum(), 1e-9), 3).tolist()}, detections {detc}.")
    g21 = {lab: an.med("SC_CENTRAL", c, s64, "g_med") for lab, c in (("x_rec", xr), ("SQ", SQ))}
    w21 = {lab: an.med("SC_CENTRAL", c, s64, "wh_pos_share") for lab, c in (("x_rec", xr), ("SQ", SQ))}
    claim("CLAIM-21 withholding", g21["x_rec"] - g21["SQ"] <= 0.05, f"SC_CENTRAL (64 seeds) median g_t x_rec {g21['x_rec']:.4f}, SQ "
          f"{g21['SQ']:.4f} (difference {g21['x_rec'] - g21['SQ']:+.4f}); share of agency-quarters with wh > 0: x_rec "
          f"{w21['x_rec']:.4f}, SQ {w21['SQ']:.4f}.")
    sns = [an.r("SC_CENTRAL", SQ, s)["sns"] for s in s64]
    rho22 = float(spearmanr(sns, an.vals("SC_CENTRAL", SQ, s64, "O1")).correlation)
    claim("CLAIM-22 supply responds", rho22 < 0, f"Spearman(sns, O1(SQ)) = {rho22:.4f} over {len(s64)} seeds.")
    a23 = an.med("SC_CHURN_HIGH", xr, calsc["SC_CHURN_HIGH"], "access")
    claim("CLAIM-23 churn stress", a23 >= 0.90 and robust("SC_CHURN_HIGH"), f"x_rec median access {fmt(a23)}; rank "
          f"{ranks['SC_CHURN_HIGH'][0]}/{ranks['SC_CHURN_HIGH'][1]}.")
    c24, ok24 = [], True
    for c in R_p:
        rfa = an.med("SC_CENTRAL", ex(c), seeds64, "FA")
        ok24 = ok24 and 1.0 <= rfa <= 1.5
        c24.append(f"{pid_of(ex(c))} realized {fmt(rfa, 3)}, shadow {fmt(shadow_fa[c], 3)}, ratio {fmt(rfa / shadow_fa[c], 3)}")
    claim("CLAIM-24 earmark sizing", ok24 if R_p else None, ("; ".join(c24) if c24 else "no member of R has tau* > 0") + ".")
    clip = an.med("SC_CENTRAL", xr, s64, "p_gray_clip_hi_share")
    sgl = an.med("SC_CENTRAL", SQ, s64, "sg_late")
    claim("CLAIM-25 gray clearing", clip <= 0.10 and 0.2187 - 0.05 <= sgl <= 0.40 + 0.05, f"x_rec median share of post-commit months "
          f"at the p_gray upper clip {clip:.4f}; SQ median gray worker share t=120..143 {sgl:.4f} (band [0.1687, 0.45]).")
    claim("CLAIM-26 gray platform", robust("SC_GRAY_PLATFORM"), f"x_rec rank under SC_GRAY_PLATFORM {ranks['SC_GRAY_PLATFORM'][0]}/"
          f"{ranks['SC_GRAY_PLATFORM'][1]}.")
    # ---- iter_004 claims
    cal27 = calsc["SC_IP_OUTAGE"]
    a27 = an.med("SC_IP_OUTAGE", xr, cal27, "access")
    a27w = an.med("SC_IP_OUTAGE", xr, cal27, "access_48_56")

    def path27(c: Combo) -> list[float]:
        arr = np.array([an.r("SC_IP_OUTAGE", c, s)["access_path_44_60"] for s in cal27], dtype=np.float64)
        return [round(float(x), 4) for x in np.nanmedian(arr, axis=0)] if len(arr) else []

    claim("CLAIM-27 IP outage", a27 >= 0.90 and a27w >= 0.75, f"SC_IP_OUTAGE x_rec median access t=24..143 {fmt(a27)}, t=48..56 "
          f"{fmt(a27w)}; monthly median access t=44..60 x_rec {path27(xr)}, SQ {path27(SQ)}; IP aide headcount t=47/t=60 x_rec "
          f"{an.med('SC_IP_OUTAGE', xr, cal27, 'ip_head_47'):.1f}/{an.med('SC_IP_OUTAGE', xr, cal27, 'ip_head_60'):.1f}, SQ "
          f"{an.med('SC_IP_OUTAGE', SQ, cal27, 'ip_head_47'):.1f}/{an.med('SC_IP_OUTAGE', SQ, cal27, 'ip_head_60'):.1f}.")
    a28 = an.med("SC_CENTRAL", xr, s64, "access_ex_fip")
    claim("CLAIM-28 access is not family relabelling", a28 >= 0.90, f"x_rec median medicaid_access_rate_ex_fip {fmt(a28)}; family-IP share "
          f"of delivered Medicaid hours x_rec {fmt(an.med('SC_CENTRAL', xr, s64, 'fip_share_mcd'))}, SQ "
          f"{fmt(an.med('SC_CENTRAL', SQ, s64, 'fip_share_mcd'))}.")
    if x_rec[0] > 0:
        y29, lab29 = x_rec, "x_rec"
    elif R_Vp:
        y29, lab29 = min(R_Vp, key=lambda c: (medJ64[c], c)), "best V > 0 member of R (V(x_rec) = 0)"
    else:
        y29, lab29 = None, ""
    if y29 is None:
        claim("CLAIM-29 voucher edge without exploration", None, "no V > 0 member of R; not exercised.")
    else:
        y0 = with_vs(y29, V0_VS)
        ok_s = [s for s in seedsA if all(an.r("SC_CENTRAL", c, s)["exit_month"] < 0 and an.r("SC_CENTRAL", c, s)["debar_month"] < 0
                                         for c in (y29, y0))]
        if len(ok_s) < 4:
            claim("CLAIM-29 voucher edge without exploration", None, f"{lab29} {pid_of(y29)}: {len(ok_s)} Tier A seeds without exit or "
                  "debarment in either arm (< 4); not exercised.")
        else:
            j1, j0 = float(np.median(an.Js("SC_CENTRAL", y29, ok_s))), float(np.median(an.Js("SC_CENTRAL", y0, ok_s)))
            claim("CLAIM-29 voucher edge without exploration", j1 < j0, f"{lab29} {pid_of(y29)} vs V0 twin {pid_of(y0)} on {len(ok_s)} "
                  f"Tier A seeds without exit or debarment: median J {j1:.4f} vs {j0:.4f}.")
    c30, ok30 = [], True
    for c in R_Vp:
        ln = an.vals("SC_CENTRAL", ex(c), s64, "leak_net")
        ok30 = ok30 and float(np.median(ln)) >= 0.0
        c30.append(f"{pid_of(ex(c))} median {float(np.median(ln)):.4f}, seed share < 0 {float(np.mean(ln < 0)):.3f}")
    claim("CLAIM-30 no clawback windfall", ok30 if R_Vp else None, ("; ".join(c30) if c30 else "no V > 0 member of R") + ".")
    ext31 = an.med("SC_CENTRAL", xr, s64, "ext_phm")
    if x_rec[2] > 25.0:
        s31 = [s for s in s64 if an.r("SC_CENTRAL", SQ, s)["e_sp"] >= 0.30]
        k31 = k4_rule(xr, s31, "O1_alive") if s31 else (False, 0.0, math.nan)
        claim("CLAIM-31 spillover robustness", k31[0], f"F(x_rec) = {x_rec[2]:g}; on {len(s31)} calibrated seeds with e_sp >= 0.30 the "
              f"O1_alive ratio <= 0.95 in share {k31[1]:.3f} (median ratio {fmt(k31[2])}); median ext_t at x_rec {fmt(ext31)} USD/hh-month.")
    else:
        claim("CLAIM-31 spillover robustness", None, f"F(x_rec) = {x_rec[2]:g} <= 25, spillover 0 by construction: not exercised; median "
              f"ext_t at x_rec {fmt(ext31)} USD/hh-month.")
    s32a = [s for s in s64 if an.r("SC_CENTRAL", SQ, s)["gamma_ent"] <= 1.75]
    s32b = [s for s in s64 if an.r("SC_CENTRAL", SQ, s)["ell_cert"] >= 3]
    k32a = k4_rule(xr, s32a, "O1_alive") if s32a else (False, 0.0, math.nan)
    k32b = k4_rule(xr, s32b, "O1_alive") if s32b else (False, 0.0, math.nan)
    claim("CLAIM-32 entry robustness", k32a[0] and k32b[0], f"gamma_ent <= 1.75: {len(s32a)} seeds, share {k32a[1]:.3f} (median ratio "
          f"{fmt(k32a[2])}); ell_cert >= 3: {len(s32b)} seeds, share {k32b[1]:.3f} (median ratio {fmt(k32b[2])}); median uf_t x_rec "
          f"{fmt(an.med('SC_CENTRAL', xr, s64, 'uf_mean'))}, SQ {fmt(an.med('SC_CENTRAL', SQ, s64, 'uf_mean'))}.")
    if tau_star[x_rec] > 0.0:
        c33, ok33 = [], True
        for sc in TIER_C_RP:
            a33 = an.med(sc, xr, calsc[sc], "access")
            r33 = an.med(sc, xr, calsc[sc], "rationed_ip_share")
            ok33 = ok33 and a33 >= 0.90 and r33 <= 0.05
            c33.append(f"{sc}: median access {fmt(a33)}, rationed IP share {fmt(r33)}, min pr_t {fmt(an.med(sc, xr, calsc[sc], 'pr_min'))}")
        claim("CLAIM-33 no-backstop and repeal", ok33, "; ".join(c33) + ".")
    else:
        claim("CLAIM-33 no-backstop and repeal", None, "tau*(x_rec) = 0: not exercised; ranks within R+: "
              + "; ".join(f"{sc} x_rec not in R+ (set size {len(R_p)})" for sc in TIER_C_RP) + ".")
    claim("CLAIM-34 no-efficacy robustness", robust("SC_NO_EFFICACY"), f"x_rec rank under SC_NO_EFFICACY "
          f"{ranks['SC_NO_EFFICACY'][0]}/{ranks['SC_NO_EFFICACY'][1]}.")
    sd0x = an.med("SC_CENTRAL", xr, s64, "access_sd0")
    claim("CLAIM-35 agency-only households", (not math.isnan(sd0x)) and sd0x >= 0.80, f"x_rec median access_sd0 {fmt(sd0x)}, access_sd1 "
          f"{fmt(an.med('SC_CENTRAL', xr, s64, 'access_sd1'))}; SQ access_sd0 {fmt(an.med('SC_CENTRAL', SQ, s64, 'access_sd0'))}, "
          f"access_sd1 {fmt(an.med('SC_CENTRAL', SQ, s64, 'access_sd1'))}.")
    c36, ok36 = [], True
    for v1, v0 in ch10_pairs:
        t1 = an.med("SC_CENTRAL", with_vs(x16V, v1), SEEDS_A, "tu12")
        t0 = an.med("SC_CENTRAL", with_vs(x16V, v0), SEEDS_A, "tu12")
        ok36 = ok36 and not (math.isnan(t1) or math.isnan(t0)) and t1 >= t0
        c36.append(f"{pid_of(with_vs(x16V, v1))}: TU12 SB=1 {fmt(t1)} vs SB=0 {fmt(t0)}")
    claim("CLAIM-36 ban does not cut reach", ok36, "; ".join(c36) + ".")

    # =================================================================== counter-hypotheses
    def ch2(sc: str, c: Combo) -> tuple[float, float, int]:
        per_seed, ae_r, ae_t, n_ad = [], 0, 0, 0
        for s in SEEDS_A:
            main = an.r(sc, c, s)["adopters"]
            tw = an.res[(sc, False, c, s)]["twin_out"]
            rat = []
            for hid, at, paid, aen in main:
                tr_ = tw.get(hid)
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

    fa_x = an.vals("SC_CENTRAL", xr, s64, "FA")
    anomalies.append(f"[CH1] x_rec: ch1_liquid12 {fmt(an.med('SC_CENTRAL', xr, s64, 'ch1_liquid12'))}, top-decile Rev share "
                     f"{fmt(an.med('SC_CENTRAL', xr, s64, 'ch1_topdecile_rev_share'))}, lag months "
                     f"{fmt(an.med('SC_CENTRAL', xr, s64, 'ch1_lag_months'), 1)}, FA median {fmt(float(np.median(fa_x)), 3)} "
                     f"(fa_no_outlay share {np.mean(an.vals('SC_CENTRAL', xr, s64, 'fa_no_outlay')):.3f}).")
    ch2c = ch2("SC_CENTRAL", xr)
    v2 = ("supported in-sim" if (not math.isnan(ch2c[0]) and ch2c[0] > -0.05) else
          ("falsified in-sim" if (not math.isnan(ch2c[0]) and ch2c[0] <= -0.10 and not math.isnan(ch2c[1]) and ch2c[1] <= 1.0)
           else "inconclusive"))
    anomalies.append(f"[CH2] x_rec vs RaaS-disabled twins (SC_CENTRAL only [D15]): paid-hours change {fmt(ch2c[0])}, AE ratio "
                     f"{fmt(ch2c[1])} ({ch2c[2]} adopters) -> {v2}.")
    assert to500(x_rec) in R500
    x5 = with_tau(to500(x_rec), tau_star[R500_src[to500(x_rec)]])  # Tier D runs R500 at tau* of its first preimage [D25]
    r3 = [an.r("SC_CH3_COPAY0", x5, s)["ch3_retention12"] for s in SEEDS_A]
    r3m = float(np.nanmedian(r3)) if not np.all(np.isnan(r3)) else math.nan
    exits = [s["exit_month"] >= 0 for s in cen]
    anomalies.append(f"[CH3] SC_CH3_COPAY0 retention12 at {pid_of(x5)}: {fmt(r3m)}; x_rec vendor margin median "
                     f"{fmt(an.med('SC_CENTRAL', xr, s64, 'ch3_vendor_margin'))}; share of seeds with c_full > 500 "
                     f"{np.mean([an.r('SC_CENTRAL', SQ, s)['c_full'] > 500 for s in SEEDS_A]):.3f}; vendor exit share over SC_CENTRAL runs "
                     f"{np.mean(exits):.3f}.")
    fe_c = float(np.median(an.vals("SC_CENTRAL", xF35, SEEDS_A, "O1") - an.vals("SC_CENTRAL", xF20, SEEDS_A, "O1")))
    fe_h = float(np.median(an.vals("SC_GRAY_HIGH", xF35, SEEDS_A, "O1") - an.vals("SC_GRAY_HIGH", xF20, SEEDS_A, "O1")))
    anomalies.append(f"[CH4] floor effect O1(x16L F=35)-O1(x16L F=20): SC_CENTRAL {fe_c:.4f}, SC_GRAY_HIGH {fe_h:.4f} -> "
                     f"{'supported in-sim' if abs(fe_c) >= 2.0 * abs(fe_h) else 'not supported in-sim'}; x_rec gray hour share median "
                     f"{an.med('SC_CENTRAL', xr, s64, 'gray_hour_share'):.4f}.")
    a5 = {sc: (an.med(sc, SQ, SEEDS_A if sc != "SC_CENTRAL" else s64, "acc"), an.med(sc, SQ, SEEDS_A if sc != "SC_CENTRAL" else s64, "access"))
          for sc in ("SC_CENTRAL", "SC_MCD_CUT", "SC_IDX_SUSPEND_CUT")}
    anomalies.append("[CH5] SQ agency acceptance / access: " + "; ".join(f"{k} {fmt(v[0])} / {fmt(v[1])}" for k, v in a5.items())
                     + f" -> {'falsified in-sim' if a5['SC_CENTRAL'][0] < 0.5 else 'not falsified'} (acceptance < 0.50 falsifies).")
    for sc in ("SC_CENTRAL", "SC_OUTSIDE"):
        c8, c0 = ex(with_lab(x16L, cf=8.0)), ex(with_lab(x16L, cf=0.0))
        dh, dr = [], []
        for s in SEEDS_A:
            a8, a0 = an.r(sc, c8, s), an.r(sc, c0, s)
            dh.append(a8["formal_head_late"] / max(a0["formal_head_late"], 1e-9) - 1.0)
            dr.append((a8["formal_wage_late"] / a8["outside_wage_late"]) / (a0["formal_wage_late"] / a0["outside_wage_late"]) - 1.0)
        mh, mr = float(np.median(dh)), float(np.median(dr))
        v6 = ("falsified in-sim" if (mh >= 0.05 and abs(mr) < 0.02) else
              ("supported in-sim" if (mh < 0.01 or (mh >= 0.05 and mr >= 0.02)) else "inconclusive"))
        anomalies.append(f"[CH6 {sc}] x16L c_f=8 vs 0 (sco {int(x16L[9])}) (t=120..143): d_head {mh:.4f}, d_ratio {mr:.4f} -> {v6}.")
    for sc in ("SC_CENTRAL", "SC_CHURN_HIGH"):
        rets, ents, shr, drs, gam = [], [], [], [], []
        for s in SEEDS_A:
            a35, a20 = an.r(sc, xF35, s), an.r(sc, xF20, s)
            r_ = a20["f_seps"] - a35["f_seps"]
            e_ = a35["f_ents"] - a20["f_ents"]
            rets.append(r_)
            ents.append(e_)
            if r_ + e_ > 0:
                shr.append(r_ / (r_ + e_))
                gam.append(a35["gamma_ret"])
            drs.append((a35["formal_wage_late"] / a35["outside_wage_late"]) / (a20["formal_wage_late"] / a20["outside_wage_late"]) - 1.0)
        msr = float(np.median(shr)) if shr else math.nan
        sep_sq = an.med(sc, SQ, SEEDS_A, "ch7_formal_sep_annual")
        fals = (float(np.median(rets)) <= 0 and float(np.median(drs)) > 0.02) or sep_sq < 0.15
        rho = float(spearmanr(shr, gam).correlation) if len(shr) >= 3 else math.nan
        v7 = "falsified in-sim" if fals else ("supported in-sim" if (not math.isnan(msr) and msr >= 0.5) else "not supported in-sim")
        anomalies.append(f"[CH7 {sc}] x16L F=35 vs F=20: median Ret {np.median(rets):.1f}, Ent {np.median(ents):.1f}, share_ret {fmt(msr)}, "
                         f"d_ratio {np.median(drs):.4f}; SQ annual formal separation rate {fmt(sep_sq)}; Spearman(share_ret, gamma_ret) "
                         f"{fmt(rho)} -> {v7}.")
    zL0, zL2 = with_vs(x16V, (500.0, 0.0, 1.0, 1.0)), with_vs(x16V, (500.0, 2.0, 1.0, 1.0))  # SB = 1 arms [D13]
    for sc in ("SC_CENTRAL",):
        tu0, tu2 = an.med(sc, zL0, SEEDS_A, "tu12"), an.med(sc, zL2, SEEDS_A, "tu12")
        gp0, gp2 = an.med(sc, zL0, SEEDS_A, "gpg"), an.med(sc, zL2, SEEDS_A, "gpg")
        dtu = (tu2 / tu0 - 1.0) if (not math.isnan(tu0) and tu0 > 0) else math.nan
        dgp = (gp2 / gp0 - 1.0) if gp0 > 0 else math.nan
        if math.isnan(dtu):
            v8 = "undefined (no take-up at L0)"
        elif dtu > -0.10 and not math.isnan(dgp) and dgp <= -0.50:
            v8 = "falsified in-sim"
        elif dtu < -0.20:
            v8 = "supported in-sim"
        else:
            v8 = "inconclusive"
        anomalies.append(f"[CH8 lag {sc}] {pid_of(zL0)} vs {pid_of(zL2)}: TU12 {fmt(tu0)} -> {fmt(tu2)} ({fmt(dtu)}), ghost payments "
                         f"{fmt(gp0)} -> {fmt(gp2)} USD/hh-month ({fmt(dgp)}) -> {v8}.")
    nz = with_nocap(z_cap, 1.0)
    to_c, to_n = an.med("SC_CENTRAL", z_cap, SEEDS_A, "to_per_unit"), an.med("SC_CENTRAL", nz, SEEDS_A, "to_per_unit")
    ao_c = an.med("SC_CENTRAL", z_cap, SEEDS_A, "addon_share")
    gain = float(np.median([an.r("SC_CENTRAL", z_cap, s)["addon_rev36"] - an.r("SC_CENTRAL", nz, s)["addon_rev36"] for s in SEEDS_A]))
    cut = float(np.median([(an.r("SC_CENTRAL", nz, s)["vend_rev36"] - an.r("SC_CENTRAL", nz, s)["addon_rev36"])
                           - (an.r("SC_CENTRAL", z_cap, s)["vend_rev36"] - an.r("SC_CENTRAL", z_cap, s)["addon_rev36"]) for s in SEEDS_A]))
    dto = (to_c / to_n - 1.0) if (not math.isnan(to_n) and to_n > 0 and not math.isnan(to_c)) else math.nan
    if not math.isnan(dto) and dto < 0.05 and ao_c < 0.05:
        v8c = "falsified in-sim"
    elif cut > 0 and gain >= 0.5 * cut:
        v8c = "supported in-sim"
    else:
        v8c = "inconclusive"
    aop = np.sum([np.array(an.r("SC_CENTRAL", ex(c), s)["ao_play"]) for c in R_Vp for s in SEEDS_A], axis=0) if R_Vp else np.zeros(3)
    scp = np.sum([np.array(an.r("SC_CENTRAL", ex(c), s)["sc_play"]) for c in R_Vp for s in SEEDS_A], axis=0) if R_Vp else np.zeros(2)
    anomalies.append(f"[CH8 cap] {pid_of(z_cap)} vs no-cap: TO {fmt(to_c, 2)} vs {fmt(to_n, 2)} ({fmt(dto)}), add-on revenue share "
                     f"{fmt(ao_c)}, median add-on gain {gain:.1f} vs price-revenue cut {cut:.1f} USD -> {v8c}; add-on arm shares "
                     f"{np.round(aop / max(aop.sum(), 1), 3).tolist()}, screening arm shares {np.round(scp / max(scp.sum(), 1), 3).tolist()} "
                     f"(V > 0 members of R, SC_CENTRAL).")
    if R_Vp:
        cg = [f"{pid_of(ex(c))} J_ref {jref_med('SC_CAP_GAMING', c):.4f}, leak_net {fmt(an.med('SC_CAP_GAMING', ex(c), SEEDS_A, 'leak_net'))}"
              for c in R_Vp[:8]]
        anomalies.append("[CH8 SC_CAP_GAMING] " + "; ".join(cg) + ".")
    # ---- CH9 family-IP conversion [D16]: x16L F = 35 vs F = 20, SC_CENTRAL, seeds 101..116
    r9, f9, d9 = [], [], []
    for s in SEEDS_A:
        a35, a20 = an.r("SC_CENTRAL", xF35, s), an.r("SC_CENTRAL", xF20, s)
        dp = a35["ch9_paid"] - a20["ch9_paid"]
        dt_ = a35["ch9_total"] - a20["ch9_total"]
        dfi = a35["ch9_fip"] - a20["ch9_fip"]
        dip = a35["ch9_ip"] - a20["ch9_ip"]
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
    md9 = np.median(np.array(d9), axis=0) if d9 else np.full(4, math.nan)

    def modes9(c: Combo) -> str:
        mm9 = np.sum([np.array(an.r("SC_CENTRAL", c, s)["ch9_modes"]) for s in s64], axis=0)
        out = []
        for k_, lab in ((1, "converting"), (0, "non-converting")):
            tot = mm9[k_][2]
            out.append(f"{lab} INF {mm9[k_][0] / tot:.3f} MCD {mm9[k_][1] / tot:.3f}" if tot > 0 else f"{lab} none")
        return ", ".join(out)

    fsq = an.med("SC_CENTRAL", SQ, s64, "fam_ip_share_sq")
    anomalies.append(f"[CH9] {pid_of(xF35)} vs {pid_of(xF20)} (SC_CENTRAL, seeds 101..116, ever-eligible C24 households): median "
                     f"d_paid {md9[0]:.1f}, d_total {md9[1]:.1f}, d_fip {md9[2]:.1f}, d_ip {md9[3]:.1f} hours; median ch9_ratio "
                     f"{fmt(m9)} ({len(r9)} seeds with d_paid > 0); median d_fip/d_ip {fmt(mf9)} ({len(f9)} seeds with d_ip > 0) -> {v9}. "
                     f"Family-IP share of IP hours SQ {fmt(an.med('SC_CENTRAL', SQ, s64, 'fip_share_ip'))}, x_rec "
                     f"{fmt(an.med('SC_CENTRAL', xr, s64, 'fip_share_ip'))}; mode shares of family-available eligible households "
                     f"(SC_CENTRAL, 64 seeds) SQ: {modes9(SQ)}; x_rec: {modes9(xr)}; SQ family share of active IP providers t=12..23 "
                     f"{fmt(fsq)} vs P9 lower bound 0.5663.")
    # ---- CH10 screening ban [D16]
    c10t, n_ret_bad, n_exit_up, n_ret_weak = [], 0, 0, 0
    for v1, v0 in ch10_pairs:
        y1, y0 = with_vs(x16V, v1), with_vs(x16V, v0)
        r1 = [an.r("SC_CENTRAL", y1, s) for s in SEEDS_A]
        r0 = [an.r("SC_CENTRAL", y0, s) for s in SEEDS_A]
        dsu = float(np.median([a["ch10_signup"] - b["ch10_signup"] for a, b in zip(r1, r0)]))
        dac = [a["ch10_active_pm"] - b["ch10_active_pm"] for a, b in zip(r1, r0)]
        dre = [a["ch10_ret12"] - b["ch10_ret12"] for a, b in zip(r1, r0)
               if not (math.isnan(a["ch10_ret12"]) or math.isnan(b["ch10_ret12"]))]
        mdac = float(np.nanmedian(dac)) if not np.all(np.isnan(dac)) else math.nan
        mdre = float(np.median(dre)) if dre else math.nan
        dex = float(np.mean([a["exit_month"] >= 0 for a in r1]) - np.mean([b["exit_month"] >= 0 for b in r0]))
        if not math.isnan(mdre) and mdre <= -0.15:
            n_ret_bad += 1
        if math.isnan(mdre) or mdre > -0.05:
            n_ret_weak += 1
        if dex > 0:
            n_exit_up += 1
        c10t.append(f"{pid_of(y1)} vs SB=0: d_signup {dsu:+.1f}, d_active {fmt(mdac)} unit-months per base member, d_ret {fmt(mdre)} "
                    f"({len(dre)} seeds defined), d_exit {dex:+.3f}")
    if n_ret_bad >= 2 or n_exit_up >= 2:
        v10 = "supported in-sim"
    elif n_ret_weak == 3 and n_exit_up == 0:
        v10 = "falsified in-sim"
    else:
        v10 = "inconclusive"
    anomalies.append("[CH10] SB = 1 vs SB = 0 at labV (SC_CENTRAL, seeds 101..116; d_ret in retention-share "
                     "units, -0.15 = 15 percentage points): " + "; ".join(c10t) + f" -> {v10} (repair-time falsifier not testable).")
    # ---- [D20] diagnostics at x_rec and SQ (SC_CENTRAL, 64 seeds)
    diag = []
    for lab, c in (("x_rec", xr), ("SQ", SQ)):
        def g(k: str, c: Combo = c) -> str:
            return fmt(an.med("SC_CENTRAL", c, s64, k))

        deb = np.array([an.r("SC_CENTRAL", c, s)["debar_month"] for s in s64])
        diag.append(f"{lab} {pid_of(c)}: debarment rate {np.mean(deb >= 0):.3f} (months {sorted(int(x) for x in deb[deb >= 0])[:10]}); "
                    f"CB/CBc/CBu {g('cb_phm')}/{g('cbc_phm')}/{g('cbu_phm')} USD/hh-month; mean fr {g('fr_mean')}, share of "
                    f"quarters with fr > 0 {g('fr_pos_share')}; family-IP hours {g('fip_phm')} per hh-month, share of IP {g('fip_share_ip')}, "
                    f"of Medicaid {g('fip_share_mcd')}, FamPay {g('fampay_phm')}; access_sd0 {g('access_sd0')}, access_sd1 "
                    f"{g('access_sd1')}, access_ex_fip {g('access_ex_fip')}; M_sp max {g('msp_max')}, ext {g('ext_phm')}; relE mean "
                    f"{g('relE_mean')}, uf mean {g('uf_mean')}, entrants per month {g('ents_per_month')}; TU12 {g('tu12')} (K7 "
                    f"{'n/a' if c[0] == 0 else ('ok' if K7[with_tau(c, 0.0)][0] else 'FAIL')}); CH10 signup {g('ch10_signup')}, active "
                    f"{g('ch10_active_pm')}, ret12 {g('ch10_ret12')}; a_h min/median/max {g('a_min')}/{g('a_med')}/{g('a_max')}, chat "
                    f"{g('chat_min')}/{g('chat_med')}/{g('chat_max')}")
    rx = an.r("SC_CENTRAL", xr, s64[0])
    diag.append(f"x_rec seed {s64[0]} D03 decisions (t, EV by arm, fr arm, rebate arm): "
                + "; ".join(f"t{e['t']} EV {[round(v, 1) for v in e['ev']]} fr{e['fr']} rb{e['rb']}" for e in rx["ev_log"][:12])
                + f"; fr path {rx['fr_path'][:12]}; rebate path {rx['rb_path'][:12]}")
    anomalies.append("[D20 DIAGNOSTICS] " + " | ".join(diag) + ".")
    nb_txt = []
    for sc in TIER_C_RP:
        for c in R_p:
            rr_ = [an.r(sc, ex(c), s) for s in calsc[sc]]
            if not rr_:
                continue
            nb_txt.append(f"{sc} {pid_of(ex(c))}: median min pr_t {float(np.median([x['pr_min'] for x in rr_])):.4f}, months with pr < 1 "
                          f"{float(np.median([x['pr_lt1_months'] for x in rr_])):.1f}, rationed IP hours {float(np.median([x['rationed_phm'] for x in rr_])):.3f} "
                          f"per hh-month (share {float(np.median([x['rationed_ip_share'] for x in rr_])):.4f}), unpaid Sup/Credit/V "
                          f"{float(np.median([x['unpaid_sup_phm'] for x in rr_])):.3f}/{float(np.median([x['unpaid_credit_phm'] for x in rr_])):.3f}/"
                          f"{float(np.median([x['unpaid_v_phm'] for x in rr_])):.3f}")
    anomalies.append("[D20 NO-BACKSTOP AND REPEAL] " + ("; ".join(nb_txt) if nb_txt else "R+ is empty (no member of R has tau* > 0); "
                                                         "SC_NO_BACKSTOP and SC_REPEAL not run") + ".")
    # vendor-survival-conditional J
    for lab, c in (("x_rec", xr), ("SQ", SQ)):
        js = an.Js("SC_CENTRAL", c, s64)
        ex_m = np.array([an.r("SC_CENTRAL", c, s)["exit_month"] >= 0 for s in s64])
        anomalies.append(f"[VENDOR SURVIVAL {lab}] median J with vendor surviving to t=143 {fmt(float(np.median(js[~ex_m])) if (~ex_m).any() else math.nan)} "
                         f"({int((~ex_m).sum())} seeds), with exit {fmt(float(np.median(js[ex_m])) if ex_m.any() else math.nan)} "
                         f"({int(ex_m.sum())} seeds).")
    # =================================================================== iter_005 [D22-D42]
    # ---- (8) launch reserve and CH12 [D23, D38]
    def rs_var(rm: float) -> Combo:
        return ex(z_rs) if rm == 0.0 else with_rm(ex(z_rs), rm)  # type: ignore[arg-type]

    R_rec = 0.0
    rs_lines: list[str] = []
    ch12_txt = "Tier RS empty (R+ is empty): not exercised"
    claim44: tuple[bool | None, str] = (None, "R+ is empty: the reserve step (8) is not exercised")
    if z_rs is not None:
        sA_nb = an.calibrated("SC_NO_BACKSTOP", SEEDS_A)[0]
        adm: list[float] = []
        J0 = J64[z_rs]
        for rm in (3.0, 6.0, 12.0):
            v = rs_var(rm)
            d_, lo_, hi_ = bootstrap_ci(an.Js("SC_CENTRAL", v, seeds64) - J0)
            cc = cons(z_rs, v, seeds64, False)
            cc["K1s"], cc["K1s_access"] = k1s_of(z_rs, v, stress_sc)
            need = [k for k in ret64 if cons64[z_rs][k]]
            ok_c = all(cc[k] for k in need)
            if not lo_ > 0.0 and ok_c:
                adm.append(rm)
            rr_c = [an.r("SC_CENTRAL", v, s) for s in seeds64]
            rr_nb = [an.r("SC_NO_BACKSTOP", v, s) for s in sA_nb]
            rs_lines.append(f"Rm {rm:g}: J - J(z_0) {fmt(d_)} CI [{fmt(lo_)}, {fmt(hi_)}]; constraints z meets {need} -> "
                            f"{'all met' if ok_c else 'NOT all met ' + str([k for k in need if not cc[k]])}; "
                            f"{'admissible' if rm in adm else 'not admissible'}; SC_CENTRAL T_launch median "
                            f"{np.median([x['t_launch'] for x in rr_c]):.0f}, share at cap {np.mean([x['t_launch'] == 60 for x in rr_c]):.3f}; "
                            f"K1 {fmt(cc['K1_access'], 3)}; SC_NO_BACKSTOP min pr_t after launch median "
                            f"{fmt(float(np.median([x['pr_min_launch'] for x in rr_nb])) if rr_nb else math.nan)}, rationed IP share "
                            f"{fmt(float(np.median([x['rationed_ip_share'] for x in rr_nb])) if rr_nb else math.nan)}, G_t "
                            f"{fmt(float(np.median([x['g_backstop_phm'] for x in rr_c])), 3)} USD/hh-month")
        jnb = {rm: float(np.median(an.Js("SC_NO_BACKSTOP", rs_var(rm), sA_nb, ref_sc="SC_CENTRAL"))) for rm in [0.0] + adm}
        R_rec = min(jnb, key=lambda rm: (jnb[rm], rm))
        verdict_rs = ""
        if z_rs == x_rec and R_rec > 0.0:
            _, lo_r, hi_r = bootstrap_ci(an.Js("SC_CENTRAL", rs_var(R_rec), seeds64) - J64[SQ])
            verdict_rs = verdict_of(lo_r, hi_r)
            decision = rs_var(R_rec) if verdict_rs == "IMPROVEMENT" else SQ
            improvement = verdict_rs == "IMPROVEMENT"
        # CH12 (SC_NO_BACKSTOP, seeds 101..116 calibrated from SC_CENTRAL)
        fa_z = {s: (shrev(an.r("SC_CENTRAL", z_rs, s), tau_star[z_rs]) / an.r("SC_CENTRAL", z_rs, s)["fund_out"]
                    if an.r("SC_CENTRAL", z_rs, s)["fund_out"] > 1e-9 else math.inf) for s in sA_nb}
        half = len(sA_nb) // 2
        by_fa = sorted(sA_nb, key=lambda s: (fa_z[s], s))
        low_h, high_h = by_fa[:half], by_fa[len(by_fa) - half:]
        acc0 = {s: an.r("SC_NO_BACKSTOP", rs_var(0.0), s)["acc36"] for s in sA_nb}
        fals = []
        per_rm = []
        for rm in (3.0, 6.0, 12.0):
            rr = {s: an.r("SC_NO_BACKSTOP", rs_var(rm), s) for s in sA_nb}
            ge = sum(1 for s in sA_nb if rr[s]["acc36"] >= acc0[s])
            if sA_nb and ge >= 0.5 * len(sA_nb):
                fals.append(f"Rm {rm:g}: acc36 >= z_0's in {ge}/{len(sA_nb)} seeds")
            per_rm.append(f"Rm {rm:g}: FT by seed {[rr[s]['FT'] for s in sA_nb]}, share at cap "
                          f"{np.mean([rr[s]['t_launch'] == 60 for s in sA_nb]):.3f}, acc36 median {fmt(float(np.nanmedian([rr[s]['acc36'] for s in sA_nb])))}"
                          f" (z_0 {fmt(float(np.nanmedian(list(acc0.values()))))}), min pr_t after launch median "
                          f"{fmt(float(np.median([rr[s]['pr_min_launch'] for s in sA_nb])))}, rationed IP share "
                          f"{fmt(float(np.median([rr[s]['rationed_ip_share'] for s in sA_nb])))}, median J_ref - J_ref(z_0) "
                          f"{fmt(float(np.median(an.Js('SC_NO_BACKSTOP', rs_var(rm), sA_nb, ref_sc='SC_CENTRAL') - an.Js('SC_NO_BACKSTOP', rs_var(0.0), sA_nb, ref_sc='SC_CENTRAL'))))}")
        ft6 = {s: an.r("SC_NO_BACKSTOP", rs_var(6.0), s)["FT"] for s in sA_nb}
        ft_lo = float(np.median([ft6[s] for s in low_h])) if low_h else math.nan
        ft_hi = float(np.median([ft6[s] for s in high_h])) if high_h else math.nan
        if low_h and ft_lo <= ft_hi:
            fals.append(f"median FT (Rm 6) of the low-FA half {ft_lo:.1f} <= high-FA half {ft_hi:.1f}")
        ch12_txt = (f"z = {pid_of(ex(z_rs))} ({'x_rec' if z_rs == x_rec else 'first R+ member of the final ranking'}); Ohat "
                    f"{ohat_z:.1f} USD/month{' (UNTRUSTED: all 16 seeds)' if ohat_untrusted else ''}; FA of z per seed "
                    f"{[round(fa_z[s], 3) for s in sA_nb]}; low-FA half {low_h}, high-FA half {high_h}; " + "; ".join(per_rm)
                    + f" -> {'falsified in-sim (' + '; '.join(fals) + ')' if fals else 'supported in-sim'}")
        pr0 = float(np.median([an.r("SC_NO_BACKSTOP", rs_var(0.0), s)["pr_min_launch"] for s in sA_nb])) if sA_nb else math.nan
        prr = float(np.median([an.r("SC_NO_BACKSTOP", rs_var(R_rec), s)["pr_min_launch"] for s in sA_nb])) if sA_nb else math.nan
        _, lo_rr, _ = bootstrap_ci(an.Js("SC_CENTRAL", rs_var(R_rec), seeds64) - J0)
        claim44 = (not fals and not lo_rr > 0.0 and prr >= pr0,
                   (f"CH12 {'not falsified' if not fals else 'falsified'}; R_rec = {R_rec:g}; CI lower bound of J(z_R_rec) - J(z_0) "
                    f"{fmt(lo_rr)}; SC_NO_BACKSTOP median min pr_t after launch {fmt(prr)} vs z_0 {fmt(pr0)}"))
        anomalies.append(inv + f"[LEADER reserve step (8)] z = {pid_of(ex(z_rs))}; access-stress scenario {stress_sc}; "
                         + "; ".join(rs_lines) + f"; admissible {adm or 'none'}; median J_ref in SC_NO_BACKSTOP {jnb}; R_rec = {R_rec:g}"
                         + (f"; recomputed verdict for (x_rec, Rm = {R_rec:g}) against SQ: {verdict_rs} (Rm = 0 verdict {verdict}); "
                            f"decision {pid_of(decision)}" if verdict_rs else
                            ("; z != x_rec: evidence for CH12 only, decision unchanged" if z_rs != x_rec else "; R_rec = 0: decision unchanged"))
                         + ".")
    else:
        anomalies.append(inv + "[LEADER reserve step (8)] NOT EXERCISED: R+ is empty (n_RS = 0).")
    anomalies.append(f"[CH12] {ch12_txt}.")
    claim("CLAIM-44 launch reserve", claim44[0], claim44[1] + ".")

    # ---- (9) constraint shadow costs [D38]
    def shadow_costs(cands: list[Combo], cc_: dict[Combo, dict[str, Any]], ret_: list[str], mJ: dict[Combo, float],
                     Jv: dict[Combo, np.ndarray]) -> list[str]:
        out_: list[str] = []
        feas_ = [c for c in cands if feasible(cc_[c], ret_)]
        if not feas_:
            return ["no feasible member: shadow costs undefined"]
        xs_ = min(feas_, key=lambda c: (mJ[c], lexkey(c)))
        for k in ret_:
            r2 = [r for r in ret_ if r != k]
            f2 = [c for c in cands if feasible(cc_[c], r2)]
            xm = min(f2, key=lambda c: (mJ[c], lexkey(c)))
            _, lo_, hi_ = bootstrap_ci(Jv[xm] - Jv[xs_])
            out_.append(f"{k}: x*_-c {pid_of(xm)}, cost {mJ[xs_] - mJ[xm]:.4f}, CI of J(x*_-c) - J(x*) [{fmt(lo_)}, {fmt(hi_)}], "
                        f"{'BINDING' if xm != xs_ else 'not binding'}")
        return out_

    JA = {c: an.Js("SC_CENTRAL", c, seedsA) for c in G_COMBOS}
    anomalies.append(inv + "[LEADER step (9) shadow costs] final (R, 64 seeds): "
                     + "; ".join(shadow_costs(R, cons64, ret64, medJ64, J64)) + " | Tier A (G, 16 seeds): "
                     + "; ".join(shadow_costs(G_COMBOS, consA, retA, medJA, JA)) + ".")

    # ---- CLAIM-37 base-rate cut access curve [D26]
    cut_sc = ("SC_CENTRAL", "SC_MCD_CUT", "SC_MCD_CUT20")
    cal_cut = {sc: (an.calibrated("SC_CENTRAL", SEEDS_A)[0] if sc == "SC_CENTRAL" else calsc[sc]) for sc in cut_sc}
    curve = {lab: [an.med(sc, c, cal_cut[sc], "access") for sc in cut_sc] for lab, c in (("x_rec", xr), ("SQ", SQ))}
    auth_curve = {lab: [an.med(sc, c, cal_cut[sc], "access_auth") for sc in cut_sc] for lab, c in (("x_rec", xr), ("SQ", SQ))}
    mono = all(curve[k][i + 1] <= curve[k][i] for k in curve for i in range(2))
    zr = np.sum([an.r("SC_MCD_CUT20", xr, s)["acc_z_req"] for s in cal_cut["SC_MCD_CUT20"]], axis=0)
    za = np.sum([an.r("SC_MCD_CUT20", xr, s)["acc_z_acc"] for s in cal_cut["SC_MCD_CUT20"]], axis=0)
    zsh = [round(float(a_ / r_), 3) if r_ > 0 else None for a_, r_ in zip(za, zr)]
    low80 = [an.r("SC_MCD_CUT20", xr, s)["sig_acc"] for s in cal_cut["SC_MCD_CUT20"] if an.r("SC_MCD_CUT20", xr, s)["access"] < 0.80]
    claim("CLAIM-37 base-rate cut access curve", mono and curve["x_rec"][2] >= 0.80,
          f"median K1 metric at M_rcut 1 / 0.9 / 0.8: x_rec {[fmt(v) for v in curve['x_rec']]}, SQ {[fmt(v) for v in curve['SQ']]} "
          f"({'non-increasing' if mono else 'RISES with the cut'}); access_auth x_rec {[fmt(v) for v in auth_curve['x_rec']]}, SQ "
          f"{[fmt(v) for v in auth_curve['SQ']]}; x_rec agency acceptance share by z_h decile (SC_MCD_CUT20) {zsh}; median sig_acc of "
          f"seeds below 0.80 {fmt(float(np.median(low80))) if low80 else 'n/a (none)'}.")
    # ---- CLAIM-38 and CH11 [D27, D28]
    cal_both = [s for s in an.calibrated("SC_CENTRAL", SEEDS_A)[0] if s in calsc["SC_AUTH_CUT"]] or list(SEEDS_A)
    c38, bad38, jr_share = [], [], []
    for c in R:
        a_au, a_ce = an.med("SC_AUTH_CUT", ex(c), cal_both, "access"), an.med("SC_CENTRAL", ex(c), cal_both, "access")
        jau = an.Js("SC_AUTH_CUT", ex(c), cal_both, ref_sc="SC_CENTRAL")
        jce = an.Js("SC_CENTRAL", ex(c), cal_both)
        okj, kj, nj = most(list(jau >= jce))
        jr_share.append(okj)
        if a_au > a_ce + 0.005:
            bad38.append(pid_of(ex(c)))
        c38.append(f"{pid_of(ex(c))}: K1 {fmt(a_ce, 3)} -> {fmt(a_au, 3)}, access_auth {fmt(an.med('SC_CENTRAL', ex(c), cal_both, 'access_auth'), 3)}"
                   f" -> {fmt(an.med('SC_AUTH_CUT', ex(c), cal_both, 'access_auth'), 3)}, drift {fmt(an.med('SC_AUTH_CUT', ex(c), cal_both, 'auth_drift'), 3)}, "
                   f"J_ref >= J in {kj}/{nj}")
    ch11 = []
    for lab, c in (("x_rec", xr), ("SQ", SQ)):
        dd: dict[str, list[float]] = {"s59_auth": [], "s59_tot": [], "s59_ae": []}
        for s in SEEDS_A:
            a_, b_ = an.r("SC_AUTH_CUT", c, s), an.r("SC_CENTRAL", c, s)
            if b_["s59_mm"] == 0:
                continue
            for k in dd:
                if b_[k] and not math.isnan(b_[k]) and b_[k] != 0.0:
                    dd[k].append((a_[k] - b_[k]) / b_[k])
        md = {k: (float(np.median(v)) if v else math.nan) for k, v in dd.items()}
        ver = ("falsified in-sim" if (md["s59_tot"] > -0.05 or md["s59_ae"] <= 0.0) else "supported in-sim") \
            if not (math.isnan(md["s59_tot"]) or math.isnan(md["s59_ae"])) else "not testable (empty S59)"
        dacc = an.med("SC_AUTH_CUT", c, SEEDS_A, "access_auth") - an.med("SC_CENTRAL", c, SEEDS_A, "access_auth")
        dk1 = an.med("SC_AUTH_CUT", c, SEEDS_A, "access") - an.med("SC_CENTRAL", c, SEEDS_A, "access")
        djr = float(np.median(an.Js("SC_AUTH_CUT", c, SEEDS_A, ref_sc="SC_CENTRAL") - an.Js("SC_CENTRAL", c, SEEDS_A)))
        ch11.append(f"{lab} {pid_of(c)}: median d_auth {fmt(md['s59_auth'])}, d_tot {fmt(md['s59_tot'])}, d_ae {fmt(md['s59_ae'])} -> {ver}; "
                    f"change in access_auth {fmt(dacc)}, in the K1 metric {fmt(dk1)}, in J_ref {fmt(djr)}")
    anomalies.append("[CH11] paired SC_AUTH_CUT vs SC_CENTRAL, seeds 101..116, fixed set S59: " + "; ".join(ch11) + ".")
    claim("CLAIM-38 no Goodhart on authorization", not bad38,
          f"members whose K1 metric rises by more than 0.005 under SC_AUTH_CUT: {bad38 or 'none'}; J_ref(AUTH_CUT) >= J(CENTRAL) in most "
          f"seeds for {sum(jr_share)}/{len(R)} members; per member: " + "; ".join(c38) + ".")
    # ---- CLAIM-39 vendor debarment by b_up tercile [D22, D41]
    v_pos = [c for c in G_COMBOS if c[0] > 0.0]
    terc = [(0.02, 0.08), (0.08, 0.14), (0.14, 0.2000001)]
    trows, dr_t = [], []
    for lo_b, hi_b in terc:
        rr = [an.r("SC_CENTRAL", c, s) for c in v_pos for s in SEEDS_A if lo_b <= an.r("SC_CENTRAL", c, s)["b_up"] < hi_b]
        dr = float(np.mean([x["debar_month"] >= 0 for x in rr])) if rr else math.nan
        dr_t.append(dr)
        firsts = [x["d22_first"] for x in rr if x["d22_first"] is not None]
        fsh = (np.bincount([f["fr"] for f in firsts], minlength=4) / len(firsts)).round(3).tolist() if firsts else []
        logs = [e for x in rr for e in x["d22_log"]]
        gm = [float(np.median([e[k][a] for e in logs])) for k in ("gain", "pdet", "claw") for a in range(4)] if logs else []
        trows.append(f"b_up [{lo_b}, {min(hi_b, 0.2):g}): {len(rr)} runs, debarment rate {fmt(dr, 3)}, fr shares at first post-launch "
                     f"decision {fsh}, median Gain/Pdet/Claw by arm {[round(v, 3) for v in gm]}, median Dloss "
                     f"{fmt(float(np.median([e['dloss'] for e in logs])) if logs else math.nan, 1)}")
    thr = [an.r("SC_CENTRAL", c, s)["b_up"] for c in v_pos for s in SEEDS_A
           if (an.r("SC_CENTRAL", c, s)["d22_first"] or {}).get("fr", -1) == 0]
    l0, l1 = [], []
    for c in v_pos:
        if c[5] >= 1.0:
            c0 = with_vs(c, (c[0], 0.0, c[6], c[7]))
            if c0 in G_COMBOS:
                l1.append(float(np.mean([an.r("SC_CENTRAL", c, s)["debar_month"] >= 0 for s in SEEDS_A])))
                l0.append(float(np.mean([an.r("SC_CENTRAL", c0, s)["debar_month"] >= 0 for s in SEEDS_A])))
    ok_l = (float(np.median(l1)) <= float(np.median(l0))) if l1 else True
    ok_b = (not any(math.isnan(x) for x in (dr_t[0], dr_t[2]))) and dr_t[0] >= dr_t[2]
    claim("CLAIM-39 vendor debarment is belief-driven, not an artefact", (ok_b and ok_l) if v_pos else None,
          f"{len(v_pos)} V > 0 combos of G x 16 Tier A seeds: " + "; ".join(trows) + f"; realized b_up threshold (lowest b_up with fr = 0 "
          f"at the first post-launch decision) {fmt(min(thr)) if thr else 'n/a'}; median debarment rate L >= 1 "
          f"{fmt(float(np.median(l1)) if l1 else math.nan, 3)} vs L = 0 {fmt(float(np.median(l0)) if l0 else math.nan, 3)} "
          f"({len(l1)} matched combos); |R_V+| = {len(R_Vp)}. V > 0 viability is conditional on the unanchored belief b_up (A107).")
    # ---- CLAIM-40 credit scope [D24]
    pairs40 = [(c, with_lab(c, sco=1.0)) for c in A1_COMBOS if c[4] > 0.0 and c[9] == 0.0 and with_lab(c, sco=1.0) in A1_COMBOS]
    o2ok, accok, dd40 = [], [], []
    for c0, c1 in pairs40:
        m0, m1 = (lambda k, c_=c0: an.med("SC_CENTRAL", c_, seedsA, k)), (lambda k, c_=c1: an.med("SC_CENTRAL", c_, seedsA, k))
        o2ok.append(m1("O2") <= m0("O2"))
        accok.append(m1("access") >= m0("access") - 0.01)
        dd40.append((m1("O1") - m0("O1"), m1("O2") - m0("O2"), medJA[c1] - medJA[c0], m1("fip_phm") - m0("fip_phm")))
    sh_o2 = float(np.mean(o2ok)) if o2ok else math.nan
    sh_acc = float(np.mean(accok)) if accok else math.nan
    md40 = np.median(np.array(dd40), axis=0).round(4).tolist() if dd40 else []
    claim("CLAIM-40 credit scope", bool(pairs40) and sh_o2 >= 0.75 and sh_acc >= 0.75,
          f"{len(pairs40)} (sco 0, sco 1) pairs in A1 with c_f > 0: sco = 1 has median O2 <= sco = 0 in {fmt(sh_o2, 3)} of pairs and "
          f"median K1 metric >= sco 0 - 0.01 in {fmt(sh_acc, 3)}; median per-pair difference (sco1 - sco0) of O1, O2, J, family-IP hours "
          f"per hh-month: {md40}.")
    # ---- CLAIM-41 billing inflation [D32]
    if R_cfP:
        c41, ok41 = [], True
        for c in R_cfP:
            net = an.med("SC_BILL_INFLATE", ex(c), calsc["SC_BILL_INFLATE"], "ic_net_phm")
            dj = jref_med("SC_BILL_INFLATE", c) - jref_med("SC_CENTRAL", c)
            ok41 = ok41 and net <= 0.5 and dj <= 0.01
            c41.append(f"{pid_of(ex(c))}: net inflated credit {fmt(net)} USD/hh-month, J_ref change {fmt(dj)}, detections "
                       f"{an.med('SC_BILL_INFLATE', ex(c), calsc['SC_BILL_INFLATE'], 'infl_det'):.1f}")
        cen41 = [f"{pid_of(ex(c))}: bi shares {np.round(np.median([an.r('SC_CENTRAL', ex(c), s)['bi_share'] for s in s64], axis=0), 3).tolist()}, "
                 f"phantom hours {fmt(an.med('SC_CENTRAL', ex(c), s64, 'ph_phm'))}/hh-month, IC {fmt(an.med('SC_CENTRAL', ex(c), s64, 'ic_phm'))}, "
                 f"InflCB {fmt(an.med('SC_CENTRAL', ex(c), s64, 'inflcb_phm'))}, detections {an.med('SC_CENTRAL', ex(c), s64, 'infl_det'):.1f}"
                 for c in R_cfP]
        claim("CLAIM-41 billing inflation contained", ok41, "SC_BILL_INFLATE: " + "; ".join(c41) + " | SC_CENTRAL: " + "; ".join(cen41) + ".")
    else:
        claim("CLAIM-41 billing inflation contained", None, "R_cfP is empty: not exercised.")
    # ---- CLAIM-42 collusion [D31]
    if R_cfp:
        y42 = x_rec if x_rec[4] > 0.0 else next(c for c in fs64["order"] if c[4] > 0.0)
        rk42, n42, _ = scen_rank("SC_COLLUSION", y42)
        dj42 = jref_med("SC_COLLUSION", y42) - jref_med("SC_CENTRAL", y42)
        cs_ = calsc["SC_COLLUSION"]
        claim("CLAIM-42 collusion robustness", 0 < rk42 <= math.ceil(0.25 * n42) and dj42 <= 0.02,
              f"{'x_rec' if y42 == x_rec else 'best R_cf+ member'} {pid_of(ex(y42))}: rank {rk42}/{n42} by median J_ref, J_ref change "
              f"{fmt(dj42)}; zone-joint pad/wh/bi shares {np.round(np.median([an.r('SC_COLLUSION', ex(y42), s)['pad_share'] for s in cs_], axis=0), 3).tolist()}/"
              f"{np.round(np.median([an.r('SC_COLLUSION', ex(y42), s)['wh_share'] for s in cs_], axis=0), 3).tolist()}/"
              f"{np.round(np.median([an.r('SC_COLLUSION', ex(y42), s)['bi_share'] for s in cs_], axis=0), 3).tolist()}; agency price median "
              f"{fmt(an.med('SC_COLLUSION', ex(y42), cs_, 'price_med'), 2)} vs SC_CENTRAL {fmt(an.med('SC_CENTRAL', ex(y42), SEEDS_A, 'price_med'), 2)}.")
    else:
        claim("CLAIM-42 collusion robustness", None, "R_cf+ is empty: not exercised.")
    # ---- CLAIM-43 strategic planning [D34]
    cp = calsc["SC_PLANNING"]
    a43 = an.med("SC_PLANNING", xr, cp, "access")
    d43 = an.med("SC_PLANNING", xr, cp, "O2") - an.med("SC_CENTRAL", xr, cp, "O2")
    claim("CLAIM-43 strategic planning", a43 >= 0.90 and d43 <= 10.0 and robust("SC_PLANNING"),
          f"x_rec median K1 metric {fmt(a43)}, O2 change {fmt(d43, 2)} USD/hh-month, rank {ranks['SC_PLANNING'][0]}/{ranks['SC_PLANNING'][1]}; "
          + "; ".join(f"{lab}: extra gifts (g2 / widened band) {an.med('SC_PLANNING', c, cp, 'planning_g2'):.0f} / "
                      f"{an.med('SC_PLANNING', c, cp, 'planning_band'):.0f}, gifts {an.med('SC_PLANNING', c, cp, 'gifts'):.0f} vs "
                      f"{an.med('SC_CENTRAL', c, cp, 'gifts'):.0f}, look-back months {fmt(an.med('SC_PLANNING', c, cp, 'pen_months_mean'), 2)}, "
                      f"MedRec {fmt(an.med('SC_PLANNING', c, cp, 'medrec_phm'), 3)}" for lab, c in (("x_rec", xr), ("SQ", SQ)))
          + f"; SQ SC_PLANNING runs bitwise equal to SC_CENTRAL in {plan_same}/16 seeds.")
    # ---- D41 diagnostics
    d41 = []
    for lab, c in (("x_rec", xr), ("SQ", SQ)):
        d41.append(f"{lab}: O2 {fmt(an.med('SC_CENTRAL', c, s64, 'O2'), 2)}, O2_chat {fmt(an.med('SC_CENTRAL', c, s64, 'O2_chat'), 2)}, "
                   f"O2_noext {fmt(an.med('SC_CENTRAL', c, s64, 'O2_noext'), 2)}, O4 {fmt(an.med('SC_CENTRAL', c, s64, 'O4'), 3)}, O4_unw "
                   f"{fmt(an.med('SC_CENTRAL', c, s64, 'O4_unw'), 3)}, ExtPub {fmt(an.med('SC_CENTRAL', c, s64, 'extpub_phm'), 3)} and ext_NA "
                   f"{fmt(an.med('SC_CENTRAL', c, s64, 'ext_na_phm'), 3)} USD/hh-month, J without ExtPub "
                   f"{fmt(float(np.median(an.Js('SC_CENTRAL', c, s64, o2key='O2_noext'))))}, cf fallbacks (class-month empty / class "
                   f"empty) {an.med('SC_CENTRAL', c, s64, 'cf_fb_pool'):.0f} / {an.med('SC_CENTRAL', c, s64, 'cf_fb_chat'):.0f}, "
                   f"conversion share t=24 / t=143 {fmt(an.med('SC_CENTRAL', c, s64, 'conv_share_24'), 3)} / "
                   f"{fmt(an.med('SC_CENTRAL', c, s64, 'conv_share_143'), 3)}, authorization drift {fmt(an.med('SC_CENTRAL', c, s64, 'auth_drift'), 3)}, "
                   f"access_auth {fmt(an.med('SC_CENTRAL', c, s64, 'access_auth'), 3)}, access_ex_fip_auth "
                   f"{fmt(an.med('SC_CENTRAL', c, s64, 'access_ex_fip_auth'), 3)}")
    cfl = [s["cf_min"] for s in all_runs if not math.isnan(s["cf_min"])]
    d41.append(f"cf_h,t over all runs: min {fmt(min(cfl), 4) if cfl else 'n/a'}, median of run medians "
               f"{fmt(float(np.nanmedian([s['cf_med'] for s in all_runs])), 3)}, max "
               f"{fmt(max(s['cf_max'] for s in all_runs if not math.isnan(s['cf_max'])), 3) if cfl else 'n/a'}")
    d41.append("shadow FA (p10, p25, median) at tau* per R member: " + "; ".join(
        f"{pid_of(c)} {tuple(round(v, 3) if math.isfinite(v) else 'inf' for v in shadow_q[c])}" for c in R))
    anomalies.append("[D41 DIAGNOSTICS] " + " | ".join(d41) + ".")
    anomalies.extend(IMPL_NOTES)

    # =================================================================== Pareto frontier [C02]
    objs = ["O1", "O2", "O3", "O4"]
    obj_names = [o["name"] for o in _SPEC["planner_objectives"]]
    pts = np.array([[an.med("SC_CENTRAL", ex(c), seeds64, o) for o in objs] for c in feasR])
    front = [feasR[i] for i in pareto_idx(pts)]
    front.sort(key=lambda c: (c != x_rec, c != x_star, medJ64[c], c))
    # Tier A frontier (16 seeds) over G, reported in anomalies
    feasA = [c for c in G_COMBOS if feasible(consA[c], retA)]
    ptsA = np.array([[an.med("SC_CENTRAL", c, seedsA, o) for o in objs] for c in feasA]) if feasA else np.zeros((0, 4))
    frontA = [feasA[i] for i in pareto_idx(ptsA)] if feasA else []
    anomalies.append(f"[PARETO Tier A] {len(frontA)} non-dominated feasible combos of G at 16 seeds (tau = 0 runs): "
                     + ", ".join(pid_of(c) for c in sorted(frontA, key=lambda c: medJA[c])[:40]) + ".")
    sq_med = {o: an.med("SC_CENTRAL", SQ, seeds64, o) for o in objs}
    anomalies.append(f"[PARETO reference SQ] medians on the common seed set: O1 {sq_med['O1']:.4f}, O2 {sq_med['O2']:.2f}, O3 "
                     f"{sq_med['O3']:.4f}, O4 {sq_med['O4']:.3f}; J 0.8000.")
    corner = sorted({lab for lab, c in (("x*", x_star), ("x_rec", x_rec)) if c[2] == 35.0}
                    | {f"frontier {pid_of(ex(c))}" for c in front if c[2] == 35.0})
    flags = ([] if invariants_passed else ["[INVALID-INVARIANTS]"]) + (["[K4-SOLE-DRIVER]"] if k4_sole else []) \
        + (["[CORNER-F35]"] if corner else [])
    anomalies.append(inv + f"[LEADER verdict] x_rec {pid_of(xr)}; verdict {verdict}; decision {pid_of(decision)}; flags "
                     f"{' '.join(flags) or 'none'}" + (f" ([CORNER-F35]: F = 35 at {', '.join(corner)}; the lever box is not widened)"
                                                     if corner else "") + ".")
    anomalies.append(f"[PARETO] frontier = {len(front)} non-dominated feasible members of R over the medians of O1..O4 on one common "
                     f"seed set ({len(seeds64)} seeds of 101..164 calibrated in SC_CENTRAL); x_rec {'is' if x_rec in front else 'is not'} "
                     f"on it, x* {'is' if x_star in front else 'is not'}.")

    def policy(c: Combo) -> PolicyCandidate:
        xc = ex(c)
        met: dict[str, float] = {}
        p90: dict[str, float] = {}
        for o, nm in zip(objs, obj_names):
            v = an.vals("SC_CENTRAL", xc, seeds64, o)
            met[nm] = float(np.median(v))
            p90[nm] = float(np.percentile(v, 90))
        jj = J64[c]
        met["J"] = float(np.median(jj))
        p90["J"] = float(np.percentile(jj, 90))
        met["J_ref"] = met["J"]
        met["J_w"] = float(Jw[c])
        cc = cons64[c]
        for k in KF:
            met[k + "_pass"] = 1.0 if cc[k] else 0.0
        met["K1_median_access"] = safe_num(cc["K1_access"])
        met["K1_p23_ci_lower"] = safe_num(cc["K1_p23_lo"])
        met["K2_ci_lower_O4_diff"] = safe_num(cc["K2_lo"])
        met["K3_median_FA"] = safe_num(cc["K3_FA"])
        met["K4_median_O1_ratio"] = safe_num(cc["K4_ratio"])
        met["K5_ci_lower_death_diff"] = safe_num(cc["K5_lo"])
        met["K6_median_PT"] = safe_num(cc["K6_PT"])
        met["K7_median_TU12"] = safe_num(cc["K7_TU12"])
        met["K4_seed_share_O1_alive"] = safe_num(cc["K4_share"])
        met["K4_seed_share_O1"] = safe_num(cc["K4_share_O1"])
        met["K4_median_O1_ratio_O1"] = safe_num(cc["K4_ratio_O1"])
        met["invalid_invariants"] = 0.0 if invariants_passed else 1.0
        met["K1s_median_access"] = safe_num(cc["K1s_access"])
        met["tau_star"] = float(tau_star[c])
        met["shadow_FA"] = safe_num(shadow_fa[c])
        met["is_x_rec"] = 1.0 if c == x_rec else 0.0
        met["is_x_star"] = 1.0 if c == x_star else 0.0
        for key in DIAG_KEYS:
            met[key] = safe_num(an.med("SC_CENTRAL", xc, seeds64, key))
        met["ch1_funding_adequacy_FA"] = safe_num(float(np.median(an.vals("SC_CENTRAL", xc, seeds64, "FA"))))
        met["kappa_G_star"] = float(np.median([an.cal_status("SC_CENTRAL", s)["kappa_star"] for s in seeds64]))
        met["debarment_rate"] = float(np.mean([an.r("SC_CENTRAL", xc, s)["debar_month"] >= 0 for s in seeds64]))
        met["vendor_exit_rate"] = float(np.mean([an.r("SC_CENTRAL", xc, s)["exit_month"] >= 0 for s in seeds64]))
        cc2 = ch2("SC_CENTRAL", xc)
        met["ch2_paid_hours_change"] = safe_num(cc2[0])
        met["ch2_ae_ratio"] = safe_num(cc2[1])
        met["n_seeds"] = float(len(seeds64))
        return PolicyCandidate(policy_id=f"SC_CENTRAL_{pid_of(xc)}", levers=dict(zip(LEVER_KEYS, [float(xc[i]) for i in LEVER_IDX])),
                               metrics=met, metrics_p90=p90, scenario="SC_CENTRAL")

    frontier = [policy(c) for c in front]
    anomalies.append(f"[RUNS] executed {sw.n_runs} runs; formula 1684 + 176|LA2| + 336|R| + 48|R+| + 48|R_I1| + 16(|R_V+| + |R_cf+| + "
                     f"|R_cfP| + |R500| + |G_nc|) + 112 n_RS = {n_formula} ({sizes_txt}; Tier V's 4 runs included) -> "
                     f"{'match' if sw.n_runs - n_repl == n_formula else 'MISMATCH'}"
                     f"{f'; plus {n_repl} replacement runs outside the formula' if n_repl else ''}; by tier "
                     f"{dict(sorted(sw.by_tier.items()))}; benchmark {per_run:.3f} s wall per run; elapsed {elapsed:.0f} s on {workers} "
                     f"worker processes (limit 7200 s).")
    conv = float(np.median([s["conv_step"] for s in all_runs if s["raas"]]))
    result = SimResultsContract(
        run_id=ITER, invariants_passed=invariants_passed, convergence_step_median=conv, pareto_frontier=frontier,
        anomalies=anomalies, spec_sha256=sha256_file(SPEC_PATH), seeds_run=SEEDS_ALL, n_runs=sw.n_runs,
        code_ref=f"pipelines/sim/sim_iter_005.py@{git_ref()}",
    )
    out_path.write_text(json.dumps(result.model_dump(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def run_benchmark(workers: int) -> None:
    sw = Sweep(workers)
    t0 = time.time()
    sw.run(make_tasks("A1", "SC_CENTRAL", SEEDS_A, [SQ, BENCH_COMBO], chunk=2), keep=False)
    sw.close()
    dt = time.time() - t0
    per = dt / sw.n_runs
    print(f"benchmark: {sw.n_runs} runs in {dt:.1f}s on {workers} workers -> {per:.3f}s wall per run; "
          f"bound {RUN_BOUND} runs x 1.15 -> projected {per * RUN_BOUND * 1.15 / 60:.1f} min (limit 105) [D39]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    if a.benchmark:
        run_benchmark(a.workers)
        return
    res = run_full(a.workers)
    if res is None:
        sys.exit(2)
    print(f"wrote {OUTPUT_PATH} with {len(res.pareto_frontier)} frontier policies; invariants_passed={res.invariants_passed}")


if __name__ == "__main__":
    main()
