"""Deterministic Mesa/NumPy Stackelberg ABM simulation for iter_003 (Agent 3).

Started from a copy of pipelines/sim/sim_iter_002.py (kept unchanged) and extended to implement
runs/iter_003/02_mechanism_spec.yaml (changes C01-C25 of its change log). Main changes against iter_002:
- seven levers; the executed set G of 216 combos (24 labour configurations x 9 voucher configurations); the earmark tau
  is sized per combo from shadow revenue of tau = 0 runs (C01, C03);
- aide supply sns (A79), monthly separations with a new-hire multiplier and pay-sensitive retention, Poisson entry
  that responds to the relative formal wage; person ids are never reused (C08, C09);
- quarterly Medicaid index with 3-month lagged g, median of agency-REPORTED overhead and a 5% annual growth cap;
  agency padding and capacity-withholding bandits, cost-report audits with a 2x clawback, truthful shadow index (C06, C24);
- voucher: persistent ghost set, claims held until L verified-active months, verification checks, price-reference cap,
  rebate audits, clawback of 2 x audited fraud rate x all payments ever made, debarment; vendor add-on and
  screening arms (C10-C12, C25);
- gray price ceiling 55.632; new scenarios SC_IDX_SUSPEND, SC_IDX_SUSPEND_CUT, SC_PAD30, SC_SUPPLY_09, SC_CHURN_HIGH,
  SC_GRAY_PLATFORM, SC_CAP_GAMING; SC_AVOID from t = 12; SC_COLLUSION on the shortlist (C07, C13, C14, C16, C17);
- cohort accounting with post-death months counted as unmet / catastrophic / costing their imputed outlay, fixed O4
  denominator; K1 = Medicaid access with waitlist leavers + no private crowd-out; K1s, K3 band, K5, K6; parsimonious
  recommendation x_rec from the indistinguishable set; common-seed Pareto frontier (C02, C04, C05, C15, C19).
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
from scipy.stats import beta as beta_dist, norm, poisson, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[4]
DOMAIN_ROOT = REPO_ROOT / "domains" / "elder_care_raas"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.c3_sim_results import PolicyCandidate, SimResultsContract  # noqa: E402

ITER = "iter_003"
SPEC_PATH = DOMAIN_ROOT / "runs" / ITER / "02_mechanism_spec.yaml"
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
]
assert set(LEVER_KEYS) == set(_SPEC["lever_grid"])
TAU_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[1]]]
assert len(TAU_GRID) == 32 and TAU_GRID[0] == 0.0
TG_NZ = TAU_GRID[1:]
assert all(TG_NZ[i + 1] / TG_NZ[i] <= 1.5 + 1e-12 for i in range(len(TG_NZ) - 1))
F_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[2]]]
I_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[3]]]
CF_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[4]]]
# Voucher set VS = {(V, L, cap)} (spec section 0) [C01].
VS: list[tuple[float, float, float]] = [(0.0, 0.0, 2.0), (250.0, 0.0, 2.0), (250.0, 1.0, 1.0)] + [
    (500.0, float(L), float(cap)) for L in (0, 1, 2) for cap in (1.0, 2.0)
]
assert len(VS) == 9
# A combo is (V, tau, F, I_idx, c_f, L, cap, nocap); nocap = 1 only for the Tier G comparator nc(y) (never selectable).
Combo = tuple[float, float, float, float, float, float, float, float]
G_COMBOS: list[Combo] = [
    (v, 0.0, f, i, cf, L, cap, 0.0) for (v, L, cap) in VS for f in F_GRID for i in I_GRID for cf in CF_GRID
]
assert len(G_COMBOS) == 216
SQ: Combo = (0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 2.0, 0.0)
assert SQ in G_COMBOS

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

TIER_C_R = [
    "SC_COLLUSION", "SC_VENDOR", "SC_CH2", "SC_CH3", "SC_GRAY_HIGH", "SC_GRAY_SHOCK", "SC_ASSET", "SC_AVOID",
    "SC_PANDEMIC", "SC_VENDOR_COST", "SC_MCD_CUT", "SC_OUTSIDE", "SC_SUPPLY_09", "SC_CHURN_HIGH", "SC_GRAY_PLATFORM",
]
TIER_C_I1 = ["SC_IDX_SUSPEND", "SC_IDX_SUSPEND_CUT", "SC_PAD30"]
REUSE_I0 = {"SC_IDX_SUSPEND": "SC_CENTRAL", "SC_IDX_SUSPEND_CUT": "SC_MCD_CUT", "SC_PAD30": "SC_CENTRAL"}
ALL_SCENARIOS = ["SC_CENTRAL"] + TIER_C_R + TIER_C_I1 + ["SC_CAP_GAMING", "SC_CH3_COPAY0"]
assert set(ALL_SCENARIOS) == {s["name"] for s in _SPEC["scenarios"]}, sorted({s["name"] for s in _SPEC["scenarios"]})
NO_SQ_SCENARIOS = {"SC_CH3_COPAY0", "SC_CAP_GAMING"}

VENDOR_PRICE_ARMS = np.arange(100.0, 1000.0 + 1e-9, 50.0)  # 19 arms
VENDOR_FR_ARMS = np.array([0.0, 0.25, 0.5, 1.0])
VENDOR_REBATE_ARMS = np.array([0.0, 0.5, 1.0])
VENDOR_ADDON_ARMS = np.array([0.0, 50.0, 100.0])  # [C25]
VENDOR_SCREEN_ARMS = np.array([0.0, 1.0])  # [C25]
AGENCY_ARMS = np.round(np.arange(0.05, 0.401, 0.05), 4)  # 8 markup arms
PAD_ARMS = np.array([0.0, 0.1, 0.2, 0.3])  # [C06]
WH_ARMS = np.array([0.0, 0.10, 0.20])  # [C24]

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
    entrant_attr [seed, 18, e], agency_audit [seed, 19] and verification [seed, 20]."""
    out = {name: np.random.default_rng([int(seed), k]) for k, name in enumerate(STREAMS)}
    out["agency_audit"] = np.random.default_rng([int(seed), 19])
    out["verification"] = np.random.default_rng([int(seed), 20])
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
        zone65_valid=zone_all[valid],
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


def build_lhs_table(include_new: bool = True) -> dict[int, dict[str, float]]:
    """4 LHS blocks of 16 seeds; block b uses numpy.random.default_rng(20260 + b) (spec section 12).

    Draw order per block: the iter_002 quantities, the iter_002 D_mcd permutation, then the appended iter_003 quantities,
    so every iter_002 draw (D_mcd included) keeps its iter_002 value."""
    table: dict[int, dict[str, float]] = {}
    for b, block in enumerate(SEED_BLOCKS, start=1):
        rng = np.random.default_rng(20260 + b)
        cols: dict[str, np.ndarray] = {}
        for q in LHS_QUANTITIES_002:
            perm = rng.permutation(16)
            cols[q] = (perm + rng.random(16)) / 16.0
        d_mcd = np.array([1] * 5 + [2] * 6 + [3] * 5, dtype=np.int64)
        d_mcd = rng.permutation(d_mcd)
        if include_new:
            for q in LHS_QUANTITIES_NEW:
                perm = rng.permutation(16)
                cols[q] = (perm + rng.random(16)) / 16.0
        for i, seed in enumerate(block):
            row = {q: float(cols[q][i]) for q in cols}
            row["d_mcd"] = float(d_mcd[i])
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
    # scenario shocks
    collusion: bool = False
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
        c_full=c_full, psi=psi, kappa_alert=kappa_alert, q_sub=_lin(u["q_sub"], 0.6, 1.0),
        a0=_lin(u["a0"], 0.01, 0.03), a1=_lin(u["a1"], 1.0, 3.0), a2=_lin(u["a2"], 0.0, 0.2), pf=pf,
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
        sns=0.9 if sc == "SC_SUPPLY_09" else _lin(u["sns"], 0.5, 1.0),
        h_avg=0.06 if sc == "SC_CHURN_HIGH" else _lin(u["h_avg"], 0.025, 0.035),
        nh_mult=_lin(u["nh_mult"], 1.5, 3.0), gamma_ret=_lin(u["gamma_ret"], 0.0, 3.0),
        gamma_ent=_lin(u["gamma_ent"], 0.5, 3.0), q_ver=_lin(u["q_ver"], 0.5, 0.95), q_reb=_lin(u["q_reb"], 0.2, 0.6),
        collusion=(sc == "SC_COLLUSION"),
        pi_det_mult_onset=48 if sc == "SC_GRAY_SHOCK" else -1,
        gray_removal_step=48 if sc == "SC_GRAY_SHOCK" else -1,
        asset_step=60 if sc == "SC_ASSET" else -1,
        eps_av_shock=0.9 if sc == "SC_AVOID" else -1.0,
        avoid_onset=12 if sc == "SC_AVOID" else -1,
        pandemic=(sc == "SC_PANDEMIC"),
        c_full_shock_onset=60 if sc == "SC_VENDOR_COST" else -1,
        mcd_cut_onset=36 if sc in ("SC_MCD_CUT", "SC_IDX_SUSPEND_CUT") else -1,
        outside_onset=48 if sc == "SC_OUTSIDE" else -1,
        idx_suspend_onset=60 if sc in ("SC_IDX_SUSPEND", "SC_IDX_SUSPEND_CUT") else -1,
        pad_forced=(sc == "SC_PAD30"),
        gray_platform_onset=48 if sc == "SC_GRAY_PLATFORM" else -1,
        cap_gaming=(sc == "SC_CAP_GAMING"),
    )


A_RANGES = {"p_aud": (0.05, 0.25), "sns": (0.5, 1.0), "h_avg": (0.025, 0.06), "nh_mult": (1.5, 3.0),
            "gamma_ret": (0.0, 3.0), "gamma_ent": (0.5, 3.0), "q_ver": (0.5, 0.95), "q_reb": (0.2, 0.6)}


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
    new = build_lhs_table(True)
    old = build_lhs_table(False)
    for seed in SEEDS_ALL:
        for q, v in old[seed].items():
            if new[seed][q] != v:
                errs.append(f"seed {seed}: iter_002 LHS quantity {q} changed")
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

    def decide(self, t: int, rng: np.random.Generator, eps: float, lr: float) -> None:
        u_explore = float(rng.random())
        u_arm = int(rng.integers(0, len(self.arms)))  # always drawn: fixed stream consumption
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
    """Stackelberg leader: commits x = (V, tau, F, I_idx, c_f, L, cap) at t=24; SQ before."""

    def __init__(self, model: "ElderCareModel", combo: Combo) -> None:
        super().__init__(model)
        self.combo: Combo = tuple(float(c) for c in combo)  # type: ignore[assignment]
        self.fund = 0.0

    def levers(self, t: int) -> Combo:
        return SQ if t < BURN_IN_STEPS else self.combo


class RaaSVendorAgent(mesa.Agent):
    """Tier-1 vendor with five factored bandits (price, fraud rate, rebate, add-on, screening), exit and debarment."""

    def __init__(self, model: "ElderCareModel", p_r0: float, enabled: bool) -> None:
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

    @property
    def bandits(self) -> tuple[EpsGreedyBandit, ...]:
        return (self.price, self.fraud, self.rebate, self.addon, self.screen)

    def decide(self, t: int, rng: np.random.Generator, eps: float, lr: float) -> None:
        for b in self.bandits:
            b.decide(t, rng, eps, lr)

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

    def __init__(self, model: "ElderCareModel", k: int, o_hr: float) -> None:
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




def nearest_arm_lower(arms: np.ndarray, target: float) -> int:
    d = np.abs(arms - target)
    return int(np.flatnonzero(d <= d.min() + 1e-12)[0])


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
                a_hours: np.ndarray, a_distw: np.ndarray) -> tuple[np.ndarray, list[list[tuple[int, float]]], float]:
    """Nearest-aide rule. Updates rem_cap / a_hours / a_distw in place (global aide indices).

    Returns delivered hours per unit, the (aide, hours) assignments per unit and the max match distance used."""
    n_u = len(u_hours)
    delivered = np.zeros(n_u)
    assign: list[list[tuple[int, float]]] = [[] for _ in range(n_u)]
    if n_u == 0 or len(aides) == 0:
        return delivered, assign, 0.0
    d = haversine_km_matrix(u_lat, u_lon, a_lat[aides], a_lon[aides])
    srt = np.argsort(d, axis=1, kind="stable")
    d_sorted = np.take_along_axis(d, srt, axis=1)
    n_within = (d_sorted <= r_max).sum(axis=1).tolist()
    srt_l = srt.tolist()
    d_l = d_sorted.tolist()
    aides_l = aides.tolist()
    cap = rem_cap  # numpy array indexed by global aide id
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
            take = min(q, float(cap[a]))
            cap[a] -= take
            a_hours[a] += take
            a_distw[a] += drow[chosen] * take
            delivered[ui] = take
            assign[ui].append((a, take))
            max_d = max(max_d, drow[chosen])
        else:
            got = 0.0
            used = 0
            for c in range(nw):
                if used == 2 or got >= q - 1e-12:
                    break
                a = aides_l[row[c]]
                if cap[a] > 1e-9:
                    take = min(q - got, float(cap[a]))
                    cap[a] -= take
                    a_hours[a] += take
                    a_distw[a] += drow[c] * take
                    got += take
                    used += 1
                    assign[ui].append((a, take))
                    max_d = max(max_d, drow[c])
            delivered[ui] = got
    return delivered, assign, max_d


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
    }


HH_DRAWN = ["y", "W0", "L", "E", "R", "Dbt", "heq", "lat", "lon", "zone", "n", "hw", "fam", "theta", "lam", "c_coord",
            "s_h", "gift", "gfrac"]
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
        N_a0 = int(math.ceil(d0 * (1.0 + prm.slack) / (0.8 * H_A)))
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
        n_g0 = int(round(prm.s_tgt * N_a0))
        elig0 = (self.h_elig == 0) & n_need
        d_mcd0 = float(np.minimum(H0[elig0], 200.0).sum())
        n_ip0 = min(N_a0 - n_g0, int(round(prm.sh_ip * d_mcd0 / (0.8 * H_A))))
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
        self.zone_mcd_fill = np.ones(5)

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
        self.zone_bandits: list[tuple[EpsGreedyBandit, EpsGreedyBandit, EpsGreedyBandit]] = []
        if prm.collusion:
            for z in range(5):
                tg = 0.5 * (self.agencies[2 * z].target + self.agencies[2 * z + 1].target)
                self.zone_bandits.append((EpsGreedyBandit(AGENCY_ARMS, nearest_arm_lower(AGENCY_ARMS, tg)),
                                          EpsGreedyBandit(PAD_ARMS, 0, start_t=BURN_IN_STEPS),
                                          EpsGreedyBandit(WH_ARMS, 0)))
        self.p_gray = (1.0 + prm.mu_g) * float(wbar0.mean())
        self.u_k = u0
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
        self.relF: list[float] = []
        self._init_metrics()

    # -------------------------------------------------------------------------------------------------
    def _fail(self, key: str) -> None:
        self.code_fail[key] = self.code_fail.get(key, 0) + 1

    def _reset_state(self, slots: np.ndarray, entry_t: int) -> None:
        """Per-slot dynamic state for new households (t=0 or replacement entrants)."""
        if not hasattr(self, "h_mode"):
            z_i = lambda dt: np.zeros(N_H, dtype=dt)  # noqa: E731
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
            self.h_a_hist = np.zeros((N_H, 3))
            self.h_a_cnt = z_i(np.int64)
            self.h_tu12 = z_i(bool)
            self.h_tu_base = z_i(bool)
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
        self.h_a_hist[s] = 0.0
        self.h_a_cnt[s] = 0
        self.h_tu12[s] = False
        self.h_tu_base[s] = False

    def _init_metrics(self) -> None:
        z = lambda: np.zeros(STEPS)  # noqa: E731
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
            "acc_num_t": z(), "acc_den_t": z(),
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
            "wf": [], "hours_offered_ag": 0.0, "hours_dag": 0.0, "gray_removed": 0, "cb_check": None,
        }

    # -------------------------------------------------------------------------------------------------
    def levers(self) -> Combo:
        return self.planner.levers(self.t)

    def idx_suspended(self, t: int) -> bool:
        return self.prm.idx_suspend_onset >= 0 and t >= self.prm.idx_suspend_onset

    def r_base(self, t: int) -> float:
        cut = 0.9 if (self.prm.mcd_cut_onset >= 0 and t >= self.prm.mcd_cut_onset) else 1.0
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

    def m_o(self, t: int) -> float:
        return 1.15 if (self.prm.outside_onset >= 0 and t >= self.prm.outside_onset) else 1.0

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
    def snapshot(self) -> "ElderCareModel":
        return copy.deepcopy(self)

    def set_combo(self, combo: Combo) -> None:
        self.planner.combo = tuple(float(c) for c in combo)  # type: ignore[assignment]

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
        o = np.maximum(self.m_o(t) * oraw, MW * city)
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
        cat = lambda a, v: np.concatenate([a, v])  # noqa: E731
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
    def step(self) -> None:  # noqa: C901 - the move order is one long sequence by design
        p = self.prm
        t = self.t
        lev = self.levers()
        V, tau, F_lev, I_idx, cf, L_lag, cap_lev, nocap = lev
        L_lag_i = int(round(L_lag))
        # [CODE lever discipline]
        if t < 24 and lev != SQ:
            self._fail("lever discipline")
        if not (0 <= V <= 500 and 0 <= tau <= 0.05 and 20 <= F_lev <= 35 and I_idx in (0.0, 1.0) and 0 <= cf <= 8
                and L_lag in (0.0, 1.0, 2.0) and 1.0 <= cap_lev <= 2.0 and (V, L_lag, cap_lev) in VS
                and nocap in (0.0, 1.0)):
            self._fail("lever discipline")
        rb_t = self.r_base(t)
        rip_t = self.r_ipb(t)
        cut = 0.9 if (p.mcd_cut_onset >= 0 and t >= p.mcd_cut_onset) else 1.0
        if abs(rb_t - 45.24 * (1 + p.d_r) ** (t // 12) * cut) > 1e-9 or abs(rip_t - 39.64 * (1 + p.d_r) ** (t // 12)) > 1e-9:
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
            n_rm = int(round(0.30 * len(gray)))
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
                vend.decide(t, self.rng_s["vendor_bandit"], p.bandit_eps, p.bandit_lr)
                if p.cap_gaming and t == 21:
                    tgt = min(1000.0, 1.5 * vend.price.value)
                    vend.price.idx = int(np.flatnonzero(VENDOR_PRICE_ARMS >= tgt - 1e-9)[0])
                    vend.price.played[-1] = vend.price.idx
                if not vend.exited and t >= 24:
                    self.m["fr_play"][vend.fraud.idx] += 1
                    self.m["rb_play"][vend.rebate.idx] += 1
                    self.m["ao_play"][vend.addon.idx] += 1
                    self.m["sc_play"][vend.screen.idx] += 1
            rab = self.rng_s["agency_bandit"]
            if p.collusion:
                for zb in self.zone_bandits:
                    for bnd in zb:
                        bnd.decide(t, rab, p.bandit_eps, p.bandit_lr)
            else:
                for ag in self.agencies:
                    for bnd in (ag.markup, ag.pad, ag.wh):
                        bnd.decide(t, rab, p.bandit_eps, p.bandit_lr)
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
            if I_idx == 1.0 and not self.idx_suspended(t):
                gbar = float(np.mean(self.g_hist[t - 3:t]))
                core = (1.0 + p.beta_ben) * max(F_lev, B_MED * (1.0 + gbar))
                self.r_idx_q = min(core + self.o_rep_med_q, INDEX_GROWTH_CAP * float(self.r_mcd_hist[t - 12]))
                self.r_true_q = min(core + self.o_hr_med, INDEX_GROWTH_CAP * float(self.r_true_hist[t - 12]))
        if I_idx == 1.0 and t >= 24 and not self.idx_suspended(t) and self.r_idx_q is not None:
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
            for k in HH_DRAWN:
                getattr(self, "h_" + k)[gone] = new[k]
            self.hid[gone] = np.arange(self.next_id, self.next_id + len(gone))
            self.next_id += len(gone)
            self._reset_state(gone, entry_t=t)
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
        if int(len(self.h_n)) != N_H:
            self._fail("cohort accounting")

        # ---------------- (3) aides: separations, entry, sector choice [C09]
        if t == 24 and self.kappa_star is None:
            self.kappa_star = float(np.mean(self.kappa_hist[18:24]))
        kap = self.kappa_t(t)
        n_ids = len(self.a_sec)
        sec_start = self.a_sec.copy()
        w_ag = self._w_agency(F_lev)
        w_ip = self._w_ip(F_lev, cf)
        o_j = np.maximum(self.m_o(t) * self.a_oraw, MW * self.a_city)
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
            lam_t = self.E0 * math.exp(p.gamma_ent * (self.relF[t - 1] - self.relF[0]))
            u_e = float(np.random.default_rng([int(p.seed), 17, t]).random())
            n_ent = max(0, int(poisson.ppf(u_e, lam_t)))
            if poisson.cdf(n_ent, lam_t) < u_e - 1e-12 or (n_ent > 0 and poisson.cdf(n_ent - 1, lam_t) >= u_e):
                self._fail("aide pool")
            ent_ids = self._add_entrants(n_ent, t, F_lev, cf, kap, pid, self._wbar(F_lev))
            if t >= 24:
                self.m["f_ents"] += int(((self.a_sec[ent_ids] == SEC_AGENCY) | (self.a_sec[ent_ids] == SEC_IP)).sum())
            w_ag = self._w_agency(F_lev)
            w_ip = self._w_ip(F_lev, cf)
            o_j = np.maximum(self.m_o(t) * self.a_oraw, MW * self.a_city)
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
        self.u_k = wbar * (1.0 + p.beta_ben) + self.o_hr - cf
        mk = self._markups()
        self.p_k = self.u_k * (1.0 + mk)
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
        claims_on = vendor_on and t >= 24 and V > 0.0 and not self.debarred
        tp = self.taper(self.h_y)
        capref = math.inf
        if claims_on and nocap == 0.0:
            capref = cap_lev * float(self.p_R23) * self.c_full_t(t) / self.c_full23
        in_cap = p_R <= capref + 1e-12
        vc = np.maximum(np.minimum(V * tp, (1.0 - p.copay) * p_R), 0.0) if (claims_on and in_cap) else np.zeros(N_H)
        rh = self.rng_s["hh_choice"]
        u_rev = rh.random(N_H)
        u_mode = rh.random(N_H)
        u_agc = rh.random(N_H)
        elig = self.t >= self.h_elig
        cur = self.h_mode
        cur_ok = need & (cur >= 0)
        cur_ok &= ~((cur == MODE_AG_R) | (cur == MODE_INF_R)) | vendor_on
        cur_ok &= ~((cur == MODE_INF) | (cur == MODE_INF_R)) | self.h_fam
        cur_ok &= (cur != MODE_MCD) | elig
        review = need & ((u_rev < p.review_prob) | self.h_forced | ~cur_ok)
        self.h_forced[:] = False
        screened = np.zeros(N_H, dtype=bool)
        if vendor_on and screen == 1.0 and V > 0.0 and t >= 24:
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
            oop[:, MODE_MCD] = np.maximum(0.0, self.h_y[idx] / 12.0 - p.pna)
            Q = np.zeros((len(idx), N_MODES))
            Hs = np.maximum(Hh, 1e-9)
            Q[:, MODE_AG] = 1.0
            Q[:, MODE_AG_R] = 1.0 - (1.0 - p.q_sub) * H_sub_R[idx] / Hs
            Q[:, MODE_INF] = p.q_inf * np.minimum(Hh, 60.0) / Hs
            Q[:, MODE_INF_R] = (p.q_inf * np.minimum(hR, 60.0) + p.q_sub * H_sub_R[idx]) / Hs
            Q[:, MODE_GRAY] = p.q_gray
            Q[:, MODE_MCD] = np.minimum(Hh, 200.0) / Hs
            fill = self.h_fill[idx].copy()
            fill[:, MODE_MCD] = self.zone_mcd_fill[zk]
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
            U = p.alpha_q * Q * fill + np.log(np.maximum(p.c_floor, Mi[:, None] - oop))
            U[:, MODE_AG_R] -= self.h_theta[idx]
            U[:, MODE_INF_R] -= self.h_theta[idx]
            fam_cost = p.chi_fam * np.minimum(Hh, 60.0) / 60.0
            U[:, MODE_INF] -= fam_cost
            U[:, MODE_INF_R] -= fam_cost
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
        cap = np.where((self.a_sec == SEC_IP) | (self.a_sec == SEC_GRAY), H_A, 0.0)
        cap = np.where(ag_mask, H_A * (1.0 - wh[np.maximum(self.a_agency, 0)]), cap)
        offered = cap.copy()
        sag = float(cap[ag_mask].sum())
        a_hours = np.zeros(n_all)
        a_distw = np.zeros(n_all)
        max_d = 0.0
        hum_ag = np.zeros(N_H)
        pay_ag = np.zeros(N_H)
        agp_h = np.zeros(N_H)
        ip_h = np.zeros(N_H)
        tu_ip_h = np.zeros(N_H)
        ag_mcd_h = np.zeros(N_H)
        gray_h = np.zeros(N_H)
        inf_h = np.zeros(N_H)
        req = np.zeros(N_H)
        is_n2 = self.h_n == 2
        tu = w_ip - (self.a_ipw + cf)
        # 8a IP
        mcd = np.flatnonzero(in_mcd)
        A_h = np.minimum(H, 200.0)
        req[mcd] = A_h[mcd]
        ip_aides = np.flatnonzero(self.a_sec == SEC_IP)
        if len(mcd):
            order = np.lexsort((rm.random(len(mcd)), -is_n2[mcd].astype(np.int64))).tolist()
            dlv, asg, md = match_units(self.h_lat[mcd], self.h_lon[mcd], A_h[mcd], order, ip_aides, self.a_lat,
                                       self.a_lon, cap, p.r_max, a_hours, a_distw)
            ip_h[mcd] = dlv
            for ui, lst in enumerate(asg):
                if lst:
                    tu_ip_h[mcd[ui]] = float(sum(tu[a] * hh_ for a, hh_ in lst))
            max_d = max(max_d, md)
        # 8b agency requests
        q_rem = A_h - ip_h
        acc_k = np.full(N_H, -1, dtype=np.int64)
        req_mcd_ag = 0.0
        acc_mcd_ag = 0.0
        for h in mcd[q_rem[mcd] > 1e-12].tolist():
            z = int(self.h_zone[h])
            ks = sorted((2 * z, 2 * z + 1), key=lambda kk: (float(self.u_k[kk]), kk))
            req_mcd_ag += float(q_rem[h])
            for kk in ks:
                if self.r_mcd >= self.u_k[kk]:
                    acc_k[h] = kk
                    acc_mcd_ag += float(q_rem[h])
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
            dlv, asg, md = match_units(u_lat, u_lon, u_q, order, aides_k, self.a_lat, self.a_lon, cap, p.r_max,
                                       a_hours, a_distw)
            max_d = max(max_d, md)
            nc = len(cos)
            for ci, co in enumerate(cos):
                frac = dlv[ci] / co["hours"] if co["hours"] > 0 else 0.0
                hh = co["hh"]
                hum_ag[hh] = frac * H_eff[hh]
                pay_ag[hh] = frac * co["cs"]
                agp_h[hh] = frac * co["cs"] / float(self.p_k[k])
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
            if len(accm):
                ag_mcd_h[accm] = dlv[nc + ns:]
            priv_billed[k] = float(dlv[: nc + ns].sum())
            mcd_billed[k] = float(dlv[nc + ns:].sum())
            if len(accm) and self.r_mcd < self.u_k[k] - 1e-12:
                self._fail("medicaid rate rule")
        # 8d GRAY
        grh = np.flatnonzero(mode == MODE_GRAY)
        req[grh] = H[grh]
        gray_aides = np.flatnonzero(self.a_sec == SEC_GRAY)
        self.h_gray_aide[:] = -1
        if len(grh):
            order = np.lexsort((rm.random(len(grh)), -is_n2[grh].astype(np.int64))).tolist()
            dlv, asg, md = match_units(self.h_lat[grh], self.h_lon[grh], H[grh], order, gray_aides, self.a_lat,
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
        D_hum = hum_ag + ip_h + ag_mcd_h + gray_h + inf_h
        demand = np.where(need, H + H_ind, 0.0)
        unmet = demand - D_hum - H_sub
        if np.any(need & (unmet < -1e-6)) or np.any(D_hum < -1e-9) or np.any(H_sub < -1e-9):
            self._fail("hours conservation")
        unmet = np.maximum(unmet, 0.0)
        mcd_del = ip_h + ag_mcd_h
        fill_mode = np.where(req > 1e-12, np.where(mode == MODE_MCD, mcd_del, np.where(mode == MODE_GRAY, gray_h, hum_ag)) / np.maximum(req, 1e-12), 1.0)
        fill_mode = np.where(infm, 1.0, fill_mode)
        has_mode = need & (mode >= 0)
        hm = np.flatnonzero(has_mode)
        self.h_fill[hm, mode[hm]] = np.minimum(fill_mode[hm], 1.0)
        self.h_forced |= has_mode & (fill_mode < 1.0 - 1e-9) & (mode != MODE_NONE)
        for z in range(5):
            zm = in_mcd & (self.h_zone == z)
            auth = float(A_h[zm].sum())
            self.zone_mcd_fill[z] = float(mcd_del[zm].sum()) / auth if auth > 0 else 1.0
        # ---- voucher claims, holds, verification, audits, clawback [C10-C12]
        rf = self.rng_s["fraud"]
        u_fb = rf.random(N_H)
        u_gh = rf.random(N_H)
        ra_ = self.rng_s["audit"]
        u_au = ra_.random(N_H)  # one audit uniform per household slot (a slot holds a real OR a ghost subscription)
        u_reb = ra_.random(N_H)  # second audit-stream uniform: rebate reveal [C12]
        vpay = np.zeros(N_H)
        vpay_fraud = np.zeros(N_H)
        vpay_ghost = 0.0
        legit = np.zeros(N_H, dtype=bool)
        mis = np.zeros(N_H, dtype=bool)
        ghost = np.zeros(N_H, dtype=bool)
        claw_t = 0.0
        if claims_on:
            n_elig = need & (tp > 0) & ~self.h_sub
            self._end_ghost(self.gs_on & ~n_elig)
            G_t = int(math.floor(fr * int(n_elig.sum())))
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
            aud_r = claim_r & (u_au < p.audit_p)
            aud_g = ghost & (u_au < p.audit_p)
            reb = aud_r & legit & (r_reb > 0.0) & (u_reb < p.q_reb)
            found = int(((aud_r & mis) | aud_g | reb).sum())
            n_aud = int(aud_r.sum() + aud_g.sum())
            # verification checks at the end of step 7, in household-slot order [C11]
            n_ver = 0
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
            self.m["vp_total"] += float(vpay.sum())
            if t >= 24 and (t - 24) < 12:
                new_tu = self.h_tu_base & self.h_sub & claim_r & ~self.h_tu12
                self.m["tu_num"] += int(new_tu.sum())
                self.h_tu12 |= new_tu
            if found > 0 and self.debar_month < 0:
                fr_hat = found / max(n_aud + n_ver, 1)
                claw_t = 2.0 * fr_hat * self.m["vp_total"]
                self.debar_month = t
                self.m["debar"] = t
                self.m["fr_hat"] = fr_hat
                self.m["cb_check"] = (claw_t, fr_hat, self.m["vp_total"])
                if fr_hat > 1.0 + 1e-12:
                    self._fail("voucher and fraud")
                # debarred from t+1: every held claim is forfeited and ghost subscriptions end [C10, C11]
                self._forfeit_real(self.h_sub.copy())
                self.rs_ver[:] = False
                self._end_ghost(self.gs_on.copy())
            self.m["leak_gross"] += float(vpay_fraud.sum())
            self.m["vp_ghost"] += vpay_ghost
        elif t >= 24 and (vc.any() or self.gs_on.any()):
            self._fail("voucher and fraud")
        vout_t = float(vpay.sum()) - claw_t
        claimed = legit  # households with a (legitimate) claim this month pay (1 - r)(p + a - vc)
        raas_oop = np.zeros(N_H)
        raas_oop[active_R] = (1.0 - r_reb) * (p_R + addon - np.where(claimed, vc, 0.0)[active_R])
        if t >= 36 and active_R.any():
            self.m["raas_oop_sum"] += float(raas_oop[active_R].sum())
            self.m["raas_units"] += int(active_R.sum())
            self.m["to_num"] += float(raas_oop[active_R].sum()) + float(vc[legit].sum())
            self.m["addon_rev36"] += float(((1.0 - r_reb) * addon) * active_R.sum())
        if t >= 36 and legit.any():
            self.m["vc_legit_sum"] += float(vc[legit].sum())
            self.m["vc_legit_n"] += int(legit.sum())
        # vendor profit
        if vendor_on:
            hhpay = float(raas_oop.sum())
            rev_v = hhpay + float(vpay.sum())
            cost_v = self.c_full_t(t) * int(self.h_sub.sum())
            pi_v = rev_v - cost_v - claw_t
            if t >= 24:
                self.m["vend_rev"] += rev_v
                self.m["vend_prof"] += pi_v
            if t >= 36:
                self.m["vend_rev36"] += rev_v
            if vend.record_profit(t, pi_v):
                self.m["exit"] = t
        # Medicaid contributions and base outlay
        contrib = np.where((mode == MODE_MCD) & (mcd_del > 1e-12), np.minimum(np.maximum(0.0, self.h_y / 12.0 - p.pna), self.h_y / 12.0), 0.0)
        if np.any(contrib > self.h_y / 12.0 + 1e-6):
            self._fail("assets medicaid lookback")
        self.h_MO += rb_t * ag_mcd_h + rip_t * ip_h - contrib
        medbase_t = rb_t * float(ag_mcd_h.sum()) + rip_t * float(ip_h.sum()) - float(contrib.sum())
        if np.any(tu < -1e-9):
            self._fail("capacity and floors")
        ipa = self.a_sec == SEC_IP
        if np.any(w_ip[ipa] < np.maximum(self._ff(F_lev), self.a_ipw + cf)[ipa] - 1e-9):
            self._fail("capacity and floors")
        if np.any(w_ag < self._ff(F_lev) - 1e-9):
            self._fail("capacity and floors")
        ip_hours_tot = float(a_hours[ipa].sum())
        if abs(ip_hours_tot - float(ip_h.sum())) > 1e-6:
            self._fail("hours conservation")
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
        tu_cost = float(((1.0 + p.beta_ben) * tu * a_hours)[ipa].sum())
        sup_t = ag_mcd_tot * (self.r_mcd - rb_t) + tu_cost - padcb_t
        if t >= 24:
            self.m["pad_ex_gross"] += ex_t * ag_mcd_tot
            self.m["padcb"] += padcb_t
            for k, ag in enumerate(self.agencies):
                ag.ex_cum += ex_t * float(mcd_billed[k])
        credit_t = cf * (float(priv_billed.sum()) + ag_mcd_tot + ip_hours_tot)
        if abs(credit_t - cf * (float(agp_h.sum()) + ag_mcd_tot + float(ip_h.sum()))) > 1e-6:
            self._fail("fund and earmark")
        out_f = vout_t + sup_t + credit_t
        G_t = max(0.0, out_f - self.fund - rev_t)
        fund_next = self.fund + rev_t + G_t - out_f
        if fund_next < -1e-6 or G_t < 0:
            self._fail("fund and earmark")
        self.fund = fund_next
        out_t = out_f + medbase_t
        # attributable public outlay per household [C05]
        a_h = (rb_t * ag_mcd_h + rip_t * ip_h - contrib + (self.r_mcd - rb_t) * ag_mcd_h
               + (1.0 + p.beta_ben) * tu_ip_h + cf * (agp_h + ag_mcd_h + ip_h) + vpay)
        ident = abs(float(a_h.sum()) - (out_t + claw_t + padcb_t))
        self.m["a_identity_max"] = max(self.m["a_identity_max"], ident)
        if ident > 1e-6 * max(1.0, abs(out_t)):
            self._fail("cohort accounting")
        # household OOP waterfall
        gray_pay = self.p_gray * gray_h
        oop_wf = np.where(need, pay_ag + raas_oop + gray_pay, 0.0)
        unpaid = self._waterfall(oop_wf, D, use_income=True)
        oop = oop_wf + contrib  # the Medicaid contribution is paid from income only (spec section 6)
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
        acc_num = float(mcd_del[in_mcd].sum())
        acc_den = float(A_h[in_mcd].sum()) + float(A_h[wl_now].sum())
        self.m["acc_num_t"][t] = acc_num
        self.m["acc_den_t"][t] = acc_den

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
        eff_adl = ph_adl + (1 - p.q_sub) * sub_adl + (1 - p.q_gray) * gray_h * f + (1 - p.q_inf) * inf_h * f
        eff_oth = ph_oth + (1 - p.q_sub) * (H_sub - sub_adl) + (1 - p.q_gray) * gray_h * (1 - f) + (1 - p.q_inf) * inf_h * (1 - f)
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
            self.m["claw"] += claw_t
            agm = (mode == MODE_AG) | (mode == MODE_AG_R)
            self.m["ag_mm"] += int(agm.sum())
            self.m["pooled_mm"] += int(pooled.sum())
            self.m["coalitions"] += len(coalitions)
            self.m["fund_min"] = min(self.m["fund_min"], self.fund)
            paid = hum_ag + ip_h + ag_mcd_h + gray_h
            inw = (self.h_adopt_t >= 0) & (t >= self.h_adopt_t) & (t < self.h_adopt_t + 12)
            self.h_paid12[inw] += paid[inw]
            self.h_ae12[inw] += ae[inw]
            ret = (self.h_adopt_t >= 0) & (t == self.h_adopt_t + 12) & self.h_adopt_ok
            self.m["ch3_n"] += int(ret.sum())
            self.m["ch3_ret"] += int((ret & self.h_sub).sum())
            if self.twin_track:
                self._track_twin(paid, ae)
        else:
            if t >= 12:
                self.m["imb"].append(abs(dag - offered_sag) / max(offered_sag, 1e-9))
                self.m["mcd_share_burn"].append(float((mode[need] == MODE_MCD).mean()) if need.any() else 0.0)
        # agency profits (net of padding clawbacks) and bandit rewards [C06]
        pi_k = (self.p_k - self.u_k) * priv_billed + (self.r_mcd - self.u_k) * mcd_billed - padcb_k
        if p.collusion:
            for z, zb in enumerate(self.zone_bandits):
                for bnd in zb:
                    bnd.rewards.append(float(pi_k[2 * z] + pi_k[2 * z + 1]))
        else:
            for k, ag in enumerate(self.agencies):
                for bnd in (ag.markup, ag.pad, ag.wh):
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
        # relative formal pay relF_t for next month's entry [C09]
        agh = (self.a_sec == SEC_AGENCY) & (a_hours > 0)
        iph = (self.a_sec == SEC_IP) & (a_hours > 0)
        hw = float(a_hours[agh].sum() + a_hours[iph].sum())
        if hw > 0:
            wf = float((w_ag[agh] * a_hours[agh]).sum() + (w_ip[iph] * a_hours[iph]).sum()) / hw
        else:
            fm = (self.a_sec == SEC_AGENCY) | (self.a_sec == SEC_IP)
            wf = float(np.where(self.a_sec == SEC_AGENCY, w_ag, w_ip)[fm].mean()) if fm.any() else max(F_lev, B_MED)
        of = float(o_j[live].mean()) if live.any() else MW
        self.relF.append((wf - of) / of)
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
            c = int(min(self.h_a_cnt[h], 3))
            chat = float(self.h_a_hist[h, :c].mean()) if c > 0 else 0.0
            if chat < 0.0:
                self.m["chat_neg"] += 1
            self.m["pd_chat"] += chat * (STEPS - t)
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
    o2 = (out_sum + m["pd_chat"]) / n_mm
    o2_alive = out_sum / n_mm
    o3 = (m["o3_num"] + m["o3_pd"]) / max(m["o3_den"] + m["o3_pd"], 1)
    d4 = m["c24_size"] * N_MONTHS_EVAL - m["censored_mm"]
    o4 = 1000.0 * m["o4_events"] / max(d4, 1)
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
    return {
        "O1": o1, "O2": o2, "O2_alive": o2_alive, "O3": o3, "O4": o4, "O1_P23": o1_p23,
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
        "auth_wl_share": m["auth_wl"] / acc_den if acc_den > 0 else 0.0,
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
        "cb_ok": int(cb is None or abs(cb[0] - 2.0 * cb[1] * cb[2]) <= 1e-6),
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
        "a_identity_max": float(m["a_identity_max"]), "chat_neg": int(m["chat_neg"]),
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
        mm.set_combo(combo)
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
               track: dict[tuple[Combo, int], dict[int, int]] | None = None) -> list[dict[str, Any]]:
    groups: dict[float, list[Combo]] = {}
    for c in combos:
        groups.setdefault(c[1] if sc == "SC_AVOID" else 0.0, []).append(c)
    tasks = []
    for seed in seeds:
        for grp in groups.values():
            for ch in _chunks(grp, chunk):
                t = {"tier": tier, "sc": sc, "seed": seed, "raas": raas, "combos": ch}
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
    s = f"V{c[0]:g}_tau{c[1]:g}_F{c[2]:g}_I{int(c[3])}_cf{c[4]:g}_L{int(c[5])}_cap{c[6]:g}"
    return s + ("_nocap" if c[7] else "")


def fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float) and math.isnan(x):
        return "undefined"
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    return f"{x:.{nd}f}"


def with_tau(y: Combo, tau: float) -> Combo:
    return (y[0], float(tau), y[2], y[3], y[4], y[5], y[6], y[7])


def with_lab(y: Combo, F: float | None = None, I: float | None = None, cf: float | None = None) -> Combo:
    return (y[0], y[1], y[2] if F is None else F, y[3] if I is None else I, y[4] if cf is None else cf, y[5], y[6], y[7])


def with_vs(y: Combo, v: tuple[float, float, float]) -> Combo:
    return (v[0], y[1], y[2], y[3], y[4], v[1], v[2], y[7])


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

    @staticmethod
    def _sc(sc: str, c: Combo) -> str:
        # Reuse rules (section 14): I_idx = 0 members in SC_IDX_SUSPEND / SC_PAD30 = SC_CENTRAL, SC_IDX_SUSPEND_CUT = SC_MCD_CUT.
        return REUSE_I0[sc] if (sc in REUSE_I0 and c[3] == 0.0) else sc

    def r(self, sc: str, c: Combo, s: int, raas: bool = True) -> dict[str, Any]:
        return self.res[(self._sc(sc, c), raas, tuple(c), s)]

    def has(self, sc: str, c: Combo, s: int, raas: bool = True) -> bool:
        return (self._sc(sc, c), raas, tuple(c), s) in self.res

    def cal_status(self, sc: str, s: int) -> dict[str, Any] | None:
        sc_c = "SC_CENTRAL" if sc in ("SC_AVOID",) else sc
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
          o2key: str = "O2") -> float:
        x = self.r(sc, c, s)
        q = self.r(ref_sc or sc, SQ, s)
        return (w[0] * x["O1"] / q["O1"] + w[1] * (x[o2key] - q[o2key]) / 50.0
                + w[2] * x["O3"] / max(q["O3"], 0.01) + w[3] * x["O4"] / max(q["O4"], 1e-6))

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
    "[IMPL] Robustness rank = rank by median J (J_ref where no SQ run exists) within the scenario's run set; rank <= ceil(0.25*set size) is robust.",
]


def git_ref() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


BENCH_COMBO: Combo = (500.0, 0.0, 35.0, 1.0, 8.0, 2.0, 1.0, 0.0)
assert BENCH_COMBO in G_COMBOS
RUN_BOUND = 12464
DIAG_KEYS = ("O2_alive", "O1_P23", "c24_deaths", "access", "acc", "gray_hour_share", "ip_hour_share", "sg_mean", "sg_late",
             "p_gray_mean", "p_gray_clip_hi_share", "formal_head_late", "formal_wage_late", "outside_wage_late", "pool_late",
             "seps_per_month", "ents_per_month", "ch7_formal_sep_annual", "price_med", "markup_med", "g_med", "c_care_clip",
             "vendor_price_mean", "wh_pos_share", "pad_det", "pad_excess_gross_phm", "pad_excess_net_phm", "addon_share",
             "leak_gross", "leak_net", "forfeit_phm", "gpg", "claw_phm", "tu12", "to_per_unit", "pooled_share",
             "pooled_saving_rate", "neighbour_rate", "split_rate", "coalitions_per_month", "rev_phm", "medrec_phm",
             "g_backstop_phm", "idle_fund_phm", "dw_phm", "exits_dom", "gifts", "pen_months_mean", "ch1_liquid12",
             "ch1_topdecile_rev_share", "ch1_lag_months", "ch3_retention12", "ch3_vendor_margin", "waived_phm", "conv_step")


def run_full(workers: int, out_path: Path = OUTPUT_PATH) -> SimResultsContract | None:  # noqa: C901
    t_start = time.time()
    prior_errs = check_prior_sampling()
    sw = Sweep(workers)
    an = Analysis(sw)
    anomalies: list[str] = []
    code_fail: dict[str, list[tuple[int, str, str]]] = {}

    def cf_add(k: str, seed: int, what: str, sc: str) -> None:
        code_fail.setdefault(k, []).append((seed, what, sc))

    # ---- benchmark-first: the first 32 Tier A runs [C21]
    sw.run(make_tasks("A", "SC_CENTRAL", SEEDS_A, [SQ, BENCH_COMBO], chunk=2))
    bench_dt = time.time() - t_start
    per_run = bench_dt / 32.0
    proj_min = per_run * RUN_BOUND / 60.0
    bench_txt = (f"[RUN BUDGET benchmark] first 32 Tier A runs (SQ and {pid_of(BENCH_COMBO)}, seeds 101..116) took {bench_dt:.1f} s "
                 f"on {workers} workers = {per_run:.3f} s wall per run (burn-in shared by 2 combos only, so conservative); "
                 f"projected {RUN_BOUND} runs (bound) = {proj_min:.1f} min (limit 105 min).")
    print(bench_txt, flush=True)
    if proj_min > 105.0:
        sw.close()
        print("[STOP] benchmark projection exceeds 105 min; nothing written.", flush=True)
        return None

    # ---- Tier A (shadow revenue at tau = 0)
    restA = [c for c in G_COMBOS if c not in (SQ, BENCH_COMBO)]
    sw.run(make_tasks("A", "SC_CENTRAL", SEEDS_A, restA, chunk=27))
    print(f"[tier A] {sw.n_runs} runs, {time.time() - t_start:.0f}s", flush=True)
    seedsA, uncA, untA = an.calibrated("SC_CENTRAL", SEEDS_A)
    # ShRev monotonicity check [CODE fund and earmark]
    for c in G_COMBOS:
        for s in SEEDS_A:
            rr = an.r("SC_CENTRAL", c, s)
            sh = [shrev(rr, tt) for tt in TAU_GRID]
            if any(sh[i + 1] < sh[i] - 1e-6 for i in range(len(sh) - 1)):
                cf_add("fund and earmark", s, pid_of(c) + " ShRev not monotone", "SC_CENTRAL")
    # tau*(y) [C03]
    tau_star: dict[Combo, float] = {}
    tau_rule: dict[Combo, str] = {}
    shadow_fa: dict[Combo, float] = {}
    for c in G_COMBOS:
        fo = np.array([an.r("SC_CENTRAL", c, s)["fund_out"] for s in seedsA])
        if float(np.median(fo / (N_H * N_MONTHS_EVAL))) < 0.01:
            tau_star[c], tau_rule[c], shadow_fa[c] = 0.0, "de minimis", math.inf
            continue
        chosen = None
        for tt in TG_NZ:
            fa = np.array([shrev(an.r("SC_CENTRAL", c, s), tt) / f if f > 1e-9 else math.inf
                           for s, f in zip(seedsA, fo)])
            if float(np.median(fa)) >= 1.0:
                chosen = (tt, float(np.median(fa)))
                break
        if chosen is None:
            fa = np.array([shrev(an.r("SC_CENTRAL", c, s), 0.05) / f if f > 1e-9 else math.inf for s, f in zip(seedsA, fo)])
            tau_star[c], tau_rule[c], shadow_fa[c] = 0.05, "none reaches FA 1.0", float(np.median(fa))
        else:
            tau_star[c], tau_rule[c], shadow_fa[c] = chosen[0], "smallest TG value with FA >= 1", chosen[1]

    def ex(y: Combo) -> Combo:
        return with_tau(y, tau_star[y])

    def pt_seeds(y: Combo) -> list[float]:
        y0 = with_vs(y, (0.0, 0.0, 2.0))
        out = []
        for s in SEEDS_A:
            a, b = an.r("SC_CENTRAL", y, s), an.r("SC_CENTRAL", y0, s)
            if a["raas_units_36"] == 0 or b["raas_units_36"] == 0 or math.isnan(a["vpl"]) or a["vpl"] <= 0:
                continue
            out.append((b["raas_oop_per_unit"] - a["raas_oop_per_unit"]) / a["vpl"])
        return out

    def k6(y: Combo) -> tuple[bool, float]:
        if y[0] == 0.0:
            return True, math.nan
        pts = pt_seeds(y)
        if not pts:
            return False, math.nan
        m_ = float(np.median(pts))
        return m_ >= 0.5, m_

    K6 = {c: k6(c) for c in G_COMBOS}

    def cons(y: Combo, xc: Combo, seeds: list[int], tierA: bool) -> dict[str, Any]:
        acc = an.vals("SC_CENTRAL", xc, seeds, "access")
        k1a = bool(not np.any(np.isnan(acc)) and np.median(acc) >= 0.90)
        _, lo1, _ = bootstrap_ci(an.vals("SC_CENTRAL", xc, seeds, "O1_P23") - an.vals("SC_CENTRAL", SQ, seeds, "O1_P23"))
        k1b = bool(not math.isnan(lo1) and lo1 <= 0.0)
        m4, lo4, _ = bootstrap_ci(an.vals("SC_CENTRAL", xc, seeds, "O4") - an.vals("SC_CENTRAL", SQ, seeds, "O4"))
        m5, lo5, _ = bootstrap_ci(an.vals("SC_CENTRAL", xc, seeds, "c24_deaths") - an.vals("SC_CENTRAL", SQ, seeds, "c24_deaths"))
        if tau_star[y] == 0.0:
            fa_med, k3 = math.inf, True
        elif tierA:
            fa_med = shadow_fa[y]
            k3 = 1.0 <= fa_med <= 1.5
        else:
            fa_med = float(np.median(an.vals("SC_CENTRAL", xc, seeds, "FA")))
            k3 = 1.0 <= fa_med <= 1.5
        ratio = an.vals("SC_CENTRAL", xc, seeds, "O1") / an.vals("SC_CENTRAL", SQ, seeds, "O1")
        return {"K1": k1a and k1b, "K1_access": float(np.median(acc)) if not np.any(np.isnan(acc)) else math.nan,
                "K1_p23_lo": lo1, "K2": bool(lo4 <= 0.0), "K2_lo": lo4, "K3": bool(k3), "K3_FA": fa_med,
                "K4": bool(np.median(ratio) <= 0.95), "K4_ratio": float(np.median(ratio)),
                "K5": bool(lo5 <= 0.0), "K5_lo": lo5, "K6": K6[y][0], "K6_PT": K6[y][1]}

    consA = {c: cons(c, c, seedsA, True) for c in G_COMBOS}
    KA = ["K1", "K2", "K3", "K4", "K5", "K6"]
    retA, dropA = relax(consA, KA, ["K4", "K6", "K3", "K1", "K5", "K2"])
    medJA = {c: float(np.median(an.Js("SC_CENTRAL", c, seedsA))) for c in G_COMBOS}

    def rank_key(c: Combo) -> tuple:
        cc = consA[c]
        if feasible(cc, retA):
            return (0, 0, medJA[c], c)
        return (1, sum(not cc[k] for k in retA), medJA[c], c)

    rankedA = sorted(G_COMBOS, key=rank_key)
    T14 = rankedA[:14]
    x16 = rankedA[0]
    variants = [with_lab(x16, F=20.0), with_lab(x16, F=35.0), with_lab(x16, cf=0.0), with_lab(x16, cf=8.0),
                with_lab(x16, I=1.0 - x16[3]), with_vs(x16, (0.0, 0.0, 2.0))]
    R: list[Combo] = []
    for c in T14 + [SQ] + variants:
        if c not in R:
            R.append(c)
    R500: list[Combo] = []
    for c in R:
        if c[0] == 500.0:
            c5 = c
        elif c[0] == 250.0:
            c5 = with_vs(c, (500.0, c[5], c[6]))
        else:
            c5 = with_vs(c, (500.0, 0.0, 2.0))
        if c5 not in R500:
            R500.append(c5)
    R_I1 = [c for c in R if c[3] == 1.0]
    R_Vp = [c for c in R if c[0] > 0.0]
    R_p = [c for c in R if tau_star[c] > 0.0]
    z_cap = with_vs(x16, (500.0, 1.0, 1.0))
    G_nc_src = list(R_Vp) + ([z_cap] if z_cap not in R_Vp else [])
    G_nc = [(c[0], c[1], c[2], c[3], c[4], c[5], c[6], 1.0) for c in G_nc_src]
    print(f"[R] |R|={len(R)} |R+|={len(R_p)} |R_V+|={len(R_Vp)} |R_I1|={len(R_I1)} |R500|={len(R500)} |G_nc|={len(G_nc)}", flush=True)

    # ---- Tier B
    tB = make_tasks("B", "SC_CENTRAL", SEEDS_B, [ex(c) for c in R], chunk=7)
    tB += make_tasks("B", "SC_CENTRAL", SEEDS_A, [ex(c) for c in R_p], chunk=7)
    sw.run(tB)
    print(f"[tier B] {sw.n_runs} runs, {time.time() - t_start:.0f}s", flush=True)
    # ---- Tier C and D
    tC = []
    for sc in TIER_C_R:
        tC += make_tasks("C", sc, SEEDS_A, [ex(c) for c in R], chunk=11)
    tC += make_tasks("C", "SC_CAP_GAMING", SEEDS_A, [ex(c) for c in R_Vp], chunk=11)
    for sc in TIER_C_I1:
        tC += make_tasks("C", sc, SEEDS_A, [ex(c) for c in R_I1], chunk=11)
    tC += make_tasks("D", "SC_CH3_COPAY0", SEEDS_A, [ex(c) for c in R500], chunk=11)
    sw.run(tC)
    print(f"[tier C+D] {sw.n_runs} runs, {time.time() - t_start:.0f}s", flush=True)
    # ---- Tier E twins (paired with the main runs' cohort adopters)
    tE = []
    for sc in ("SC_CENTRAL", "SC_CH2"):
        track = {}
        for c in R:
            for s in SEEDS_A:
                track[(ex(c), s)] = {a[0]: a[1] for a in an.r(sc, ex(c), s)["adopters"]}
        tE += make_tasks("E", sc, SEEDS_A, [ex(c) for c in R], raas=False, chunk=11, track=track)
    sw.run(tE)
    print(f"[tier E] {sw.n_runs} runs, {time.time() - t_start:.0f}s", flush=True)
    # ---- Tier G no-cap comparators
    sw.run(make_tasks("G", "SC_CENTRAL", SEEDS_A, G_nc, chunk=11))
    print(f"[tier G] {sw.n_runs} runs, {time.time() - t_start:.0f}s", flush=True)
    # ---- Tier F reproducibility (full re-runs including burn-in) and reuse-rule verification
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
    # one pair per reuse rule (I_idx = 0 identity across scenarios; the tau* = 0 Tier B reuse is the Tier F x16 pair when
    # tau*(x16) = 0, otherwise the SC_CENTRAL SQ pair below)
    reuse_pairs = [("SC_IDX_SUSPEND", "SC_CENTRAL"), ("SC_PAD30", "SC_CENTRAL"), ("SC_IDX_SUSPEND_CUT", "SC_MCD_CUT")]
    tV = []
    for sc_new, _ in reuse_pairs:
        tV += [{"tier": "V", "sc": sc_new, "seed": SEEDS_A[0], "raas": True, "combos": [SQ]}]
    vruns = sw.run(tV, keep=False)
    n_V = len(vruns)
    pad_keys = ("pad_share", "pad_det", "pad_excess_gross_phm", "pad_excess_net_phm", "pad_net_sup_share", "tier", "sc", "a_b", "a_ipw")
    reuse_txt = []
    for v in vruns:
        ref_sc = dict(reuse_pairs)[v["sc"]]
        o = sw.res[(ref_sc, True, SQ, v["seed"])]
        a = json.dumps({k: x for k, x in v.items() if k not in pad_keys}, sort_keys=True, default=str)
        b = json.dumps({k: x for k, x in o.items() if k not in pad_keys}, sort_keys=True, default=str)
        same = a == b
        reuse_txt.append(f"{v['sc']} vs {ref_sc} (SQ, seed {v['seed']}): {'bitwise identical' if same else 'DIFFERENT'}")
        if not same:
            cf_add("choice twin reuse", v["seed"], f"reuse rule {v['sc']} = {ref_sc}", v["sc"])
    sw.close()
    elapsed = time.time() - t_start
    n_formula = (3472 + 320 * len(R) + 16 * len(R_p) + 16 * len(R_Vp) + 48 * len(R_I1) + 16 * len(R500) + 16 * len(G_nc))
    print(f"[done] {sw.n_runs} runs (formula {n_formula} + {n_V} reuse checks), {elapsed:.0f}s", flush=True)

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
        exp_tau = 0.0 if s["tier"] in ("A", "G") else tau_star.get(with_tau(s["combo"], 0.0), -1.0)
        if s["tier"] in ("B", "C", "D", "E", "A", "G") and abs(s["combo"][1] - exp_tau) > 1e-15:
            cf_add("lever discipline", s["seed"], pid_of(s["combo"]) + f" tau {s['combo'][1]} expected {exp_tau}", s["sc"])
        if s["access_undefined"] and s["raas"]:
            pass  # reported through K1 (undefined access fails K1)
    if repro_fail:
        code_fail["choice twin reuse (Tier F reproducibility)"] = repro_fail
    if sw.n_runs != n_formula + n_V or sw.n_runs > 15000 or elapsed > 7200:
        code_fail["run budget"] = [(-1, f"executed {sw.n_runs} = formula {n_formula} + {n_V} reuse-verification runs", "-")]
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
                  "choice twin reuse", "scenario shocks", "calibration sanity", "run budget"]
    invariants_passed = not code_fail
    for k, lst in sorted(code_fail.items()):
        anomalies.append(f"[CODE {k}] FAIL in {len(lst)} runs: " + ", ".join(f"({a}, {b}, {c})" for a, b, c in lst[:60])
                         + (" ..." if len(lst) > 60 else ""))
    n_chat = sum(1 for s in all_runs if s["chat_neg"] > 0)
    if n_chat:
        anomalies.append(f"[SPEC-CONFLICT cohort accounting] {n_chat} of {len(all_runs)} runs have a C24 death whose chat_h < 0. The spec's "
                         "own a_h,t (section 11: '... - contrib_h,t ...') subtracts the Medicaid contribution max(0, y_h/12 - PNA) "
                         "(section 4: 'Contribution = max(0, y_h/12 - PNA)'), which is not capped at the month's Medicaid cost, so a_h,t "
                         "< 0 whenever a household's contribution exceeds the cost of its delivered Medicaid hours; [CODE cohort "
                         "accounting] nevertheless asserts 'chat_h >= 0'. The formula was implemented exactly (negative chat_h enters "
                         "O2's post-death sum as computed) and the invariant is reported as failing; the next spec must cap the "
                         "contribution at the month's Medicaid cost or drop the assertion.")
    passed_names = [n for n in code_names if not any(n.split(" ")[0] in k for k in code_fail)]
    head = (f"[CODE] ALL CODE INVARIANTS PASSED in every run ({len(all_runs)} stored + {n_F} Tier F re-runs bitwise identical + "
            f"{n_V} reuse-verification runs): " if invariants_passed else "[CODE] Some CODE invariants FAILED (listed per run below); passed: ")
    anomalies.insert(0, head + "; ".join(passed_names) + ".")
    anomalies.append("[CODE choice twin reuse] reuse rules verified bitwise (padding diagnostics and the stored H3 wage arrays excluded; padding is filed in every "
                     "scenario, the arrays are kept only for SC_CENTRAL SQ): " + "; ".join(reuse_txt) + f"; Tier F: {len(reruns) - len(repro_fail)}/{len(reruns)} re-runs "
                     f"bitwise identical (the x16 pair also verifies the tau* = 0 Tier B reuse when tau*(x16) = 0).")
    anomalies.append(bench_txt)

    # =================================================================== calibration lists
    cal_scen = ["SC_CENTRAL"] + TIER_C_R + ["SC_CAP_GAMING"] + TIER_C_I1 + ["SC_CH3_COPAY0"]
    for sc in cal_scen:
        seeds_sc = SEEDS_ALL if sc == "SC_CENTRAL" else SEEDS_A
        if all(an.cal_status(sc, s) is None for s in seeds_sc):
            continue
        cal, unc, unt = an.calibrated(sc, seeds_sc)
        fails = [f"{s}:{'/'.join((an.cal_status(sc, s) or {}).get('failed', ['missing']))}" for s in seeds_sc
                 if not (an.cal_status(sc, s) or {}).get("calibrated", False)]
        sts = [an.cal_status(sc, s) for s in seeds_sc if an.cal_status(sc, s)]
        anomalies.append(f"[CALIBRATION {sc}] calibrated {len(seeds_sc) - len(fails)}/{len(seeds_sc)}; excluded seeds with failing "
                         f"criterion {fails or 'none'}{' -> UNTRUSTED, statistics over all seeds' if unt else ''}; kappa_G* median "
                         f"{np.median([x['kappa_star'] for x in sts]):.2f}; O1 burn-in median {np.median([x['o1_burn'] for x in sts]):.4f}; "
                         f"MCD share t=12..23 median {np.median([x['mcd_share_burn'] for x in sts]):.4f}; pool drift median "
                         f"{np.median([x['pool_drift'] for x in sts]):.4f}.")

    # =================================================================== final leader selection over R (64 seeds)
    seeds64, unc64, unt64 = an.calibrated("SC_CENTRAL", SEEDS_ALL)
    calsc = {sc: an.calibrated(sc, SEEDS_A)[0] for sc in TIER_C_R + TIER_C_I1 + ["SC_CAP_GAMING", "SC_CH3_COPAY0"]}
    k1s = {}
    for c in R:
        acc_s = an.vals("SC_IDX_SUSPEND_CUT", ex(c), calsc["SC_IDX_SUSPEND_CUT"], "access")
        k1s[c] = (bool(not np.any(np.isnan(acc_s)) and np.median(acc_s) >= 0.90),
                  float(np.median(acc_s)) if not np.any(np.isnan(acc_s)) else math.nan)
    cons64 = {}
    for c in R:
        cc = cons(c, ex(c), seeds64, False)
        cc["K1s"], cc["K1s_access"] = k1s[c]
        cons64[c] = cc
    KF = ["K1", "K2", "K3", "K4", "K5", "K6", "K1s"]
    ret64, drop64 = relax(cons64, KF, ["K4", "K1s", "K6", "K3", "K1", "K5", "K2"])
    J64 = {c: an.Js("SC_CENTRAL", ex(c), seeds64) for c in R}
    medJ64 = {c: float(np.median(J64[c])) for c in R}
    feasR = [c for c in R if feasible(cons64[c], ret64)]
    x_star = min(feasR, key=lambda c: (medJ64[c], c))
    I_set = []
    for c in feasR:
        _, lo, hi = bootstrap_ci(J64[c] - J64[x_star])
        if lo <= 0.0 <= hi:
            I_set.append(c)
    medO2 = {c: an.med("SC_CENTRAL", ex(c), seeds64, "O2") for c in R}
    x_rec = min(I_set, key=lambda c: (c[0], tau_star[c], medO2[c], (c[0], tau_star[c], c[2], c[3], c[4], c[5], c[6])))
    xr = ex(x_rec)
    xs = ex(x_star)
    d_rec, lo_rec, hi_rec = bootstrap_ci(J64[x_rec] - J64[SQ])
    improvement = hi_rec < 0.0
    sq_feas = feasible(cons64[SQ], ret64)
    # all-seed recomputation [C02]
    cons_all = {}
    for c in R:
        cc = cons(c, ex(c), SEEDS_ALL, False)
        cc["K1s"] = k1s[c][0]
        cons_all[c] = cc
    ret_all, drop_all = relax(cons_all, KF, ["K4", "K1s", "K6", "K3", "K1", "K5", "K2"])
    Jall = {c: an.Js("SC_CENTRAL", ex(c), SEEDS_ALL) for c in R}
    feas_all = [c for c in R if feasible(cons_all[c], ret_all)]
    x_star_all = min(feas_all, key=lambda c: (float(np.median(Jall[c])), c))
    I_all = [c for c in feas_all if (lambda t3: t3[1] <= 0.0 <= t3[2])(bootstrap_ci(Jall[c] - Jall[x_star_all]))]
    medO2_all = {c: an.med("SC_CENTRAL", ex(c), SEEDS_ALL, "O2") for c in R}
    x_rec_all = min(I_all, key=lambda c: (c[0], tau_star[c], medO2_all[c], c))
    imp_all = bootstrap_ci(Jall[x_rec_all] - Jall[SQ])[2] < 0.0
    # weight sensitivity and mortality accounting
    w_argmin = {w2: min(feasR, key=lambda c: (float(np.median(an.Js("SC_CENTRAL", ex(c), seeds64, w=weights_o2(w2)))), c))
                for w2 in (0.10, 0.30)}
    x_alive = min(feasR, key=lambda c: (float(np.median(an.Js("SC_CENTRAL", ex(c), seeds64, o2key="O2_alive"))), c))

    def jref_med(sc: str, c: Combo, seeds: list[int] = SEEDS_A) -> float:
        calc = an.calibrated("SC_CENTRAL", seeds)[0]
        cals = an.calibrated(sc, seeds)[0]
        common = [s for s in seeds if s in calc and s in cals] or list(seeds)
        return float(np.median(an.Js(sc, ex(c), common, ref_sc="SC_CENTRAL")))

    Jw = {c: 0.60 * jref_med("SC_CENTRAL", c) + 0.10 * jref_med("SC_GRAY_SHOCK", c) + 0.10 * jref_med("SC_ASSET", c)
          + 0.10 * jref_med("SC_MCD_CUT", c) + 0.10 * jref_med("SC_IDX_SUSPEND_CUT", c) for c in R}
    x_w = min(feasR, key=lambda c: (Jw[c], c))

    def kstat(c: Combo, cc: dict[str, Any]) -> str:
        return ", ".join(f"{k} {'ok' if cc[k] else 'FAIL'}" for k in KF if k in cc)

    anomalies.append("[LEADER tau*] tau*(y) per member of R (rule; shadow FA at tau*; realized median FA over 64 seeds): "
                     + "; ".join(f"{pid_of(c)}: tau* {tau_star[c]:g} ({tau_rule[c]}; shadow {fmt(shadow_fa[c], 3)}; realized "
                                 f"{fmt(an.med('SC_CENTRAL', ex(c), seeds64, 'FA'), 3)})" for c in R) + ".")
    anomalies.append(f"[LEADER Tier A] 216 combos x 16 seeds ({len(seedsA)} calibrated); retained {retA}, dropped {dropA or 'none'}; "
                     f"feasible {sum(feasible(consA[c], retA) for c in G_COMBOS)}; x16 = {pid_of(x16)} (median J {medJA[x16]:.4f}); "
                     f"T14 = {[pid_of(c) for c in T14]}.")
    anomalies.append(f"[LEADER R] |R| = {len(R)}, |R+| = {len(R_p)}, |R_V+| = {len(R_Vp)}, |R_I1| = {len(R_I1)}, |R500| = {len(R500)}, "
                     f"|G_nc| = {len(G_nc)}; R = {[pid_of(c) for c in R]}; z_cap = {pid_of(z_cap)}.")
    anomalies.append(f"[LEADER final] 64 seeds ({len(seeds64)} calibrated); retained {ret64}, dropped {drop64 or 'none'}; feasible "
                     f"{len(feasR)}/{len(R)}. x* = {pid_of(xs)} (median J {medJ64[x_star]:.4f}); I = {[pid_of(ex(c)) for c in I_set]}; "
                     f"x_rec = {pid_of(xr)} (median J {medJ64[x_rec]:.4f}); J(x_rec) - J(SQ) paired median {fmt(d_rec)}, 90% CI "
                     f"[{fmt(lo_rec)}, {fmt(hi_rec)}] -> {'IMPROVEMENT' if improvement else '[NO-SIGNIFICANT-GAIN]'}; SQ itself is "
                     f"{'feasible' if sq_feas else 'infeasible'} ({kstat(SQ, cons64[SQ])}).")
    anomalies.append("[LEADER constraints] per member of R over 64 seeds: " + "; ".join(
        f"{pid_of(ex(c))}: {kstat(c, cons64[c])} (access {fmt(cons64[c]['K1_access'], 3)}, P23 CI lo {fmt(cons64[c]['K1_p23_lo'], 4)}, "
        f"O4 CI lo {fmt(cons64[c]['K2_lo'], 3)}, FA {fmt(cons64[c]['K3_FA'], 3)}, O1 ratio {fmt(cons64[c]['K4_ratio'], 4)}, deaths CI lo "
        f"{fmt(cons64[c]['K5_lo'], 2)}, PT {fmt(cons64[c]['K6_PT'], 3)}, K1s access {fmt(cons64[c]['K1s_access'], 3)})" for c in R) + ".")
    cs_flag = []
    if x_star_all != x_star:
        cs_flag.append(f"x* changes to {pid_of(ex(x_star_all))}")
    if x_rec_all != x_rec:
        cs_flag.append(f"x_rec changes to {pid_of(ex(x_rec_all))}")
    if imp_all != improvement:
        cs_flag.append(f"verdict changes to {'IMPROVEMENT' if imp_all else 'NO-SIGNIFICANT-GAIN'}")
    if ret_all != ret64:
        cs_flag.append(f"retained constraints change to {ret_all}")
    anomalies.append(f"[LEADER all seeds] recomputed on all 64 seeds: x* {pid_of(ex(x_star_all))}, x_rec {pid_of(ex(x_rec_all))}, "
                     f"verdict {'IMPROVEMENT' if imp_all else 'NO-SIGNIFICANT-GAIN'}, retained {ret_all}"
                     + (f" -> [CALIBRATION-SENSITIVE] {'; '.join(cs_flag)}." if cs_flag else " -> no decision changes."))
    anomalies.append(f"[LEADER weight sensitivity] argmin J with O2 weight 0.10: {pid_of(ex(w_argmin[0.10]))}; with 0.30: "
                     f"{pid_of(ex(w_argmin[0.30]))}.")
    anomalies.append(f"[LEADER mortality accounting] argmin J with O2_alive in place of O2 = {pid_of(ex(x_alive))} vs x* = "
                     f"{pid_of(xs)}{' [MORTALITY-ACCOUNTING-SENSITIVE]' if x_alive != x_star else ' (same)'}.")
    anomalies.append(f"[LEADER scenario-weighted] x*_w = {pid_of(ex(x_w))} (J_w {Jw[x_w]:.4f}); J_w(x*) = {Jw[x_star]:.4f}; "
                     f"J_w(x_rec) = {Jw[x_rec]:.4f}.")

    # robustness ranks
    def run_set(sc: str) -> list[Combo]:
        return R_Vp if sc == "SC_CAP_GAMING" else R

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
    ranks: dict[str, tuple[int, int]] = {}
    for sc in TIER_C_R + TIER_C_I1 + ["SC_CAP_GAMING"]:
        if sc == "SC_CAP_GAMING" and not R_Vp:
            continue
        rk, n, _ = scen_rank(sc, x_rec)
        rk2, _, _ = scen_rank(sc, x_star)
        top = math.ceil(0.25 * n)
        ranks[sc] = (rk, n)
        rank_txt.append(f"{sc} x_rec {rk}/{n}{' robust' if 0 < rk <= top else (' not in set' if rk < 0 else ' NOT robust')}, "
                        f"x* {rk2}/{n}")
    anomalies.append("[DECISION ROBUSTNESS] ranks by median J (J_ref for SC_CAP_GAMING; top 25% = rank <= ceil(0.25 x set size)): "
                     + "; ".join(rank_txt) + ".")

    def robust(sc: str) -> bool:
        rk, n = ranks.get(sc, (-1, 0))
        return 0 < rk <= math.ceil(0.25 * n)

    # =================================================================== claims
    def most(flags: list[bool]) -> tuple[bool, int, int]:
        n = len(flags)
        k = int(sum(flags))
        return (n > 0 and k >= 0.75 * n, k, n)

    def claim(name: str, ok: bool | None, txt: str) -> None:
        tag = "N/A" if ok is None else ("PASS" if ok else "FAIL")
        anomalies.append(f"[{name}] {tag}: {txt}")

    s64 = seeds64
    o1x, o1q = an.vals("SC_CENTRAL", xr, s64, "O1"), an.vals("SC_CENTRAL", SQ, s64, "O1")
    ok, k, n = most(list(o1x <= 0.95 * o1q))
    if "K4" in drop64:
        claim("CLAIM-1 coverage gain", False, f"K4 was dropped, so the claim fails by construction; O1(x_rec) <= 0.95*O1(SQ) in {k}/{n} "
              f"seeds (median O1 x_rec {np.median(o1x):.4f}, SQ {np.median(o1q):.4f}).")
    else:
        claim("CLAIM-1 coverage gain", ok, f"O1(x_rec) <= 0.95*O1(SQ) in {k}/{n} calibrated seeds (median O1 x_rec {np.median(o1x):.4f}, "
              f"SQ {np.median(o1q):.4f}).")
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
    pt_txt = "; ".join(f"{pid_of(ex(c))} PT {fmt(K6[c][1], 3)}" for c in R_Vp) or "no V > 0 member"
    if x_rec[0] > 0:
        okp = None if math.isnan(K6[x_rec][1]) else K6[x_rec][1] >= 0.5
        claim("CLAIM-5 voucher incidence", okp, f"x_rec PT median {fmt(K6[x_rec][1], 3)}; all V > 0 members of R: {pt_txt}.")
    else:
        claim("CLAIM-5 voucher incidence", None, f"V(x_rec) = 0, not applicable; V > 0 members of R: {pt_txt}.")
    xF35, xF20 = ex(with_lab(x16, F=35.0)), ex(with_lab(x16, F=20.0))
    g6c = float(np.median(an.vals("SC_CENTRAL", xF35, SEEDS_A, "gray_hour_share") - an.vals("SC_CENTRAL", xF20, SEEDS_A, "gray_hour_share")))
    g6h = float(np.median(an.vals("SC_GRAY_HIGH", xF35, calsc["SC_GRAY_HIGH"], "gray_hour_share")
                          - an.vals("SC_GRAY_HIGH", xF20, calsc["SC_GRAY_HIGH"], "gray_hour_share")))
    claim("CLAIM-6 gray leakage", g6c <= 0.10, f"median gray hour share difference F=35 - F=20 at x16: SC_CENTRAL {g6c:.4f}; "
          f"SC_GRAY_HIGH {g6h:.4f}.")
    c7 = with_lab(with_lab(x16, F=35.0), I=1.0)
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
                              f"O2 {a['O2']:.2f}/{b['O2']:.2f} O3 {a['O3']:.4f}/{b['O3']:.4f} O4 {a['O4']:.3f}/{b['O4']:.3f}")
    claim("CLAIM-12 no perverse mortality", not viol12, f"{len(viol12)} violations over {len(R)} members x {len(common12)} seeds"
          + (": " + "; ".join(viol12[:25]) if viol12 else "."))
    v5 = [c for c in G_COMBOS if c[0] == 500.0]
    leak5 = {c: an.med("SC_CENTRAL", c, seedsA, "leak_net") for c in v5}
    bad13 = [pid_of(c) for c in v5 if leak5[c] > 1.0]
    okx = True if x_rec[0] == 0 else an.med("SC_CENTRAL", xr, s64, "leak_net") <= 0.5
    frp = np.sum([np.array(an.r("SC_CENTRAL", c, s)["fr_play"]) for c in v5 for s in SEEDS_A], axis=0)
    byL = {L: float(np.median([leak5[c] for c in v5 if c[5] == L])) for L in (0.0, 1.0, 2.0)}
    claim("CLAIM-13 fraud containment", not bad13 and okx, f"V=500 combos with median leak_net > 1.0: {len(bad13)} {bad13[:10]}; x_rec "
          f"leak_net {fmt(an.med('SC_CENTRAL', xr, s64, 'leak_net'))}; median leak by L at V=500: "
          f"{ {int(k): round(v, 4) for k, v in byL.items()} }; fr arm shares {np.round(frp / max(frp.sum(), 1), 3).tolist()}.")
    pr_c = an.vals("SC_COLLUSION", xr, SEEDS_A, "price_med")
    pr_0 = an.vals("SC_CENTRAL", xr, SEEDS_A, "price_med")
    rat14 = float(np.median(pr_c / pr_0))
    _, _, mjc = scen_rank("SC_COLLUSION", x_rec)
    xcoll = min(R, key=lambda y: (mjc[y], y))
    claim("CLAIM-14 collusion rent", rat14 <= 1.10, f"median paired price ratio COLLUSION/CENTRAL at x_rec {rat14:.4f}; argmin J within R "
          f"under SC_COLLUSION {pid_of(ex(xcoll))}; zone-joint pad shares {np.round(np.median([an.r('SC_COLLUSION', xr, s)['pad_share'] for s in SEEDS_A], axis=0), 3).tolist()}, "
          f"withhold shares {np.round(np.median([an.r('SC_COLLUSION', xr, s)['wh_share'] for s in SEEDS_A], axis=0), 3).tolist()}.")
    c15, n_exit, ok15 = [], 0, True
    for s in SEEDS_A:
        rr = an.r("SC_VENDOR_COST", xr, s)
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
          f"exit rate {n_exit}/{len(SEEDS_A)}; " + ("; ".join(c15) if c15 else "not exercised (no vendor exit)") + ".")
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
    g21 = {sc: an.med(sc, xr, SEEDS_A, "g_med") for sc in ("SC_CENTRAL", "SC_COLLUSION")}
    w21 = {sc: an.med(sc, xr, SEEDS_A, "wh_pos_share") for sc in ("SC_CENTRAL", "SC_COLLUSION")}
    claim("CLAIM-21 withholding", g21["SC_COLLUSION"] - g21["SC_CENTRAL"] <= 0.05, f"x_rec median g_t CENTRAL {g21['SC_CENTRAL']:.4f}, "
          f"COLLUSION {g21['SC_COLLUSION']:.4f}; share of agency-quarters with wh > 0: CENTRAL {w21['SC_CENTRAL']:.4f}, COLLUSION "
          f"{w21['SC_COLLUSION']:.4f}.")
    sns = [an.r("SC_CENTRAL", SQ, s)["sns"] for s in s64]
    rho22 = float(spearmanr(sns, an.vals("SC_CENTRAL", SQ, s64, "O1")).correlation)
    claim("CLAIM-22 supply responds", rho22 < 0 and robust("SC_SUPPLY_09"), f"Spearman(sns, O1(SQ)) = {rho22:.4f} over {len(s64)} seeds; "
          f"x_rec rank under SC_SUPPLY_09 {ranks['SC_SUPPLY_09'][0]}/{ranks['SC_SUPPLY_09'][1]}.")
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
    ch2c, ch2h = ch2("SC_CENTRAL", xr), ch2("SC_CH2", xr)
    anomalies.append(f"[CH2] x_rec vs RaaS-disabled twins: SC_CENTRAL paid-hours change {fmt(ch2c[0])}, AE ratio {fmt(ch2c[1])} "
                     f"({ch2c[2]} adopters); SC_CH2 {fmt(ch2h[0])}, AE ratio {fmt(ch2h[1])} ({ch2h[2]} adopters).")
    x5 = ex(x_rec if x_rec[0] == 500.0 else with_vs(x_rec, (500.0, x_rec[5], x_rec[6]) if x_rec[0] == 250.0 else (500.0, 0.0, 2.0)))
    assert with_tau(x5, 0.0) in R500
    r3 = [an.r("SC_CH3_COPAY0", x5, s)["ch3_retention12"] for s in SEEDS_A]
    r3m = float(np.nanmedian(r3)) if not np.all(np.isnan(r3)) else math.nan
    exits = [s["exit_month"] >= 0 for s in cen]
    anomalies.append(f"[CH3] SC_CH3_COPAY0 retention12 at {pid_of(x5)}: {fmt(r3m)}; x_rec vendor margin median "
                     f"{fmt(an.med('SC_CENTRAL', xr, s64, 'ch3_vendor_margin'))}; share of seeds with c_full > 500 "
                     f"{np.mean([an.r('SC_CENTRAL', SQ, s)['c_full'] > 500 for s in SEEDS_A]):.3f}; vendor exit share over SC_CENTRAL runs "
                     f"{np.mean(exits):.3f}.")
    fe_c = float(np.median(an.vals("SC_CENTRAL", xF35, SEEDS_A, "O1") - an.vals("SC_CENTRAL", xF20, SEEDS_A, "O1")))
    fe_h = float(np.median(an.vals("SC_GRAY_HIGH", xF35, SEEDS_A, "O1") - an.vals("SC_GRAY_HIGH", xF20, SEEDS_A, "O1")))
    anomalies.append(f"[CH4] floor effect O1(x16 F=35)-O1(x16 F=20): SC_CENTRAL {fe_c:.4f}, SC_GRAY_HIGH {fe_h:.4f} -> "
                     f"{'supported in-sim' if abs(fe_c) >= 2.0 * abs(fe_h) else 'not supported in-sim'}; x_rec gray hour share median "
                     f"{an.med('SC_CENTRAL', xr, s64, 'gray_hour_share'):.4f}.")
    a5 = {sc: (an.med(sc, SQ, SEEDS_A if sc != "SC_CENTRAL" else s64, "acc"), an.med(sc, SQ, SEEDS_A if sc != "SC_CENTRAL" else s64, "access"))
          for sc in ("SC_CENTRAL", "SC_MCD_CUT", "SC_IDX_SUSPEND_CUT")}
    anomalies.append("[CH5] SQ agency acceptance / access: " + "; ".join(f"{k} {fmt(v[0])} / {fmt(v[1])}" for k, v in a5.items())
                     + f" -> {'falsified in-sim' if a5['SC_CENTRAL'][0] < 0.5 else 'not falsified'} (acceptance < 0.50 falsifies).")
    for sc in ("SC_CENTRAL", "SC_OUTSIDE"):
        c8, c0 = ex(with_lab(x16, cf=8.0)), ex(with_lab(x16, cf=0.0))
        dh, dr = [], []
        for s in SEEDS_A:
            a8, a0 = an.r(sc, c8, s), an.r(sc, c0, s)
            dh.append(a8["formal_head_late"] / max(a0["formal_head_late"], 1e-9) - 1.0)
            dr.append((a8["formal_wage_late"] / a8["outside_wage_late"]) / (a0["formal_wage_late"] / a0["outside_wage_late"]) - 1.0)
        mh, mr = float(np.median(dh)), float(np.median(dr))
        v6 = ("falsified in-sim" if (mh >= 0.05 and abs(mr) < 0.02) else
              ("supported in-sim" if (mh < 0.01 or (mh >= 0.05 and mr >= 0.02)) else "inconclusive"))
        anomalies.append(f"[CH6 {sc}] x16 c_f=8 vs 0 (t=120..143): d_head {mh:.4f}, d_ratio {mr:.4f} -> {v6}.")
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
        anomalies.append(f"[CH7 {sc}] x16 F=35 vs F=20: median Ret {np.median(rets):.1f}, Ent {np.median(ents):.1f}, share_ret {fmt(msr)}, "
                         f"d_ratio {np.median(drs):.4f}; SQ annual formal separation rate {fmt(sep_sq)}; Spearman(share_ret, gamma_ret) "
                         f"{fmt(rho)} -> {v7}.")
    zL0, zL2 = with_vs(x16, (500.0, 0.0, 1.0)), with_vs(x16, (500.0, 2.0, 1.0))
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
    nz = (z_cap[0], z_cap[1], z_cap[2], z_cap[3], z_cap[4], z_cap[5], z_cap[6], 1.0)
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
    # vendor-survival-conditional J
    for lab, c in (("x_rec", xr), ("SQ", SQ)):
        js = an.Js("SC_CENTRAL", c, s64)
        ex_m = np.array([an.r("SC_CENTRAL", c, s)["exit_month"] >= 0 for s in s64])
        anomalies.append(f"[VENDOR SURVIVAL {lab}] median J with vendor surviving to t=143 {fmt(float(np.median(js[~ex_m])) if (~ex_m).any() else math.nan)} "
                         f"({int((~ex_m).sum())} seeds), with exit {fmt(float(np.median(js[ex_m])) if ex_m.any() else math.nan)} "
                         f"({int(ex_m.sum())} seeds).")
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
        return PolicyCandidate(policy_id=f"SC_CENTRAL_{pid_of(xc)}", levers=dict(zip(LEVER_KEYS, [float(x) for x in xc[:7]])),
                               metrics=met, metrics_p90=p90, scenario="SC_CENTRAL")

    frontier = [policy(c) for c in front]
    anomalies.append(f"[RUNS] executed {sw.n_runs} runs = formula 3472 + 320|R| + 16|R+| + 16|R_V+| + 48|R_I1| + 16|R500| + 16|G_nc| "
                     f"= {n_formula} (|R| {len(R)}, |R+| {len(R_p)}, |R_V+| {len(R_Vp)}, |R_I1| {len(R_I1)}, |R500| {len(R500)}, |G_nc| "
                     f"{len(G_nc)}) + {n_V} reuse-verification runs that [CODE choice twin reuse] requires but the formula omits "
                     f"(spec conflict, reported); by tier {dict(sorted(sw.by_tier.items()))}; elapsed {elapsed:.0f} s on {workers} "
                     f"worker processes (limit 7200 s).")
    conv = float(np.median([s["conv_step"] for s in all_runs if s["raas"]]))
    result = SimResultsContract(
        run_id=ITER, invariants_passed=invariants_passed, convergence_step_median=conv, pareto_frontier=frontier,
        anomalies=anomalies, spec_sha256=sha256_file(SPEC_PATH), seeds_run=SEEDS_ALL, n_runs=sw.n_runs,
        code_ref=f"pipelines/sim/sim_iter_003.py@{git_ref()}",
    )
    out_path.write_text(json.dumps(result.model_dump(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def run_benchmark(workers: int) -> None:
    sw = Sweep(workers)
    t0 = time.time()
    sw.run(make_tasks("A", "SC_CENTRAL", SEEDS_A, [SQ, BENCH_COMBO], chunk=2), keep=False)
    sw.close()
    dt = time.time() - t0
    per = dt / sw.n_runs
    print(f"benchmark: {sw.n_runs} runs in {dt:.1f}s on {workers} workers -> {per:.3f}s wall per run; "
          f"bound {RUN_BOUND} runs -> projected {per * RUN_BOUND / 60:.1f} min")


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
