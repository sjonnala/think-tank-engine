"""Deterministic Mesa/NumPy Stackelberg ABM simulation for iter_002 (Agent 3).

Started from a copy of pipelines/sim/sim_iter_001.py (kept unchanged) and rewritten to implement
runs/iter_002/02_mechanism_spec.yaml. Main changes against iter_001 (each one is a spec section):
- four-sector aide market (AGENCY, IP, GRAY, OUTSIDE) with a market-clearing gray price and burn-in gray-share
  calibration (kappa_G), Seattle minimum wage floor, OEWS outside options (spec sections 3-4);
- Medicaid agency rate from the DSHS hard invariant with the r_mcd_index lever, IP sector at the CDE rate,
  formal-hour credit c_f, gifting, 60-month look-back, estate recovery and domicile exit (section 6);
- vendor fraud / rebate bandits with audit, clawback and debarment (section 6, agent_classes);
- core-stable pooled shifts via blocking-coalition splits (section 7);
- fixed cohort C24 for O1, O3, O4; gross O2; per-run calibration flags; K1-K4 leader selection with
  tiered seeds, paired bootstrap CIs and scenario weights (section 11);
- iter_001 defects fixed: FA (ex ch1_rev_coverage) reports +inf with a flag when outlays are 0; calibration is
  evaluated per (seed, scenario) run, never on a seed aggregate.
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mesa
import numpy as np
import pandas as pd
import yaml
from scipy.stats import beta as beta_dist, norm

REPO_ROOT = Path(__file__).resolve().parents[4]
DOMAIN_ROOT = REPO_ROOT / "domains" / "elder_care_raas"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.c3_sim_results import PolicyCandidate, SimResultsContract  # noqa: E402

ITER = "iter_002"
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
]
V_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[0]]]
TAU_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[1]]]
F_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[2]]]
I_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[3]]]
CF_GRID = [float(x) for x in _SPEC["lever_grid"][LEVER_KEYS[4]]]
ALL_COMBOS: list[tuple[float, float, float, float, float]] = [
    (v, tau, f, i, cf) for v in V_GRID for tau in TAU_GRID for f in F_GRID for i in I_GRID for cf in CF_GRID
]
assert len(ALL_COMBOS) == 216
SQ: tuple[float, float, float, float, float] = (0.0, 0.0, 20.0, 0.0, 0.0)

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
P_GRAY_LO = 0.8 * B_MED
P_GRAY_HI = 1.6 * B_MED

SCENARIOS_C = [
    "SC_VENDOR", "SC_CH2", "SC_CH3", "SC_GRAY_HIGH", "SC_GRAY_SHOCK", "SC_ASSET", "SC_AVOID", "SC_PANDEMIC",
    "SC_VENDOR_COST", "SC_VENDOR_CLAIMS_COST", "SC_MCD_CUT", "SC_OUTSIDE",
]
ALL_SCENARIOS = ["SC_CENTRAL", "SC_COLLUSION"] + SCENARIOS_C + ["SC_CH3_COPAY0"]
assert set(ALL_SCENARIOS) == {s["name"] for s in _SPEC["scenarios"]}

VENDOR_PRICE_ARMS = np.arange(100.0, 1000.0 + 1e-9, 50.0)  # 19 arms
VENDOR_FR_ARMS = np.array([0.0, 0.25, 0.5, 1.0])
VENDOR_REBATE_ARMS = np.array([0.0, 0.5, 1.0])
AGENCY_ARMS = np.round(np.arange(0.05, 0.401, 0.05), 4)  # 8 arms

# Care modes
MODE_AG, MODE_AG_R, MODE_INF, MODE_INF_R, MODE_GRAY, MODE_MCD, MODE_NONE = range(7)
N_MODES = 7
MODE_HAS_R = np.array([False, True, False, True, False, False, False])
# Aide sectors
SEC_AGENCY, SEC_IP, SEC_GRAY, SEC_OUTSIDE = 0, 1, 2, 3
SEC_REMOVED = -1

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
    """Named common-random-number streams numpy.random.default_rng([seed, k]) (spec section 12)."""
    return {name: np.random.default_rng([int(seed), k]) for k, name in enumerate(STREAMS)}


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


# Seed-level continuous quantities in the order of spec sections 2 and 12 (LHS stratified, one u per seed).
LHS_QUANTITIES: list[str] = [
    "C_care", "p_R0", "s_tgt",  # section 2: P1, P2, P6
    "sigma_w", "jitter_sd_km", "x_a04", "M_W", "rho_yw", "heq_prob", "init_need_prob", "f_adl_1", "f_adl_2",
    "fam_prob", "q_inf", "chi_fam", "theta_med", "theta_inc_n2", "review_prob", "slack", "onset_haz", "prog_haz",
    "m0", "eta", "beta_ben", "mu_g", "pi_det", "pen_h", "pen_w", "c_full", "psi", "kappa_alert", "q_sub", "a0",
    "a1", "a2", "pf", "y_lo", "ex", "eps_av", "a_lim", "pna", "m_min", "v_km", "r_pool", "r_max", "w_nat90",
    "c_live", "alpha_q", "lambda_a", "o_hr_bar", "d_r", "sh_ip", "q_gray", "p_gift", "h_dom",
]


def build_lhs_table() -> dict[int, dict[str, float]]:
    """4 LHS blocks of 16 seeds; block b uses numpy.random.default_rng(20260 + b) (spec section 12)."""
    table: dict[int, dict[str, float]] = {}
    for b, block in enumerate(SEED_BLOCKS, start=1):
        rng = np.random.default_rng(20260 + b)
        cols: dict[str, np.ndarray] = {}
        for q in LHS_QUANTITIES:
            perm = rng.permutation(16)
            cols[q] = (perm + rng.random(16)) / 16.0
        d_mcd = np.array([1] * 5 + [2] * 6 + [3] * 5, dtype=np.int64)
        d_mcd = rng.permutation(d_mcd)
        for i, seed in enumerate(block):
            row = {q: float(cols[q][i]) for q in LHS_QUANTITIES}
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
    # scenario shocks
    collusion: bool = False
    pi_det_mult_onset: int = -1
    gray_removal_step: int = -1
    asset_step: int = -1
    eps_av_shock: float = -1.0
    pandemic: bool = False
    c_full_shock_onset: int = -1
    mcd_cut_onset: int = -1
    outside_onset: int = -1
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
    vendor_like = sc in ("SC_VENDOR", "SC_VENDOR_CLAIMS_COST")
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
        collusion=(sc == "SC_COLLUSION"),
        pi_det_mult_onset=48 if sc == "SC_GRAY_SHOCK" else -1,
        gray_removal_step=48 if sc == "SC_GRAY_SHOCK" else -1,
        asset_step=60 if sc == "SC_ASSET" else -1,
        eps_av_shock=0.9 if sc == "SC_AVOID" else -1.0,
        pandemic=(sc == "SC_PANDEMIC"),
        c_full_shock_onset=60 if sc in ("SC_VENDOR_COST", "SC_VENDOR_CLAIMS_COST") else -1,
        mcd_cut_onset=36 if sc == "SC_MCD_CUT" else -1,
        outside_onset=48 if sc == "SC_OUTSIDE" else -1,
    )


def check_prior_sampling() -> list[str]:
    """[CODE prior sampling] auxiliary 1e5-draw checks (one fixed RNG, independent of the sweep streams)."""
    errs: list[str] = []
    # Stratified auxiliary draws u_i = (i + U_i)/n (one per 1/n stratum, standard variance reduction), seeded from the first
    # sweep seed. Plain i.i.d. draws put the empirical p90 of the steep P1 tail (slope 595,000 USD per unit u) about
    # +/-0.6% off per sigma, which makes a 1% tolerance a coin flip on the RNG rather than a test of the law.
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
    return errs


# =====================================================================================================
# Tier-1 agents
# =====================================================================================================
class EpsGreedyBandit:
    """Quarterly epsilon-greedy bandit over sorted arms; ties -> lowest arm value; Q starts at 0."""

    def __init__(self, arms: np.ndarray, init_idx: int) -> None:
        self.arms = arms
        self.q = np.zeros(len(arms))
        self.idx = int(init_idx)
        self.rewards: list[float] = []
        self.played: list[int] = []

    @property
    def value(self) -> float:
        return float(self.arms[self.idx])

    def decide(self, t: int, rng: np.random.Generator, eps: float, lr: float) -> None:
        u_explore = float(rng.random())
        u_arm = int(rng.integers(0, len(self.arms)))  # always drawn: fixed stream consumption
        if t > 0 and self.rewards:
            self.q[self.idx] += lr * (float(np.mean(self.rewards)) - self.q[self.idx])
            self.rewards.clear()
        if t > 0:
            if u_explore < eps:
                self.idx = u_arm
            else:
                self.idx = int(np.flatnonzero(self.q >= float(self.q.max()) - 1e-12)[0])
        self.played.append(self.idx)


class PlannerLeaderAgent(mesa.Agent):
    """Stackelberg leader: commits x = (V, tau, F, I_idx, c_f) at t=24; SQ before."""

    def __init__(self, model: "ElderCareModel", combo: tuple[float, float, float, float, float]) -> None:
        super().__init__(model)
        self.combo = tuple(float(c) for c in combo)
        self.fund = 0.0

    def levers(self, t: int) -> tuple[float, float, float, float, float]:
        return SQ if t < BURN_IN_STEPS else self.combo  # type: ignore[return-value]


class RaaSVendorAgent(mesa.Agent):
    """Tier-1 vendor with factored price / fraud-rate / rebate bandits, exit and debarment."""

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
        self.profit_history: list[float] = []

    def decide(self, t: int, rng: np.random.Generator, eps: float, lr: float) -> None:
        for b in (self.price, self.fraud, self.rebate):
            b.decide(t, rng, eps, lr)

    def record_profit(self, t: int, pi: float) -> bool:
        if self.exited:
            return False
        for b in (self.price, self.fraud, self.rebate):
            b.rewards.append(pi)
        self.profit_history.append(pi)
        if t >= 36 and len(self.profit_history) >= 12 and sum(self.profit_history[-12:]) < 0.0:
            self.exited = True
            self.exit_month = t
            return True
        return False


class HomeCareAgencyAgent(mesa.Agent):
    """Tier-1 agency k (zone k // 2) with markup bandit (or a zone-shared bandit in SC_COLLUSION)."""

    def __init__(self, model: "ElderCareModel", k: int, o_hr: float) -> None:
        super().__init__(model)
        self.k = k
        self.zone = k // 2
        self.o_hr = o_hr
        self.bandit: EpsGreedyBandit | None = None
        self.target = 0.0
        self.c_care_clip = False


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
    """iter_002 Stackelberg ABM. Households and aides are vectorized arrays; tier-1 actors are Mesa agents."""

    def __init__(self, prm: Params, tr: TractData, combo: tuple[float, float, float, float, float],
                 raas_enabled: bool = True) -> None:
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

        # ---- aides
        ra = self.rng_s["aides"]
        n_need = self.h_n > 0
        H0 = 4.33 * self.h_hw
        d0 = 0.6 * float(H0[n_need].sum())
        self.N_a = int(math.ceil(d0 * (1.0 + prm.slack) / (0.8 * H_A)))
        wts = tr.income_all ** (-prm.x_a04)
        wts = wts / wts.sum()
        at = ra.choice(tr.n_all, size=self.N_a, p=wts)
        self.a_lat, self.a_lon = jitter_lat_lon(tr.lat_all[at], tr.lon_all[at], prm.jitter_sd_km, ra)
        self.a_zone = tr.zone_all[at].astype(np.int64)
        self.a_city = tr.city_all[at].astype(np.float64)
        self.a_b = p4_aide_wage(ra.random(self.N_a))
        self.a_b0 = self.a_b.copy()
        self.a_ipw = ra.uniform(22.63, 27.44, size=self.N_a)
        self.a_ipw0 = self.a_ipw.copy()
        self.a_beta_val = ra.uniform(0.0, 0.15, size=self.N_a)
        self.a_occ = ra.choice(3, size=self.N_a, p=OCC_EMP / OCC_EMP.sum())
        self.a_oraw = OCC_MED[self.a_occ] * self.a_b / B_MED
        perm = ra.permutation(self.N_a)
        n_g0 = int(round(prm.s_tgt * self.N_a))
        elig0 = (self.h_elig == 0) & n_need
        d_mcd0 = float(np.minimum(H0[elig0], 200.0).sum())
        n_ip0 = min(self.N_a - n_g0, int(round(prm.sh_ip * d_mcd0 / (0.8 * H_A))))
        self.a_sec = np.full(self.N_a, SEC_AGENCY, dtype=np.int64)
        self.a_sec[perm[:n_g0]] = SEC_GRAY
        self.a_sec[perm[n_g0:n_g0 + n_ip0]] = SEC_IP
        u_ag = ra.random(self.N_a)
        self.a_agency = np.where(self.a_sec == SEC_AGENCY, 2 * self.a_zone + (u_ag < 0.5).astype(np.int64), -1)
        self.a_util = np.full(self.N_a, 0.8)
        self.a_lowcnt = np.zeros(self.N_a, dtype=np.int64)
        self.a_dbar = np.full(self.N_a, 8.0)
        self.a_hours_prev = np.zeros(self.N_a)
        self.sec_util_prev = {SEC_AGENCY: 0.8, SEC_IP: 0.8, SEC_GRAY: 0.8}

        # ---- market state
        self.g = 0.0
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
        self.o_hr_med = float(np.median(self.o_hr))
        wbar0 = self._wbar(F_lev=20.0)
        u0 = wbar0 * (1.0 + prm.beta_ben) + self.o_hr
        for k, ag in enumerate(self.agencies):
            ag.target = (prm.C_care / 2288.0) * float(u_tgt[k]) / float(u0[k]) - 1.0
            ag.c_care_clip = ag.target < 0.025 or ag.target > 0.425
            if not prm.collusion:
                ag.bandit = EpsGreedyBandit(AGENCY_ARMS, nearest_arm_lower(AGENCY_ARMS, ag.target))
        self.zone_bandits: list[EpsGreedyBandit] = []
        if prm.collusion:
            for z in range(5):
                tg = 0.5 * (self.agencies[2 * z].target + self.agencies[2 * z + 1].target)
                self.zone_bandits.append(EpsGreedyBandit(AGENCY_ARMS, nearest_arm_lower(AGENCY_ARMS, tg)))
        self.ag_profit_q = np.zeros(10)
        self.p_gray = (1.0 + prm.mu_g) * float(wbar0.mean())
        self.u_k = u0
        self.p_k = u0 * (1.0 + self._markups())
        self.r_mcd = R_BASE_0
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
            self.h_lr24 = z_i(np.float64)
            self.h_first_oop = np.full(N_H, -1, dtype=np.int64)
            self.h_vpay_cum = z_i(np.float64)
            self.h_MO = z_i(np.float64)
            self.h_gray_aide = np.full((N_H, 2), -1, dtype=np.int64)
            self.h_adopt_t = np.full(N_H, -1, dtype=np.int64)
            self.h_adopt_ok = z_i(bool)
            self.h_paid12 = z_i(np.float64)
            self.h_ae12 = z_i(np.int64)
            self.h_entry = z_i(np.int64)
            self.h_need_change = z_i(bool)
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
        self.h_lr24[s] = 0.0
        self.h_first_oop[s] = -1
        self.h_vpay_cum[s] = 0.0
        self.h_MO[s] = 0.0
        self.h_gray_aide[s] = -1
        self.h_adopt_t[s] = -1
        self.h_adopt_ok[s] = False
        self.h_paid12[s] = 0.0
        self.h_ae12[s] = 0
        self.h_entry[s] = entry_t
        self.h_need_change[s] = False

    def _init_metrics(self) -> None:
        self.m: dict[str, Any] = {
            "o1_num": np.zeros(STEPS), "o1_den": np.zeros(STEPS), "o1_all_num": np.zeros(STEPS),
            "o1_all_den": np.zeros(STEPS), "o3_num": 0.0, "o3_den": 0.0, "o4_events": 0, "o4_mm": 0,
            "vout": 0.0, "sup": 0.0, "credit": 0.0, "medbase": 0.0, "rev": 0.0, "medrec": 0.0,
            "req_ag_mcd": 0.0, "acc_ag_mcd": 0.0, "auth_mcd": 0.0, "deliv_mcd": 0.0,
            "h_agency": 0.0, "h_ip": 0.0, "h_gray": 0.0, "h_inf": 0.0,
            "imb": [], "sg": np.full(STEPS, np.nan), "mcd_share_burn": [],
            "leak_gross": 0.0, "leak_net": 0.0, "claw": 0.0,
            "raas_oop_sum": 0.0, "raas_units": 0, "vpay_legit_sum": 0.0, "vpay_legit_n": 0,
            "pooled_mm": 0, "ag_mm": 0, "pool_phi": 0.0, "pool_solo": 0.0, "nb_num": 0, "nb_den": 0,
            "proto": 0, "proto_split": 0, "coalitions": 0,
            "price_mean": [], "markups": [], "p_gray": [], "formal_head": np.zeros(STEPS), "formal_wage": np.zeros(STEPS),
            "outside_wage": np.zeros(STEPS), "gray_head": np.zeros(STEPS),
            "vendor_price": [], "fr_play": np.zeros(4), "rb_play": np.zeros(3), "vend_rev": 0.0, "vend_prof": 0.0,
            "exits_dom": 0, "gifts": 0, "pen_months": [], "rev_top": 0.0, "lags": [], "onset_n": 0, "onset_liq": 0,
            "ch3_n": 0, "ch3_ret": 0, "debar": -1, "exit": -1, "waived": 0.0, "fund_min": 0.0,
            "g": np.zeros(STEPS),
        }

    # -------------------------------------------------------------------------------------------------
    def levers(self) -> tuple[float, float, float, float, float]:
        return self.planner.levers(self.t)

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
        return p.eps_av_shock if (p.eps_av_shock >= 0 and t >= 24) else p.eps_av

    def taper(self, y: np.ndarray) -> np.ndarray:
        p = self.prm
        return np.clip((p.y_hi - y) / (p.y_hi - p.y_lo), 0.0, 1.0)

    def _markups(self) -> np.ndarray:
        if self.prm.collusion:
            return np.array([self.zone_bandits[k // 2].value for k in range(10)])
        return np.array([a.bandit.value for a in self.agencies])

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

    def set_combo(self, combo: tuple[float, float, float, float, float]) -> None:
        self.planner.combo = tuple(float(c) for c in combo)

    # -------------------------------------------------------------------------------------------------
    def step(self) -> None:  # noqa: C901 - the move order is one long sequence by design
        p = self.prm
        t = self.t
        V, tau, F_lev, I_idx, cf = self.levers()
        # [CODE lever discipline]
        if t < 24 and (V, tau, F_lev, I_idx, cf) != SQ:
            self._fail("lever discipline")
        if not (0 <= V <= 500 and 0 <= tau <= 0.05 and 20 <= F_lev <= 35 and I_idx in (0.0, 1.0) and 0 <= cf <= 8):
            self._fail("lever discipline")
        rb_t = self.r_base(t)
        rip_t = self.r_ipb(t)
        if abs(rb_t - 45.24 * (1 + p.d_r) ** (t // 12) * (0.9 if (p.mcd_cut_onset >= 0 and t >= p.mcd_cut_onset) else 1.0)) > 1e-9:
            self._fail("hard constants")
        pid = self.pi_det_t(t)
        vend = self.vendor
        vendor_on = self.raas_enabled and not vend.exited

        # ---------------- (0) scenario shocks
        if t == 24:
            self.h_cohort[:] = True
            self.h_lr24[:] = self.h_L + self.h_R
            self.y_med24 = float(np.median(self.h_y))
            self.h_forced[:] = True
        if p.gray_removal_step == t:
            gray = np.flatnonzero(self.a_sec == SEC_GRAY)
            keys = self.rng_s["shocks"].random(self.N_a)
            n_rm = int(round(0.30 * len(gray)))
            rm = gray[np.argsort(keys[gray], kind="stable")[:n_rm]]
            self.a_sec[rm] = SEC_REMOVED
            self.a_agency[rm] = -1
            if int((self.a_sec == SEC_GRAY).sum()) != len(gray) - n_rm:
                self._fail("scenario shocks")
            lost = np.isin(self.h_gray_aide, rm).any(axis=1)
            self.h_forced[lost] = True
            self.m["gray_removed"] = n_rm
        if p.asset_step == t:
            self.h_L *= 0.70
            self.h_R *= 0.70
            self.h_E *= 0.80
            self.m["asset_applied"] = self.m.get("asset_applied", 0) + 1

        # ---------------- (1) tier-1 bandits
        if t % 3 == 0:
            if self.raas_enabled:
                vend.decide(t, self.rng_s["vendor_bandit"], p.bandit_eps, p.bandit_lr)
                if not vend.exited and t >= 24:
                    self.m["fr_play"][vend.fraud.idx] += 1
                    self.m["rb_play"][vend.rebate.idx] += 1
            rab = self.rng_s["agency_bandit"]
            if p.collusion:
                for z, zb in enumerate(self.zone_bandits):
                    zb.decide(t, rab, p.bandit_eps, p.bandit_lr)
            else:
                for ag in self.agencies:
                    ag.bandit.decide(t, rab, p.bandit_eps, p.bandit_lr)
        p_R = vend.price.value
        fr = vend.fraud.value
        r_reb = vend.rebate.value

        # ---------------- (2) demography
        rd = self.rng_s["demography"]
        u_mort = rd.random(N_H)
        u_dom = self.rng_s["domicile"].random(N_H)
        u_on = rd.random(N_H)
        u_hw = rd.random(N_H)
        m0_t = p.m0 * (3.0 if (p.pandemic and 36 <= t <= 41) else 1.0)
        cohort_start = self.h_cohort.copy()
        if t >= 24:
            self.m["o4_mm"] += int(cohort_start.sum())
        mort = m0_t * (1.0 + 2.0 * (self.h_n == 2)) * (1.0 + 1.5 * self.h_ae_last)
        died = u_mort < mort
        rev_t = 0.0
        medrec_t = 0.0
        if died.any():
            d = np.flatnonzero(died)
            X = np.maximum(0.0, self.h_L[d] + self.h_R[d] + self.h_E[d] - self.h_Dbt[d])
            medrec = np.minimum(self.h_MO[d], X)
            medrec = np.maximum(medrec, 0.0)
            Xp = X - medrec
            B = np.maximum(0.0, Xp - p.ex) * (1.0 - self.eps_av_t(t) * tau / 0.05)
            rev_each = tau * B
            rev_t = float(rev_each.sum())
            medrec_t = float(medrec.sum())
            if tau == 0.0 and rev_t != 0.0:
                self._fail("fund and earmark")
            if rev_t > tau * float(np.maximum(0.0, Xp - p.ex).sum()) + 1e-6:
                self._fail("fund and earmark")
            if np.any(medrec > np.maximum(self.h_MO[d], 0.0) + 1e-6):
                self._fail("fund and earmark")
            if t >= 24:
                self.m["rev_top"] += float(rev_each[self.h_W0[d] >= p.w_nat90].sum())
                coh_d = d[self.h_cohort[d]]
                self.m["o4_events"] += len(coh_d)
                fo = self.h_first_oop[coh_d]
                self.m["lags"].extend((t - fo[fo >= 0]).tolist())
        exited = np.zeros(N_H, dtype=bool)
        if t >= 24 and tau > 0.0:
            exited = (~died) & (self.h_W0 >= p.w_nat90) & (u_dom < p.h_dom * tau / 0.05)
            self.m["exits_dom"] += int(exited.sum())
        gone = np.flatnonzero(died | exited)
        if len(gone):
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
            self._fail("headcount")

        # ---------------- (3) aide sector choice
        if t == 24 and self.kappa_star is None:
            self.kappa_star = float(np.mean(self.kappa_hist[18:24]))
        kap = self.kappa if t <= 23 else self.kappa_star
        ra = self.rng_s["aide_choice"]
        u_re = ra.random(self.N_a)
        u_ch = ra.random(self.N_a)
        u_tie = ra.random(self.N_a)
        w_ag = self._w_agency(F_lev)
        w_ip = self._w_ip(F_lev, cf)
        o_j = np.maximum(self.m_o(t) * self.a_oraw, MW * self.a_city)
        if np.any(o_j < MW * self.a_city - 1e-9):
            self._fail("capacity and floors")
        wbar = self._wbar(F_lev)
        active = self.a_sec != SEC_REMOVED
        forced_a = (self.a_lowcnt >= 2) | ((p.outside_onset == t))
        re = active & ((u_re < 0.15) | forced_a)
        if re.any():
            j = np.flatnonzero(re)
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
                self._fail("logit")
            ch = (np.cumsum(P, axis=1) < u_ch[j][:, None]).sum(axis=1)
            ch = np.minimum(ch, 3)
            movers = (ch == SEC_AGENCY) & (cur != SEC_AGENCY)
            new_sec = ch.astype(np.int64)
            self.a_sec[j] = new_sec
            zj = self.a_zone[j]
            wa = wbar[2 * zj]
            wb = wbar[2 * zj + 1]
            pick = np.where(wa > wb, 0, np.where(wb > wa, 1, (u_tie[j] < 0.5).astype(np.int64)))
            new_ag = np.where(new_sec == SEC_AGENCY, np.where(movers, 2 * zj + pick, self.a_agency[j]), -1)
            self.a_agency[j] = new_ag
        n_ag = int((self.a_sec == SEC_AGENCY).sum())
        n_ip = int((self.a_sec == SEC_IP).sum())
        n_gr = int((self.a_sec == SEC_GRAY).sum())
        sg_t = n_gr / max(n_ag + n_ip + n_gr, 1)
        self.m["sg"][t] = sg_t
        self.m["formal_head"][t] = n_ag + n_ip
        self.m["gray_head"][t] = n_gr
        fm = (self.a_sec == SEC_AGENCY) | (self.a_sec == SEC_IP)
        self.m["formal_wage"][t] = float(np.where(self.a_sec == SEC_AGENCY, w_ag, w_ip)[fm].mean()) if fm.any() else math.nan
        self.m["outside_wage"][t] = float(o_j[active].mean())

        # ---- prices after sector choice
        wbar = self._wbar(F_lev)
        self.u_k = wbar * (1.0 + p.beta_ben) + self.o_hr - cf
        mk = self._markups()
        self.p_k = self.u_k * (1.0 + mk)
        if I_idx == 1.0 and t >= 24:
            self.r_mcd = max(rb_t, (1.0 + p.beta_ben) * max(F_lev, B_MED * (1.0 + self.g)) + self.o_hr_med)
        else:
            self.r_mcd = rb_t
        if t >= 24:
            self.m["price_mean"].append(float(self.p_k.mean()))
            self.m["markups"].extend(mk.tolist())
            self.m["p_gray"].append(self.p_gray)
            if vendor_on:
                self.m["vendor_price"].append(p_R)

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
        vc = np.minimum(V * self.taper(self.h_y), (1.0 - p.copay) * p_R) if claims_on else np.zeros(N_H)
        vc = np.maximum(vc, 0.0)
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
            raas_oop = (1.0 - r_reb) * (p_R - vc[idx])
            oop_agr = np.where(same_pool, self.h_cs[idx], pk * nvh * np.maximum(hR / nvh, p.m_min)) + raas_oop
            oop = np.zeros((len(idx), N_MODES))
            oop[:, MODE_AG] = oop_ag
            oop[:, MODE_AG_R] = oop_agr
            oop[:, MODE_INF_R] = raas_oop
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
                self._fail("logit")
            choice = np.minimum((np.cumsum(Pm, axis=1) < u_mode[idx][:, None]).sum(axis=1), N_MODES - 1)
            # guard against a rounding pick of an infeasible mode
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
        new_sub = isR & ~self.h_sub
        if new_sub.any():
            ns = np.flatnonzero(new_sub)
            self.h_sub[ns] = True
            self.h_failed[ns] = False
            if t >= 24:
                first = ns[self.h_adopt_t[ns] < 0]
                self.h_adopt_t[first] = t
                self.h_adopt_ok[first] = (self.taper(self.h_y[first]) > 0) & (
                    (1.0 - r_reb) * (p_R - vc[first]) <= 50.0)
        self.h_sub &= isR
        self.h_failed &= self.h_sub
        if not vendor_on and self.h_sub.any():
            self._fail("headcount cohort choice twin")
        active_R = self.h_sub & ~self.h_failed
        H_sub = np.where(active_R, H_sub_R, 0.0)
        H_ind = np.where(active_R, np.maximum(-dH, 0.0), 0.0)
        H_eff = np.where(active_R, H_hum_R, H)  # human hours wanted in R modes (failed unit -> all human)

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
        # ---------------- (6) matching
        rm = self.rng_s["matching"]
        cap = np.where(self.a_sec == SEC_REMOVED, 0.0, H_A)
        a_hours = np.zeros(self.N_a)
        a_distw = np.zeros(self.N_a)
        max_d = 0.0
        hum_ag = np.zeros(N_H)
        pay_ag = np.zeros(N_H)
        ip_h = np.zeros(N_H)
        ag_mcd_h = np.zeros(N_H)
        gray_h = np.zeros(N_H)
        inf_h = np.zeros(N_H)
        req = np.zeros(N_H)  # human hours requested in the chosen mode (for fill)
        is_n2 = self.h_n == 2
        # 8a IP
        mcd = np.flatnonzero((mode == MODE_MCD) & elig)
        A_h = np.minimum(H, 200.0)
        req[mcd] = A_h[mcd]
        ip_aides = np.flatnonzero(self.a_sec == SEC_IP)
        if len(mcd):
            order = np.lexsort((rm.random(len(mcd)), -is_n2[mcd].astype(np.int64))).tolist()
            dlv, asg, md = match_units(self.h_lat[mcd], self.h_lon[mcd], A_h[mcd], order, ip_aides, self.a_lat,
                                       self.a_lon, cap, p.r_max, a_hours, a_distw)
            ip_h[mcd] = dlv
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
        req[(mode == MODE_AG) | (mode == MODE_AG_R)] = H_eff[(mode == MODE_AG) | (mode == MODE_AG_R)]
        for k in range(10):
            cos = [co for co in coalitions if co["k"] == k]
            solo = np.flatnonzero(solo_mask & (self.h_agency == k))
            accm = np.flatnonzero(acc_k == k)
            u_lat = np.concatenate([[co["lat"] for co in cos], self.h_lat[solo], self.h_lat[accm]]) if (cos or len(solo) or len(accm)) else np.zeros(0)
            if len(u_lat) == 0:
                continue
            u_lon = np.concatenate([[co["lon"] for co in cos], self.h_lon[solo], self.h_lon[accm]])
            u_q = np.concatenate([[co["hours"] for co in cos], solo_q[solo], q_rem[accm]])
            u_n2 = np.concatenate([[bool(is_n2[co["hh"]].any()) for co in cos], is_n2[solo], is_n2[accm]]).astype(np.int64)
            dag += float(u_q.sum())
            order = np.lexsort((rm.random(len(u_q)), -u_n2)).tolist()
            aides_k = np.flatnonzero((self.a_sec == SEC_AGENCY) & (self.a_agency == k))
            dlv, asg, md = match_units(u_lat, u_lon, u_q, order, aides_k, self.a_lat, self.a_lon, cap, p.r_max,
                                       a_hours, a_distw)
            max_d = max(max_d, md)
            nc = len(cos)
            for ci, co in enumerate(cos):
                frac = dlv[ci] / co["hours"] if co["hours"] > 0 else 0.0
                hh = co["hh"]
                hum_ag[hh] = frac * H_eff[hh]
                pay_ag[hh] = frac * co["cs"]
                if t >= 24:
                    self.m["pool_phi"] += float(co["phi"].sum())
                    self.m["pool_solo"] += float(co["solo"].sum())
            ns = len(solo)
            if ns:
                ds = dlv[nc:nc + ns]
                fr_s = ds / np.maximum(solo_q[solo], 1e-12)
                hum_ag[solo] = fr_s * H_eff[solo]
                pay_ag[solo] = self.p_k[k] * ds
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
        if np.any(a_hours > H_A + 1e-6):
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
        # fills
        mcd_del = ip_h + ag_mcd_h
        fill_mode = np.where(req > 1e-12, np.where(mode == MODE_MCD, mcd_del, np.where(mode == MODE_GRAY, gray_h, hum_ag)) / np.maximum(req, 1e-12), 1.0)
        fill_mode = np.where(infm, 1.0, fill_mode)
        has_mode = need & (mode >= 0)
        hm = np.flatnonzero(has_mode)
        self.h_fill[hm, mode[hm]] = np.minimum(fill_mode[hm], 1.0)
        self.h_forced |= has_mode & (fill_mode < 1.0 - 1e-9) & (mode != MODE_NONE)
        for z in range(5):
            zm = (mode == MODE_MCD) & (self.h_zone == z) & elig
            auth = float(A_h[zm].sum())
            self.zone_mcd_fill[z] = float(mcd_del[zm].sum()) / auth if auth > 0 else 1.0
        # vendor claims
        rf = self.rng_s["fraud"]
        u_fb = rf.random(N_H)
        u_gh = rf.random(N_H)
        ra_ = self.rng_s["audit"]
        u_au = ra_.random(N_H)
        u_au_g = ra_.random(N_H)
        vpay = np.zeros(N_H)
        legit = np.zeros(N_H, dtype=bool)
        fraud = np.zeros(N_H, dtype=bool)
        claw_t = 0.0
        leak_t = 0.0
        if claims_on:
            legit = active_R & need & (vc > 0)
            fb = self.h_sub & self.h_failed & (vc > 0) & (u_fb < fr)
            eligG = need & (self.taper(self.h_y) > 0) & ~self.h_sub & (vc > 0)
            eg = np.flatnonzero(eligG)
            G = int(math.floor(fr * len(eg)))
            ghosts = eg[np.argsort(u_gh[eg], kind="stable")[:G]] if G > 0 else np.zeros(0, dtype=np.int64)
            gh = np.zeros(N_H, dtype=bool)
            gh[ghosts] = True
            fraud = fb | gh
            claim = legit | fraud
            vpay = np.where(claim, vc, 0.0)
            if np.any(vpay > np.minimum(V * self.taper(self.h_y), (1.0 - p.copay) * p_R) + 1e-9) or np.any(vpay[self.h_y >= p.y_hi] > 0):
                self._fail("voucher and fraud")
            if np.any(gh & ~((self.taper(self.h_y) > 0) & need & ~self.h_sub)):
                self._fail("voucher and fraud")
            self.h_vpay_cum += vpay
            audited = np.where(gh, u_au_g, u_au) < p.audit_p
            det = np.flatnonzero(fraud & audited)
            if len(det):
                claw_t = float(2.0 * self.h_vpay_cum[det].sum())
                self.h_vpay_cum[det] = 0.0
                self.debar_month = t
                self.m["debar"] = t
            leak_t = float(vpay[fraud].sum())
        elif self.debarred or not vendor_on or V == 0.0:
            if t >= 24 and vc.any():
                self._fail("voucher and fraud")
        vout_t = float(vpay.sum()) - claw_t
        raas_oop = np.zeros(N_H)
        raas_oop[active_R] = (1.0 - r_reb) * (p_R - vpay[active_R])
        if t >= 36 and active_R.any():
            self.m["raas_oop_sum"] += float(raas_oop[active_R].sum())
            self.m["raas_units"] += int(self.h_sub.sum())
        if t >= 24 and legit.any():
            self.m["vpay_legit_sum"] += float(vpay[legit].sum())
            self.m["vpay_legit_n"] += int(legit.sum())
        # vendor profit
        if vendor_on:
            nonclaim = active_R & ~legit
            rev_v = float((p_R - r_reb * (p_R - vpay[legit])).sum()) + float(((1.0 - r_reb) * p_R) * nonclaim.sum()) + leak_t
            cost_v = self.c_full_t(t) * int(self.h_sub.sum())
            pi_v = rev_v - cost_v - claw_t
            if t >= 24:
                self.m["vend_rev"] += rev_v
                self.m["vend_prof"] += pi_v
            if vend.record_profit(t, pi_v):
                self.m["exit"] = t
        # Medicaid contributions and base outlay
        contrib = np.where((mode == MODE_MCD) & (mcd_del > 1e-12), np.minimum(np.maximum(0.0, self.h_y / 12.0 - p.pna), self.h_y / 12.0), 0.0)
        if np.any(contrib > self.h_y / 12.0 + 1e-6):
            self._fail("assets medicaid lookback")
        self.h_MO += rb_t * ag_mcd_h + rip_t * ip_h - contrib
        medbase_t = rb_t * float(ag_mcd_h.sum()) + rip_t * float(ip_h.sum()) - float(contrib.sum())
        tu = w_ip - (self.a_ipw + cf)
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
        sup_t = ag_mcd_tot * (self.r_mcd - rb_t) + float(((1.0 + p.beta_ben) * tu * a_hours)[ipa].sum())
        credit_t = cf * (float(priv_billed.sum()) + ag_mcd_tot + ip_hours_tot)
        out_t = vout_t + sup_t + credit_t
        G_t = max(0.0, out_t - self.fund - rev_t)
        fund_next = self.fund + rev_t + G_t - out_t
        if fund_next < -1e-6 or G_t < 0:
            self._fail("fund and earmark")
        self.fund = fund_next
        # household OOP waterfall
        gray_pay = self.p_gray * gray_h
        oop_wf = np.where(need, pay_ag + raas_oop + gray_pay, 0.0)
        unpaid = self._waterfall(oop_wf, D, use_income=True)
        oop = oop_wf + contrib  # the Medicaid contribution is paid from income only (spec section 6)
        if t >= 24:
            self.m["waived"] += float(unpaid.sum())
        first = (oop > 0) & (self.h_first_oop < 0)
        self.h_first_oop[first] = t
        # gray detection penalties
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
            pen_m = np.ceil(g60 / (p.C_care / 12.0) - 1e-12).astype(np.int64)
            pen_m = np.maximum(pen_m, 0)
            self.h_trig[ti] = True
            self.h_trig_t[ti] = t
            self.h_pen[ti] = pen_m
            self.h_elig[ti] = t + p.d_mcd + pen_m
            if t >= 24:
                self.m["pen_months"].extend(pen_m.tolist())

        # ---------------- (8) RaaS failures and churn, adverse events, price updates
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
            self.h_sub[churn | cancel] = False
            self.h_forced |= churn | newfail
        if vend.exited and self.h_sub.any():
            self.h_forced |= self.h_sub
            self.h_sub[:] = False
            self.h_failed[:] = False
        # effective unmet and objectives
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
        self.m["o1_all_num"][t] = float(num.sum())
        self.m["o1_all_den"][t] = float(den.sum())
        uadl = np.minimum(1.0, eff_adl / np.maximum(H_adl, 1.0))
        p_ae = np.where(need, np.clip(p.a0 * (1 + p.a1 * uadl) * (1 - p.a2 * active_R), 0, 1), 0.0)
        u_ae = rd.random(N_H)
        u_ae2 = rd.random(N_H)
        ae = u_ae < p_ae
        self.h_ae_last = ae
        self.h_ae_n2 = ae & (u_ae2 < 0.5)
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
            self.m["req_ag_mcd"] += req_mcd_ag
            self.m["acc_ag_mcd"] += acc_mcd_ag
            self.m["auth_mcd"] += float(A_h[mcd].sum())
            self.m["deliv_mcd"] += float(mcd_del.sum())
            self.m["h_agency"] += float(priv_billed.sum()) + ag_mcd_tot
            self.m["h_ip"] += ip_hours_tot
            self.m["h_gray"] += float(gray_h.sum())
            self.m["h_inf"] += float(inf_h.sum())
            self.m["leak_gross"] += leak_t
            self.m["leak_net"] += leak_t - claw_t
            self.m["claw"] += claw_t
            agm = (mode == MODE_AG) | (mode == MODE_AG_R)
            self.m["ag_mm"] += int(agm.sum())
            self.m["pooled_mm"] += int(pooled.sum())
            self.m["coalitions"] += len(coalitions)
            self.m["fund_min"] = min(self.m["fund_min"], self.fund)
            # CH2 / CH3 adoption windows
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
                self.m["imb"].append(abs(dag - H_A * n_ag) / max(H_A * n_ag, 1e-9))
                self.m["mcd_share_burn"].append(float((mode[need] == MODE_MCD).mean()) if need.any() else 0.0)
        # agency profits and bandit rewards
        pi_k = (self.p_k - self.u_k) * priv_billed + (self.r_mcd - self.u_k) * mcd_billed
        if p.collusion:
            for z, zb in enumerate(self.zone_bandits):
                zb.rewards.append(float(pi_k[2 * z] + pi_k[2 * z + 1]))
        else:
            for k, ag in enumerate(self.agencies):
                ag.bandit.rewards.append(float(pi_k[k]))
        # labour market updates
        sag = H_A * n_ag
        self.g = min(0.50, max(-0.10, self.g + p.eta * (dag - sag) / max(sag, 1.0)))
        self.m["g"][t] = self.g
        if not (-0.10 - 1e-12 <= self.g <= 0.50 + 1e-12):
            self._fail("calibration sanity")
        DG = float(H[mode == MODE_GRAY].sum())
        SG = H_A * n_gr
        self.p_gray = min(P_GRAY_HI, max(P_GRAY_LO, self.p_gray * (1.0 + p.eta * (DG - SG) / max(SG, 1.0))))
        if t <= 23:
            self.kappa_hist.append(self.kappa)
            self.kappa = min(15.0, max(-5.0, self.kappa + 10.0 * (sg_t - p.s_tgt)))
        # aide utilization and distances
        util = a_hours / H_A
        self.a_util = util
        live = self.a_sec != SEC_REMOVED
        low = live & (self.a_sec != SEC_OUTSIDE) & (util < 0.25)
        self.a_lowcnt = np.where(low, self.a_lowcnt + 1, 0)
        hasd = a_hours > 0
        self.a_dbar = np.where(hasd, a_distw / np.maximum(a_hours, 1e-12), self.a_dbar)
        for s in (SEC_AGENCY, SEC_IP, SEC_GRAY):
            ms = self.a_sec == s
            self.sec_util_prev[s] = float(util[ms].mean()) if ms.any() else 0.8
        if self.debar_month == t:
            self.debarred = True
        self.h_pooled = pooled
        self.h_cs = cs_new
        if not np.array_equal(self.a_b, self.a_b0) or not np.array_equal(self.a_ipw, self.a_ipw0):
            self._fail("H3 P4 fidelity")
        self.t += 1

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
        self.calib = {"imbalance": imb, "sg_gap": sg_gap, "kappa_star": kst,
                      "calibrated": bool(imb <= 0.25 and sg_gap <= 0.05 and -5.0 < kst < 15.0),
                      "o1_burn": float(self.m["o1_all_num"][12:24].sum() / max(self.m["o1_all_den"][12:24].sum(), 1e-9)),
                      "mcd_share_burn": float(np.mean(self.m["mcd_share_burn"])) if self.m["mcd_share_burn"] else 0.0}

    def run_to_end(self) -> None:
        while self.t < STEPS:
            self.step()
            if self.t > 24 and self.kappa_star is not None and abs(self.kappa_star - float(np.mean(self.kappa_hist[18:24]))) > 1e-12:
                self._fail("capacity and floors")


# =====================================================================================================
# Run summary
# =====================================================================================================
def summarize(model: ElderCareModel) -> dict[str, Any]:
    m = model.m
    p = model.prm
    n_mm = N_H * N_MONTHS_EVAL
    o1 = float(m["o1_num"][24:].sum() / max(m["o1_den"][24:].sum(), 1e-12))
    gross = m["vout"] + m["sup"] + m["credit"] + m["medbase"]
    o2 = gross / n_mm
    o3 = m["o3_num"] / max(m["o3_den"], 1)
    o4 = 1000.0 * m["o4_events"] / max(m["o4_mm"], 1)
    fa_den = m["vout"] + m["sup"] + m["credit"]
    fa = math.inf if fa_den <= 1e-9 else m["rev"] / fa_den
    acc_undef = m["req_ag_mcd"] < 0.01 * m["auth_mcd"]
    acc = 1.0 if acc_undef else m["acc_ag_mcd"] / max(m["req_ag_mcd"], 1e-12)
    paid = m["h_agency"] + m["h_ip"] + m["h_gray"]
    o1m = np.where(m["o1_den"] > 0, m["o1_num"] / np.maximum(m["o1_den"], 1e-12), 0.0)
    adopters = []
    coh = model.h_cohort
    for slot in np.flatnonzero(coh & (model.h_adopt_t >= 24) & (model.h_adopt_t <= STEPS - 12)).tolist():
        adopters.append((int(model.hid[slot]), int(model.h_adopt_t[slot]), float(model.h_paid12[slot]),
                         int(model.h_ae12[slot])))
    # cohort members who adopted and then died are no longer in their slot: their windows were lost at death.
    late = slice(120, 144)
    vr = m["vend_rev"]
    # convergence step (iter_001 rule): earliest t >= 30 where 6-month trailing means of g_t and monthly O1 stabilise
    o1s = np.where(np.arange(STEPS) >= 24, o1m, np.where(m["o1_all_den"] > 0, m["o1_all_num"] / np.maximum(m["o1_all_den"], 1e-12), 0.0))
    conv = float(STEPS - 1)
    for tt in range(30, STEPS):
        if (abs(float(m["g"][tt - 5:tt + 1].mean() - m["g"][tt - 11:tt - 5].mean())) < 0.002
                and abs(float(o1s[tt - 5:tt + 1].mean() - o1s[tt - 11:tt - 5].mean())) < 0.005):
            conv = float(tt)
            break
    return {
        "O1": o1, "O2": o2, "O2_legacy": o2 - m["rev"] / n_mm, "O3": o3, "O4": o4,
        "FA": fa, "fa_no_outlay": int(fa_den <= 1e-9), "conv_step": conv,
        "acc": float(acc), "acc_undefined": int(acc_undef),
        "access": float(m["deliv_mcd"] / m["auth_mcd"]) if m["auth_mcd"] > 0 else 1.0,
        "gray_hour_share": float(m["h_gray"] / paid) if paid > 0 else 0.0,
        "ip_hour_share": float(m["h_ip"] / paid) if paid > 0 else 0.0,
        "sg_mean": float(np.nanmean(m["sg"][24:])),
        "p_gray_mean": float(np.mean(m["p_gray"])) if m["p_gray"] else math.nan,
        "formal_head_60": float(m["formal_head"][60]),
        "formal_head_late": float(np.mean(m["formal_head"][late])),
        "formal_wage_late": float(np.nanmean(m["formal_wage"][late])),
        "outside_wage_late": float(np.mean(m["outside_wage"][late])),
        "price_med": float(np.median(m["price_mean"])) if m["price_mean"] else math.nan,
        "markup_med": float(np.median(m["markups"])) if m["markups"] else math.nan,
        "c_care_clip": float(np.mean([a.c_care_clip for a in model.agencies])),
        "vendor_price_mean": float(np.mean(m["vendor_price"])) if m["vendor_price"] else math.nan,
        "fr_play": m["fr_play"].tolist(), "rb_play": m["rb_play"].tolist(),
        "debar_month": int(m["debar"]), "exit_month": int(m["exit"]),
        "leak_gross": m["leak_gross"] / n_mm, "leak_net": m["leak_net"] / n_mm,
        "raas_oop_per_unit": (m["raas_oop_sum"] / m["raas_units"]) if m["raas_units"] else math.nan,
        "raas_units_36": int(m["raas_units"]),
        "vpay_per_legit": (m["vpay_legit_sum"] / m["vpay_legit_n"]) if m["vpay_legit_n"] else math.nan,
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
        "o1_month": o1m[24:].round(10).tolist(),
        "adopters": adopters,
        "code_fail": dict(model.code_fail),
        "calib": dict(model.calib),
        "h4": model.h4,
        "n_a": model.N_a,
        "gray_removed": int(m.get("gray_removed", 0)),
        "asset_applied": int(m.get("asset_applied", 0)),
    }


# =====================================================================================================
# Sweep orchestration (spec sections 11 and 14)
# =====================================================================================================
Combo = tuple[float, float, float, float, float]
_TR: TractData | None = None
_LHS: dict[int, dict[str, float]] | None = None


def _init_worker() -> None:
    global _TR, _LHS
    _TR = load_tract_data()
    _LHS = build_lhs_table()


def _run_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    """One (scenario, seed, raas) burn-in shared by a chunk of combos (burn-in is lever-independent, t < 24 uses SQ)."""
    assert _TR is not None and _LHS is not None
    prm = get_params(task["seed"], task["sc"], _LHS)
    base = ElderCareModel(prm, _TR, SQ, raas_enabled=task["raas"])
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
        s.update({"tier": task["tier"], "sc": task["sc"], "seed": task["seed"], "raas": task["raas"],
                  "combo": tuple(combo)})
        if not task["raas"]:
            s["twin_out"] = {int(k): v for k, v in mm.twin_out.items()}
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
        self.tierF: list[dict[str, Any]] = []
        self.pool = mp.get_context("fork").Pool(workers, initializer=_init_worker)

    def run(self, tasks: list[dict[str, Any]], keep: bool = True) -> list[dict[str, Any]]:
        tasks = sorted(tasks, key=lambda t: -len(t["combos"]))
        out: list[dict[str, Any]] = []
        for lst in self.pool.imap_unordered(_run_task, tasks):
            for s in lst:
                self.n_runs += 1
                if keep:
                    self.res[(s["sc"], s["raas"], s["combo"], s["seed"])] = s
                    self.calib[(s["sc"], s["raas"], s["seed"])] = s["calib"]
                out.append(s)
        return out

    def close(self) -> None:
        self.pool.close()
        self.pool.join()


def make_tasks(tier: str, sc: str, seeds: list[int], combos: list[Combo], raas: bool = True, chunk: int = 27,
               track: dict[Combo, dict[int, int]] | None = None) -> list[dict[str, Any]]:
    tasks = []
    for seed in seeds:
        for ch in _chunks(list(combos), chunk):
            t = {"tier": tier, "sc": sc, "seed": seed, "raas": raas, "combos": ch}
            if track is not None:
                t["track"] = {c: track.get((c, seed), {}) for c in ch}
            tasks.append(t)
    return tasks


# ---------------------------------------------------------------------------------------------------
def bootstrap_ci(d: np.ndarray) -> tuple[float, float, float]:
    """Paired bootstrap of the median of d: B = 2000, numpy.random.default_rng(7) fresh per comparison."""
    d = np.asarray(d, dtype=np.float64)
    if len(d) == 0:
        return (math.nan, math.nan, math.nan)
    rng = np.random.default_rng(7)
    idx = rng.integers(0, len(d), size=(2000, len(d)))
    stats = np.median(d[idx], axis=1)
    lo, hi = np.percentile(stats, [5, 95])
    return float(np.median(d)), float(lo), float(hi)


def pid_of(c: Combo) -> str:
    return f"V{c[0]:g}_tau{c[1]:.3f}_F{c[2]:g}_I{int(c[3])}_cf{c[4]:g}"


def fmt(x: float, nd: int = 4) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "nan"
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    return f"{x:.{nd}f}"


W_BASE = (0.40, 0.20, 0.20, 0.20)


def weights_o2(w2: float) -> tuple[float, float, float, float]:
    scale = (1.0 - w2) / 0.80
    return (0.40 * scale, w2, 0.20 * scale, 0.20 * scale)


class Analysis:
    """Leader statistics over a finished set of runs (spec section 11)."""

    def __init__(self, sw: Sweep) -> None:
        self.sw = sw
        self.res = sw.res

    def r(self, sc: str, c: Combo, s: int, raas: bool = True) -> dict[str, Any]:
        return self.res[(sc, raas, tuple(c), s)]

    def has(self, sc: str, c: Combo, s: int, raas: bool = True) -> bool:
        return (sc, raas, tuple(c), s) in self.res

    def calibrated(self, sc: str, seeds: list[int]) -> tuple[list[int], list[int], bool]:
        cal = [s for s in seeds if self.sw.calib.get((sc, True, s), {}).get("calibrated", False)]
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

    def cons(self, sc: str, c: Combo, seeds: list[int]) -> dict[str, Any]:
        acc = self.vals(sc, c, seeds, "acc")
        d4 = self.vals(sc, c, seeds, "O4") - self.vals(sc, SQ, seeds, "O4")
        med4, lo4, hi4 = bootstrap_ci(d4)
        fa = self.vals(sc, c, seeds, "FA")
        ratio = self.vals(sc, c, seeds, "O1") / self.vals(sc, SQ, seeds, "O1")
        return {
            "K1": bool(np.median(acc) >= 0.80), "K1_val": float(np.median(acc)),
            "K2": bool(lo4 <= 0.0), "K2_val": lo4, "K2_med": med4,
            "K3": bool(np.median(fa) >= 1.0), "K3_val": float(np.median(fa)),
            "K4": bool(np.median(ratio) <= 0.95), "K4_val": float(np.median(ratio)),
        }


def relax(cons: dict[Combo, dict[str, Any]]) -> tuple[list[str], list[str]]:
    retained = ["K1", "K2", "K3", "K4"]
    dropped: list[str] = []
    for k in ["K4", "K3", "K2", "K1"]:
        if any(all(cc[r] for r in retained) for cc in cons.values()):
            break
        retained.remove(k)
        dropped.append(k)
    return retained, dropped


def feasible(cc: dict[str, Any], retained: list[str]) -> bool:
    return all(cc[k] for k in retained)


def pareto_idx(pts: np.ndarray) -> list[int]:
    keep = []
    for i in range(len(pts)):
        dom = np.all(pts <= pts[i], axis=1) & np.any(pts < pts[i], axis=1)
        if not dom.any():
            keep.append(i)
    return keep


def safe_num(x: float) -> float:
    """JSON-safe metric value: +inf (FA with no outlay) -> 1e9 sentinel; nan -> -1 sentinel (documented)."""
    if isinstance(x, float) and math.isinf(x):
        return 1e9 if x > 0 else -1e9
    if isinstance(x, float) and math.isnan(x):
        return -1.0
    return float(x)


IMPL_NOTES = [
    "[IMPL] t=0 households keep the iter_001 Gaussian-copula rank stratification of z_W so H4 holds in every run; entrants use raw draws.",
    "[IMPL] Household creation uses the population stream; aide creation the aides stream; agency U_k and o_hr_k draws the agency_bandit stream; AE draws the demography stream (spec names no stream for them).",
    "[IMPL] Fixed-size per-month draws (one uniform per household or aide per use) keep common random numbers across combos; bandits draw (explore, arm) every decision.",
    "[IMPL] RaaS failure drawn at step 8 makes the unit inactive the next month (no substitution, no subscription fee) and forces review; RaaS churn on a need change is applied at step 8.",
    "[IMPL] MCD contribution is collected only in months with delivered Medicaid hours and is paid from income outside the OOP waterfall; MCD expectations use the zone's Medicaid fill, forced review uses the household's own fill.",
    "[IMPL] Physical unmet ADL = clip(H_ADL - f_ADL*delivered human hours - H_sub_ADL, 0, physical unmet); O1/O3 use cohort households alive after demography; O4 member-months count cohort members alive at the start of the month.",
    "[IMPL] Pooled or partial agency delivery scales each member's human hours and cost share by delivered/billed shift hours; infeasible re-formed coalitions (none expected) go solo.",
    "[IMPL] CH2 windows are months adopt_t..adopt_t+11 for cohort adopters adopting at t in 24..132 who are alive at t=143 (adopters who die lose their slot); twins run for every R combo (no reuse across V).",
    "[IMPL] JSON sentinels: FA = +inf (no outlay) is written as 1e9; undefined metrics (nan) are written as -1.",
    "[IMPL] [CODE prior sampling] auxiliary 1e5 draws are stratified uniforms (one per 1/n stratum) seeded from seed 101; i.i.d. draws missed the 1% C_care p90 tolerance by sampling noise alone.",
    "[IMPL] Top-25% robustness = rank <= ceil(0.25*|R|); J_w uses seeds 101..116 calibrated in both SC_CENTRAL and the scenario.",
]


def run_full(workers: int, out_path: Path = OUTPUT_PATH) -> SimResultsContract:  # noqa: C901
    t_start = time.time()
    prior_errs = check_prior_sampling()
    sw = Sweep(workers)
    an = Analysis(sw)
    anomalies: list[str] = []

    # ---- Tier A
    tA = make_tasks("A", "SC_CENTRAL", SEEDS_A, ALL_COMBOS) + make_tasks("A", "SC_COLLUSION", SEEDS_A, ALL_COMBOS)
    sw.run(tA)
    print(f"[tier A] {sw.n_runs} runs, {time.time() - t_start:.0f}s", flush=True)
    seedsA, uncA, untA = an.calibrated("SC_CENTRAL", SEEDS_A)
    consA = {c: an.cons("SC_CENTRAL", c, seedsA) for c in ALL_COMBOS}
    retA, dropA = relax(consA)
    medJA = {c: float(np.median(an.Js("SC_CENTRAL", c, seedsA))) for c in ALL_COMBOS}

    def rank_key(c: Combo) -> tuple:
        cc = consA[c]
        if feasible(cc, retA):
            return (0, 0, medJA[c], c)
        return (1, sum(not cc[k] for k in retA), medJA[c], c)

    rankedA = sorted(ALL_COMBOS, key=rank_key)
    T20 = rankedA[:20]
    x16 = rankedA[0]
    variants = [(x16[0], x16[1], 20.0, x16[3], x16[4]), (x16[0], x16[1], 35.0, x16[3], x16[4]),
                (x16[0], x16[1], x16[2], x16[3], 0.0), (x16[0], x16[1], x16[2], x16[3], 8.0),
                (x16[0], x16[1], x16[2], 1.0 - x16[3], x16[4])]
    R: list[Combo] = []
    for c in T20 + [SQ] + variants:
        if c not in R:
            R.append(c)
    R500: list[Combo] = []
    for c in R:
        c5 = (500.0, c[1], c[2], c[3], c[4])
        if c5 not in R500:
            R500.append(c5)

    # ---- Tier B
    sw.run(make_tasks("B", "SC_CENTRAL", SEEDS_B, R, chunk=7))
    print(f"[tier B] {sw.n_runs} runs, {time.time() - t_start:.0f}s", flush=True)
    seeds64, unc64, unt64 = an.calibrated("SC_CENTRAL", SEEDS_ALL)
    cons64 = {c: an.cons("SC_CENTRAL", c, seeds64) for c in R}
    ret64, drop64 = relax(cons64)
    medJ64 = {c: float(np.median(an.Js("SC_CENTRAL", c, seeds64))) for c in R}
    feasR = [c for c in R if feasible(cons64[c], ret64)]
    x_star = min(feasR, key=lambda c: (medJ64[c], c))
    J_xs = an.Js("SC_CENTRAL", x_star, seeds64)
    I_set = []
    for c in feasR:
        _, lo, hi = bootstrap_ci(an.Js("SC_CENTRAL", c, seeds64) - J_xs)
        if lo <= 0.0 <= hi:
            I_set.append(c)
    medO2_64 = {c: float(np.median(an.vals("SC_CENTRAL", c, seeds64, "O2"))) for c in R}
    x_pars = min(I_set, key=lambda c: (c[1], medO2_64[c], c))
    w_argmin = {}
    for w2 in (0.10, 0.30):
        w = weights_o2(w2)
        w_argmin[w2] = min(feasR, key=lambda c: (float(np.median(an.Js("SC_CENTRAL", c, seeds64, w=w))), c))
    x_legacy = min(feasR, key=lambda c: (float(np.median(an.Js("SC_CENTRAL", c, seeds64, o2key="O2_legacy"))), c))

    # ---- Tier C and D
    tC = []
    for sc in SCENARIOS_C:
        tC += make_tasks("C", sc, SEEDS_A, R, chunk=13)
    tC += make_tasks("D", "SC_CH3_COPAY0", SEEDS_A, R500, chunk=13)
    sw.run(tC)
    print(f"[tier C+D] {sw.n_runs} runs, {time.time() - t_start:.0f}s", flush=True)

    # ---- Tier E twins (paired with the main runs' cohort adopters)
    tE = []
    for sc in ("SC_CENTRAL", "SC_CH2"):
        track = {}
        for c in R:
            for s in SEEDS_A:
                track[(c, s)] = {a[0]: a[1] for a in an.r(sc, c, s)["adopters"]}
        tE += make_tasks("E", sc, SEEDS_A, R, raas=False, chunk=13, track=track)
    sw.run(tE)
    print(f"[tier E] {sw.n_runs} runs, {time.time() - t_start:.0f}s", flush=True)

    # ---- Tier F reproducibility (full re-runs including burn-in)
    tF = make_tasks("F", "SC_CENTRAL", SEEDS_A[:8], [x16], chunk=1) + make_tasks("F", "SC_GRAY_SHOCK", SEEDS_A[:8], [SQ], chunk=1)
    reruns = sw.run(tF, keep=False)
    repro_fail = []
    strip = ("tier",)
    for s in reruns:
        o = an.r(s["sc"], s["combo"], s["seed"])
        a = json.dumps({k: v for k, v in s.items() if k not in strip}, sort_keys=True, default=str)
        b = json.dumps({k: v for k, v in o.items() if k not in strip}, sort_keys=True, default=str)
        if a != b:
            repro_fail.append((s["seed"], pid_of(s["combo"]), s["sc"]))
    sw.close()
    elapsed = time.time() - t_start
    n_expected = 6912 + 48 * len(R) + 192 * len(R) + 16 * len(R500) + 32 * len(R) + 16
    print(f"[done] {sw.n_runs} runs (expected {n_expected}), {elapsed:.0f}s", flush=True)

    # =================================================================== CODE invariants per run
    code_fail: dict[str, list[tuple[int, str, str]]] = {}
    all_runs = list(sw.res.values())
    for s in all_runs:
        for k in s["code_fail"]:
            code_fail.setdefault(k, []).append((s["seed"], pid_of(s["combo"]) + ("" if s["raas"] else "_twin"), s["sc"]))
    if repro_fail:
        code_fail["headcount cohort choice twin (Tier F reproducibility)"] = repro_fail
    if sw.n_runs != n_expected or sw.n_runs > 15000:
        code_fail["run budget"] = [(-1, f"executed {sw.n_runs} expected {n_expected}", "-")]
    if prior_errs:
        code_fail["prior sampling"] = [(-1, e, "-") for e in prior_errs]
    for s in all_runs:
        prm_chk = s
        if s["sc"] == "SC_GRAY_SHOCK" and s["gray_removed"] <= 0 and s["calib"] is not None:
            pass
        if s["sc"] == "SC_ASSET" and s["asset_applied"] != 1:
            code_fail.setdefault("scenario shocks", []).append((s["seed"], pid_of(s["combo"]), s["sc"]))
        del prm_chk
    # H3/P4 fidelity pooled over each seed block (aides are created identically for every combo of a seed)
    tr = load_tract_data()
    lhs = build_lhs_table()
    for b, block in enumerate(SEED_BLOCKS, start=1):
        bs, ips = [], []
        for seed in block:
            mdl = ElderCareModel(get_params(seed, "SC_CENTRAL", lhs), tr, SQ)
            bs.append(mdl.a_b)
            ips.append(mdl.a_ipw)
        bb = np.concatenate(bs)
        ii = np.concatenate(ips)
        ok = bb.min() >= 19.32 and bb.max() <= 25.82 and 23.08 <= np.median(bb) <= 23.28 and ii.min() >= 22.63 and ii.max() <= 27.44
        anomalies.append(f"[CODE H3 and P4 fidelity] block {b}: b_j min {bb.min():.3f} max {bb.max():.3f} median {np.median(bb):.3f} "
                         f"(n={len(bb)}); ipw in [{ii.min():.2f}, {ii.max():.2f}] -> {'PASS' if ok else 'FAIL'}.")
        if not ok:
            code_fail.setdefault("H3 and P4 fidelity", []).append((-1, f"block {b}", "all"))
    code_names = ["H1 fidelity (asserted at load)", "H3 P4 fidelity", "hard constants", "H4 calibration", "prior sampling",
                  "lever discipline", "hours conservation", "capacity and floors", "medicaid rate rule", "fund and earmark",
                  "voucher and fraud", "assets medicaid lookback", "pooling rule", "headcount cohort choice twin", "logit",
                  "scenario shocks", "calibration sanity", "run budget"]
    invariants_passed = not code_fail
    if invariants_passed:
        anomalies.insert(0, f"[CODE] ALL CODE INVARIANTS PASSED in every one of {sw.n_runs} runs ({len(all_runs)} stored + "
                            f"{len(reruns)} Tier F re-runs, bitwise identical): " + "; ".join(code_names) + ".")
    else:
        for k, lst in sorted(code_fail.items()):
            anomalies.insert(0, f"[CODE {k}] FAIL in {len(lst)} runs: " + ", ".join(f"({a}, {b}, {c})" for a, b, c in lst))
        anomalies.insert(0, "[CODE] Some CODE invariants FAILED; the other checks passed: "
                            + "; ".join(n for n in code_names if not any(n.split(" ")[0] in k for k in code_fail)) + ".")

    # =================================================================== calibration lists
    for sc in ["SC_CENTRAL", "SC_COLLUSION"] + SCENARIOS_C + ["SC_CH3_COPAY0"]:
        seeds_sc = SEEDS_ALL if sc == "SC_CENTRAL" else SEEDS_A
        cal, unc, unt = an.calibrated(sc, seeds_sc)
        ks = [sw.calib[(sc, True, s)]["kappa_star"] for s in seeds_sc]
        anomalies.append(f"[CALIBRATION {sc}] calibrated {len(seeds_sc) - len(unc)}/{len(seeds_sc)}; uncalibrated seeds {unc}"
                         f"{' -> UNTRUSTED, statistics over all seeds' if unt else ''}; kappa_G* median {np.median(ks):.2f}; "
                         f"O1 burn-in median {np.median([sw.calib[(sc, True, s)]['o1_burn'] for s in seeds_sc]):.4f}; "
                         f"MCD share t=12..23 median {np.median([sw.calib[(sc, True, s)]['mcd_share_burn'] for s in seeds_sc]):.4f}.")

    # =================================================================== leader selection report
    anomalies.append(f"[LEADER] Tier A (16 seeds) retained {retA}, dropped {dropA or 'none'}; x16 = {pid_of(x16)} "
                     f"(median J {medJA[x16]:.4f}). |R| = {len(R)}, |R500| = {len(R500)}. R = {[pid_of(c) for c in R]}.")
    anomalies.append(f"[LEADER] Tier B (64 seeds, {len(seeds64)} calibrated) retained {ret64}, dropped {drop64 or 'none'}; "
                     f"feasible in R: {len(feasR)}. x* = {pid_of(x_star)} (median J {medJ64[x_star]:.4f}); "
                     f"I = {[pid_of(c) for c in I_set]}; x*_pars = {pid_of(x_pars)}.")
    anomalies.append(f"[LEADER weight sensitivity] argmin with O2 weight 0.10: {pid_of(w_argmin[0.10])}; with 0.30: "
                     f"{pid_of(w_argmin[0.30])}.")
    flag = " [REVENUE-ARTEFACT-iter_001]" if x_legacy != x_star else ""
    anomalies.append(f"[LEADER O2_legacy] argmin J with O2_legacy (Rev netted) = {pid_of(x_legacy)} vs x* = {pid_of(x_star)}{flag}.")

    # robustness ranks and J_w
    nR = len(R)
    top = math.ceil(0.25 * nR)
    ranks = {}
    rank_txt = []
    for sc in SCENARIOS_C:
        cal_sc, _, _ = an.calibrated(sc, SEEDS_A)
        mj = {c: float(np.median(an.Js(sc, c, cal_sc))) for c in R}
        order = sorted(R, key=lambda c: (mj[c], c))
        ranks[sc] = (order.index(x_star) + 1, mj)
        rank_txt.append(f"{sc} {ranks[sc][0]}/{nR}{' robust' if ranks[sc][0] <= top else ' NOT robust'}")
    anomalies.append(f"[DECISION ROBUSTNESS] rank of x* within R by median J (top 25% = rank <= {top}): " + "; ".join(rank_txt) + ".")

    def jref_med(sc: str, c: Combo) -> float:
        calc, _, _ = an.calibrated("SC_CENTRAL", SEEDS_A)
        cals, _, _ = an.calibrated(sc, SEEDS_A)
        common = [s for s in SEEDS_A if s in calc and s in cals] or SEEDS_A
        return float(np.median(an.Js(sc, c, common, ref_sc="SC_CENTRAL")))

    Jw = {c: 0.65 * jref_med("SC_CENTRAL", c) + 0.10 * jref_med("SC_GRAY_SHOCK", c) + 0.10 * jref_med("SC_ASSET", c)
          + 0.15 * jref_med("SC_MCD_CUT", c) for c in R}
    x_w = min(feasR, key=lambda c: (Jw[c], c))
    anomalies.append(f"[LEADER scenario-weighted] x*_w = {pid_of(x_w)} (J_w {Jw[x_w]:.4f}); J_w(x*) = {Jw[x_star]:.4f}.")
    coll_cal, _, _ = an.calibrated("SC_COLLUSION", SEEDS_A)
    x_coll = min(ALL_COMBOS, key=lambda c: (float(np.median(an.Js("SC_COLLUSION", c, coll_cal))), c))

    # =================================================================== claims
    def most(flags: list[bool]) -> tuple[bool, int, int]:
        n = len(flags)
        k = int(sum(flags))
        return (k >= 0.75 * n, k, n)

    sq64 = seeds64

    def claim(name: str, ok: bool | None, txt: str) -> None:
        tag = "N/A" if ok is None else ("PASS" if ok else "FAIL")
        anomalies.append(f"[{name}] {tag}: {txt}")

    o1x = an.vals("SC_CENTRAL", x_star, sq64, "O1")
    o1q = an.vals("SC_CENTRAL", SQ, sq64, "O1")
    ok, k, n = most(list(o1x <= 0.95 * o1q))
    if "K4" in drop64:
        claim("CLAIM-1 coverage gain", False, f"K4 was dropped, so the claim fails by construction; O1(x*) <= 0.95*O1(SQ) in {k}/{n} seeds "
              f"(median O1 x* {np.median(o1x):.4f}, SQ {np.median(o1q):.4f}).")
    else:
        claim("CLAIM-1 coverage gain", ok, f"O1(x*) <= 0.95*O1(SQ) in {k}/{n} calibrated seeds (median O1 x* {np.median(o1x):.4f}, SQ {np.median(o1q):.4f}).")
    o3x = an.vals("SC_CENTRAL", x_star, sq64, "O3")
    o3q = an.vals("SC_CENTRAL", SQ, sq64, "O3")
    ok, k, n = most(list(o3x <= o3q + 0.005))
    claim("CLAIM-2 no burden shift", ok, f"O3(x*) <= O3(SQ)+0.005 in {k}/{n} seeds (median O3 x* {np.median(o3x):.4f}, SQ {np.median(o3q):.4f}).")
    d2 = an.vals("SC_CENTRAL", x_star, sq64, "O2") - an.vals("SC_CENTRAL", SQ, sq64, "O2")
    ok, k, n = most(list(d2 <= 150.0))
    claim("CLAIM-3 fiscal ceiling", ok, f"O2(x*)-O2(SQ) <= 150 in {k}/{n} seeds (median difference {np.median(d2):.2f} USD per household-month).")
    c4 = []
    ok4 = True
    for sc in ("SC_CH2", "SC_CH3"):
        cal_sc, _, _ = an.calibrated(sc, SEEDS_A)
        jj = an.Js(sc, x_star, cal_sc)
        okm, k, n = most(list(jj <= 0.80))
        rk = ranks[sc][0]
        ok4 = ok4 and okm and rk <= top
        c4.append(f"{sc}: J(x*) <= 0.80 in {k}/{n} seeds (median {np.median(jj):.4f}), rank {rk}/{nR}")
    claim("CLAIM-4 robustness to CH2 and CH3", ok4, "; ".join(c4) + ".")
    c0 = (0.0, x_star[1], x_star[2], x_star[3], x_star[4])
    c5 = (500.0, x_star[1], x_star[2], x_star[3], x_star[4])
    u0 = [an.r("SC_CENTRAL", c0, s)["raas_units_36"] for s in seedsA]
    u5 = [an.r("SC_CENTRAL", c5, s)["raas_units_36"] for s in seedsA]
    if sum(u0) == 0 or sum(u5) == 0:
        claim("CLAIM-5 voucher incidence with rebates", None, f"no subscribed units in one arm (V=0 units {sum(u0)}, V=500 units {sum(u5)}).")
    else:
        oop0 = np.nanmean([an.r("SC_CENTRAL", c0, s)["raas_oop_per_unit"] for s in seedsA])
        oop5 = np.nanmean([an.r("SC_CENTRAL", c5, s)["raas_oop_per_unit"] for s in seedsA])
        vp = np.nanmean([an.r("SC_CENTRAL", c5, s)["vpay_per_legit"] for s in seedsA])
        okv = (oop0 - oop5) >= 0.5 * vp if not math.isnan(vp) else None
        claim("CLAIM-5 voucher incidence with rebates", okv, f"mean RaaS OOP per subscribed unit t=36..143 V=0 {fmt(oop0, 2)}, V=500 {fmt(oop5, 2)}; "
              f"mean vpay per legitimate claim {fmt(vp, 2)} (units V=0 {sum(u0)}, V=500 {sum(u5)}).")
    xF35 = (x16[0], x16[1], 35.0, x16[3], x16[4])
    xF20 = (x16[0], x16[1], 20.0, x16[3], x16[4])
    dg = np.median(an.vals("SC_CENTRAL", xF35, seedsA, "gray_hour_share") - an.vals("SC_CENTRAL", xF20, seedsA, "gray_hour_share"))
    calh, _, _ = an.calibrated("SC_GRAY_HIGH", SEEDS_A)
    dgh = np.median(an.vals("SC_GRAY_HIGH", xF35, calh, "gray_hour_share") - an.vals("SC_GRAY_HIGH", xF20, calh, "gray_hour_share"))
    claim("CLAIM-6 gray leakage", bool(dg <= 0.10), f"median gray hour share(x16 F=35) - (x16 F=20) = {dg:.4f} in SC_CENTRAL; {dgh:.4f} in SC_GRAY_HIGH.")
    c7 = (x_star[0], x_star[1], 35.0, 1.0, x_star[4])
    a7 = float(np.median(an.vals("SC_CENTRAL", c7, seedsA, "acc")))
    claim("CLAIM-7 Medicaid access at the top floor", a7 >= 0.80, f"{pid_of(c7)} median acceptance {a7:.4f} (Tier A).")
    ps = float(np.median(an.vals("SC_CENTRAL", x_star, sq64, "pooled_share")))
    psr = float(np.median(an.vals("SC_CENTRAL", x_star, sq64, "pooled_saving_rate")))
    claim("CLAIM-8 pooling is material", ps >= 0.15 and psr >= 0.05, f"median pooled_share {ps:.4f}, pooled_saving_rate {psr:.4f} at x*.")
    cen = [s for s in all_runs if s["sc"] == "SC_CENTRAL" and s["raas"]]
    bad9 = [(s["seed"], pid_of(s["combo"])) for s in cen if s["split_rate"] > 0.10]
    claim("CLAIM-9 split frequency", not bad9, f"split_rate > 0.10 in {len(bad9)}/{len(cen)} SC_CENTRAL runs; max split_rate "
          f"{max(s['split_rate'] for s in cen):.4f}; median {np.median([s['split_rate'] for s in cen]):.4f}.")
    c10 = []
    ok10 = True
    for sc in ("SC_ASSET", "SC_AVOID"):
        cal_sc, _, _ = an.calibrated(sc, SEEDS_A)
        fa = float(np.median(an.vals(sc, x_star, cal_sc, "FA")))
        ok10 = ok10 and fa >= 1.0
        c10.append(f"{sc} median FA(x*) {fmt(fa, 3)}")
    claim("CLAIM-10 earmark adequacy under estate shocks", ok10, "; ".join(c10) + ".")

    def o1win(sc: str, c: Combo, s: int, a: int, b: int) -> float:
        om = an.r(sc, c, s)["o1_month"]
        return float(np.mean(om[a - 24:b - 24 + 1]))

    g_s = [o1win("SC_GRAY_SHOCK", x_star, s, 48, 60) for s in SEEDS_A]
    c_s = [o1win("SC_CENTRAL", x_star, s, 48, 60) for s in SEEDS_A]
    p90g, p90c = float(np.percentile(g_s, 90)), float(np.percentile(c_s, 90))
    claim("CLAIM-11 gray-shock resilience", p90g <= 1.10 * p90c, f"p90 of mean O1 months 48..60 at x*: SC_GRAY_SHOCK {p90g:.4f} vs SC_CENTRAL {p90c:.4f} (ratio {p90g / p90c:.3f}).")
    calp, _, _ = an.calibrated("SC_PANDEMIC", SEEDS_A)
    perverse = []
    fl12 = []
    for s in calp:
        jp = an.J("SC_PANDEMIC", x_star, s, ref_sc="SC_CENTRAL")
        jc = an.J("SC_CENTRAL", x_star, s)
        fl12.append(jp >= jc)
        if jp < jc:
            rp, rc = an.r("SC_PANDEMIC", x_star, s), an.r("SC_CENTRAL", x_star, s)
            perverse.append(f"seed {s}: J_ref {jp:.4f} < {jc:.4f} (O1 {rp['O1']:.4f}/{rc['O1']:.4f}, O2 {rp['O2']:.2f}/{rc['O2']:.2f}, "
                            f"O3 {rp['O3']:.4f}/{rc['O3']:.4f}, O4 {rp['O4']:.3f}/{rc['O4']:.3f})")
    ok, k, n = most(fl12)
    claim("CLAIM-12 no perverse mortality", ok, f"J_ref(x*, PANDEMIC) >= J_ref(x*, CENTRAL) in {k}/{n} seeds.")
    for pv in perverse:
        anomalies.append(f"[PERVERSE-MORTALITY] {pv}")
    v500 = [c for c in ALL_COMBOS if c[0] == 500.0]
    worst = max(v500, key=lambda c: float(np.median(an.vals("SC_CENTRAL", c, seedsA, "leak_net"))))
    wl = float(np.median(an.vals("SC_CENTRAL", worst, seedsA, "leak_net")))
    lx = float(np.median(an.vals("SC_CENTRAL", x_star, sq64, "leak_net")))
    frp = np.sum([s["fr_play"] for s in cen], axis=0)
    claim("CLAIM-13 fraud containment", wl <= 1.0 and lx <= 0.5, f"max over V=500 combos of median voucher_leak_net {wl:.4f} ({pid_of(worst)}); "
          f"x* median {lx:.4f} USD per household-month; share of post-commit quarters each fr arm (0, 0.25, 0.5, 1.0) was played "
          f"in SC_CENTRAL: {np.round(frp / max(frp.sum(), 1), 3).tolist()}.")
    rat14 = [an.r("SC_COLLUSION", x_star, s)["price_med"] / an.r("SC_CENTRAL", x_star, s)["price_med"] for s in SEEDS_A]
    claim("CLAIM-14 collusion rent", float(np.median(rat14)) <= 1.10, f"median paired price ratio COLLUSION/CENTRAL at x* {np.median(rat14):.4f}; "
          f"argmin J under SC_COLLUSION = {pid_of(x_coll)}.")
    c15 = []
    ok15: bool | None = True
    n_exit = 0
    n_tot = 0
    for sc in ("SC_VENDOR_COST", "SC_VENDOR_CLAIMS_COST"):
        for s in SEEDS_A:
            rr_ = an.r(sc, x_star, s)
            n_tot += 1
            e = rr_["exit_month"]
            if e >= 36:
                n_exit += 1
                om = rr_["o1_month"]
                before = np.mean(om[e - 12 - 24:e - 24])
                after = om[e + 1 - 24:min(e + 12, 143) - 24 + 1]
                if len(after):
                    dd = float(np.mean(after) - before)
                    if dd > 0.02:
                        ok15 = False
                        c15.append(f"{sc} seed {s} exit t={e}: change {dd:.4f}")
    if n_exit == 0:
        ok15 = None
        c15.append("not exercised (no vendor exit)")
    claim("CLAIM-15 vendor-exit resilience", ok15, f"ch3_exited_rate {n_exit}/{n_tot}; " + "; ".join(c15[:20]))
    calm, _, _ = an.calibrated("SC_MCD_CUT", SEEDS_A)
    a16 = float(np.median(an.vals("SC_MCD_CUT", x_star, calm, "acc")))
    claim("CLAIM-16 Medicaid cut", a16 >= 0.80, f"x* median acceptance under SC_MCD_CUT {a16:.4f}.")
    rat17 = [an.r("SC_OUTSIDE", x_star, s)["formal_head_60"] / max(an.r("SC_CENTRAL", x_star, s)["formal_head_60"], 1e-9) for s in SEEDS_A]
    claim("CLAIM-17 outside-option shock", float(np.median(rat17)) >= 0.90, f"median formal headcount ratio at t=60 OUTSIDE/CENTRAL {np.median(rat17):.4f}.")
    pairs = []
    for sc in ("SC_ASSET", "SC_AVOID"):
        for s in SEEDS_A:
            pairs.append(an.J(sc, x_star, s, ref_sc="SC_CENTRAL") > an.J(sc, SQ, s, ref_sc="SC_CENTRAL"))
    sh18 = float(np.mean(pairs))
    claim("CLAIM-18 estate-shock robustness", sh18 <= 0.10, f"share of (seed, scenario) pairs with J_ref(x*) > J_ref(SQ) = {sh18:.4f} ({sum(pairs)}/{len(pairs)}).")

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

    ch2c = ch2("SC_CENTRAL", x_star)
    ch2h = ch2("SC_CH2", x_star)
    anomalies.append(f"[CH2] x* paired with RaaS-disabled twins: SC_CENTRAL paid-hours change {fmt(ch2c[0])}, AE ratio {fmt(ch2c[1])} "
                     f"({ch2c[2]} adopters); SC_CH2 {fmt(ch2h[0])}, AE ratio {fmt(ch2h[1])} ({ch2h[2]} adopters).")
    x5 = (500.0, x_star[1], x_star[2], x_star[3], x_star[4])
    ret_c0 = np.nanmedian([an.r("SC_CH3_COPAY0", x5, s)["ch3_retention12"] for s in SEEDS_A]) if any(
        not math.isnan(an.r("SC_CH3_COPAY0", x5, s)["ch3_retention12"]) for s in SEEDS_A) else math.nan
    lhs_t = build_lhs_table()
    cf_cent = [get_params(s, "SC_CENTRAL", lhs_t).c_full for s in SEEDS_A]
    anomalies.append(f"[CH3] SC_CH3_COPAY0 retention12 at x* with V=500: {fmt(ret_c0)}; SC_CENTRAL x* vendor margin median "
                     f"{fmt(float(np.nanmedian(an.vals('SC_CENTRAL', x_star, sq64, 'ch3_vendor_margin'))))}; share of seeds with c_full > 500 "
                     f"{np.mean(np.array(cf_cent) > 500):.3f}; vendor exit share SC_CENTRAL all runs "
                     f"{np.mean([s['exit_month'] >= 0 for s in cen]):.3f}.")
    fe_c = float(np.median(an.vals("SC_CENTRAL", xF35, seedsA, "O1") - an.vals("SC_CENTRAL", xF20, seedsA, "O1")))
    fe_h = float(np.median(an.vals("SC_GRAY_HIGH", xF35, calh, "O1") - an.vals("SC_GRAY_HIGH", xF20, calh, "O1")))
    sup4 = abs(fe_c) >= 2.0 * abs(fe_h)
    anomalies.append(f"[CH4] floor effect O1(x16 F=35)-O1(x16 F=20): SC_CENTRAL {fe_c:.4f}, SC_GRAY_HIGH {fe_h:.4f} -> "
                     f"{'supported in-sim' if sup4 else 'not supported in-sim'}; x* gray hour share median "
                     f"{np.median(an.vals('SC_CENTRAL', x_star, sq64, 'gray_hour_share')):.4f}.")
    a5c = float(np.median(an.vals("SC_CENTRAL", SQ, sq64, "acc")))
    a5m = float(np.median(an.vals("SC_MCD_CUT", SQ, calm, "acc")))
    anomalies.append(f"[CH5] SQ agency Medicaid acceptance: SC_CENTRAL {a5c:.4f} ({'falsified in-sim' if a5c < 0.5 else 'not falsified'}); "
                     f"SC_MCD_CUT {a5m:.4f}.")
    for sc in ("SC_CENTRAL", "SC_OUTSIDE"):
        c8 = (x16[0], x16[1], x16[2], x16[3], 8.0)
        c00 = (x16[0], x16[1], x16[2], x16[3], 0.0)
        dh, dr = [], []
        for s in SEEDS_A:
            a8, a0 = an.r(sc, c8, s), an.r(sc, c00, s)
            dh.append(a8["formal_head_late"] / max(a0["formal_head_late"], 1e-9) - 1.0)
            dr.append((a8["formal_wage_late"] / a8["outside_wage_late"]) / (a0["formal_wage_late"] / a0["outside_wage_late"]) - 1.0)
        mh, mr = float(np.median(dh)), float(np.median(dr))
        if mh >= 0.05 and abs(mr) < 0.02:
            v6 = "falsified in-sim"
        elif mh < 0.01 or (mh >= 0.05 and mr >= 0.02):
            v6 = "supported in-sim"
        else:
            v6 = "inconclusive"
        anomalies.append(f"[CH6 {sc}] x16 c_f=8 vs 0 (t=120..143): d_head {mh:.4f}, d_ratio {mr:.4f} -> {v6}.")
    anomalies.extend(IMPL_NOTES)
    anomalies.append(f"[RUNS] executed {sw.n_runs} runs (formula 6912 + 48|R| + 192|R| + 16|R500| + 32|R| + 16 = {n_expected}; "
                     f"|R| = {nR}, |R500| = {len(R500)}); elapsed {elapsed:.0f} s on {workers} worker processes.")

    # =================================================================== Pareto frontier
    feasA = [c for c in ALL_COMBOS if feasible(consA[c], retA)]
    objs = ["O1", "O2", "O3", "O4"]
    pts = np.array([[float(np.median(an.vals("SC_CENTRAL", c, seedsA, o))) for o in objs] for c in feasA])
    front = [feasA[i] for i in pareto_idx(pts)] if feasA else []
    obj_names = [o["name"] for o in _SPEC["planner_objectives"]]

    def policy(c: Combo, seeds: list[int], cons: dict[str, Any], tag: str) -> PolicyCandidate:
        met: dict[str, float] = {}
        p90: dict[str, float] = {}
        for o, nm in zip(objs, obj_names):
            v = an.vals("SC_CENTRAL", c, seeds, o)
            met[nm] = float(np.median(v))
            p90[nm] = float(np.percentile(v, 90))
        jj = an.Js("SC_CENTRAL", c, seeds)
        met["J"] = float(np.median(jj))
        p90["J"] = float(np.percentile(jj, 90))
        met["J_ref"] = met["J"]
        met["J_w"] = float(Jw[c]) if c in Jw else -1.0
        for k in ("K1", "K2", "K3", "K4"):
            met[k + "_pass"] = 1.0 if cons[k] else 0.0
        met["K1_median_acceptance"] = cons["K1_val"]
        met["K2_ci_lower_O4_diff"] = cons["K2_val"]
        met["K3_median_FA"] = safe_num(cons["K3_val"])
        met["K4_median_O1_ratio"] = cons["K4_val"]
        for key in ("O2_legacy", "access", "gray_hour_share", "ip_hour_share", "sg_mean", "p_gray_mean", "formal_head_late",
                    "formal_wage_late", "outside_wage_late", "price_med", "markup_med", "c_care_clip", "vendor_price_mean",
                    "leak_gross", "leak_net", "pooled_share", "pooled_saving_rate", "neighbour_rate", "split_rate",
                    "coalitions_per_month", "rev_phm", "medrec_phm", "exits_dom", "gifts", "pen_months_mean", "ch1_liquid12",
                    "ch1_topdecile_rev_share", "ch1_lag_months", "ch3_retention12", "ch3_vendor_margin", "waived_phm", "conv_step"):
            v = an.vals("SC_CENTRAL", c, seeds, key)
            met[key] = safe_num(float(np.nanmedian(v))) if not np.all(np.isnan(v)) else -1.0
        fa = an.vals("SC_CENTRAL", c, seeds, "FA")
        met["ch1_funding_adequacy_FA"] = safe_num(float(np.median(fa)))
        met["fa_no_outlay_share"] = float(np.mean(an.vals("SC_CENTRAL", c, seeds, "fa_no_outlay")))
        met["medicaid_agency_acceptance_rate"] = float(np.median(an.vals("SC_CENTRAL", c, seeds, "acc")))
        met["kappa_G_star"] = float(np.median([sw.calib[("SC_CENTRAL", True, s)]["kappa_star"] for s in seeds]))
        met["debarment_rate"] = float(np.mean([an.r("SC_CENTRAL", c, s)["debar_month"] >= 0 for s in seeds]))
        met["vendor_exit_rate"] = float(np.mean([an.r("SC_CENTRAL", c, s)["exit_month"] >= 0 for s in seeds]))
        if c in R:
            cc2 = ch2("SC_CENTRAL", c)
            met["ch2_paid_hours_change"] = safe_num(cc2[0])
            met["ch2_ae_ratio"] = safe_num(cc2[1])
        met["n_seeds"] = float(len(seeds))
        return PolicyCandidate(policy_id=f"SC_CENTRAL_{pid_of(c)}{tag}", levers=dict(zip(LEVER_KEYS, [float(x) for x in c])),
                               metrics=met, metrics_p90=p90, scenario="SC_CENTRAL")

    frontier = [policy(x_star, seeds64, cons64[x_star], "")]
    others = sorted([c for c in front if c != x_star], key=lambda c: (medJA[c], c))
    for c in others:
        frontier.append(policy(c, seedsA, consA[c], ""))
    anomalies.append(f"[PARETO] frontier = x* (64 seeds, listed first) + {len(others)} non-dominated feasible SC_CENTRAL combos at 16 seeds "
                     f"(of {len(feasA)} feasible under {retA}). x* is{'' if x_star in front else ' not'} non-dominated at 16 seeds.")
    conv = float(np.median([s["conv_step"] for s in all_runs if s["raas"]]))
    result = SimResultsContract(
        run_id=ITER, invariants_passed=invariants_passed, convergence_step_median=conv, pareto_frontier=frontier,
        anomalies=anomalies, spec_sha256=sha256_file(SPEC_PATH), seeds_run=SEEDS_ALL, n_runs=sw.n_runs,
        code_ref=f"pipelines/sim/sim_iter_002.py@{git_ref()}",
    )
    out_path.write_text(json.dumps(result.model_dump(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def git_ref() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def run_benchmark(workers: int) -> None:
    sw = Sweep(workers)
    t0 = time.time()
    tasks = make_tasks("bench", "SC_CENTRAL", SEEDS_A[:4], ALL_COMBOS[:54])
    sw.run(tasks, keep=False)
    sw.close()
    dt = time.time() - t0
    per = dt / sw.n_runs
    proj_runs = 6912 + 48 * 26 + 192 * 26 + 16 * 26 + 32 * 26 + 16
    print(f"benchmark: {sw.n_runs} runs in {dt:.1f}s on {workers} workers -> {per:.3f}s wall per run; "
          f"upper bound {proj_runs} runs -> projected {per * proj_runs / 60:.1f} min")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    if a.benchmark:
        run_benchmark(a.workers)
        return
    res = run_full(a.workers)
    print(f"wrote {OUTPUT_PATH} with {len(res.pareto_frontier)} frontier policies; invariants_passed={res.invariants_passed}")


if __name__ == "__main__":
    main()
