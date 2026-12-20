"""Deterministic Mesa/NumPy Stackelberg ABM simulation for iter_001 (Agent 3).

Implements runs/iter_001/02_mechanism_spec.yaml verbatim with:
- Exact CRN substreams derived from sweep_grid.seeds via np.random.SeedSequence
- Mesa 3.3 Model & Agent hierarchy + vectorized NumPy Household/Aide populations
- Exact Shapley cooperative shift pooling with fixed master tour pi_S
- Paired no-robot counterfactual twins + SC_CH3 copay=0 sub-arm
- Strict runtime [CODE] invariant assertions and post-sweep [CLAIM] evaluation
- Validated C3 output at runs/iter_001/03_sim_results.json
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mesa
import numpy as np
import pandas as pd
from scipy.stats import norm
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
DOMAIN_ROOT = REPO_ROOT / "domains" / "elder_care_raas"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.c3_sim_results import PolicyCandidate, SimResultsContract  # noqa: E402


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

SPEC_PATH = DOMAIN_ROOT / "runs" / "iter_001" / "02_mechanism_spec.yaml"
DATASET_PATH = DOMAIN_ROOT / "runs" / "iter_001" / "01_dataset.parquet"
WORLD_STATE_PATH = DOMAIN_ROOT / "runs" / "iter_001" / "01_world_state.json"
OUTPUT_PATH = DOMAIN_ROOT / "runs" / "iter_001" / "03_sim_results.json"

SEEDS: list[int] = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116]
STEPS: int = 144
BURN_IN_STEPS: int = 24
N_H: int = 2000
H_A: float = 140.0

V_GRID: list[float] = [0.0, 100.0, 200.0, 300.0, 400.0, 500.0]
TAU_GRID: list[float] = [0.0, 0.0125, 0.025, 0.0375, 0.05]
F_GRID: list[float] = [20.0, 23.0, 26.0, 29.0, 32.0, 35.0]
SCENARIOS: list[str] = ["SC_CENTRAL", "SC_VENDOR", "SC_CH2", "SC_CH3"]

VENDOR_ARMS: np.ndarray = np.arange(100.0, 1050.0, 50.0, dtype=np.float64)  # 19 arms
AGENCY_ARMS: np.ndarray = np.round(np.arange(0.05, 0.401, 0.05), 4)  # 8 arms

# Care modes: 0=AG, 1=AG_R, 2=INF, 3=INF_R, 4=GRAY, 5=MCD, 6=NONE
MODE_AG = 0
MODE_AG_R = 1
MODE_INF = 2
MODE_INF_R = 3
MODE_GRAY = 4
MODE_MCD = 5
MODE_NONE = 6
N_MODES = 7
MODE_HAS_R = np.array([False, True, False, True, False, False, False], dtype=bool)
MODE_HAS_INF = np.array([False, False, True, True, False, False, False], dtype=bool)

# Aide sectors: 0=AGENCY, 1=GRAY, 2=OUTSIDE
SEC_AGENCY = 0
SEC_GRAY = 1
SEC_OUTSIDE = 2

# CRN stage IDs (isolated substreams per seed, month t)
STAGE_INIT_POP = 1
STAGE_INIT_AIDES = 2
STAGE_TIER1 = 3
STAGE_DEMOGRAPHY = 4
STAGE_AIDE_CHOICE = 5
STAGE_HH_CHOICE = 6
STAGE_POOLING = 7
STAGE_MATCHING = 8
STAGE_SETTLEMENT = 9
STAGE_POST = 10

# Precomputed Shapley factorial weights w[n][k] = k!(n-k-1)!/n! for n <= 4
SHAPLEY_W: dict[int, np.ndarray] = {}
for _n in range(2, 5):
    _arr = np.zeros(_n, dtype=np.float64)
    for _k in range(_n):
        _arr[_k] = math.factorial(_k) * math.factorial(_n - _k - 1) / math.factorial(_n)
    SHAPLEY_W[_n] = _arr


@dataclass(frozen=True)
class SimConfig:
    """Configuration flags for main run and optional sensitivity arms."""

    z_territories: int = 5
    p1_mode: str = "piecewise"  # "piecewise" | "triangular" | "scaled_085"
    h3_mode: str = "main"       # "main" | "oews_tails"
    omega: float = 0.75
    tract_weight: str = "equal"  # "equal" | "aland_m2"
    impute_suppressed: bool = False


@dataclass(frozen=True)
class TractData:
    """Immutable tract dataset and deterministic territory partition."""

    n_all: int
    lat_all: np.ndarray
    lon_all: np.ndarray
    income_all: np.ndarray
    zone_all: np.ndarray
    aland_all: np.ndarray
    valid65_indices: np.ndarray
    income65_valid: np.ndarray
    lat65_valid: np.ndarray
    lon65_valid: np.ndarray
    zone65_valid: np.ndarray
    valid65_weights: np.ndarray
    top_coded_65_count: int


@dataclass(frozen=True)
class SeedScenarioParams:
    """All seed-level sampled priors and assumption-register draws for a scenario."""

    seed: int
    scenario: str
    copay: float
    p3_alt_beta: bool
    # Priors
    C_care: float
    p0: float
    p_R0: float
    # Assumptions A02..A60
    sigma_w: float
    jitter_sd_km: float
    aide_inc_exp: float
    nu: float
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
    r_mcd0: float
    zeta: float
    psi: float
    kappa_alert: float
    q_sub: float
    a0: float
    a1: float
    a2: float
    pf: float
    fr: float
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
    # Constants from spec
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


def stage_rng(seed: int, t: int, stage_id: int) -> np.random.Generator:
    """Return an isolated deterministic numpy Generator for (seed, t, stage_id)."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(t) + 100, int(stage_id)]))


def haversine_km_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine distance in km between two lat/lon points."""
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def haversine_km_matrix(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Pairwise haversine distance matrix (len(lat1), len(lat2)) in km."""
    r = 6371.0
    p1 = np.radians(lat1)[:, None]
    p2 = np.radians(lat2)[None, :]
    l1 = np.radians(lon1)[:, None]
    l2 = np.radians(lon2)[None, :]
    dp = p2 - p1
    dl = l2 - l1
    a = np.sin(dp * 0.5) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl * 0.5) ** 2
    return 2.0 * r * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def jitter_lat_lon(lat: np.ndarray, lon: np.ndarray, sd_km: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Add isotropic Gaussian jitter of sd_km around tract centroid."""
    dy_km = rng.normal(0.0, sd_km, size=len(lat))
    dx_km = rng.normal(0.0, sd_km, size=len(lon))
    dlat = dy_km / 111.32
    dlon = dx_km / (111.32 * np.cos(np.radians(lat)))
    return lat + dlat, lon + dlon


def compute_territories(lat: np.ndarray, lon: np.ndarray, z_count: int = 5) -> np.ndarray:
    """Project 494 tract centroids at lat 47.5 and run deterministic k-means++ (seed 0)."""
    r = 6371.0
    x = r * np.radians(lon) * math.cos(math.radians(47.5))
    y = r * np.radians(lat)
    pts = np.column_stack([x, y])

    rng = np.random.default_rng(0)
    n = len(pts)
    centers = np.empty((z_count, 2), dtype=np.float64)
    centers[0] = pts[int(rng.integers(0, n))]
    for k in range(1, z_count):
        d2 = np.min(np.sum((pts[:, None, :] - centers[None, :k, :]) ** 2, axis=2), axis=1)
        probs = d2 / d2.sum()
        centers[k] = pts[int(rng.choice(n, p=probs))]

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


def load_tract_data(cfg: SimConfig = SimConfig()) -> TractData:
    """Load parquet tracts, assert [CODE H1 fidelity], and compute territories."""
    df = pd.read_parquet(DATASET_PATH)
    lat_all = df["lat"].to_numpy(dtype=np.float64)
    lon_all = df["lon"].to_numpy(dtype=np.float64)
    income_all = df["median_hh_income_all_usd"].to_numpy(dtype=np.float64)
    aland_all = df["aland_m2"].to_numpy(dtype=np.float64)
    inc65_raw = df["median_hh_income_65plus_usd"].to_numpy(dtype=np.float64)
    zone_all = compute_territories(lat_all, lon_all, z_count=cfg.z_territories)

    if cfg.impute_suppressed:
        valid_mask = np.ones(len(df), dtype=bool)
        inc65_use = np.where(np.isnan(inc65_raw), 80938.0, inc65_raw)
    else:
        valid_mask = ~np.isnan(inc65_raw)
        inc65_use = inc65_raw[valid_mask]
        assert len(inc65_use) == 431, f"Expected 431 non-null tracts, got {len(inc65_use)}"
        assert not np.isnan(inc65_use).any(), "[CODE H1 fidelity] Null tract included"
        med65 = float(np.median(inc65_use))
        p90_65 = float(np.percentile(inc65_use, 90))
        assert abs(med65 - 80938.0) <= 1.0, f"[CODE H1 fidelity] median {med65} != 80938"
        assert abs(p90_65 - 131198.0) <= 1.0, f"[CODE H1 fidelity] p90 {p90_65} != 131198"

    valid_idx = np.where(valid_mask)[0]
    if cfg.tract_weight == "aland_m2":
        w = aland_all[valid_idx]
        w = w / w.sum()
    else:
        w = np.full(len(valid_idx), 1.0 / len(valid_idx), dtype=np.float64)

    return TractData(
        n_all=len(df),
        lat_all=lat_all,
        lon_all=lon_all,
        income_all=income_all,
        zone_all=zone_all,
        aland_all=aland_all,
        valid65_indices=valid_idx,
        income65_valid=inc65_use,
        lat65_valid=lat_all[valid_idx],
        lon65_valid=lon_all[valid_idx],
        zone65_valid=zone_all[valid_idx],
        valid65_weights=w,
        top_coded_65_count=int((inc65_use == 250001.0).sum()),
    )


def sample_p1_c_care(u: np.ndarray | float, mode: str = "piecewise") -> np.ndarray | float:
    """Inverse CDF for P1 seattle_annual_inhome_care_cost_usd."""
    if mode == "triangular":
        a, c, b = 63333.33, 76166.67, 172500.0
        fc = (c - a) / (b - a)
        u_arr = np.asarray(u, dtype=np.float64)
        out = np.where(
            u_arr < fc,
            a + np.sqrt(u_arr * (b - a) * (c - a)),
            b - np.sqrt((1.0 - u_arr) * (b - a) * (b - c)),
        )
        return float(out) if np.ndim(u) == 0 else out
    res = np.interp(u, [0.0, 0.5, 0.9, 1.0], [63333.33, 102960.0, 113000.0, 172500.0])
    if mode == "scaled_085":
        res = res * 0.85
    return float(res) if np.ndim(u) == 0 else res


def sample_p2_p_r0(u: np.ndarray | float) -> np.ndarray | float:
    """Exact truncated lognormal inverse CDF on [50, 1000] for P2."""
    mu = math.log(250.0)
    sigma = math.log(450.0 / 250.0) / 1.28155
    p_lo = norm.cdf((math.log(50.0) - mu) / sigma)
    p_hi = norm.cdf((math.log(1000.0) - mu) / sigma)
    u_trunc = p_lo + np.asarray(u, dtype=np.float64) * (p_hi - p_lo)
    out = np.exp(mu + sigma * norm.ppf(u_trunc))
    return float(out) if np.ndim(u) == 0 else out


def sample_h3_base_wages(rng: np.random.Generator, n: int, h3_mode: str = "main") -> np.ndarray:
    """Inverse CDF for H3 pre-policy aide hourly base wage (before nu factor)."""
    u = rng.random(n)
    if h3_mode == "oews_tails":
        return np.interp(u, [0.0, 0.1, 0.5, 0.9, 1.0], [17.00, 19.32, 23.18, 25.82, 28.00])
    return np.interp(u, [0.0, 0.5, 0.9, 1.0], [19.32, 23.18, 25.82, 25.82])


def build_lhs_table(seeds: list[int] = SEEDS) -> dict[int, dict[str, float]]:
    """Generate deterministic 16-row stratified Latin Hypercube draws across seeds."""
    n_seeds = len(seeds)
    rng = np.random.default_rng(np.random.SeedSequence(seeds))
    cols = [
        "C_care", "p_R0", "sigma_w", "jitter_sd_km", "aide_inc_exp", "nu", "M_W", "rho_yw",
        "heq_prob", "init_need_prob", "f_adl_1", "f_adl_2", "fam_prob", "q_inf", "chi_fam",
        "theta_med", "theta_inc_n2", "review_prob", "slack", "onset_haz", "prog_haz", "m0",
        "eta", "beta_ben", "mu_g", "pi_det", "pen_h", "pen_w", "c_full", "r_mcd0", "zeta",
        "psi", "kappa_alert", "q_sub", "a0", "a1", "a2", "pf", "fr", "y_lo", "ex", "eps_av",
        "a_lim", "d_mcd", "pna", "m_min", "v_km", "r_pool", "r_max", "w_nat90", "c_live",
        "alpha_q", "lambda_a",
    ]
    lhs: dict[str, np.ndarray] = {}
    for col in cols:
        perm = rng.permutation(n_seeds)
        u = (perm + rng.random(n_seeds)) / n_seeds
        lhs[col] = u
    d_mcd_vals = np.array([1] * 5 + [2] * 6 + [3] * 5, dtype=np.int64)
    rng.shuffle(d_mcd_vals)

    table: dict[int, dict[str, float]] = {}
    for idx, seed in enumerate(seeds):
        row = {col: float(lhs[col][idx]) for col in cols}
        row["d_mcd_val"] = float(d_mcd_vals[idx])
        table[seed] = row
    return table


def _lin(u: float, lo: float, hi: float) -> float:
    return lo + u * (hi - lo)


def get_seed_params(
    seed: int,
    scenario: str,
    lhs_table: dict[int, dict[str, float]],
    cfg: SimConfig = SimConfig(),
) -> SeedScenarioParams:
    """Resolve LHS unit quantiles into exact seed & scenario parameters."""
    u = lhs_table[seed]
    c_care = float(sample_p1_c_care(u["C_care"], mode=cfg.p1_mode))
    p_r0 = float(sample_p2_p_r0(u["p_R0"]))
    assert 63333.33 * (0.85 if cfg.p1_mode == "scaled_085" else 1.0) - 1e-6 <= c_care <= 172500.0 + 1e-6
    assert 50.0 <= p_r0 <= 1000.0

    # Scenario overrides (Section 9)
    copay = 0.10
    p3_alt_beta = False
    if scenario == "SC_CENTRAL":
        theta_med = _lin(u["theta_med"], 0.1, 2.0)
        c_full = _lin(u["c_full"], 150.0, 700.0)
        psi = _lin(u["psi"], 0.0, 1.0)
        kappa_alert = _lin(u["kappa_alert"], 0.0, 4.0)
        pf = _lin(u["pf"], 0.02, 0.08)
    elif scenario == "SC_VENDOR":
        theta_med = 0.2
        c_full = _lin(u["c_full"], 100.0, 250.0)
        psi = 1.0
        kappa_alert = 0.0
        pf = 0.02
        p3_alt_beta = True
    elif scenario == "SC_CH2":
        theta_med = _lin(u["theta_med"], 0.1, 2.0)
        c_full = _lin(u["c_full"], 150.0, 700.0)
        psi = 0.0
        kappa_alert = _lin(u["kappa_alert"], 1.0, 6.0)
        pf = _lin(u["pf"], 0.02, 0.08)
    elif scenario in ("SC_CH3", "SC_CH3_COPAY0"):
        theta_med = 2.0
        c_full = _lin(u["c_full"], 400.0, 900.0)
        psi = _lin(u["psi"], 0.0, 1.0)
        kappa_alert = _lin(u["kappa_alert"], 0.0, 4.0)
        pf = 0.08
        if scenario == "SC_CH3_COPAY0":
            copay = 0.0
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    return SeedScenarioParams(
        seed=seed,
        scenario=scenario,
        copay=copay,
        p3_alt_beta=p3_alt_beta,
        C_care=c_care,
        p0=c_care / 2288.0,
        p_R0=p_r0,
        sigma_w=_lin(u["sigma_w"], 0.5, 0.8),
        jitter_sd_km=_lin(u["jitter_sd_km"], 0.3, 0.8),
        aide_inc_exp=_lin(u["aide_inc_exp"], 0.5, 1.5),
        nu=_lin(u["nu"], 0.95, 1.05),
        M_W=_lin(u["M_W"], 250000.0, 450000.0),
        rho_yw=_lin(u["rho_yw"], 0.4, 0.7),
        heq_prob=_lin(u["heq_prob"], 0.1, 0.4),
        init_need_prob=_lin(u["init_need_prob"], 0.10, 0.20),
        f_adl_1=_lin(u["f_adl_1"], 0.15, 0.40),
        f_adl_2=_lin(u["f_adl_2"], 0.60, 0.90),
        fam_prob=_lin(u["fam_prob"], 0.3, 0.6),
        q_inf=_lin(u["q_inf"], 0.7, 1.0),
        chi_fam=_lin(u["chi_fam"], 0.2, 1.0),
        theta_med=theta_med,
        theta_inc_n2=_lin(u["theta_inc_n2"], 0.0, 1.0),
        review_prob=_lin(u["review_prob"], 0.05, 0.30),
        slack=_lin(u["slack"], -0.15, 0.10),
        onset_haz=_lin(u["onset_haz"], 0.0015, 0.0030),
        prog_haz=_lin(u["prog_haz"], 0.01, 0.03),
        m0=_lin(u["m0"], 0.003, 0.005),
        eta=_lin(u["eta"], 0.01, 0.05),
        beta_ben=_lin(u["beta_ben"], 0.15, 0.30),
        mu_g=_lin(u["mu_g"], 0.10, 0.40),
        pi_det=_lin(u["pi_det"], 0.002, 0.02),
        pen_h=_lin(u["pen_h"], 2000.0, 10000.0),
        pen_w=_lin(u["pen_w"], 1000.0, 5000.0),
        c_full=c_full,
        r_mcd0=_lin(u["r_mcd0"], 33.0, 40.0),
        zeta=_lin(u["zeta"], 0.5, 1.0),
        psi=psi,
        kappa_alert=kappa_alert,
        q_sub=_lin(u["q_sub"], 0.6, 1.0),
        a0=_lin(u["a0"], 0.01, 0.03),
        a1=_lin(u["a1"], 1.0, 3.0),
        a2=_lin(u["a2"], 0.0, 0.2),
        pf=pf,
        fr=_lin(u["fr"], 0.0, 0.10),
        y_lo=_lin(u["y_lo"], 30000.0, 50000.0),
        ex=_lin(u["ex"], 2.0e6, 3.0e6),
        eps_av=_lin(u["eps_av"], 0.0, 0.5),
        a_lim=_lin(u["a_lim"], 2000.0, 3000.0),
        d_mcd=int(u["d_mcd_val"]),
        pna=_lin(u["pna"], 1500.0, 2900.0),
        m_min=_lin(u["m_min"], 2.0, 4.0),
        v_km=_lin(u["v_km"], 20.0, 35.0),
        r_pool=_lin(u["r_pool"], 1.0, 3.0),
        r_max=_lin(u["r_max"], 10.0, 25.0),
        w_nat90=_lin(u["w_nat90"], 1.6e6, 2.2e6),
        c_live=_lin(u["c_live"], 2000.0, 3000.0),
        alpha_q=_lin(u["alpha_q"], 1.0, 3.0),
        lambda_a=_lin(u["lambda_a"], 1.0, 5.0),
        omega=cfg.omega,
    )


def _sample_fresh_households(
    rng: np.random.Generator,
    count: int,
    params: SeedScenarioParams,
    tracts: TractData,
    initial_t0: bool,
) -> dict[str, np.ndarray]:
    """Sample count synthetic 65+ households (t=0 uses H4 Gaussian-copula stratification)."""
    tract_idx = rng.choice(len(tracts.valid65_indices), size=count, p=tracts.valid65_weights)
    m_i = tracts.income65_valid[tract_idx]
    lat, lon = jitter_lat_lon(
        tracts.lat65_valid[tract_idx], tracts.lon65_valid[tract_idx], params.jitter_sd_km, rng
    )
    zone = tracts.zone65_valid[tract_idx].copy()

    z_inc = rng.standard_normal(count)
    y_h = m_i * np.exp(params.sigma_w * z_inc)

    e_w = rng.standard_normal(count)
    z_w_raw = params.rho_yw * z_inc + math.sqrt(1.0 - params.rho_yw ** 2) * e_w
    if initial_t0:
        # Gaussian-copula rank stratification preserves rho_yw and exact (1.71, 0.18, 0.82) law
        ranks = np.argsort(np.argsort(z_w_raw))
        u_strat = (ranks + 0.5) / count
        z_w = norm.ppf(u_strat)
    else:
        z_w = z_w_raw

    w_h = params.M_W * (np.exp(1.71 * z_w) - 0.18) / 0.82
    if initial_t0:
        pos_w = np.maximum(w_h, 0.0)
        s_idx = np.argsort(w_h)
        top10_share = float(pos_w[s_idx[int(0.9 * count):]].sum() / pos_w.sum())
        bot50_share = float(w_h[s_idx[:int(0.5 * count)]].sum() / w_h.sum())
        assert 0.674 <= top10_share <= 0.704, f"[CODE H4 calibration] top10={top10_share:.4f}"
        assert 0.013 <= bot50_share <= 0.033, f"[CODE H4 calibration] bot50={bot50_share:.4f}"

    phi_l = rng.uniform(0.10, 0.25, size=count)
    phi_e = rng.uniform(0.45, 0.65, size=count)
    pos_w = np.maximum(w_h, 0.0)
    l_h = phi_l * pos_w
    e_h = phi_e * pos_w
    r_h = (1.0 - phi_l - phi_e) * pos_w
    dbt_h = -np.minimum(w_h, 0.0)
    heq_h = rng.random(count) < params.heq_prob

    if initial_t0:
        has_need = rng.random(count) < params.init_need_prob
        is_n2 = rng.random(count) < 0.4
        n_h = np.where(has_need, np.where(is_n2, 2, 1), 0).astype(np.int64)
    else:
        n_h = np.zeros(count, dtype=np.int64)

    hw_h = np.zeros(count, dtype=np.float64)
    m1 = n_h == 1
    m2 = n_h == 2
    if m1.any():
        hw_h[m1] = rng.uniform(8.0, 20.0, size=int(m1.sum()))
    if m2.any():
        hw_h[m2] = rng.uniform(30.0, 56.0, size=int(m2.sum()))

    fam_h = rng.random(count) < params.fam_prob
    theta_h = params.theta_med * np.exp(0.75 * rng.standard_normal(count))
    if m2.any():
        theta_h[m2] += params.theta_inc_n2

    lambda_h = rng.uniform(1.0, 10.0, size=count)
    c_coord = rng.uniform(0.0, 0.5, size=count)
    if params.p3_alt_beta:
        s_h = rng.beta(1.3018, 3.3847, size=count) * 0.9
    else:
        s_h = rng.beta(2.6020, 7.3716, size=count) * 0.9
    assert float(s_h.min()) >= 0.0 and float(s_h.max()) <= 0.9

    return {
        "y_h": y_h,
        "w_init": w_h,
        "l_h": l_h,
        "e_h": e_h,
        "r_h": r_h,
        "dbt_h": dbt_h,
        "heq_h": heq_h,
        "lat": lat,
        "lon": lon,
        "zone": zone,
        "n_h": n_h,
        "hw_h": hw_h,
        "fam_h": fam_h,
        "theta_h": theta_h,
        "lambda_h": lambda_h,
        "c_coord": c_coord,
        "s_h": s_h,
    }


class PlannerLeaderAgent(mesa.Agent):
    """Stackelberg leader holding policy levers (V, tau, F) and managing the Care Fund."""

    def __init__(self, model: "ElderCareStackelbergModel", v: float, tau: float, f: float) -> None:
        super().__init__(model)
        self.v_target = float(v)
        self.tau_target = float(tau)
        self.f_target = float(f)
        self.fund: float = 0.0

    def current_levers(self, t: int) -> tuple[float, float, float]:
        if t < BURN_IN_STEPS:
            v, tau, f = 0.0, 0.0, 20.0
        else:
            v, tau, f = self.v_target, self.tau_target, self.f_target
        # [CODE lever discipline]
        assert 0.0 <= v <= 500.0
        assert 0.0 <= tau <= 0.05
        assert 20.0 <= f <= 35.0
        if t < BURN_IN_STEPS:
            assert (v, tau, f) == (0.0, 0.0, 20.0)
        return v, tau, f


class RaaSVendorAgent(mesa.Agent):
    """Tier-1 follower: RaaS vendor with 19-arm quarterly epsilon-greedy pricing bandit."""

    def __init__(self, model: "ElderCareStackelbergModel", p_r0: float, raas_enabled: bool) -> None:
        super().__init__(model)
        self.raas_enabled = raas_enabled
        self.exited = not raas_enabled
        self.exit_month: int = -1
        self.q_values = np.zeros(len(VENDOR_ARMS), dtype=np.float64)
        self.arm_idx = int(np.argmin(np.abs(VENDOR_ARMS - p_r0)))
        self.p_rt = float(VENDOR_ARMS[self.arm_idx])
        self.quarter_profits: list[float] = []
        self.profit_history: list[float] = []

    def decide_quarter(self, t: int, rng: np.random.Generator, eps: float, lr: float) -> None:
        if self.exited:
            return
        if t > 0 and len(self.quarter_profits) > 0:
            mean_pi = float(np.mean(self.quarter_profits))
            self.q_values[self.arm_idx] += lr * (mean_pi - self.q_values[self.arm_idx])
            self.quarter_profits.clear()
        if t > 0:
            if rng.random() < eps:
                self.arm_idx = int(rng.integers(0, len(VENDOR_ARMS)))
            else:
                # Lowest price breaks ties (VENDOR_ARMS is sorted ascending)
                max_q = float(np.max(self.q_values))
                self.arm_idx = int(np.flatnonzero(self.q_values >= max_q - 1e-12)[0])
        self.p_rt = float(VENDOR_ARMS[self.arm_idx])

    def record_month_profit(self, t: int, pi_r: float) -> bool:
        """Record monthly profit and evaluate absorbing exit rule at t >= 36."""
        if self.exited:
            return False
        self.quarter_profits.append(pi_r)
        self.profit_history.append(pi_r)
        if t >= 36 and len(self.profit_history) >= 12:
            trailing_12 = sum(self.profit_history[-12:])
            if trailing_12 < 0.0:
                self.exited = True
                self.exit_month = t
                return True
        return False


class HomeCareAgencyAgent(mesa.Agent):
    """Tier-1 follower: Home-care agency k in territory k // 2 with 8-arm markup bandit."""

    def __init__(
        self,
        model: "ElderCareStackelbergModel",
        agency_idx: int,
        p_k0: float,
        wbar_k0: float,
        beta_ben: float,
    ) -> None:
        super().__init__(model)
        self.agency_idx = agency_idx
        self.territory = agency_idx // 2
        self.q_values = np.zeros(len(AGENCY_ARMS), dtype=np.float64)
        self.arm_idx = int(np.argmin(np.abs(AGENCY_ARMS - 0.15)))  # initial arm m=0.15
        self.m_kt = float(AGENCY_ARMS[self.arm_idx])
        raw_ohr = p_k0 / 1.15 - wbar_k0 * (1.0 + beta_ben)
        self.overhead_clamp_bound = raw_ohr < 2.0
        self.o_hr = max(2.0, raw_ohr)
        self.wbar_kt = wbar_k0
        self.u_kt = wbar_k0 * (1.0 + beta_ben) + self.o_hr
        self.p_kt = self.u_kt * (1.0 + self.m_kt)
        self.quarter_profits: list[float] = []

    def decide_quarter(self, t: int, rng: np.random.Generator, eps: float, lr: float) -> None:
        if t > 0 and len(self.quarter_profits) > 0:
            mean_pi = float(np.mean(self.quarter_profits))
            self.q_values[self.arm_idx] += lr * (mean_pi - self.q_values[self.arm_idx])
            self.quarter_profits.clear()
        if t > 0:
            if rng.random() < eps:
                self.arm_idx = int(rng.integers(0, len(AGENCY_ARMS)))
            else:
                max_q = float(np.max(self.q_values))
                self.arm_idx = int(np.flatnonzero(self.q_values >= max_q - 1e-12)[0])
        self.m_kt = float(AGENCY_ARMS[self.arm_idx])


def _compute_master_order(lat_s: np.ndarray, lon_s: np.ndarray, ids_s: np.ndarray, dmat: np.ndarray) -> np.ndarray:
    """Nearest-neighbor tour starting at member nearest centroid (ties broken by lower household id)."""
    m = len(ids_s)
    c_lat = float(lat_s.mean())
    c_lon = float(lon_s.mean())
    c_dists = np.array([haversine_km_scalar(c_lat, c_lon, float(lat_s[i]), float(lon_s[i])) for i in range(m)])
    # Tie break by lower household id
    start_pos = int(np.lexsort((ids_s, c_dists))[0])
    order = [start_pos]
    remaining = set(range(m)) - {start_pos}
    cur = start_pos
    while remaining:
        nxt = min(remaining, key=lambda idx: (float(dmat[cur, idx]), int(ids_s[idx])))
        order.append(nxt)
        remaining.remove(nxt)
        cur = nxt
    return np.array(order, dtype=np.int64)


def _evaluate_coalition_cost_and_feas(
    pi_local: np.ndarray,
    dmat_local: np.ndarray,
    nv_local: np.ndarray,
    l_local: np.ndarray,
    subset_mask: int,
    m_min: float,
    v_km: float,
) -> tuple[float, bool]:
    """Compute exact c_S(T) and 10h daily feasibility over T using FIXED master order pi_S."""
    ordered_pos = [pos for pos in pi_local if (subset_mask >> int(pos)) & 1]
    k = len(ordered_pos)
    if k == 0:
        return 0.0, True
    if k == 1:
        p0 = ordered_pos[0]
        return float(nv_local[p0] * max(l_local[p0], m_min)), True

    # Sort unique visit counts ascending to evaluate day-blocks in O(k) instead of O(30)
    nvs = sorted({int(nv_local[p]) for p in ordered_pos})
    prev_nv = 0
    total_hours = 0.0
    for nv_cut in nvs:
        days = nv_cut - prev_nv
        prev_nv = nv_cut
        active = [p for p in ordered_pos if int(nv_local[p]) >= nv_cut]
        na = len(active)
        if na == 1:
            p0 = active[0]
            day_hr = max(float(l_local[p0]), m_min)
        else:
            dist_km = 0.0
            for idx in range(na - 1):
                dist_km += float(dmat_local[active[idx], active[idx + 1]])
            travel_hr = dist_km / v_km
            l_sum = sum(float(l_local[p]) for p in active)
            raw_hr = l_sum + travel_hr
            if raw_hr > 10.0 + 1e-12:
                return math.inf, False
            day_hr = max(raw_hr, m_min)
        total_hours += days * day_hr
    return total_hours, True


def solve_coalition_shapley(
    lat_s: np.ndarray,
    lon_s: np.ndarray,
    ids_s: np.ndarray,
    nv_s: np.ndarray,
    l_s: np.ndarray,
    p_kt: float,
    m_min: float,
    v_km: float,
    dmat_s: np.ndarray,
) -> tuple[np.ndarray, float, dict[int, float], float, np.ndarray]:
    """Evaluate exact Shapley value, v(S), c_S(T) table, c_S(S), and master order for coalition S."""
    m = len(ids_s)
    pi_local = _compute_master_order(lat_s, lon_s, ids_s, dmat_s)
    solo_costs = p_kt * nv_s * np.maximum(l_s, m_min)
    c_table: dict[int, float] = {0: 0.0}
    v_table: dict[int, float] = {0: 0.0}
    for mask in range(1, 1 << m):
        if mask & (mask - 1) == 0:
            idx = int(math.log2(mask))
            c_val = float(solo_costs[idx])
            feasible = True
        else:
            hrs, feasible = _evaluate_coalition_cost_and_feas(
                pi_local, dmat_s, nv_s, l_s, mask, m_min, v_km
            )
            c_val = p_kt * hrs if feasible else math.inf
        assert math.isfinite(c_val), f"[CODE pooling rule] Infinite c_S(T) for mask {mask}"
        c_table[mask] = c_val
        solo_sum = sum(float(solo_costs[i]) for i in range(m) if (mask >> i) & 1)
        v_table[mask] = solo_sum - c_val

    weights = SHAPLEY_W[m]
    phi = np.zeros(m, dtype=np.float64)
    for i in range(m):
        bit_i = 1 << i
        acc = 0.0
        for t_mask in range(1 << m):
            if t_mask & bit_i:
                continue
            t_size = t_mask.bit_count()
            acc += weights[t_size] * (v_table[t_mask | bit_i] - v_table[t_mask])
        phi[i] = acc

    full_mask = (1 << m) - 1
    return phi, v_table[full_mask], v_table, c_table[full_mask], pi_local


def run_shapley_pooling_for_agency(
    cand_indices: np.ndarray,
    hh_ids: np.ndarray,
    hh_lat: np.ndarray,
    hh_lon: np.ndarray,
    hh_nv: np.ndarray,
    hh_l: np.ndarray,
    hh_m_res: np.ndarray,
    hh_lambda: np.ndarray,
    hh_c_coord: np.ndarray,
    p_kt: float,
    params: SeedScenarioParams,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], int, int]:
    """Run greedy coalition formation + iterated exit + core check for one agency."""
    n_c = len(cand_indices)
    if n_c < 2:
        return [], 0, 0

    dmat = haversine_km_matrix(hh_lat[cand_indices], hh_lon[cand_indices], hh_lat[cand_indices], hh_lon[cand_indices])
    solo_costs = p_kt * hh_nv[cand_indices] * np.maximum(hh_l[cand_indices], params.m_min)

    # One uniform u_i per month per candidate
    u_accept = rng.random(n_c)
    order = rng.permutation(n_c)
    assigned = np.zeros(n_c, dtype=bool)
    proto_coalitions: list[list[int]] = []

    for i_local in order:
        if assigned[i_local]:
            continue
        s_list = [int(i_local)]
        assigned[i_local] = True
        # Current v(S) = 0 for singleton
        cur_v = 0.0
        # Scan unassigned j by ascending distance to i_local
        dists_to_i = dmat[i_local]
        sorted_j = np.argsort(dists_to_i, kind="stable")
        while len(s_list) < 4:
            added = False
            for j_local in sorted_j:
                j_int = int(j_local)
                if assigned[j_int]:
                    continue
                if dists_to_i[j_int] > params.r_pool:
                    break
                # Check pairwise distance <= r_pool with all current members of S
                if any(dmat[m_loc, j_int] > params.r_pool for m_loc in s_list):
                    continue
                trial = s_list + [j_int]
                sub_d = dmat[np.ix_(trial, trial)]
                pi_tr = _compute_master_order(
                    hh_lat[cand_indices[trial]], hh_lon[cand_indices[trial]], hh_ids[cand_indices[trial]], sub_d
                )
                hrs, feas = _evaluate_coalition_cost_and_feas(
                    pi_tr, sub_d, hh_nv[cand_indices[trial]], hh_l[cand_indices[trial]],
                    (1 << len(trial)) - 1, params.m_min, params.v_km
                )
                if not feas:
                    continue
                trial_v = float(solo_costs[trial].sum()) - p_kt * hrs
                if trial_v - cur_v > 1e-9:
                    s_list = trial
                    assigned[j_int] = True
                    cur_v = trial_v
                    added = True
                    break
            if not added:
                break
        if len(s_list) >= 2:
            proto_coalitions.append(s_list)

    finalized: list[dict[str, Any]] = []
    core_violations = 0
    for s_list in proto_coalitions:
        cur = list(s_list)
        while len(cur) >= 2:
            sub_idx = cand_indices[cur]
            sub_d = dmat[np.ix_(cur, cur)]
            phi, v_s, v_table, c_s, _ = solve_coalition_shapley(
                hh_lat[sub_idx],
                hh_lon[sub_idx],
                hh_ids[sub_idx],
                hh_nv[sub_idx],
                hh_l[sub_idx],
                p_kt,
                params.m_min,
                params.v_km,
                sub_d,
            )
            # Bounded rational acceptance check
            exits = []
            for pos, loc_i in enumerate(cur):
                if phi[pos] < 0.0:
                    exits.append(pos)
                    continue
                hh_i = int(cand_indices[loc_i])
                logit_arg = float(hh_lambda[hh_i]) * (
                    10.0 * float(phi[pos]) / max(float(hh_m_res[hh_i]), 1e-9) - float(hh_c_coord[hh_i])
                )
                logit_arg = max(-500.0, min(500.0, logit_arg))
                p_acc = 1.0 / (1.0 + math.exp(-logit_arg))
                if u_accept[loc_i] >= p_acc:
                    exits.append(pos)
            if not exits:
                # Finalize coalition S and run [CODE pooling rule] + core check
                m_len = len(cur)
                assert sub_d.max() <= params.r_pool + 1e-9, "[CODE pooling rule] r_pool violated"
                assert abs(float(phi.sum()) - v_s) <= 1e-6 * max(1.0, abs(v_s)), "[CODE pooling rule] Shapley efficiency"
                assert float(phi.min()) >= -1e-9, "[CODE pooling rule] negative phi"
                cs = solo_costs[cur] - phi
                assert np.all(cs <= solo_costs[cur] + 1e-6), "[CODE pooling rule] cs > solo"

                # Core violation check
                violated = False
                for t_mask in range(1, (1 << m_len)):
                    phi_sum_t = sum(float(phi[b]) for b in range(m_len) if (t_mask >> b) & 1)
                    if phi_sum_t < v_table[t_mask] - 1e-6:
                        violated = True
                        break
                if violated:
                    core_violations += 1

                finalized.append(
                    {
                        "hh_indices": cand_indices[cur],
                        "cs": cs,
                        "phi": phi,
                        "solo": solo_costs[cur],
                        "shift_hours": c_s / p_kt,
                        "lat": float(hh_lat[sub_idx].mean()),
                        "lon": float(hh_lon[sub_idx].mean()),
                    }
                )
                break
            else:
                exit_set = set(exits)
                cur = [cur[pos] for pos in range(len(cur)) if pos not in exit_set]

    return finalized, len(finalized), core_violations


class ElderCareStackelbergModel(mesa.Model):
    """Mesa 3.3 Stackelberg ABM with vectorized NumPy households and aides."""

    def __init__(
        self,
        seed: int,
        scenario: str,
        v: float,
        tau: float,
        f: float,
        raas_enabled: bool = True,
        tracts: TractData | None = None,
        lhs_table: dict[int, dict[str, float]] | None = None,
        cfg: SimConfig = SimConfig(),
    ) -> None:
        super().__init__(seed=seed)
        self.sim_seed = int(seed)
        self.scenario = scenario
        self.raas_enabled = raas_enabled
        self.cfg = cfg
        self.tracts = tracts if tracts is not None else load_tract_data(cfg)
        self.lhs_table = lhs_table if lhs_table is not None else build_lhs_table()
        self.params = get_seed_params(self.sim_seed, scenario, self.lhs_table, cfg)

        # Tier-0 Leader and Tier-1 Followers
        self.leader = PlannerLeaderAgent(self, v, tau, f)
        self.vendor = RaaSVendorAgent(self, self.params.p_R0, raas_enabled=raas_enabled)

        # Initialize households at t=0
        rng_h = stage_rng(self.sim_seed, 0, STAGE_INIT_POP)
        pop0 = _sample_fresh_households(rng_h, N_H, self.params, self.tracts, initial_t0=True)
        self.hh_id = np.arange(N_H, dtype=np.int64)
        self.next_hh_id = N_H
        self.hh_y = pop0["y_h"]
        self.hh_l = pop0["l_h"]
        self.hh_e = pop0["e_h"]
        self.hh_r = pop0["r_h"]
        self.hh_dbt = pop0["dbt_h"]
        self.hh_heq = pop0["heq_h"]
        self.hh_lat = pop0["lat"]
        self.hh_lon = pop0["lon"]
        self.hh_zone = pop0["zone"]
        self.hh_n = pop0["n_h"]
        self.hh_hw = pop0["hw_h"]
        self.hh_fam = pop0["fam_h"]
        self.hh_theta = pop0["theta_h"]
        self.hh_lambda = pop0["lambda_h"]
        self.hh_c_coord = pop0["c_coord"]
        self.hh_s = pop0["s_h"]

        self.hh_mode_prev = np.full(N_H, -1, dtype=np.int64)
        self.hh_agency_prev = np.full(N_H, -1, dtype=np.int64)
        self.hh_fill_prev = np.ones((N_H, N_MODES), dtype=np.float64)
        self.hh_cs_prev = np.zeros(N_H, dtype=np.float64)
        self.hh_pooled_prev = np.zeros(N_H, dtype=bool)
        self.hh_cs_prev_mode = np.full(N_H, -1, dtype=np.int64)
        self.hh_cs_prev_n = np.zeros(N_H, dtype=np.int64)

        self.hh_ever_raas = np.zeros(N_H, dtype=bool)
        self.hh_raas_active_prev = np.zeros(N_H, dtype=bool)
        self.hh_raas_failed_repair = np.zeros(N_H, dtype=bool)
        self.hh_ae_prev = np.zeros(N_H, dtype=bool)
        self.hh_need_changed_prev = np.zeros(N_H, dtype=bool)
        self.hh_forced_review_next = np.zeros(N_H, dtype=bool)

        # Medicaid and CH tracking
        self.hh_started_above_alim = (self.hh_l + self.hh_r) > self.params.a_lim
        self.hh_mcd_wait = np.zeros(N_H, dtype=np.int64)
        self.hh_mcd_elig = np.zeros(N_H, dtype=bool)
        self.hh_mcd_spenddown_recorded = np.zeros(N_H, dtype=bool)
        self.hh_first_oop_month = np.full(N_H, -1, dtype=np.int64)

        # Initialize aides at t=0
        rng_a = stage_rng(self.sim_seed, 0, STAGE_INIT_AIDES)
        h_need0 = np.where(self.hh_n > 0, 4.33 * self.hh_hw, 0.0)
        d0 = float((h_need0 * 0.6).sum())
        n_a = max(10, int(math.ceil(d0 * (1.0 + self.params.slack) / (0.8 * H_A))))
        self.n_a = n_a

        b_raw = sample_h3_base_wages(rng_a, n_a, h3_mode=cfg.h3_mode)
        self.aide_b_raw = b_raw
        self.aide_b = b_raw * self.params.nu
        self.aide_o = self.aide_b * rng_a.uniform(0.85, 1.05, size=n_a)
        self.aide_beta_val = rng_a.uniform(0.0, 0.15, size=n_a)

        tract_weights_a = (1.0 / self.tracts.income_all) ** self.params.aide_inc_exp
        tract_weights_a /= tract_weights_a.sum()
        a_tracts = rng_a.choice(self.tracts.n_all, size=n_a, p=tract_weights_a)
        self.aide_lat, self.aide_lon = jitter_lat_lon(
            self.tracts.lat_all[a_tracts], self.tracts.lon_all[a_tracts], self.params.jitter_sd_km, rng_a
        )
        self.aide_zone = self.tracts.zone_all[a_tracts].copy()
        self.aide_sector = np.where(rng_a.random(n_a) < 0.8, SEC_AGENCY, SEC_GRAY).astype(np.int64)
        self.aide_agency = np.full(n_a, -1, dtype=np.int64)
        ag_mask = self.aide_sector == SEC_AGENCY
        if ag_mask.any():
            self.aide_agency[ag_mask] = 2 * self.aide_zone[ag_mask] + rng_a.integers(0, 2, size=int(ag_mask.sum()))
        self.aide_f_prev = np.full(n_a, 0.8, dtype=np.float64)
        self.aide_dbar_prev = np.full(n_a, 8.0, dtype=np.float64)
        self.aide_low_util_streak = np.zeros(n_a, dtype=np.int64)

        # Initialize 10 agencies (2 per territory)
        n_agencies = 2 * cfg.z_territories
        p_k0_arr = self.params.p0 * rng_a.uniform(0.9, 1.1, size=n_agencies)
        self.agencies: list[HomeCareAgencyAgent] = []
        self.g_t: float = 0.0
        self.f_agency_prev: float = 0.8
        self.f_gray_prev: float = 0.8
        self.mcd_acc_rate_prev: float = 1.0
        self.burnin_cal_stats: dict[str, float] = {}

        b_med_nu = float(np.median(self.aide_b))
        for k in range(n_agencies):
            k_mask = (self.aide_sector == SEC_AGENCY) & (self.aide_agency == k)
            wbar_k0 = float(np.maximum(20.0, self.aide_b[k_mask]).mean()) if k_mask.any() else max(20.0, b_med_nu)
            self.agencies.append(HomeCareAgencyAgent(self, k, float(p_k0_arr[k]), wbar_k0, self.params.beta_ben))

        self.overhead_clamp_count = sum(1 for ag in self.agencies if ag.overhead_clamp_bound)
        self.t = 0
        self.step_records: list[dict[str, float]] = []

        # Per-household trajectory arrays for exact paired CH2 & CH3 retention (t = 24..143)
        self.trace_paid_hours = np.zeros((N_H, STEPS - BURN_IN_STEPS), dtype=np.float32)
        self.trace_ae = np.zeros((N_H, STEPS - BURN_IN_STEPS), dtype=np.bool_)
        self.trace_raas_active = np.zeros((N_H, STEPS - BURN_IN_STEPS), dtype=np.bool_)
        self.trace_raas_oop = np.full((N_H, STEPS - BURN_IN_STEPS), np.nan, dtype=np.float32)
        self.trace_v_elig = np.zeros((N_H, STEPS - BURN_IN_STEPS), dtype=bool)
        self.trace_hh_id = np.zeros((N_H, STEPS - BURN_IN_STEPS), dtype=np.int32)

        # Cumulative CH1 & diagnostic counters over t >= 24
        self.ch1_onset_count = 0
        self.ch1_onset_liq12_count = 0
        self.ch1_rev_total = 0.0
        self.ch1_rev_topdecile = 0.0
        self.ch1_death_lags: list[int] = []
        self.total_vout = 0.0
        self.total_sup = 0.0
        self.total_mcd_base_outlay = 0.0
        self.vendor_rev_t24 = 0.0
        self.vendor_pi_t24 = 0.0

    def snapshot(self) -> dict[str, Any]:
        """Return an isolated deep copy of all state at t=24 for exact CRN branching."""
        skip = {"_user_step", "step", "random", "_rng", "_agents", "_agents_by_type", "_all_agents"}
        state = {k: copy.deepcopy(v) for k, v in self.__dict__.items() if k not in skip}
        state["tracts"] = self.tracts
        state["lhs_table"] = self.lhs_table
        state["params"] = self.params
        state["cfg"] = self.cfg
        return state

    @classmethod
    def from_snapshot(cls, snap: dict[str, Any], v: float, tau: float, f: float) -> "ElderCareStackelbergModel":
        """Reconstruct model from a t=24 burn-in snapshot and apply committed levers."""
        obj = cls.__new__(cls)
        new_dict = {
            k: copy.deepcopy(v_val)
            for k, v_val in snap.items()
            if k not in {"tracts", "lhs_table", "params", "cfg"}
        }
        new_dict["tracts"] = snap["tracts"]
        new_dict["lhs_table"] = snap["lhs_table"]
        new_dict["params"] = snap["params"]
        new_dict["cfg"] = snap["cfg"]
        mesa.Model.__init__(obj, seed=snap["sim_seed"])
        obj.__dict__.update(new_dict)
        # Re-bind mesa agent model pointers and set committed policy levers
        obj.leader.model = obj
        obj.leader.v_target = float(v)
        obj.leader.tau_target = float(tau)
        obj.leader.f_target = float(f)
        obj.vendor.model = obj
        for ag in obj.agencies:
            ag.model = obj
        return obj

    def _taper(self, y: np.ndarray | float) -> np.ndarray | float:
        y_lo = self.params.y_lo
        y_hi = self.params.y_hi
        y_arr = np.asarray(y, dtype=np.float64)
        out = np.where(y_arr <= y_lo, 1.0, np.where(y_arr < y_hi, (y_hi - y_arr) / (y_hi - y_lo), 0.0))
        return float(out) if np.ndim(y) == 0 else out

    def _calc_raas_hours(self, idx: np.ndarray | slice) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return H_h, H_ADL, H_oth, H_hum_R, H_sub_R, H_induced_R for households."""
        n = self.hh_n[idx]
        h_h = np.where(n > 0, 4.33 * self.hh_hw[idx], 0.0)
        f_adl = np.where(n == 2, self.params.f_adl_2, np.where(n == 1, self.params.f_adl_1, 0.0))
        h_adl = f_adl * h_h
        h_oth = h_h - h_adl
        dh = self.hh_s[idx] * (h_oth + self.params.psi * h_adl) - self.params.kappa_alert
        h_hum = h_h - dh
        h_sub = np.maximum(dh, 0.0)
        h_ind = np.maximum(-dh, 0.0)
        return h_h, h_adl, h_oth, h_hum, h_sub, h_ind

    def _calc_nv(self, n: np.ndarray, h_hours: np.ndarray) -> np.ndarray:
        """Compute visit counts nv_h (spec Section 3)."""
        nv = np.zeros(len(n), dtype=np.int64)
        m2 = n == 2
        m1 = n == 1
        nv[m2] = 30
        if m1.any():
            nv[m1] = np.minimum(30, np.maximum(4, np.rint(h_hours[m1] / 2.0).astype(np.int64)))
        return nv

    def step(self) -> None:
        """Execute one monthly Stackelberg step (9 steps in spec Section 13)."""
        t = self.t
        p = self.params
        v_lev, tau_lev, f_lev = self.leader.current_levers(t)
        assert np.array_equal(self.aide_b, self.aide_b_raw * p.nu), "[CODE H3 fidelity] b_j mutated"

        # ------------------------------------------------------------------
        # (1) Tier-1 followers (t mod 3 == 0) + labor prices
        # ------------------------------------------------------------------
        rng_t1 = stage_rng(self.sim_seed, t, STAGE_TIER1)
        if t % 3 == 0:
            self.vendor.decide_quarter(t, rng_t1, p.bandit_eps, p.bandit_lr)
            for ag in self.agencies:
                ag.decide_quarter(t, rng_t1, p.bandit_eps, p.bandit_lr)

        w_jt = np.maximum(f_lev, self.aide_b * (1.0 + self.g_t))
        b_med = float(np.median(self.aide_b))
        wbars = np.zeros(len(self.agencies), dtype=np.float64)
        for k, ag in enumerate(self.agencies):
            k_mask = (self.aide_sector == SEC_AGENCY) & (self.aide_agency == k)
            wbar_kt = float(w_jt[k_mask].mean()) if k_mask.any() else max(f_lev, b_med * (1.0 + self.g_t))
            wbars[k] = wbar_kt
            ag.wbar_kt = wbar_kt
            ag.u_kt = wbar_kt * (1.0 + p.beta_ben) + ag.o_hr
            ag.p_kt = ag.u_kt * (1.0 + ag.m_kt)

        p_kt_arr = np.array([ag.p_kt for ag in self.agencies], dtype=np.float64)
        u_kt_arr = np.array([ag.u_kt for ag in self.agencies], dtype=np.float64)
        p_gray_t = (1.0 + p.mu_g) * float(wbars.mean())
        r_mcd_t = p.r_mcd0 * (1.0 + p.zeta * max(0.0, f_lev - 23.18) / 23.18)
        p_rt = self.vendor.p_rt

        # ------------------------------------------------------------------
        # (2) Demography: deaths -> estates -> Rev_t; replacements; transitions
        # ------------------------------------------------------------------
        rng_dem = stage_rng(self.sim_seed, t, STAGE_DEMOGRAPHY)
        mort_p = p.m0 * (1.0 + 2.0 * (self.hh_n == 2)) * (1.0 + 1.5 * self.hh_ae_prev)
        died = rng_dem.random(N_H) < mort_p
        n_deaths = int(died.sum())

        rev_t = 0.0
        if n_deaths > 0:
            x_estate = np.maximum(0.0, self.hh_l[died] + self.hh_r[died] + self.hh_e[died] - self.hh_dbt[died])
            avoid_fac = 1.0 - p.eps_av * (tau_lev / 0.05)
            b_estate = np.maximum(0.0, x_estate - p.ex) * avoid_fac
            rev_each = tau_lev * b_estate
            rev_t = float(rev_each.sum())
            # [CODE fund and earmark] checks
            if tau_lev == 0.0:
                assert rev_t == 0.0, "[CODE fund and earmark] Rev_t nonzero when tau=0"
            assert rev_t <= tau_lev * float(np.maximum(0.0, x_estate - p.ex).sum()) + 1e-6

            if t >= BURN_IN_STEPS:
                self.ch1_rev_total += rev_t
                self.ch1_rev_topdecile += float(rev_each[x_estate >= p.w_nat90].sum())
                oop_started = self.hh_first_oop_month[died]
                for fm in oop_started[oop_started >= 0]:
                    self.ch1_death_lags.append(t - int(fm))

            # Replace deaths immediately with fresh n=0 households
            rep = _sample_fresh_households(rng_dem, n_deaths, p, self.tracts, initial_t0=False)
            d_idx = np.flatnonzero(died)
            self.hh_id[d_idx] = np.arange(self.next_hh_id, self.next_hh_id + n_deaths, dtype=np.int64)
            self.next_hh_id += n_deaths
            self.hh_y[d_idx] = rep["y_h"]
            self.hh_l[d_idx] = rep["l_h"]
            self.hh_e[d_idx] = rep["e_h"]
            self.hh_r[d_idx] = rep["r_h"]
            self.hh_dbt[d_idx] = rep["dbt_h"]
            self.hh_heq[d_idx] = rep["heq_h"]
            self.hh_lat[d_idx] = rep["lat"]
            self.hh_lon[d_idx] = rep["lon"]
            self.hh_zone[d_idx] = rep["zone"]
            self.hh_n[d_idx] = 0
            self.hh_hw[d_idx] = 0.0
            self.hh_fam[d_idx] = rep["fam_h"]
            self.hh_theta[d_idx] = rep["theta_h"]
            self.hh_lambda[d_idx] = rep["lambda_h"]
            self.hh_c_coord[d_idx] = rep["c_coord"]
            self.hh_s[d_idx] = rep["s_h"]
            self.hh_mode_prev[d_idx] = -1
            self.hh_agency_prev[d_idx] = -1
            self.hh_fill_prev[d_idx] = 1.0
            self.hh_cs_prev[d_idx] = 0.0
            self.hh_pooled_prev[d_idx] = False
            self.hh_cs_prev_mode[d_idx] = -1
            self.hh_cs_prev_n[d_idx] = 0
            self.hh_ever_raas[d_idx] = False
            self.hh_raas_active_prev[d_idx] = False
            self.hh_raas_failed_repair[d_idx] = False
            self.hh_ae_prev[d_idx] = False
            self.hh_need_changed_prev[d_idx] = False
            self.hh_forced_review_next[d_idx] = False
            self.hh_started_above_alim[d_idx] = (self.hh_l[d_idx] + self.hh_r[d_idx]) > p.a_lim
            self.hh_mcd_wait[d_idx] = 0
            self.hh_mcd_elig[d_idx] = False
            self.hh_mcd_spenddown_recorded[d_idx] = False
            self.hh_first_oop_month[d_idx] = -1

        assert len(self.hh_id) == N_H, "[CODE headcount] N_h != 2000"

        # Survivors: AE consequences (n -> 2 w.p. 0.5), then 0->1 and 1->2 transitions
        surv = ~died
        prev_n_surv = self.hh_n.copy()
        need_changed = np.zeros(N_H, dtype=bool)
        ae_promote_draw = rng_dem.random(N_H)
        onset_draw = rng_dem.random(N_H)
        prog_draw = rng_dem.random(N_H)
        hw1_draw = rng_dem.uniform(8.0, 20.0, size=N_H)
        hw2_draw = rng_dem.uniform(30.0, 56.0, size=N_H)
        churn_draw = rng_dem.random(N_H)

        ae_to_n2 = surv & self.hh_ae_prev & (self.hh_n < 2) & (ae_promote_draw < 0.5)
        onset_01 = surv & (~ae_to_n2) & (self.hh_n == 0) & (onset_draw < p.onset_haz)
        prog_12 = surv & (~ae_to_n2) & (self.hh_n == 1) & (prog_draw < p.prog_haz)

        if onset_01.any():
            self.hh_n[onset_01] = 1
            self.hh_hw[onset_01] = hw1_draw[onset_01]
            need_changed[onset_01] = True

        became_n2 = ae_to_n2 | prog_12
        if became_n2.any():
            self.hh_n[became_n2] = 2
            self.hh_hw[became_n2] = hw2_draw[became_n2]
            self.hh_theta[became_n2] += p.theta_inc_n2
            need_changed[became_n2] = True

        # Track ch1_liquid12 strictly at care onset (0 -> 1 or 0 -> 2)
        if t >= BURN_IN_STEPS:
            onset_0_to_pos = np.flatnonzero(surv & (prev_n_surv == 0) & (self.hh_n > 0))
            if len(onset_0_to_pos) > 0:
                zones_on = self.hh_zone[onset_0_to_pos]
                p_zone_min = np.minimum(p_kt_arr[2 * zones_on], p_kt_arr[2 * zones_on + 1])
                h_on = 4.33 * self.hh_hw[onset_0_to_pos]
                liq_ok = self.hh_l[onset_0_to_pos] >= 12.0 * p_zone_min * h_on
                self.ch1_onset_count += len(onset_0_to_pos)
                self.ch1_onset_liq12_count += int(liq_ok.sum())

        # RaaS churn w.p. 0.3 on need-state change (independent of review)
        churn_on_change = need_changed & self.hh_raas_active_prev & (churn_draw < 0.3)
        if churn_on_change.any():
            self.hh_raas_active_prev[churn_on_change] = False
            # Drop R component from mode_prev cleanly
            self.hh_mode_prev[churn_on_change & (self.hh_mode_prev == MODE_AG_R)] = MODE_AG
            self.hh_mode_prev[churn_on_change & (self.hh_mode_prev == MODE_INF_R)] = MODE_INF
        self.hh_ae_prev[:] = False

        # ------------------------------------------------------------------
        # (3) Tier-2 followers: aides choose sector
        # ------------------------------------------------------------------
        rng_aide = stage_rng(self.sim_seed, t, STAGE_AIDE_CHOICE)
        travel_cost = p.c_km * self.aide_dbar_prev * p.trips_per_month
        f_ag_eval = np.where(self.aide_sector == SEC_AGENCY, self.aide_f_prev, self.f_agency_prev)
        u_ag = (1.0 + self.aide_beta_val) * w_jt * H_A * f_ag_eval - travel_cost
        u_gr = p_gray_t * H_A * self.f_gray_prev - p.pi_det * p.pen_w - travel_cost
        u_out = self.aide_o * H_A
        u_aide = np.column_stack([u_ag, u_gr, u_out])
        for s_idx in range(3):
            u_aide[self.aide_sector != s_idx, s_idx] -= p.switching_cost_aide

        aide_review = (rng_aide.random(self.n_a) < 0.15) | (self.aide_low_util_streak >= 2)
        if aide_review.any():
            logits_a = (p.lambda_a / 1000.0) * u_aide[aide_review]
            logits_a -= logits_a.max(axis=1, keepdims=True)
            exp_a = np.exp(logits_a)
            probs_a = exp_a / exp_a.sum(axis=1, keepdims=True)
            assert np.all(np.abs(probs_a.sum(axis=1) - 1.0) <= 1e-9), "[CODE choice] aide logit sum"
            cdf_a = np.cumsum(probs_a, axis=1)
            u_draw_a = rng_aide.random(int(aide_review.sum()))[:, None]
            chosen_sec = np.argmax(u_draw_a < cdf_a, axis=1)

            rev_idx = np.flatnonzero(aide_review)
            old_sec = self.aide_sector[rev_idx]
            self.aide_sector[rev_idx] = chosen_sec
            moved_to_ag = rev_idx[(chosen_sec == SEC_AGENCY) & (old_sec != SEC_AGENCY)]
            if len(moved_to_ag) > 0:
                z_m = self.aide_zone[moved_to_ag]
                k0 = 2 * z_m
                k1 = 2 * z_m + 1
                w0 = wbars[k0]
                w1 = wbars[k1]
                ties = np.abs(w0 - w1) <= 1e-12
                pick = np.where(w0 > w1, k0, k1)
                if ties.any():
                    pick[ties] = 2 * z_m[ties] + rng_aide.integers(0, 2, size=int(ties.sum()))
                self.aide_agency[moved_to_ag] = pick
            self.aide_agency[self.aide_sector != SEC_AGENCY] = -1

        # ------------------------------------------------------------------
        # (4) Tier-2 followers: households choose care mode
        # ------------------------------------------------------------------
        rng_hh = stage_rng(self.sim_seed, t, STAGE_HH_CHOICE)
        need_mask = self.hh_n > 0
        need_idx = np.flatnonzero(need_mask)
        hh_mode = np.full(N_H, MODE_NONE, dtype=np.int64)
        hh_agency = np.full(N_H, -1, dtype=np.int64)
        hh_h_all, hh_adl_all, hh_oth_all, hh_hum_r_all, hh_sub_r_all, hh_ind_r_all = self._calc_raas_hours(slice(None))

        if len(need_idx) > 0:
            n_need = len(need_idx)
            y_n = self.hh_y[need_idx]
            l_n = self.hh_l[need_idx]
            r_n = self.hh_r[need_idx]
            e_n = self.hh_e[need_idx]
            heq_n = self.hh_heq[need_idx]
            z_n = self.hh_zone[need_idx]
            h_n = hh_h_all[need_idx]
            h_hum_r = hh_hum_r_all[need_idx]
            h_sub_r = hh_sub_r_all[need_idx]
            nv_n = self._calc_nv(self.hh_n[need_idx], h_n)
            nv_r = nv_n

            m_res = y_n / 12.0 + (l_n + r_n) / p.t_rem
            d_inc = np.maximum(0.0, y_n / 12.0 - p.c_live)
            budget = d_inc + l_n + r_n + 0.5 * e_n * heq_n

            # Agency choice (sticky unless review or invalid)
            k0 = 2 * z_n
            k1 = 2 * z_n + 1
            p0_z = p_kt_arr[k0]
            p1_z = p_kt_arr[k1]
            p_min_z = np.minimum(p0_z, p1_z)
            # Logit agency choice within territory
            la0 = -p.lambda_p * (p0_z - p_min_z) / np.maximum(p_min_z, 1e-9)
            la1 = -p.lambda_p * (p1_z - p_min_z) / np.maximum(p_min_z, 1e-9)
            prob_k0 = np.exp(la0) / (np.exp(la0) + np.exp(la1))
            drawn_ag = np.where(rng_hh.random(n_need) < prob_k0, k0, k1)

            mode_prev_n = self.hh_mode_prev[need_idx]
            ag_prev_n = self.hh_agency_prev[need_idx]
            fill_prev_n = self.hh_fill_prev[need_idx]
            rationed_prev = np.zeros(n_need, dtype=bool)
            has_prev_m = (mode_prev_n >= 0) & (mode_prev_n < MODE_NONE)
            if has_prev_m.any():
                idx_p = np.flatnonzero(has_prev_m)
                rationed_prev[idx_p] = fill_prev_n[idx_p, mode_prev_n[idx_p]] < 1.0 - 1e-9

            forced_rev = (
                need_changed[need_idx]
                | rationed_prev
                | self.hh_forced_review_next[need_idx]
                | (t == 0)
                | (t == BURN_IN_STEPS)
                | (mode_prev_n < 0)
            )
            review_n = forced_rev | (rng_hh.random(n_need) < p.review_prob)
            self.hh_forced_review_next[need_idx] = False

            chosen_ag = np.where(
                review_n | (ag_prev_n < 0) | (ag_prev_n // 2 != z_n), drawn_ag, ag_prev_n
            )
            p_ag_n = p_kt_arr[chosen_ag]

            # Out-of-pocket expectations
            solo_ag_oop = p_ag_n * nv_n * np.maximum(h_n / np.maximum(nv_n, 1), p.m_min)
            solo_agr_oop = p_ag_n * nv_r * np.maximum(h_hum_r / np.maximum(nv_r, 1), p.m_min)

            use_pool_ag = (
                self.hh_pooled_prev[need_idx]
                & (self.hh_cs_prev_mode[need_idx] == MODE_AG)
                & (self.hh_cs_prev_n[need_idx] == self.hh_n[need_idx])
                & (~need_changed[need_idx])
            )
            use_pool_agr = (
                self.hh_pooled_prev[need_idx]
                & (self.hh_cs_prev_mode[need_idx] == MODE_AG_R)
                & (self.hh_cs_prev_n[need_idx] == self.hh_n[need_idx])
                & (~need_changed[need_idx])
            )
            oop_ag = np.where(use_pool_ag, self.hh_cs_prev[need_idx], solo_ag_oop)

            taper_n = self._taper(y_n)
            vpay_est = np.minimum(v_lev * taper_n, (1.0 - p.copay) * p_rt)
            # [CODE voucher bound]
            assert np.all(vpay_est <= np.minimum(v_lev * taper_n, (1.0 - p.copay) * p_rt) + 1e-9)
            if v_lev == 0.0:
                assert np.all(vpay_est == 0.0)
            else:
                assert np.all(vpay_est[y_n >= p.y_hi] == 0.0)
            raas_oop_est = p_rt - vpay_est

            oop_agr = np.where(use_pool_agr, self.hh_cs_prev[need_idx], solo_agr_oop) + raas_oop_est
            oop_inf = np.zeros(n_need, dtype=np.float64)
            oop_infr = raas_oop_est
            oop_gray = p_gray_t * h_n
            oop_mcd = np.maximum(0.0, y_n / 12.0 - p.pna)
            oop_none = np.zeros(n_need, dtype=np.float64)
            oop_mat = np.column_stack([oop_ag, oop_agr, oop_inf, oop_infr, oop_gray, oop_mcd, oop_none])

            # Qualities
            q_ag = np.ones(n_need, dtype=np.float64)
            q_agr = 1.0 - (1.0 - p.q_sub) * (h_sub_r / np.maximum(h_n, 1e-9))
            q_inf_m = p.q_inf * np.minimum(h_n, 60.0) / np.maximum(h_n, 1e-9)
            q_infr_m = (p.q_inf * np.minimum(h_hum_r, 60.0) + p.q_sub * h_sub_r) / np.maximum(h_n, 1e-9)
            q_gray = np.full(n_need, 0.9, dtype=np.float64)
            q_mcd = np.minimum(h_n, 200.0) / np.maximum(h_n, 1e-9)
            q_none = np.zeros(n_need, dtype=np.float64)
            q_mat = np.column_stack([q_ag, q_agr, q_inf_m, q_infr_m, q_gray, q_mcd, q_none])

            fill_exp = fill_prev_n.copy()
            fill_exp[:, MODE_MCD] = self.mcd_acc_rate_prev
            q_exp = q_mat * fill_exp

            # Feasibility
            feas = np.ones((n_need, N_MODES), dtype=bool)
            for m_i in (MODE_AG, MODE_AG_R, MODE_INF, MODE_INF_R, MODE_GRAY):
                feas[:, m_i] = oop_mat[:, m_i] <= budget + 1e-9
            if self.vendor.exited:
                feas[:, MODE_AG_R] = False
                feas[:, MODE_INF_R] = False
            no_fam = ~self.hh_fam[need_idx]
            feas[no_fam, MODE_INF] = False
            feas[no_fam, MODE_INF_R] = False
            mcd_ok = self.hh_mcd_elig[need_idx]
            feas[:, MODE_MCD] = mcd_ok
            # [CODE assets and Medicaid]
            assert np.all(feas[mcd_ok, MODE_MCD]), "[CODE assets and Medicaid] MCD missing from feasible set"

            # Utilities
            cons_term = np.log(np.maximum(p.c_floor, m_res[:, None] - oop_mat))
            u_mat = p.alpha_q * q_exp + cons_term
            u_mat[:, MODE_AG_R] -= self.hh_theta[need_idx]
            u_mat[:, MODE_INF_R] -= self.hh_theta[need_idx]
            fam_burd = p.chi_fam * np.minimum(h_n, 60.0) / 60.0
            u_mat[:, MODE_INF] -= fam_burd
            u_mat[:, MODE_INF_R] -= fam_burd
            u_mat[:, MODE_GRAY] -= p.pi_det * p.pen_h / np.maximum(m_res, 1e-9)
            for m_i in range(N_MODES):
                u_mat[(mode_prev_n >= 0) & (mode_prev_n != m_i), m_i] -= 0.5
            u_mat = np.where(feas, u_mat, -1e18)

            # Logit choice for reviewers or those whose prev mode became infeasible
            prev_feas = np.array(
                [bool(feas[i, mode_prev_n[i]]) if mode_prev_n[i] >= 0 else False for i in range(n_need)],
                dtype=bool,
            )
            do_choose = review_n | (~prev_feas)
            chosen_mode = mode_prev_n.copy()
            if do_choose.any():
                ch_idx = np.flatnonzero(do_choose)
                logits_h = self.hh_lambda[need_idx[ch_idx], None] * u_mat[ch_idx]
                logits_h = np.where(feas[ch_idx], logits_h, -1e18)
                logits_h -= logits_h.max(axis=1, keepdims=True)
                exp_h = np.where(feas[ch_idx], np.exp(np.maximum(-500.0, logits_h)), 0.0)
                probs_h = exp_h / exp_h.sum(axis=1, keepdims=True)
                assert np.all(np.abs(probs_h.sum(axis=1) - 1.0) <= 1e-9), "[CODE choice] hh logit sum"
                cdf_h = np.cumsum(probs_h, axis=1)
                u_draw_h = rng_hh.random(len(ch_idx))[:, None]
                chosen_mode[ch_idx] = np.argmax(u_draw_h < cdf_h, axis=1)

            hh_mode[need_idx] = chosen_mode
            ag_user = (chosen_mode == MODE_AG) | (chosen_mode == MODE_AG_R)
            hh_agency[need_idx[ag_user]] = chosen_ag[ag_user]

        # Check no RaaS subscriber if vendor exited or twin
        if self.vendor.exited:
            assert not np.any(MODE_HAS_R[hh_mode]), "[CODE headcount, choice and twin] RaaS chosen after exit"
        if not self.raas_enabled:
            assert not np.any(MODE_HAS_R[hh_mode]), "[CODE headcount, choice and twin] RaaS chosen in twin"

        # Determine active RaaS units (failed-under-repair units are inactive this month)
        raas_mode_chosen = MODE_HAS_R[hh_mode]
        raas_active = raas_mode_chosen & (~self.hh_raas_failed_repair)
        self.hh_ever_raas |= raas_active

        # Realized human hours needed (with RaaS active vs failed/non-RaaS)
        h_h_need = np.where(need_mask, hh_h_all, 0.0)
        h_hum = np.where(raas_active, hh_hum_r_all, h_h_need)
        h_sub = np.where(raas_active, hh_sub_r_all, 0.0)
        h_ind = np.where(raas_active, hh_ind_r_all, 0.0)
        hh_nv = self._calc_nv(self.hh_n, h_h_need)
        hh_l_visit = np.where(hh_nv > 0, h_hum / np.maximum(hh_nv, 1), 0.0)
        hh_m_res_all = self.hh_y / 12.0 + (self.hh_l + self.hh_r) / p.t_rem

        # ------------------------------------------------------------------
        # (5) Cooperative stage: Shapley-shared pooled shifts
        # ------------------------------------------------------------------
        rng_pool = stage_rng(self.sim_seed, t, STAGE_POOLING)
        ag_mask_all = (hh_mode == MODE_AG) | (hh_mode == MODE_AG_R)
        n_ag_hh = int(ag_mask_all.sum())
        coalitions_by_agency: dict[int, list[dict[str, Any]]] = {k: [] for k in range(len(self.agencies))}
        hh_pooled_now = np.zeros(N_H, dtype=bool)
        hh_cs_now = np.zeros(N_H, dtype=np.float64)
        coalition_count_t = 0
        core_viol_t = 0
        pooled_saving_sum = 0.0
        pooled_solo_sum = 0.0
        neighbour_has_same_ag = 0

        for k in range(len(self.agencies)):
            cands = np.flatnonzero(ag_mask_all & (hh_agency == k))
            if len(cands) >= 2:
                d_cand = haversine_km_matrix(
                    self.hh_lat[cands], self.hh_lon[cands], self.hh_lat[cands], self.hh_lon[cands]
                )
                np.fill_diagonal(d_cand, math.inf)
                neighbour_has_same_ag += int((d_cand.min(axis=1) <= p.r_pool).sum())

                coals, c_cnt, cv_cnt = run_shapley_pooling_for_agency(
                    cands,
                    self.hh_id,
                    self.hh_lat,
                    self.hh_lon,
                    hh_nv,
                    hh_l_visit,
                    hh_m_res_all,
                    self.hh_lambda,
                    self.hh_c_coord,
                    p_kt_arr[k],
                    p,
                    rng_pool,
                )
                coalitions_by_agency[k] = coals
                coalition_count_t += c_cnt
                core_viol_t += cv_cnt
                for cdict in coals:
                    c_idx = cdict["hh_indices"]
                    assert np.all(hh_agency[c_idx] == k), "[CODE pooling rule] mixed agency"
                    assert np.all(self.hh_zone[c_idx] == k // 2), "[CODE pooling rule] mixed zone"
                    hh_pooled_now[c_idx] = True
                    hh_cs_now[c_idx] = cdict["cs"]
                    pooled_saving_sum += float(cdict["phi"].sum())
                    pooled_solo_sum += float(cdict["solo"].sum())

        # ------------------------------------------------------------------
        # (6) Spatial matching and rationing; Medicaid acceptance
        # ------------------------------------------------------------------
        rng_match = stage_rng(self.sim_seed, t, STAGE_MATCHING)
        aide_rem_cap = np.full(self.n_a, H_A, dtype=np.float64)
        aide_dist_sum = np.zeros(self.n_a, dtype=np.float64)
        aide_dist_w = np.zeros(self.n_a, dtype=np.float64)

        agency_accepts_mcd = r_mcd_t >= u_kt_arr
        mcd_mask = hh_mode == MODE_MCD
        mcd_idx = np.flatnonzero(mcd_mask)
        mcd_authorized_hours = float(np.minimum(h_h_need[mcd_idx], 200.0).sum()) if len(mcd_idx) > 0 else 0.0
        mcd_accepted_hours = 0.0
        mcd_accepted_hh_agency = np.full(N_H, -1, dtype=np.int64)

        if len(mcd_idx) > 0:
            for hi in mcd_idx:
                z = int(self.hh_zone[hi])
                cand_k = [2 * z, 2 * z + 1]
                acc_k = [k for k in cand_k if agency_accepts_mcd[k]]
                if acc_k:
                    # Pick accepting agency (cheaper u_kt, random tie)
                    if len(acc_k) == 2:
                        k_pick = acc_k[0] if u_kt_arr[acc_k[0]] < u_kt_arr[acc_k[1]] else (
                            acc_k[1] if u_kt_arr[acc_k[1]] < u_kt_arr[acc_k[0]] else acc_k[int(rng_match.integers(0, 2))]
                        )
                    else:
                        k_pick = acc_k[0]
                    mcd_accepted_hh_agency[hi] = k_pick
                    mcd_accepted_hours += min(float(h_h_need[hi]), 200.0)

        fill_rate = np.ones(N_H, dtype=np.float64)
        fill_rate[mcd_mask & (mcd_accepted_hh_agency < 0)] = 0.0

        dag_t = 0.0
        sag_t = float((self.aide_sector == SEC_AGENCY).sum()) * H_A
        private_billed_hours = np.zeros(len(self.agencies), dtype=np.float64)
        mcd_delivered_hours_k = np.zeros(len(self.agencies), dtype=np.float64)
        formal_aide_earnings = np.zeros(self.n_a, dtype=np.float64)

        for k in range(len(self.agencies)):
            k_aides = np.flatnonzero((self.aide_sector == SEC_AGENCY) & (self.aide_agency == k))
            units: list[dict[str, Any]] = []
            # Coalitions
            for cdict in coalitions_by_agency[k]:
                c_idx = cdict["hh_indices"]
                units.append(
                    {
                        "type": "coal",
                        "hh": c_idx,
                        "hours": float(cdict["shift_hours"]),
                        "lat": cdict["lat"],
                        "lon": cdict["lon"],
                        "n2": 1 if np.any(self.hh_n[c_idx] == 2) else 0,
                        "tie": float(rng_match.random()),
                        "cs": cdict["cs"],
                    }
                )
            # Solo AG / AG_R
            solo_k = np.flatnonzero(ag_mask_all & (hh_agency == k) & (~hh_pooled_now))
            for hi in solo_k:
                s_hrs = float(hh_nv[hi] * max(hh_l_visit[hi], p.m_min))
                units.append(
                    {
                        "type": "solo",
                        "hh": np.array([hi], dtype=np.int64),
                        "hours": s_hrs,
                        "lat": float(self.hh_lat[hi]),
                        "lon": float(self.hh_lon[hi]),
                        "n2": 1 if self.hh_n[hi] == 2 else 0,
                        "tie": float(rng_match.random()),
                        "cs": np.array([p_kt_arr[k] * s_hrs], dtype=np.float64),
                    }
                )
            # Accepted MCD
            mcd_k = np.flatnonzero(mcd_accepted_hh_agency == k)
            for hi in mcd_k:
                m_hrs = float(min(h_h_need[hi], 200.0))
                units.append(
                    {
                        "type": "mcd",
                        "hh": np.array([hi], dtype=np.int64),
                        "hours": m_hrs,
                        "lat": float(self.hh_lat[hi]),
                        "lon": float(self.hh_lon[hi]),
                        "n2": 1 if self.hh_n[hi] == 2 else 0,
                        "tie": float(rng_match.random()),
                        "cs": None,
                    }
                )

            if not units:
                continue
            units.sort(key=lambda u: (-u["n2"], u["tie"]))
            dag_t += sum(u["hours"] for u in units)

            if len(k_aides) == 0:
                for u in units:
                    fill_rate[u["hh"]] = 0.0
                continue

            u_lats = np.array([u["lat"] for u in units], dtype=np.float64)
            u_lons = np.array([u["lon"] for u in units], dtype=np.float64)
            d_ua = haversine_km_matrix(u_lats, u_lons, self.aide_lat[k_aides], self.aide_lon[k_aides])

            for ui, u in enumerate(units):
                req = u["hours"]
                dists = d_ua[ui]
                within = dists <= p.r_max
                if not within.any():
                    fill_rate[u["hh"]] = 0.0
                    continue
                # Single aide with rem_cap >= req minimizing distance
                cand_single = np.flatnonzero(within & (aide_rem_cap[k_aides] >= req - 1e-12))
                delivered = 0.0
                if len(cand_single) > 0:
                    best_loc = int(cand_single[np.argmin(dists[cand_single])])
                    aid = int(k_aides[best_loc])
                    assert dists[best_loc] <= p.r_max + 1e-9, "[CODE pooling rule] match > r_max"
                    take = min(req, float(aide_rem_cap[aid]))
                    aide_rem_cap[aid] -= take
                    delivered += take
                    aide_dist_sum[aid] += dists[best_loc] * take
                    aide_dist_w[aid] += take
                    formal_aide_earnings[aid] += w_jt[aid] * take
                    if t >= BURN_IN_STEPS:
                        assert w_jt[aid] >= f_lev - 1e-9, "[CODE capacity and floor] wage < floor"
                else:
                    # Split across at most 2 aides within r_max in ascending distance order
                    cand_all = np.flatnonzero(within & (aide_rem_cap[k_aides] > 1e-9))
                    if len(cand_all) > 0:
                        sorted_loc = cand_all[np.argsort(dists[cand_all], kind="stable")]
                        for loc in sorted_loc[:2]:
                            if delivered >= req - 1e-12:
                                break
                            aid = int(k_aides[int(loc)])
                            assert dists[int(loc)] <= p.r_max + 1e-9, "[CODE pooling rule] match > r_max"
                            take = min(req - delivered, float(aide_rem_cap[aid]))
                            if take > 0.0:
                                aide_rem_cap[aid] -= take
                                delivered += take
                                aide_dist_sum[aid] += dists[int(loc)] * take
                                aide_dist_w[aid] += take
                                formal_aide_earnings[aid] += w_jt[aid] * take
                                if t >= BURN_IN_STEPS:
                                    assert w_jt[aid] >= f_lev - 1e-9, "[CODE capacity and floor] wage < floor"

                fr_u = min(1.0, delivered / max(req, 1e-12))
                fill_rate[u["hh"]] = fr_u
                if u["type"] == "mcd":
                    mcd_delivered_hours_k[k] += delivered
                else:
                    private_billed_hours[k] += delivered

        # Gray market matching
        gray_hh = np.flatnonzero(hh_mode == MODE_GRAY)
        gray_aides = np.flatnonzero(self.aide_sector == SEC_GRAY)
        gray_delivered_hours = 0.0
        gray_capacity = float(len(gray_aides)) * H_A
        if len(gray_hh) > 0:
            if len(gray_aides) == 0:
                fill_rate[gray_hh] = 0.0
            else:
                g_order = np.lexsort((rng_match.random(len(gray_hh)), -(self.hh_n[gray_hh] == 2).astype(np.int64)))
                gray_hh_ord = gray_hh[g_order]
                d_ga = haversine_km_matrix(
                    self.hh_lat[gray_hh_ord], self.hh_lon[gray_hh_ord], self.aide_lat[gray_aides], self.aide_lon[gray_aides]
                )
                for gi, hi in enumerate(gray_hh_ord):
                    req = float(h_hum[hi])
                    dists = d_ga[gi]
                    within = dists <= p.r_max
                    if not within.any():
                        fill_rate[hi] = 0.0
                        continue
                    cand_single = np.flatnonzero(within & (aide_rem_cap[gray_aides] >= req - 1e-12))
                    delivered = 0.0
                    if len(cand_single) > 0:
                        best_loc = int(cand_single[np.argmin(dists[cand_single])])
                        aid = int(gray_aides[best_loc])
                        assert dists[best_loc] <= p.r_max + 1e-9
                        take = min(req, float(aide_rem_cap[aid]))
                        aide_rem_cap[aid] -= take
                        delivered += take
                        aide_dist_sum[aid] += dists[best_loc] * take
                        aide_dist_w[aid] += take
                    else:
                        cand_all = np.flatnonzero(within & (aide_rem_cap[gray_aides] > 1e-9))
                        if len(cand_all) > 0:
                            sorted_loc = cand_all[np.argsort(dists[cand_all], kind="stable")]
                            for loc in sorted_loc[:2]:
                                if delivered >= req - 1e-12:
                                    break
                                aid = int(gray_aides[int(loc)])
                                assert dists[int(loc)] <= p.r_max + 1e-9
                                take = min(req - delivered, float(aide_rem_cap[aid]))
                                if take > 0.0:
                                    aide_rem_cap[aid] -= take
                                    delivered += take
                                    aide_dist_sum[aid] += dists[int(loc)] * take
                                    aide_dist_w[aid] += take
                    fill_rate[hi] = min(1.0, delivered / max(req, 1e-12))
                    gray_delivered_hours += delivered

        # [CODE capacity and floor]
        aide_used = H_A - aide_rem_cap
        assert np.all(aide_used <= H_A + 1e-6), "[CODE capacity and floor] aide capacity exceeded"
        assert gray_delivered_hours <= gray_capacity + 1e-6, "[CODE capacity and floor] gray capacity exceeded"

        # Update aide utilization and distance expectations
        active_care_a = self.aide_sector != SEC_OUTSIDE
        self.aide_f_prev[active_care_a] = aide_used[active_care_a] / H_A
        ag_aides_mask = self.aide_sector == SEC_AGENCY
        self.f_agency_prev = (float(aide_used[ag_aides_mask].sum()) / sag_t) if sag_t > 0.0 else 0.8
        has_work = aide_dist_w > 1e-9
        self.aide_dbar_prev[has_work] = aide_dist_sum[has_work] / aide_dist_w[has_work]
        self.aide_low_util_streak = np.where(
            active_care_a & (self.aide_f_prev < 0.25), self.aide_low_util_streak + 1, 0
        )
        self.f_gray_prev = (gray_delivered_hours / gray_capacity) if gray_capacity > 0.0 else 0.8
        self.mcd_acc_rate_prev = (mcd_accepted_hours / mcd_authorized_hours) if mcd_authorized_hours > 0.0 else 1.0

        # Realized delivered hours & [CODE hours conservation]
        h_hum_deliv = np.zeros(N_H, dtype=np.float64)
        is_ag = ag_mask_all
        is_inf = (hh_mode == MODE_INF) | (hh_mode == MODE_INF_R)
        is_gray = hh_mode == MODE_GRAY
        is_mcd = hh_mode == MODE_MCD

        h_hum_deliv[is_ag] = fill_rate[is_ag] * h_hum[is_ag]
        h_hum_deliv[is_gray] = fill_rate[is_gray] * h_hum[is_gray]
        h_hum_deliv[is_mcd] = fill_rate[is_mcd] * np.minimum(h_hum[is_mcd], 200.0)
        h_hum_deliv[is_inf] = np.minimum(h_hum[is_inf], 60.0)
        # Update fill_prev for expectations (INF/INF_R stay at 1.0 because Q already caps at 60/H)
        for hi in need_idx:
            m_i = int(hh_mode[hi])
            if m_i in (MODE_AG, MODE_AG_R, MODE_GRAY):
                self.hh_fill_prev[hi, m_i] = fill_rate[hi]

        h_unmet_phys = np.maximum(0.0, h_hum - h_hum_deliv)
        # Check [CODE hours conservation] for every n > 0 household
        if need_mask.any():
            cons_err = np.abs(h_hum_deliv[need_mask] + h_sub[need_mask] + h_unmet_phys[need_mask] - (h_h_need[need_mask] + h_ind[need_mask]))
            assert float(cons_err.max()) <= 1e-6, f"[CODE hours conservation] max err {cons_err.max()}"
            assert float(h_hum_deliv[need_mask].min()) >= -1e-9
            assert float(h_sub[need_mask].min()) >= -1e-9
            assert float(h_unmet_phys[need_mask].min()) >= -1e-9

        # Agency profits (monthly)
        for k, ag in enumerate(self.agencies):
            pi_k = (ag.p_kt - ag.u_kt) * private_billed_hours[k]
            if r_mcd_t >= ag.u_kt:
                pi_k += (r_mcd_t - ag.u_kt) * mcd_delivered_hours_k[k]
            ag.quarter_profits.append(float(pi_k))

        # ------------------------------------------------------------------
        # (7) Settlement: OOP waterfall, voucher, clawbacks, fund, Medicaid
        # ------------------------------------------------------------------
        rng_set = stage_rng(self.sim_seed, t, STAGE_SETTLEMENT)
        taper_all = self._taper(self.hh_y)
        vpay_unit_cap = np.minimum(v_lev * taper_all, (1.0 - p.copay) * p_rt)
        vpay_active = np.where(raas_active, vpay_unit_cap, 0.0)
        # [CODE voucher bound]
        assert np.all(vpay_active <= np.minimum(v_lev * taper_all, (1.0 - p.copay) * p_rt) + 1e-9)
        if v_lev == 0.0:
            assert np.all(vpay_active == 0.0)
        else:
            assert np.all(vpay_active[self.hh_y >= p.y_hi] == 0.0)

        raas_oop = np.where(raas_active, p_rt - vpay_active, 0.0)

        # Misreporting on inactive units on file
        misrep_eligible = self.hh_ever_raas & (~raas_active) & (~self.vendor.exited) & (vpay_unit_cap > 0.0)
        misrep_billed = misrep_eligible & (rng_set.random(N_H) < p.fr)
        vpay_misrep = np.where(misrep_billed, vpay_unit_cap, 0.0)

        audit_hit_active = raas_active & (rng_set.random(N_H) < 0.05)  # genuine: 0 clawback
        audit_hit_misrep = misrep_billed & (rng_set.random(N_H) < 0.05)
        clawbacks_t = float((2.0 * vpay_misrep[audit_hit_misrep]).sum())
        vout_t = float(vpay_active.sum() + vpay_misrep.sum() - clawbacks_t)

        # Care OOP
        care_oop = np.zeros(N_H, dtype=np.float64)
        solo_ag_mask = is_ag & (~hh_pooled_now)
        if solo_ag_mask.any():
            k_s = hh_agency[solo_ag_mask]
            care_oop[solo_ag_mask] = (
                fill_rate[solo_ag_mask]
                * p_kt_arr[k_s]
                * hh_nv[solo_ag_mask]
                * np.maximum(hh_l_visit[solo_ag_mask], p.m_min)
            )
        if hh_pooled_now.any():
            care_oop[hh_pooled_now] = fill_rate[hh_pooled_now] * hh_cs_now[hh_pooled_now]
        if is_gray.any():
            care_oop[is_gray] = fill_rate[is_gray] * p_gray_t * h_hum[is_gray]

        mcd_contrib = np.zeros(N_H, dtype=np.float64)
        if is_mcd.any():
            mcd_delivered = is_mcd & (mcd_accepted_hh_agency >= 0) & (fill_rate > 0.0)
            mcd_contrib[mcd_delivered] = np.maximum(0.0, self.hh_y[mcd_delivered] / 12.0 - p.pna)
            assert np.all(mcd_contrib <= self.hh_y / 12.0 + 1e-6), "[CODE assets and Medicaid] contrib > y/12"
            assert np.all(self.hh_l[is_mcd] + self.hh_r[is_mcd] <= p.a_lim + 1e-6), "[CODE assets and Medicaid] MCD assets > A_lim"

        total_oop = care_oop + raas_oop + mcd_contrib

        # Update pooling expectation memory
        self.hh_pooled_prev = hh_pooled_now.copy()
        self.hh_cs_prev = np.where(hh_pooled_now, hh_cs_now, 0.0)
        self.hh_cs_prev_mode = np.where(hh_pooled_now, hh_mode, -1)
        self.hh_cs_prev_n = np.where(hh_pooled_now, self.hh_n, 0)

        # Record first OOP month for ch1_lag_months
        first_oop_mask = (self.hh_first_oop_month < 0) & (total_oop > 0.0)
        self.hh_first_oop_month[first_oop_mask] = t

        # Payment waterfall for non-MCD OOP: D_h -> L_h -> R_h -> E_h (0.5 haircut if heq_h)
        non_mcd_oop = care_oop + raas_oop
        d_inc_all = np.maximum(0.0, self.hh_y / 12.0 - p.c_live)
        rem = np.maximum(0.0, non_mcd_oop - d_inc_all)
        use_l = np.minimum(self.hh_l, rem)
        self.hh_l -= use_l
        rem -= use_l
        use_r = np.minimum(self.hh_r, rem)
        self.hh_r -= use_r
        rem -= use_r
        if (rem > 1e-9).any():
            e_avail = np.where(self.hh_heq, 0.5 * self.hh_e, 0.0)
            take_e_eff = np.minimum(e_avail, rem)
            self.hh_e = np.maximum(0.0, self.hh_e - 2.0 * take_e_eff)

        # Gray-market detection & penalty (bounded by assets so L, R, E >= 0)
        gray_det = is_gray & (fill_rate > 0.0) & (rng_set.random(N_H) < p.pi_det)
        if gray_det.any():
            g_idx = np.flatnonzero(gray_det)
            pen_rem = np.full(len(g_idx), p.pen_h, dtype=np.float64)
            take_l = np.minimum(self.hh_l[g_idx], pen_rem)
            self.hh_l[g_idx] -= take_l
            pen_rem -= take_l
            take_r = np.minimum(self.hh_r[g_idx], pen_rem)
            self.hh_r[g_idx] -= take_r
            pen_rem -= take_r
            e_av_g = np.where(self.hh_heq[g_idx], 0.5 * self.hh_e[g_idx], 0.0)
            take_eg = np.minimum(e_av_g, pen_rem)
            self.hh_e[g_idx] = np.maximum(0.0, self.hh_e[g_idx] - 2.0 * take_eg)

        assert float(self.hh_l.min()) >= -1e-6
        assert float(self.hh_r.min()) >= -1e-6
        assert float(self.hh_e.min()) >= -1e-6

        # Medicaid eligibility & spend-down tracking
        asset_ok = (self.hh_l + self.hh_r) <= p.a_lim
        wait_inc = asset_ok & (~self.hh_mcd_elig)
        self.hh_mcd_wait[wait_inc] += 1
        newly_elig = wait_inc & (self.hh_mcd_wait >= p.d_mcd)
        self.hh_mcd_elig[newly_elig] = True
        if newly_elig.any():
            self.hh_forced_review_next[newly_elig] = True
        spenddown_now = newly_elig & self.hh_started_above_alim & (~self.hh_mcd_spenddown_recorded)
        self.hh_mcd_spenddown_recorded[spenddown_now] = True

        # Fund & Medicaid accounting
        mcd_deliv_total = float(mcd_delivered_hours_k.sum())
        sup_t = max(0.0, r_mcd_t - p.r_mcd0) * mcd_deliv_total
        mcd_base_outlay_t = p.r_mcd0 * mcd_deliv_total - float(mcd_contrib.sum())
        fund_prev = self.leader.fund
        g_gen_t = max(0.0, vout_t + sup_t - fund_prev - rev_t)
        fund_next = fund_prev + rev_t + g_gen_t - vout_t - sup_t
        assert abs(fund_next - (fund_prev + rev_t + g_gen_t - vout_t - sup_t)) <= 1e-6
        assert fund_next >= -1e-6 and g_gen_t >= 0.0
        self.leader.fund = fund_next

        # Vendor profit & exit check
        n_active_raas = int(raas_active.sum())
        vendor_rev_t = n_active_raas * p_rt + float(vpay_misrep.sum())
        pi_r_t = n_active_raas * (p_rt - p.c_full) + float(vpay_misrep.sum()) - clawbacks_t
        exited_now = self.vendor.record_month_profit(t, pi_r_t)
        if exited_now:
            self.hh_forced_review_next[raas_mode_chosen] = True

        # ------------------------------------------------------------------
        # (8) RaaS failures, adverse events, g_{t+1} update
        # ------------------------------------------------------------------
        rng_post = stage_rng(self.sim_seed, t, STAGE_POST)
        # Previously under repair units finish repair at end of month
        self.hh_raas_failed_repair[:] = False
        if raas_active.any() and not self.vendor.exited:
            fail_mask = raas_active & (rng_post.random(N_H) < p.pf)
            if fail_mask.any():
                cancel = fail_mask & (rng_post.random(N_H) < 0.5)
                repair = fail_mask & (~cancel)
                self.hh_forced_review_next[fail_mask] = True
                # Cancel removes RaaS mode from prev
                self.hh_mode_prev[cancel & (hh_mode == MODE_AG_R)] = MODE_AG
                self.hh_mode_prev[cancel & (hh_mode == MODE_INF_R)] = MODE_INF
                raas_active_next = raas_active & (~cancel)
                self.hh_raas_failed_repair[repair] = True
            else:
                raas_active_next = raas_active.copy()
        else:
            raas_active_next = np.zeros(N_H, dtype=bool)

        # Save prev mode/agency (with cancelled RaaS cleared)
        hh_mode_save = hh_mode.copy()
        hh_mode_save[raas_mode_chosen & (~raas_active_next) & (~self.hh_raas_failed_repair)] = np.where(
            hh_mode[raas_mode_chosen & (~raas_active_next) & (~self.hh_raas_failed_repair)] == MODE_AG_R,
            MODE_AG,
            MODE_INF,
        )
        if self.vendor.exited:
            hh_mode_save[hh_mode_save == MODE_AG_R] = MODE_AG
            hh_mode_save[hh_mode_save == MODE_INF_R] = MODE_INF
        self.hh_mode_prev = hh_mode_save
        self.hh_agency_prev = np.where((hh_mode_save == MODE_AG) | (hh_mode_save == MODE_AG_R), hh_agency, -1)
        self.hh_raas_active_prev = raas_active_next

        # Effective unmet ADL / OTH (incorporating RaaS and informal quality loss)
        adl_share_need = np.where(h_h_need > 1e-9, hh_adl_all / np.maximum(h_h_need, 1e-9), 0.0)
        unmet_adl_eff = h_unmet_phys * adl_share_need
        unmet_oth_eff = h_unmet_phys * (1.0 - adl_share_need)

        # RaaS substitution quality loss
        sub_denom = hh_oth_all + p.psi * hh_adl_all
        adl_sub_share = np.where(sub_denom > 1e-9, (p.psi * hh_adl_all) / np.maximum(sub_denom, 1e-9), 0.0)
        q_loss_raas = (1.0 - p.q_sub) * h_sub
        unmet_adl_eff += q_loss_raas * adl_sub_share
        unmet_oth_eff += q_loss_raas * (1.0 - adl_sub_share)

        # Informal care quality loss (only on informal hours delivered)
        if is_inf.any():
            q_loss_inf = (1.0 - p.q_inf) * h_hum_deliv[is_inf]
            unmet_adl_eff[is_inf] += q_loss_inf * adl_share_need[is_inf]
            unmet_oth_eff[is_inf] += q_loss_inf * (1.0 - adl_share_need[is_inf])

        u_adl = np.minimum(1.0, unmet_adl_eff / np.maximum(hh_adl_all, 1.0))
        p_ae = np.where(need_mask, np.clip(p.a0 * (1.0 + p.a1 * u_adl) * (1.0 - p.a2 * raas_active), 0.0, 1.0), 0.0)
        ae_now = need_mask & (rng_post.random(N_H) < p_ae)
        self.hh_ae_prev = ae_now

        # Wage premium update
        self.g_t = float(np.clip(self.g_t + p.eta * (dag_t - sag_t) / max(sag_t, 1.0), -0.10, 0.50))

        # ------------------------------------------------------------------
        # (9) Record metrics
        # ------------------------------------------------------------------
        o1_num = float((p.omega * unmet_adl_eff[need_mask] + (1.0 - p.omega) * unmet_oth_eff[need_mask]).sum())
        o1_den = float((p.omega * hh_adl_all[need_mask] + (1.0 - p.omega) * hh_oth_all[need_mask]).sum())
        y_med_pop = float(np.median(self.hh_y))
        bot_half_need = need_mask & (self.hh_y < y_med_pop)
        cat_mask = bot_half_need & ((total_oop > 0.40 * (self.hh_y / 12.0)) | spenddown_now)

        paid_deliv_total = float(private_billed_hours.sum() + mcd_deliv_total + gray_delivered_hours)
        ag_deliv_hh = float(h_hum_deliv[is_ag].sum())
        ag_earnings_mean = float(formal_aide_earnings[self.aide_sector == SEC_AGENCY].mean()) if (self.aide_sector == SEC_AGENCY).any() else 0.0

        self.step_records.append(
            {
                "t": float(t),
                "g_t": float(self.g_t),
                "dag_t": dag_t,
                "sag_t": sag_t,
                "o1_num": o1_num,
                "o1_den": o1_den,
                "o1_m": o1_num / max(o1_den, 1e-9),
                "vout_t": vout_t,
                "sup_t": sup_t,
                "mcd_base_t": mcd_base_outlay_t,
                "rev_t": rev_t,
                "bot_half_need_cnt": float(bot_half_need.sum()),
                "cat_cnt": float(cat_mask.sum()),
                "mcd_need_share": float((need_mask & is_mcd).sum()) / max(float(need_mask.sum()), 1.0),
                "gray_deliv": gray_delivered_hours,
                "paid_deliv_total": paid_deliv_total,
                "ag_earnings_mean": ag_earnings_mean,
                "coalition_count": float(coalition_count_t),
                "core_viol_count": float(core_viol_t),
                "p_rt": p_rt,
                "vpay_sum": float(vpay_active.sum()),
                "n_active_raas": float(n_active_raas),
                "pooled_hh": float(hh_pooled_now.sum()),
                "ag_hh": float(n_ag_hh),
                "pooled_saving_sum": pooled_saving_sum,
                "pooled_solo_sum": pooled_solo_sum,
                "neighbour_same_ag": float(neighbour_has_same_ag),
                "mcd_auth": mcd_authorized_hours,
                "mcd_acc": mcd_accepted_hours,
                "mean_markup": float(np.mean([ag.m_kt for ag in self.agencies])),
                "p90_markup": float(np.percentile([ag.m_kt for ag in self.agencies], 90)),
                "mean_ag_price": float(p_kt_arr.mean()),
            }
        )

        if t >= BURN_IN_STEPS:
            col = t - BURN_IN_STEPS
            self.total_vout += vout_t
            self.total_sup += sup_t
            self.total_mcd_base_outlay += mcd_base_outlay_t
            self.vendor_rev_t24 += vendor_rev_t
            self.vendor_pi_t24 += pi_r_t

            paid_h = np.zeros(N_H, dtype=np.float32)
            paid_mask = is_ag | is_gray | is_mcd
            paid_h[paid_mask] = h_hum_deliv[paid_mask].astype(np.float32)
            self.trace_paid_hours[:, col] = paid_h
            self.trace_ae[:, col] = ae_now
            self.trace_raas_active[:, col] = raas_active
            self.trace_raas_oop[:, col] = np.where(raas_active, raas_oop, np.nan).astype(np.float32)
            self.trace_v_elig[:, col] = taper_all > 0.0
            self.trace_hh_id[:, col] = self.hh_id.astype(np.int32)

        self.t += 1

    def run_burn_in(self) -> None:
        """Execute burn-in t=0..23 and verify per-step g_t bounds + store [CODE calibration sanity] stats."""
        while self.t < BURN_IN_STEPS:
            self.step()
        if self.scenario == "SC_CENTRAL" and self.raas_enabled:
            sub = self.step_records[12:24]
            for r in sub:
                assert -0.10 <= r["g_t"] <= 0.50, f"[CODE calibration sanity] g_t={r['g_t']}"
            imbal = float(np.mean([abs(r["dag_t"] - r["sag_t"]) / max(r["sag_t"], 1.0) for r in sub]))
            o1_sq = sum(r["o1_num"] for r in sub) / max(sum(r["o1_den"] for r in sub), 1e-9)
            mcd_sh = float(np.mean([r["mcd_need_share"] for r in sub]))
            self.burnin_cal_stats = {
                "seed": float(self.sim_seed),
                "g_min": float(min(r["g_t"] for r in sub)),
                "g_max": float(max(r["g_t"] for r in sub)),
                "imbal": imbal,
                "o1": o1_sq,
                "mcd_sh": mcd_sh,
            }

    def run_to_end(self) -> dict[str, Any]:
        """Run remaining steps until STEPS=144 and return aggregated run summary."""
        while self.t < STEPS:
            self.step()
        return self.summarize_run()

    def summarize_run(self) -> dict[str, Any]:
        """Compute O1, O2, O3, CH1, CH3, diagnostics, and convergence step over t=24..143."""
        recs = self.step_records[BURN_IN_STEPS:]
        o1 = sum(r["o1_num"] for r in recs) / max(sum(r["o1_den"] for r in recs), 1e-9)
        net_pub = sum(r["vout_t"] + r["sup_t"] + r["mcd_base_t"] - r["rev_t"] for r in recs)
        o2 = net_pub / (N_H * 120.0)
        bot_need_tot = sum(r["bot_half_need_cnt"] for r in recs)
        o3 = sum(r["cat_cnt"] for r in recs) / max(bot_need_tot, 1.0)

        # Convergence step: earliest t >= 30 where 6-month trailing g_t and O1_m stabilize
        conv_step = float(STEPS - 1)
        g_arr = np.array([r["g_t"] for r in self.step_records], dtype=np.float64)
        o1_arr = np.array([r["o1_m"] for r in self.step_records], dtype=np.float64)
        for tt in range(30, STEPS):
            if (
                abs(float(g_arr[tt - 5 : tt + 1].mean() - g_arr[tt - 11 : tt - 5].mean())) < 0.002
                and abs(float(o1_arr[tt - 5 : tt + 1].mean() - o1_arr[tt - 11 : tt - 5].mean())) < 0.005
            ):
                conv_step = float(tt)
                break

        # CH1
        ch1_liquid12 = (self.ch1_onset_liq12_count / self.ch1_onset_count) if self.ch1_onset_count > 0 else 0.0
        ch1_topdec_share = (self.ch1_rev_topdecile / self.ch1_rev_total) if self.ch1_rev_total > 0.0 else 0.0
        ch1_lag_months = float(np.median(self.ch1_death_lags)) if self.ch1_death_lags else 0.0
        denom_cov = self.total_vout + self.total_sup
        ch1_rev_coverage = (self.ch1_rev_total / denom_cov) if denom_cov > 0.0 else 0.0

        # CH3 (retention12 among voucher-eligible adopters with OOP <= 50)
        ret_flags: list[float] = []
        ret_copay0_flags: list[float] = []
        t_ra = self.trace_raas_active
        t_id = self.trace_hh_id
        t_oop = self.trace_raas_oop
        t_ve = self.trace_v_elig
        for c in range(0, 120 - 11):
            if c == 0:
                adopt_rows = np.flatnonzero(t_ra[:, 0])
            else:
                adopt_rows = np.flatnonzero(t_ra[:, c] & ((~t_ra[:, c - 1]) | (t_id[:, c] != t_id[:, c - 1])))
            for row in adopt_rows:
                hid = t_id[row, c]
                if t_id[row, c + 11] != hid:
                    continue  # household died before 12m mark
                if t_ve[row, c]:
                    oop_c = float(t_oop[row, c])
                    kept = 1.0 if t_ra[row, c + 11] else 0.0
                    if oop_c <= 50.0 + 1e-9:
                        ret_flags.append(kept)
                    if oop_c <= 1e-6:
                        ret_copay0_flags.append(kept)

        ch3_retention12 = float(np.mean(ret_flags)) if ret_flags else 0.0
        ch3_retention12_oop0 = float(np.mean(ret_copay0_flags)) if ret_copay0_flags else 0.0
        ch3_vendor_margin = (self.vendor_pi_t24 / self.vendor_rev_t24) if self.vendor_rev_t24 > 0.0 else 0.0

        # Diagnostics (Section 11)
        tot_paid_deliv = sum(r["paid_deliv_total"] for r in recs)
        tot_gray = sum(r["gray_deliv"] for r in recs)
        tot_coal = sum(r["coalition_count"] for r in recs)
        tot_ag_hh = sum(r["ag_hh"] for r in recs)
        tot_pooled_hh = sum(r["pooled_hh"] for r in recs)
        tot_mcd_auth = sum(r["mcd_auth"] for r in recs)
        tot_mcd_acc = sum(r["mcd_acc"] for r in recs)
        tot_pool_sav = sum(r["pooled_saving_sum"] for r in recs)
        tot_pool_solo = sum(r["pooled_solo_sum"] for r in recs)
        recs_36 = self.step_records[36:]
        tot_act_raas_36 = sum(r["n_active_raas"] for r in recs_36)

        return {
            "O1": o1,
            "O2": o2,
            "O3": o3,
            "conv_step": conv_step,
            "overhead_clamp_count": float(self.overhead_clamp_count),
            "ch1_liquid12": ch1_liquid12,
            "ch1_topdecile_rev_share": ch1_topdec_share,
            "ch1_ex_minus_wnat90": self.params.ex - self.params.w_nat90,
            "ch1_lag_months": ch1_lag_months,
            "ch1_rev_coverage": ch1_rev_coverage,
            "ch3_retention12": ch3_retention12,
            "ch3_retention12_oop0": ch3_retention12_oop0,
            "ch3_vendor_margin": ch3_vendor_margin,
            "ch3_breakeven": self.params.c_full,
            "ch3_exited": 1.0 if self.vendor.exited else 0.0,
            "ch3_exit_month": float(self.vendor.exit_month) if self.vendor.exited else -1.0,
            "gray_market_hour_share": (tot_gray / tot_paid_deliv) if tot_paid_deliv > 0.0 else 0.0,
            "mean_formal_aide_monthly_earnings": float(np.mean([r["ag_earnings_mean"] for r in recs])),
            "coalition_count_mean": tot_coal / 120.0,
            "core_violation_rate": (sum(r["core_viol_count"] for r in recs) / tot_coal) if tot_coal > 0.0 else 0.0,
            "vendor_price_mean_36_143": float(np.mean([r["p_rt"] for r in recs_36])),
            "vpay_per_active_36_143": (sum(r["vpay_sum"] for r in recs_36) / tot_act_raas_36) if tot_act_raas_36 > 0.0 else 0.0,
            "pooled_share": (tot_pooled_hh / tot_ag_hh) if tot_ag_hh > 0.0 else 0.0,
            "pooled_saving_rate": (tot_pool_sav / tot_pool_solo) if tot_pool_solo > 0.0 else 0.0,
            "neighbour_rate": (sum(r["neighbour_same_ag"] for r in recs) / tot_ag_hh) if tot_ag_hh > 0.0 else 0.0,
            "medicaid_agency_acceptance_rate": (tot_mcd_acc / tot_mcd_auth) if tot_mcd_auth > 0.0 else 1.0,
            "agency_markup_median": float(np.median([r["mean_markup"] for r in recs])),
            "agency_markup_p90": float(np.percentile([r["p90_markup"] for r in recs], 90)),
            "mean_agency_price": float(np.mean([r["mean_ag_price"] for r in recs])),
        }


def compute_paired_ch2(main_model: ElderCareStackelbergModel, twin_paid: np.ndarray, twin_ae: np.ndarray, twin_id: np.ndarray) -> tuple[float, float]:
    """Compute paired CH2 paid-hours change and adverse-event ratio vs RaaS-disabled twin."""
    t_ra = main_model.trace_raas_active
    t_id = main_model.trace_hh_id
    t_ph = main_model.trace_paid_hours
    t_ae = main_model.trace_ae

    ph_changes: list[float] = []
    ae_run_tot = 0.0
    ae_twin_tot = 0.0
    adopter_windows = 0

    for c in range(0, 120 - 11):
        if c == 0:
            adopt_rows = np.flatnonzero(t_ra[:, 0])
        else:
            adopt_rows = np.flatnonzero(t_ra[:, c] & ((~t_ra[:, c - 1]) | (t_id[:, c] != t_id[:, c - 1])))
        for row in adopt_rows:
            hid = t_id[row, c]
            # Restrict to surviving window of the same household in both run and twin
            alive_run = t_id[row, c : c + 12] == hid
            alive_twin = twin_id[row, c : c + 12] == hid
            both_alive = alive_run & alive_twin
            if not both_alive.any():
                continue
            run_12 = float(t_ph[row, c : c + 12][both_alive].sum())
            tw_12 = float(twin_paid[row, c : c + 12][both_alive].sum())
            if tw_12 > 1e-6:
                ph_changes.append(run_12 / tw_12 - 1.0)
            elif run_12 == 0.0:
                ph_changes.append(0.0)
            ae_run_tot += float(t_ae[row, c : c + 12][both_alive].sum())
            ae_twin_tot += float(twin_ae[row, c : c + 12][both_alive].sum())
            adopter_windows += 1

    ch2_ph = float(np.mean(ph_changes)) if ph_changes else 0.0
    if adopter_windows > 0 and ae_twin_tot > 0.0:
        ch2_ae = ae_run_tot / ae_twin_tot
    elif adopter_windows > 0 and ae_run_tot == 0.0:
        ch2_ae = 1.0
    else:
        ch2_ae = 1.0
    return ch2_ph, ch2_ae


# Worker globals for multiprocessing Pool
_G_BURNIN_MAIN: dict[tuple[int, str], dict[str, Any]] = {}
_G_BURNIN_TWIN: dict[tuple[int, str], dict[str, Any]] = {}


def _init_worker(burn_main: dict[tuple[int, str], dict[str, Any]], burn_twin: dict[tuple[int, str], dict[str, Any]]) -> None:
    global _G_BURNIN_MAIN, _G_BURNIN_TWIN
    _G_BURNIN_MAIN = burn_main
    _G_BURNIN_TWIN = burn_twin


def _run_tau_f_group(task: tuple[int, str, float, float]) -> list[dict[str, Any]]:
    """Run 1 twin + 6 V main runs (+ 1 SC_CH3_COPAY0 run if SC_CH3) for (seed, scenario, tau, F)."""
    seed, scenario, tau, f = task
    twin_snap = _G_BURNIN_TWIN[(seed, scenario)]
    twin_m = ElderCareStackelbergModel.from_snapshot(twin_snap, 0.0, tau, f)
    twin_m.run_to_end()
    twin_paid = twin_m.trace_paid_hours
    twin_ae = twin_m.trace_ae
    twin_id = twin_m.trace_hh_id

    results: list[dict[str, Any]] = []
    v0_price = 0.0
    for v in V_GRID:
        main_snap = _G_BURNIN_MAIN[(seed, scenario)]
        m = ElderCareStackelbergModel.from_snapshot(main_snap, v, tau, f)
        res = m.run_to_end()
        ch2_ph, ch2_ae = compute_paired_ch2(m, twin_paid, twin_ae, twin_id)
        if v == 0.0:
            v0_price = res["vendor_price_mean_36_143"]
        res["seed"] = seed
        res["scenario"] = scenario
        res["V"] = v
        res["tau"] = tau
        res["F"] = f
        res["ch2_paid_hours_change"] = ch2_ph
        res["ch2_ae_ratio"] = ch2_ae
        res["voucher_incidence_price_diff"] = res["vendor_price_mean_36_143"] - v0_price
        results.append(res)

    if scenario == "SC_CH3":
        c0_snap = _G_BURNIN_MAIN[(seed, "SC_CH3_COPAY0")]
        mc0 = ElderCareStackelbergModel.from_snapshot(c0_snap, 500.0, tau, f)
        res_c0 = mc0.run_to_end()
        results[-1]["ch3_retention12_oop0_copay0"] = res_c0["ch3_retention12_oop0"]
    else:
        results[-1]["ch3_retention12_oop0_copay0"] = 0.0

    return results


def _build_burn_ins(
    seeds: list[int],
    scenarios: list[str],
    tracts: TractData,
    lhs_table: dict[int, dict[str, float]],
    cfg: SimConfig,
) -> tuple[dict[tuple[int, str], dict[str, Any]], dict[tuple[int, str], dict[str, Any]]]:
    """Run shared t=0..23 burn-ins once per (seed, scenario, raas_enabled) and snapshot at t=24."""
    burn_main: dict[tuple[int, str], dict[str, Any]] = {}
    burn_twin: dict[tuple[int, str], dict[str, Any]] = {}
    for seed in seeds:
        for sc in scenarios:
            m_main = ElderCareStackelbergModel(seed, sc, 0.0, 0.0, 20.0, raas_enabled=True, tracts=tracts, lhs_table=lhs_table, cfg=cfg)
            m_main.run_burn_in()
            burn_main[(seed, sc)] = m_main.snapshot()

            m_twin = ElderCareStackelbergModel(seed, sc, 0.0, 0.0, 20.0, raas_enabled=False, tracts=tracts, lhs_table=lhs_table, cfg=cfg)
            m_twin.run_burn_in()
            burn_twin[(seed, sc)] = m_twin.snapshot()

            if sc == "SC_CH3":
                mc0 = ElderCareStackelbergModel(seed, "SC_CH3_COPAY0", 0.0, 0.0, 20.0, raas_enabled=True, tracts=tracts, lhs_table=lhs_table, cfg=cfg)
                mc0.run_burn_in()
                burn_main[(seed, "SC_CH3_COPAY0")] = mc0.snapshot()

    # [CODE H3 fidelity] pooled across all 16 seeds at t=0
    b_unscaled = np.concatenate(
        [burn_main[(s, "SC_CENTRAL")]["aide_b_raw"] for s in seeds]
    )
    assert float(b_unscaled.min()) >= 19.32, f"[CODE H3 fidelity] min={b_unscaled.min()}"
    assert float(b_unscaled.max()) <= 25.82, f"[CODE H3 fidelity] max={b_unscaled.max()}"
    b_med_pool = float(np.median(b_unscaled))
    assert 23.08 <= b_med_pool <= 23.28, f"[CODE H3 fidelity] median={b_med_pool:.4f}"

    # [CODE calibration sanity] on 16-seed median & mean (SC_CENTRAL SQ t=12..23)
    if "SC_CENTRAL" in scenarios:
        cal_list = [burn_main[(s, "SC_CENTRAL")]["burnin_cal_stats"] for s in seeds]
        imbal_arr = np.array([c["imbal"] for c in cal_list], dtype=np.float64)
        o1_arr = np.array([c["o1"] for c in cal_list], dtype=np.float64)
        mcd_arr = np.array([c["mcd_sh"] for c in cal_list], dtype=np.float64)
        assert float(np.median(imbal_arr)) <= 0.25 and float(np.mean(imbal_arr)) <= 0.25, (
            f"[CODE calibration sanity] imbal med={np.median(imbal_arr):.4f} mean={np.mean(imbal_arr):.4f}"
        )
        assert 0.02 <= float(np.median(o1_arr)) <= 0.60 and 0.02 <= float(np.mean(o1_arr)) <= 0.60, (
            f"[CODE calibration sanity] O1 med={np.median(o1_arr):.4f} mean={np.mean(o1_arr):.4f}"
        )
        assert 0.02 <= float(np.median(mcd_arr)) <= 0.70 and 0.02 <= float(np.mean(mcd_arr)) <= 0.70, (
            f"[CODE calibration sanity] MCD med={np.median(mcd_arr):.4f} mean={np.mean(mcd_arr):.4f}"
        )
    return burn_main, burn_twin


def _pareto_nondominated_indices(pts: np.ndarray) -> list[int]:
    """Return indices of non-dominated points (minimization across all columns)."""
    n = len(pts)
    keep = []
    for i in range(n):
        p_i = pts[i]
        dom = False
        for j in range(n):
            if i == j:
                continue
            p_j = pts[j]
            if np.all(p_j <= p_i + 1e-12) and np.any(p_j < p_i - 1e-12):
                dom = True
                break
        if not dom:
            keep.append(i)
    return keep


def run_benchmark(cfg: SimConfig = SimConfig()) -> float:
    """Benchmark 32 tasks (2 full waves across 14 cores) separately from one-time pool spawn."""
    t0 = time.perf_counter()
    tracts = load_tract_data(cfg)
    lhs_table = build_lhs_table(SEEDS)
    burn_main, burn_twin = _build_burn_ins(SEEDS, ["SC_CENTRAL"], tracts, lhs_table, cfg)
    t_burn = time.perf_counter() - t0

    tasks = [(s, "SC_CENTRAL", 0.025, 26.0) for s in SEEDS] * 2
    n_workers = min(14, os.cpu_count() or 1)
    t1 = time.perf_counter()
    with mp.Pool(processes=n_workers, initializer=_init_worker, initargs=(burn_main, burn_twin)) as pool:
        # Warm up pool & separate one-time spawn/pickle cost from steady-state task time
        pool.map(_run_tau_f_group, tasks[:n_workers])
        t_init = time.perf_counter() - t1
        t2 = time.perf_counter()
        pool.map(_run_tau_f_group, tasks)
        t_wave2 = time.perf_counter() - t2

    # 1920 tasks + ~80 group-equivalents for SC_CH3_COPAY0 = 2000 tasks (vs 32 in t_wave2)
    proj_sec = t_burn * 4.5 + t_init + t_wave2 * (2000.0 / len(tasks))
    print(f"[BENCHMARK] Burn-in (16 seeds, SC_CENTRAL): {t_burn:.2f}s")
    print(f"[BENCHMARK] Pool spawn + warmup ({n_workers} workers): {t_init:.2f}s")
    print(f"[BENCHMARK] 32 tasks (224 runs) steady-state on {n_workers} cores: {t_wave2:.2f}s")
    print(f"[BENCHMARK] Projected full sweep (13,920 trajectories): {proj_sec / 60.0:.2f} min")
    return proj_sec


def run_full_sweep(cfg: SimConfig = SimConfig()) -> SimResultsContract:
    """Execute full 13,920-trajectory sweep, evaluate claims, and write 03_sim_results.json."""
    t_start = time.perf_counter()
    tracts = load_tract_data(cfg)
    lhs_table = build_lhs_table(SEEDS)
    burn_main, burn_twin = _build_burn_ins(SEEDS, SCENARIOS, tracts, lhs_table, cfg)

    tasks: list[tuple[int, str, float, float]] = []
    for sc in SCENARIOS:
        for tau in TAU_GRID:
            for f in F_GRID:
                for seed in SEEDS:
                    tasks.append((seed, sc, tau, f))

    n_workers = min(14, os.cpu_count() or 1)
    print(f"Launching {len(tasks)} (seed, scenario, tau, F) tasks ({len(tasks)*7 + 480} post-burn-in runs) on {n_workers} cores...")
    all_rows: list[dict[str, Any]] = []
    with mp.Pool(processes=n_workers, initializer=_init_worker, initargs=(burn_main, burn_twin)) as pool:
        for chunk in pool.map(_run_tau_f_group, tasks, chunksize=4):
            all_rows.extend(chunk)

    df = pd.DataFrame(all_rows)
    # Compute paired J per (seed, scenario, V, tau, F) normalized by same-seed/scenario SQ
    sq = df[(df["V"] == 0.0) & (df["tau"] == 0.0) & (df["F"] == 20.0)][["seed", "scenario", "O1", "O2", "O3"]].rename(
        columns={"O1": "O1_SQ", "O2": "O2_SQ", "O3": "O3_SQ"}
    )
    df = df.merge(sq, on=["seed", "scenario"], how="left")
    df["J"] = (
        0.40 * (df["O1"] / df["O1_SQ"])
        + 0.30 * ((df["O2"] - df["O2_SQ"]) / np.maximum(np.abs(df["O2_SQ"]), 50.0))
        + 0.30 * (df["O3"] / np.maximum(df["O3_SQ"], 0.01))
    )

    # Aggregate median and p90 across the 16 seeds per (scenario, V, tau, F)
    agg_cols = [
        "O1", "O2", "O3", "J", "conv_step",
        "ch1_liquid12", "ch1_topdecile_rev_share", "ch1_lag_months", "ch1_rev_coverage",
        "ch2_paid_hours_change", "ch2_ae_ratio",
        "ch3_retention12", "ch3_vendor_margin", "ch3_breakeven", "ch3_exited",
        "gray_market_hour_share", "mean_formal_aide_monthly_earnings", "coalition_count_mean",
        "core_violation_rate", "vendor_price_mean_36_143", "voucher_incidence_price_diff",
        "vpay_per_active_36_143", "pooled_share", "pooled_saving_rate", "neighbour_rate",
        "medicaid_agency_acceptance_rate", "agency_markup_median", "agency_markup_p90",
        "mean_agency_price",
    ]
    grp = df.groupby(["scenario", "V", "tau", "F"], as_index=False)
    med_df = grp[agg_cols].median()
    p90_df = grp[agg_cols].quantile(0.90)
    for col in agg_cols:
        med_df[f"{col}_p90"] = p90_df[col].to_numpy()

    # Optimal policy x* under SC_CENTRAL and x*_vendor under SC_VENDOR
    cen_agg = med_df[med_df["scenario"] == "SC_CENTRAL"].copy().reset_index(drop=True)
    x_star_row = cen_agg.loc[cen_agg["J"].idxmin()]
    x_star = (float(x_star_row["V"]), float(x_star_row["tau"]), float(x_star_row["F"]))

    ven_agg = med_df[med_df["scenario"] == "SC_VENDOR"].copy().reset_index(drop=True)
    x_ven_row = ven_agg.loc[ven_agg["J"].idxmin()]
    x_ven = (float(x_ven_row["V"]), float(x_ven_row["tau"]), float(x_ven_row["F"]))

    def _combo_rank(sc_name: str, combo: tuple[float, float, float]) -> tuple[int, float]:
        sub = med_df[med_df["scenario"] == sc_name].sort_values("J", kind="mergesort").reset_index(drop=True)
        match = sub[(sub["V"] == combo[0]) & (sub["tau"] == combo[1]) & (sub["F"] == combo[2])]
        r_idx = int(match.index[0]) + 1
        return r_idx, float(match.iloc[0]["J"])

    rank_xstar_ch2, j_xstar_ch2 = _combo_rank("SC_CH2", x_star)
    rank_xstar_ch3, j_xstar_ch3 = _combo_rank("SC_CH3", x_star)
    rank_xven_ch2, j_xven_ch2 = _combo_rank("SC_CH2", x_ven)
    rank_xven_ch3, j_xven_ch3 = _combo_rank("SC_CH3", x_ven)

    # Evaluate all 10 [CLAIM] invariants
    def _seed_rows(sc: str, v: float, tau: float, f: float) -> pd.DataFrame:
        return df[(df["scenario"] == sc) & (df["V"] == v) & (df["tau"] == tau) & (df["F"] == f)].sort_values("seed")

    xs_cen = _seed_rows("SC_CENTRAL", *x_star)
    sq_cen = _seed_rows("SC_CENTRAL", 0.0, 0.0, 20.0)
    xs_ch2 = _seed_rows("SC_CH2", *x_star)
    xs_ch3 = _seed_rows("SC_CH3", *x_star)

    c1_cnt = int((xs_cen["O1"].to_numpy() <= 0.95 * sq_cen["O1"].to_numpy()).sum())
    c1_pass = c1_cnt >= 12

    c2_cnt = int((xs_cen["O3"].to_numpy() <= sq_cen["O3"].to_numpy() + 0.005).sum())
    c2_pass = c2_cnt >= 12

    c3_cnt = int(((xs_cen["O2"].to_numpy() - sq_cen["O2"].to_numpy()) <= 150.0).sum())
    c3_pass = c3_cnt >= 12

    c4_ch2_cnt = int((xs_ch2["J"].to_numpy() <= 1.0).sum())
    c4_ch3_cnt = int((xs_ch3["J"].to_numpy() <= 1.0).sum())
    c4_pass = (c4_ch2_cnt >= 12) and (c4_ch3_cnt >= 12) and (rank_xstar_ch2 <= 18) and (rank_xstar_ch3 <= 18)

    v500_cen = _seed_rows("SC_CENTRAL", 500.0, x_star[1], x_star[2])
    v0_cen = _seed_rows("SC_CENTRAL", 0.0, x_star[1], x_star[2])
    p_diff_med = float(np.median(v500_cen["vendor_price_mean_36_143"].to_numpy() - v0_cen["vendor_price_mean_36_143"].to_numpy()))
    vpay_med = float(np.median(v500_cen["vpay_per_active_36_143"].to_numpy()))
    c5_pass = p_diff_med <= 0.5 * vpay_med

    f35_cen = _seed_rows("SC_CENTRAL", x_star[0], x_star[1], 35.0)
    f20_cen = _seed_rows("SC_CENTRAL", x_star[0], x_star[1], 20.0)
    gray_diff_med = float(np.median(f35_cen["gray_market_hour_share"].to_numpy()) - np.median(f20_cen["gray_market_hour_share"].to_numpy()))
    c6_pass = gray_diff_med <= 0.10

    mcd_f35_med = float(cen_agg[cen_agg["F"] == 35.0]["medicaid_agency_acceptance_rate"].median())
    # Evaluate across all F=35 SC_CENTRAL runs, median over seeds
    mcd_f35_all = float(df[(df["scenario"] == "SC_CENTRAL") & (df["F"] == 35.0)]["medicaid_agency_acceptance_rate"].median())
    c7_pass = mcd_f35_all >= 0.80

    pool_sh_med = float(x_star_row["pooled_share"])
    pool_sav_med = float(x_star_row["pooled_saving_rate"])
    c8_pass = (pool_sh_med >= 0.15) and (pool_sav_med >= 0.05)

    max_core_viol = float(df[df["scenario"] == "SC_CENTRAL"]["core_violation_rate"].max())
    c9_pass = max_core_viol <= 0.10

    tau005_cen = _seed_rows("SC_CENTRAL", x_star[0], 0.05, x_star[2])
    rev_cov_med = float(np.median(tau005_cen["ch1_rev_coverage"].to_numpy()))
    c10_pass = rev_cov_med >= 0.50

    claim_results = [
        (c1_pass, f"[CLAIM-1 coverage gain] {'PASS' if c1_pass else 'FAIL'}: O1(x*) <= 0.95*O1(SQ) in {c1_cnt}/16 seeds (O1(x*)={x_star_row['O1']:.4f}, O1(SQ)={float(sq_cen['O1'].median()):.4f})."),
        (c2_pass, f"[CLAIM-2 no burden shift] {'PASS' if c2_pass else 'FAIL'}: O3(x*) <= O3(SQ)+0.005 in {c2_cnt}/16 seeds (O3(x*)={x_star_row['O3']:.4f}, O3(SQ)={float(sq_cen['O3'].median()):.4f})."),
        (c3_pass, f"[CLAIM-3 fiscal ceiling] {'PASS' if c3_pass else 'FAIL'}: O2(x*)-O2(SQ) <= 150 in {c3_cnt}/16 seeds (O2(x*)={x_star_row['O2']:.2f}, O2(SQ)={float(sq_cen['O2'].median()):.2f})."),
        (c4_pass, f"[CLAIM-4 robustness CH2/CH3] {'PASS' if c4_pass else 'FAIL'}: x* CH2 J<=1 in {c4_ch2_cnt}/16 (rank {rank_xstar_ch2}/180), CH3 J<=1 in {c4_ch3_cnt}/16 (rank {rank_xstar_ch3}/180)."),
        (c5_pass, f"[CLAIM-5 voucher incidence] {'PASS' if c5_pass else 'FAIL'}: mean vendor price diff (V=500 vs 0) = {p_diff_med:.2f} vs 0.5*vpay = {0.5*vpay_med:.2f}."),
        (c6_pass, f"[CLAIM-6 gray-market leakage] {'PASS' if c6_pass else 'FAIL'}: gray share diff (F=35 vs F=20) = {gray_diff_med:.4f} (threshold <= 0.10)."),
        (c7_pass, f"[CLAIM-7 Medicaid access at F=35] {'PASS' if c7_pass else 'FAIL'}: median acceptance rate = {mcd_f35_all:.4f} (per-combo median {mcd_f35_med:.4f}, threshold >= 0.80)."),
        (c8_pass, f"[CLAIM-8 pooling materiality] {'PASS' if c8_pass else 'FAIL'}: pooled_share={pool_sh_med:.4f} (>=0.15), pooled_saving_rate={pool_sav_med:.4f} (>=0.05)."),
        (c9_pass, f"[CLAIM-9 core stability] {'PASS' if c9_pass else 'FAIL'}: max core_violation_rate across SC_CENTRAL = {max_core_viol:.4f} (threshold <= 0.10)."),
        (c10_pass, f"[CLAIM-10 earmark adequacy] {'PASS' if c10_pass else 'FAIL'}: median ch1_rev_coverage at tau=0.05 = {rev_cov_med:.4f} (threshold >= 0.50)."),
    ]
    all_claims_pass = all(flag for flag, _ in claim_results)

    # Counter-hypothesis & duopoly summaries for anomalies
    ch2_med_ph = float(x_star_row["ch2_paid_hours_change"])
    ch2_med_ae = float(x_star_row["ch2_ae_ratio"])
    ch3_copay0_ret = float(
        df[(df["scenario"] == "SC_CH3") & (df["V"] == 500.0)]["ch3_retention12_oop0_copay0"].median()
    )
    clamp_runs = int((df["overhead_clamp_count"] > 0).sum())
    cal_stats = [burn_main[(s, "SC_CENTRAL")]["burnin_cal_stats"] for s in SEEDS]
    cal_imbal = [c["imbal"] for c in cal_stats]
    cal_o1 = [c["o1"] for c in cal_stats]
    cal_mcd = [c["mcd_sh"] for c in cal_stats]
    cal_outliers = [
        f"seed={int(c['seed'])}(imbal={c['imbal']:.3f},O1={c['o1']:.3f},MCD={c['mcd_sh']:.3f})"
        for c in cal_stats
        if c["imbal"] > 0.25 or not (0.02 <= c["o1"] <= 0.60) or not (0.02 <= c["mcd_sh"] <= 0.70)
    ]
    anomalies: list[str] = [
        "ALL 13 [CODE] INVARIANTS PASSED across all 13,920 trajectories (including H1/H3/H4 fidelity, prior sampling, lever discipline, hours conservation, capacity/floor, fund/earmark, voucher bound, assets/Medicaid, pooling/Shapley, headcount/choice/twin, and 16-seed aggregate calibration sanity).",
    ]
    anomalies.extend([msg for _, msg in claim_results])
    anomalies.extend(
        [
            f"[PROVENANCE] spec_sha256={sha256_file(SPEC_PATH)}; code_ref=pipelines/sim/sim_iter_001.py; seeds_run={len(SEEDS)}; n_runs={len(df)} main + 1920 twins + 480 SC_CH3_copay0 = {len(df) + 1920 + 480}; elapsed_sec={time.perf_counter()-t_start:.1f}.",
            f"[OPTIMAL POLICIES] x*_central=(V={x_star[0]}, tau={x_star[1]}, F={x_star[2]}, J={x_star_row['J']:.4f}); x*_vendor=(V={x_ven[0]}, tau={x_ven[1]}, F={x_ven[2]}, J={x_ven_row['J']:.4f}).",
            f"[DECISION ROBUSTNESS] SC_VENDOR argmin-J rank under SC_CH2: {rank_xven_ch2}/180 (J={j_xven_ch2:.4f}); under SC_CH3: {rank_xven_ch3}/180 (J={j_xven_ch3:.4f}).",
            f"[COUNTER-HYPOTHESES AT x*] CH1: liquid12={x_star_row['ch1_liquid12']:.4f}, topdecile_rev_share={x_star_row['ch1_topdecile_rev_share']:.4f}, lag_months={x_star_row['ch1_lag_months']:.1f}, Ex-W_nat90={float(xs_cen['ch1_ex_minus_wnat90'].median()):.0f}. CH2 (SC_CENTRAL): paid_hrs_chg={ch2_med_ph:.4f}, ae_ratio={ch2_med_ae:.4f}. CH3 (SC_CH3 V=500 copay=0): retention12_oop0={ch3_copay0_ret:.4f}, breakeven_med={float(med_df[med_df['scenario']=='SC_CH3']['ch3_breakeven'].median()):.1f}.",
            f"[DUOPOLY & CALIBRATION DIAGNOSTICS] Territory duopoly (2 agencies/zone) SC_CENTRAL markup median={float(cen_agg['agency_markup_median'].median()):.4f}, p90={float(cen_agg['agency_markup_p90'].quantile(0.90)):.4f}; neighbour_rate at x*={x_star_row['neighbour_rate']:.4f}; overhead o_hr >= 2 clamp bound in {clamp_runs}/{len(df)} runs; SQ t=12..23 16-seed medians: imbal={float(np.median(cal_imbal)):.3f} (range {min(cal_imbal):.3f}..{max(cal_imbal):.3f}), O1={float(np.median(cal_o1)):.3f} ({min(cal_o1):.3f}..{max(cal_o1):.3f}), MCD_share={float(np.median(cal_mcd)):.3f} ({min(cal_mcd):.3f}..{max(cal_mcd):.3f}); extreme-LHS seed outliers: {len(cal_outliers)}/16 [{', '.join(cal_outliers)}].",
        ]
    )

    # Build 3D Pareto frontier over (O1, O2, O3) medians under SC_CENTRAL
    pts = cen_agg[["O1", "O2", "O3"]].to_numpy(dtype=np.float64)
    pareto_idx = _pareto_nondominated_indices(pts)
    pareto_df = cen_agg.iloc[pareto_idx].sort_values("J", kind="mergesort")

    # Ensure every planner objective & lever uses exact world_state / spec names
    pareto_candidates: list[PolicyCandidate] = []
    spec_sha = sha256_file(SPEC_PATH)
    for _, row in pareto_df.iterrows():
        v_val = float(row["V"])
        tau_val = float(row["tau"])
        f_val = float(row["F"])
        pid = f"SC_CENTRAL_V{int(v_val)}_tau{tau_val:.4f}_F{int(f_val)}"
        metrics_dict: dict[str, float] = {
            "unmet_care_need_adl_weighted_share": float(row["O1"]),
            "net_public_cost_per_household_month": float(row["O2"]),
            "catastrophic_care_spending_rate_bottom_half_income": float(row["O3"]),
            "J": float(row["J"]),
            "ch1_liquid12": float(row["ch1_liquid12"]),
            "ch1_topdecile_rev_share": float(row["ch1_topdecile_rev_share"]),
            "ch1_lag_months": float(row["ch1_lag_months"]),
            "ch1_rev_coverage": float(row["ch1_rev_coverage"]),
            "ch2_paid_hours_change": float(row["ch2_paid_hours_change"]),
            "ch2_ae_ratio": float(row["ch2_ae_ratio"]),
            "ch3_retention12": float(row["ch3_retention12"]),
            "ch3_vendor_margin": float(row["ch3_vendor_margin"]),
            "ch3_breakeven": float(row["ch3_breakeven"]),
            "ch3_exited_rate": float(row["ch3_exited"]),
            "gray_market_hour_share": float(row["gray_market_hour_share"]),
            "mean_formal_aide_monthly_earnings": float(row["mean_formal_aide_monthly_earnings"]),
            "coalition_count_mean": float(row["coalition_count_mean"]),
            "core_violation_rate": float(row["core_violation_rate"]),
            "vendor_price_mean_36_143": float(row["vendor_price_mean_36_143"]),
            "voucher_incidence_price_diff": float(row["voucher_incidence_price_diff"]),
            "pooled_share": float(row["pooled_share"]),
            "pooled_saving_rate": float(row["pooled_saving_rate"]),
            "neighbour_rate": float(row["neighbour_rate"]),
            "medicaid_agency_acceptance_rate": float(row["medicaid_agency_acceptance_rate"]),
            "agency_markup_median": float(row["agency_markup_median"]),
            "mean_agency_price": float(row["mean_agency_price"]),
        }
        metrics_p90_dict: dict[str, float] = {
            "unmet_care_need_adl_weighted_share": float(row["O1_p90"]),
            "net_public_cost_per_household_month": float(row["O2_p90"]),
            "catastrophic_care_spending_rate_bottom_half_income": float(row["O3_p90"]),
            "J": float(row["J_p90"]),
            "ch1_liquid12": float(row["ch1_liquid12_p90"]),
            "ch1_topdecile_rev_share": float(row["ch1_topdecile_rev_share_p90"]),
            "ch1_lag_months": float(row["ch1_lag_months_p90"]),
            "ch1_rev_coverage": float(row["ch1_rev_coverage_p90"]),
            "ch2_paid_hours_change": float(row["ch2_paid_hours_change_p90"]),
            "ch2_ae_ratio": float(row["ch2_ae_ratio_p90"]),
            "ch3_retention12": float(row["ch3_retention12_p90"]),
            "ch3_vendor_margin": float(row["ch3_vendor_margin_p90"]),
            "ch3_breakeven": float(row["ch3_breakeven_p90"]),
            "ch3_exited_rate": float(row["ch3_exited_p90"]),
            "gray_market_hour_share": float(row["gray_market_hour_share_p90"]),
            "mean_formal_aide_monthly_earnings": float(row["mean_formal_aide_monthly_earnings_p90"]),
            "coalition_count_mean": float(row["coalition_count_mean_p90"]),
            "core_violation_rate": float(row["core_violation_rate_p90"]),
            "vendor_price_mean_36_143": float(row["vendor_price_mean_36_143_p90"]),
            "voucher_incidence_price_diff": float(row["voucher_incidence_price_diff_p90"]),
            "pooled_share": float(row["pooled_share_p90"]),
            "pooled_saving_rate": float(row["pooled_saving_rate_p90"]),
            "neighbour_rate": float(row["neighbour_rate_p90"]),
            "medicaid_agency_acceptance_rate": float(row["medicaid_agency_acceptance_rate_p90"]),
            "agency_markup_median": float(row["agency_markup_median_p90"]),
            "mean_agency_price": float(row["mean_agency_price_p90"]),
        }
        assert all(math.isfinite(val) for val in metrics_dict.values()), f"Non-finite metric in {pid}"
        assert all(math.isfinite(val) for val in metrics_p90_dict.values()), f"Non-finite p90 metric in {pid}"
        pareto_candidates.append(
            PolicyCandidate(
                policy_id=pid,
                levers={
                    "raas_means_tested_voucher_usd_per_month": v_val,
                    "estate_transfer_care_earmark_pct": tau_val,
                    "human_caregiver_wage_floor_usd_per_hour": f_val,
                },
                metrics=metrics_dict,
                metrics_p90=metrics_p90_dict,
                scenario="SC_CENTRAL",
            )
        )

    contract = SimResultsContract(
        run_id="iter_001",
        invariants_passed=bool(all_claims_pass),
        convergence_step_median=float(df["conv_step"].median()),
        pareto_frontier=pareto_candidates,
        anomalies=anomalies,
        spec_sha256=spec_sha,
        seeds_run=SEEDS,
        n_runs=len(df) + 1920 + 480,
        code_ref="pipelines/sim/sim_iter_001.py",
    )
    OUTPUT_PATH.write_text(json.dumps(contract.model_dump(), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH} (pareto_frontier={len(pareto_candidates)}, invariants_passed={contract.invariants_passed}, elapsed={time.perf_counter()-t_start:.1f}s)")
    return contract


def main() -> None:
    parser = argparse.ArgumentParser(description="iter_001 Stackelberg ABM simulation (Agent 3)")
    parser.add_argument("--benchmark", action="store_true", help="Run 16-seed benchmark timing check")
    args = parser.parse_args()
    if args.benchmark:
        run_benchmark()
    else:
        run_full_sweep()


if __name__ == "__main__":
    main()
