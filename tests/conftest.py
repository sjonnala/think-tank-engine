"""Shared fixtures: build a minimal, fully valid iteration in a temp repo root."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "contracts"))  # historical top-level imports (lineage, c1_world_state, ...)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # engine.*, domains.*

DOMAIN = "elder_care_raas"
RUNS = ROOT / "domains" / DOMAIN / "runs"  # committed iterations


def runs_dir(root: Path, domain: str = DOMAIN) -> Path:
    return root / "domains" / domain / "runs"

LEVERS = {
    "voucher_usd": {"min": 0.0, "max": 500.0, "unit": "usd_per_month", "source_id": "census"},
    "wage_floor_usd": {"min": 20.0, "max": 35.0, "unit": "usd_per_hour", "source_id": "census"},
}


def world_state(iter_id: str = "iter_001", status: str = "audited") -> dict:
    return {
        "run_id": iter_id,
        "domain": "test domain",
        "epistemic_status": status,
        "sources": [
            {"source_id": "census", "publisher": "US Census", "source_type": "empirical_primary",
             "incentive_bias": "low_neutral", "cui_bono_note": "Federal survey; no stake."},
            {"source_id": "vendor", "publisher": "Vendor deck", "source_type": "projection",
             "incentive_bias": "commercial_stake", "cui_bono_note": "Vendor gains if believed."},
        ],
        "hard_invariants": {
            "income_usd": {"min": 10.0, "max": 250001.0, "mean": 90000.0, "median": 80000.0, "p90": 130000.0,
                           "unit": "usd_per_year", "source_id": "census", "is_skewed_domain": True},
        },
        "uncertain_priors": {
            "subscription_usd": {"min": 50.0, "max": 1000.0, "median": 250.0, "p90": 450.0, "source_id": "vendor"},
        },
        "tunable_levers": copy.deepcopy(LEVERS),
        "counter_hypotheses": ["Adoption stalls on tech aversion.", "Unit economics collapse on maintenance."],
        "dataset_path": f"runs/{iter_id}/01_dataset.parquet",
        "checksum_sha256": "0" * 64,  # filled by write_iteration
    }


def spec(iter_id: str = "iter_001") -> dict:
    return {
        "run_id": iter_id,
        "model_type": "stackelberg_abm",
        "planner_objectives": [
            {"name": "unmet_need", "weight": 0.6, "direction": "minimize"},
            {"name": "fiscal_cost", "weight": 0.4, "direction": "minimize"},
        ],
        "agent_classes": [{"name": "household", "utility_fn": "u = -cost", "bounded_rationality": "logit(lambda=2)"}],
        "invariants_to_assert": ["hours_supplied >= 0"],
        "sweep_grid": {"seeds": [1, 2, 3], "steps": 12},
        "lever_grid": {"voucher_usd": [0, 250, 500], "wage_floor_usd": [20, 35]},
        "scenarios": [{"name": "central", "description": "baseline"}],
    }


def results(iter_id: str = "iter_001") -> dict:
    return {
        "run_id": iter_id,
        "invariants_passed": True,
        "convergence_step_median": 8,
        "seeds_run": [1, 2, 3],
        "pareto_frontier": [{
            "policy_id": "pol_1",
            "levers": {"voucher_usd": 250, "wage_floor_usd": 20},
            "metrics": {"unmet_need": 0.1, "fiscal_cost": 12.0},
            "metrics_p90": {"unmet_need": 0.2},
            "scenario": "central",
        }],
        "anomalies": [],
    }


def audit(iter_id: str = "iter_001") -> dict:
    return {
        "run_id": iter_id,
        "target_policy_id": "pol_1",
        "vulnerabilities": [{"type": "goodhart_exploit", "actor": "vendor", "mechanism": "Bills idle units.",
                             "severity": "high"}],
        "next_iter_shocks": [{"parameter": "audit_rate", "proposed_lever": True},
                             {"parameter": "ai_shock_t30", "multiplier": 1.8, "onset_step": 30}],
    }


def write_iteration(root: Path, n: str = "001", stages=("c1", "c2", "c3", "c4"), **overrides) -> Path:
    """Write a valid iteration; `overrides` maps stage -> dict to replace that payload."""
    iter_id = f"iter_{n}"
    d = runs_dir(root) / iter_id
    d.mkdir(parents=True, exist_ok=True)
    data = b"PAR1-fake-parquet-" + n.encode()
    (d / "01_dataset.parquet").write_bytes(data)
    payloads = {"c1": world_state(iter_id), "c2": spec(iter_id), "c3": results(iter_id), "c4": audit(iter_id)}
    payloads["c1"]["checksum_sha256"] = hashlib.sha256(data).hexdigest()
    payloads.update(overrides)
    files = {"c1": "01_world_state.json", "c2": "02_mechanism_spec.yaml",
             "c3": "03_sim_results.json", "c4": "04_redteam_audit.json"}
    for stage in stages:
        text = yaml.safe_dump(payloads[stage]) if stage == "c2" else json.dumps(payloads[stage], indent=2)
        (d / files[stage]).write_text(text)
    return d


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return tmp_path
