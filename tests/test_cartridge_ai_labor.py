"""Cartridge ai_labor_reallocation (archetype matching): mechanism, determinism, churn mill, gates, registry.

iter_001 and iter_002 are committed as unsealed diagnostics (see reports/ai_labor_reallocation_diagnostic.md):
these tests pin that state rather than pretend a seal exists.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.contracts.c1_world_state import WorldStateContract  # noqa: E402
from engine.gates import lineage, registry, release_blockers  # noqa: E402
from engine.mechanisms.matching import MatchingMechanism  # noqa: E402

SLUG = "ai_labor_reallocation"
CART = ROOT / "domains" / SLUG
SIM_DIR = CART / "pipelines" / "sim"


def _load(name: str):
    if str(SIM_DIR) not in sys.path:
        sys.path.insert(0, str(SIM_DIR))
    spec = importlib.util.spec_from_file_location(name, SIM_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def s1():
    return _load("sim_iter_001")


@pytest.fixture(scope="module")
def s2():
    return _load("sim_iter_002")


@pytest.fixture(scope="module")
def ctx2(s2):
    return s2.make_seed(3)


# --------------------------------------------------------------------------- matching mechanism
def test_matching_classes_implement_the_protocol(s1, s2):
    assert isinstance(s1.AILaborDeferredAcceptance(), MatchingMechanism)
    assert isinstance(s2.AILaborDeferredAcceptance(), MatchingMechanism)


def _random_market(rng, P, F, common_rank=False):
    props = {f"w{i}": [f"f{j}" for j in rng.permutation(F)] for i in range(P)}
    base = [f"w{i}" for i in rng.permutation(P)]
    recv = {f"f{j}": (list(base) if common_rank else [f"w{i}" for i in rng.permutation(P)]) for j in range(F)}
    caps = {f"f{j}": int(rng.integers(0, 4)) for j in range(F)}
    return props, recv, caps


@pytest.mark.parametrize("trial", range(25))
def test_gale_shapley_assignment_is_stable(s2, trial):
    rng = np.random.default_rng(trial)
    da = s2.AILaborDeferredAcceptance()
    props, recv, caps = _random_market(rng, int(rng.integers(1, 30)), int(rng.integers(1, 8)))
    a = da.match(props, recv, caps)
    assert set(a) == set(props)
    loads = {}
    for r in a.values():
        if r is not None:
            loads[r] = loads.get(r, 0) + 1
    assert all(loads[r] <= caps[r] for r in loads)
    assert da.is_stable(a)


def test_is_stable_detects_a_blocking_pair(s2):
    da = s2.AILaborDeferredAcceptance()
    props = {"w0": ["f0", "f1"], "w1": ["f0", "f1"]}
    recv = {"f0": ["w0", "w1"], "f1": ["w0", "w1"]}
    caps = {"f0": 1, "f1": 1}
    assert da.match(props, recv, caps) == {"w0": "f0", "w1": "f1"}
    # w0 and f0 both prefer each other to this assignment: a blocking pair.
    assert not da.is_stable({"w0": "f1", "w1": "f0"})
    # An unmatched seeker facing spare capacity it wants also blocks.
    assert not da.is_stable({"w0": "f0", "w1": None})


@pytest.mark.parametrize("trial", range(10))
def test_fast_path_equals_generic_da_under_a_common_ranking(s1, trial):
    rng = np.random.default_rng(100 + trial)
    P, F = int(rng.integers(2, 40)), int(rng.integers(1, 8))
    util = rng.gumbel(size=(P, F))
    z = rng.normal(size=P)
    cap = rng.integers(0, 5, size=F)
    util = np.where(cap[None, :] > 0, util, -np.inf)
    a = s1.serial_dictatorship(util, z, cap)
    assert s1.blocking_pairs(util, z, cap, a) == 0
    open_f = [f for f in range(F) if cap[f] > 0]
    props = {f"w{i}": [f"f{f}" for f in sorted(open_f, key=lambda f: (-util[i, f], f))] for i in range(P)}
    order = np.lexsort((np.arange(P), -z))
    recv = {f"f{f}": [f"w{i}" for i in order] for f in open_f}
    da = s1.AILaborDeferredAcceptance()
    g = da.match(props, recv, {f"f{f}": int(cap[f]) for f in open_f})
    assert g == {f"w{i}": (f"f{a[i]}" if a[i] >= 0 else None) for i in range(P)}


# --------------------------------------------------------------------------- determinism and accounting
def test_runs_are_deterministic_across_fixed_seeds(s2, ctx2):
    pol = s2.policy_set()[5]
    r1 = s2.run(ctx2, pol, 0.01, "central")
    r2 = s2.run(s2.make_seed(3), pol, 0.01, "central")
    for k in ("J", "U_sum", "pipeline", "fund_balance", "hires", "credited_hires", "n_block"):
        assert r1[k] == r2[k]
    assert r1["Pi"] == r2["Pi"]
    assert r1["n_block"] == 0 and not r1["viol"] and r1["fund_identity"]


def test_status_quo_pays_nothing_and_vendor_claim_is_isolated(s2, ctx2):
    sq = s2.policy_set()[0]
    r = s2.run(ctx2, sq, 0.0, "central")
    assert r["fund_outlay"] == 0.0 and r["credited_hires"] == 0
    x = s2.policy_set()[6]
    base = s2.run(ctx2, x, 0.01, "central")
    for av in (0.7, 0.9):
        alt = s2.run(ctx2, x, 0.01, "central", a_v_override=av)
        assert alt["J"] == base["J"] and alt["U_sum"] == base["U_sum"]


# --------------------------------------------------------------------------- Goodhart churn mill
def test_churn_mill_inside_the_clawback_window_is_clawed_back(s2, ctx2):
    """A termination before clawback_retention_months repays credits, adds a debit and a J scarring charge."""
    pol = next(p for p in s2.policy_set() if p.pid == "s35_k1_c24_v00_b12_l12")
    comp = s2.run(ctx2, pol, 0.02, "central", s_pt=0.5)
    dev = s2.run(ctx2, pol, 0.02, "central", s_pt=0.5, deviation=(0, 0, 12))
    assert dev["terminations"] > 0
    assert dev["clawback"] > 0  # tenure 12 < 24: every credit received for those apprentices is repaid
    assert dev["NT_disc"] > 0 and comp["NT_disc"] == 0
    assert comp["clawback"] == 0 and comp["terminations"] == 0
    assert not dev["viol"]
    # A firing at exactly the clawback month escapes repayment (the iter_002 red-team finding behind CLAIM-2).
    edge = s2.run(ctx2, pol, 0.02, "central", s_pt=0.5, deviation=(0, 0, 24))
    assert edge["clawback"] == 0


def test_no_credit_without_a_subsidy(s2, ctx2):
    vo = s2.policy_set()[1]
    r = s2.run(ctx2, vo, 0.01, "central", s_pt=0.5, deviation=(0, 1, 12))
    assert r["credited_hires"] == 0 and r["terminations"] == 0


def test_echo_chamber_vendor_claim_cannot_be_a_hard_invariant():
    ws = json.loads((CART / "runs" / "iter_002" / "01_world_state.json").read_text())
    assert ws["epistemic_status"] == "audited"
    assert "junior_task_automation_share_vendor_claim" in ws["uncertain_priors"]
    bad = copy.deepcopy(ws)
    bad["hard_invariants"]["junior_task_automation_share_vendor_claim"] = bad["uncertain_priors"].pop(
        "junior_task_automation_share_vendor_claim")
    with pytest.raises(ValidationError, match="advocacy_or_media"):
        WorldStateContract.model_validate(bad)


# --------------------------------------------------------------------------- gates, release blockers, registry
def test_release_blockers_are_key_addressed_and_enforced_from_iter_001():
    rb = release_blockers.load(CART / "release_blockers.yaml")
    assert rb.enforce_from_iter == "iter_001"
    assert set(rb.claims) == {"CLAIM-1", "CLAIM-2", "CLAIM-3"}
    assert rb.parameters["objective_displaced_cohort_scarring_shadow_cost_usd"].sanity_check == "shadow_cost"
    assert release_blockers.enforced_claims_for_iteration(CART, "001") == ["CLAIM-1", "CLAIM-2", "CLAIM-3"]


@pytest.mark.parametrize("it, failing", [("001", "CLAIM-3"), ("002", "CLAIM-2")])
def test_committed_iterations_pass_c1_c2_c4_and_fail_one_claim_honestly(it, failing):
    for stage, kw in (("c1", {"require_audited": True}), ("c2", {}), ("c4", {})):
        r = lineage.validate_stage(ROOT, stage, it, domain=SLUG, **kw)
        assert r.passed, (stage, r.errors)
    c3 = lineage.validate_stage(ROOT, "c3", it, allow_audit_override=False, domain=SLUG)
    assert c3.present and not c3.passed
    assert len(c3.errors) == 1 and c3.errors[0].startswith(f"{failing}:")


def test_iter_002_integrates_every_iter_001_shock_by_key():
    spec = lineage.load_stage(ROOT, "c2", "002", SLUG)
    audit = lineage.load_stage(ROOT, "c4", "001", SLUG)
    enc = {s.parameter: s.encoding for s in spec.shock_integration}
    assert {s.parameter for s in audit.next_iter_shocks} <= set(enc)
    assert all(e.startswith(("INTEGRATED", "DEFERRED")) for e in enc.values())


def test_unsealed_iterations_cannot_be_sealed_and_verify_seal_strict_reports_it():
    for it in ("001", "002"):
        assert not lineage.is_sealed(ROOT, it, SLUG)
        assert lineage.verify_seal(ROOT, it, allow_audit_override=False, domain=SLUG) == [
            f"iter_{it} is not sealed (no MANIFEST.sha256)."]
        note = lineage.load_audit_note(ROOT, it, SLUG)
        assert note["acknowledged_claims"] == []


def test_registry_entry_and_cli():
    assert registry.validate_registry(ROOT) == []
    entry = next(d for d in registry.load_registry(ROOT).domains if d.slug == SLUG)
    assert entry.archetype == "matching" and entry.status == "active"
    assert entry.latest_iter == "iter_004" and entry.last_sealed_iter is None
    out = subprocess.run([sys.executable, "engine/gates/validate.py", "validate-registry"], cwd=ROOT,
                         capture_output=True, text=True)
    assert out.returncode == 0 and "[PASS]" in out.stdout
    out = subprocess.run([sys.executable, "engine/gates/validate.py", "--domain", SLUG, "verify-seal", "002",
                          "--strict"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 1 and "not sealed" in out.stdout
