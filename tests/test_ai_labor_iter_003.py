"""ai_labor_reallocation iter_003 (churn-closure mechanism): mechanism rules, live relabel harness, affiliate
groups, dual-stress solvency, stability, and the committed iter_003 artifacts.

Mechanism tests run sim_iter_003.run on a few seeds; artifact tests read runs/iter_003/ as committed.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.gates import lineage, registry  # noqa: E402
from engine.mechanisms.matching import MatchingMechanism  # noqa: E402

SLUG = "ai_labor_reallocation"
CART = ROOT / "domains" / SLUG
SIM_DIR = CART / "pipelines" / "sim"
RUN3 = CART / "runs" / "iter_003"


def _load(name: str, source: str | None = None):
    if str(SIM_DIR) not in sys.path:
        sys.path.insert(0, str(SIM_DIR))
    if source is None:
        spec = importlib.util.spec_from_file_location(name, SIM_DIR / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    mod = types.ModuleType(name)
    mod.__file__ = str(SIM_DIR / "sim_iter_003.py")
    sys.modules[name] = mod
    exec(compile(source, mod.__file__, "exec"), mod.__dict__)
    return mod


@pytest.fixture(scope="module")
def s3():
    return _load("sim_iter_003")


@pytest.fixture(scope="module")
def ctxs(s3):
    return {sd: s3.make_seed(sd) for sd in range(12)}


@pytest.fixture(scope="module")
def results():
    return json.loads((RUN3 / "03_sim_results.json").read_text())


def _line(results, prefix):
    hits = [a for a in results["anomalies"] if a.startswith(prefix)]
    assert hits, prefix
    return hits[0]


# --------------------------------------------------------------------------- promotion-vested clawback (R-24)
def test_promotion_vested_clawback_at_tenure_24_when_T_JM_above_24(s3, ctxs):
    ref = s3.REF_POL
    assert ref.vest == 1 and int(ref.claw) == 24
    fixed = s3.Policy(**{**ref.__dict__, "vest": 0})
    found = 0
    for sd, ctx in ctxs.items():
        if ctx.draws["T_JM"] <= 24:
            continue
        for rk in (0, 1, 2, 3, 4):
            r = s3.run(ctx, ref, 0.02, "central", s_pt=0.5, deviation=(rk, "T", 24))
            if r["terminations"] == 0:
                continue
            found += 1
            # every credited junior fired at tenure == clawback_retention_months before promotion repays in full
            assert r["n_clawbacks"] == r["terminations"] and r["clawback"] > 0
            # and adds one debit per credit month received (12 for a full spell), never fewer than one
            assert r["debits_added"] >= r["terminations"]
            assert r["debits_added"] == 12 * r["terminations"]
            # under the iter_002 fixed-month rule the same firing escapes repayment and adds one debit each
            r0 = s3.run(ctx, fixed, 0.02, "central", s_pt=0.5, deviation=(rk, "T", 24))
            assert r0["n_clawbacks"] == 0 and r0["clawback"] == 0.0
            assert r0["debits_added"] == r0["terminations"]
    assert found >= 3


def test_termination_triggers_cover_the_boundary_and_pre_promotion(s3):
    th = s3.theta_c(s3.REF_POL)
    assert th[0] == "PC" and th[-1] == "PP" and {12, 23, 24, 25} <= set(th)
    assert s3.theta_rot(s3.REF_POL) == ["PC", 24, "PP"]
    kinds = [v[0] for v in s3.variants(s3.REF_POL)]
    assert kinds.count("T") == 6 and kinds.count("FT") == 6 and kinds.count("ROT") == 3
    assert kinds.count("LAU") == 1 and kinds.count("FL") == 1


# --------------------------------------------------------------------------- live S9 relabel harness (R-35)
def test_live_relabel_harness_rejects_every_request(s3, ctxs):
    for sd in (0, 1):
        r = s3.run(ctxs[sd], s3.REF_POL, 0.02, "adversarial_stress")
        assert r["relabel_requests"] > 0
        assert r["relabel_credits"] == 0
        assert set(r["relabel_fail"]) == {"E1"}
        assert not any("credits" in v for v in r["viol"])
        st = s3.run(ctxs[sd], s3.REF_POL, 0.02, "adversarial_stress", selftest=True)
        assert st["relabel_credits"] > 0


def test_relabel_harness_catches_a_mocked_E1_E2_bug():
    """Mutate the live credit_decision (E1 and E2 always pass) in a throwaway copy: the harness must count credits."""
    src = (SIM_DIR / "sim_iter_003.py").read_text()
    e1 = 'if not (mode == "hire" and pool_at_open[i]):'
    e2 = "if ever_mid[i]:"
    assert src.count(e1) == 1 and src.count(e2) == 1
    mut = _load("sim_iter_003_mutant", src.replace(e1, "if False:").replace(e2, "if False:"))
    ctx = mut.make_seed(0)
    r = mut.run(ctx, mut.REF_POL, 0.02, "adversarial_stress")
    assert r["relabel_requests"] > 0
    assert r["relabel_credits"] > 0  # the zero-credit assertion above would fail under this bug
    assert any("relabel request credited" in v for v in r["viol"])


# --------------------------------------------------------------------------- affiliate groups (R-32)
def test_affiliate_group_rotation_block(s3, ctxs):
    ref = s3.REF_POL
    per_firm = s3.Policy(**{**ref.__dict__, "scope": 1})
    side, side_cred_g2, side_cred_g1 = 0, 0, 0
    for sd in (0, 1, 2):
        for rk in (0, 4, 9):
            for dev in ((rk, "LAU", None), (rk, "ROT", "PC"), (rk, "ROT", 24)):
                r2 = s3.run(ctxs[sd], ref, 0.02, "central", s_pt=0.5, deviation=dev)
                r1 = s3.run(ctxs[sd], per_firm, 0.02, "central", s_pt=0.5, deviation=dev)
                assert r2["aff_firm"] != r2["dev_firm"]
                side += r2["side_hires"]
                side_cred_g2 += r2["side_credited"]
                side_cred_g1 += r1["side_credited"]
                assert not any("same-group rehire" in v for v in r2["viol"] + r1["viol"])
    assert side > 0
    assert side_cred_g2 == 0          # A terminates -> B rehires earns no credit at group scope
    assert side_cred_g1 > 0           # the per-firm scope (iter_002 rule) lets the launder re-credit


def test_affiliate_pairs_are_adjacent_size_ranks(s3, ctxs):
    ctx = ctxs[0]
    partner = ctx.rank_order[ctx.rank_of ^ 1]
    assert np.all(partner[partner] == np.arange(s3.N_F)) and np.all(partner != np.arange(s3.N_F))
    assert sorted(ctx.sp.tolist()) == ctx.sp.tolist() and len(ctx.sp) == s3.N_SP


# --------------------------------------------------------------------------- dual-stress solvency (R-30)
def test_adversarial_stress_p10_fund_is_solvent_for_x_rec(s3, results):
    cen = next(p for p in results["pareto_frontier"]
               if p["scenario"] == "central" and p["metrics"].get("churn_p90_dpayoff_musd") is not None
               and f"x_rec={p['policy_id']} " in _line(results, "[CLAIM-2"))
    lev = cen["levers"]
    pol = s3.Policy(lev["apprenticeship_wage_credit_share"], lev["senior_mentorship_ratio_cap"],
                    lev["clawback_retention_months"], lev["voucher_retraining_months"],
                    lev["net_additionality_baseline_months"], lev["per_worker_lifetime_credit_months"],
                    int(lev["clawback_vesting_rule"]), int(lev["net_additionality_quota_counting_rule"]),
                    int(lev["net_additionality_baseline_demand_index"]), int(lev["idle_fund_levy_rebate_rule"]),
                    int(lev["corporate_group_debit_scope"]), lev["poach_training_compensation_share"])
    assert pol.pid == cen["policy_id"]
    tau = lev["training_levy_rate"]
    assert 0.0 <= tau <= 0.03
    fb = [s3.run(s3.make_seed(sd), pol, tau, "adversarial_stress")["fund_balance"] for sd in range(64)]
    p10 = float(np.quantile(fb, 0.1))
    assert p10 >= 0
    assert abs(p10 - cen["metrics"]["adversarial_fund_balance_p10_musd"]) < 1e-9
    assert "[CODE fund_identity_dual_solvency_and_idle_rule] PASS" in results["anomalies"]


def test_idle_levy_is_suspended_only_without_programme_outlay(s3, ctxs):
    r = s3.run(ctxs[0], s3.VO_POL, 0.02, "central")
    off = s3.run(ctxs[0], s3.Policy(**{**s3.VO_POL.__dict__, "idle": 0}), 0.02, "central")
    assert off["idle_months"] == 0
    assert r["idle_months"] >= 0 and not any("(fund)" in v for v in r["viol"])
    sq = s3.run(ctxs[0], s3.Policy(**{**s3.SQ_POL.__dict__, "idle": 1}), 0.02, "central")
    assert sq["idle_months"] == 60 - s3.W_IDLE  # no outlay ever: the levy is suspended from t = 12


# --------------------------------------------------------------------------- stability (CLAIM-1)
def test_zero_blocking_pairs_across_policies_arms_and_deviations(s3, ctxs):
    assert isinstance(s3.AILaborDeferredAcceptance(), MatchingMechanism)
    blocks = markets = 0
    for sd in (0, 1):
        for sc in ("central", "strategic_poacher", "adversarial_stress", "demand_tail_t36", "pool_exit_high"):
            for pol in (s3.SQ_POL, s3.REF_POL):
                r = s3.run(ctxs[sd], pol, 0.02, sc)
                blocks += r["n_block"]
                markets += r["n_markets"]
        for v in s3.variants(s3.REF_POL):
            r = s3.run(ctxs[sd], s3.REF_POL, 0.02, "central", s_pt=0.5, deviation=(3,) + v)
            blocks += r["n_block"]
            markets += r["n_markets"]
    a = s3.run(ctxs[2], s3.REF_POL, 0.02, "central", audit=True)
    assert a["audit_markets"] > 0 and a["audit_mismatch"] == 0
    assert blocks == 0 and markets > 0


def test_runs_are_deterministic_and_conserve_headcount(s3, ctxs):
    a = s3.run(ctxs[5], s3.REF_POL, 0.02, "strategic_poacher")
    b = s3.run(ctxs[5], s3.REF_POL, 0.02, "strategic_poacher")
    assert a["J"] == b["J"] and a["Pi"] == b["Pi"] and a["strategic_poaches"] > 0
    assert not any("headcount" in v for v in a["viol"])
    assert a["fund_identity"]


# --------------------------------------------------------------------------- committed artifacts and gates
def test_iter_003_c1_c2_pass_and_integrate_every_iter_002_shock_by_key():
    for stage, kw in (("c1", {"require_audited": True}), ("c2", {})):
        r = lineage.validate_stage(ROOT, stage, "003", domain=SLUG, **kw)
        assert r.passed, (stage, r.errors)
    spec = lineage.load_stage(ROOT, "c2", "003", SLUG)
    audit = lineage.load_stage(ROOT, "c4", "002", SLUG)
    enc = {s.parameter: s.encoding for s in spec.shock_integration}
    assert {s.parameter for s in audit.next_iter_shocks} <= set(enc)
    assert len(audit.next_iter_shocks) == 11
    ws = json.loads((RUN3 / "01_world_state.json").read_text())
    assert "pool_exit_to_adjacent_occupation_rate_monthly" in ws["uncertain_priors"]
    assert ws["uncertain_priors"]["pool_exit_to_adjacent_occupation_rate_monthly"]["source_id"] == \
        "occupational_mobility_cps_sipp"


def test_iter_003_results_report_claims_and_seal_state_consistently(results):
    assert results["seeds_run"] == list(range(64))
    for cid in ("CLAIM-1", "CLAIM-2", "CLAIM-3"):
        assert len([a for a in results["anomalies"] if re.match(rf"^\[{cid}\b[^\]]*\]\s+(PASS|FAIL):", a)]) == 1
    verdict = {cid: re.match(rf"^\[{cid}\b[^\]]*\]\s+(PASS|FAIL):", _line(results, f"[{cid} ")).group(1)
               for cid in ("CLAIM-1", "CLAIM-2", "CLAIM-3")}
    assert verdict["CLAIM-1"] == "PASS"
    c3 = lineage.validate_stage(ROOT, "c3", "003", allow_audit_override=False, domain=SLUG)
    failing = sorted(c for c, v in verdict.items() if v == "FAIL")
    sealed = lineage.is_sealed(ROOT, "003", SLUG)
    if failing:
        assert not sealed and not c3.passed
        assert sorted(e.split(":")[0] for e in c3.errors) == failing
        assert not (CART / "runs" / "iter_003_AUDIT_NOTE.md").exists() or \
            lineage.load_audit_note(ROOT, "003", SLUG)["acknowledged_claims"] == []
    else:
        assert c3.passed and sealed
        assert lineage.verify_seal(ROOT, "003", allow_audit_override=False, domain=SLUG) == []
    entry = next(d for d in registry.load_registry(ROOT).domains if d.slug == SLUG)
    assert entry.latest_iter >= "iter_003"  # later iterations advance latest_iter (iter_004 brief)
    assert (entry.last_sealed_iter == "iter_003") == sealed


def test_earlier_iterations_are_untouched():
    for it, n in (("iter_001", 5), ("iter_002", 5)):
        d = CART / "runs" / it
        assert len([p for p in d.iterdir() if p.is_file()]) == n
        assert not (d / "MANIFEST.sha256").exists()
