"""ai_labor_reallocation iter_005 (v1 domain-closure attempt): the over-bandwidth charge and posting forfeit, the
intra-pair compliant reallocation, the train-or-pay waiver and burden cap, the settlement scope with anti-laundering,
the grandfathered credit-scale floor, the three-clause CLAIM-2 gate with its null placebo, stability, and the
committed iter_005 artifacts.

Mechanism tests run sim_iter_005.run on a few seeds; artifact tests read runs/iter_005/ as committed.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.gates import lineage, registry  # noqa: E402
from engine.mechanisms.matching import MatchingMechanism  # noqa: E402

SLUG = "ai_labor_reallocation"
CART = ROOT / "domains" / SLUG
SIM_DIR = CART / "pipelines" / "sim"
RUN5 = CART / "runs" / "iter_005"
TAU = 0.025


def _load(name: str):
    if str(SIM_DIR) not in sys.path:
        sys.path.insert(0, str(SIM_DIR))
    spec = importlib.util.spec_from_file_location(name, SIM_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def s5():
    return _load("sim_iter_005")


@pytest.fixture(scope="module")
def ctxs(s5):
    return {sd: s5.make_seed(sd) for sd in range(4)}


@pytest.fixture(scope="module")
def results():
    return json.loads((RUN5 / "03_sim_results.json").read_text())


def _line(results, prefix):
    hits = [a for a in results["anomalies"] if a.startswith(prefix)]
    assert hits, prefix
    return hits[0]


# --------------------------------------------------------------------------- R-54 / R-55 over-bandwidth flood
def test_over_bandwidth_charge_equals_the_dilution_term_and_forfeit_hits_the_flood(s5, ctxs):
    ref = s5.REF_POL
    assert ref.obc == 1 and ref.pfr == 1
    charged = forfeited = 0
    for sd in (0, 1):
        c = s5.run(ctxs[sd], ref, TAU, "central", s_pt=0.5)
        assert c["obc_identity"] and c["forfeit_months"] == 0 and not c["viol"]
        for rk in (17, 19):
            r = s5.run(ctxs[sd], ref, TAU, "central", s_pt=0.5, deviation=(rk, "FL", None))
            assert r["obc_identity"]
            charged += r["obc_dev"] > 0
            forfeited += r["forfeit_dev"] > 0
            off = s5.run(ctxs[sd], replace(ref, obc=0, pfr=0), TAU, "central", s_pt=0.5, deviation=(rk, "FL", None))
            assert off["obc_charge"] == 0.0 and off["forfeit_months"] == 0
    assert charged > 0 and forfeited > 0


# --------------------------------------------------------------------------- R-57 intra-pair reallocation
def test_intra_pair_reallocation_moves_juniors_at_zero_charge_and_conserves_headcount(s5, ctxs):
    ref = s5.REF_POL
    on = s5.run(ctxs[0], ref, TAU, "central")
    off = s5.run(ctxs[0], replace(ref, ipr=0), TAU, "central")
    assert on["realloc_moves"] > 0 and off["realloc_moves"] == 0
    for r in (on, off):
        assert not r["viol"] and r["terminations"] == 0 and r["clawback"] == 0.0 and r["settle_charge"] == 0.0


# --------------------------------------------------------------------------- R-58 / R-59 train-or-pay
def test_pool_waiver_never_raises_the_surcharge_and_burden_stays_within_the_cap(s5, ctxs):
    ref = s5.REF_POL
    for sd in (0, 1, 2):
        w1 = s5.run(ctxs[sd], ref, TAU, "central")
        w0 = s5.run(ctxs[sd], replace(ref, waiv=0), TAU, "central")
        assert w1["waived_fm"] > 0
        assert w1["surcharge"] <= w0["surcharge"] + 1e-12
        for r in (w1, w0):
            assert r["burden_max"] <= ref.bcap + 1e-9


# --------------------------------------------------------------------------- R-60 settlement scope
def test_scope_rule_settles_or_exempts_every_termination_and_settles_same_pair_rehires(s5, ctxs):
    ref = s5.REF_POL
    assert ref.tscope == 1
    launder = 0
    for sd in (0, 1):
        for rk, kind, trig in ((4, "LAU", None), (8, "T", "PC"), (8, "T", "PR")):
            r = s5.run(ctxs[sd], ref, TAU, "central", s_pt=0.5, deviation=(rk, kind, trig))
            assert r["n_settled_dev"] - r["n_launder"] + r["n_exempt"] == r["terminations"]
            launder += r["n_launder"]
            if kind == "T" and trig == "PR":
                assert r["n_exempt"] == r["terminations"]        # probation separations are exempt from cash
    assert launder > 0                                            # LAU side hires trigger the anti-laundering charge
    r0 = s5.run(ctxs[0], replace(ref, tscope=0), TAU, "central", s_pt=0.5, deviation=(4, "LAU", None))
    assert r0["n_exempt"] == 0 and r0["n_settled_dev"] == r0["terminations"]


def test_settlement_floor_is_a_lever(s5, ctxs):
    ref = s5.REF_POL
    hi = s5.run(ctxs[0], ref, TAU, "central", s_pt=0.5, deviation=(8, "T", "PC"))
    lo = s5.run(ctxs[0], replace(ref, floor=34800.0), TAU, "central", s_pt=0.5, deviation=(8, "T", "PC"))
    assert hi["n_settled_dev"] > 0 and lo["settle_charge"] < hi["settle_charge"]


# --------------------------------------------------------------------------- R-63 kappa floor
def test_countercyclical_scale_respects_the_floor(s5, ctxs):
    ref = s5.REF_POL
    for sc in ("vendor_replacement_stress", "ai_capability_jump"):
        r = s5.run(ctxs[0], ref, TAU, sc)
        assert r["kappa_min"] >= ref.kfloor - 1e-12 and r["fund_identity"]


# --------------------------------------------------------------------------- R-56 gate
def test_null_bystander_is_same_size_tier_and_gate_clauses_combine(s5, ctxs):
    ref = s5.REF_POL
    for rk in (0, 17, 18, 19):
        r = s5.run(ctxs[0], ref, TAU, "central", s_pt=0.5, deviation=(rk, "DG", None))
        nr = rk + 2 if rk + 2 < s5.N_F else rk - 2
        assert r["null_firm"] == int(ctxs[0].rank_order[nr])
        assert r["null_firm"] not in (r["dev_firm"], r["aff_firm"])
    vs = [("T", "PC"), ("DG", None), ("FL", None), ("PZ", None)]
    ss, ranks = [0, 1], [18, 19]
    base = {sd: s5.run(ctxs[sd], ref, TAU, "central", s_pt=0.5) for sd in ss}
    store = {(rk, v, sd): s5.run(ctxs[sd], ref, TAU, "central", s_pt=0.5, deviation=(rk,) + v)
             for rk in ranks for v in vs for sd in ss}
    o = s5.claim2_stats(store, base, ranks, ss, vs)
    assert o["n_pairs"] == len(ranks) * len(vs)
    assert o["firm_payoff_pass"] == (o["clause1_pass"] and o["clause2_pass"] and o["clause3_pass"])
    assert o["pass"] == (o["firm_payoff_pass"] and o["planner_J_pass"])
    assert o["clause2_pass"] == (o["mean_max"] <= 0) and o["clause3_pass"] == (o["margin3_max"] <= 0)
    assert 0.0 <= o["pboot_max"] <= 1.0
    assert ("FL", None) in s5.variants(ref) and ("T", "PR") in s5.variants(ref)


# --------------------------------------------------------------------------- stability (CLAIM-1), determinism
def test_zero_blocking_pairs_across_arms_strikes_floods_and_deviations(s5, ctxs):
    assert isinstance(s5.AILaborDeferredAcceptance(), MatchingMechanism)
    blocks = markets = 0
    ref = s5.REF_POL
    runs = [s5.run(ctxs[0], ref, TAU, sc) for sc in ("central", "ai_capability_jump_early", "vendor_replacement_stress")]
    runs += [s5.run(ctxs[0], ref, TAU, "central", s_pt=0.5, strike=5, strike_int=0.5),
             s5.run(ctxs[0], ref, TAU, "central", s_pt=0.5, flood_coal=5),
             s5.run(ctxs[0], ref, TAU, "central", fwd=0)]
    runs += [s5.run(ctxs[1], ref, TAU, "central", s_pt=0.5, deviation=(3,) + v) for v in s5.variants(ref)]
    for r in runs:
        blocks += r["n_block"]
        markets += r["n_markets"]
        assert not r["viol"]
    assert blocks == 0 and markets > 0
    a = s5.run(ctxs[2], ref, TAU, "central", audit=True)
    assert a["audit_markets"] > 0 and a["audit_mismatch"] == 0
    again = s5.run(ctxs[2], ref, TAU, "central")
    assert again["J"] == a["J"] and again["Pi"] == a["Pi"]


def test_seed_contexts_are_shared_with_iter_004(s5):
    s4 = _load("sim_iter_004")
    a, b = s5.make_seed(0), s4.make_seed(0)
    assert a.draws == b.draws and a.calib["P_hist"] == b.calib["P_hist"]


def test_policy_levers_are_world_state_levers_within_bounds(s5):
    ws = json.loads((RUN5 / "01_world_state.json").read_text())
    for p in s5.policy_set():
        for k, v in p.levers(0.02).items():
            b = ws["tunable_levers"][k]
            assert b["min"] - 1e-9 <= v <= b["max"] + 1e-9, (p.pid, k, v)


# --------------------------------------------------------------------------- committed artifacts and gates
def test_iter_005_c1_c2_pass_and_integrate_every_iter_004_shock_by_key():
    for stage, kw in (("c1", {"require_audited": True}), ("c2", {})):
        r = lineage.validate_stage(ROOT, stage, "005", domain=SLUG, **kw)
        assert r.passed, (stage, r.errors)
    spec = lineage.load_stage(ROOT, "c2", "005", SLUG)
    audit = lineage.load_stage(ROOT, "c4", "004", SLUG)
    enc = {s.parameter for s in spec.shock_integration}
    assert len(audit.next_iter_shocks) == 17
    assert {s.parameter for s in audit.next_iter_shocks} <= enc
    assert sum("Release blocker" in i for i in spec.invariants_to_assert) >= 3


def test_iter_005_results_report_claims_and_seal_state_consistently(results):
    assert results["seeds_run"] == list(range(64))
    for cid in ("CLAIM-1", "CLAIM-2", "CLAIM-3"):
        assert len([a for a in results["anomalies"] if re.match(rf"^\[{cid}\b[^\]]*\]\s+(PASS|FAIL):", a)]) == 1
    verdict = {cid: re.match(rf"^\[{cid}\b[^\]]*\]\s+(PASS|FAIL):", _line(results, f"[{cid} ")).group(1)
               for cid in ("CLAIM-1", "CLAIM-2", "CLAIM-3")}
    assert verdict["CLAIM-1"] == "PASS"
    c2 = _line(results, "[CLAIM-2 ")
    for clause in ("(1) raw max", "(2) max over (rank, variant) of placebo-differenced mean",
                   "(3) max over ranks of p90_seed(max_v dPayoff_adj) - p90_seed(max_v dPayoff_adj_null)"):
        assert clause in c2
    assert "pure flood FL" in c2
    c3 = lineage.validate_stage(ROOT, "c3", "005", allow_audit_override=False, domain=SLUG)
    failing = sorted(c for c, v in verdict.items() if v == "FAIL")
    sealed = lineage.is_sealed(ROOT, "005", SLUG)
    if failing:
        assert not sealed and not c3.passed
        assert sorted(e.split(":")[0] for e in c3.errors) == failing
    else:
        assert c3.passed and sealed
        assert lineage.verify_seal(ROOT, "005", allow_audit_override=False, domain=SLUG) == []
    entry = next(d for d in registry.load_registry(ROOT).domains if d.slug == SLUG)
    assert entry.latest_iter == "iter_005"
    assert (entry.last_sealed_iter == "iter_005") == sealed


def test_iter_005_red_team_targets_the_frontier():
    r = lineage.validate_stage(ROOT, "c4", "005", domain=SLUG)
    assert r.passed, r.errors


def test_earlier_iterations_are_untouched():
    for it in ("iter_001", "iter_002", "iter_003", "iter_004"):
        d = CART / "runs" / it
        assert len([p for p in d.iterdir() if p.is_file()]) == 5
        assert not (d / "MANIFEST.sha256").exists()
    for it in ("001", "002", "003", "004"):
        assert (SIM_DIR / f"sim_iter_{it}.py").exists()
