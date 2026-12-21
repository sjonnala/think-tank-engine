"""ai_labor_reallocation iter_004 (incentive-compatible closure attempt): cash-settled debits and the debit_gift
placebo, train-or-pay strike deterrence, affiliate poach rotation, the countercyclical credit outlay cap, the dual
CLAIM-2 statistic, stability, and the committed iter_004 artifacts.

Mechanism tests run sim_iter_004.run on a few seeds; artifact tests read runs/iter_004/ as committed.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from dataclasses import replace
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
RUN4 = CART / "runs" / "iter_004"
TAU = 0.02


def _load(name: str):
    if str(SIM_DIR) not in sys.path:
        sys.path.insert(0, str(SIM_DIR))
    spec = importlib.util.spec_from_file_location(name, SIM_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def s4():
    return _load("sim_iter_004")


@pytest.fixture(scope="module")
def ctxs(s4):
    return {sd: s4.make_seed(sd) for sd in range(8)}


@pytest.fixture(scope="module")
def results():
    return json.loads((RUN4 / "03_sim_results.json").read_text())


def _line(results, prefix):
    hits = [a for a in results["anomalies"] if a.startswith(prefix)]
    assert hits, prefix
    return hits[0]


def _dpi(s4, r, c, kind):
    return s4.pair_payoff(r, c, kind)[0]


# --------------------------------------------------------------------------- R-45 cash settlement and debit_gift
def test_debit_gift_never_raises_firm_payoff_under_cash_settlement(s4, ctxs):
    ref = s4.REF_POL
    assert ref.settle == 1
    counter = replace(ref, settle=0)
    gains_counter = []
    for sd in (0, 1, 2):
        base = s4.run(ctxs[sd], ref, TAU, "central", s_pt=0.5)
        base0 = s4.run(ctxs[sd], counter, TAU, "central", s_pt=0.5)
        for rk in (0, 4, 9, 14, 19):
            r = s4.run(ctxs[sd], ref, TAU, "central", s_pt=0.5, deviation=(rk, "DG", None))
            g = _dpi(s4, r, base, "DG")
            # the gift is a pure cash charge of 36 * s * w_J at t = 12 under settlement: a penalty never pays
            w_J = ctxs[sd].draws["w_J"]
            assert g < 0
            assert abs(g + 1e-6 * s4.DG_N * ref.s * w_J * s4.BETA ** s4.DG_T) < 0.05
            assert r["debits_added"] == s4.DG_N
            r0 = s4.run(ctxs[sd], counter, TAU, "central", s_pt=0.5, deviation=(rk, "DG", None))
            gains_counter.append(_dpi(s4, r0, base0, "DG"))
    # the iter_003 debit counter turns the same gift into a hiring freeze that can pay
    assert max(gains_counter) > 0


def test_terminations_are_settled_in_cash_and_kept_out_of_the_posting_belief(s4, ctxs):
    ref = s4.REF_POL
    found = 0
    for sd in (0, 1, 2, 3):
        for rk in (0, 4, 9):
            r = s4.run(ctxs[sd], ref, TAU, "central", s_pt=0.5, deviation=(rk, "T", "PC"))
            if r["terminations"] == 0:
                continue
            found += 1
            assert r["n_settled_dev"] == r["terminations"]
            assert r["n_clawbacks"] == r["terminations"]           # promotion-vested clawback still applies
            assert r["settle_charge"] >= 1e-6 * s4.ITS * s4.SC * r["terminations"] - 1e-9
            assert not any("debit" in v for v in r["viol"])
    assert found >= 4
    # the settlement charge floor is the planner's own termination scarring charge
    src = (SIM_DIR / "sim_iter_004.py").read_text()
    assert "max(s * w_J * db, ITS * SC)" in src
    assert "dbt = debit[grp].astype(float) if settle == 0 else np.zeros(N_F)" in src


# --------------------------------------------------------------------------- R-47/R-48 train-or-pay and strikes
def test_unilateral_post_zero_strike_is_unprofitable_with_train_or_pay(s4, ctxs):
    ref = s4.REF_POL
    assert ref.top == 1 and ref.topm == 24.0 and ref.tsh == 0.5
    gains = []
    for sd in (0, 1, 2, 3):
        base = s4.run(ctxs[sd], ref, TAU, "central", s_pt=0.5)
        for rk in (0, 1, 9, 19):
            r = s4.run(ctxs[sd], ref, TAU, "central", s_pt=0.5, deviation=(rk, "PZ", None))
            assert r["hires_f"][r["dev_firm"]] < base["hires_f"][r["dev_firm"]]
            assert r["surcharge"] > base["surcharge"]
            gains.append(_dpi(s4, r, base, "PZ"))
    assert np.median(gains) < 0 and max(gains) < 0


def test_top_ten_coalition_strike_is_unprofitable_at_both_passthrough_values(s4, ctxs):
    ref = s4.REF_POL
    n = int(round(s4.STRIKE_SHARE * s4.N_F))
    assert n == 10
    for spt in (0.0, 0.5):
        agg = []
        for sd in (0, 1, 2, 3):
            c = s4.run(ctxs[sd], ref, TAU, "central", s_pt=spt)
            r = s4.run(ctxs[sd], ref, TAU, "central", s_pt=spt, strike=n)
            strikers = ctxs[sd].rank_order[:n]
            assert sum(r["hires_f"][f] for f in strikers) < sum(c["hires_f"][f] for f in strikers)
            agg.append(sum(r["Pi"][f] - c["Pi"][f] for f in strikers))
        assert max(agg) < 0


def test_firm_payoff_includes_the_t60_terminal_value(s4, ctxs):
    r = s4.run(ctxs[0], s4.REF_POL, TAU, "central")
    tv = np.array(r["Pi"]) - np.array(r["Pi_flow"])
    assert np.all(tv > 0)
    assert abs(tv.sum() - 1e-6 * r["raw"]["tvd"]) < 1e-6   # same A60 annuity and mid/senior stock as the planner


# --------------------------------------------------------------------------- R-52 affiliate poach rotation
def test_intra_group_poach_is_a_termination_plus_rehire(s4, ctxs):
    ref = s4.REF_POL
    off = replace(ref, apr=0)
    moves, g1, g0 = 0, [], []
    for sd in (0, 1, 2):
        b1 = s4.run(ctxs[sd], ref, TAU, "central", s_pt=0.5)
        b0 = s4.run(ctxs[sd], off, TAU, "central", s_pt=0.5)
        for rk in (0, 4, 9):
            r1 = s4.run(ctxs[sd], ref, TAU, "central", s_pt=0.5, deviation=(rk, "APR", "PC"))
            r0 = s4.run(ctxs[sd], off, TAU, "central", s_pt=0.5, deviation=(rk, "APR", "PC"))
            moves += r1["apr_moves"]
            assert r1["n_settled_dev"] == r1["apr_moves"] and r0["n_settled_dev"] == 0
            assert r1["side_credited"] == 0 and r1["terminations"] == 0
            assert not any("origin fees" in v for v in r1["viol"])
            g1.append(_dpi(s4, r1, b1, "APR"))
            g0.append(_dpi(s4, r0, b0, "APR"))
    assert moves > 0
    assert np.median(g1) < np.median(g0) and max(g1) < max(g0)


# --------------------------------------------------------------------------- R-51 countercyclical cap
def test_countercyclical_cap_stabilises_the_fund_in_demand_collapse_arms(s4, ctxs):
    ref = s4.REF_POL
    off = replace(ref, ccap=0)
    for sc in ("ai_capability_jump", "vendor_replacement_stress"):
        on_fb, off_fb = [], []
        for sd in range(8):
            r1 = s4.run(ctxs[sd], ref, TAU, sc)
            r0 = s4.run(ctxs[sd], off, TAU, sc)
            assert 0.0 <= r1["kappa_min"] <= 1.0 and r0["kappa_months"] == 0
            assert r1["fund_identity"] and not any("(fund)" in v for v in r1["viol"])
            on_fb.append(r1["fund_balance"])
            off_fb.append(r0["fund_balance"])
        assert np.quantile(on_fb, 0.1) > np.quantile(off_fb, 0.1)
    # at the recommended policy's tau*, the committed results keep ai_capability_jump solvent at p10 and report
    # vendor_replacement_stress with and without the cap
    res = json.loads((RUN4 / "03_sim_results.json").read_text())
    line = _line(res, "[COUNTERCYCLICAL]")
    m = re.search(r"ai_capability_jump: p10 fund (-?[\d.]+) with the cap vs (-?[\d.]+) without", line)
    assert m and float(m.group(1)) >= 0
    assert "vendor_replacement_stress: p10 fund" in line


# --------------------------------------------------------------------------- dual CLAIM-2 statistic
def _fake(Pi, dev, aff, J=0.0, NT=0.0, Jd1=None, floor=0):
    return {"Pi": list(Pi), "dev_firm": dev, "aff_firm": aff, "J": J, "J_dil1": J if Jd1 is None else Jd1,
            "NT_disc": NT, "floor_firm": floor}


def test_dual_claim2_statistic_requires_both_raw_and_placebo_clauses(s4):
    N = s4.N_F
    base = {0: _fake([0.0] * N, -1, -1), 1: _fake([0.0] * N, -1, -1)}
    vs = [("T", "PC"), ("FL", None)]

    def store(gain_dev, shift):
        st = {}
        for sd in (0, 1):
            pi = [shift] * N
            pi[0] = gain_dev[sd]
            st[(0, ("T", "PC"), sd)] = _fake(pi, 0, 1, floor=10)
            st[(0, ("FL", None), sd)] = _fake([0.0] * N, 0, 1, floor=10)
        return st
    # raw medians <= 0 but the deviant beats a common negative shift: placebo clause fails
    out = s4.claim2_stats(store([-0.1, -0.1], -0.5), base, [0], [0, 1], vs)
    assert out["raw_max"] <= 0 and out["p90"] > 0 and not out["firm_payoff_pass"]
    # raw gain positive although bystanders gain more: raw clause fails, placebo passes
    out = s4.claim2_stats(store([0.2, 0.2], 0.5), base, [0], [0, 1], vs)
    assert out["raw_max"] > 0 and out["p90"] <= 0 and not out["firm_payoff_pass"]
    # both clauses hold only when the deviant loses in absolute and relative terms; no epsilon anywhere
    out = s4.claim2_stats(store([-0.2, 0.0], 0.0), base, [0], [0, 1], vs)
    assert out["raw_max"] <= 0 and out["p90"] <= 0 and out["firm_payoff_pass"]
    src = (SIM_DIR / "sim_iter_004.py").read_text()
    assert 'out["firm_payoff_pass"] = out["raw_max"] <= 0 and out["p90"] <= 0' in src


def test_variant_family_covers_every_b11_deviation(s4):
    kinds = [v[0] for v in s4.variants(s4.REF_POL)]
    assert kinds.count("T") == 6 and kinds.count("FT") == 6 and kinds.count("ROT") == 3 and kinds.count("APR") == 3
    for k in ("LAU", "PZ", "DG", "FL"):
        assert kinds.count(k) == 1
    assert set(s4.GROUP_KINDS) == {"ROT", "LAU", "APR"}


# --------------------------------------------------------------------------- stability (CLAIM-1)
def test_zero_blocking_pairs_across_policies_arms_and_deviations(s4, ctxs):
    assert isinstance(s4.AILaborDeferredAcceptance(), MatchingMechanism)
    blocks = markets = 0
    for sd in (0, 1):
        for sc in ("central", "strategic_poacher", "ai_capability_jump", "vendor_replacement_stress"):
            for pol in (s4.SQ_POL, s4.REF_POL):
                r = s4.run(ctxs[sd], pol, TAU, sc)
                blocks += r["n_block"]
                markets += r["n_markets"]
        for v in s4.variants(s4.REF_POL):
            r = s4.run(ctxs[sd], s4.REF_POL, TAU, "central", s_pt=0.5, deviation=(3,) + v)
            blocks += r["n_block"]
            markets += r["n_markets"]
        r = s4.run(ctxs[sd], s4.REF_POL, TAU, "central", s_pt=0.5, strike=10)
        blocks += r["n_block"]
        markets += r["n_markets"]
    a = s4.run(ctxs[2], s4.REF_POL, TAU, "central", audit=True)
    assert a["audit_markets"] > 0 and a["audit_mismatch"] == 0
    assert blocks == 0 and markets > 0


def test_seed_contexts_are_shared_with_iter_003(s4):
    s3 = _load("sim_iter_003")
    a, b = s4.make_seed(0), s3.make_seed(0)
    assert a.draws == b.draws and np.array_equal(a.init["status"], b.init["status"])
    assert a.calib["P_hist"] == b.calib["P_hist"]


# --------------------------------------------------------------------------- committed artifacts and gates
def test_iter_004_c1_c2_pass_and_integrate_every_iter_003_shock_by_key():
    for stage, kw in (("c1", {"require_audited": True}), ("c2", {})):
        r = lineage.validate_stage(ROOT, stage, "004", domain=SLUG, **kw)
        assert r.passed, (stage, r.errors)
    spec = lineage.load_stage(ROOT, "c2", "004", SLUG)
    audit = lineage.load_stage(ROOT, "c4", "003", SLUG)
    enc = {s.parameter for s in spec.shock_integration}
    assert {s.parameter for s in audit.next_iter_shocks} <= enc
    assert len(audit.next_iter_shocks) == 10
    ws = json.loads((RUN4 / "01_world_state.json").read_text())
    pe = ws["uncertain_priors"]["pool_exit_to_adjacent_occupation_rate_monthly"]
    assert (pe["min"], pe["max"]) == (0.005, 0.12)
    assert any("derived" in n.lower() and "pool_exit" in n for n in ws["audit_notes"] if "[iter_004" in n)


def test_iter_004_results_report_claims_and_seal_state_consistently(results):
    assert results["seeds_run"] == list(range(64))
    for cid in ("CLAIM-1", "CLAIM-2", "CLAIM-3"):
        assert len([a for a in results["anomalies"] if re.match(rf"^\[{cid}\b[^\]]*\]\s+(PASS|FAIL):", a)]) == 1
    verdict = {cid: re.match(rf"^\[{cid}\b[^\]]*\]\s+(PASS|FAIL):", _line(results, f"[{cid} ")).group(1)
               for cid in ("CLAIM-1", "CLAIM-2", "CLAIM-3")}
    assert verdict["CLAIM-1"] == "PASS"
    c2 = _line(results, "[CLAIM-2 ")
    assert "firm_payoff: raw max" in c2 and "placebo-differenced" in c2       # both statistics side by side
    assert "blocking-pair markets = 0 of" in _line(results, "[CLAIM-1 ")
    c3 = lineage.validate_stage(ROOT, "c3", "004", allow_audit_override=False, domain=SLUG)
    failing = sorted(c for c, v in verdict.items() if v == "FAIL")
    sealed = lineage.is_sealed(ROOT, "004", SLUG)
    if failing:
        assert not sealed and not c3.passed
        assert sorted(e.split(":")[0] for e in c3.errors) == failing
        assert not (CART / "runs" / "iter_004_AUDIT_NOTE.md").exists() or \
            lineage.load_audit_note(ROOT, "004", SLUG)["acknowledged_claims"] == []
    else:
        assert c3.passed and sealed
        assert lineage.verify_seal(ROOT, "004", allow_audit_override=False, domain=SLUG) == []
    entry = next(d for d in registry.load_registry(ROOT).domains if d.slug == SLUG)
    assert entry.latest_iter >= "iter_004"
    assert (entry.last_sealed_iter == "iter_004") == sealed


def test_earlier_iterations_are_untouched():
    for it, n in (("iter_001", 5), ("iter_002", 5), ("iter_003", 5)):
        d = CART / "runs" / it
        assert len([p for p in d.iterdir() if p.is_file()]) == n
        assert not (d / "MANIFEST.sha256").exists()
