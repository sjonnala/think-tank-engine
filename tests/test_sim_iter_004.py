"""Unit and invariant tests for domains/elder_care_raas/pipelines/sim/sim_iter_004.py (iter_004 spec)."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from domains.elder_care_raas.pipelines.sim import sim_iter_003 as s3
from domains.elder_care_raas.pipelines.sim.sim_iter_004 import (
    BENCH_COMBO,
    G_COMBOS,
    LHS_QUANTITIES_004,
    PAD_DIAG_KEYS,
    RUN_BOUND,
    SEED_BLOCKS,
    SQ,
    TAU_GRID,
    V0_VS,
    VS,
    ElderCareModel,
    argmax_lower,
    bootstrap_ci,
    build_lhs_table,
    check_prior_sampling,
    d03_fraud_ev,
    d03_rebate_score,
    d21_clawback,
    d21_prorate,
    get_params,
    load_tract_data,
    pareto_idx,
    pid_of,
    summarize,
)

V500_SB1 = BENCH_COMBO  # (V500, tau 0, F35, I1, cf8, L2, cap1.0, SB1)
V500_I0_SB0 = (500.0, 0.0, 35.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0)  # V500_tau0_F35_I0_cf0_L0_cap2_sb0
RANGES_004 = {"phi_conv": (0.25, 0.75), "sdir": (0.525, 0.90), "kc": (0.0, 0.4804), "e_sp": (0.0, 0.5928)}


class TestSimIter004(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tr = load_tract_data()
        cls.lhs = build_lhs_table()
        cls._cache: dict[tuple[int, str, tuple], dict] = {}

    def _run(self, seed: int, sc: str, combo: tuple, cache: bool = True) -> dict:
        key = (seed, sc, combo)
        if cache and key in self._cache:
            return self._cache[key]
        m = ElderCareModel(get_params(seed, sc, self.lhs), self.tr, combo)
        m.run_burn_in()
        m.set_combo(combo)
        m.run_to_end()
        s = summarize(m)
        if cache:
            self._cache[key] = s
        return s

    # ------------------------------------------------------------------ grid and LHS
    def test_grid(self) -> None:
        self.assertEqual(len(VS), 12)
        self.assertEqual(len(G_COMBOS), 288)
        self.assertEqual(len(set(G_COMBOS)), 288)
        self.assertIn(SQ, G_COMBOS)
        self.assertIn(V500_SB1, G_COMBOS)
        self.assertEqual(SQ, (0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0))
        self.assertEqual(V0_VS, (0.0, 0.0, 2.0, 0.0))
        self.assertTrue(all(len(c) == 9 and c[8] == 0.0 for c in G_COMBOS))
        self.assertEqual({(c[0], c[5], c[6], c[7]) for c in G_COMBOS}, set(VS))
        self.assertEqual(len(TAU_GRID), 32)
        self.assertEqual(RUN_BOUND, 12292)
        self.assertEqual(sorted(self.lhs), list(range(101, 165)))
        self.assertEqual(pid_of(V500_SB1), "V500_tau0_F35_I1_cf8_L2_cap1_sb1")

    def test_lhs_append_only(self) -> None:
        old = s3.build_lhs_table()
        self.assertEqual(sorted(old), sorted(self.lhs))
        for seed, row in old.items():
            for k, v in row.items():
                self.assertEqual(self.lhs[seed][k], v, (seed, k))
        # the iter_003 subset of the iter_004 builder is identical too
        sub = build_lhs_table(True, False)
        for seed, row in sub.items():
            for k, v in row.items():
                self.assertEqual(self.lhs[seed][k], v, (seed, k))
        for seed in self.lhs:
            for k in LHS_QUANTITIES_004 + ["ell_cert"]:
                self.assertIn(k, self.lhs[seed])

    def test_prior_sampling(self) -> None:
        self.assertEqual(check_prior_sampling(), [])
        for seed in self.lhs:
            prm = get_params(seed, "SC_CENTRAL", self.lhs)
            for k, (lo, hi) in RANGES_004.items():
                v = getattr(prm, k)
                self.assertTrue(lo <= v <= hi, (seed, k, v))
            self.assertIn(prm.ell_cert, (1, 2, 3, 4))
        for block in SEED_BLOCKS:
            ells = sorted(get_params(s, "SC_CENTRAL", self.lhs).ell_cert for s in block)
            self.assertEqual(ells, [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4)
        # each new quantity spreads over its range within a 16-seed block (one draw per stratum)
        for k, (lo, hi) in RANGES_004.items():
            vals = np.array([getattr(get_params(s, "SC_CENTRAL", self.lhs), k) for s in SEED_BLOCKS[0]])
            u = np.sort((vals - lo) / (hi - lo))
            self.assertTrue(np.all(np.floor(u * 16) == np.arange(16)), k)
        ne = get_params(101, "SC_NO_EFFICACY", self.lhs)
        self.assertEqual((ne.a2, ne.q_sub), (0.0, 0.6))

    # ------------------------------------------------------------------ D03 rule
    def test_d03_ev(self) -> None:
        x = {"t": 24.0, "nF": 0.0, "nE": 0.0, "nL": 0.0, "cbar": 100.0, "vleg": 0.0, "VPcum": 0.0, "PiCum": -1.0,
             "q_ver": 0.7, "q_reb": 0.4, "kc": 0.2, "L": 0.0}
        self.assertEqual(d03_fraud_ev(x), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(argmax_lower([0.0, 0.0, 0.0, 0.0]), 0)
        x.update({"nF": 10.0, "nL": 50.0, "vleg": 5000.0, "PiCum": 1e6, "VPcum": 1e5})
        ev = d03_fraud_ev(x)
        nf = 0.5 * 10.0
        pdet = 1.0 - 0.9 ** (3.0 * nf)
        frhat = max(1.0, 0.1 * nf) / max(30.0, 1.2 * (nf + 50.0))
        claw = min(0.2 * 2.0 * frhat * (1e5 + 3.0 * 100.0 * (50.0 + nf)), 1e6)
        self.assertAlmostEqual(ev[2], 3.0 * nf * 100.0 - pdet * (claw + 36.0 * 5000.0), places=6)

    # ------------------------------------------------------------------ D21 (1): nL fallback nL0_t at t = 24
    def _model(self, seed: int, sc: str, combo: tuple) -> tuple[ElderCareModel, dict]:
        m = ElderCareModel(get_params(seed, sc, self.lhs), self.tr, combo)
        m.run_burn_in()
        tp = m.taper(m.h_y)
        pre = {"nsub_tp": int((m.h_sub & (tp > 0)).sum()), "p_R23": float(m.p_R23)}
        m.set_combo(combo)
        m.run_to_end()
        return m, pre

    def test_d21_nl0_fallback_t24(self) -> None:
        m, pre = self._model(102, "SC_CENTRAL", V500_I0_SB0)
        vend = m.vendor
        self.assertGreater(len(vend.ev_log), 0)
        e = vend.ev_log[0]
        x = e["x"]
        self.assertEqual(e["t"], 24)
        self.assertTrue(e["nL_fallback"])  # no legitimate claim in t = 21..23 (V = 0 under SQ)
        # nL0_24 = PT0_24 * #{h : real subscription in t = 23 (active or failed) and taper(y_h) > 0}
        self.assertEqual(e["nsub_tp"], pre["nsub_tp"])
        i24 = 24 // 3  # decision index of t = 24 (decisions every 3 months from t = 0)
        p24 = float(vend.price.arms[vend.price.played[i24]])
        a24 = float(vend.addon.arms[vend.addon.played[i24]])
        V, cap_lev, SB, nocap = V500_I0_SB0[0], V500_I0_SB0[6], V500_I0_SB0[7], V500_I0_SB0[8]
        cref = cap_lev * pre["p_R23"] * m.c_full_t(24) / m.c_full23  # SB = 0 payable test at month 24's price
        self.assertEqual(e["pt0"], 1.0 if p24 <= cref + 1e-12 else 0.0)
        self.assertEqual(e["pt0"], 1.0 if m.payable(24, p24, a24, cap_lev, SB, nocap) else 0.0)
        self.assertEqual(x["nL"], e["pt0"] * e["nsub_tp"])
        self.assertGreater(x["nL"], 0.0)
        # cbar at the committed V (no claim in the quarter) and vleg = cbar*nL; Dloss = min(36, 143 - t)*vleg > 0 at t = 24
        p23 = float(vend.price.arms[vend.price.played[i24 - 1]])
        self.assertAlmostEqual(x["cbar"], min(V, (1.0 - m.prm.copay) * p23), places=9)
        self.assertAlmostEqual(x["vleg"], x["cbar"] * x["nL"], places=9)
        self.assertGreater(e["dloss"], 0.0)
        self.assertAlmostEqual(e["dloss"], 36.0 * x["vleg"], places=9)
        # the fr arm (and the rebate arm) equal the D03 argmax recomputed from the logged inputs
        for ent in vend.ev_log:
            self.assertEqual(ent["ev"], d03_fraud_ev(dict(ent["x"])))
            self.assertEqual(ent["fr"], argmax_lower(d03_fraud_ev(dict(ent["x"]))))
            self.assertEqual(ent["rb"], argmax_lower(d03_rebate_score(dict(ent["x"]), np.array(ent["rb_q"]))))
        self.assertEqual(dict(m.code_fail), {})

    def test_d21_nl0_zero_only_without_taper(self) -> None:
        # nL0 = 0 only when no t-1 subscriber has taper > 0 or the price is not payable; then Dloss = 0 as written [D21]
        m, pre = self._model(101, "SC_CENTRAL", V500_I0_SB0)
        e = m.vendor.ev_log[0]
        self.assertEqual(e["nsub_tp"], pre["nsub_tp"])
        if e["x"]["nL"] == 0.0:
            self.assertTrue(e["nsub_tp"] == 0 or e["pt0"] == 0.0)
            self.assertEqual(e["dloss"], 0.0)

    # ------------------------------------------------------------------ D21 (2): step-7 evaluation order (a)-(e)
    def test_d21_step7_order_unit(self) -> None:
        r = d21_clawback(vp_paid_prev=1000.0, vdue=500.0, hhpay=200.0, cost_v=300.0, picum_prev=100.0, fr_hat=0.1, kc=0.5)
        self.assertAlmostEqual(r["vpcum"], 1500.0)  # paid months < t + month t at its due value
        self.assertAlmostEqual(r["picum"], 500.0)  # PiCum_{t-1} + HHpay + VPdue - c_full*units
        self.assertAlmostEqual(r["cb"], 300.0)
        self.assertAlmostEqual(r["cbc"], 150.0)  # min(kc*CB, max(0, PiCum))
        self.assertAlmostEqual(r["cbu"], 150.0)
        b_prime, pr = d21_prorate(b_rem=100.0, cbc=r["cbc"], padcb=50.0, d_prime=1000.0, bs0=True)
        self.assertAlmostEqual(b_prime, 300.0)  # B' includes CBc computed from due values
        self.assertAlmostEqual(pr, 0.3)
        self.assertEqual(d21_prorate(100.0, 0.0, 0.0, 1000.0, False), (100.0, 1.0))  # bs = 1: pr = 1
        self.assertEqual(d21_prorate(100.0, 0.0, 0.0, 0.0, True)[1], 1.0)  # D' = 0
        self.assertEqual(d21_clawback(0.0, 100.0, 0.0, 500.0, -10.0, 0.5, 0.4)["cbc"], 0.0)  # PiCum < 0: nothing collected

    def test_d21_step7_order_run(self) -> None:
        c = (500.0, TAU_GRID[1], 35.0, 1.0, 8.0, 0.0, 2.0, 0.0, 0.0)
        m, _ = self._model(102, "SC_NO_BACKSTOP", c)
        r = m.m["d21_step7"]
        self.assertIsNotNone(r)
        self.assertEqual(r["bs0"], 1.0)
        # (b) month t at its pre-pro-rating due value, months < t at paid values
        self.assertAlmostEqual(r["vpcum"], r["vp_paid_prev"] + r["vdue"], places=6)
        self.assertAlmostEqual(r["picum"], r["picum_prev"] + r["hhpay"] + r["vdue"] - r["cost_v"], places=6)
        # (c) CB, CBc from (b)
        self.assertAlmostEqual(r["cb"], 2.0 * r["fr_hat"] * r["vpcum"], places=6)
        self.assertAlmostEqual(r["cbc"], min(r["kc"] * r["cb"], max(0.0, r["picum"])), places=6)
        # (d) B' includes CBc; pr from B'/D'
        self.assertAlmostEqual(r["b_prime"], r["b_rem"] + r["cbc"] + r["padcb"], places=6)
        self.assertAlmostEqual(r["pr"], min(1.0, r["b_prime"] / r["d_prime"]), places=12)
        self.assertLess(r["pr"], 1.0)  # this run pro-rates in the detection month
        self.assertGreater(r["cbc"], 0.0)
        # (e) payments pr x due; running totals carry month t at its paid value afterwards
        self.assertAlmostEqual(r["vp_paid"], r["pr"] * r["vdue"], places=6)
        self.assertAlmostEqual(r["vp_total_after"], r["vp_paid_prev"] + r["vp_paid"], places=6)
        self.assertAlmostEqual(r["picum_after"], r["picum_prev"] + r["hhpay"] + r["vp_paid"] - r["cost_v"], places=6)
        self.assertEqual(dict(m.code_fail), {})
        cb = m.m["cb_check"]
        self.assertAlmostEqual(cb[2], r["vpcum"], places=9)
        self.assertAlmostEqual(cb[3], r["cbc"], places=9)

    # ------------------------------------------------------------------ per-run invariants
    def _check_run(self, s: dict) -> None:
        self.assertEqual(s["code_fail"], {})
        self.assertEqual(s["cb_ok"], 1)
        self.assertLess(s["a_identity_max"], 1e-6)  # sum a = Out + CBc + PadCB [D01]
        self.assertGreaterEqual(s["a_min"], -1e-9)  # a_h,t >= 0 [D01]
        self.assertEqual(s["chat_neg"], 0)
        if not math.isnan(s["chat_min"]):
            self.assertGreaterEqual(s["chat_min"], -1e-9)
        for k in ("O1", "O1_alive", "O3"):
            self.assertTrue(0.0 <= s[k] <= 1.0, k)
        self.assertGreater(s["O4"], 0.0)
        self.assertEqual(s["pr_min"], 1.0)  # bs = 1 in SC_CENTRAL
        self.assertTrue(0.0 <= s["uf_mean"] <= 1.0)
        self.assertGreaterEqual(s["ext_phm"], -1e-9)

    def test_sq_run_invariants(self) -> None:
        s = self._run(101, "SC_CENTRAL", SQ)
        self._check_run(s)
        self.assertIn("calibrated", s["calib"])  # status depends only on the burn-in (seed 101 fails the imbalance criterion)
        self.assertEqual(s["fr_path"], [0.0] * len(s["fr_path"]))  # V = 0: fr = 0 [D03]
        self.assertEqual(s["msp_max"], 1.0)  # F = 20 <= 25: no spillover [D08]

    def test_voucher_sb1_run_invariants(self) -> None:
        s = self._run(102, "SC_CENTRAL", V500_SB1)
        self._check_run(s)
        self.assertEqual(s["sc_play"][1], 0.0)  # screening forced to 0 under SB = 1 [D13]
        self.assertGreater(len(s["ev_log"]), 0)
        self.assertLessEqual(s["cbc_phm"], s["cb_phm"] + 1e-12)
        self.assertAlmostEqual(s["cb_phm"], s["cbc_phm"] + s["cbu_phm"], places=9)

    def test_no_backstop_prorating(self) -> None:
        c = (500.0, TAU_GRID[1], 35.0, 1.0, 8.0, 0.0, 2.0, 0.0, 0.0)
        s = self._run(101, "SC_NO_BACKSTOP", c, cache=False)
        self.assertEqual(s["code_fail"], {})
        self.assertLess(s["a_identity_max"], 1e-6)
        self.assertGreaterEqual(s["a_min"], -1e-9)
        self.assertTrue(0.0 <= s["pr_min"] <= 1.0)
        self.assertEqual(s["g_backstop_phm"], 0.0)

    def test_hh_traits_stream(self) -> None:
        prm = get_params(101, "SC_CENTRAL", self.lhs)
        m = ElderCareModel(prm, self.tr, SQ)
        u = np.random.default_rng([101, 21]).random(2 * 2000).reshape(2000, 2)
        np.testing.assert_array_equal(m.h_conv, u[:, 0] < prm.phi_conv)
        np.testing.assert_array_equal(m.h_sd, u[:, 1] < prm.sdir)

    # ------------------------------------------------------------------ reproducibility and Tier V identities
    def test_reproducible(self) -> None:
        a = self._run(101, "SC_CENTRAL", SQ)
        b = self._run(101, "SC_CENTRAL", SQ, cache=False)  # also V4: a re-execution equals the stored run
        self.assertEqual(json.dumps(a, sort_keys=True, default=str), json.dumps(b, sort_keys=True, default=str))

    def test_tier_v_identities(self) -> None:
        def dump(d: dict, excl: set[str] = frozenset()) -> str:
            return json.dumps({k: v for k, v in d.items() if k not in excl}, sort_keys=True, default=str)

        cen = self._run(101, "SC_CENTRAL", SQ)
        self.assertEqual(dump(self._run(101, "SC_IDX_SUSPEND", SQ, cache=False)), dump(cen))  # V1
        self.assertEqual(dump(self._run(101, "SC_PAD30", SQ, cache=False), set(PAD_DIAG_KEYS)), dump(cen, set(PAD_DIAG_KEYS)))  # V3
        cut = self._run(101, "SC_MCD_CUT", SQ, cache=False)
        self.assertEqual(dump(self._run(101, "SC_IDX_SUSPEND_CUT", SQ, cache=False)), dump(cut))  # V2

    def test_bootstrap_and_pareto(self) -> None:
        d = np.arange(10, dtype=float)
        self.assertEqual(bootstrap_ci(d), bootstrap_ci(d.copy()))
        m, lo, hi = bootstrap_ci(d)
        self.assertLessEqual(lo, m)
        self.assertLessEqual(m, hi)
        pts = np.array([[1.0, 2.0], [2.0, 1.0], [2.0, 2.0]])
        self.assertEqual(pareto_idx(pts), [0, 1])


if __name__ == "__main__":
    unittest.main()
