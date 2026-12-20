"""Unit and invariant tests for domains/elder_care_raas/pipelines/sim/sim_iter_005.py (iter_005 spec, change log D22..D42)."""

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

from domains.elder_care_raas.pipelines.sim import sim_iter_004 as s4
from domains.elder_care_raas.pipelines.sim.sim_iter_005 import (
    A1_COMBOS,
    A_RANGES_005,
    BENCH_COMBO,
    CC,
    G_UNIVERSE,
    LABS,
    LEVER_IDX,
    LEVER_KEYS,
    LHS_QUANTITIES_005,
    PAD_DIAG_KEYS,
    RUN_BOUND,
    SEED_BLOCKS,
    SQ,
    STEPS,
    TAU_GRID,
    V0_VS,
    VENDOR_FR_ARMS,
    VS_PLUS,
    ElderCareModel,
    argmax_lower,
    argmax_strict,
    bootstrap_ci,
    build_lhs_table,
    check_prior_sampling,
    conv_threshold,
    d21_prorate,
    d22_components,
    d22_dloss,
    d22_fraud_ev,
    d22_rebate_score,
    draw_hh_traits2,
    get_params,
    lab_of,
    lexkey,
    load_tract_data,
    mk_combo,
    pareto_idx,
    pid_of,
    summarize,
    with_lab,
    with_rm,
)

LAB_B = (35.0, 1.0, 8.0, 0.0)  # (F35, I1, cf8, sco0): the benchmark labour configuration [D39]
V500_L0 = mk_combo(LAB_B, (500.0, 0.0, 2.0, 0.0))  # no verification lag: D22 bust-out regime
V500_L2 = mk_combo(LAB_B, (500.0, 2.0, 1.0, 1.0))  # the iter_004 benchmark voucher block (L2, cap1, SB1)
TAU1 = TAU_GRID[1]


class TestSimIter005(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tr = load_tract_data()
        cls.lhs = build_lhs_table()
        cls._cache: dict[tuple, dict] = {}

    def _model(self, seed: int, sc: str, combo: tuple, res: float = 0.0) -> ElderCareModel:
        m = ElderCareModel(get_params(seed, sc, self.lhs), self.tr, combo)
        m.run_burn_in()
        m.set_combo(combo, res)
        m.run_to_end()
        return m

    def _run(self, seed: int, sc: str, combo: tuple, cache: bool = True) -> dict:
        key = (seed, sc, combo)
        if cache and key in self._cache:
            return self._cache[key]
        s = summarize(self._model(seed, sc, combo))
        if cache:
            self._cache[key] = s
        return s

    # ------------------------------------------------------------------ grid and LHS [D25, D37, D39]
    def test_grid(self) -> None:
        self.assertEqual(len(LABS), 104)
        self.assertEqual(len(CC), 13)
        self.assertEqual(len(VS_PLUS), 11)
        self.assertEqual(len(A1_COMBOS), 104)
        self.assertEqual(len(set(A1_COMBOS)), 104)
        self.assertTrue(all(c[0] == 0.0 and (c[5], c[6], c[7]) == V0_VS[1:] for c in A1_COMBOS))
        self.assertTrue(all(len(c) == 11 and c[1] == 0.0 and c[8] == 0.0 and c[10] == 0.0 for c in A1_COMBOS))
        self.assertIn(SQ, A1_COMBOS)
        self.assertIn(BENCH_COMBO, A1_COMBOS)
        self.assertEqual(BENCH_COMBO, mk_combo(LAB_B, V0_VS))
        # sco = 0 whenever c_f = 0 (13 credit configurations)
        self.assertTrue(all(c[9] == 0.0 for c in A1_COMBOS if c[4] == 0.0))
        self.assertEqual(sum(1 for c in A1_COMBOS if c[4] > 0.0 and c[9] == 1.0), 48)
        # Tier A2 per labour configuration: the 11 V > 0 voucher blocks x 16 seeds = 176 runs
        a2 = [mk_combo(lab_of(SQ), v) for v in VS_PLUS]
        self.assertEqual(len(a2) * 16, 176)
        self.assertTrue(set(a2) <= G_UNIVERSE)
        self.assertEqual(len(G_UNIVERSE), 104 * 12)
        self.assertEqual(RUN_BOUND, 12484)
        self.assertEqual(len(LEVER_KEYS), len(LEVER_IDX))
        self.assertEqual(pid_of(BENCH_COMBO), "V0_tau0_F35_I1_cf8_sc0_L0_cap2_sb0_rm0")
        self.assertEqual(with_lab(BENCH_COMBO, cf=0.0)[9], 0.0)
        self.assertEqual(with_rm(BENCH_COMBO, 6.0)[10], 6.0)
        self.assertLess(lexkey(SQ), lexkey(BENCH_COMBO))
        self.assertEqual(sorted(self.lhs), list(range(101, 165)))

    def test_lhs_append_only(self) -> None:
        old = s4.build_lhs_table()
        self.assertEqual(sorted(old), sorted(self.lhs))
        for seed, row in old.items():
            for k, v in row.items():
                self.assertEqual(self.lhs[seed][k], v, (seed, k))
        sub = build_lhs_table(True, True, False)
        for seed, row in sub.items():
            for k, v in row.items():
                self.assertEqual(self.lhs[seed][k], v, (seed, k))
        for seed in self.lhs:
            for k in LHS_QUANTITIES_005:
                self.assertIn(k, self.lhs[seed])

    def test_prior_sampling(self) -> None:
        self.assertEqual(check_prior_sampling(), [])
        for seed in self.lhs:
            prm = get_params(seed, "SC_CENTRAL", self.lhs)
            for k, (lo, hi) in A_RANGES_005.items():
                v = getattr(prm, k)
                self.assertTrue(lo <= v <= hi, (seed, k, v))
        # one draw per 1/16 stratum within each 16-seed block [D37]
        for block in SEED_BLOCKS:
            for k, (lo, hi) in A_RANGES_005.items():
                vals = np.array([getattr(get_params(s, "SC_CENTRAL", self.lhs), k) for s in block])
                u = np.sort((vals - lo) / (hi - lo))
                self.assertTrue(np.all(np.floor(u * 16) == np.arange(16)), (block[0], k))
        # scenario parameters [D26, D27, D31, D32, D34]
        self.assertEqual(get_params(101, "SC_MCD_CUT20", self.lhs).mcd_cut_mult, 0.8)
        self.assertEqual(get_params(101, "SC_MCD_CUT", self.lhs).mcd_cut_mult, 0.9)
        self.assertEqual(get_params(101, "SC_CENTRAL", self.lhs).mcd_cut_mult, 1.0)
        self.assertEqual(get_params(101, "SC_AUTH_CUT", self.lhs).auth_cut_onset, 60)
        self.assertTrue(get_params(101, "SC_PLANNING", self.lhs).planning)
        self.assertTrue(get_params(101, "SC_BILL_INFLATE", self.lhs).bill_inflate)
        self.assertTrue(get_params(101, "SC_COLLUSION", self.lhs).collusion)
        cen = get_params(101, "SC_CENTRAL", self.lhs)
        self.assertFalse(cen.planning or cen.bill_inflate or cen.collusion)
        self.assertLess(cen.auth_cut_onset, 0)

    def test_traits2_stream_and_conversion(self) -> None:
        prm = get_params(101, "SC_CENTRAL", self.lhs)
        m = ElderCareModel(prm, self.tr, SQ)
        u = np.random.default_rng([101, 22]).random(2 * 2000).reshape(2000, 2)
        np.testing.assert_array_equal(m.h_uacc, u[:, 0])
        np.testing.assert_array_equal(m.h_ugift2, u[:, 1])
        a, b = draw_hh_traits2(np.random.default_rng([101, 22]), 2000)
        np.testing.assert_array_equal(a, u[:, 0])
        np.testing.assert_array_equal(b, u[:, 1])
        u21 = np.random.default_rng([101, 21]).random(2 * 2000).reshape(2000, 2)
        np.testing.assert_array_equal(m.h_uconv, u21[:, 0])  # raw u_conv kept; threshold re-evaluated monthly [D33]
        np.testing.assert_array_equal(m.h_sd, u21[:, 1] < prm.sdir)
        th = conv_threshold(prm, np.array([22.63, 30.0, 1e6]))
        self.assertAlmostEqual(float(th[0]), min(0.95, prm.phi_conv), places=12)
        self.assertEqual(float(th[2]), 0.95 if prm.e_conv > 0 else min(0.95, prm.phi_conv))

    # ------------------------------------------------------------------ D22 rule (unit)
    def test_d22_unit(self) -> None:
        x = {"t": 24.0, "nF": 0.0, "nE": 0.0, "nL": 0.0, "cbar": 100.0, "vleg": 0.0, "VPcum": 0.0, "PiCum": -1.0,
             "q_ver": 0.7, "q_reb": 0.4, "kc": 0.2, "L": 0.0, "PT0": 1.0, "b_up": 0.1, "NE": 0.0}
        self.assertEqual(d22_fraud_ev(x), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(argmax_strict([0.0, 0.0, 0.0, 0.0]), 0)
        self.assertEqual(argmax_strict([0.0, 1e-10, 0.0, 0.0]), 0)  # strict 1e-9 rule [E2]
        self.assertEqual(argmax_strict([0.0, 2e-9, 2e-9, 0.0]), 1)
        # Dloss uses the expected legitimate claims max(nL, PT0*b_up*NE) [D22]
        x.update({"NE": 1000.0, "nE": 200.0, "nF": 4.0})
        self.assertAlmostEqual(d22_dloss(x), 36.0 * 100.0 * 100.0, places=9)
        comps = d22_components(x)
        a = VENDOR_FR_ARMS[3]
        nm, ng = a * 4.0, math.floor(a * 200.0)
        pa = 1.0 - 0.9 ** (nm + ng)
        s = [1.0, 1.0 - pa, (1.0 - pa) ** 2, (1.0 - pa) ** 3]
        self.assertAlmostEqual(comps[3]["pdet"], 1.0 - s[3], places=12)
        self.assertAlmostEqual(comps[3]["gain"], (nm + ng) * 100.0 * (s[0] + s[1] + s[2]), places=6)
        self.assertEqual(comps[3]["claw"], 0.0)  # PiCum < 0
        self.assertAlmostEqual(comps[3]["ev"], comps[3]["gain"] - comps[3]["pdet"] * d22_dloss(x), places=6)
        # L = 1: verification of the new ghosts in the first month cuts survival after month 1
        x1 = dict(x, L=1.0)
        c1 = d22_components(x1)
        pv = 1.0 - 0.3 ** ng
        s1 = [1.0, (1.0 - pa) * (1.0 - pv)]
        s1 += [s1[1] * (1.0 - pa), s1[1] * (1.0 - pa) ** 2]
        self.assertAlmostEqual(c1[3]["pdet"], 1.0 - s1[3], places=12)
        self.assertAlmostEqual(c1[3]["gain"], nm * 100.0 * sum(s1[:3]) + ng * 100.0 * (1.0 * s1[1] + s1[1] + s1[2]), places=6)
        sr = d22_rebate_score(x, np.zeros(3))
        self.assertEqual(sr[0], 0.0)
        self.assertEqual(argmax_lower(sr), 0)
        # InflCB enters B' [D32]
        self.assertEqual(d21_prorate(100.0, 10.0, 5.0, 1000.0, True, inflcb=20.0), (135.0, 0.135))

    # ------------------------------------------------------------------ D22 rule recomputed from logged inputs (run)
    def test_d22_recomputed_from_log(self) -> None:
        n_checked = 0
        for seed in (102, 103):
            m = self._model(seed, "SC_CENTRAL", V500_L0)
            self.assertEqual(dict(m.code_fail), {})
            for ent in m.vendor.ev_log:
                x = dict(ent["x"])
                comps = d22_components(x)
                self.assertEqual(ent["ev"], [c["ev"] for c in comps])
                self.assertEqual(ent["gain"], [c["gain"] for c in comps])
                self.assertEqual(ent["pdet"], [c["pdet"] for c in comps])
                self.assertEqual(ent["claw"], [c["claw"] for c in comps])
                self.assertEqual(ent["dloss"], d22_dloss(x))
                self.assertEqual(ent["fr"], argmax_strict(d22_fraud_ev(x)))
                self.assertEqual(ent["rb"], argmax_lower(d22_rebate_score(x, np.array(ent["rb_q"]))))
                self.assertEqual(x["b_up"], m.prm.b_up)
                self.assertGreaterEqual(ent["t"], 24)
                n_checked += 1
        self.assertGreater(n_checked, 0)

    # ------------------------------------------------------------------ D23 launch reserve and fill phase
    def _step_run(self, combo: tuple, res: float, seed: int = 102) -> tuple[ElderCareModel, list[tuple]]:
        m = ElderCareModel(get_params(seed, "SC_CENTRAL", self.lhs), self.tr, combo)
        m.run_burn_in()
        m.set_combo(combo, res)
        rows = []
        while m.t < STEPS:
            t = m.t
            before = (float(m.m["credit"]), float(m.m["vp_total"]), float(m.m["ph"]), float(m.fund))
            m.step()
            after = (float(m.m["credit"]), float(m.m["vp_total"]), float(m.m["ph"]))
            rows.append((t, m.planner.levers(t), before, after))
        return m, rows

    def test_d23_fill_phase(self) -> None:
        c = mk_combo(LAB_B, (500.0, 0.0, 2.0, 0.0), tau=TAU1, rm=6.0)
        m, rows = self._step_run(c, res=1e12)
        self.assertEqual(dict(m.code_fail), {})
        self.assertEqual(m.planner.t_launch, 60)  # Res never reached: calendar cap [D23]
        for t, lev, before, after in rows:
            if t < 60:
                self.assertEqual(lev, (SQ[0], TAU1) + SQ[2:], t)  # levers at SQ, tau collected
                self.assertEqual(after, before[:3], t)  # no credit, voucher payment or phantom hours before launch
            else:
                self.assertEqual(lev, c, t)
        s = summarize(m)
        self.assertEqual((s["t_launch"], s["FT"]), (60, 36))
        self.assertTrue(all(e["t"] >= 60 for e in m.vendor.ev_log))
        self.assertTrue(s["d22_first"] is None or s["d22_first"]["t"] >= 60)
        # Res reached at the first month with a positive start-of-month balance: Fund_24 = 0 < Res, Fund_25 = Rev_24 > 0
        m2, rows2 = self._step_run(c, res=1.0)
        self.assertEqual(dict(m2.code_fail), {})
        self.assertEqual(m2.planner.t_launch, 25)
        self.assertEqual(rows2[0][1], (SQ[0], TAU1) + SQ[2:])
        self.assertGreaterEqual(rows2[1][2][3], 1.0)
        # Rm = 0: T_launch = 24 and the committed levers apply from t = 24
        m3, rows3 = self._step_run(with_rm(c, 0.0), res=0.0)
        self.assertEqual(m3.planner.t_launch, 24)
        self.assertEqual(rows3[0][1], with_rm(c, 0.0))

    # ------------------------------------------------------------------ D24 credit scope and D32 billing inflation
    def test_d32_bill_inflate_and_clawback(self) -> None:
        s = self._run(101, "SC_BILL_INFLATE", BENCH_COMBO)
        self.assertEqual(s["code_fail"], {})
        self.assertGreaterEqual(s["infl_det"], 1)
        self.assertLessEqual(s["infl_det"], 10)
        self.assertEqual(len(s["infl_det_months"]), s["infl_det"])
        self.assertTrue(all(27 <= mm <= 141 and mm % 3 == 0 for mm in s["infl_det_months"]))
        self.assertGreater(s["ph_phm"], 0.0)
        self.assertGreater(s["inflcb_phm"], 0.0)
        self.assertLessEqual(s["inflcb_phm"], 2.0 * s["ic_phm"] + 1e-9)  # 2x clawback of inflated credit before detection
        self.assertEqual(s["bi_share"][2], 1.0)  # forced arm 0.10 while active
        self.assertEqual((s["n_draw23"], s["n_draw24"]), (480, 390))
        self.assertLess(s["a_identity_max"], 1e-6)

    def test_d24_scope(self) -> None:
        # sco = 1: private agency hours carry no credit, so nothing can be inflated or clawed back [D24, D32]
        s1 = self._run(101, "SC_BILL_INFLATE", with_lab(BENCH_COMBO, sco=1.0))
        self.assertEqual(s1["code_fail"], {})
        self.assertEqual((s1["ph_phm"], s1["ic_phm"], s1["inflcb_phm"], s1["infl_det"]), (0.0, 0.0, 0.0, 0))
        # c_f = 0: no credit at all
        s0 = self._run(101, "SC_BILL_INFLATE", with_lab(BENCH_COMBO, cf=0.0))
        self.assertEqual((s0["ph_phm"], s0["infl_det"]), (0.0, 0))

    def test_collusion_draws(self) -> None:
        s = self._run(101, "SC_COLLUSION", BENCH_COMBO)
        self.assertEqual(s["code_fail"], {})
        self.assertEqual((s["n_draw23"], s["n_draw24"]), (240, 390))

    # ------------------------------------------------------------------ D26-D28 cut scenarios and the K1 metric
    def test_d27_d28_auth_cut(self) -> None:
        cen = self._run(101, "SC_CENTRAL", SQ)
        cut = self._run(101, "SC_AUTH_CUT", SQ)
        self.assertEqual(cut["code_fail"], {})
        self.assertAlmostEqual(cen["auth_drift"], 1.0, places=12)
        self.assertTrue(0.85 <= cut["auth_drift"] < 1.0)
        self.assertLessEqual(cut["access"], cen["access"] + 0.005)  # the cut cannot raise the K1 metric [D28]
        self.assertGreater(cut["s59_mm"], 0)
        # S59 is fixed at t = 59 (before the onset); its alive member-months differ through mortality only
        self.assertLess(abs(cut["s59_mm"] / cen["s59_mm"] - 1.0), 0.10)
        self.assertLess(cut["s59_auth"], cen["s59_auth"])  # authorized hours per alive member-month fall with the cut
        mc = self._run(101, "SC_MCD_CUT20", SQ)
        self.assertEqual(mc["code_fail"], {})

    def test_planning_sq_bitwise(self) -> None:
        cen = self._run(101, "SC_CENTRAL", SQ)
        pl = self._run(101, "SC_PLANNING", SQ)
        self.assertEqual(json.dumps(pl, sort_keys=True, default=str), json.dumps(cen, sort_keys=True, default=str))
        self.assertEqual((pl["planning_g2"], pl["planning_band"]), (0, 0))

    # ------------------------------------------------------------------ per-run invariants
    def _check_run(self, s: dict) -> None:
        self.assertEqual(s["code_fail"], {})
        self.assertEqual(s["cb_ok"], 1)
        self.assertLess(s["a_identity_max"], 1e-6)
        self.assertGreaterEqual(s["a_min"], -1e-9)
        self.assertEqual(s["chat_neg"], 0)
        for k in ("O1", "O1_alive", "O3"):
            self.assertTrue(0.0 <= s[k] <= 1.0, k)
        self.assertGreater(s["O4"], 0.0)
        self.assertEqual(s["pr_min"], 1.0)
        self.assertEqual((s["t_launch"], s["FT"]), (24, 0))
        self.assertEqual((s["n_draw23"], s["n_draw24"]), (480, 390))
        self.assertGreaterEqual(s["ext_na_phm"], 0.0)
        self.assertGreaterEqual(s["extpub_phm"], s["ext_na_phm"] * 0.0)
        self.assertTrue(0.0 <= s["access"] <= 1.0)
        if not math.isnan(s["cf_min"]):
            self.assertGreaterEqual(s["cf_min"], 0.0)
        self.assertEqual(len(s["acc_z_req"]), 10)
        self.assertTrue(all(a <= r for a, r in zip(s["acc_z_acc"], s["acc_z_req"])))

    def test_sq_run_invariants(self) -> None:
        s = self._run(101, "SC_CENTRAL", SQ)
        self._check_run(s)
        self.assertIn("calibrated", s["calib"])
        self.assertEqual((s["ph_phm"], s["ic_phm"], s["infl_det"]), (0.0, 0.0, 0))
        self.assertIsNone(s["d22_first"])

    def test_v500_run_invariants(self) -> None:
        s = self._run(102, "SC_CENTRAL", V500_L2)
        self._check_run(s)
        self.assertEqual(s["sc_play"][1], 0.0)  # screening forced to 0 under SB = 1 [D13]
        self.assertLessEqual(s["cbc_phm"], s["cb_phm"] + 1e-12)
        self.assertAlmostEqual(s["cb_phm"], s["cbc_phm"] + s["cbu_phm"], places=9)

    def test_no_backstop_prorating(self) -> None:
        c = mk_combo(LAB_B, (500.0, 0.0, 2.0, 0.0), tau=TAU1)
        s = self._run(101, "SC_NO_BACKSTOP", c, cache=False)
        self.assertEqual(s["code_fail"], {})
        self.assertLess(s["a_identity_max"], 1e-6)
        self.assertTrue(0.0 <= s["pr_min"] <= 1.0)
        self.assertEqual(s["g_backstop_phm"], 0.0)

    # ------------------------------------------------------------------ reproducibility and Tier V identities
    def test_reproducible(self) -> None:
        a = self._run(101, "SC_CENTRAL", SQ)
        b = self._run(101, "SC_CENTRAL", SQ, cache=False)
        self.assertEqual(json.dumps(a, sort_keys=True, default=str), json.dumps(b, sort_keys=True, default=str))

    def test_tier_v_identities(self) -> None:
        def dump(d: dict, excl: frozenset[str] = frozenset()) -> str:
            return json.dumps({k: v for k, v in d.items() if k not in excl}, sort_keys=True, default=str)

        cen = self._run(101, "SC_CENTRAL", SQ)
        self.assertEqual(dump(self._run(101, "SC_IDX_SUSPEND", SQ, cache=False)), dump(cen))  # V1
        pad = frozenset(PAD_DIAG_KEYS)
        self.assertEqual(dump(self._run(101, "SC_PAD30", SQ, cache=False), pad), dump(cen, pad))  # V3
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
