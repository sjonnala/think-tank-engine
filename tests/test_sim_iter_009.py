"""Unit and invariant tests for domains/elder_care_raas/pipelines/sim/sim_iter_009.py (iter_009 spec, change list H01..H20)."""

from __future__ import annotations

import json
import math
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from domains.elder_care_raas.pipelines.sim import sim_iter_008 as s8  # noqa: E402
from domains.elder_care_raas.pipelines.sim import sim_iter_009 as s9  # noqa: E402

TAU_H1 = 0.00992907  # tau*(M04), iter_008
TAU_M06 = 0.0128162  # tau*(M06)
TAU_M15 = 0.0137184  # tau*(M15)
RESULTS = REPO_ROOT / "domains" / "elder_care_raas" / "runs" / "iter_009" / "03_sim_results.json"


def dump(d: dict, excl: set[str] | frozenset[str] = frozenset()) -> str:
    return json.dumps({k: v for k, v in d.items() if k not in excl}, sort_keys=True, default=str)


class TestSimIter009(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tr = s9.load_tract_data()
        cls.lhs = s9.build_lhs_table()
        cls._c: dict[tuple, tuple] = {}

    def _run(self, mod, seed: int, sc: str, combo: tuple):
        key = (mod.__name__, seed, sc, combo)
        if key in self._c:
            return self._c[key]
        m = mod.ElderCareModel(mod.get_params(seed, sc, self.lhs), self.tr, combo)
        m.run_burn_in()
        m2 = m.snapshot()
        m2.set_combo(combo)
        m2.run_to_end()
        s = mod.summarize(m2)
        self._c[key] = (s, m2)
        return s, m2

    # ---------------------------------------------------------------- [H01, H15] sets, levers and the run bound
    def test_sets_and_run_bound(self) -> None:
        self.assertEqual(len(s9.R9), 29)
        self.assertNotIn(s9.M03, s9.R9)
        self.assertNotIn(s9.M10, s9.R9)
        self.assertEqual(s9.cfg_id(s9.M03), "F30_I1_cf2_sc1_k1")
        self.assertEqual(s9.cfg_id(s9.M10), "F30_I0_cf2_sc1_k1")
        self.assertEqual([s9.M_IDS9[c] for c in s9.RV9], [f"M{i}" for i in range(24, 32)])
        self.assertEqual(s9.RUN_BOUND, 10989)
        self.assertEqual(s9.FULL_PLAN.max_eval, 1)
        self.assertEqual(len(s9.CLAIM_NAMES), 49)
        self.assertEqual(s9.LEVER_KEYS[12:], ["rate_gap_credit_maintenance_of_effort", "rate_gap_contingency_surcharge_pct"])
        self.assertEqual(len(s9.ACT9), 12)
        self.assertNotIn(s9.STRESS40, s9.ACT9)
        # every R8 member other than M03/M10 keeps its iter_008 id and lever vector (indices 0-12)
        for c in s9.R9[:21]:
            self.assertIn(c[:13], s8.R8)
            self.assertEqual(s9.M_IDS9[c], s8.M_IDS8[s8.R8.index(c[:13])])

    def test_menu_scenarios(self) -> None:
        """[H02] each menu option sets only M_rcut (onset 36) and the suspension onset."""
        for (cut, onset), sc in s9.MENU.items():
            p = s9.get_params(101, sc, self.lhs)
            self.assertEqual(p.mcd_cut_mult, cut)
            self.assertEqual(p.mcd_cut_onset, 36 if cut < 1.0 else -1)
            self.assertEqual(p.idx_suspend_onset, onset)
        p40 = s9.get_params(101, s9.STRESS40, self.lhs)
        self.assertEqual((p40.mcd_cut_mult, p40.idx_suspend_onset), (0.6, 36))
        for sc in s8.ALL_SCENARIOS:  # iter_008 scenarios keep their parameters
            self.assertEqual(asdict(s9.get_params(101, sc, self.lhs)), asdict(s8.get_params(101, sc, self.lhs)), sc)

    # ---------------------------------------------------------------- [CODE iter_008 regression]
    def test_moe0_s0_bitwise_iter008(self) -> None:
        """moe = 0, s = 0 runs reproduce sim_iter_008 bitwise in every metric iter_008 defined (rg = 0 and rg = 1)."""
        cases = (("SC_CENTRAL", s9.with_tau(s9.H1, TAU_H1)), ("SC_PANDEMIC", s9.SQ),
                 ("SC_IDX_SUSPEND_CUT", s9.with_rg(s9.with_tau(s9.R6[5], TAU_M06), 1.0)),
                 ("SC_MCD_CUT20", s9.with_rg(s9.with_tau(s9.H2, TAU_M15), 1.0)))
        for sc, combo in cases:
            a, _ = self._run(s9, 101, sc, combo)
            b, _ = self._run(s8, 101, sc, combo[:13])
            common = set(a) & set(b)
            self.assertEqual(dump({k: a[k] for k in common}), dump({k: b[k] for k in common}), sc)
            self.assertEqual(a["code_fail"], {})
            self.assertEqual(a["revS_sum"], 0.0)
            self.assertEqual(a["rf_end"], 0.0)

    def test_funded_member_outside_episode_equals_twin(self) -> None:
        """RG-REUSE9 (V10): an RV9 member (moe 1, s > 0) in SC_CENTRAL equals its rg = 0 twin except lever labels."""
        x = s9.with_tau(s9.R6[5], TAU_M06)
        a, _ = self._run(s9, 101, "SC_CENTRAL", x)
        z, _ = self._run(s9, 101, "SC_CENTRAL", s9.with_rg(x, 1.0, 1.0, 0.004))
        lab = {"combo", "rg_key", "moe_key", "s_key"}
        self.assertEqual(dump(a, lab), dump(z, lab))
        self.assertEqual(z["e_m"], 0)

    # ---------------------------------------------------------------- [H04] MoE
    def test_moe_rule_halves_the_cut_backfill(self) -> None:
        """I_idx = 0: gp^M = min(gp, 0.50*cut) and the credit's cut part is <= 0.50*cut (TR_mech <= 0.50)."""
        x = s9.with_tau(s9.H2, TAU_M15)
        g, mg = self._run(s9, 101, "SC_MCD_CUT", s9.with_rg(x, 1.0, 0.0, 0.0))
        m_, mm = self._run(s9, 101, "SC_MCD_CUT", s9.with_rg(x, 1.0, 1.0, 0.0))
        self.assertEqual(m_["code_fail"], {})
        p = mm.prm
        for t in range(36, s9.STEPS):
            rbu = 45.24 * (1.0 + p.d_r) ** (t // 12)
            self.assertAlmostEqual(mm.m["gp_path"][t], min(mm.m["gpraw_path"][t], 0.5 * 0.1 * rbu), delta=1e-9)
        self.assertGreater(m_["moe_withheld_phm"], 0.0)
        self.assertLessEqual(m_["gcut_paid"], 0.5 * m_["cut_sum"] + 1e-6)
        self.assertLess(m_["rg_phm"], g["rg_phm"])

    def test_moe_restores_payer_cost_of_cutting(self) -> None:
        """MoE payer response (CLAIM-50 mechanism): with the full credit a 30% cut costs the payer no more access than with the
        MoE credit; with MoE the access the payer loses by cutting (b) rises, so its best response at a positive lambda' moves
        to a shallower cut or the cut becomes dearer (a + lambda'*b higher)."""
        x = s9.with_tau(s9.H2, TAU_M15)
        b_by = {}
        for moe in (0.0, 1.0):
            xc = s9.with_rg(x, 1.0, moe, 0.0)
            c, _ = self._run(s9, 102, "SC_CENTRAL", s9.twin_rg0(xc))
            k, _ = self._run(s9, 102, "SC_MCD_CUT30", xc)
            b_by[moe] = 100.0 * (c["acc36P"] - k["acc36P"])
        self.assertGreaterEqual(b_by[1.0], b_by[0.0])
        # pure BR rule: a backfill that leaves b = 0 makes the deepest cut optimal at every lambda'
        lines = {sc: (-(1.0 - cut) * 50.0, 0.0) for sc, (cut, on) in s9.MENU_SC.items() if on == -1}
        lines.update({sc: (-(1.0 - cut) * 50.0 - 1.0, 0.0) for sc, (cut, on) in s9.MENU_SC.items() if on != -1})
        self.assertEqual(s9.MENU_SC[s9.payer_br(lines, 25.0)][0], 0.7)
        # once the MoE makes each cut point cost access, a high lambda' keeps the payer at the uncut rate
        lines_m = {sc: (a, (1.0 - s9.MENU_SC[sc][0]) * 20.0 + (5.0 if s9.MENU_SC[sc][1] != -1 else 0.0))
                   for sc, (a, _) in lines.items()}
        self.assertEqual(s9.payer_br(lines_m, 25.0), "SC_CENTRAL")
        self.assertEqual(s9.MENU_SC[s9.payer_br(lines_m, 0.0)][0], 0.7)

    # ---------------------------------------------------------------- [H05, H06] surcharge and K3s
    def test_surcharge_ring_fence_and_k3s(self) -> None:
        x = s9.with_rg(s9.with_tau(s9.H2, TAU_M15), 1.0)
        g, _ = self._run(s9, 101, "SC_MCD_CUT20", x)
        f, _ = self._run(s9, 101, "SC_MCD_CUT20", s9.with_s(x, 0.005))
        self.assertEqual(f["code_fail"], {})
        self.assertGreater(f["revS_sum"], 0.0)
        self.assertGreater(f["FA"], g["FA"])
        self.assertAlmostEqual(f["FA"], f["rev_sum"] / f["fund_out"], delta=1e-12)
        self.assertGreaterEqual(f["rf_end"], 0.0)
        # K3s: the minimum over the executed ACT9 scenarios of the p25 FA must reach 1.0; +inf passes; no scenario fails
        self.assertEqual(s9.k3s_rule({"SC_MCD_CUT": 1.2, "SC_MCD_CUT20": 0.99}), (False, 0.99, "SC_MCD_CUT20"))
        self.assertTrue(s9.k3s_rule({"SC_MCD_CUT": 1.0, "SC_MCD_CUT20": math.inf})[0])
        self.assertFalse(s9.k3s_rule({})[0])
        self.assertEqual(s9.p25_fa([0.5, 1.0, 2.0, 3.0, 4.0]), float(np.quantile([0.5, 1.0, 2.0, 3.0, 4.0], 0.25)))
        self.assertTrue(math.isinf(s9.p25_fa([math.inf, math.inf])))
        # the joint cap tau + s <= 0.05 is enforced as lever discipline
        bad, _ = self._run(s9, 101, "SC_MCD_CUT20", s9.with_s(x, 0.05))
        self.assertIn("lever discipline", bad["code_fail"])

    # ---------------------------------------------------------------- [H11, H12] defect fixes
    def test_pair_cache_writers(self) -> None:
        h1 = s9.with_tau(s9.H1, TAU_H1)
        self.assertTrue(s9.writes_pair_cache("A0", "SC_CENTRAL", 101, True, s9.SQ))
        self.assertFalse(s9.writes_pair_cache("A0", "SC_CENTRAL", 101, True, s9.with_tau(s9.H1, 0.0)))  # tau = 0 probe
        self.assertTrue(s9.writes_pair_cache("B", "SC_CENTRAL", 116, True, h1))
        self.assertFalse(s9.writes_pair_cache("B", "SC_CENTRAL", 117, True, h1))
        for tier in ("C", "E", "F", "G", "P", "S", "Q", "K"):
            self.assertFalse(s9.writes_pair_cache(tier, "SC_CENTRAL", 101, True, h1), tier)
        self.assertFalse(s9.writes_pair_cache("B", "SC_CENTRAL", 101, True, h1, vname=True))

    def test_frontier_has_no_sentinel(self) -> None:
        met = {"K3_P_all_seeds": 1.3, "P_tau_star": math.inf, "x": math.nan, "y": 1e9, "z": -1.0}
        self.assertEqual(s9.clean_metrics(met), {"K3_P_all_seeds": 1.3, "z": -1.0})
        if RESULTS.exists():  # the committed iter_009 results carry no 1e9, inf or NaN and every RG1/RV9 row has K3 fields
            res = json.loads(RESULTS.read_text())
            for row in res["pareto_frontier"]:
                for v in list(row["metrics"].values()) + list(row.get("metrics_p90", {}).values()):
                    self.assertTrue(math.isfinite(v) and abs(v) < 1e8, row["policy_id"])
                if row["levers"].get("suspension_rate_gap_credit") == 1.0:
                    self.assertTrue("K3_P_all_seeds" in row["metrics"] or "K3_de_minimis" in row["metrics"], row["policy_id"])


if __name__ == "__main__":
    unittest.main()
