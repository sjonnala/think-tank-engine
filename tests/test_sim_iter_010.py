"""Unit and invariant tests for domains/elder_care_raas/pipelines/sim/sim_iter_010.py (iter_010 spec, change list I01..I20)."""

from __future__ import annotations

import json
import math
import re
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from domains.elder_care_raas.pipelines.sim import sim_iter_009 as s9  # noqa: E402
from domains.elder_care_raas.pipelines.sim import sim_iter_010 as s10  # noqa: E402

TAU_T02 = 0.0135063  # iter_009 tau* of F30_I1_cf7_sc1_k1 (T02 anchor, W10)
TAU_T06 = 0.0142  # an F35_I1_cf7 levy in the I08 search range (the accepted tau* is in 03_sim_results.json)
RESULTS = REPO_ROOT / "domains" / "elder_care_raas" / "runs" / "iter_010" / "03_sim_results.json"


def dump(d: dict, excl: set[str] | frozenset[str] = frozenset()) -> str:
    return json.dumps({k: v for k, v in d.items() if k not in excl}, sort_keys=True, default=str)


class TestSimIter010(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tr = s10.load_tract_data()
        cls.lhs = s10.build_lhs_table()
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

    # ---------------------------------------------------------------- [I09, I10, I15] sets, scenarios and the run bound
    def test_sets_and_run_bound(self) -> None:
        self.assertEqual(len(s10.R10), 11)
        self.assertEqual([s10.T_IDS[c] for c in s10.R10], [f"T{i:02d}" for i in range(1, 12)])
        self.assertEqual(s10.cfg_id(s10.T06), "F35_I1_cf7_sc1_k1")
        self.assertEqual(s10.cfg_id(s10.T07), "F35_I1_cf8_sc1_k1")
        self.assertEqual(s10.T02[:13], s9.R6[6][:13])
        self.assertEqual(s10.T03[:13], s9.R6[7][:13])
        self.assertEqual(len(s10.ACT10), 20)
        self.assertEqual(len(s10.MENU10), 18)
        self.assertEqual(len(s10.ALL_SCENARIOS), 43)
        self.assertAlmostEqual(s10.LEVY_CAP, 0.05 / 1.8, places=15)
        self.assertEqual(s10.RUN_CONST, 3379)
        self.assertEqual(s10.RUN_BOUND, 7603)
        self.assertEqual(s10.n_runs_formula10(3, 3, 12), 7603)
        self.assertLessEqual(s10.RUN_BOUND, 12000)
        self.assertEqual(len(s10.CLAIM_NAMES), 49)
        for c in ("CLAIM-44", "CLAIM-45", "CLAIM-46"):
            self.assertIn(c, s10.NA_CLAIMS)

    def test_menu_and_avoidance_scenarios(self) -> None:
        """[I05, I06] each rate option sets only M_rcut (onset 36) and the suspension onset; the I06 scenarios add eps_av 0.9 and
        h_dom 0.002 from t = 36; iter_009 scenarios keep their parameters."""
        for (cut, onset), sc in s10.MENU10.items():
            p = s10.get_params(101, sc, self.lhs)
            self.assertEqual(p.mcd_cut_mult, cut)
            self.assertEqual(p.mcd_cut_onset, 36 if cut < 1.0 else -1)
            self.assertEqual(p.idx_suspend_onset, onset)
        for sc in s10.AVOID_EP_SCS:
            p = s10.get_params(101, sc, self.lhs)
            self.assertEqual((p.eps_av_shock, p.avoid_onset, p.h_dom_shock, p.h_dom_onset), (0.9, 36, 0.002, 36))
            self.assertEqual(p.mcd_cut_mult, 0.7)
        for sc in s9.ALL_SCENARIOS:
            a, b = asdict(s10.get_params(101, sc, self.lhs)), asdict(s9.get_params(101, sc, self.lhs))
            self.assertEqual({k: v for k, v in a.items() if k in b}, b, sc)

    # ---------------------------------------------------------------- [CODE iter_009 regression] anchor parity
    def test_rg0_anchor_parity_with_iter009(self) -> None:
        """rg = 0 runs outside the cut options reproduce sim_iter_009 bitwise in every metric iter_009 defined."""
        cases = (("SC_CENTRAL", s10.with_tau(s10.T02, TAU_T02)), ("SC_PANDEMIC", s10.SQ),
                 ("SC_AUTH_CUT", s10.with_tau(s10.T02, TAU_T02)))
        for sc, combo in cases:
            a, _ = self._run(s10, 101, sc, combo)
            b, _ = self._run(s9, 101, sc, combo)
            common = set(a) & set(b)
            self.assertGreater(len(common), 100)
            self.assertEqual(dump({k: a[k] for k in common}), dump({k: b[k] for k in common}), sc)
            self.assertEqual(a["code_fail"], {})

    # ---------------------------------------------------------------- [I07] deadweight on L_t
    def test_deadweight_on_joint_levy(self) -> None:
        """dw_phm is charged on L_t = tau + s_t: equal to the tau-only charge at s = 0, strictly larger at s > 0 under the
        episode-correlated avoidance."""
        x = s10.with_rg(s10.with_tau(s10.T06, TAU_T06), 1.0, 0.0, 0.0)
        z, _ = self._run(s10, 101, "SC_AVOID_CUT30", s10.with_s(x, 0.0))
        f, _ = self._run(s10, 101, "SC_AVOID_CUT30", s10.with_s(x, 0.01))
        self.assertEqual(z["dw_phm"], z["dw_phm_tau"])
        self.assertGreater(f["dw_phm"], f["dw_phm_tau"])
        self.assertGreater(f["dw_phm"], z["dw_phm"])
        self.assertEqual(f["code_fail"], {})

    # ---------------------------------------------------------------- [I01, I02, I03] TRP protection and index supplement
    def test_payer_transfer_protection(self) -> None:
        """moe = 1: CB_t = 0.50*RG_t (cov = 0 under I01) and TR_pay <= 0.50; moe = 0 leaves the full cut backfill on the fund
        (TR_pay = 1); no index backfill in any cut (TR_idx = 0); the ring-fence pays RG only."""
        x = s10.with_rg(s10.with_tau(s10.T06, TAU_T06), 1.0, 0.0, 0.004)
        f, _ = self._run(s10, 101, "SC_MCD_CUT30", x)
        m, _ = self._run(s10, 101, "SC_MCD_CUT30", s10.with_rg(s10.with_tau(s10.T06, TAU_T06), 1.0, 1.0, 0.004))
        for r in (f, m):
            self.assertEqual(r["code_fail"], {})
            self.assertEqual(r["cov_sum"], 0.0)
            self.assertGreater(r["cut_sum"], 0.0)
            self.assertLessEqual(r["rf_u_sum"], r["rg_sum"] + 1e-6)
        self.assertAlmostEqual(f["TR_pay"], 1.0, delta=1e-9)
        self.assertLessEqual(m["TR_pay"], 0.50 + 1e-9)
        self.assertEqual(f["cbm_sum"], 0.0)
        self.assertAlmostEqual(m["cbm_sum"], 0.5 * m["rg_sum"], delta=1e-9 * max(1.0, m["rg_sum"]))
        # the iter_009 index supplement would have backfilled part of the suspended-and-cut rate; I01 gives none
        i1, _ = self._run(s10, 101, "SC_IDX_SUSPEND_CUT30", s10.with_tau(s10.T06, TAU_T06))
        self.assertEqual(i1["cov_sum"], 0.0)
        self.assertEqual(i1["code_fail"], {})

    def test_joint_levy_cap_is_lever_discipline(self) -> None:
        x = s10.with_rg(s10.with_tau(s10.T06, TAU_T06), 1.0, 0.0, 0.0)
        bad, _ = self._run(s10, 101, "SC_MCD_CUT", s10.with_s(x, s10.LEVY_CAP - TAU_T06 + 0.001))
        self.assertIn("lever discipline", bad["code_fail"])

    # ---------------------------------------------------------------- [I12] K3s and TRP scope, K4 clearance (results file)
    def test_k3s_and_trp_scope(self) -> None:
        scope = [c for c in s10.R10 if c[3] == 1.0 or c[12] == 1.0]
        self.assertEqual(scope, s10.R10[1:])  # every member except SQ (I_idx = 0, rg = 0)
        if not RESULTS.exists():
            self.skipTest("iter_010 results not written yet")
        an = json.loads(RESULTS.read_text())["anomalies"]
        for c in s10.R10:
            cid = s10.cfg_id(c)
            k3 = [a for a in an if a.startswith(f"[K3s {cid}]")]
            tr = [a for a in an if a.startswith(f"[TRP {cid}]")]
            if c in scope:
                self.assertEqual(len(k3), 1, cid)
                self.assertEqual(len(tr), 1, cid)
                self.assertIn(f"20/20 scenarios executed", k3[0])
                self.assertIn(f"20/20 scenarios executed", tr[0])
            else:
                self.assertEqual(k3 + tr, [], cid)

    def test_k4_64_seed_clearance(self) -> None:
        """K4 on seed set B counts all 64 seeds and needs ceil(0.80*64) + 2 = 54; on A it needs ceil(0.80*n) + 2."""
        if not RESULTS.exists():
            self.skipTest("iter_010 results not written yet")
        an = json.loads(RESULTS.read_text())["anomalies"]
        lines = [a for a in an if a.startswith("[K4 COUNT ")]
        self.assertEqual(len(lines), len(s10.R10c))
        for a in lines:
            mA = re.search(r"A: c4/n (\d+)/(\d+) \(share [0-9.]+, need (\d+),.*?\) (PASS|FAIL); B: (\d+)/(\d+) \(.*?need (\d+),", a)
            self.assertIsNotNone(mA, a[:120])
            cA, nA, needA, vA, cB, nB, needB = mA.groups()
            self.assertEqual(int(nB), 64)
            self.assertEqual(int(needB), 54)
            self.assertEqual(int(needA), math.ceil(0.80 * int(nA)) + 2)
            self.assertEqual(vA == "PASS", int(cA) >= int(needA))

    def test_frontier_has_no_sentinel(self) -> None:
        if not RESULTS.exists():
            self.skipTest("iter_010 results not written yet")
        res = json.loads(RESULTS.read_text())
        for row in res["pareto_frontier"]:
            for v in list(row["metrics"].values()) + list(row.get("metrics_p90", {}).values()):
                self.assertTrue(math.isfinite(v) and abs(v) < 1e8, row["policy_id"])


if __name__ == "__main__":
    unittest.main()
