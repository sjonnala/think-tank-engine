"""Unit and invariant tests for domains/elder_care_raas/pipelines/sim/sim_iter_008.py (iter_008 spec, change list G01..G20)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from domains.elder_care_raas.pipelines.sim import sim_iter_007 as s7  # noqa: E402
from domains.elder_care_raas.pipelines.sim import sim_iter_008 as s8  # noqa: E402

TAU_T = 0.00992907  # W(M04) = iter_007 tau*(M04)
# metrics whose definition changed in iter_008 (D.3, D.4); every other iter_007 metric must be bitwise equal for rg = 0
CHANGED = {"O2", "O4", "O2_pub", "O2_shadow", "O2_noext"}


def dump(d: dict, excl: set[str] | frozenset[str] = frozenset()) -> str:
    return json.dumps({k: v for k, v in d.items() if k not in excl}, sort_keys=True, default=str)


class TestSimIter008(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tr = s8.load_tract_data()
        cls.lhs = s8.build_lhs_table()
        cls._c: dict[tuple, tuple] = {}

    def _run(self, mod, seed: int, sc: str, combo: tuple, pair=None, wc: bool = False):
        key = (mod.__name__, seed, sc, combo, pair is not None, wc)
        if key in self._c:
            return self._c[key]
        m = mod.ElderCareModel(mod.get_params(seed, sc, self.lhs), self.tr, combo)
        m.run_burn_in()
        m2 = m.snapshot()
        m2.set_combo(combo)
        m2.run_to_end()
        s = mod.summarize(m2, pair=pair, write_cache=wc) if mod is s8 else mod.summarize(m2)
        self._c[key] = (s, m2)
        return s, m2

    # ---------------------------------------------------------------- constants and sets
    def test_sets_and_run_bound(self) -> None:
        self.assertEqual(len(s8.R8), 23)
        self.assertEqual(s8.R8[:16], [c + (0.0,) for c in s7.R7])
        self.assertEqual([s8.twin_rg0(c) for c in s8.RG1], [s8.R6[i] for i in (0, 3, 4, 5, 6, 7, 14)])
        self.assertEqual(len(s8.C12), 12)
        self.assertEqual(s8.RUN_BOUND, 9049)
        self.assertEqual(s8.n_runs_formula(16, 64, 15, 16, 1, 15, 8, 13, 14, 2, 1, 8, 1, 7, 5, 9), 8153)
        self.assertEqual(s8.FULL_PLAN.max_eval, 2)
        self.assertEqual(s8.LEVER_KEYS[11], "suspension_rate_gap_credit")
        self.assertEqual(len(s8.CLAIM_NAMES), 47)
        self.assertTrue(s8.cfg_id(s8.H1g).endswith("_rg1"))

    # ---------------------------------------------------------------- [CODE iter_007 regression] / [CODE rate gap]
    def test_rg0_bitwise_iter007(self) -> None:
        """rg = 0 runs reproduce sim_iter_007 bitwise in every metric not defined in D.3-D.4; O2_007/O4_007 = iter_007 O2/O4."""
        for sc, combo in (("SC_CENTRAL", s8.with_tau(s8.H1, TAU_T)), ("SC_MCD_CUT", s8.with_tau(s8.H1, TAU_T)),
                          ("SC_PANDEMIC", s8.SQ)):
            a, _ = self._run(s8, 101, sc, combo)
            b, _ = self._run(s7, 101, sc, combo[:12])
            common = set(a) & set(b)
            self.assertEqual(dump({k: a[k] for k in common}, CHANGED), dump({k: b[k] for k in common}, CHANGED), sc)
            self.assertEqual(a["O2_007"], b["O2"])
            self.assertEqual(a["O4_007"], b["O4"])
            self.assertEqual(a["O2_pub007"], b["O2_pub"])
            self.assertEqual(a["code_fail"], {})

    def test_rg1_inactive_equals_twin(self) -> None:
        """V7: an RG1 member outside ACT equals its twin bitwise except lever labels."""
        x = s8.with_tau(s8.H1, TAU_T)
        a, _ = self._run(s8, 101, "SC_CENTRAL", x)
        g, _ = self._run(s8, 101, "SC_CENTRAL", s8.with_rg(x, 1.0))
        self.assertEqual(dump(a, {"combo", "rg_key"}), dump(g, {"combo", "rg_key"}))
        self.assertEqual(g["rg_phm"], 0.0)

    def test_rate_gap_rule(self) -> None:
        """D.5: gp_t = act*min(max(0, r_ref - r_mcd), 0.30*rbu); r_mcd + gp <= r_ref; fund identity; I_idx = 0 covers the cut."""
        x = s8.with_rg(s8.with_tau(s8.H2, 0.0137184), 1.0)
        g, m = self._run(s8, 101, "SC_MCD_CUT", x)
        self.assertEqual(g["code_fail"], {})
        p = m.prm
        for t in range(s8.STEPS):
            rbu = 45.24 * (1.0 + p.d_r) ** (t // 12)
            act = t >= 36  # SC_MCD_CUT: M_rcut 0.9 from t = 36; T_launch = 24
            want = min(max(0.0, m.r_ref_hist[t] - m.r_mcd_hist[t]), 0.30 * rbu) if act else 0.0
            self.assertAlmostEqual(m.m["gp_path"][t], want, delta=1e-9)
            self.assertLessEqual(m.r_mcd_hist[t] + m.m["gp_path"][t], m.r_ref_hist[t] + 1e-9)
            if act:  # I_idx = 0: the gap is the cut, rbu*(1 - 0.9)
                self.assertAlmostEqual(m.m["gp_path"][t], 0.1 * rbu, delta=1e-9)
        self.assertGreater(g["rg_phm"], 0.0)
        b, _ = self._run(s8, 101, "SC_MCD_CUT", s8.twin_rg0(x))
        self.assertGreaterEqual(g["access"], b["access"])

    # ---------------------------------------------------------------- objective [G01-G03]
    def test_objective_components(self) -> None:
        a, m = self._run(s8, 102, "SC_CENTRAL", s8.with_tau(s8.H1, TAU_T))
        self.assertAlmostEqual(a["O2"], a["O2_pub"] + a["O2_shadow"] + a["O2_repl"], delta=1e-9 * a["O2"])
        self.assertGreaterEqual(a["O2_repl"], 0.0)
        # B_h equals the SQ run's B_h at the same seed (t < 24 is SQ for every member)
        _, mq = self._run(s8, 102, "SC_CENTRAL", s8.SQ)
        self.assertTrue(np.array_equal(m.pd_B, mq.pd_B))
        xr = s8.pd_xr(m)
        self.assertTrue(np.all(xr >= 0.0))
        rc = float((s8.PR_REPL * xr[1:] * m.pd["alive"][1:]).sum()) / (s8.N_H * s8.N_MONTHS_EVAL)
        self.assertAlmostEqual(a["RC_phm"], rc, delta=1e-9 * max(rc, 1.0))

    def test_paired_post_death(self) -> None:
        """D.4: SQ's SC_PLANNING run equals SC_CENTRAL, so every death is P2 and the paired O2/O4 equal the central run's."""
        c, mc = self._run(s8, 101, "SC_CENTRAL", s8.SQ, wc=True)
        cache = dict(mc.pair_cache)
        with tempfile.TemporaryDirectory() as td:
            fp = s8.pair_path(td, s8.SQ, 101, False)
            np.savez_compressed(fp, **cache)
            pair, pairable = s8.load_pair(td, "SC_PLANNING", s8.SQ, 101, False, True)
        self.assertTrue(pairable)
        a, _ = self._run(s8, 101, "SC_PLANNING", s8.SQ, pair=pair)
        self.assertEqual(a["pd8_idbad"], 0)
        self.assertEqual(a["pd8_months"][0], 0)
        self.assertEqual(a["pd8_months"][2], 0)
        self.assertEqual(a["O2"], c["O2"])
        self.assertEqual(a["O4"], c["O4"])
        # a pairable run of another scenario: identity keys match, P3 is rare
        b, _ = self._run(s8, 101, "SC_PANDEMIC", s8.SQ, pair=pair)
        self.assertEqual(b["pd8_idbad"], 0)
        self.assertIsNotNone(b["dec12"])
        self.assertEqual(b["code_fail"], {})

    def test_J_ratio_normalization(self) -> None:
        """J(SQ) = 1.00 exactly; Jp at (45.24, 23.18) equals J."""
        sw = type("SW", (), {})()
        sw.res = {}
        sw.calib = {}
        for c in (s8.SQ, s8.with_tau(s8.H1, TAU_T)):
            r, _ = self._run(s8, 101, "SC_CENTRAL", c)
            sw.res[("SC_CENTRAL", True, c, 101)] = r
        an = s8.Analysis(sw)
        self.assertEqual(an.J("SC_CENTRAL", s8.SQ, 101), 1.0)
        x = s8.with_tau(s8.H1, TAU_T)
        self.assertAlmostEqual(an.Jp("SC_CENTRAL", x, 101, s8.PU0, s8.PR_REPL), an.J("SC_CENTRAL", x, 101), delta=1e-12)
        # RG-REUSE lookup: an RG1 member outside ACT reads its twin's run
        self.assertIs(an.r("SC_CENTRAL", s8.with_rg(x, 1.0), 101), sw.res[("SC_CENTRAL", True, x, 101)])


if __name__ == "__main__":
    unittest.main()
