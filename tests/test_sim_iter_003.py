"""Unit and invariant tests for domains/elder_care_raas/pipelines/sim/sim_iter_003.py (iter_003 spec)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from domains.elder_care_raas.pipelines.sim.sim_iter_003 import (  # noqa: E402
    G_COMBOS,
    SQ,
    TAU_GRID,
    ElderCareModel,
    bootstrap_ci,
    build_lhs_table,
    check_prior_sampling,
    get_params,
    load_tract_data,
    pareto_idx,
    summarize,
)

V500 = (500.0, 0.0, 35.0, 1.0, 8.0, 2.0, 1.0, 0.0)
PAD_KEYS = {"pad_share", "pad_det", "pad_excess_gross_phm", "pad_excess_net_phm", "pad_net_sup_share"}


class TestSimIter003(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tr = load_tract_data()
        cls.lhs = build_lhs_table()

    def _run(self, seed: int, sc: str, combo: tuple) -> dict:
        m = ElderCareModel(get_params(seed, sc, self.lhs), self.tr, combo)
        m.run_burn_in()
        m.set_combo(combo)
        m.run_to_end()
        return summarize(m)

    def test_grid(self) -> None:
        self.assertEqual(len(G_COMBOS), 216)
        self.assertEqual(len(set(G_COMBOS)), 216)
        self.assertIn(SQ, G_COMBOS)
        self.assertIn(V500, G_COMBOS)
        self.assertEqual(len(TAU_GRID), 32)
        self.assertEqual(sorted(self.lhs), list(range(101, 165)))

    def test_prior_sampling(self) -> None:
        self.assertEqual(check_prior_sampling(), [])

    def test_sq_run_invariants(self) -> None:
        s = self._run(101, "SC_CENTRAL", SQ)
        self.assertEqual(s["code_fail"], {})
        self.assertTrue(s["calib"]["calibrated"])
        for k in ("O1", "O3"):
            self.assertTrue(0.0 <= s[k] <= 1.0, k)
        self.assertGreater(s["O4"], 0.0)
        self.assertLess(s["a_identity_max"], 1e-6)
        self.assertEqual(s["raas_units_36"] >= 0, True)

    def test_voucher_run_invariants(self) -> None:
        s = self._run(102, "SC_CENTRAL", V500)
        self.assertEqual(s["code_fail"], {})
        self.assertEqual(s["cb_ok"], 1)
        self.assertLess(s["a_identity_max"], 1e-6)

    def test_reproducible_and_reuse_identity(self) -> None:
        a = self._run(103, "SC_CENTRAL", SQ)
        b = self._run(103, "SC_CENTRAL", SQ)
        self.assertEqual(json.dumps(a, sort_keys=True, default=str), json.dumps(b, sort_keys=True, default=str))
        # I_idx = 0 runs in SC_IDX_SUSPEND are reused from SC_CENTRAL (spec section 14)
        c = self._run(103, "SC_IDX_SUSPEND", SQ)
        strip = lambda d: json.dumps({k: v for k, v in d.items() if k not in PAD_KEYS}, sort_keys=True, default=str)  # noqa: E731
        self.assertEqual(strip(a), strip(c))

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
