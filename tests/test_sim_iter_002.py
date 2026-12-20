"""Unit and invariant tests for domains/elder_care_raas/pipelines/sim/sim_iter_002.py (iter_002 spec)."""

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

from domains.elder_care_raas.pipelines.sim.sim_iter_002 import (  # noqa: E402
    ALL_COMBOS,
    LHS_QUANTITIES,
    SQ,
    ElderCareModel,
    bootstrap_ci,
    build_lhs_table,
    check_prior_sampling,
    get_params,
    load_tract_data,
    run_pooling_for_agency,
    shapley_game,
    haversine_km_matrix,
    summarize,
)


class TestSimIter002(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tr = load_tract_data()
        cls.lhs = build_lhs_table()

    def _run(self, seed: int, sc: str, combo: tuple) -> dict:
        m = ElderCareModel(get_params(seed, sc, self.lhs), self.tr, SQ)
        m.run_burn_in()
        m.set_combo(combo)
        m.run_to_end()
        return summarize(m)

    def test_grid_and_lhs(self) -> None:
        self.assertEqual(len(ALL_COMBOS), 216)
        self.assertEqual(sorted(self.lhs), list(range(101, 165)))
        for b in range(4):
            block = list(range(101 + 16 * b, 117 + 16 * b))
            for q in LHS_QUANTITIES:
                strata = sorted(int(self.lhs[s][q] * 16) for s in block)
                self.assertEqual(strata, list(range(16)), q)
            self.assertEqual(sorted(int(self.lhs[s]["d_mcd"]) for s in block), [1] * 5 + [2] * 6 + [3] * 5)

    def test_prior_sampling(self) -> None:
        self.assertEqual(check_prior_sampling(), [])
        for s in range(101, 165):
            p = get_params(s, "SC_CENTRAL", self.lhs)
            self.assertTrue(63333.33 <= p.C_care <= 172500)
            self.assertTrue(50 <= p.p_R0 <= 1000)
            self.assertTrue(0.2187 <= p.s_tgt <= 0.40)
            self.assertTrue(0.40 <= get_params(s, "SC_GRAY_HIGH", self.lhs).s_tgt <= 0.60)

    def test_double_run_determinism_and_code_invariants(self) -> None:
        combo = (500.0, 0.05, 35.0, 1.0, 8.0)
        a = self._run(103, "SC_CENTRAL", combo)
        b = self._run(103, "SC_CENTRAL", combo)
        self.assertEqual(json.dumps(a, sort_keys=True, default=str), json.dumps(b, sort_keys=True, default=str))
        self.assertEqual(a["code_fail"], {})

    def test_sq_burn_in_identical_and_fa_inf_without_outlay(self) -> None:
        s = self._run(104, "SC_CENTRAL", SQ)
        self.assertTrue(math.isinf(s["FA"]))
        self.assertEqual(s["fa_no_outlay"], 1)
        self.assertEqual(s["code_fail"], {})

    def test_scenario_shocks(self) -> None:
        s = self._run(105, "SC_GRAY_SHOCK", SQ)
        self.assertGreater(s["gray_removed"], 0)
        self.assertEqual(s["code_fail"], {})
        a = self._run(105, "SC_ASSET", SQ)
        self.assertEqual(a["asset_applied"], 1)

    def test_hard_constants_in_rates(self) -> None:
        m = ElderCareModel(get_params(101, "SC_MCD_CUT", self.lhs), self.tr, SQ)
        d = m.prm.d_r
        self.assertAlmostEqual(m.r_base(0), 45.24, places=12)
        self.assertAlmostEqual(m.r_base(40), 45.24 * (1 + d) ** 3 * 0.9, places=9)
        self.assertAlmostEqual(m.r_ipb(40), 39.64 * (1 + d) ** 3, places=9)

    def test_pooling_core_stable(self) -> None:
        rng = np.random.default_rng(0)
        p = get_params(101, "SC_CENTRAL", self.lhs)
        n = 12
        lat = 47.6 + rng.normal(0, 0.005, n)
        lon = -122.3 + rng.normal(0, 0.005, n)
        nv = rng.integers(4, 31, n).astype(float)
        ll = rng.uniform(1.0, 3.0, n)
        ids = np.arange(n)
        res = run_pooling_for_agency(ids, ids, lat, lon, nv, ll, np.full(n, 4000.0), np.full(n, 10.0),
                                     np.zeros(n), np.zeros(n), 50.0, p, np.random.default_rng(1))
        self.assertEqual(res["code_fail"], [])
        for co in res["coalitions"]:
            hh = np.asarray(co["hh"])
            d = haversine_km_matrix(lat[hh], lon[hh], lat[hh], lon[hh])
            g = shapley_game(lat[hh], lon[hh], hh, nv[hh], ll[hh], 50.0, p.m_min, p.v_km, d)
            m = len(hh)
            # individual rationality and core: no sub-coalition saves more than its members' Shapley shares
            self.assertTrue(np.all(np.asarray(co["phi"]) <= np.asarray(co["solo"]) + 1e-6))
            for tm in range(1, 1 << m):
                ps = sum(g["phi"][b] for b in range(m) if (tm >> b) & 1)
                self.assertGreaterEqual(ps + 1e-6, g["v"][tm])
            self.assertAlmostEqual(float(np.sum(g["phi"])), float(g["v_full"]), places=6)

    def test_bootstrap(self) -> None:
        med, lo, hi = bootstrap_ci(np.arange(10.0))
        self.assertTrue(lo <= med <= hi)


if __name__ == "__main__":
    unittest.main()
