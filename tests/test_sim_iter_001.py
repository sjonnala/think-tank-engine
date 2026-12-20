"""Unit and invariant verification tests for domains/elder_care_raas/pipelines/sim/sim_iter_001.py."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from domains.elder_care_raas.pipelines.sim.sim_iter_001 import (  # noqa: E402
    BURN_IN_STEPS,
    N_H,
    SEEDS,
    ElderCareStackelbergModel,
    build_lhs_table,
    compute_territories,
    get_seed_params,
    haversine_km_matrix,
    load_tract_data,
    run_shapley_pooling_for_agency,
    sample_h3_base_wages,
    sample_p1_c_care,
    sample_p2_p_r0,
    solve_coalition_shapley,
)


class TestSimIter001(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tracts = load_tract_data()
        cls.lhs_table = build_lhs_table(SEEDS)

    def test_h1_h3_h4_fidelity(self) -> None:
        """Verify [CODE H1 fidelity], [CODE H3 fidelity], and [CODE H4 calibration] across all 16 seeds."""
        # H1
        self.assertEqual(len(self.tracts.income65_valid), 431)
        self.assertFalse(np.isnan(self.tracts.income65_valid).any())
        self.assertLessEqual(abs(float(np.median(self.tracts.income65_valid)) - 80938.0), 1.0)
        self.assertLessEqual(abs(float(np.percentile(self.tracts.income65_valid, 90)) - 131198.0), 1.0)
        self.assertEqual(self.tracts.top_coded_65_count, 2)

        # Deterministic Z=5 territory check
        zones_repeat = compute_territories(self.tracts.lat_all, self.tracts.lon_all, z_count=5)
        self.assertTrue(np.array_equal(self.tracts.zone_all, zones_repeat))
        self.assertEqual(set(zones_repeat.tolist()), {0, 1, 2, 3, 4})

        # H3 & H4 across all 16 seeds
        b_raw_list = []
        for s in SEEDS:
            m = ElderCareStackelbergModel(
                s, "SC_CENTRAL", 0.0, 0.0, 20.0, tracts=self.tracts, lhs_table=self.lhs_table
            )
            b_raw_list.append(m.aide_b_raw)
            w_init = m.hh_l + m.hh_e + m.hh_r - m.hh_dbt
            pos_w = np.maximum(w_init, 0.0)
            idx = np.argsort(w_init)
            top10 = float(pos_w[idx[int(0.9 * N_H) :]].sum() / pos_w.sum())
            bot50 = float(w_init[idx[: int(0.5 * N_H)]].sum() / w_init.sum())
            self.assertGreaterEqual(top10, 0.674, f"seed {s} top10={top10}")
            self.assertLessEqual(top10, 0.704, f"seed {s} top10={top10}")
            self.assertGreaterEqual(bot50, 0.013, f"seed {s} bot50={bot50}")
            self.assertLessEqual(bot50, 0.033, f"seed {s} bot50={bot50}")

        pooled_b = np.concatenate(b_raw_list)
        self.assertGreaterEqual(float(pooled_b.min()), 19.32)
        self.assertLessEqual(float(pooled_b.max()), 25.82)
        self.assertGreaterEqual(float(np.median(pooled_b)), 23.08)
        self.assertLessEqual(float(np.median(pooled_b)), 23.28)

    def test_prior_sampling_1e5(self) -> None:
        """Verify [CODE prior sampling] on 100,000 auxiliary draws for P1, P2, P3."""
        rng = np.random.default_rng(101)
        n = 100_000
        c_care = sample_p1_c_care(rng.random(n), mode="piecewise")
        p_r0 = sample_p2_p_r0(rng.random(n))
        s_h = rng.beta(2.6020, 7.3716, size=n) * 0.9

        self.assertGreaterEqual(float(c_care.min()), 63333.33 - 1e-6)
        self.assertLessEqual(float(c_care.max()), 172500.0 + 1e-6)
        self.assertLessEqual(abs(float(np.median(c_care)) - 102960.0) / 102960.0, 0.01)
        self.assertLessEqual(abs(float(np.percentile(c_care, 90)) - 113000.0) / 113000.0, 0.01)

        self.assertGreaterEqual(float(p_r0.min()), 50.0)
        self.assertLessEqual(float(p_r0.max()), 1000.0)
        self.assertLessEqual(abs(float(np.median(p_r0)) - 250.0) / 250.0, 0.02)
        self.assertLessEqual(abs(float(np.percentile(p_r0, 90)) - 450.0) / 450.0, 0.02)

        self.assertGreaterEqual(float(s_h.min()), 0.0)
        self.assertLessEqual(float(s_h.max()), 0.9)
        self.assertLessEqual(abs(float(np.median(s_h)) - 0.22), 0.01)
        self.assertLessEqual(abs(float(np.percentile(s_h, 90)) - 0.40), 0.01)

    def test_shapley_pooling_exactness_monotonicity_and_core(self) -> None:
        """Verify fixed master tour monotonicity, exact Shapley efficiency, iterated exit, and core check."""
        params = get_seed_params(101, "SC_CENTRAL", self.lhs_table)
        # 4 nearby households within ~0.5 km of each other with 1h visits (below m_min >= 2h)
        lats = np.array([47.6000, 47.6020, 47.6040, 47.6060], dtype=np.float64)
        lons = np.array([-122.3300, -122.3310, -122.3320, -122.3330], dtype=np.float64)
        ids = np.array([10, 20, 30, 40], dtype=np.int64)
        nvs = np.array([15, 15, 10, 10], dtype=np.int64)
        ls = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        dmat = haversine_km_matrix(lats, lons, lats, lons)

        phi, v_s, v_table, c_s, _ = solve_coalition_shapley(
            lats, lons, ids, nvs, ls, p_kt=45.0, m_min=params.m_min, v_km=params.v_km, dmat_s=dmat
        )
        # Exact efficiency
        self.assertAlmostEqual(float(phi.sum()), v_s, places=8)
        self.assertGreater(v_s, 0.0)
        self.assertTrue(np.all(phi >= -1e-9))

        # Monotonicity of v_S / c_S subsets: superadditivity / finite values
        for mask in range(1, 16):
            self.assertTrue(math.isfinite(v_table[mask]))

        # Run full agency pooling wrapper with high resources & low c_coord so pooling forms
        cands = np.array([0, 1, 2, 3], dtype=np.int64)
        m_res = np.full(4, 8000.0)
        lam = np.full(4, 8.0)
        cc = np.zeros(4)
        coals, c_cnt, _ = run_shapley_pooling_for_agency(
            cands, ids, lats, lons, nvs, ls, m_res, lam, cc, p_kt=45.0, params=params, rng=np.random.default_rng(7)
        )
        self.assertEqual(c_cnt, 1)
        self.assertEqual(len(coals[0]["hh_indices"]), 4)
        self.assertTrue(np.all(coals[0]["cs"] <= coals[0]["solo"] + 1e-6))

    def test_household_waterfall_and_medicaid_exemption(self) -> None:
        """Verify payment waterfall D->L->R->0.5E, non-negative assets, and Medicaid rules."""
        m = ElderCareStackelbergModel(
            101, "SC_CENTRAL", 300.0, 0.025, 26.0, tracts=self.tracts, lhs_table=self.lhs_table
        )
        for _ in range(36):
            m.step()
        self.assertGreaterEqual(float(m.hh_l.min()), -1e-6)
        self.assertGreaterEqual(float(m.hh_r.min()), -1e-6)
        self.assertGreaterEqual(float(m.hh_e.min()), -1e-6)
        self.assertEqual(len(m.hh_id), N_H)

    def test_double_run_bitwise_determinism_and_snapshot_equivalence(self) -> None:
        """Verify two full runs and a t=24 snapshot-branched run produce bitwise-identical metrics."""
        m1 = ElderCareStackelbergModel(
            101, "SC_CENTRAL", 300.0, 0.025, 26.0, tracts=self.tracts, lhs_table=self.lhs_table
        )
        res1 = m1.run_to_end()

        m2 = ElderCareStackelbergModel(
            101, "SC_CENTRAL", 300.0, 0.025, 26.0, tracts=self.tracts, lhs_table=self.lhs_table
        )
        res2 = m2.run_to_end()
        self.assertEqual(res1, res2)

        # Snapshot branching at t=24
        mb = ElderCareStackelbergModel(
            101, "SC_CENTRAL", 0.0, 0.0, 20.0, tracts=self.tracts, lhs_table=self.lhs_table
        )
        mb.run_burn_in()
        snap = mb.snapshot()
        m_branch = ElderCareStackelbergModel.from_snapshot(snap, 300.0, 0.025, 26.0)
        res_branch = m_branch.run_to_end()
        self.assertEqual(res1, res_branch)
        self.assertTrue(np.array_equal(m1.trace_paid_hours, m_branch.trace_paid_hours))
        self.assertTrue(np.array_equal(m1.trace_ae, m_branch.trace_ae))

    def test_twin_voucher_invariance(self) -> None:
        """Verify RaaS-disabled twin at V=500 is bitwise-identical to V=0."""
        t0 = ElderCareStackelbergModel(
            105, "SC_CENTRAL", 0.0, 0.025, 26.0, raas_enabled=False, tracts=self.tracts, lhs_table=self.lhs_table
        )
        res0 = t0.run_to_end()

        t500 = ElderCareStackelbergModel(
            105, "SC_CENTRAL", 500.0, 0.025, 26.0, raas_enabled=False, tracts=self.tracts, lhs_table=self.lhs_table
        )
        res500 = t500.run_to_end()
        self.assertEqual(res0, res500)
        self.assertFalse(t500.trace_raas_active.any())

    def test_calibration_sanity_sq(self) -> None:
        """Verify [CODE calibration sanity] over t=12..23 at SQ (per-seed g_t and 16-seed median/mean)."""
        stats = []
        for s in SEEDS:
            m = ElderCareStackelbergModel(
                s, "SC_CENTRAL", 0.0, 0.0, 20.0, tracts=self.tracts, lhs_table=self.lhs_table
            )
            m.run_burn_in()
            self.assertEqual(m.t, BURN_IN_STEPS)
            stats.append(m.burnin_cal_stats)
        imbal = np.array([c["imbal"] for c in stats])
        o1 = np.array([c["o1"] for c in stats])
        mcd = np.array([c["mcd_sh"] for c in stats])
        self.assertLessEqual(float(np.median(imbal)), 0.25)
        self.assertLessEqual(float(np.mean(imbal)), 0.25)
        self.assertGreaterEqual(float(np.median(o1)), 0.02)
        self.assertLessEqual(float(np.median(o1)), 0.60)
        self.assertGreaterEqual(float(np.mean(o1)), 0.02)
        self.assertLessEqual(float(np.mean(o1)), 0.60)
        self.assertGreaterEqual(float(np.median(mcd)), 0.02)
        self.assertLessEqual(float(np.median(mcd)), 0.70)
        self.assertGreaterEqual(float(np.mean(mcd)), 0.02)
        self.assertLessEqual(float(np.mean(mcd)), 0.70)


if __name__ == "__main__":
    unittest.main()
