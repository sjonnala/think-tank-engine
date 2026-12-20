"""Unit and invariant tests for domains/elder_care_raas/pipelines/sim/sim_iter_006.py (iter_006 spec, change list E01..E14)."""

from __future__ import annotations

import dataclasses
import json
import math
import re
import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "contracts") not in sys.path:
    sys.path.append(str(REPO_ROOT / "contracts"))

from contracts.lineage import CLAIM_RESULT_RE, UNVERIFIED_CLAUSE_RE  # noqa: E402
from domains.elder_care_raas.pipelines.sim import sim_iter_005 as s5  # noqa: E402
from domains.elder_care_raas.pipelines.sim.sim_iter_006 import (  # noqa: E402
    CLAIM_NAMES,
    FULL_PLAN,
    H1,
    H2,
    LEVER_IDX,
    LEVER_KEYS,
    M05,
    M09,
    M_IDS,
    NA_CLAIMS,
    R6,
    R6_CFP,
    R6_I1,
    RUN_BOUND,
    SH_GRID,
    SMOKE_PLAN,
    SPEC_PATH,
    SQ,
    TAU_MAX,
    TWIN_BASES,
    ElderCareModel,
    bisect_next,
    bisect_state,
    bootstrap_ci,
    build_lhs_table,
    cfg_id,
    check_prior_sampling,
    get_params,
    load_tract_data,
    n_runs_formula,
    pareto_idx,
    pid_of,
    q_fa,
    shfa,
    summarize,
    tau_shadow_start,
    with_k,
    with_tau,
)

TAU_T = 0.0066  # a test earmark near the smoke-run tau* of M04 (any tau in (0, 0.05] is allowed by the lever discipline)


def dump(d: dict, excl: frozenset[str] | set[str] = frozenset()) -> str:
    return json.dumps({k: v for k, v in d.items() if k not in excl}, sort_keys=True, default=str)


class TestSimIter006(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tr = load_tract_data()
        cls.lhs = build_lhs_table()
        cls._cache: dict[tuple, dict] = {}

    def _model(self, seed: int, sc: str, combo: tuple, twin: bool = False) -> ElderCareModel:
        m = ElderCareModel(get_params(seed, sc, self.lhs), self.tr, combo)
        m.run_burn_in()
        m.set_combo(combo, 0.0)
        m.twin = twin
        m.run_to_end()
        return m

    def _run(self, seed: int, sc: str, combo: tuple, twin: bool = False, cache: bool = True) -> dict:
        key = (seed, sc, combo, twin)
        if cache and key in self._cache:
            return self._cache[key]
        s = summarize(self._model(seed, sc, combo, twin))
        if cache:
            self._cache[key] = s
        return s

    # ------------------------------------------------------------------ R6, levers, ids [E01, E02, E10]
    def test_r6_and_levers(self) -> None:
        spec = yaml.safe_load(SPEC_PATH.read_text())
        self.assertEqual(set(LEVER_KEYS), set(spec["lever_grid"]))
        self.assertEqual(len(LEVER_KEYS), 11)
        self.assertEqual(LEVER_IDX, (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11))
        self.assertEqual(len(R6), 15)
        self.assertEqual(len(set(R6)), 15)
        self.assertEqual(M_IDS, [f"M{i:02d}" for i in range(1, 16)])
        self.assertEqual(R6[0], SQ)
        self.assertEqual(SQ, (0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(cfg_id(H1), "F30_I1_cf4_sc1_k1")
        self.assertEqual(cfg_id(M05), "F30_I1_cf5_sc1_k1")
        self.assertEqual(cfg_id(M09), "F30_I0_cf0_sc0_k0")
        self.assertEqual(cfg_id(H2), "F30_I0_cf8_sc1_k1")
        self.assertEqual((R6.index(H1), R6.index(H2)), (3, 14))
        self.assertEqual(len(R6_I1), 7)
        self.assertTrue(all(c[3] == 1.0 for c in R6_I1))
        self.assertEqual(len(R6_CFP), 12)
        for c in R6:
            self.assertEqual((c[0], c[1], c[5], c[6], c[7], c[8], c[10]), (0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0))
            if c[4] > 0:
                self.assertEqual((c[9], c[11]), (1.0, 1.0))
            else:
                self.assertEqual((c[9], c[11]), (0.0, 0.0))
        self.assertEqual(list(TWIN_BASES), [H1, M05, H2])
        self.assertEqual(pid_of(with_tau(H1, 0.00661901)), "V0_tau0.00661901_F30_I1_cf4_sc1_k1_L0_cap2_sb0_rm0")
        self.assertEqual(pid_of(with_k(with_tau(H1, 0.00661901), 0.0), True),
                         "V0_tau0.00661901_F30_I1_cf4_sc1_k0_L0_cap2_sb0_rm0_twin")
        ws = json.loads((REPO_ROOT / "domains" / "elder_care_raas" / "runs" / "iter_006" / "01_world_state.json").read_text())
        for c in R6:
            for i, key in zip(LEVER_IDX, LEVER_KEYS):
                b = ws["tunable_levers"][key]
                self.assertTrue(b["min"] - 1e-9 <= with_tau(c, TAU_MAX)[i] <= b["max"] + 1e-9, key)

    def test_prior_sampling_and_forced_sig_acc(self) -> None:
        self.assertEqual(check_prior_sampling(), [])
        for seed in (101, 117):
            cut = get_params(seed, "SC_MCD_CUT", self.lhs)
            s20 = get_params(seed, "SC_MCD_CUT_SIG20", self.lhs)
            s0 = get_params(seed, "SC_SIG0_CHECK", self.lhs)
            cen = get_params(seed, "SC_CENTRAL", self.lhs)
            self.assertEqual((s20.sig_acc, s0.sig_acc), (0.20, 0.0))
            self.assertEqual(s20.sig_acc_lhs, cut.sig_acc)
            self.assertEqual(s0.sig_acc_lhs, cen.sig_acc)
            d_cut, d_20 = dataclasses.asdict(cut), dataclasses.asdict(s20)
            d_cen, d_0 = dataclasses.asdict(cen), dataclasses.asdict(s0)
            self.assertEqual({k for k in d_cut if d_cut[k] != d_20[k]} - {"scenario"}, {"sig_acc"})
            self.assertEqual({k for k in d_cen if d_cen[k] != d_0[k]} - {"scenario"}, {"sig_acc"})

    # ------------------------------------------------------------------ B.6 bisection [E04]
    def test_bisection_point_rule(self) -> None:
        self.assertEqual(bisect_next([], 0.004), ("eval", 0.004, ""))
        st, t, _ = bisect_next([(0.004, 0.8)], 0.004)  # b undefined: proportional step past the root
        self.assertEqual(st, "eval")
        self.assertAlmostEqual(t, 1.03 * 0.004 / 0.8, places=15)
        st, t, _ = bisect_next([(0.004, 1.2)], 0.004)  # a = 0: proportional step below b
        self.assertAlmostEqual(t, 0.97 * 0.004 / 1.2, places=15)
        tr = [(0.004, 1.2), (0.0032, 0.97)]
        self.assertEqual(bisect_state(tr), (0.0032, 0.004, 1.2))
        st, t, _ = bisect_next(tr, 0.004)  # inside a bracket: bisection in log tau
        self.assertAlmostEqual(t, math.sqrt(0.0032 * 0.004), places=15)
        self.assertEqual(bisect_next([(0.004, 1.015)], 0.004), ("stop", 0.004, ""))  # P(b) <= 1.02
        self.assertEqual(bisect_next([(0.004, 1.2), (0.00396, 0.99)], 0.004), ("stop", 0.004, ""))  # b/a <= 1.02
        self.assertEqual(bisect_next([(0.05, 0.8)], 0.05), ("stop", 0.05, "[TAU-CAP]"))
        unb = [(0.001 * (i + 1), 0.5) for i in range(8)]
        self.assertEqual(bisect_next(unb, 0.001), ("stop", 0.008, "[TAU-UNBRACKETED]"))
        cap8 = [(0.001 * (i + 1), 1.3 if i == 7 else 0.5) for i in range(8)]
        self.assertEqual(bisect_next(cap8, 0.001), ("stop", 0.008, ""))
        self.assertEqual(bisect_next([(0.004, 1.2), (0.003, 0.9)], 0.004, max_eval=2), ("stop", 0.004, ""))

    def test_shadow_start(self) -> None:
        rng = np.random.default_rng(0)
        S1 = rng.uniform(1e5, 3e5, 16)
        S2 = rng.uniform(0.0, 0.3, 16) * S1
        FO = rng.uniform(500.0, 900.0, 16)
        tau, i = tau_shadow_start(S1, S2, FO)
        self.assertGreaterEqual(q_fa(shfa(tau, S1, S2, FO), 0.25), 1.0)
        self.assertLess(q_fa(shfa(tau - 2e-9, S1, S2, FO), 0.25), 1.0)
        self.assertGreaterEqual(q_fa(shfa(SH_GRID[i], S1, S2, FO), 0.25), 1.0)
        if i > 0:
            self.assertLess(q_fa(shfa(SH_GRID[i - 1], S1, S2, FO), 0.25), 1.0)
        self.assertEqual(tau_shadow_start(S1 * 0.0, S2 * 0.0, FO), (TAU_MAX, -1))  # no grid point qualifies
        self.assertTrue(math.isinf(float(shfa(0.01, S1[:1], S2[:1], np.array([0.0]))[0])))
        self.assertEqual(q_fa(np.array([math.inf] * 4), 0.25), 1e9)

    def test_run_formula(self) -> None:
        self.assertEqual(RUN_BOUND, 13206)
        self.assertEqual(n_runs_formula(16, 64, 15, 1, 14, 7, 12, 14 * 8, 2, 1, 8), 13206)
        self.assertEqual(n_runs_formula(16, 64, 15, 1, 14, 7, 12, 14, 2, 1, 8), 6934)
        # 5542 + 48|R6_0| + 32|R6+| + 64 sum n_eval with |R6_0| + |R6+| = 15
        for r0 in range(0, 4):
            for se in (14, 50):
                self.assertEqual(n_runs_formula(16, 64, 15, r0, 15 - r0, 7, 12, se, 2, 1, 8),
                                 5542 + 48 * r0 + 32 * (15 - r0) + 64 * se)
        self.assertEqual((len(FULL_PLAN.seeds_a), len(FULL_PLAN.seeds_all), len(FULL_PLAN.members), FULL_PLAN.max_eval),
                         (16, 64, 15, 8))
        self.assertTrue(SMOKE_PLAN.smoke and not FULL_PLAN.smoke)

    def test_claim_names_and_line_format(self) -> None:
        self.assertEqual(len(CLAIM_NAMES), 45)
        self.assertNotIn("CLAIM-12", NA_CLAIMS)
        self.assertNotIn("CLAIM-38", NA_CLAIMS)
        line = f"[CLAIM-38 {CLAIM_NAMES['CLAIM-38']}] FAIL: K1 clause 15/15 members, J clause 0/15 members."
        m = CLAIM_RESULT_RE.match(line)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1), "CLAIM-38")
        self.assertIsNone(CLAIM_RESULT_RE.match("[DETAIL CLAIM-38] F20_I0_cf0_sc0_k0: G38 FAIL"))
        self.assertIsNone(UNVERIFIED_CLAUSE_RE.search("members passing 15/15, violations 0 over 15 x 16 checks"))
        self.assertIsNotNone(UNVERIFIED_CLAUSE_RE.search("J_ref <= J_ref(SQ) in 0/16 seeds"))

    # ------------------------------------------------------------------ runs
    def _check_run(self, s: dict) -> None:
        self.assertEqual(s["code_fail"], {})
        self.assertEqual(s["cb_ok"], 1)
        self.assertLess(s["a_identity_max"], 1e-6)
        self.assertGreaterEqual(s["a_min"], -1e-9)
        self.assertEqual(s["chat_neg"], 0)
        self.assertEqual(s["t_launch"], 24)
        self.assertLessEqual(s["margin_chk_max"], 1e-9)
        for k in ("O1", "O1_alive", "O3", "access", "access_sd0"):
            self.assertTrue(0.0 <= s[k] <= 1.0, k)

    def test_sq_bitwise_iter005(self) -> None:
        """[CODE iter_005 regression] SQ's run equals iter_005's SQ run bitwise on every common summary key."""
        s6 = self._run(101, "SC_CENTRAL", SQ)
        prm5 = s5.get_params(101, "SC_CENTRAL", s5.build_lhs_table())
        m5 = s5.ElderCareModel(prm5, s5.load_tract_data(), s5.SQ)
        m5.run_burn_in()
        m5.set_combo(s5.SQ, 0.0)
        m5.run_to_end()
        r5 = s5.summarize(m5)
        common = (set(r5) & set(s6)) - {"combo"}
        self.assertGreater(len(common), 200)
        self.assertEqual(dump({k: r5[k] for k in common}), dump({k: s6[k] for k in common}))
        self._check_run(s6)

    def test_planning_sq_bitwise(self) -> None:
        self.assertEqual(dump(self._run(101, "SC_PLANNING", SQ, cache=False)), dump(self._run(101, "SC_CENTRAL", SQ)))

    def test_tier_v1_identity(self) -> None:
        self.assertEqual(dump(self._run(101, "SC_IDX_SUSPEND", SQ, cache=False)), dump(self._run(101, "SC_CENTRAL", SQ)))

    def test_k1_member_run(self) -> None:
        """[E02, E03] k = 1 member: acceptance re-checked in the gross form, credit bounds, case-cost margin within 1e-9."""
        x = with_tau(H1, TAU_T)
        s = self._run(102, "SC_CENTRAL", x)
        self._check_run(s)
        self.assertGreater(s["acc_chk"], 0)
        self.assertEqual(s["k"], 1.0)
        self.assertGreater(s["cr_hours"], 0.0)
        cf, sig = H1[4], s["sig_acc"]
        self.assertLessEqual(s["cpay_max"], cf * (1.0 + sig) + 1e-9)
        self.assertEqual(s["cr_gt8_share"], 0.0)  # c_f (1 + sig) <= 8 for c_f = 4
        self.assertTrue(abs(s["cr_mean_1kz"] - 1.0) <= sig + 1e-12)

    def test_twin_needs_flag(self) -> None:
        """[CODE lever discipline] k = 0 with c_f > 0 is a Tier T twin only."""
        tw = with_k(with_tau(H1, TAU_T), 0.0)
        s = self._run(102, "SC_CENTRAL", tw, twin=False, cache=False)
        self.assertGreater(s["code_fail"].get("lever discipline", 0), 0)
        t = self._run(102, "SC_CENTRAL", tw, twin=True)
        self._check_run(t)
        self.assertEqual((t["k"], t["twin"], t["cr_gt8_share"]), (0.0, 1, 0.0))
        self.assertEqual(t["cpay_max"], H1[4])  # flat credit at k = 0
        k1 = self._run(102, "SC_CENTRAL", with_tau(H1, TAU_T))
        ratio = k1["credit_phm"] / t["credit_phm"]
        self.assertTrue(0.5 < ratio < 2.0)

    def test_k_inert_at_sig0(self) -> None:
        """[E11, Tier V5/V6] at sig_acc = 0 (z_h = 0) k = 1 and its twin are bitwise identical except the lever labels."""
        x = with_tau(H2, TAU_T)
        a = self._run(101, "SC_SIG0_CHECK", x, cache=False)
        b = self._run(101, "SC_SIG0_CHECK", with_k(x, 0.0), twin=True, cache=False)
        self._check_run(a)
        self.assertEqual(dump(a, {"combo", "k", "twin"}), dump(b, {"combo", "k", "twin"}))

    def test_k_inert_at_cf0(self) -> None:
        """[CODE case-cost credit] at c_f = 0 the run is bitwise independent of k (k = 1 at c_f = 0 is itself a lever-discipline
        failure, so only that counter may differ)."""
        a = self._run(101, "SC_CENTRAL", SQ)
        b = self._run(101, "SC_CENTRAL", with_k(SQ, 1.0), cache=False)
        self.assertGreater(b["code_fail"].get("lever discipline", 0), 0)
        self.assertEqual(set(b["code_fail"]), {"lever discipline"})
        self.assertEqual(dump(a, {"combo", "k", "code_fail"}), dump(b, {"combo", "k", "code_fail"}))

    def test_sig20_scenario_run(self) -> None:
        """[E11] SC_MCD_CUT_SIG20 = SC_MCD_CUT with sig_acc forced to 0.20: hard constants (M_rcut = 0.9 from t = 36) hold."""
        s = self._run(101, "SC_MCD_CUT_SIG20", with_tau(H1, TAU_T), cache=False)
        self._check_run(s)
        self.assertEqual(s["sig_acc"], 0.20)
        self.assertLessEqual(s["cpay_max"], H1[4] * 1.2 + 1e-9)

    def test_reproducible(self) -> None:
        a = self._run(102, "SC_CENTRAL", with_tau(H1, TAU_T))
        b = self._run(102, "SC_CENTRAL", with_tau(H1, TAU_T), cache=False)
        self.assertEqual(dump(a), dump(b))

    def test_bootstrap_and_pareto(self) -> None:
        d = np.arange(10, dtype=float)
        self.assertEqual(bootstrap_ci(d), bootstrap_ci(d.copy()))
        m, lo, hi = bootstrap_ci(d)
        self.assertLessEqual(lo, m)
        self.assertLessEqual(m, hi)
        pts = np.array([[1.0, 2.0], [2.0, 1.0], [2.0, 2.0]])
        self.assertEqual(pareto_idx(pts), [0, 1])
        self.assertTrue(all(re.match(r"^M\d\d$", m_) for m_ in M_IDS))


if __name__ == "__main__":
    unittest.main()
