"""Unit and invariant tests for domains/elder_care_raas/pipelines/sim/sim_iter_007.py (iter_007 spec, change list F01..F20)."""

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
if str(REPO_ROOT / "contracts") not in sys.path:
    sys.path.append(str(REPO_ROOT / "contracts"))

from contracts.lineage import CLAIM_RESULT_RE, UNVERIFIED_CLAUSE_RE  # noqa: E402
from domains.elder_care_raas.pipelines.sim import sim_iter_006 as s6  # noqa: E402
from domains.elder_care_raas.pipelines.sim.sim_iter_007 import (  # noqa: E402
    AB_HI,
    AB_LO,
    AUTH_SCS,
    C5,
    CLAIM_NAMES,
    CREDIT_CAP,
    FULL_PLAN,
    H1,
    H1R,
    H2,
    K8_FLOOR,
    M05,
    M16,
    M_IDS,
    NA_CLAIMS,
    P_TARGET,
    PU0,
    R6,
    R7,
    R7_CFP,
    R7_I1,
    RUN_BOUND,
    SMOKE_PLAN,
    SQ,
    TAU_MAX,
    TIER_C_R,
    W_START,
    ElderCareModel,
    bisect_fallback,
    bisect_next,
    build_lhs_table,
    cfg_id,
    get_params,
    load_tract_data,
    n_runs_formula,
    pid_of,
    summarize,
    with_tau,
)

TAU_T = 0.0099  # a test earmark near W(M04)


def dump(d: dict, excl: frozenset[str] | set[str] = frozenset()) -> str:
    return json.dumps({k: v for k, v in d.items() if k not in excl}, sort_keys=True, default=str)


class TestSimIter007(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tr = load_tract_data()
        cls.lhs = build_lhs_table()
        cls._cache: dict[tuple, dict] = {}

    def _run(self, seed: int, sc: str, combo: tuple, res: float = 0.0, cache: bool = True) -> dict:
        key = (seed, sc, combo, res)
        if cache and key in self._cache:
            return self._cache[key]
        m = ElderCareModel(get_params(seed, sc, self.lhs), self.tr, combo)
        m.run_burn_in()
        m.set_combo(combo, res)
        m.run_to_end()
        s = summarize(m)
        if cache:
            self._cache[key] = s
        return s

    def _check_run(self, s: dict) -> None:
        self.assertEqual(s["code_fail"], {})
        self.assertLess(s["a_identity_max"], 1e-6)
        self.assertLessEqual(s["margin_chk_max"], 1e-9)
        self.assertEqual(s["pd_bad"], 0)
        self.assertLessEqual(abs(s["O2"] - (s["O2_pub"] + s["O2_shadow"])), 1e-9 * max(1.0, abs(s["O2"])))
        self.assertGreaterEqual(s["O2_shadow"], -1e-12)
        self.assertEqual(s["cr_gt8_share"], 0.0)
        self.assertLessEqual(s["cpay_max"], CREDIT_CAP)
        for k in ("O1", "O1_alive", "O3", "access", "access_sd0"):
            self.assertTrue(0.0 <= s[k] <= 1.0, k)

    # ------------------------------------------------------------------ R7, ids, constants [F10, F11]
    def test_r7_and_ids(self) -> None:
        self.assertEqual(len(R7), 16)
        self.assertEqual(R7[:15], R6)
        self.assertEqual(R7[15], M16)
        self.assertEqual(M_IDS, [f"M{i:02d}" for i in range(1, 17)])
        self.assertEqual(H1R, M16)
        self.assertEqual(M16[:10] + M16[11:], H1[:10] + H1[11:])
        self.assertEqual((H1[10], M16[10]), (0.0, 2.0))
        self.assertEqual(cfg_id(M16), "F30_I1_cf4_sc1_k1_rm2")
        self.assertEqual(cfg_id(H1), "F30_I1_cf4_sc1_k1")
        self.assertEqual(pid_of(with_tau(M16, 0.00661901)), "V0_tau0.00661901_F30_I1_cf4_sc1_k1_L0_cap2_sb0_rm2")
        self.assertEqual(C5, [SQ, H1, M16, M05, H2])
        self.assertEqual((len(R7_I1), len(R7_CFP)), (8, 13))
        self.assertIn("SC_AUTH_CUT95", TIER_C_R)
        self.assertEqual(AUTH_SCS, ("SC_AUTH_CUT", "SC_AUTH_CUT95"))
        self.assertEqual((PU0, CREDIT_CAP), (45.24, 8.00))
        self.assertEqual(K8_FLOOR, {"K8a": 0.80, "K8b": 0.80, "K8c": 0.75})
        self.assertEqual(set(W_START), {f"M{i:02d}" for i in range(2, 16)})
        p95 = get_params(101, "SC_AUTH_CUT95", self.lhs)
        p85 = get_params(101, "SC_AUTH_CUT", self.lhs)
        self.assertEqual((p95.auth_cut_mult, p85.auth_cut_mult), (0.95, 0.85))

    def test_run_formula(self) -> None:
        self.assertEqual(RUN_BOUND, 13926)
        self.assertEqual((len(FULL_PLAN.members), FULL_PLAN.max_eval), (16, 8))
        self.assertIn(M16, SMOKE_PLAN.members)
        self.assertTrue(SMOKE_PLAN.smoke and not FULL_PLAN.smoke)
        # 6230 + 48|R6_0| + 32|R7+| + 64 sum n_eval at the C.12 bound (|R6_0| = 1, |R6+| = 14, sum n_eval = 112, |R7+| = 15)
        self.assertEqual(n_runs_formula(16, 64, 15, 16, 1, 15, 8, 13, 14 * 8, 2, 1, 8, 1), 13926)
        self.assertEqual(n_runs_formula(16, 64, 15, 16, 1, 15, 8, 13, 20, 2, 1, 8, 1), 6230 + 48 + 32 * 15 + 64 * 20)

    def test_claim_names(self) -> None:
        self.assertEqual(len(CLAIM_NAMES), 46)
        for c in ("CLAIM-12", "CLAIM-38", "CLAIM-44", "CLAIM-47"):
            self.assertIn(c, CLAIM_NAMES)
            self.assertNotIn(c, NA_CLAIMS)
        line = (f"[CLAIM-47 {CLAIM_NAMES['CLAIM-47']}] FAIL: feasible members 0/16 at theta = 0.90; members failing each gate: G12 "
                f"16/16.")
        self.assertEqual(CLAIM_RESULT_RE.match(line).group(1), "CLAIM-47")
        self.assertIsNone(UNVERIFIED_CLAUSE_RE.search("members passing 16/16, violations 0 over 16 x 16 checks"))

    # ------------------------------------------------------------------ C.6 interior bisection [F05]
    def test_bisection_interior(self) -> None:
        w = W_START["M04"]
        self.assertEqual(bisect_next([], w), ("eval", w, ""))
        # P(tau) = 100 tau: proportional steps toward P* = 1.25
        st, t, _ = bisect_next([(w, 100 * w)], w)
        self.assertEqual(st, "eval")
        self.assertAlmostEqual(t, w * P_TARGET / (100 * w), places=15)
        self.assertEqual(bisect_next([(0.0125, 1.25)], w), ("stop", 0.0125, "[IN-BAND]"))
        self.assertEqual(bisect_next([(0.01, 1.149), (0.0116, 1.40)], w), ("stop", 0.0116, "[IN-BAND]"))
        # bracketed: log-linear interpolation, clamped to [a (b/a)^0.2, a (b/a)^0.8]
        tr = [(0.01, 1.0), (0.02, 1.6)]
        st, t, _ = bisect_next(tr, 0.01)
        self.assertEqual(st, "eval")
        self.assertTrue(0.01 * 2 ** 0.2 - 1e-15 <= t <= 0.01 * 2 ** 0.8 + 1e-15)
        # FA jump: b/a <= 1.01 without an in-band point -> fallback (closest to 1.25 within [1.0, 1.5])
        st, t, fl = bisect_next([(0.0100, 1.10), (0.01005, 1.45)], 0.01)
        self.assertEqual((st, fl), ("stop", "[FA-JUMP] [K3-NOT-INTERIOR]"))
        self.assertEqual(t, 0.0100)
        # tau cap
        self.assertEqual(bisect_next([(TAU_MAX, 0.8)], TAU_MAX), ("stop", TAU_MAX, "[TAU-CAP] [K3-OUT-OF-BAND]"))
        # max eval
        tr8 = [(0.001 * (i + 1), 0.5 + 0.01 * i) for i in range(8)]
        st, t, fl = bisect_next(tr8, 0.001)
        self.assertEqual((st, fl), ("stop", "[MAX-EVAL] [K3-OUT-OF-BAND]"))
        self.assertEqual(bisect_fallback([(0.01, 1.02), (0.02, 1.48)]), (0.01, "[K3-NOT-INTERIOR]"))
        self.assertTrue(AB_LO < P_TARGET < AB_HI)

    # ------------------------------------------------------------------ regression and runs
    def test_sq_matches_iter006(self) -> None:
        """[CODE iter_006 regression] SQ's run equals iter_006's SQ run bitwise on every common key except the redefined O2 and O4,
        and O2_006, O4_006 reproduce iter_006's O2, O4 exactly."""
        s7 = self._run(101, "SC_CENTRAL", SQ)
        m6 = s6.ElderCareModel(s6.get_params(101, "SC_CENTRAL", s6.build_lhs_table()), s6.load_tract_data(), s6.SQ)
        m6.run_burn_in()
        m6.set_combo(s6.SQ, 0.0)
        m6.run_to_end()
        r6 = s6.summarize(m6)
        changed = {"combo", "O2", "O4", "O2_noext"}
        common = (set(r6) & set(s7)) - changed
        self.assertGreater(len(common), 200)
        self.assertEqual(dump({k: r6[k] for k in common}), dump({k: s7[k] for k in common}))
        self.assertEqual(s7["O2_006"], r6["O2"])
        self.assertEqual(s7["O4_006"], r6["O4"])
        self._check_run(s7)
        self.assertGreater(s7["O2_shadow"], 0.0)  # SQ leaves need unmet, charged at the shadow price
        self.assertGreater(s7["pd_n"], 0)

    def test_capped_credit(self) -> None:
        """[F07] H2 (c_f = 8, k = 1): no paid credit above 8 USD/h; some hours at the cap whenever sig_acc > 0."""
        s = self._run(102, "SC_CENTRAL", with_tau(H2, TAU_T))
        self._check_run(s)
        self.assertGreater(s["cr_hours"], 0.0)
        if s["sig_acc"] > 0.0:
            self.assertGreater(s["cr_atcap_share"], 0.0)
            self.assertLess(s["cr_mean_1kz"], 1.0)  # one-sided adjustment at c_f = 8

    def test_k1_member_and_reward(self) -> None:
        """[F09] k = 1 member: the bandit reward excludes the k term; the cash profit includes it."""
        s = self._run(102, "SC_CENTRAL", with_tau(H1, TAU_T))
        self._check_run(s)
        self.assertEqual(s["cr_atcap_share"], 0.0)  # c_f (1 + sig) <= 4.8 < 8
        self.assertTrue(math.isfinite(s["pi_R_pm"]) and math.isfinite(s["pi_cash_pm"]))

    def test_launch_reserve_member(self) -> None:
        """[F10] M16 with Res = 2 Ohat: the fund fills first and launches within t = 25..60."""
        h1 = self._run(103, "SC_CENTRAL", with_tau(H1, TAU_T))
        res = 2.0 * h1["fund_out"] / 120.0
        s = self._run(103, "SC_NO_BACKSTOP", with_tau(M16, TAU_T), res=res)
        self.assertEqual(s["code_fail"], {})
        self.assertTrue(24 < s["t_launch"] <= 60)
        self.assertEqual(s["res"], res)
        self.assertGreaterEqual(s["pr_min"], 0.0)

    def test_auth_cut95_runs(self) -> None:
        s = self._run(101, "SC_AUTH_CUT95", with_tau(H1, TAU_T), cache=False)
        self._check_run(s)
        c = self._run(102, "SC_CENTRAL", with_tau(H1, TAU_T))
        self.assertTrue(np.isfinite(s["UNphm"]) and np.isfinite(c["UNphm"]))

    def test_reproducible(self) -> None:
        a = self._run(102, "SC_CENTRAL", with_tau(H1, TAU_T))
        b = self._run(102, "SC_CENTRAL", with_tau(H1, TAU_T), cache=False)
        self.assertEqual(dump(a), dump(b))


if __name__ == "__main__":
    unittest.main()
