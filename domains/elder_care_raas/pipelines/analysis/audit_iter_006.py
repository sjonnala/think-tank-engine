#!/usr/bin/env python3
"""Generate a dark-mode diagnostic HTML report for iter_006 (outside runs/iter_006/)."""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
from typing import Any


ROOT = pathlib.Path(__file__).resolve().parents[4]
DOMAIN_ROOT = ROOT / "domains" / "elder_care_raas"
ITER6_DIR = DOMAIN_ROOT / "runs" / "iter_006"
ITER5_RT = DOMAIN_ROOT / "runs" / "iter_005" / "04_redteam_audit.json"
OUTPUT_PATH = ROOT / "reports" / "iter_006_diagnostic_report.html"

SPOTLIGHT_IDS = {
    "F30_I1_cf4_sc1_k1": "cf4 (H1, tau=0.00770)",
    "F30_I1_cf5_sc1_k1": "cf5 (tau=0.00939)",
    "F30_I0_cf8_sc1_k1": "x_rec (H2, tau=0.01126)",
    "F20_I0_cf0_sc0_k0": "status_quo (tau=0)",
}

RATE_CUT_SCENARIOS = {
    "SC_MCD_CUT",
    "SC_MCD_CUT20",
    "SC_MCD_CUT_SIG20",
    "SC_IDX_SUSPEND",
    "SC_IDX_SUSPEND_CUT",
    "SC_AUTH_CUT",
}
FISCAL_SCENARIOS = {
    "SC_ASSET",
    "SC_AVOID",
    "SC_NO_BACKSTOP",
    "SC_REPEAL",
    "SC_PLANNING",
    "SC_PAD30",
    "SC_COLLUSION",
}

SIM_AMBIGUITIES = [
    {
        "id": 1,
        "title": "K3 Bisection Targets Lower Edge (p25 FA = 1.0) Instead of Upper Edge (1.5)",
        "code_ref": "pipelines/sim/sim_iter_006.py L4148-L4183 (bisect_state / bisect_next)",
        "behavior": (
            "Bisection solves P(tau) - 1.0 >= 0 with stop rule pb <= 1.02 or b/a <= 1.02 (max 8 evals). "
            "The 1.5 upper edge (tau_up) is only estimated, never run. H1's trace hits [FA-NONMONOTONE] "
            "(P=1.0077 at tau=0.00770287), sitting on a 1.4% knife-edge where tau=0.007598 falls to P=0.9945."
        ),
    },
    {
        "id": 2,
        "title": "sd0 >= 0.80 (K8) Enforced Across All 3 Cut Scenarios (K8a/K8b/K8c)",
        "code_ref": "pipelines/sim/sim_iter_006.py L4814-L4818",
        "behavior": (
            "K8 requires median(access_sd0) >= 0.80 simultaneously in SC_MCD_CUT (K8a), SC_MCD_CUT20 (K8b), "
            "and SC_IDX_SUSPEND_CUT (K8c). Under the narrower SC_MCD_CUT-only reading, I1 cf5-cf8 pass K8 "
            "(cf5 has K8a +0.0396, K8b +0.0396, K8c -0.2857), whereas 15/15 fail K8c."
        ),
    },
    {
        "id": 3,
        "title": "Credit Payouts Reach $9.552/hr Past the $8/hr Base Cap",
        "code_ref": "pipelines/sim/sim_iter_006.py L3044, L3426-L3427, L5469-L5470",
        "behavior": (
            "Only the base lever c_f <= 8 is capped; realized payout c_f*(1 + k*z_h) exceeds $8/hr when k=1 "
            "and z_h > 0. For x_rec/H2 (cf8), 45.79% of credited agency hours are paid above $8/hr, reaching $9.552/hr."
        ),
    },
    {
        "id": 4,
        "title": "Inverted Sign in CLAIM-45(a) Signed Decile Gap",
        "code_ref": "pipelines/sim/sim_iter_006.py L4342-L4344, L5459-L5462",
        "behavior": (
            "Tests gy <= gt on the signed gap share(top z_h decile) - share(bottom z_h decile), which is negative "
            "(-0.377 vs -0.383 for H1; -0.271 vs -0.343 for cf5; -0.386 vs -0.457 for H2). Raising high-z_h acceptance "
            "narrows the absolute gap toward 0 while increasing gy > gt, making improvements fail 0/3 pairs."
        ),
    },
    {
        "id": 5,
        "title": "Agency Profit Includes k*z_h Credit & Launch Reserve Fixed at Rm = 0",
        "code_ref": "pipelines/sim/sim_iter_006.py L3426-L3427, L4324-L4327",
        "behavior": (
            "Adding pr_t*c_f_t*k*z_h to agency profit changes bandit arm choices (conflicting with B.12 E-RNG "
            "which assumed k=1 changed only outlay/pro-rating). Fixing Rm=0 at bisected tau* causes launch "
            "insolvency under SC_NO_BACKSTOP (H1 median min pr_t = 0, 14.5 months pro-rated)."
        ),
    },
]


def _short_id(pid: str) -> str:
    return re.sub(r"^V0_tau[\d.]+_", "", pid).replace("_L0_cap2_sb0_rm0", "")


def _parse_members(sim6: dict[str, Any]) -> list[dict[str, Any]]:
    pf_by_short = {_short_id(p["policy_id"]): p for p in sim6["pareto_frontier"]}
    bisect_by_short: dict[str, dict[str, Any]] = {}
    for a in sim6["anomalies"]:
        if a.startswith("[TAU BISECTION "):
            m_id = re.match(r"\[TAU BISECTION ([^\]]+)\]", a)
            if not m_id:
                continue
            sid = m_id.group(1)
            j_m = re.findall(r"median J ([\d.]+)", a)
            p_m = re.search(r"P\(tau\*\)\s+([\d.]+)", a)
            tau_m = re.search(r"tau\*\s+([\d.]+)", a)
            neval_m = re.search(r"n_eval\s+(\d+)", a)
            flags_m = re.search(r"flags\s+([^;]+);", a)
            bisect_by_short[sid] = {
                "J": float(j_m[-1]) if j_m else None,
                "P_tau": float(p_m.group(1)) if p_m else None,
                "tau": float(tau_m.group(1)) if tau_m else 0.0,
                "n_eval": int(neval_m.group(1)) if neval_m else 0,
                "flags": flags_m.group(1).strip() if flags_m else "none",
            }

    members: list[dict[str, Any]] = []
    for a in sim6["anomalies"]:
        if not a.startswith("[MEMBER-GATES "):
            continue
        hdr = re.match(r"\[MEMBER-GATES ([^\]]+)\]\s+(M\d+)\s+tau\*\s+([\d.]+):", a)
        if not hdr:
            continue
        sid, mcode, tau_s = hdr.groups()
        tau_val = float(tau_s)
        pf = pf_by_short.get(sid)
        bi = bisect_by_short.get(sid, {})

        def _gate(pat: str) -> str:
            m = re.search(pat, a)
            return m.group(1) if m else "—"

        acc_m = re.search(r"\(access ([\d.]+)\)", a)
        sd0_m = re.search(r"access_sd0 SC_CENTRAL ([\d.]+)", a)
        k1s_m = re.search(r"K1s (PASS|FAIL) ([\-\d.]+)", a)
        k8a_m = re.search(r"K8a ([\-\d.]+), K8b ([\-\d.]+), K8c ([\-\d.]+)", a)
        g12_m = re.search(r"G12 (PASS|FAIL) [^;]*violations (\d+/\d+)", a)
        g38_m = re.search(r"G38 (PASS|FAIL) \[K1 clause [^;]+; J clause [^\(]+\((\d+/\d+)", a)
        k_th = {
            th: (re.search(th.replace(".", "\\.") + r" (PASS|FAIL)", a).group(1))
            for th in ("0.850", "0.875", "0.900", "0.925")
        }

        j_val = pf["metrics"]["J"] if pf else (0.8000 if sid.startswith("F20_") else bi.get("J"))
        o1 = pf["metrics"].get("unmet_care_need_adl_weighted_share") if pf else None
        o2 = pf["metrics"].get("gross_public_outlay_per_household_month") if pf else None
        o3 = pf["metrics"].get("catastrophic_or_forgone_care_rate_bottom_half_income") if pf else None
        o4 = pf["metrics"].get("adverse_events_and_deaths_per_1000_cohort_household_months") if pf else None
        access = pf["metrics"].get("access") if pf else (float(acc_m.group(1)) if acc_m else None)
        sd0 = pf["metrics"].get("access_sd0") if pf else (float(sd0_m.group(1)) if sd0_m else None)

        members.append(
            {
                "member": mcode,
                "short_id": sid,
                "spotlight": SPOTLIGHT_IDS.get(sid, ""),
                "is_spotlight": sid in SPOTLIGHT_IDS,
                "in_pareto": pf is not None,
                "tau": tau_val,
                "P_tau": bi.get("P_tau"),
                "n_eval": bi.get("n_eval", 0),
                "bisect_flags": bi.get("flags", "none"),
                "J": j_val,
                "O1": o1,
                "O2": o2,
                "O3": o3,
                "O4": o4,
                "access": access,
                "access_sd0": sd0,
                "K1_0900": _gate(r"K1\(0\.900\) (PASS|FAIL)"),
                "K1s": k1s_m.group(1) if k1s_m else "—",
                "K1s_margin": float(k1s_m.group(2)) if k1s_m else None,
                "K2": _gate(r"K2 (PASS|FAIL)"),
                "K3": _gate(r"K3 (PASS|FAIL)"),
                "K4": _gate(r"K4 (PASS|FAIL)"),
                "K5": _gate(r"K5 (PASS|FAIL)"),
                "K8": _gate(r"K8 (PASS|FAIL)"),
                "K8a": float(k8a_m.group(1)) if k8a_m else None,
                "K8b": float(k8a_m.group(2)) if k8a_m else None,
                "K8c": float(k8a_m.group(3)) if k8a_m else None,
                "G12": g12_m.group(1) if g12_m else "—",
                "G12_viol": g12_m.group(2) if g12_m else "—",
                "G38": g38_m.group(1) if g38_m else "—",
                "G38_j_seeds": g38_m.group(2) if g38_m else "—",
                "k1_by_theta": k_th,
            }
        )
    return members


def _parse_k1_sweep(sim6: dict[str, Any]) -> list[dict[str, Any]]:
    shadow_line = next(a for a in sim6["anomalies"] if a.startswith("[K1 SHADOW PRICE]"))
    rows = []
    for th in ("0.850", "0.875", "0.900", "0.925"):
        sw_line = next(a for a in sim6["anomalies"] if a.startswith(f"[K1 SWEEP theta={th}]"))
        cnt_m = re.search(r"members passing K1\(theta\):\s*(\d+/\d+)", sw_line)
        lam_m = re.search(
            r"lambda0_K1\(" + th.replace(".", "\\.") + r"\)\s*=\s*(\d+(?:\.\d+)?)\s*\(USD\s*(\d+(?:\.\d+)?);\s*argmin over K1 set ([^,]+)",
            shadow_line,
        )
        rows.append(
            {
                "theta": th,
                "feasible": "empty",
                "k1_passing": cnt_m.group(1) if cnt_m else "—",
                "lambda0": float(lam_m.group(1)) if lam_m else None,
                "usd_phm": float(lam_m.group(2)) if lam_m else None,
                "best_k1_member": lam_m.group(3) if lam_m else "—",
            }
        )
    return rows


def _parse_cf5_and_sq_scenarios(sim6: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    cf5: dict[str, dict[str, Any]] = {}
    sq: dict[str, dict[str, Any]] = {}
    for s_dict in (cf5, sq):
        s_dict.setdefault("SC_CENTRAL", {})

    anoms = sim6["anomalies"]
    # SC_CENTRAL from pareto_frontier
    for p in sim6["pareto_frontier"]:
        sid = _short_id(p["policy_id"])
        m = p["metrics"]
        if sid == "F30_I1_cf5_sc1_k1":
            cf5["SC_CENTRAL"] = {
                "J": m.get("J"),
                "access": m.get("access"),
                "access_sd0": m.get("access_sd0"),
                "O2": m.get("gross_public_outlay_per_household_month"),
                "note": "49 cal. seeds",
            }
        elif sid == "F20_I0_cf0_sc0_k0":
            sq["SC_CENTRAL"] = {
                "J": m.get("J"),
                "access": m.get("access"),
                "access_sd0": m.get("access_sd0"),
                "O2": m.get("gross_public_outlay_per_household_month"),
                "note": "49 cal. seeds",
            }

    # M_rcut 1 / 0.9 / 0.8 curve
    rcut_line = next((a for a in anoms if a.startswith("[K1 METRIC AT M_rcut")), "")
    for sid, target in (("F30_I1_cf5_sc1_k1", cf5), ("F20_I0_cf0_sc0_k0", sq)):
        m = re.search(rf"{sid}\s+([\d.]+)/([\d.]+)/([\d.]+)", rcut_line)
        if m:
            target.setdefault("SC_MCD_CUT", {})["access"] = float(m.group(2))
            target.setdefault("SC_MCD_CUT20", {})["access"] = float(m.group(3))

    # Member-gates K8a/b/c for cf5 and SQ
    for sid, target in (("F30_I1_cf5_sc1_k1", cf5), ("F20_I0_cf0_sc0_k0", sq)):
        mg = next((a for a in anoms if a.startswith(f"[MEMBER-GATES {sid}]")), "")
        k8 = re.search(r"K8a ([\-\d.]+), K8b ([\-\d.]+), K8c ([\-\d.]+)", mg)
        if k8:
            target.setdefault("SC_MCD_CUT", {})["access_sd0"] = round(0.80 + float(k8.group(1)), 4)
            target.setdefault("SC_MCD_CUT20", {})["access_sd0"] = round(0.80 + float(k8.group(2)), 4)
            target.setdefault("SC_IDX_SUSPEND_CUT", {})["access_sd0"] = round(0.80 + float(k8.group(3)), 4)

    # DETAIL CLAIM lines for cf5
    for a in anoms:
        if "F30_I1_cf5_sc1_k1" not in a or not a.startswith("[DETAIL "):
            continue
        if "[DETAIL CLAIM-4]" in a:
            m2 = re.search(r"SC_CH2 J <= 0\.80 in \d+/\d+ seeds \(median ([\d.]+)\)", a)
            m3 = re.search(r"SC_CH3 J <= 0\.80 in \d+/\d+ seeds \(median ([\d.]+)\)", a)
            if m2:
                cf5.setdefault("SC_CH2", {})["J"] = float(m2.group(1))
            if m3:
                cf5.setdefault("SC_CH3", {})["J"] = float(m3.group(1))
        elif "[DETAIL CLAIM-10]" in a:
            ma = re.search(r"SC_ASSET FA p10/p25/median [\d.]+/[\d.]+/([\d.]+)", a)
            mv = re.search(r"SC_AVOID FA p10/p25/median [\d.]+/[\d.]+/([\d.]+)", a)
            if ma:
                cf5.setdefault("SC_ASSET", {})["FA"] = float(ma.group(1))
            if mv:
                cf5.setdefault("SC_AVOID", {})["FA"] = float(mv.group(1))
        elif "[DETAIL CLAIM-19]" in a:
            m = re.search(r"SC_IDX_SUSPEND_CUT access (\d+(?:\.\d+)?)", a)
            if m:
                cf5.setdefault("SC_IDX_SUSPEND_CUT", {})["access"] = float(m.group(1))
            sq_m = re.search(r"SQ (\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)", a)
            if sq_m:
                sq.setdefault("SC_IDX_SUSPEND_CUT", {})["access"] = float(sq_m.group(2))
        elif "[DETAIL CLAIM-23]" in a:
            m = re.search(r"access ([\d.]+)", a)
            if m:
                cf5.setdefault("SC_CHURN_HIGH", {})["access"] = float(m.group(1))
        elif "[DETAIL CLAIM-33]" in a:
            mn = re.search(r"SC_NO_BACKSTOP access ([\d.]+)", a)
            mr = re.search(r"SC_REPEAL access ([\d.]+)", a)
            if mn:
                cf5.setdefault("SC_NO_BACKSTOP", {})["access"] = float(mn.group(1))
            if mr:
                cf5.setdefault("SC_REPEAL", {})["access"] = float(mr.group(1))
        elif "[DETAIL CLAIM-38]" in a:
            m = re.search(r"SC_AUTH_CUT ([\d.]+)", a)
            if m:
                cf5.setdefault("SC_AUTH_CUT", {})["access"] = float(m.group(1))
        elif "[DETAIL CLAIM-43]" in a:
            m = re.search(r"access ([\d.]+)", a)
            if m:
                cf5.setdefault("SC_PLANNING", {})["access"] = float(m.group(1))

    # CLAIM-45(b) SC_MCD_CUT_SIG20 access_sd0 for cf5
    c45 = next((a for a in anoms if a.startswith("[CLAIM-45 ")), "")
    m45 = re.search(r"F30_I1_cf5_sc1_k1 ([\d.]+)", c45)
    if m45:
        cf5.setdefault("SC_MCD_CUT_SIG20", {})["access_sd0"] = float(m45.group(1))

    # SC_MCD_CUT_SIG20 and SC_IDX_SUSPEND for SQ (same as SC_MCD_CUT / SC_CENTRAL)
    sq_idx = next((a for a in anoms if a.startswith("[CH5]")), "")
    m_ch5 = re.search(r"SC_IDX_SUSPEND_CUT [\d.]+ / ([\d.]+)", sq_idx)
    if m_ch5:
        sq.setdefault("SC_IDX_SUSPEND_CUT", {})["access"] = float(m_ch5.group(1))
    return cf5, sq


def _parse_scenarios(sim6: dict[str, Any]) -> list[dict[str, Any]]:
    cf5_map, sq_map = _parse_cf5_and_sq_scenarios(sim6)
    rows: list[dict[str, Any]] = []
    pat = re.compile(
        r"\[HEAD-TO-HEAD H1 vs H2\]\s+([A-Z0-9_]+)(?:\s+\([^)]+\))?\s+\((\d+)\s+seeds\):\s*"
        r"H1\s+\S+\s+J(?:_ref)?\s+median\s+([\d.]+)\s+p90\s+[\d.]+,\s*O1\.\.O4\s+median\|p90\s+([\d.]+)\|[\d.]+/([\d.]+)\|[\d.]+/[\d.]+\|[\d.]+/[\d.]+\|[\d.]+;\s*"
        r"access\s+([\d.]+),\s*access_sd0\s+([\d.]+),\s*access_auth\s+[\d.]+,\s*Credit\s+([\d.]+),\s*FA\s+([\d.]+|nan)\s*\|\s*"
        r"H2\s+\S+\s+J(?:_ref)?\s+median\s+([\d.]+)\s+p90\s+[\d.]+,\s*O1\.\.O4\s+median\|p90\s+([\d.]+)\|[\d.]+/([\d.]+)\|[\d.]+/[\d.]+\|[\d.]+/[\d.]+\|[\d.]+;\s*"
        r"access\s+([\d.]+),\s*access_sd0\s+([\d.]+),\s*access_auth\s+[\d.]+,\s*Credit\s+([\d.]+),\s*FA\s+([\d.]+|nan)\s*\|\s*"
        r"paired median J(?:_ref)?\(H1\) - J(?:_ref)?\(H2\)\s+([\-\d.]+)\s+CI\s+\[([\-\d.]+),\s*([\-\d.]+)\],\s*seed share with H1 < H2\s+(\d+(?:\.\d+)?)"
    )
    for a in sim6["anomalies"]:
        if not a.startswith("[HEAD-TO-HEAD H1 vs H2]") or "summary:" in a:
            continue
        m = pat.match(a)
        if not m:
            raise ValueError(f"Failed to parse HEAD-TO-HEAD line: {a[:140]}")
        (
            sc, n_seeds, h1_j, h1_o1, h1_o2, h1_acc, h1_sd0, h1_cr, h1_fa,
            h2_j, h2_o1, h2_o2, h2_acc, h2_sd0, h2_cr, h2_fa,
            diff, ci_lo, ci_hi, h1_win
        ) = m.groups()
        ci_l, ci_h = float(ci_lo), float(ci_hi)
        if ci_h < 0:
            verdict = "H1 beats H2 (90% CI < 0)"
        elif ci_l > 0:
            verdict = "H2 beats H1 (90% CI > 0)"
        else:
            verdict = "Tie (90% CI crosses 0)"
        group = "rate_cut" if sc in RATE_CUT_SCENARIOS else ("fiscal" if sc in FISCAL_SCENARIOS else "core_stress")
        c5 = cf5_map.get(sc, {})
        sqd = sq_map.get(sc, {})
        rows.append(
            {
                "scenario": sc,
                "group": group,
                "n_seeds": int(n_seeds),
                "h1_J": float(h1_j),
                "h1_O1": float(h1_o1),
                "h1_O2": float(h1_o2),
                "h1_access": float(h1_acc),
                "h1_sd0": float(h1_sd0),
                "h1_credit": float(h1_cr),
                "h1_FA": None if h1_fa == "nan" else float(h1_fa),
                "cf5_J": c5.get("J"),
                "cf5_access": c5.get("access"),
                "cf5_sd0": c5.get("access_sd0"),
                "cf5_FA": c5.get("FA"),
                "h2_J": float(h2_j),
                "h2_O1": float(h2_o1),
                "h2_O2": float(h2_o2),
                "h2_access": float(h2_acc),
                "h2_sd0": float(h2_sd0),
                "h2_credit": float(h2_cr),
                "h2_FA": None if h2_fa == "nan" else float(h2_fa),
                "sq_J": sqd.get("J"),
                "sq_access": sqd.get("access"),
                "sq_sd0": sqd.get("access_sd0"),
                "diff": float(diff),
                "ci_lo": ci_l,
                "ci_hi": ci_h,
                "h1_win_share": float(h1_win),
                "verdict": verdict,
            }
        )
    return rows


def _extract_shock_mapping(rt5: dict[str, Any], rt6: dict[str, Any]) -> list[dict[str, Any]]:
    iter6_priority = {
        "objective_unmet_need_shadow_price_usd_per_hour": "Priority 1 in iter_006 audit (iter_007 blocker fix)",
        "objective_post_death_charge_rule": "Priority 2 in iter_006 audit (Duet's #12, iter_007 blocker fix)",
        "medicaid_authorized_hours_multiplier": "Priority 3 in iter_006 audit (iter_007 CLAIM-38 stress)",
    }
    rows = []
    for idx0, s in enumerate(rt5["next_iter_shocks"]):
        param = s["parameter"]
        is_j_fix = param in iter6_priority
        rows.append(
            {
                "idx0": idx0,
                "idx1": idx0 + 1,
                "parameter": param,
                "setting": f"multiplier={s['multiplier']}" if "multiplier" in s else str(s.get("value")),
                "onset": f"t={s['onset_step']}" if s.get("onset_step") is not None else "n/a",
                "is_j_fix": is_j_fix,
                "iter007_role": iter6_priority.get(param, "Integrated in iter_006" if idx0 in (0, 1, 4) else "Deferred"),
                "rationale": s.get("rationale", ""),
            }
        )
    return rows


def build_payload() -> dict[str, Any]:
    sim6 = json.loads((ITER6_DIR / "03_sim_results.json").read_text())
    rt6 = json.loads((ITER6_DIR / "04_redteam_audit.json").read_text())
    rt5 = json.loads(ITER5_RT.read_text())
    head_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()

    return {
        "meta": {
            "branch": branch,
            "head_sha": head_sha,
            "status": "unsealed_diagnostic_j_objective_fix_required",
            "n_runs": sim6["n_runs"],
            "invariants_passed": sim6["invariants_passed"],
            "spec_sha256": sim6["spec_sha256"][:16] + "...",
            "target_policy_id": rt6["target_policy_id"],
        },
        "members": _parse_members(sim6),
        "k1_sweep": _parse_k1_sweep(sim6),
        "scenarios": _parse_scenarios(sim6),
        "shock_mapping": _extract_shock_mapping(rt5, rt6),
        "ambiguities": SIM_AMBIGUITIES,
        "iter006_next_shocks": rt6["next_iter_shocks"],
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>iter_006 Diagnostic Report — Unsealed Policy &amp; 25-Scenario Tradeoff</title>
<style>
  :root {
    --bg: #0b1020; --surface: #121931; --surface-2: #182240; --border: #26335c;
    --text: #e6ecff; --muted: #98a6cc; --accent: #60a5fa; --cyan: #22d3ee;
    --green: #34d399; --amber: #fbbf24; --red: #f87171; --purple: #c084fc;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; line-height: 1.5; font-size: 13.5px; }
  .container { max-width: 1420px; margin: 0 auto; padding: 24px 24px 64px; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 14px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 20px; }
  h1 { margin: 0 0 6px; font-size: 22px; font-weight: 700; }
  h2 { margin: 28px 0 12px; font-size: 17px; font-weight: 650; }
  .subtitle { color: var(--muted); font-size: 13px; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 12px; }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin-bottom: 20px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
  .card.alert-red { border-color: rgba(248,113,113,0.55); background: linear-gradient(180deg, rgba(248,113,113,0.09), var(--surface)); }
  .card.alert-amber { border-color: rgba(251,191,36,0.5); background: linear-gradient(180deg, rgba(251,191,36,0.08), var(--surface)); }
  .kpi-label { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 4px; }
  .kpi-value { font-size: 18px; font-weight: 700; margin-bottom: 4px; }
  .kpi-sub { color: var(--muted); font-size: 12px; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; border: 1px solid transparent; white-space: nowrap; }
  .pill-ok { background: rgba(52,211,153,0.14); color: var(--green); border-color: rgba(52,211,153,0.35); }
  .pill-fail { background: rgba(248,113,113,0.14); color: var(--red); border-color: rgba(248,113,113,0.35); }
  .pill-warn { background: rgba(251,191,36,0.14); color: var(--amber); border-color: rgba(251,191,36,0.35); }
  .pill-info { background: rgba(96,165,250,0.14); color: var(--accent); border-color: rgba(96,165,250,0.35); }
  .pill-cyan { background: rgba(34,211,238,0.14); color: var(--cyan); border-color: rgba(34,211,238,0.35); }
  .toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }
  .btn { background: var(--surface-2); color: var(--muted); border: 1px solid var(--border); border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer; }
  .btn:hover { color: var(--text); border-color: var(--accent); }
  .btn.active { background: rgba(96,165,250,0.2); color: var(--text); border-color: var(--accent); }
  .search-input { background: var(--surface-2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 12px; font-size: 12px; min-width: 240px; margin-left: auto; }
  .table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 12px; background: var(--surface); margin-bottom: 16px; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid rgba(38,51,92,0.65); vertical-align: top; }
  th { background: var(--surface-2); color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; white-space: nowrap; }
  tr:hover td { background: rgba(96,165,250,0.05); }
  tr.highlight-row td { background: rgba(34,211,238,0.06); }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .chart-panel { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 14px; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }
  #tooltip { position: fixed; pointer-events: none; background: #090d1a; border: 1px solid var(--accent); border-radius: 8px; padding: 8px 10px; font-size: 12px; display: none; z-index: 50; max-width: 340px; }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>iter_006 Diagnostic Report (Unsealed — J-Objective Fix Required)</h1>
      <div class="subtitle">
        Branch <span class="mono" id="hdr-branch"></span> (<span class="mono" id="hdr-sha"></span>) &bull;
        10,710 runs &bull; <span class="mono">invariants_passed: true</span> &bull; Spec <span class="mono" id="hdr-spec"></span>
      </div>
    </div>
    <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
      <span class="pill pill-warn">status: unsealed_diagnostic_j_objective_fix_required</span>
      <span class="pill pill-ok">108/108 pytest passed</span>
      <span class="pill pill-fail">CLAIM-12 (91 viol.) &amp; CLAIM-38 (0/15) FAIL</span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="card alert-red">
      <div class="kpi-label">Feasibility &amp; Seal Gate</div>
      <div class="kpi-value" style="color:var(--red);">NO FEASIBLE POLICY</div>
      <div class="kpi-sub">0/15 R6 members pass at any K1 &theta; &isin; {0.85, 0.875, 0.90, 0.925}. Unsealed by CLAIM-12 (15/15 fail) &amp; CLAIM-38 J-clause (0/15 pass).</div>
    </div>
    <div class="card alert-amber">
      <div class="kpi-label">H1 (cf4) vs H2 (x_rec cf8)</div>
      <div class="kpi-value" style="color:var(--cyan);">H1 J=1.1557 vs H2 1.2063</div>
      <div class="kpi-sub">Paired J(H1)&minus;J(H2) = &minus;0.0679 (90% CI [&minus;0.0805, &minus;0.0554]); H1 wins in 24/25 scenarios (22 w/ CI &lt; 0), loses in SC_MCD_CUT20 (+0.086).</div>
    </div>
    <div class="card">
      <div class="kpi-label">K3 Earmark Bisection (p25 FA &ge; 1)</div>
      <div class="kpi-value">cf4 &tau;=0.00770 &bull; cf5 &tau;=0.00939</div>
      <div class="kpi-sub">14/14 &tau;&gt;0 members land in [1.0, 1.5], but target lower edge 1.0 (not 1.5); H1 is [FA-NONMONOTONE] on a 1.4% knife-edge.</div>
    </div>
    <div class="card">
      <div class="kpi-label">iter_007 Unblocking Scope</div>
      <div class="kpi-value">3 Exact iter_005 Keys</div>
      <div class="kpi-sub"><span class="mono">objective_unmet_need_shadow_price_usd_per_hour</span> (#4/[3]), <span class="mono">objective_post_death_charge_rule</span> (#12/[11]), <span class="mono">medicaid_authorized_hours_multiplier</span> (#3/[2]).</div>
    </div>
  </div>

  <h2>1. Core Spotlight (cf4, cf5, x_rec/H2, status_quo) &amp; K1 Threshold Sweep (0.850 &ndash; 0.925)</h2>
  <div class="toolbar" id="theta-controls">
    <span style="color:var(--muted); font-weight:600;">K1 Threshold &theta;:</span>
    <button class="btn" data-theta="0.850">0.850 (11/15 pass)</button>
    <button class="btn" data-theta="0.875">0.875 (11/15 pass)</button>
    <button class="btn active" data-theta="0.900">0.900 (9/15 pass)</button>
    <button class="btn" data-theta="0.925">0.925 (7/15 pass)</button>
    <button class="btn" id="toggle-members" style="margin-left:auto;">Show All 15 R6 Members</button>
  </div>
  <div class="chart-panel">
    <svg id="scatter-svg" viewBox="0 0 960 320" style="width:100%; height:auto; display:block;"></svg>
  </div>
  <div class="table-wrap">
    <table id="member-table">
      <thead>
        <tr>
          <th>M</th><th>Policy / Spotlight</th><th class="num">&tau;*</th><th class="num">P(&tau;*)</th>
          <th class="num">J (SC_CENTRAL)</th><th class="num">K1 Access</th><th class="num">sd0 (CENTRAL)</th>
          <th class="num">O2 ($/hh-mo)</th><th>K1(&theta;)</th><th>K1s</th><th>K3</th><th>K4</th>
          <th>K8 (a/b/c)</th><th>G12 (viol)</th><th>G38 (J)</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="table-wrap">
    <table id="sweep-table">
      <thead>
        <tr>
          <th>K1 Threshold &theta;</th><th>Feasible Set</th><th>Members Passing K1(&theta;)</th>
          <th class="num">K1-only Shadow Price &lambda;0 (J)</th><th class="num">Implied $/hh-mo</th><th>Cheapest K1(&theta;) Member</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>

  <h2>2. 25-Scenario Comparison: cf4 (H1, &tau;=0.00770), cf5 (&tau;=0.00939), x_rec (H2, &tau;=0.01126), status_quo</h2>
  <div class="chart-panel">
    <svg id="forest-svg" viewBox="0 0 960 460" style="width:100%; height:auto; display:block;"></svg>
  </div>
  <div class="toolbar" id="sc-filters">
    <button class="btn active" data-scfilter="all">All 25 Scenarios</button>
    <button class="btn" data-scfilter="h1win">H1 Beats H2 (CI &lt; 0: 22)</button>
    <button class="btn" data-scfilter="h1noci">H1 Loses / Ties (3)</button>
    <button class="btn" data-scfilter="rate_cut">Rate-Cut &amp; Auth Stress (6)</button>
    <button class="btn" data-scfilter="fiscal">Fiscal / Estate / Collusion (7)</button>
    <input type="text" id="sc-search" class="search-input" placeholder="Search scenario name..." />
  </div>
  <div class="table-wrap">
    <table id="sc-table">
      <thead>
        <tr>
          <th>Scenario</th><th class="num">Seeds</th>
          <th class="num">cf4 (H1) J</th><th class="num">cf4 Acc / sd0</th>
          <th class="num">cf5 J</th><th class="num">cf5 Acc / sd0</th>
          <th class="num">x_rec (H2) J</th><th class="num">H2 Acc / sd0</th>
          <th class="num">SQ J / Acc</th>
          <th class="num">J(H1)&minus;J(H2) [90% CI]</th><th class="num">H1 Win</th><th>Verdict</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>

  <h2>3. Exact iter_005 Shock Keys for iter_007 &amp; Confirmed sim_iter_006.py Ambiguities</h2>
  <div class="grid-2">
    <div class="table-wrap">
      <table id="shock-map-table">
        <thead>
          <tr><th>0-Idx / 1-Idx</th><th>Exact Parameter Key (iter_005)</th><th>Setting</th><th>iter_007 Status</th></tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
    <div class="table-wrap">
      <table id="ambig-table">
        <thead>
          <tr><th>#</th><th>Confirmed Ambiguity in sim_iter_006.py</th><th>Code Ref &amp; Impact</th></tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>
</div>
<div id="tooltip"></div>

<script>
const DATA = __PAYLOAD_JSON__;
const fmt = (v, d=4) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toFixed(d);
const pb = (v, cls) => `<span class="pill ${cls}">${v}</span>`;

document.getElementById("hdr-branch").textContent = DATA.meta.branch;
document.getElementById("hdr-sha").textContent = DATA.meta.head_sha;
document.getElementById("hdr-spec").textContent = DATA.meta.spec_sha256;

let activeTheta = "0.900";
let showAllMembers = false;

function renderMembers() {
  const rows = showAllMembers ? DATA.members : DATA.members.filter(m => m.is_spotlight);
  const gCls = s => s === "PASS" ? "pill-ok" : "pill-fail";
  document.querySelector("#member-table tbody").innerHTML = rows.map(m => {
    const label = m.spotlight ? `<b>${m.spotlight}</b><br><span class="mono" style="color:var(--muted)">${m.short_id}</span>` : `<span class="mono">${m.short_id}</span>`;
    const k1th = m.k1_by_theta[activeTheta] || "—";
    const k8str = `${m.K8} <span class="mono" style="color:var(--muted)">(${fmt(m.K8a,2)}/${fmt(m.K8b,2)}/${fmt(m.K8c,2)})</span>`;
    return `<tr class="${m.is_spotlight ? 'highlight-row' : ''}">
      <td class="mono">${m.member}</td>
      <td>${label}</td>
      <td class="num mono">${fmt(m.tau, 5)}</td>
      <td class="num mono">${fmt(m.P_tau, 4)}</td>
      <td class="num mono"><b>${fmt(m.J, 4)}</b></td>
      <td class="num mono">${fmt(m.access, 4)}</td>
      <td class="num mono">${fmt(m.access_sd0, 4)}</td>
      <td class="num mono">${m.O2 != null ? "$" + fmt(m.O2, 2) : "—"}</td>
      <td>${pb(k1th, gCls(k1th))}</td>
      <td>${pb(m.K1s, gCls(m.K1s))}</td>
      <td>${pb(m.K3, gCls(m.K3))}</td>
      <td>${pb(m.K4, gCls(m.K4))}</td>
      <td>${k8str}</td>
      <td>${pb(m.G12, gCls(m.G12))} <span class="mono">(${m.G12_viol})</span></td>
      <td>${pb(m.G38, gCls(m.G38))} <span class="mono">(${m.G38_j_seeds})</span></td>
    </tr>`;
  }).join("");
}

function renderScatter() {
  const svg = document.getElementById("scatter-svg");
  const W = 960, H = 320, pad = {l: 60, r: 28, t: 20, b: 44};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const xMin = 0.70, xMax = 0.98, yMin = 0.76, yMax = 1.28;
  const sx = x => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
  const sy = y => pad.t + ph - ((y - yMin) / (yMax - yMin)) * ph;
  let out = "";
  [0.72, 0.76, 0.80, 0.85, 0.875, 0.90, 0.925, 0.95].forEach(xv => {
    const x = sx(xv);
    out += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H-pad.b}" stroke="#233056"/>`;
    out += `<text x="${x}" y="${H-pad.b+16}" fill="#98a6cc" font-size="10.5" text-anchor="middle">${xv}</text>`;
  });
  [0.80, 0.90, 1.00, 1.10, 1.20].forEach(yv => {
    const y = sy(yv);
    out += `<line x1="${pad.l}" y1="${y}" x2="${W-pad.r}" y2="${y}" stroke="#233056"/>`;
    out += `<text x="${pad.l-8}" y="${y+4}" fill="#98a6cc" font-size="10.5" text-anchor="end">${yv.toFixed(2)}</text>`;
  });
  const xTh = sx(Number(activeTheta));
  out += `<line x1="${xTh}" y1="${pad.t}" x2="${xTh}" y2="${H-pad.b}" stroke="#f87171" stroke-dasharray="5,4" stroke-width="1.8"/>`;
  out += `<text x="${xTh+6}" y="${pad.t+14}" fill="#f87171" font-size="11" font-weight="700">K1 &theta; = ${activeTheta}</text>`;
  out += `<text x="${pad.l+pw/2}" y="${H-6}" fill="#cbd5f5" font-size="11.5" font-weight="600" text-anchor="middle">SC_CENTRAL medicaid_access_rate (K1)</text>`;
  out += `<text x="16" y="${pad.t+ph/2}" fill="#cbd5f5" font-size="11.5" font-weight="600" text-anchor="middle" transform="rotate(-90 16 ${pad.t+ph/2})">Score J (lower is better)</text>`;

  const pts = DATA.members.filter(m => m.J != null && m.access != null);
  pts.forEach((m, idx) => {
    const cx = sx(Math.max(xMin, Math.min(xMax, m.access)));
    const cy = sy(Math.max(yMin, Math.min(yMax, m.J)));
    const passTh = m.k1_by_theta[activeTheta] === "PASS";
    const col = m.short_id.startsWith("F20_") ? "#34d399" : (m.short_id === "F30_I1_cf4_sc1_k1" ? "#22d3ee" : (m.short_id === "F30_I1_cf5_sc1_k1" ? "#60a5fa" : (m.short_id === "F30_I0_cf8_sc1_k1" ? "#fbbf24" : (passTh ? "#c084fc" : "#64748b"))));
    const rad = m.is_spotlight ? 7.5 : 5;
    out += `<circle class="pt" data-i="${idx}" cx="${cx}" cy="${cy}" r="${rad}" fill="${col}" stroke="#0b1020" stroke-width="1.5" style="cursor:pointer"/>`;
    if (m.is_spotlight) {
      out += `<text x="${cx+9}" y="${cy+4}" fill="${col}" font-size="10.5" font-weight="700">${m.spotlight.split(" (")[0]}</text>`;
    }
  });
  svg.innerHTML = out;
  const tip = document.getElementById("tooltip");
  svg.querySelectorAll(".pt").forEach(el => {
    el.addEventListener("mousemove", e => {
      const m = pts[Number(el.dataset.i)];
      tip.style.display = "block";
      tip.style.left = (e.clientX + 14) + "px";
      tip.style.top = (e.clientY - 10) + "px";
      tip.innerHTML = `<div class="mono" style="font-weight:700;color:var(--cyan)">${m.short_id}</div>
        <div>J=${fmt(m.J,4)} &bull; K1 access=${fmt(m.access,4)} &bull; tau*=${fmt(m.tau,5)}</div>
        <div>K1(${activeTheta}): <b>${m.k1_by_theta[activeTheta]}</b> &bull; sd0=${fmt(m.access_sd0,4)}</div>`;
    });
    el.addEventListener("mouseleave", () => tip.style.display = "none");
  });
}

document.querySelectorAll("#theta-controls .btn[data-theta]").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#theta-controls .btn[data-theta]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeTheta = btn.dataset.theta;
    renderMembers();
    renderScatter();
  });
});
document.getElementById("toggle-members").addEventListener("click", e => {
  showAllMembers = !showAllMembers;
  e.target.textContent = showAllMembers ? "Show 4 Spotlight Policies" : "Show All 15 R6 Members";
  e.target.classList.toggle("active", showAllMembers);
  renderMembers();
});

document.querySelector("#sweep-table tbody").innerHTML = DATA.k1_sweep.map(r => `<tr>
  <td class="mono"><b>${r.theta}</b></td>
  <td>${pb("empty", "pill-fail")}</td>
  <td class="mono">${r.k1_passing}</td>
  <td class="num mono">${fmt(r.lambda0, 4)}</td>
  <td class="num mono">$${fmt(r.usd_phm, 1)}</td>
  <td class="mono">${r.best_k1_member}</td>
</tr>`).join("");

// --- 25-Scenario Forest SVG + Table ---
function renderForest() {
  const svg = document.getElementById("forest-svg");
  const W = 960, rowH = 16.5, pad = {l: 185, r: 90, t: 24, b: 30};
  const H = pad.t + pad.b + DATA.scenarios.length * rowH;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const xMin = -0.30, xMax = 0.25, pw = W - pad.l - pad.r;
  const sx = x => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
  let out = "";
  [-0.25, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20].forEach(xv => {
    const x = sx(xv);
    out += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H-pad.b}" stroke="${xv===0 ? '#f87171' : '#233056'}" stroke-width="${xv===0 ? 1.5 : 1}" ${xv===0 ? 'stroke-dasharray="4,3"' : ''}/>`;
    out += `<text x="${x}" y="${H-10}" fill="#98a6cc" font-size="10" text-anchor="middle">${xv.toFixed(2)}</text>`;
  });
  out += `<text x="${sx(0)}" y="14" fill="#cbd5f5" font-size="11" font-weight="600" text-anchor="middle">Paired J(H1 cf4) &minus; J(H2 x_rec) with 90% CI (&lt; 0 favors H1)</text>`;
  DATA.scenarios.forEach((s, i) => {
    const y = pad.t + i * rowH + rowH / 2;
    const col = s.ci_hi < 0 ? "#22d3ee" : (s.ci_lo > 0 ? "#f87171" : "#fbbf24");
    out += `<text x="${pad.l-8}" y="${y+3.5}" fill="#cbd5f5" font-size="10" font-family="monospace" text-anchor="end">${s.scenario}</text>`;
    out += `<line x1="${sx(s.ci_lo)}" y1="${y}" x2="${sx(s.ci_hi)}" y2="${y}" stroke="${col}" stroke-width="2"/>`;
    out += `<circle cx="${sx(s.diff)}" cy="${y}" r="3.5" fill="${col}"/>`;
    out += `<text x="${W-8}" y="${y+3.5}" fill="${col}" font-size="10" font-family="monospace" text-anchor="end">${s.diff >= 0 ? "+" : ""}${s.diff.toFixed(4)}</text>`;
  });
  svg.innerHTML = out;
}

let scFilter = "all", scSearch = "";
function renderScenarios() {
  const q = scSearch.toLowerCase();
  const rows = DATA.scenarios.filter(s => {
    if (scFilter === "h1win") return s.ci_hi < 0;
    if (scFilter === "h1noci") return s.ci_hi >= 0;
    if (scFilter === "rate_cut") return s.group === "rate_cut";
    if (scFilter === "fiscal") return s.group === "fiscal";
    return true;
  }).filter(s => !q || s.scenario.toLowerCase().includes(q));

  document.querySelector("#sc-table tbody").innerHTML = rows.map(s => {
    const vCls = s.ci_hi < 0 ? "pill-ok" : (s.ci_lo > 0 ? "pill-fail" : "pill-warn");
    const accSd = (a, sd) => `${fmt(a,3)} / ${fmt(sd,3)}`;
    const sqStr = (s.sq_J != null || s.sq_access != null) ? `${fmt(s.sq_J,2)} / ${fmt(s.sq_access,3)}` : "—";
    return `<tr>
      <td class="mono"><b>${s.scenario}</b></td>
      <td class="num mono">${s.n_seeds}</td>
      <td class="num mono">${fmt(s.h1_J, 4)}</td>
      <td class="num mono">${accSd(s.h1_access, s.h1_sd0)}</td>
      <td class="num mono">${fmt(s.cf5_J, 4)}</td>
      <td class="num mono">${accSd(s.cf5_access, s.cf5_sd0)}</td>
      <td class="num mono">${fmt(s.h2_J, 4)}</td>
      <td class="num mono">${accSd(s.h2_access, s.h2_sd0)}</td>
      <td class="num mono">${sqStr}</td>
      <td class="num mono">${s.diff >= 0 ? "+" : ""}${fmt(s.diff,4)} [${fmt(s.ci_lo,3)}, ${fmt(s.ci_hi,3)}]</td>
      <td class="num mono">${(s.h1_win_share * 100).toFixed(1)}%</td>
      <td>${pb(s.verdict, vCls)}</td>
    </tr>`;
  }).join("");
}

document.querySelectorAll("#sc-filters .btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#sc-filters .btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    scFilter = btn.dataset.scfilter;
    renderScenarios();
  });
});
document.getElementById("sc-search").addEventListener("input", e => { scSearch = e.target.value; renderScenarios(); });

document.querySelector("#shock-map-table tbody").innerHTML = DATA.shock_mapping.map(s => `<tr class="${s.is_j_fix ? 'highlight-row' : ''}">
  <td class="mono">[${s.idx0}] / #${s.idx1}</td>
  <td class="mono"><b>${s.parameter}</b></td>
  <td class="mono">${s.setting} (${s.onset})</td>
  <td>${s.is_j_fix ? pb(s.iter007_role, "pill-cyan") : s.iter007_role}</td>
</tr>`).join("");

document.querySelector("#ambig-table tbody").innerHTML = DATA.ambiguities.map(a => `<tr>
  <td class="mono"><b>${a.id}</b></td>
  <td><b>${a.title}</b></td>
  <td><div class="mono" style="color:var(--cyan);margin-bottom:3px">${a.code_ref}</div>${a.behavior}</td>
</tr>`).join("");

renderMembers();
renderScatter();
renderForest();
renderScenarios();
</script>
</body>
</html>
"""


def main() -> None:
    payload = build_payload()
    payload_json = json.dumps(payload, indent=2, allow_nan=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(html, encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size} bytes)")
    print(
        f"Summary: {len(payload['members'])} R6 members, {len(payload['k1_sweep'])} K1 thresholds, "
        f"{len(payload['scenarios'])} scenarios, {len(payload['shock_mapping'])} iter_005 shock keys"
    )


if __name__ == "__main__":
    main()
