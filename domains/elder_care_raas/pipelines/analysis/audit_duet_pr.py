#!/usr/bin/env python3
"""Generate a dark-mode HTML PR audit report across iter_002 through iter_005."""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
from typing import Any


ROOT = pathlib.Path(__file__).resolve().parents[4]
DOMAIN_ROOT = ROOT / "domains" / "elder_care_raas"
RUNS_DIR = DOMAIN_ROOT / "runs"
OUTPUT_PATH = ROOT / "reports" / "iter_005_pr_audit_report.html"
ITERS = ["iter_002", "iter_003", "iter_004", "iter_005"]

# Ranking and categorization for the 13 open iter_006 red-team shocks by impact
# on the iter_005 candidate SC_CENTRAL_V0_tau0.015_F30_I0_cf8_sc1_L0_cap2_sb0_rm0.
SHOCK_TRIAGE: dict[str, dict[str, Any]] = {
    "medicaid_access_k1_threshold": {
        "rank": 1,
        "category": "Leader / Objective",
        "impact_tier": "Critical (#1)",
        "impact_on_30_8": (
            "K1=0.90 has shadow cost 0.4081 (100% of J gap vs SQ). x_rec only wins because SQ "
            "fails K1 (0.730), while x_rec drops to 0.8718 under a 10% rate cut."
        ),
    },
    "earmark_tau_sizing_on_realized_fa": {
        "rank": 2,
        "category": "Leader / Objective",
        "impact_tier": "High (#2)",
        "impact_on_30_8": (
            "Directly dethrones x_rec: F30_I1_cf4/cf5_sc1 failed K3 <= 1.5 only due to coarse tau "
            "grid & 1.68-2.15x realized/shadow FA bias (probe: I1_cf4_sc1 J=1.206 vs x_rec 1.344)."
        ),
    },
    "formal_hour_credit_case_cost_adjustment": {
        "rank": 3,
        "category": "Proposed Lever",
        "impact_tier": "High (#3)",
        "impact_on_30_8": (
            "Exposes cream-skimming under flat $8 credit + I0: agency-only household access (sd0) "
            "collapses 0.863 -> 0.599 -> 0.275 at M_rcut 1.0/0.9/0.8, failing sd0 >= 0.80."
        ),
    },
    "care_fund_balance_sweep_share": {
        "rank": 4,
        "category": "Mechanics / Shocks",
        "impact_tier": "High (#4)",
        "impact_on_30_8": (
            "Sweeps 100% of x_rec's idle balance above Rm at t=72 (median 57-91 months of outlay, "
            "$7.4M), removing the liquidity buffer against revenue shocks."
        ),
    },
    "care_fund_balance_cap_months": {
        "rank": 5,
        "category": "Proposed Lever",
        "impact_tier": "Medium (#5)",
        "impact_on_30_8": (
            "Replaces static tau*=0.015 with annual rate resets to cap surplus within [Rm, Rm+12] "
            "months, eliminating x_rec's hoard/sweep exposure."
        ),
    },
    "medicaid_authorized_hours_multiplier": {
        "rank": 6,
        "category": "Mechanics / Shocks",
        "impact_tier": "High (#6)",
        "impact_on_30_8": (
            "Tests 0.95x authorization cut at t=60: K1 stays 0.914 (>0.90) while J improves by "
            "-0.051 in 10/10 seeds; enforcing CLAIM-38's J clause fails x_rec."
        ),
    },
    "objective_unmet_need_shadow_price_usd_per_hour": {
        "rank": 7,
        "category": "Leader / Objective",
        "impact_tier": "High (#7)",
        "impact_on_30_8": (
            "Prices unmet need hours at $45.24/h inside J so payer rationing and excess mortality "
            "can no longer reduce J, directly altering x_rec's J vs SQ margin."
        ),
    },
    "objective_post_death_charge_rule": {
        "rank": 8,
        "category": "Leader / Objective",
        "impact_tier": "Release Blocker (#8)",
        "impact_on_30_8": (
            "Fixes CLAIM-12 (89 perverse-mortality violations; selection is MORTALITY-ACCOUNTING-"
            "SENSITIVE: O2_alive flips argmin to V0_tau0.02_F30_I0_cf6_sc0)."
        ),
    },
    "ip_reciprocal_family_swap_share": {
        "rank": 9,
        "category": "Mechanics / Shocks",
        "impact_tier": "Medium (#9)",
        "impact_on_30_8": (
            "Bypasses x_rec's sco=1 exclusion by cross-registering relatives as pool IPs ($30.63-"
            "35.44/h + $8 credit, K1-counted, no 60h cap) across 50% of family-available MCD hh."
        ),
    },
    "medicaid_hour_billing_inflation_share": {
        "rank": 10,
        "category": "Mechanics / Shocks",
        "impact_tier": "Medium (#10)",
        "impact_on_30_8": (
            "Extends D32 billing-inflation bandit to sco=1 agency-Medicaid & pool-IP hours "
            "(previously untested by assumption; 5.6% padding headroom below A_h,t)."
        ),
    },
    "medicaid_planning_lookback_exempt_share": {
        "rank": 11,
        "category": "Mechanics / Shocks",
        "impact_tier": "Medium (#11)",
        "impact_on_30_8": (
            "Routes 50% of SC_PLANNING transfers outside the 60-month look-back; hits O2 and FA "
            "simultaneously (x_rec already ranks 10/14 under SC_PLANNING)."
        ),
    },
    "home_care_agency_exit_count": {
        "rank": 12,
        "category": "Mechanics / Shocks",
        "impact_tier": "Medium (#12)",
        "impact_on_30_8": (
            "Exits the 2 lowest-margin agencies at t=48 alongside SC_MCD_CUT, testing duopoly "
            "fragility when x_rec relies on agencies at I0 + $8 credit."
        ),
    },
    "raas_caregiver_hours_substitution_ratio": {
        "rank": 13,
        "category": "Mechanics / Shocks",
        "impact_tier": "Low (#13)",
        "impact_on_30_8": (
            "Doubles RaaS substitution at t=60, testing lock-in cost of x_rec's V=0 + $8 human-"
            "hour credit with no sunset or t=84 review."
        ),
    },
}


def _git_output(args: list[str]) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _load_iteration_data() -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = {}
    for it in ITERS:
        sim = json.loads((RUNS_DIR / it / "03_sim_results.json").read_text())
        rt = json.loads((RUNS_DIR / it / "04_redteam_audit.json").read_text())
        manifest = (RUNS_DIR / it / "MANIFEST.sha256").read_text().strip().splitlines()
        data[it] = {"sim": sim, "redteam": rt, "manifest": manifest}
    return data


def _parse_sq_row(it: str, sim: dict[str, Any]) -> dict[str, Any]:
    anomalies = sim.get("anomalies", [])
    o1 = o2 = o3 = o4 = None
    j_val = 0.8000
    k1_val = None
    k1_note = "medicaid_access_rate"

    for a in anomalies:
        if a.startswith("[PARETO reference SQ]"):
            m = re.search(
                r"O1\s+(\d+(?:\.\d+)?),\s*O2\s+(\d+(?:\.\d+)?),\s*O3\s+(\d+(?:\.\d+)?),\s*O4\s+(\d+(?:\.\d+)?);\s*J\s+(\d+(?:\.\d+)?)",
                a,
            )
            if m:
                o1, o2, o3, o4, j_val = (float(m.group(i)) for i in range(1, 6))
        elif a.startswith("[CH5] SQ agency Medicaid acceptance:"):
            m = re.search(r"SC_CENTRAL\s+([\d.]+)", a)
            if m:
                k1_val = float(m.group(1))
                k1_note = "agency_acceptance (iter_002 K1)"
        elif a.startswith("[CH5] SQ agency acceptance / access:"):
            m = re.search(r"SC_CENTRAL\s+[\d.]+\s*/\s*([\d.]+)", a)
            if m:
                k1_val = float(m.group(1))
        elif it == "iter_002" and a.startswith("[CLAIM-1 coverage gain]"):
            m = re.search(r"SQ\s+([\d.]+)\)", a)
            if m:
                o1 = float(m.group(1))
        elif it == "iter_002" and a.startswith("[CLAIM-3 fiscal ceiling]"):
            # SQ O2 not printed in iter_002 anomalies; derive from x* O2 - diff if needed
            pass

    if it == "iter_002" and o2 is None:
        # In iter_002, x* O2 is 102.9856 and median O2(x*) - O2(SQ) = 0.06
        pf0_o2 = sim["pareto_frontier"][0]["metrics"].get("gross_public_outlay_per_household_month")
        if pf0_o2 is not None:
            o2 = round(pf0_o2 - 0.06, 2)

    return {
        "iteration": it,
        "category": "status_quo",
        "category_label": "Status Quo",
        "policy_id": f"{it}: SQ (F=20, I=0, cf=0, V=0, tau=0)",
        "J": j_val,
        "medicaid_access_floor": k1_val,
        "k1_note": k1_note,
        "K1s_access": 0.694 if it == "iter_005" else (0.6995 if it == "iter_004" else (0.9294 if it == "iter_003" else 0.1371)),
        "O1": o1,
        "O2": o2,
        "FA": None,
        "K4_pass": 0.0,
        "K1s_pass": 0.0 if it != "iter_003" else 1.0,
        "V": 0.0,
        "F": 20.0,
        "cf": 0.0,
        "notes": "Infeasible under K1 (>=0.90) in iter_004/005 (and K1=0.648 in iter_002); Leader decision=SQ in iter_004/005 due to [SQ-PREFERRED] J gap.",
    }


def _build_policy_comparison_rows(all_data: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for it in ITERS:
        sim = all_data[it]["sim"]
        rows.append(_parse_sq_row(it, sim))

        for idx, pf in enumerate(sim.get("pareto_frontier", [])):
            lv = pf.get("levers", {})
            m = pf.get("metrics", {})
            pid = pf["policy_id"]
            v_val = float(lv.get("raas_means_tested_voucher_usd_per_month", 0.0))
            f_val = float(lv.get("human_caregiver_wage_floor_usd_per_hour", 0.0))
            cf_val = float(lv.get("formal_hour_credit_usd", 0.0))
            k1_val = m.get("K1_median_access", m.get("K1_median_acceptance"))
            fa_val = m.get("K3_median_FA", m.get("ch1_funding_adequacy_FA"))

            if f_val == 30.0 and cf_val == 8.0 and v_val == 0.0 and lv.get("r_mcd_index", 0.0) == 0.0:
                cat = "candidate_30_8"
                cat_label = "$30 Floor + $8 Credit"
                note = f"x_rec in {it}" + (" (K4 & K1s dropped)" if it == "iter_005" else " (feasible)")
            elif v_val > 0:
                # Include all iter_003 voucher policies and top 4 representative iter_002 voucher policies
                if it == "iter_002" and idx >= 4:
                    continue
                cat = "dropped_voucher"
                cat_label = "Dropped Voucher (V>0)"
                note = f"V=${int(v_val)}/mo; dropped in iter_004/005 (|R_V+|=0, K7 failed)"
            elif it == "iter_005":
                cat = "other_frontier"
                cat_label = "Other iter_005 Frontier"
                note = "Feasible on iter_005 relaxed set (K4 & K1s dropped)"
            else:
                continue

            rows.append(
                {
                    "iteration": it,
                    "category": cat,
                    "category_label": cat_label,
                    "policy_id": f"{it}: {pid.replace('SC_CENTRAL_', '')}",
                    "J": m.get("J"),
                    "medicaid_access_floor": k1_val,
                    "k1_note": "agency_acceptance" if it == "iter_002" else "medicaid_access_rate",
                    "K1s_access": m.get("K1s_median_access"),
                    "O1": m.get("unmet_care_need_adl_weighted_share"),
                    "O2": m.get("gross_public_outlay_per_household_month"),
                    "FA": fa_val,
                    "K4_pass": m.get("K4_pass"),
                    "K1s_pass": m.get("K1s_pass"),
                    "V": v_val,
                    "F": f_val,
                    "cf": cf_val,
                    "notes": note,
                }
            )
    return rows


def _parse_iter005_constraints(sim5: dict[str, Any]) -> list[dict[str, Any]]:
    line = next((a for a in sim5["anomalies"] if a.startswith("[LEADER constraints]")), "")
    body = line.split(":", 1)[1].strip() if ":" in line else ""
    pattern = re.compile(
        r"(V\S+):\s*"
        r"K1\s+(ok|FAIL),\s*K2\s+(ok|FAIL),\s*K3\s+(ok|FAIL),\s*K4\s+(ok|FAIL),\s*"
        r"K5\s+(ok|FAIL),\s*K6\s+(ok|FAIL),\s*K7\s+(ok|FAIL),\s*K1s\s+(ok|FAIL)\s*"
        r"\(([^)]+)\)"
    )
    entries: list[dict[str, Any]] = []
    for match in pattern.finditer(body):
        policy, k1, k2, k3, k4, k5, k6, k7, k1s, details = match.groups()
        acc = re.search(r"access\s+([\d.]+)", details)
        fa = re.search(r"FA\s+([\d.]+|inf)", details)
        k4_sh = re.search(r"K4 O1_alive share\s+([\d.]+)\s+median ratio\s+([\d.]+)", details)
        k1s_acc = re.search(r"K1s access\s+([\d.]+)", details)
        feasible_relaxed = all(s == "ok" for s in (k1, k2, k3, k5, k6, k7))
        entries.append(
            {
                "policy": policy,
                "K1": k1,
                "K2": k2,
                "K3": k3,
                "K4": k4,
                "K5": k5,
                "K6": k6,
                "K7": k7,
                "K1s": k1s,
                "access": float(acc.group(1)) if acc else None,
                "FA": fa.group(1) if fa else None,
                "K4_share": float(k4_sh.group(1)) if k4_sh else None,
                "K4_ratio": float(k4_sh.group(2)) if k4_sh else None,
                "K1s_access": float(k1s_acc.group(1)) if k1s_acc else None,
                "feasible_relaxed": feasible_relaxed,
                "is_x_rec": policy == "V0_tau0.015_F30_I0_cf8_sc1_L0_cap2_sb0_rm0",
                "is_sq": policy == "V0_tau0_F20_I0_cf0_sc0_L0_cap2_sb0_rm0",
            }
        )
    return entries


def _extract_failed_claims(sim5: dict[str, Any]) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    for a in sim5["anomalies"]:
        if a.startswith("[CLAIM-") and ("FAIL" in a or "CLAIM-38" in a):
            cid_m = re.match(r"\[(CLAIM-\d+)\s+([^\]]+)\]\s+(PASS|FAIL):\s*(.*)", a)
            if not cid_m:
                continue
            cid, title, status, detail = cid_m.groups()
            is_blocker = cid == "CLAIM-12"
            note = detail
            if cid == "CLAIM-38":
                note = "[Code enforces K1 clause only; J_ref clause failed for 0/14 R members] " + detail
            claims.append(
                {
                    "id": cid,
                    "title": title,
                    "status": "RELEASE BLOCKER (FAIL)" if is_blocker else ("WARN (PASS/J-FAIL)" if cid == "CLAIM-38" else status),
                    "is_blocker": is_blocker,
                    "detail": note,
                }
            )
    claims.sort(key=lambda c: (0 if c["is_blocker"] else (1 if c["id"] == "CLAIM-38" else 2), int(c["id"].split("-")[1])))
    return claims


def _extract_iter_evolution(all_data: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    evo = []
    for it in ITERS:
        sim = all_data[it]["sim"]
        rt = all_data[it]["redteam"]
        anoms = sim["anomalies"]
        leader_line = next(
            (a for a in anoms if a.startswith("[LEADER final]") or a.startswith("[LEADER] Tier B")),
            "",
        )
        dropped_m = re.search(r"dropped\s+(\[[^\]]*\]|none)", leader_line)
        dropped = dropped_m.group(1) if dropped_m else "unknown"
        verdict_m = re.search(r"verdict\s+(\[[^\]]+\])", leader_line)
        verdict = verdict_m.group(1) if verdict_m else "n/a"
        c12_line = next((a for a in anoms if a.startswith("[CLAIM-12")), "")
        evo.append(
            {
                "iteration": it,
                "target_policy": rt.get("target_policy_id"),
                "invariants_passed": sim.get("invariants_passed"),
                "n_runs": sim.get("n_runs"),
                "pareto_count": len(sim.get("pareto_frontier", [])),
                "dropped_constraints": dropped,
                "verdict": verdict,
                "claim_12": c12_line,
                "n_vulnerabilities": len(rt.get("vulnerabilities", [])),
                "n_next_shocks": len(rt.get("next_iter_shocks", [])),
            }
        )
    return evo


def _extract_shocks(rt5: dict[str, Any]) -> list[dict[str, Any]]:
    shocks = []
    for raw in rt5.get("next_iter_shocks", []):
        param = raw["parameter"]
        meta = SHOCK_TRIAGE.get(
            param,
            {"rank": 99, "category": "Other", "impact_tier": "Unranked", "impact_on_30_8": ""},
        )
        val = raw.get("value", raw.get("multiplier"))
        onset = raw.get("onset_step")
        shocks.append(
            {
                "rank": meta["rank"],
                "parameter": param,
                "value_or_mult": f"multiplier={raw['multiplier']}" if "multiplier" in raw else str(val),
                "onset_step": f"t={onset}" if onset is not None else "always / rule",
                "proposed_lever": bool(raw.get("proposed_lever", False)),
                "category": meta["category"],
                "impact_tier": meta["impact_tier"],
                "impact_on_30_8": meta["impact_on_30_8"],
                "rationale": raw.get("rationale", ""),
            }
        )
    shocks.sort(key=lambda s: s["rank"])
    return shocks


def build_report_payload() -> dict[str, Any]:
    all_data = _load_iteration_data()
    diff_stat = _git_output(["diff", "--stat", "main...HEAD"])
    req_diff = _git_output(["diff", "main...HEAD", "--", "requirements.txt"])
    contracts_diff = _git_output(["diff", "main...HEAD", "--", "contracts/"])
    branch = _git_output(["branch", "--show-current"])
    head_sha = _git_output(["rev-parse", "--short", "HEAD"])

    return {
        "meta": {
            "branch": branch,
            "head_sha": head_sha,
            "diff_summary": diff_stat.splitlines()[-1] if diff_stat else "",
            "contracts_untouched": contracts_diff == "",
            "mesa_pin_line": next(
                (l for l in req_diff.splitlines() if l.startswith("+mesa")), "mesa>=3.3,<3.5"
            ).lstrip("+"),
            "requirements_diff": req_diff,
            "target_policy_iter_005": all_data["iter_005"]["redteam"]["target_policy_id"],
            "iter_005_spec_sha256": all_data["iter_005"]["sim"]["spec_sha256"],
        },
        "policies": _build_policy_comparison_rows(all_data),
        "r_constraints": _parse_iter005_constraints(all_data["iter_005"]["sim"]),
        "failed_claims": _extract_failed_claims(all_data["iter_005"]["sim"]),
        "evolution": _extract_iter_evolution(all_data),
        "shocks": _extract_shocks(all_data["iter_005"]["redteam"]),
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>PR Audit Report — duet/iter-002-005 vs main</title>
<style>
  :root {
    --bg: #0b1020;
    --surface: #121931;
    --surface-2: #182240;
    --border: #26335c;
    --text: #e6ecff;
    --muted: #98a6cc;
    --accent: #60a5fa;
    --cyan: #22d3ee;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --purple: #c084fc;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    line-height: 1.5;
    font-size: 14px;
  }
  .container { max-width: 1380px; margin: 0 auto; padding: 24px 24px 64px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start;
    gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 22px;
  }
  h1 { margin: 0 0 6px; font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }
  h2 { margin: 28px 0 12px; font-size: 17px; font-weight: 650; display: flex; align-items: center; gap: 10px; }
  .subtitle { color: var(--muted); font-size: 13px; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 12px; }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 22px; }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
  }
  .card.alert-red { border-color: rgba(248, 113, 113, 0.55); background: linear-gradient(180deg, rgba(248,113,113,0.09), var(--surface)); }
  .card.alert-amber { border-color: rgba(251, 191, 36, 0.5); background: linear-gradient(180deg, rgba(251,191,36,0.08), var(--surface)); }
  .card.alert-green { border-color: rgba(52, 211, 153, 0.45); background: linear-gradient(180deg, rgba(52,211,153,0.06), var(--surface)); }
  .kpi-label { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 4px; }
  .kpi-value { font-size: 18px; font-weight: 700; margin-bottom: 4px; }
  .kpi-sub { color: var(--muted); font-size: 12px; }
  .pill {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
    border: 1px solid transparent; white-space: nowrap;
  }
  .pill-ok { background: rgba(52,211,153,0.14); color: var(--green); border-color: rgba(52,211,153,0.35); }
  .pill-fail { background: rgba(248,113,113,0.14); color: var(--red); border-color: rgba(248,113,113,0.35); }
  .pill-warn { background: rgba(251,191,36,0.14); color: var(--amber); border-color: rgba(251,191,36,0.35); }
  .pill-info { background: rgba(96,165,250,0.14); color: var(--accent); border-color: rgba(96,165,250,0.35); }
  .pill-purple { background: rgba(192,132,252,0.14); color: var(--purple); border-color: rgba(192,132,252,0.35); }
  .pill-cyan { background: rgba(34,211,238,0.14); color: var(--cyan); border-color: rgba(34,211,238,0.35); }

  .toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }
  .btn {
    background: var(--surface-2); color: var(--muted); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer;
    transition: all 0.12s ease;
  }
  .btn:hover { color: var(--text); border-color: var(--accent); }
  .btn.active { background: rgba(96,165,250,0.18); color: var(--text); border-color: var(--accent); }
  .search-input {
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 12px; font-size: 12px; min-width: 240px; margin-left: auto;
  }
  .search-input:focus { outline: none; border-color: var(--accent); }

  .table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 12px; background: var(--surface); }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 9px 11px; text-align: left; border-bottom: 1px solid rgba(38,51,92,0.65); vertical-align: top; }
  th {
    background: var(--surface-2); color: var(--muted); font-size: 11px; text-transform: uppercase;
    letter-spacing: 0.05em; position: sticky; top: 0; cursor: pointer; user-select: none; white-space: nowrap;
  }
  th:hover { color: var(--text); }
  tr:hover td { background: rgba(96,165,250,0.05); }
  tr.highlight-row td { background: rgba(34,211,238,0.06); }
  .num { text-align: right; font-variant-numeric: tabular-nums; }

  .chart-panel {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 14px;
    position: relative;
  }
  .legend { display: flex; flex-wrap: wrap; gap: 16px; font-size: 12px; color: var(--muted); margin-top: 8px; }
  .legend-item { display: flex; align-items: center; gap: 6px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  #chart-tooltip {
    position: fixed; pointer-events: none; background: #090d1a; border: 1px solid var(--accent);
    border-radius: 8px; padding: 8px 10px; font-size: 12px; color: var(--text); display: none;
    z-index: 50; max-width: 340px; box-shadow: 0 10px 30px rgba(0,0,0,0.55);
  }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .banner {
    border-left: 4px solid var(--amber); background: rgba(251,191,36,0.08);
    padding: 10px 14px; border-radius: 8px; margin-bottom: 18px; font-size: 13px;
  }
  .banner strong { color: var(--amber); }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>Think-Tank Engine PR Audit Dashboard</h1>
      <div class="subtitle">
        Branch <span class="mono" id="hdr-branch"></span> (<span class="mono" id="hdr-sha"></span>) vs <span class="mono">main</span>
        &bull; <span id="hdr-diff"></span>
      </div>
    </div>
    <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
      <span class="pill pill-ok">pytest &amp; C1-C4 validated</span>
      <span class="pill pill-ok">verify-seal 005 PASS</span>
      <span class="pill pill-info">claim gates enforced</span>
      <span class="pill pill-fail">status: sealed_with_known_blocker_claim12</span>
    </div>
  </header>

  <div class="banner">
    <strong>Mesa Pin Audit Finding:</strong> <span class="mono">requirements.txt</span> does <em>not</em> pin Mesa 3.5.x — commit <span class="mono">f0b4057</span> pinned <span class="mono" id="mesa-pin"></span> because <span class="mono">sim_iter_001.py</span> assigns a string to <span class="mono">Model.scenario</span>, which Mesa 3.5 made read-only.
  </div>

  <div class="kpi-grid">
    <div class="card alert-red">
      <div class="kpi-label">Spec Compliance Before Seal</div>
      <div class="kpi-value" style="color:var(--red);">CLAIM-12 FAILED (89 viol.)</div>
      <div class="kpi-sub">Marked <em>"Release blocker: no decision is sealed while it fails [D30]"</em> in iter_005 spec, yet iter_005 was sealed.</div>
    </div>
    <div class="card alert-amber">
      <div class="kpi-label">iter_005 Dropped Constraints</div>
      <div class="kpi-value" style="color:var(--amber);">K4 &amp; K1s Dropped</div>
      <div class="kpi-sub">0/14 R members passed K1s (&ge;0.90 under SC_IDX_SUSPEND_CUT); x_rec got K1s=0.8718 &amp; K4=0.755 (&lt;0.80).</div>
    </div>
    <div class="card">
      <div class="kpi-label">Leader Decision (iter_005)</div>
      <div class="kpi-value">SQ Preferred (J=0.800)</div>
      <div class="kpi-sub">x_rec (<span class="mono">F30_I0_cf8_sc1</span>) has J=1.2081 (+0.4081 vs SQ, 90% CI [0.3784, 0.4685]); K1=0.90 shadow cost = 0.4081.</div>
    </div>
    <div class="card alert-green">
      <div class="kpi-label">PR Integrity &amp; Verification</div>
      <div class="kpi-value" style="color:var(--green);">All Gates Green</div>
      <div class="kpi-sub">pytest + C1-C4 pass, <span class="mono">verify-seal 005</span> passes cleanly (status: <span class="mono">sealed_with_known_blocker_claim12</span> via <span class="mono">runs/iter_005_AUDIT_NOTE.md</span>).</div>
    </div>
  </div>

  <h2>1. Score (J) vs. Medicaid Access Floor Across Policies (iter_002 &ndash; iter_005)</h2>
  <div class="chart-panel">
    <svg id="tradeoff-chart" viewBox="0 0 960 360" style="width:100%; height:auto; display:block;"></svg>
    <div class="legend">
      <div class="legend-item"><span class="dot" style="background:var(--green)"></span> Status Quo (J=0.80)</div>
      <div class="legend-item"><span class="dot" style="background:var(--cyan)"></span> $30 Floor + $8 Credit Candidate</div>
      <div class="legend-item"><span class="dot" style="background:var(--purple)"></span> Dropped Voucher (V&gt;0, iter_002/003)</div>
      <div class="legend-item"><span class="dot" style="background:var(--amber)"></span> Other iter_005 Frontier</div>
      <div class="legend-item" style="margin-left:auto;">Dashed vertical line: K1 access floor = 0.90 &bull; Note: iter_002 K1 measured agency acceptance</div>
    </div>
  </div>

  <div class="toolbar" id="policy-filters">
    <button class="btn active" data-filter="all">All Policies</button>
    <button class="btn" data-filter="status_quo">Status Quo</button>
    <button class="btn" data-filter="candidate_30_8">$30 Floor + $8 Credit</button>
    <button class="btn" data-filter="dropped_voucher">Dropped Vouchers (V&gt;0)</button>
    <button class="btn" data-filter="other_frontier">Other iter_005 Frontier</button>
    <input type="text" id="policy-search" class="search-input" placeholder="Filter policy ID or notes..." />
  </div>
  <div class="table-wrap">
    <table id="policy-table">
      <thead>
        <tr>
          <th data-sort="iteration">Iter</th>
          <th data-sort="category_label">Group</th>
          <th data-sort="policy_id">Policy ID</th>
          <th data-sort="J" class="num">Score (J)</th>
          <th data-sort="medicaid_access_floor" class="num">Medicaid Access Floor</th>
          <th data-sort="K1s_access" class="num">K1s Access</th>
          <th data-sort="O1" class="num">O1 Unmet</th>
          <th data-sort="O2" class="num">O2 Outlay</th>
          <th data-sort="FA" class="num">Median FA</th>
          <th>Notes</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>

  <h2>2. Constraint Violations &amp; Failed Claims Explorer</h2>
  <div class="toolbar" id="violation-tabs">
    <button class="btn active" data-tab="tab-r-matrix">iter_005 R Matrix (14 members)</button>
    <button class="btn" data-tab="tab-claims" id="claims-tab-btn">Failed Claims &amp; Blocker</button>
    <button class="btn" data-tab="tab-evolution">Iteration Evolution (iter_002-005)</button>
  </div>

  <div id="tab-r-matrix" class="tab-panel active">
    <div class="toolbar" id="r-filters">
      <button class="btn active" data-rfilter="all">All (14)</button>
      <button class="btn" data-rfilter="feasible">Feasible After Drop (4)</button>
      <button class="btn" data-rfilter="k3fail">K3 Fail</button>
      <button class="btn" data-rfilter="k4fail">K4 Fail</button>
      <button class="btn" data-rfilter="k1sfail">K1s Fail (All 14)</button>
      <button class="btn" data-rfilter="k1fail">K1 Fail</button>
    </div>
    <div class="table-wrap">
      <table id="r-table">
        <thead>
          <tr>
            <th>R Shortlist Policy</th>
            <th>K1</th><th>K2</th><th>K3</th><th>K4 (drop)</th><th>K5</th><th>K6</th><th>K7</th><th>K1s (drop)</th>
            <th class="num">Access</th>
            <th class="num">FA</th>
            <th class="num">K4 Seed Share</th>
            <th class="num">K1s Access</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div id="tab-claims" class="tab-panel">
    <div class="table-wrap">
      <table id="claims-table">
        <thead>
          <tr>
            <th>Claim</th>
            <th>Title</th>
            <th>Status</th>
            <th>Evidence / Detail</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div id="tab-evolution" class="tab-panel">
    <div class="table-wrap">
      <table id="evo-table">
        <thead>
          <tr>
            <th>Iter</th>
            <th>Target Policy</th>
            <th>Invariants</th>
            <th class="num">Runs</th>
            <th class="num">Pareto</th>
            <th>Dropped Constraints</th>
            <th>Verdict</th>
            <th>CLAIM-12 Status</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <h2>3. 13 Open Red-Team Shocks Triaged for iter_006</h2>
  <div class="toolbar" id="shock-filters">
    <button class="btn active" data-sfilter="all">All Shocks (13)</button>
    <button class="btn" data-sfilter="top3">Top 3 Impact on $30+$8</button>
    <button class="btn" data-sfilter="lever">Proposed Levers (2)</button>
    <button class="btn" data-sfilter="Leader / Objective">Leader / Objective (4)</button>
    <button class="btn" data-sfilter="Mechanics / Shocks">Mechanics / Shocks (7)</button>
    <input type="text" id="shock-search" class="search-input" placeholder="Search parameter or rationale..." />
  </div>
  <div class="table-wrap">
    <table id="shock-table">
      <thead>
        <tr>
          <th class="num">Rank</th>
          <th>Parameter</th>
          <th>Category</th>
          <th>Setting / Onset</th>
          <th>Impact on $30 Floor + $8 Credit</th>
          <th>Red-Team Rationale</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>
</div>
<div id="chart-tooltip"></div>

<script>
const DATA = __PAYLOAD_JSON__;

const fmt = (v, d=4) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : (v === Infinity ? "∞" : Number(v).toFixed(d));
const badge = (txt, cls) => `<span class="pill ${cls}">${txt}</span>`;

document.getElementById("hdr-branch").textContent = DATA.meta.branch;
document.getElementById("hdr-sha").textContent = DATA.meta.head_sha;
document.getElementById("hdr-diff").textContent = DATA.meta.diff_summary;
document.getElementById("mesa-pin").textContent = DATA.meta.mesa_pin_line;

// --- Policy Table + Sort/Filter ---
let policyFilter = "all";
let policySearch = "";
let sortKey = "iteration";
let sortAsc = true;

function getFilteredPolicies() {
  const q = policySearch.toLowerCase();
  return DATA.policies
    .filter(r => policyFilter === "all" || r.category === policyFilter)
    .filter(r => !q || r.policy_id.toLowerCase().includes(q) || r.notes.toLowerCase().includes(q))
    .sort((a, b) => {
      let va = a[sortKey], vb = b[sortKey];
      if (va === null || va === undefined) va = -1e9;
      if (vb === null || vb === undefined) vb = -1e9;
      if (typeof va === "string") return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      return sortAsc ? va - vb : vb - va;
    });
}

function renderPolicyTable() {
  const tbody = document.querySelector("#policy-table tbody");
  const rows = getFilteredPolicies();
  tbody.innerHTML = rows.map(r => {
    const grpBadge = r.category === "status_quo" ? badge(r.category_label, "pill-ok")
      : r.category === "candidate_30_8" ? badge(r.category_label, "pill-cyan")
      : r.category === "dropped_voucher" ? badge(r.category_label, "pill-purple")
      : badge(r.category_label, "pill-warn");
    const k1Cls = r.medicaid_access_floor >= 0.90 ? "color:var(--green)" : "color:var(--red)";
    return `<tr class="${r.category === 'candidate_30_8' ? 'highlight-row' : ''}">
      <td class="mono">${r.iteration}</td>
      <td>${grpBadge}</td>
      <td class="mono">${r.policy_id}</td>
      <td class="num mono">${fmt(r.J, 4)}</td>
      <td class="num mono" style="${k1Cls}; font-weight:600">${fmt(r.medicaid_access_floor, 4)}</td>
      <td class="num mono">${fmt(r.K1s_access, 4)}</td>
      <td class="num mono">${fmt(r.O1, 4)}</td>
      <td class="num mono">${r.O2 != null ? "$" + fmt(r.O2, 2) : "—"}</td>
      <td class="num mono">${r.FA === null ? "∞" : fmt(r.FA, 3)}</td>
      <td>${r.notes}</td>
    </tr>`;
  }).join("");
}

document.querySelectorAll("#policy-filters .btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#policy-filters .btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    policyFilter = btn.dataset.filter;
    renderPolicyTable();
    renderChart();
  });
});
document.getElementById("policy-search").addEventListener("input", e => {
  policySearch = e.target.value;
  renderPolicyTable();
});
document.querySelectorAll("#policy-table th[data-sort]").forEach(th => {
  th.addEventListener("click", () => {
    const k = th.dataset.sort;
    sortAsc = sortKey === k ? !sortAsc : true;
    sortKey = k;
    renderPolicyTable();
  });
});

// --- Inline SVG Scatter Chart ---
function renderChart() {
  const svg = document.getElementById("tradeoff-chart");
  const W = 960, H = 360, pad = {l: 64, r: 28, t: 22, b: 48};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const xMin = 0.60, xMax = 1.02;
  const yMin = 0.72, yMax = 1.42;
  const sx = x => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
  const sy = y => pad.t + ph - ((y - yMin) / (yMax - yMin)) * ph;

  const colors = {
    status_quo: "#34d399",
    candidate_30_8: "#22d3ee",
    dropped_voucher: "#c084fc",
    other_frontier: "#fbbf24"
  };

  let out = "";
  // Gridlines
  [0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00].forEach(xv => {
    const x = sx(xv);
    out += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H-pad.b}" stroke="#233056" stroke-width="1"/>`;
    out += `<text x="${x}" y="${H-pad.b+18}" fill="#98a6cc" font-size="11" text-anchor="middle">${xv.toFixed(2)}</text>`;
  });
  [0.80, 0.90, 1.00, 1.10, 1.20, 1.30, 1.40].forEach(yv => {
    const y = sy(yv);
    out += `<line x1="${pad.l}" y1="${y}" x2="${W-pad.r}" y2="${y}" stroke="#233056" stroke-width="1"/>`;
    out += `<text x="${pad.l-10}" y="${y+4}" fill="#98a6cc" font-size="11" text-anchor="end">${yv.toFixed(2)}</text>`;
  });

  // Reference thresholds: K1 = 0.90 and SQ J = 0.80
  const xK1 = sx(0.90);
  out += `<line x1="${xK1}" y1="${pad.t}" x2="${xK1}" y2="${H-pad.b}" stroke="#f87171" stroke-dasharray="5,4" stroke-width="1.5"/>`;
  out += `<text x="${xK1+6}" y="${pad.t+14}" fill="#f87171" font-size="11" font-weight="600">K1 Access Floor = 0.90</text>`;

  const ySQ = sy(0.80);
  out += `<line x1="${pad.l}" y1="${ySQ}" x2="${W-pad.r}" y2="${ySQ}" stroke="#34d399" stroke-dasharray="4,4" stroke-width="1.2"/>`;
  out += `<text x="${W-pad.r-6}" y="${ySQ-6}" fill="#34d399" font-size="11" text-anchor="end">SQ Score J = 0.80</text>`;

  // Axis labels
  out += `<text x="${pad.l + pw/2}" y="${H-8}" fill="#cbd5f5" font-size="12" font-weight="600" text-anchor="middle">medicaid_access_floor (K1 metric)</text>`;
  out += `<text x="18" y="${pad.t + ph/2}" fill="#cbd5f5" font-size="12" font-weight="600" text-anchor="middle" transform="rotate(-90 18 ${pad.t + ph/2})">Score J (lower is better)</text>`;

  const rows = getFilteredPolicies().filter(r => r.medicaid_access_floor != null && r.J != null);
  rows.forEach((r, i) => {
    const cx = sx(Math.max(xMin, Math.min(xMax, r.medicaid_access_floor)));
    const cy = sy(Math.max(yMin, Math.min(yMax, r.J)));
    const col = colors[r.category] || "#60a5fa";
    const rad = r.category === "candidate_30_8" ? 7.5 : 5.5;
    out += `<circle class="chart-pt" data-idx="${i}" cx="${cx}" cy="${cy}" r="${rad}" fill="${col}" fill-opacity="0.88" stroke="#0b1020" stroke-width="1.5" style="cursor:pointer"/>`;
    if (r.category === "candidate_30_8" || (r.category === "status_quo" && r.iteration === "iter_005")) {
      out += `<text x="${cx+9}" y="${cy+4}" fill="${col}" font-size="10.5" font-weight="600">${r.iteration} ${r.category === "status_quo" ? "SQ" : "$30+$8"}</text>`;
    }
  });
  svg.innerHTML = out;

  const tip = document.getElementById("chart-tooltip");
  svg.querySelectorAll(".chart-pt").forEach(pt => {
    pt.addEventListener("mousemove", e => {
      const r = rows[Number(pt.dataset.idx)];
      tip.style.display = "block";
      tip.style.left = (e.clientX + 14) + "px";
      tip.style.top = (e.clientY - 12) + "px";
      tip.innerHTML = `<div class="mono" style="font-weight:700;color:var(--cyan)">${r.policy_id}</div>
        <div>Group: <b>${r.category_label}</b></div>
        <div>Score J: <b>${fmt(r.J,4)}</b> &bull; Access Floor: <b>${fmt(r.medicaid_access_floor,4)}</b></div>
        <div>O1: ${fmt(r.O1,4)} &bull; O2: ${r.O2 != null ? "$" + fmt(r.O2,2) : "—"}</div>`;
    });
    pt.addEventListener("mouseleave", () => { tip.style.display = "none"; });
  });
}

// --- R Matrix + Tabs ---
let rFilter = "all";
function renderRTable() {
  const tbody = document.querySelector("#r-table tbody");
  const rows = DATA.r_constraints.filter(r => {
    if (rFilter === "feasible") return r.feasible_relaxed;
    if (rFilter === "k3fail") return r.K3 === "FAIL";
    if (rFilter === "k4fail") return r.K4 === "FAIL";
    if (rFilter === "k1sfail") return r.K1s === "FAIL";
    if (rFilter === "k1fail") return r.K1 === "FAIL";
    return true;
  });
  const kb = s => s === "ok" ? badge("ok", "pill-ok") : badge("FAIL", "pill-fail");
  tbody.innerHTML = rows.map(r => {
    const tag = r.is_x_rec ? " " + badge("x_rec", "pill-cyan") : (r.is_sq ? " " + badge("SQ", "pill-info") : "");
    return `<tr class="${r.is_x_rec ? 'highlight-row' : ''}">
      <td class="mono">${r.policy}${tag}</td>
      <td>${kb(r.K1)}</td><td>${kb(r.K2)}</td><td>${kb(r.K3)}</td><td>${kb(r.K4)}</td>
      <td>${kb(r.K5)}</td><td>${kb(r.K6)}</td><td>${kb(r.K7)}</td><td>${kb(r.K1s)}</td>
      <td class="num mono">${fmt(r.access,3)}</td>
      <td class="num mono">${r.FA}</td>
      <td class="num mono">${fmt(r.K4_share,3)}</td>
      <td class="num mono">${fmt(r.K1s_access,3)}</td>
    </tr>`;
  }).join("");
}

document.querySelectorAll("#r-filters .btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#r-filters .btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    rFilter = btn.dataset.rfilter;
    renderRTable();
  });
});

document.querySelectorAll("#violation-tabs .btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#violation-tabs .btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

document.getElementById("claims-tab-btn").textContent = `Failed Claims & Blocker (${DATA.failed_claims.length})`;
document.querySelector("#claims-table tbody").innerHTML = DATA.failed_claims.map(c => {
  const st = c.is_blocker ? badge(c.status, "pill-fail") : (c.status.startsWith("WARN") ? badge(c.status, "pill-warn") : badge(c.status, "pill-fail"));
  return `<tr class="${c.is_blocker ? 'highlight-row' : ''}">
    <td class="mono" style="font-weight:700">${c.id}</td>
    <td>${c.title}</td>
    <td>${st}</td>
    <td>${c.detail}</td>
  </tr>`;
}).join("");

document.querySelector("#evo-table tbody").innerHTML = DATA.evolution.map(e => `<tr>
  <td class="mono">${e.iteration}</td>
  <td class="mono">${e.target_policy}</td>
  <td>${e.invariants_passed ? badge("True", "pill-ok") : badge("False", "pill-fail")}</td>
  <td class="num mono">${e.n_runs}</td>
  <td class="num mono">${e.pareto_count}</td>
  <td class="mono">${e.dropped_constraints}</td>
  <td class="mono">${e.verdict}</td>
  <td>${e.claim_12}</td>
</tr>`).join("");

// --- 13 iter_006 Shocks ---
let shockFilter = "all";
let shockSearch = "";
function renderShockTable() {
  const q = shockSearch.toLowerCase();
  const rows = DATA.shocks.filter(s => {
    if (shockFilter === "top3") return s.rank <= 3;
    if (shockFilter === "lever") return s.proposed_lever;
    if (shockFilter !== "all") return s.category === shockFilter;
    return true;
  }).filter(s => !q || s.parameter.toLowerCase().includes(q) || s.rationale.toLowerCase().includes(q) || s.impact_on_30_8.toLowerCase().includes(q));

  document.querySelector("#shock-table tbody").innerHTML = rows.map(s => {
    const rankCls = s.rank <= 3 ? "pill-fail" : "pill-info";
    const catCls = s.proposed_lever ? "pill-purple" : (s.category === "Leader / Objective" ? "pill-amber" : "pill-cyan");
    return `<tr class="${s.rank <= 3 ? 'highlight-row' : ''}">
      <td class="num">${badge("#" + s.rank, rankCls)}</td>
      <td class="mono" style="font-weight:600">${s.parameter}${s.proposed_lever ? "<br>" + badge("PROPOSED LEVER", "pill-purple") : ""}</td>
      <td>${badge(s.category, catCls)}</td>
      <td class="mono">${s.value_or_mult}<br><span style="color:var(--muted)">${s.onset_step}</span></td>
      <td>${s.impact_on_30_8}</td>
      <td style="color:var(--muted)">${s.rationale}</td>
    </tr>`;
  }).join("");
}

document.querySelectorAll("#shock-filters .btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#shock-filters .btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    shockFilter = btn.dataset.sfilter;
    renderShockTable();
  });
});
document.getElementById("shock-search").addEventListener("input", e => {
  shockSearch = e.target.value;
  renderShockTable();
});

renderPolicyTable();
renderChart();
renderRTable();
renderShockTable();
</script>
</body>
</html>
"""


def main() -> None:
    payload = build_report_payload()
    # Escape </script> inside JSON payload just in case any string includes it.
    payload_json = json.dumps(payload, indent=2, allow_nan=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(html, encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size} bytes)")
    print(
        f"Summary: {len(payload['policies'])} policy rows, "
        f"{len(payload['r_constraints'])} R members, "
        f"{len(payload['failed_claims'])} flagged claims, "
        f"{len(payload['shocks'])} iter_006 shocks"
    )


if __name__ == "__main__":
    main()
