"""Deterministic ETL ingestion for iter_009 (extends iter_008; ingest_iter_001..008.py are kept unchanged).

Why a new ingest: the iter_009 scope (Satish's Duet brief of 2026-12-20, "Post-Refactor Cartridge Run") integrates
runs/iter_008/04_redteam_audit.json next_iter_shocks by exact parameter key:
- claim12_release_blocker_scope: owner decision (drop the two dominated cf2 grid points from the policy ensemble R9; keep
  CLAIM-12 strict, float64, zero tolerance). A policy-set rule for Agent 2, not data.
- rate_gap_credit_contingent_liability_sizing: the red team proposed a lever (proposed_lever: true). It is added here as the
  tunable lever rate_gap_contingency_surcharge_pct, an estate-earmark surcharge that is collected only while the rate-gap
  credit is paying and is ring-fenced for it (same base and unit as estate_transfer_care_earmark_pct, source fed_dfa_2026).
  Its sizing rule (bisection), the K3s gate and the joint cap tau + surcharge <= 0.05 are mechanism rules for Agent 2.
- medicaid_payer_cut_depth_endogenous_to_backfill: a model rule (proposed_lever: false), not data; no lever added.
  The owner's brief adds a Maintenance-of-Effort lever/rule on the rate-gap credit; it is added here as the binary policy
  switch rate_gap_credit_maintenance_of_effort (source wa_dshs_hcs_rates_2026, like the credit it conditions). Its closed-form
  rule (cost share / transfer-ratio cap, suspension of backfill on repeat cuts) is a mechanism rule for Agent 2.
- feasibility_seed_set_rule and medicaid_base_rate_cut_depth_with_index_suspension: gate and scenario rules, not data.
No invariant or prior is added, removed or re-bounded, and no existing lever is re-bounded. No new empirical figure is harvested:
the payer's political penalty on lost access has no source in the world state and must be a registered design assumption.

Inputs
- domains/elder_care_raas/runs/iter_008/01_dataset.parquet and 01_world_state.json (READ-ONLY; iter_008 is unsealed by design,
  see reports/iter_008_diagnostic_summary.md, and is not modified here).

Outputs
- domains/elder_care_raas/runs/iter_009/01_dataset.parquet: byte-identical copy of iter_008's dataset.
- domains/elder_care_raas/runs/iter_009/01_world_state.json with epistemic_status "raw" (Gate 1.5 must audit it). Paths are
  recorded in the canonical cartridge form domains/elder_care_raas/runs/iter_009/... (iter_001-008 keep their legacy form).
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
DOMAIN_ROOT = REPO / "domains" / "elder_care_raas"
PREV_DIR = DOMAIN_ROOT / "runs" / "iter_008"
RUN_DIR = DOMAIN_ROOT / "runs" / "iter_009"
PARQUET_PATH = RUN_DIR / "01_dataset.parquet"
WORLD_STATE_PATH = RUN_DIR / "01_world_state.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_world_state(checksum: str) -> dict:
    prev = json.loads((PREV_DIR / "01_world_state.json").read_text(encoding="utf-8"))
    ws = copy.deepcopy(prev)
    ws["run_id"] = "iter_009"
    ws["epistemic_status"] = "raw"
    notes = list(prev.get("audit_notes", []))
    notes.append(
        "Agent 1 (iter_009): iter_008 audited buckets carried forward unchanged and the dataset copied byte-for-byte; no new "
        "figures harvested. Scope set by Satish's Duet brief (2026-12-20): integrate runs/iter_008/04_redteam_audit.json "
        "next_iter_shocks by exact key (claim12_release_blocker_scope, rate_gap_credit_contingent_liability_sizing, "
        "medicaid_payer_cut_depth_endogenous_to_backfill, feasibility_seed_set_rule, medicaid_base_rate_cut_depth_with_index_"
        "suspension, optionally rate_gap_shadow_index_cost_report_padding; the rest INTEGRATED or DEFERRED in shock_integration). "
        "Two tunable levers added: rate_gap_contingency_surcharge_pct (red-team proposed lever for the credit's contingent "
        "liability; source fed_dfa_2026, same base as the earmark) and rate_gap_credit_maintenance_of_effort (binary switch for "
        "the owner's Maintenance-of-Effort rule; source wa_dshs_hcs_rates_2026). No invariant or prior added or re-bounded. The "
        "state payer's political penalty on lost access has no harvested source: Agent 2 must register it as a design "
        "assumption and report its sensitivity."
    )
    ws["tunable_levers"]["rate_gap_contingency_surcharge_pct"] = {
        "min": 0.0,
        "max": 0.05,
        "distribution": "continuous_policy_range_estate_earmark_surcharge_collected_only_while_the_rate_gap_credit_pays_ring_fenced_for_it",
        "unit": "fraction_of_transferred_estate_above_exemption",
        "source_id": "fed_dfa_2026",
        "is_skewed_domain": False,
    }
    ws["tunable_levers"]["rate_gap_credit_maintenance_of_effort"] = {
        "min": 0.0,
        "max": 1.0,
        "distribution": "binary_policy_switch_1_conditions_the_rate_gap_credit_on_state_maintenance_of_effort",
        "unit": "indicator",
        "source_id": "wa_dshs_hcs_rates_2026",
        "is_skewed_domain": False,
    }
    ws["audit_notes"] = notes
    ws["dataset_path"] = "domains/elder_care_raas/runs/iter_009/01_dataset.parquet"
    ws["checksum_sha256"] = checksum
    return ws


def main() -> None:
    if (RUN_DIR / "MANIFEST.sha256").exists():
        raise SystemExit("runs/iter_009 is sealed; refusing to overwrite.")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PREV_DIR / "01_dataset.parquet", PARQUET_PATH)
    checksum = sha256_file(PARQUET_PATH)
    if checksum != sha256_file(PREV_DIR / "01_dataset.parquet"):
        raise SystemExit("dataset copy is not byte-identical")
    ws = build_world_state(checksum)
    WORLD_STATE_PATH.write_text(json.dumps(ws, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {PARQUET_PATH.relative_to(REPO)} (byte copy, sha256={checksum})")
    print(f"Wrote {WORLD_STATE_PATH.relative_to(REPO)} (epistemic_status=raw)")


if __name__ == "__main__":
    main()
