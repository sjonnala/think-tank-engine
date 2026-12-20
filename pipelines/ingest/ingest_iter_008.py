"""Deterministic ETL ingestion for iter_008 (extends iter_007; ingest_iter_001..007.py are kept unchanged).

Why a new ingest: the iter_008 scope (Satish, 2026-12-20, approving the coordinator's iter_008 plan) integrates
next_iter_shocks priorities 1-4 of runs/iter_007/04_redteam_audit.json and defers priorities 5-10:
- objective_o2_normalization = "ratio_to_sq" is an objective-accounting rule (owner value judgment), not data.
- objective_informal_replacement_opportunity_cost_usd_per_hour = 23.18 reuses the hard invariant
  seattle_msa_home_care_aide_wage_oews_may2025_usd (23.18 USD/h). It is an objective-accounting rule, not a lever.
- objective_post_death_charge_rule = "paired_sc_central_same_seed_counterfactual" is an objective-accounting rule.
- suspension_contingent_rate_gap_credit is a NEW proposed lever (red team priority 3). It is added here as the binary
  policy switch tunable lever suspension_rate_gap_credit (0 = off, 1 = on), sourced to the WA DSHS HCS rate schedule
  (the gap it pays is between the agency base rate and the Medicaid rate). Its payout formula and cap are mechanism
  rules for Agent 2.
No invariant or prior is added, removed or re-bounded, and no existing lever is re-bounded.

Inputs
- runs/iter_007/01_dataset.parquet and runs/iter_007/01_world_state.json (READ-ONLY; iter_007 is unsealed by design (its diagnostic is
  reports/iter_007_diagnostic_summary.md) and is not modified here).

Not harvested
- No new empirical figure was harvested for iter_008. The dataset is copied byte-for-byte from iter_007, so its embedded
  parquet metadata still records the original carried_from chain (runs/iter_005/01_dataset.parquet).

Outputs
- runs/iter_008/01_dataset.parquet: byte-identical copy of runs/iter_007/01_dataset.parquet.
- runs/iter_008/01_world_state.json with epistemic_status "raw" (Gate 1.5 must audit it).
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PREV_DIR = REPO / "runs" / "iter_007"
RUN_DIR = REPO / "runs" / "iter_008"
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
    ws["run_id"] = "iter_008"
    ws["epistemic_status"] = "raw"
    notes = list(prev.get("audit_notes", []))
    notes.append(
        "Agent 1 (iter_008): iter_007 audited buckets carried forward unchanged and the dataset copied byte-for-byte; "
        "no new figures harvested. Scope set by Satish on 2026-12-20: integrate runs/iter_007/04_redteam_audit.json "
        "next_iter_shocks 1-4 (objective_o2_normalization = ratio_to_sq; objective_informal_replacement_opportunity_cost_"
        "usd_per_hour = 23.18, the existing hard invariant seattle_msa_home_care_aide_wage_oews_may2025_usd; "
        "suspension_contingent_rate_gap_credit; objective_post_death_charge_rule = paired_sc_central_same_seed_"
        "counterfactual) and defer priorities 5-10. One tunable lever added: suspension_rate_gap_credit (binary switch, "
        "source wa_dshs_hcs_rates_2026) for the new red-team lever; no invariant or prior added or re-bounded."
    )
    ws["tunable_levers"]["suspension_rate_gap_credit"] = {
        "min": 0.0,
        "max": 1.0,
        "distribution": "binary_policy_switch_1_pays_the_agency_rate_gap_while_rates_are_cut_or_the_index_is_suspended",
        "unit": "indicator",
        "source_id": "wa_dshs_hcs_rates_2026",
        "is_skewed_domain": False,
    }
    ws["audit_notes"] = notes
    ws["dataset_path"] = "runs/iter_008/01_dataset.parquet"
    ws["checksum_sha256"] = checksum
    return ws


def main() -> None:
    if (RUN_DIR / "MANIFEST.sha256").exists():
        raise SystemExit("runs/iter_008 is sealed; refusing to overwrite.")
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
