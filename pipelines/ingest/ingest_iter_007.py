"""Deterministic ETL ingestion for iter_007 (extends iter_006; ingest_iter_001..006.py are kept unchanged).

Why a new ingest: the iter_007 scope (Satish, 2026-12-14) fixes the planner objective J with the first three
next_iter_shocks of runs/iter_006/04_redteam_audit.json and patches five implementation ambiguities of
pipelines/sim/sim_iter_006.py. Every parameter involved already exists:
- objective_unmet_need_shadow_price_usd_per_hour = 45.24 reuses the hard invariant
  wa_medicaid_home_care_agency_rate_usd_per_hour (45.24 USD/h). It is an objective-accounting rule, not a lever.
- objective_post_death_charge_rule = "matched_survivor_cohort_forward_mean" is an objective-accounting rule.
- medicaid_authorized_hours_multiplier = 0.95 from onset_step 60 reuses the existing authorization-cut mechanic
  (iter_005 D27) at a new value; it is a stress scenario, not a lever.
- care_fund_launch_reserve_months (Rm = 2) is already a tunable lever [0, 36] (iter_005).
- formal_hour_credit_usd keeps its [0, 8] USD/h bounds; the 8 USD/h cap on the realized payout is a mechanism rule.
So no tunable lever, invariant or prior is added, removed or re-bounded.

Inputs
- runs/iter_006/01_dataset.parquet and runs/iter_006/01_world_state.json (READ-ONLY; iter_006 is unsealed by design,
  see runs/iter_006_AUDIT_NOTE.md, and is not modified here).

Not harvested
- No new empirical figure was harvested for iter_007. The dataset is copied byte-for-byte from iter_006, so its embedded
  parquet metadata still records the original carried_from chain (runs/iter_005/01_dataset.parquet).

Outputs
- runs/iter_007/01_dataset.parquet: byte-identical copy of runs/iter_006/01_dataset.parquet.
- runs/iter_007/01_world_state.json with epistemic_status "raw" (Gate 1.5 must audit it).
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PREV_DIR = REPO / "runs" / "iter_006"
RUN_DIR = REPO / "runs" / "iter_007"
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
    ws["run_id"] = "iter_007"
    ws["epistemic_status"] = "raw"
    notes = list(prev.get("audit_notes", []))
    notes.append(
        "Agent 1 (iter_007): iter_006 audited buckets carried forward unchanged and the dataset copied byte-for-byte; "
        "no new figures harvested and no lever, invariant or prior added or re-bounded. Scope set by Satish on 2026-12-14: "
        "integrate runs/iter_006/04_redteam_audit.json next_iter_shocks 1-3 (objective_unmet_need_shadow_price_usd_per_hour "
        "= 45.24, the existing hard invariant wa_medicaid_home_care_agency_rate_usd_per_hour; objective_post_death_charge_rule "
        "= matched_survivor_cohort_forward_mean; medicaid_authorized_hours_multiplier = 0.95 from step 60, an existing "
        "mechanic) and evaluate care_fund_launch_reserve_months = 2 (existing lever) on one member. These are objective "
        "accounting rules and stress values for Agent 2, not new data."
    )
    ws["audit_notes"] = notes
    ws["dataset_path"] = "runs/iter_007/01_dataset.parquet"
    ws["checksum_sha256"] = checksum
    return ws


def main() -> None:
    if (RUN_DIR / "MANIFEST.sha256").exists():
        raise SystemExit("runs/iter_007 is sealed; refusing to overwrite.")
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
