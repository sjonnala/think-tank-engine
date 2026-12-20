"""Deterministic ETL ingestion for iter_006 (extends iter_005; ingest_iter_001..005.py are kept unchanged).

Why a new ingest: the iter_006 scope (Satish, 2026-12-14) takes three of the iter_005 red-team shocks
(runs/iter_005/04_redteam_audit.json next_iter_shocks 1, 2 and 5). Shock 5 proposes a new planner lever,
`formal_hour_credit_case_cost_adjustment` (k): the formal-hour credit is paid as c_f*(1 + k*z_h), where z_h is the
household's Medicaid case-cost factor already in the model (iter_005 spec A105). A new lever needs a bounded
`tunable_levers` entry, hence a new world state. Shocks 1 (K1 threshold sweep) and 2 (continuous tau bisection on
realized FA) are leader-rule changes and need no new variable.

Inputs
- runs/iter_005/01_dataset.parquet and runs/iter_005/01_world_state.json (sealed, READ-ONLY): carried forward.

Not harvested (stated so the auditor and modeler do not assume otherwise)
- No new empirical figure was harvested for iter_006. The lever is a policy-design switch on an existing credit whose
  range [0, 8] USD/h is already anchored to wa_dshs_hcs_rates_2026. Its bounds {0, 1} are definitional (0 = the iter_005
  flat credit, 1 = credit scaled by the full case-cost factor), not measured.
- The case-cost factor z_h itself stays a modelling assumption (iter_005 A105, sig_acc in [0, 0.20], no sourced range).
  No King County data on agency case cost by household (travel, acuity) was found in earlier iterations.

Outputs
- runs/iter_006/01_dataset.parquet: the iter_005 table, unchanged rows and columns, with carried_from metadata.
- runs/iter_006/01_world_state.json with epistemic_status "raw" (Gate 1.5 must audit it).
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
PREV_DIR = REPO / "runs" / "iter_005"
RUN_DIR = REPO / "runs" / "iter_006"
PARQUET_PATH = RUN_DIR / "01_dataset.parquet"
WORLD_STATE_PATH = RUN_DIR / "01_world_state.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_parquet(df: pd.DataFrame) -> None:
    prev_meta = pq.read_schema(PREV_DIR / "01_dataset.parquet").metadata or {}
    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = {**{k: v for k, v in prev_meta.items() if k != b"pandas"}, **(table.schema.metadata or {})}
    meta[b"carried_from"] = b"runs/iter_005/01_dataset.parquet"
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.replace_schema_metadata(meta), PARQUET_PATH)


def build_world_state(checksum: str) -> dict:
    prev = json.loads((PREV_DIR / "01_world_state.json").read_text(encoding="utf-8"))
    ws = copy.deepcopy(prev)
    ws["run_id"] = "iter_006"
    ws["epistemic_status"] = "raw"

    ws["tunable_levers"].update({
        "formal_hour_credit_case_cost_adjustment": {
            "min": 0.0,
            "max": 1.0,
            "distribution": "binary_policy_switch_0_flat_credit_1_credit_scaled_by_household_case_cost_factor_1_plus_z_h",
            "unit": "indicator",
            "source_id": "wa_dshs_hcs_rates_2026",
            "is_skewed_domain": False,
        },
    })

    notes = list(prev.get("audit_notes", []))
    notes.append(
        "Agent 1 (iter_006): iter_005 audited buckets carried forward unchanged; no new figures harvested. New lever: "
        "formal_hour_credit_case_cost_adjustment k in [0, 1] (red-team iter_005 shock 5): the formal-hour credit is "
        "paid as c_f*(1 + k*z_h). Its bounds are definitional; z_h remains the assumed case-cost factor (iter_005 A105). "
        "Scope set by Satish on 2026-12-14: iter_005 shocks 1, 2 and 5 only; the other shocks are deferred."
    )
    ws["audit_notes"] = notes
    ws["dataset_path"] = "runs/iter_006/01_dataset.parquet"
    ws["checksum_sha256"] = checksum
    return ws


def main() -> None:
    if (RUN_DIR / "MANIFEST.sha256").exists():
        raise SystemExit("runs/iter_006 is sealed; refusing to overwrite.")
    df = pd.read_parquet(PREV_DIR / "01_dataset.parquet")
    write_parquet(df)
    checksum = sha256_file(PARQUET_PATH)
    ws = build_world_state(checksum)
    WORLD_STATE_PATH.write_text(json.dumps(ws, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {PARQUET_PATH.relative_to(REPO)} ({len(df)} rows, {df.shape[1]} cols, sha256={checksum})")
    print(f"Wrote {WORLD_STATE_PATH.relative_to(REPO)} (epistemic_status=raw)")


if __name__ == "__main__":
    main()
