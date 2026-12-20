"""Deterministic ETL ingestion for iter_010 (extends iter_009; ingest_iter_001..009.py are kept unchanged).

Why a new ingest: the iter_010 scope (Satish's Duet brief of 2026-12-20, "iter_010 (Target: Full 64-Seed sealed_strict
Closure)") integrates domains/elder_care_raas/runs/iter_009/04_redteam_audit.json next_iter_shocks by exact parameter key:
- human_caregiver_wage_floor_usd_per_hour: F = 35.0 is the existing lever's audited upper bound ([20, 35]); no re-bound.
- medicaid_index_supplement_cut_backfill_rule, rate_gap_contingent_liability_gate_scope, rate_gap_credit_maintenance_of_effort
  (payer-facing cost share), medicaid_base_rate_cut_menu_floor and estate_avoidance_correlated_with_episode: mechanism, gate,
  menu and scenario rules for Agent 2, not data. The 0.50 cost share and the joint levy cap 0.05/(2*0.9) are design values
  derived from the red-team audit and the audited eps_av stress (SC_AVOID's 0.9), not harvested figures.
- claim12_replacement_price_sensitivity, initial_aide_supply_scale_sns and the deadweight fix: diagnostics and code rules.
- The seven keys the iter_009 audit lists as still open (rate_gap_shadow_index_cost_report_padding, access_gate_need_based_floor,
  care_fund_credit_ramp_in_months, agency_bandit_reward_basis, agency_case_mix_upcoding_share,
  formal_hour_credit_additionality_rule, raas_vendor_holdup_price_multiplier) are INTEGRATED or DEFERRED by Agent 2.
No lever is added or re-bounded, no invariant or prior is added, removed or re-bounded, and no new empirical figure is harvested.

Inputs
- domains/elder_care_raas/runs/iter_009/01_dataset.parquet and 01_world_state.json (READ-ONLY; iter_009 is unsealed by design).

Outputs
- domains/elder_care_raas/runs/iter_010/01_dataset.parquet: byte-identical copy of iter_009's dataset.
- domains/elder_care_raas/runs/iter_010/01_world_state.json with epistemic_status "raw" (Gate 1.5 must audit it); paths in the
  canonical cartridge form domains/elder_care_raas/runs/iter_010/...
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
DOMAIN_ROOT = REPO / "domains" / "elder_care_raas"
PREV_DIR = DOMAIN_ROOT / "runs" / "iter_009"
RUN_DIR = DOMAIN_ROOT / "runs" / "iter_010"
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
    ws["run_id"] = "iter_010"
    ws["epistemic_status"] = "raw"
    notes = list(prev.get("audit_notes", []))
    notes.append(
        "Agent 1 (iter_010): iter_009 audited buckets carried forward unchanged and the dataset copied byte-for-byte; no new "
        "figures harvested, no lever added or re-bounded. Scope set by Satish's Duet brief (2026-12-20, iter_010 full 64-seed "
        "closure): integrate runs/iter_009/04_redteam_audit.json next_iter_shocks by exact key. "
        "human_caregiver_wage_floor_usd_per_hour = 35.0 is the existing lever's audited maximum. The index-supplement backfill "
        "rule (supplement against the uncut base), the payer-facing maintenance-of-effort cost share (0.50 of fund-paid backfill "
        "billed to the state payer, re-using the binary lever rate_gap_credit_maintenance_of_effort), the K3s scope, the extended "
        "payer menu (M_rcut down to 0.5 plus the two authorization cuts) and the episode-correlated avoidance scenarios "
        "(eps_av 0.9 and h_dom 0.002 from t = 36, the SC_AVOID stress values) are mechanism, gate and scenario rules for Agent 2. "
        "The joint levy cap tau + s <= 0.05/(2*0.9) = 0.0278 is the revenue-maximising combined levy of the iter_005 avoidance "
        "rule rev = L*B0*(1 - eps*L/0.05) at the eps = 0.9 stress, a derived design value, not a harvested figure. The 0.50 cost "
        "share has no harvested source (no Washington or CMS maintenance-of-effort precedent for an estate-funded earmark is in "
        "the world state): Agent 2 must register it as a design assumption."
    )
    ws["audit_notes"] = notes
    ws["dataset_path"] = "domains/elder_care_raas/runs/iter_010/01_dataset.parquet"
    ws["checksum_sha256"] = checksum
    return ws


def main() -> None:
    if (RUN_DIR / "MANIFEST.sha256").exists():
        raise SystemExit("runs/iter_010 is sealed; refusing to overwrite.")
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
