"""Agent 1 ingest for ai_labor_reallocation iter_002 (raw C1).

Starts from the iter_001 sources and metrics and carries forward the facts the iter_001 Gate 1.5 audit
established about sources (incentive tags, bucket placements, skewness flags), because those are findings
about the sources rather than about iter_001. Adds what the iter_001 red team (04_redteam_audit.json)
proposed as new tunable levers and stress parameters, so the iter_002 mechanism spec can reference them by
exact key. The status is reset to "raw": the iter_002 epistemic audit decides again.

No network access to the publishers exists in the build environment; every row keeps
verify_before_reuse = True. The red-team stress parameters are assumptions, not measurements, and are
recorded under a projection source.

Usage: .venv/bin/python domains/ai_labor_reallocation/pipelines/ingest/ingest_iter_002.py
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DOMAIN = "ai_labor_reallocation"
ITER = "002"
REPO = Path(__file__).resolve().parents[4]
RUN_DIR = REPO / "domains" / DOMAIN / "runs" / f"iter_{ITER}"
PREV_DIR = REPO / "domains" / DOMAIN / "runs" / "iter_001"
DATASET_REL = f"domains/{DOMAIN}/runs/iter_{ITER}/01_dataset.parquet"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ingest_iter_001 as prev  # noqa: E402

NEW_SOURCES = [
    dict(source_id="redteam_stress_assumptions",
         publisher="iter_001 adversarial red team (04_redteam_audit.json next_iter_shocks)",
         source_type="projection", incentive_bias="low_neutral",
         cui_bono_note="Stress-test magnitudes chosen to break the mechanism; assumptions, not measurements."),
]

NEW_METRICS = [
    # ---- new tunable levers proposed by the red team (proposed_lever: true)
    dict(key="over_bandwidth_credit_share", bucket="tunable_levers", source_id="policy_design_space",
         unit="share_of_credit_paid_above_bandwidth", stats=dict(min=0.0, max=1.0),
         citation="Share of the wage credit paid on juniors above floor(span * seniors); 1 = iter_001 rule, 0 = none."),
    dict(key="net_additionality_baseline_months", bucket="tunable_levers", source_id="policy_design_space",
         unit="months", stats=dict(min=0.0, max=24.0),
         citation="Trailing window for a firm's junior-hire baseline; only hires above it are credited (0 = no baseline). "
                  "Incremental hiring credits (e.g. the US Targeted Jobs and New Jobs credits) use such baselines."),
    dict(key="per_worker_lifetime_credit_months", bucket="tunable_levers", source_id="policy_design_space",
         unit="months", stats=dict(min=6.0, max=24.0),
         citation="Portable cap on credited months per person across all employers."),
    # ---- red-team stress parameters (uncertain priors, projection source)
    dict(key="mid_level_apprentice_reclassification_share", bucket="uncertain_priors",
         source_id="redteam_stress_assumptions", unit="share_of_mids_per_year", stats=dict(min=0.0, max=0.10),
         citation="Firms relabel up to 10% of mids per year as credited apprentices within cap headroom."),
    dict(key="voucher_credential_inflation_share", bucket="uncertain_priors", source_id="redteam_stress_assumptions",
         unit="share_of_voucher_completions", stats=dict(min=0.0, max=0.5),
         citation="Share of voucher completions that confer a credential without skill gain."),
    dict(key="training_levy_base_erosion_share", bucket="uncertain_priors", source_id="redteam_stress_assumptions",
         unit="share_of_levy_base", stats=dict(min=0.0, max=0.25),
         citation="Share of the payroll base that escapes the levy (contracting out, offshoring, reclassification)."),
    dict(key="junior_wage_productivity_passthrough_share", bucket="uncertain_priors",
         source_id="redteam_stress_assumptions", unit="share", stats=dict(min=0.0, max=0.5),
         citation="Share of junior productivity growth paid as wages before promotion."),
    dict(key="involuntary_termination_scarring_months", bucket="uncertain_priors",
         source_id="redteam_stress_assumptions", unit="junior_months", stats=dict(min=0.0, max=6.0),
         citation="Extra scarring charged per firm-initiated termination (displacement signal)."),
]

# Findings of the iter_001 audit about sources and metrics, carried forward (Agent 1 does not re-decide them).
CARRY_FROM_ITER_001_AUDIT = "iter_001 audited world state"


def build_world_state(checksum: str) -> dict:
    audited = json.loads((PREV_DIR / "01_world_state.json").read_text(encoding="utf-8"))
    ws = copy.deepcopy(audited)
    ws["run_id"] = f"iter_{ITER}"
    ws["epistemic_status"] = "raw"
    ws["dataset_path"] = DATASET_REL
    ws["checksum_sha256"] = checksum
    ws["sources"] = ws["sources"] + NEW_SOURCES
    for m in NEW_METRICS:
        entry = dict(m["stats"])
        entry.update(unit=m["unit"], source_id=m["source_id"], is_skewed_domain=False)
        ws[m["bucket"]][m["key"]] = entry
    ws["audit_notes"] = [f"[carried from iter_001 audit] {n}" for n in audited.get("audit_notes", [])] + [
        "[iter_002 ingest] Added red-team levers over_bandwidth_credit_share, net_additionality_baseline_months, "
        "per_worker_lifetime_credit_months and stress priors under source redteam_stress_assumptions.",
        "[iter_002 ingest] training_levy_rate bound kept at [0, 0.03]: the iter_001 audit already noted 0.03 exceeds "
        "real-world training-levy precedent (about 0.5-1% of payroll); the red-team proposal to widen it to 0.08 is "
        "left to the formal modeler and this audit.",
        "[iter_002 ingest] No entry-to-senior ratio series or measured junior wage distribution could be ingested "
        "(no network access to BLS/CPS in the build environment); gap carried forward.",
    ]
    return ws


def build_rows() -> list[dict]:
    rows = prev.build_rows()
    for m in NEW_METRICS:
        for stat, value in m["stats"].items():
            rows.append(dict(metric_key=m["key"], bucket=m["bucket"], source_id=m["source_id"], stat=stat,
                             value=float(value), unit=m["unit"], is_skewed_domain=False,
                             citation=m["citation"], verify_before_reuse=True))
    return rows


def main() -> int:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if (RUN_DIR / "MANIFEST.sha256").exists():
        print(f"[FAIL] iter_{ITER} is sealed; ingest refuses to overwrite.")
        return 1
    path = RUN_DIR / "01_dataset.parquet"
    pq.write_table(pa.Table.from_pylist(build_rows()), path, compression="zstd", use_dictionary=False,
                   write_statistics=False)
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    ws = build_world_state(checksum)
    (RUN_DIR / "01_world_state.json").write_text(json.dumps(ws, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {DATASET_REL} (sha256 {checksum}) and 01_world_state.json (raw)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
