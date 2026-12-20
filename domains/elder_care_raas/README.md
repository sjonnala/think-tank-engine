# elder_care_raas cartridge

Wealth transfer + domestic elder-care robotics-as-a-service (RaaS) in Seattle, WA: a Stackelberg
planner over a Mesa agent-based model (`archetype: stackelberg_abm`).

| Path | What it holds |
|---|---|
| `domain.yaml` | slug, archetype, main data sources, lever units, dependency notes |
| `release_blockers.yaml` | key-addressed release blockers (enforced from iter_009) |
| `runs/iter_001` ... `runs/iter_008` | the iteration artifacts, moved byte-for-byte from the old root `runs/` |
| `runs/iter_005_AUDIT_NOTE.md`, `runs/iter_006_AUDIT_NOTE.md` | audit-note overrides read by the gates |
| `pipelines/ingest/ingest_iter_NNN.py` | Agent 1 ingest per iteration (archived) |
| `pipelines/sim/sim_iter_NNN.py` | Agent 3 simulation per iteration (archived) |
| `pipelines/analysis/` | one-off audit report generators (write to the repo-root `reports/`) |

Status: iter_001-005 sealed (iter_005 as `sealed_with_known_blocker_claim12`); iter_006-008 are
unsealed diagnostics by design. Run `make status DOMAIN=elder_care_raas`.

The world states in `runs/` record legacy paths such as `runs/iter_003/01_dataset.parquet`. The gates
resolve them to `domains/elder_care_raas/runs/iter_003/...` in memory; the files are never edited.
Archived scripts changed only in how they locate `runs/` (see the refactor PR).
