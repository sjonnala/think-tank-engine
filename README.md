# Think Tank Engine

A Git-backed, file-based state machine for simulating global and regional resource allocation under hard physical, demographic and institutional constraints. Each iteration is a directory of typed handoff artifacts; a gatekeeper validates every handoff before the next stage runs.

> **Ownership:** Architecture, contracts and gatekeeper designed by me; implementation accelerated with AI coding agents.

```
Agent 1 ingest ──► Gate 1.5 audit ──► Agent 2 model ──► Agent 3 simulate ──► Agent 4 red-team ──► seal ──► iter_{n+1}
 (Antigravity)       (Claude)           (Claude)          (Antigravity)         (Claude)                  ▲
 01_world_state      01 → audited       02_mechanism_spec 03_sim_results        04_redteam_audit ─────────┘ shocks
 01_dataset.parquet                                                                                 feed next C2
```

## Layout
| Path | Role / Runtime | Purpose |
|---|---|---|
| `contracts/` | Core (Python / Pydantic) | Pydantic contracts C1–C4, `lineage.py` (cross-artifact + claim-gate checks), `validate.py` (gatekeeper CLI) |
| `mcp/telemetry_server.py` | Core (Python / MCP) | Read-only MCP server: iterations, stage status, Pareto frontier, pipeline status |
| `tests/` | Core (pytest) | Contract, lineage, claim-gate, and simulation regression tests (`make test`) |
| `pipelines/ingest/`, `pipelines/sim/`, `pipelines/analysis/` | Pipeline code | ETL, Mesa agent-based simulations, and diagnostic report generators |
| `runs/iter_XXX/` | Stage artifacts | Immutable per-cycle artifacts frozen by `MANIFEST.sha256` (plus post-seal `runs/iter_XXX_AUDIT_NOTE.md`) |
| `reports/` | Diagnostics | Standalone HTML/Markdown audit and tradeoff reports |
| `AGENTS.md`, `.agents/rules/`, `.agents/skills/` | Workflow config | Agent workspace rules and ETL / Monte Carlo workflows |
| `CLAUDE.md`, `.claude/agents/`, `.claude/skills/` | Workflow config | Auditor / modeler / red-teamer subagent prompts and `advance-pipeline` skill |
| `data/raw/` | Local data | Raw downloads (git-ignored) |

## Quick start
```bash
make setup          # .venv + requirements
make test           # contract + lineage tests
make status         # every iteration: gate results and the next action
```

## Gates
| Command | Checks |
|---|---|
| `make validate-c1 ITER=XXX` | C1 schema, epistemic hygiene, dataset path and SHA-256 |
| `make validate-c1-audited ITER=XXX` | the above plus `epistemic_status == "audited"` |
| `make validate-c2 ITER=XXX` | C2 schema; world state is audited; `lever_grid` keys/bounds match `tunable_levers`; optional `world_state_sha256` pin; every prior-iteration red-team shock appears in `shock_integration` |
| `make validate-c3 ITER=XXX` | C3 schema; every planner objective is reported; levers are in-bounds tunable levers; `seeds_run` ⊆ spec seeds; optional `spec_sha256` pin; release-blocker and multi-clause claim-gate enforcement (`STRICT=1` ignores audit-note overrides) |
| `make validate-c4 ITER=XXX` | C4 schema; `target_policy_id` is on the Pareto frontier; shocks are parameterized and unique |
| `make seal ITER=XXX` | all four gates pass (refuses if any `Release blocker` claim fails or any multi-clause claim has an unverified/0-of-N clause), then writes `MANIFEST.sha256` |
| `make verify-seal ITER=XXX` | detects files modified, added or deleted after sealing and unacknowledged claim-gate failures (`STRICT=1` ignores audit notes) |
| `make next-iter` | creates `iter_{n+1}` only if `iter_n` is sealed (`FORCE=1` to override) |

Contract changes must stay backward compatible: add optional fields only, so sealed iterations keep validating (`tests/test_lineage.py::test_real_iter_001_still_valid`).
