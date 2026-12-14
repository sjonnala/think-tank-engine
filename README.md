# Think Tank Engine

A Python / Pydantic v2, Git-backed state machine for fail-closed multi-agent workflow orchestration, quality evaluation, and tamper-evident auditing (`108` passing `pytest` tests). Each iteration is a directory of typed handoff artifacts; a deterministic gatekeeper validates every handoff before the next stage can execute.

> **Ownership:** Architecture, contracts and gatekeeper designed by me; implementation accelerated with AI coding agents.

```
Agent 1 ingest ──► Gate 1.5 audit ──► Agent 2 model ──► Agent 3 simulate ──► Agent 4 red-team ──► seal ──► iter_{n+1}
 (Antigravity)       (Claude)           (Claude)          (Antigravity)         (Claude)                  ▲
 01_world_state      01 → audited       02_mechanism_spec 03_sim_results        04_redteam_audit ─────────┘ shocks
 01_dataset.parquet                                                                                 feed next C2
```

## Why This Architecture (Fail-Closed AI Orchestration)

- **Typed handoff contracts (`contracts/c1..c4`)**: Pydantic v2 schemas enforce epistemic hygiene (source neutrality, skewed-distribution quantiles), tunable lever bounds, and SHA-256 upstream pins between stages.
- **Fail-closed evaluation & release-blocker gates ([`contracts/lineage.py`](contracts/lineage.py))**: Enforces `Release blocker` claims and catches multi-clause claims that report `PASS` while an underlying clause fails `0/N` — demonstrated in `iter_006`, where `make seal ITER=006` automatically refused to seal on `CLAIM-12` and `CLAIM-38` ([`runs/iter_006_AUDIT_NOTE.md`](runs/iter_006_AUDIT_NOTE.md)).
- **Adversarial red-team feedback loop**: Every `C4` red-team shock must be explicitly integrated into the next iteration's `C2` specification (`shock_integration`) or cross-artifact validation fails.
- **Tamper-evident sealing & MCP observability**: `MANIFEST.sha256` detects post-seal edits, additions, or deletions (`make verify-seal`, `STRICT=1`), and [`mcp/telemetry_server.py`](mcp/telemetry_server.py) exposes read-only pipeline telemetry over FastMCP with path-traversal input validation.
- **Operational workflow portability**: The same typed-contract + verification-gate + audit-manifest pattern applies directly to production ticket automation (`intake → investigation → action → resolution`) with reusable AI skills ([`.claude/skills/`](.claude/skills/), [`.agents/skills/`](.agents/skills/)).

## Code Tour

| Component | Entry Point | What It Demonstrates |
|---|---|---|
| Typed contracts | [`contracts/c1_world_state.py`](contracts/c1_world_state.py) – [`c4_redteam_audit.py`](contracts/c4_redteam_audit.py) | Pydantic v2 validation, cross-field invariants, epistemic hygiene |
| Cross-artifact & claim gates | [`contracts/lineage.py`](contracts/lineage.py) | SHA-256 lineage pinning, shock-integration enforcement, release-blocker & multi-clause claim gating, `MANIFEST.sha256` sealing |
| Gatekeeper CLI | [`contracts/validate.py`](contracts/validate.py) | Stage validation (`c1`–`c4`), `status --json`, `seal`, `verify-seal --strict`, `next-iter` |
| MCP observability server | [`mcp/telemetry_server.py`](mcp/telemetry_server.py) | FastMCP stdio server exposing `list_iterations`, `get_stage_status`, `get_pareto_frontier`, `get_pipeline_status` |
| Automated test suite | [`tests/test_lineage.py`](tests/test_lineage.py), [`tests/test_contracts.py`](tests/test_contracts.py) | 108 `pytest` tests covering contract rejections, tamper detection, claim-gate enforcement, and simulation regression checks |
| Fail-closed diagnostic | [`reports/iter_006_diagnostic_summary.md`](reports/iter_006_diagnostic_summary.md) | Real example of the gatekeeper blocking an unsealable iteration (`iter_006`) |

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
make test           # 108 contract, lineage, claim-gate, and sim tests
make status         # every iteration: gate results, seal state, and next action
make telemetry      # start local read-only MCP telemetry server (stdio)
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
