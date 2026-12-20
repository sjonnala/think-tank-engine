# Think Tank Engine

A Python / Pydantic v2, Git-backed state machine for fail-closed multi-agent workflow orchestration, quality evaluation, and tamper-evident auditing (`258` passing `pytest` tests). Each iteration is a directory of typed handoff artifacts; a deterministic gatekeeper validates every handoff before the next stage can execute.

> **Ownership:** Built and owned by Satish Jonnala — architecture, Pydantic v2 contracts, deterministic gatekeeper, human-in-the-loop audit controls, and MCP telemetry server (AI assistants used strictly as bounded coding/analysis tools under my review and release gates).

```
                         Deterministic Python Gatekeeper (engine/gates/validate.py + lineage.py)
                     ┌────────────┬──────────────────┬──────────────────┬──────────────────┐
                     ▼ [C1]       ▼ [C2]             ▼ [C3]             ▼ [C4]             ▼ [seal]
Stage 1: Ingest ──► Gate 1.5 ──► Stage 2: Spec ──► Stage 3: Sim ──► Stage 4: Red-Team ──► Human PR Audit ──► iter_{n+1}
  (data/ETL)        (audit)       (mechanism)      (Monte Carlo)      (adversarial)       & MANIFEST.sha256       ▲
  01_world_state    01→audited    02_mech_spec     03_sim_results     04_redteam_audit ── (shocks feed C2) ───────┘
```

## Human-in-the-Loop Engineering: Real Catches → Hardened Guardrails

I treat automated workflow stages as untrusted producers inside deterministic boundaries I design and audit—never autonomous shippers. Three concrete defects I caught during code and artifact reviews directly hardened this codebase:

1. **Caught silent release-blocker bypass in `iter_005` → built deterministic claim gates ([`engine/gates/lineage.py`](engine/gates/lineage.py))**: My code and artifact audit of `duet/iter-002-005` caught that `iter_005` had been sealed even though `CLAIM-12` (`Release blocker`, 89 violations) failed and `CLAIM-38` printed `PASS` while its second clause passed `0/14` members. I kept the 5 hashed files in `domains/elder_care_raas/runs/iter_005/MANIFEST.sha256` immutable, logged the historical override in [`domains/elder_care_raas/runs/iter_005_AUDIT_NOTE.md`](domains/elder_care_raas/runs/iter_005_AUDIT_NOTE.md) (`sealed_with_known_blocker_claim12`), and implemented deterministic `Release blocker` + multi-clause `0/N` claim gates in [`engine/gates/lineage.py`](engine/gates/lineage.py), [`engine/gates/validate.py`](engine/gates/validate.py), [`Makefile`](Makefile) (`STRICT=1`), and [`tests/test_lineage.py`](tests/test_lineage.py).
2. **Proved fail-closed gating & audited 5 code-level ambiguities in `iter_006`**: My new claim gates automatically refused `make seal ITER=006` on `CLAIM-12` and `CLAIM-38`. My line-by-line review of [`domains/elder_care_raas/pipelines/sim/sim_iter_006.py`](domains/elder_care_raas/pipelines/sim/sim_iter_006.py) surfaced 5 spec/implementation ambiguities (K3 bisection targeting `1.0` instead of `1.5`, K8 `sd0 >= 0.80` enforced across all 3 cut scenarios, `$9.552/hr` credit spillover past the `$8` base cap, inverted signed-gap check in `CLAIM-45(a)`, and `k*z_h` agency profit coupling / `Rm=0`). I mapped exact `iter_005` parameter keys for `iter_007` to prevent off-by-one list-index bugs and kept `iter_006` explicitly unsealed ([`domains/elder_care_raas/runs/iter_006_AUDIT_NOTE.md`](domains/elder_care_raas/runs/iter_006_AUDIT_NOTE.md)) while preserving the verified `tau`-bisection code.
3. **Enforced seal immutability & dependency discipline**: I caught that writing audit reports inside `runs/iter_005/` (now `domains/elder_care_raas/runs/iter_005/`) tripped `MANIFEST.sha256` tamper checks—so I separated diagnostic generators into [`domains/elder_care_raas/pipelines/analysis/`](domains/elder_care_raas/pipelines/analysis/) writing to [`reports/`](reports/)—and verified the `mesa>=3.3,<3.5` pin in [`requirements.txt`](requirements.txt) protecting `sim_iter_001` from Mesa 3.5's breaking read-only `Model.scenario` change.

## Why This Architecture (Fail-Closed AI Orchestration)

- **Typed handoff contracts (`engine/contracts/c1..c4`)**: Pydantic v2 schemas enforce epistemic hygiene (source neutrality, skewed-distribution quantiles), tunable lever bounds, and SHA-256 upstream pins between stages.
- **Fail-closed evaluation & release-blocker gates ([`engine/gates/lineage.py`](engine/gates/lineage.py))**: Enforces `Release blocker` claims and catches multi-clause claims that report `PASS` while an underlying clause fails `0/N` — demonstrated in `iter_006`, where `make seal ITER=006` automatically refused to seal on `CLAIM-12` and `CLAIM-38` ([`domains/elder_care_raas/runs/iter_006_AUDIT_NOTE.md`](domains/elder_care_raas/runs/iter_006_AUDIT_NOTE.md)).
- **Adversarial red-team feedback loop**: Every `C4` red-team shock must be explicitly integrated into the next iteration's `C2` specification (`shock_integration`) or cross-artifact validation fails.
- **Tamper-evident sealing & MCP observability**: `MANIFEST.sha256` detects post-seal edits, additions, or deletions (`make verify-seal`, `STRICT=1`), and [`mcp/telemetry_server.py`](mcp/telemetry_server.py) exposes read-only pipeline telemetry over FastMCP with path-traversal input validation.
- **Operational workflow portability**: The same typed-contract + verification-gate + audit-manifest pattern applies directly to production ticket automation (`intake → investigation → action → resolution`) with reusable AI skills ([`.claude/skills/`](.claude/skills/), [`.agents/skills/`](.agents/skills/)).

## Code Tour

| Component | Entry Point | What It Demonstrates |
|---|---|---|
| Typed contracts | [`engine/contracts/c1_world_state.py`](engine/contracts/c1_world_state.py) – [`c4_redteam_audit.py`](engine/contracts/c4_redteam_audit.py) | Pydantic v2 validation, cross-field invariants, epistemic hygiene |
| Cross-artifact & claim gates | [`engine/gates/lineage.py`](engine/gates/lineage.py) | SHA-256 lineage pinning, shock-integration enforcement, release-blocker & multi-clause claim gating, `MANIFEST.sha256` sealing |
| Gatekeeper CLI | [`engine/gates/validate.py`](engine/gates/validate.py) | Stage validation (`c1`–`c4`, `all`), `--domain`, ITER ranges, `status --json`, `seal`, `verify-seal --strict`, `next-iter`, `validate-registry`, `list-domains`, `new-domain` |
| Domain cartridges | [`registry.yaml`](registry.yaml), [`domains/elder_care_raas/`](domains/elder_care_raas/), [`domains/_template/`](domains/_template/) | One engine, many problem domains; key-addressed release blockers ([`engine/gates/release_blockers.py`](engine/gates/release_blockers.py)) |
| Reusable solvers | [`engine/solvers/`](engine/solvers/) | Interior-midpoint bisection, paired-seed CIs, directional Pareto frontier |
| MCP observability server | [`mcp/telemetry_server.py`](mcp/telemetry_server.py) | FastMCP stdio server exposing `list_domains`, `list_iterations`, `get_stage_status`, `get_pareto_frontier`, `get_pipeline_status` (each takes an optional `domain`) |
| Automated test suite | [`tests/test_lineage.py`](tests/test_lineage.py), [`tests/test_contracts.py`](tests/test_contracts.py) | 258 `pytest` tests covering contract rejections, tamper detection, claim-gate enforcement, and simulation regression checks |
| Fail-closed diagnostic | [`reports/iter_006_diagnostic_summary.md`](reports/iter_006_diagnostic_summary.md) | Real example of the gatekeeper blocking an unsealable iteration (`iter_006`) |

## Layout
| Path | Role / Runtime | Purpose |
|---|---|---|
| `engine/contracts/` | Core (Python / Pydantic) | Pydantic contracts C1–C4 |
| `engine/gates/` | Core (Python) | `lineage.py` (cross-artifact checks), `claim_gates.py`, `paths.py` (cartridge layout, in-memory legacy path resolution), `release_blockers.py`, `registry.py`, `validate.py` (gatekeeper CLI) |
| `engine/solvers/`, `engine/mechanisms/`, `engine/reporting/` | Core (Python) | Reusable numerics, mechanism archetype interfaces (stubs), dark-mode HTML report shell |
| `engine/geo/`, `engine/vision/` | Optional spatial layer | H3 GeoParquet builder, spatial/CV ingest, calibrated CV asset extractor (no weight downloads) |
| `registry.yaml`, `domains/<slug>/` | Domain cartridges | `domain.yaml`, `release_blockers.yaml`, `runs/iter_XXX/`, and the domain's own `pipelines/` |
| `contracts/`, `pipelines/{geo,vision,ingest}/` | Compatibility | Thin alias modules so historical imports keep working |
| `mcp/telemetry_server.py` | Core (Python / MCP) | Read-only MCP server: iterations, stage status, Pareto frontier, pipeline status |
| `tests/` | Core (pytest) | Contract, lineage, claim-gate, and simulation regression tests (`make test`) |
| `domains/<slug>/pipelines/{ingest,sim,analysis}/` | Pipeline code | ETL, Mesa agent-based simulations, and diagnostic report generators |
| `domains/<slug>/runs/iter_XXX/` | Stage artifacts | Immutable per-cycle artifacts frozen by `MANIFEST.sha256` (plus post-seal `iter_XXX_AUDIT_NOTE.md`) |
| `reports/` | Diagnostics | Standalone HTML/Markdown audit and tradeoff reports |
| `AGENTS.md`, `.agents/rules/`, `.agents/skills/` | Workflow config | Agent workspace rules and ETL / Monte Carlo workflows |
| `CLAUDE.md`, `.claude/agents/`, `.claude/skills/` | Workflow config | Auditor / modeler / red-teamer subagent prompts and `advance-pipeline` skill |
| `data/raw/` | Local data | Raw downloads (git-ignored) |

## Quick start
```bash
make setup          # .venv + requirements
make test           # 258 contract, lineage, engine, claim-gate, and sim tests
make list-domains   # cartridges in registry.yaml (DOMAIN defaults to elder_care_raas)
make validate-registry
make status         # every iteration: gate results, seal state, and next action
make validate-all DOMAIN=elder_care_raas ITER=001..005
make new-domain SLUG=water_rights ARCHETYPE=matching   # start a new cartridge from domains/_template/
make telemetry      # start local read-only MCP telemetry server (stdio)
```

## Gates
| Command | Checks |
|---|---|
| `make validate-c1 [DOMAIN=<slug>] ITER=XXX` | C1 schema, epistemic hygiene, dataset path and SHA-256 |
| `make validate-c1-audited [DOMAIN=<slug>] ITER=XXX` | the above plus `epistemic_status == "audited"` |
| `make validate-c2 [DOMAIN=<slug>] ITER=XXX` | C2 schema; world state is audited; `lever_grid` keys/bounds match `tunable_levers`; optional `world_state_sha256` pin; every prior-iteration red-team shock appears in `shock_integration` |
| `make validate-c3 [DOMAIN=<slug>] ITER=XXX` | C3 schema; every planner objective is reported; levers are in-bounds tunable levers; `seeds_run` ⊆ spec seeds; optional `spec_sha256` pin; release-blocker and multi-clause claim-gate enforcement (`STRICT=1` ignores audit-note overrides) |
| `make validate-c4 [DOMAIN=<slug>] ITER=XXX` | C4 schema; `target_policy_id` is on the Pareto frontier; shocks are parameterized and unique |
| `make seal [DOMAIN=<slug>] ITER=XXX` | all four gates pass (refuses if any `Release blocker` claim fails or any multi-clause claim has an unverified/0-of-N clause), then writes `MANIFEST.sha256` |
| `make verify-seal [DOMAIN=<slug>] ITER=XXX` | detects files modified, added or deleted after sealing and unacknowledged claim-gate failures (`STRICT=1` ignores audit notes) |
| `make next-iter [DOMAIN=<slug>]` | creates `iter_{n+1}` only if `iter_n` is sealed (`FORCE=1` to override) |

| `make validate-registry` | every `registry.yaml` entry points at an existing `domains/<slug>/` with a valid `domain.yaml` and `release_blockers.yaml` (key-based addressing; at least one shadow-cost or perverse-incentive check) |

`ITER` takes one iteration, a range (`001..005`) or a list (`001,003`). Paths recorded as `runs/iter_XXX/...` in archived world states are resolved to `domains/<slug>/runs/iter_XXX/...` in memory and never rewritten.

Contract changes must stay backward compatible: add optional fields only, so sealed iterations keep validating (`tests/test_lineage.py::test_real_iter_001_still_valid`).
