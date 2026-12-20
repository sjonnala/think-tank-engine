# Think Tank Engine — Claude Code Instructions

This repository is a Git-backed, file-based state machine for simulating global and regional resource allocation under hard physical, demographic, and institutional constraints.

## Layout: one engine, many domain cartridges
- `engine/` is domain-agnostic: `engine/contracts/` (C1-C4 schemas), `engine/gates/` (lineage, claim gates, path resolution, release blockers, registry, CLI), `engine/solvers/` (bisection, paired CIs, Pareto), `engine/mechanisms/` (archetype interfaces), `engine/geo/`, `engine/vision/`, `engine/reporting/`.
- Each problem domain is a cartridge in `domains/<slug>/` with `domain.yaml`, `release_blockers.yaml`, `runs/iter_XXX/` and its own `pipelines/` (ingest, sim, analysis). `registry.yaml` at the repo root lists every cartridge; `domains/_template/` is the starter (`make new-domain SLUG=<slug>`).
- The active cartridge today is `elder_care_raas` (the default `DOMAIN`). Its world states record legacy `runs/iter_XXX/...` paths; the gates resolve them to `domains/elder_care_raas/runs/...` in memory. Never rewrite them.
- `contracts/` and `pipelines/geo|vision|ingest` keep thin alias modules so historical imports work; new code imports `engine.*`.
- Release blockers in `release_blockers.yaml` are addressed by key only: parameters by exact name, claims by `CLAIM-N`, clauses by name (`CLAIM-38.K1`). Never by list position (`#3`, `[12]`, "shock 3"); the loader rejects ordinals.

## Architecture & Separation of Duties
- **Antigravity** owns ETL (`domains/<slug>/pipelines/ingest/`), simulation code (`domains/<slug>/pipelines/sim/`), and execution (`01_world_state.json` raw draft, `03_sim_results.json`).
- **Claude** owns epistemic audit, formalization and critique via three isolated subagents in `.claude/agents/`:
  - `epistemic-auditor` (Gate 1.5): audits `domains/<slug>/runs/iter_XXX/01_world_state.json` and sets `epistemic_status: "audited"`.
  - `formal-modeler` (Agent 2): produces `domains/<slug>/runs/iter_XXX/02_mechanism_spec.yaml`. Only runs on an audited world state.
  - `adversarial-red-teamer` (Agent 4): produces `domains/<slug>/runs/iter_XXX/04_redteam_audit.json`.

Pipeline order: Agent 1 -> Gate 1.5 -> Agent 2 -> Agent 3 -> Agent 4 -> next iteration.

## Core Operating Rules
1. **Always delegate to subagents.** Never run auditing, modeling and red-teaming in the same conversation context. Context isolation prevents anchoring bias.
2. **Contracts are law.** Every YAML/JSON output must conform to the Pydantic schemas in `engine/contracts/`. Run `make validate-c1-audited DOMAIN=<slug> ITER=XXX`, `make validate-c2 DOMAIN=<slug> ITER=XXX` or `make validate-c4 DOMAIN=<slug> ITER=XXX` to verify before concluding a turn.
3. **Signal over noise.** No projection, press release or advocacy figure may sit in `hard_invariants`. Report medians and p90 for skewed domains, and always state counter-hypotheses.
4. **Incentive compatibility over naive optimization.** Do not assume actors will comply with a socially optimal allocation unless the mechanism rewards compliance. Explicitly model bounded rationality, friction, and competing objective functions.
5. **No hand-waving.** Every utility function, constraint, and shock must be expressed in closed-form math or explicit algorithmic rules that Agent 3 can implement without guessing.
6. **Immutable iterations.** Never overwrite a previous `domains/<slug>/runs/iter_XXX/` directory. Each audit cycle increments to `iter_{XXX+1}`.
7. **Do not paste raw datasets into context.** Work from the compact JSON summary; inspect Parquet with small Python snippets only when needed.

## Gatekeeper Commands
- `make status [DOMAIN=<slug>] [ITER=XXX]`: per-stage PASS/FAIL (schema + lineage) and the next action. Start every session here.
- `make validate-cN DOMAIN=<slug> ITER=XXX`: one gate. C2-C4 also check lineage against upstream artifacts (audited world state, lever bounds, prior red-team shocks, Pareto targets).
- `make seal DOMAIN=<slug> ITER=XXX` / `make verify-seal DOMAIN=<slug> ITER=XXX`: freeze a fully validated iteration and detect later edits. `make next-iter` refuses to start a new iteration until the previous one is sealed.
- `make test`: contract, lineage, engine and sim tests in `tests/`. Run after any change to `engine/`.
- `make validate-registry` / `make list-domains`: check and list the cartridges in `registry.yaml`.
- `ITER` also takes a range (`ITER=001..005`) or a list (`ITER=001,003`).
- The `advance-pipeline` skill (`.claude/skills/advance-pipeline/`) reads `make status` and launches the right subagent.
- Contract changes must stay backward compatible with sealed iterations: add optional fields only.
