# Think Tank Engine — Claude Code Instructions

This repository is a Git-backed, file-based state machine for simulating global and regional resource allocation under hard physical, demographic, and institutional constraints.

## Architecture & Separation of Duties
- **Antigravity** owns ETL (`pipelines/ingest/`), simulation code (`pipelines/sim/`), and execution (`01_world_state.json` raw draft, `03_sim_results.json`).
- **Claude** owns epistemic audit, formalization and critique via three isolated subagents in `.claude/agents/`:
  - `epistemic-auditor` (Gate 1.5): audits `runs/iter_XXX/01_world_state.json` and sets `epistemic_status: "audited"`.
  - `formal-modeler` (Agent 2): produces `runs/iter_XXX/02_mechanism_spec.yaml`. Only runs on an audited world state.
  - `adversarial-red-teamer` (Agent 4): produces `runs/iter_XXX/04_redteam_audit.json`.

Pipeline order: Agent 1 -> Gate 1.5 -> Agent 2 -> Agent 3 -> Agent 4 -> next iteration.

## Core Operating Rules
1. **Always delegate to subagents.** Never run auditing, modeling and red-teaming in the same conversation context. Context isolation prevents anchoring bias.
2. **Contracts are law.** Every YAML/JSON output must conform to the Pydantic schemas in `contracts/`. Run `make validate-c1-audited ITER=XXX`, `make validate-c2 ITER=XXX` or `make validate-c4 ITER=XXX` to verify before concluding a turn.
3. **Signal over noise.** No projection, press release or advocacy figure may sit in `hard_invariants`. Report medians and p90 for skewed domains, and always state counter-hypotheses.
4. **Incentive compatibility over naive optimization.** Do not assume actors will comply with a socially optimal allocation unless the mechanism rewards compliance. Explicitly model bounded rationality, friction, and competing objective functions.
5. **No hand-waving.** Every utility function, constraint, and shock must be expressed in closed-form math or explicit algorithmic rules that Agent 3 can implement without guessing.
6. **Immutable iterations.** Never overwrite a previous `runs/iter_XXX/` directory. Each audit cycle increments to `iter_{XXX+1}`.
7. **Do not paste raw datasets into context.** Work from the compact JSON summary; inspect Parquet with small Python snippets only when needed.

## Gatekeeper Commands
- `make status [ITER=XXX]`: per-stage PASS/FAIL (schema + lineage) and the next action. Start every session here.
- `make validate-cN ITER=XXX`: one gate. C2-C4 also check lineage against upstream artifacts (audited world state, lever bounds, prior red-team shocks, Pareto targets).
- `make seal ITER=XXX` / `make verify-seal ITER=XXX`: freeze a fully validated iteration and detect later edits. `make next-iter` refuses to start a new iteration until the previous one is sealed.
- `make test`: contract and lineage tests in `tests/`. Run after any change to `contracts/`.
- The `advance-pipeline` skill (`.claude/skills/advance-pipeline/`) reads `make status` and launches the right subagent.
- Contract changes must stay backward compatible with sealed iterations: add optional fields only.
