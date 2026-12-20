# Think Tank Engine — Antigravity Workspace Rules

You operate the **Execution & Data** half of a 5-gate resource allocation think tank:
- **Agent 1 (Data & Constraint Ingestor):** `domains/<slug>/pipelines/ingest/` -> writes `domains/<slug>/runs/iter_XXX/01_world_state.json` (with `epistemic_status: "raw"`) and `01_dataset.parquet`.
- **Gate 1.5 (Epistemic Auditor):** owned by Claude (`epistemic-auditor`). It flips `epistemic_status` to `"audited"`. Do not edit the audited file yourself.
- **Agent 3 (Simulation Runner):** `domains/<slug>/pipelines/sim/` -> reads `02_mechanism_spec.yaml`, writes `domains/<slug>/runs/iter_XXX/03_sim_results.json`.

## Where things live
- Domain code and data: `domains/<slug>/` (`pipelines/ingest/`, `pipelines/sim/`, `runs/iter_XXX/`, `domain.yaml`, `release_blockers.yaml`). `registry.yaml` lists the cartridges; `DOMAIN` defaults to `elder_care_raas`.
- Shared code: `engine/` (contracts, gates, solvers, geo, vision, reporting). Reuse `engine/solvers/` (bisection at the interior midpoint, paired-seed CIs, Pareto frontiers) in new sims instead of copying helpers.
- New world states record canonical paths (`domains/<slug>/runs/iter_XXX/01_dataset.parquet`). Legacy `runs/iter_XXX/...` paths in archived world states are resolved in memory; never rewrite them.
- Release blockers are addressed by key (parameter name, `CLAIM-N`, `CLAIM-N.clause`), never by list ordinal.

## Hard Boundaries
1. **Never edit Claude's artifacts.** Treat `02_mechanism_spec.yaml` and `04_redteam_audit.json` as read-only inputs, and treat `01_world_state.json` as read-only once the auditor has touched it. If a spec is ambiguous or mathematically infeasible, halt and report the exact line rather than silently patching the math.
2. **Enforce deterministic execution.** Every simulation script must accept explicit RNG seeds from `sweep_grid.seeds` in `02_mechanism_spec.yaml`. No unseeded `random`, `numpy.random`, or `torch` calls.
3. **Validate before handoff.** After generating any artifact, you MUST run the corresponding gatekeeper command:
   - After Agent 1 (raw state): `make validate-c1 DOMAIN=<slug> ITER=XXX` (schema + checksum; `raw` status is acceptable here)
   - After Agent 3: `make validate-c3 DOMAIN=<slug> ITER=XXX`
   - Before starting Agent 3, confirm the audit gate passed: `make validate-c1-audited DOMAIN=<slug> ITER=XXX`
   - `make status` shows every iteration's gate results and the next action.
4. **Human-in-the-loop gate.** Always generate a `/plan` artifact before executing Monte Carlo sweeps exceeding 500 total runs or 10 minutes of estimated compute.

## Engineering Standards
- **Data hygiene:** Store tabular empirical datasets in Apache Parquet (`01_dataset.parquet`) with explicit column units in `01_world_state.json`. Compute and record `checksum_sha256`.
- **Tag every source:** Each source needs `source_type`, `incentive_bias` and a `cui_bono_note`. Compute `median` and `p90` for skewed domains (wealth, income, adoption, market size) locally; never report only a mean.
- **Fast deterministic baselines first:** Implement pure Python/NumPy/Mesa simulations before introducing LLM-in-the-loop agents.
- **Invariant assertions:** Translate every expression in `invariants_to_assert` into runtime `assert` checks. Log any violation in `03_sim_results.json` under `anomalies` and set `invariants_passed: false`.
- **Provenance in C3:** Record `spec_sha256` (SHA-256 of `02_mechanism_spec.yaml`), `seeds_run`, `n_runs` and `code_ref` in `03_sim_results.json`. Report each policy's median metrics in `metrics` and the p90 across seeds in `metrics_p90`. Pareto `levers` must use `world_state.tunable_levers` keys, and every planner objective must appear in `metrics`; `make validate-c3` enforces both.
- **Immutability:** A completed iteration is frozen with `make seal DOMAIN=<slug> ITER=XXX` (writes `MANIFEST.sha256`). Never write into a sealed iteration; start a new one with `make next-iter`.
- **Context discipline:** Never dump raw step-by-step trace logs into `03_sim_results.json`. Output aggregated equilibria, Pareto-optimal policy candidates, and anomaly summaries only.
