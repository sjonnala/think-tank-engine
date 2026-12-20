---
name: run-monte-carlo
description: Implement and run deterministic Monte Carlo / ABM sweeps from 02_mechanism_spec.yaml and write 03_sim_results.json. Use after the formal modeler's spec passes validation.
---

# Run Monte Carlo (Agent 3)

## Steps
1. Verify the gates: `make validate-c1-audited DOMAIN=<slug> ITER=XXX` and `make validate-c2 DOMAIN=<slug> ITER=XXX` must pass.
2. Read `02_mechanism_spec.yaml`. If anything is ambiguous or infeasible, halt and report the exact line; do not patch the math.
3. Implement agents, planner and invariants in `domains/<slug>/pipelines/sim/` (NumPy/Mesa baseline first). Use `np.random.default_rng(seed)` per seed from `sweep_grid.seeds`.
4. Write unit tests (`tests/`) for utility functions, invariants and a double-run determinism check; run `pytest`.
5. Estimate total runs = seeds × policy grid points × steps. If over 500 runs or about 10 minutes, produce a `/plan` artifact and wait for human approval.
6. Execute the sweep. Aggregate: convergence step median, Pareto frontier, anomalies (e.g. wage collapse, cliff edges).
7. Write `domains/<slug>/runs/iter_XXX/03_sim_results.json` with only aggregated output.
8. Run `make validate-c3 DOMAIN=<slug> ITER=XXX`, then commit.
