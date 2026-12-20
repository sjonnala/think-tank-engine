---
trigger: glob
globs: "domains/*/pipelines/sim/**,engine/solvers/**,tests/**"
description: Enforces fixed RNG seeds, invariant assertions and unit tests for simulations.
---

# Simulation Determinism

1. Seeds come only from `sweep_grid.seeds` in `02_mechanism_spec.yaml`. Use a seeded generator, e.g. `rng = np.random.default_rng(seed)`, and pass it explicitly. No global or unseeded `random`, `numpy.random.*` or `torch` calls.
2. The same spec and seed must give bit-identical results. Add a test that runs a short sim twice and compares outputs.
3. Translate every `invariants_to_assert` entry into a runtime check. On violation, record it in `anomalies` and set `invariants_passed: false`; do not hide it.
4. Write unit tests under `tests/` for the utility functions and invariants before running sweeps.
5. Aggregate outputs only (equilibria, Pareto frontier, anomaly summaries). No per-step traces in `03_sim_results.json`.
6. Build a pure Python/NumPy/Mesa baseline before any LLM-in-the-loop agents.
7. Run `make validate-c3 DOMAIN=<slug> ITER=XXX` before handoff.
