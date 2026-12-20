# AI-Disrupted Entry-Level Software and Knowledge Labor Reallocation (cartridge `ai_labor_reallocation`)

Archetype `matching`: a monthly worker-proposing deferred-acceptance market (`AILaborDeferredAcceptance`, an
`engine.mechanisms.matching.MatchingMechanism`) between entry-level job seekers and AI-augmented firms, with an
apprenticeship wage credit, mentorship cap, retention clawback, portable vouchers and a training levy tau* solved by
`engine.solvers.bisect`. Release blockers (`release_blockers.yaml`, enforced from iter_001): `CLAIM-1` stability,
`CLAIM-2` no churn-mill exploit, `CLAIM-3` no senior-pipeline hollow-out, with the shadow cost key
`objective_displaced_cohort_scarring_shadow_cost_usd`.

| Path | What |
|---|---|
| `pipelines/ingest/ingest_iter_00N.py` | Agent 1: dataset + raw world state (figures flagged verify-before-reuse) |
| `pipelines/sim/sim_iter_00N.py` | Agent 3: 64-seed, 60-month simulation -> `03_sim_results.json` |
| `runs/iter_00N/` | C1-C4 artifacts; `runs/iter_00N_AUDIT_NOTE.md` for unsealed diagnostics |

Status: iter_001 and iter_002 are unsealed diagnostics; see `reports/ai_labor_reallocation_diagnostic.md`.
Reproduce: `.venv/bin/python domains/ai_labor_reallocation/pipelines/sim/sim_iter_002.py --workers 4` (about 3 min).
