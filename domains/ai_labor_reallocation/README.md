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

Status: iter_001 to iter_005 are unsealed diagnostics (no acknowledged claims); see
`reports/ai_labor_reallocation_diagnostic.md` and `reports/ai_labor_reallocation_iter_003.md` to
`reports/ai_labor_reallocation_iter_005.md`. iter_005 integrates all 17 iter_004 shocks and passes CLAIM-1 and
CLAIM-3, with tau* 0.0253 inside the 0.9 levy headroom and all five stress arms solvent, but fails CLAIM-2 (all three
firm_payoff clauses and planner_J).
Reproduce: `.venv/bin/python domains/ai_labor_reallocation/pipelines/sim/sim_iter_005.py --workers 4` (about 15 min;
`--pilot` runs the 16-seed pilot).

## Domain maturity rule (v1)

The cartridge counts as mature for an iteration only when both hold:

1. `make validate-all DOMAIN=ai_labor_reallocation ITER=XXX STRICT=1` passes and `make seal` plus
   `make verify-seal ... STRICT=1` succeed (every Release blocker in `release_blockers.yaml` passes with no audit-note
   override), and
2. that iteration's `04_redteam_audit.json` lists zero `critical` or `high` vulnerabilities that are probe-backed (the
   red team ran the exploit) and break `CLAIM-1`, `CLAIM-2` or `CLAIM-3`.

The rule lives here on purpose: it adds no key to `domain.yaml` or `release_blockers.yaml`. No iteration meets it yet.
iter_004 failed part 1 on CLAIM-2 and part 2 on one probe-backed high finding (the over-bandwidth flood). iter_005
(evaluated against this rule) fails part 1 on CLAIM-2 and part 2 on five probe-backed high findings, one of which (the
0.03 levy burden cap leaving room for only about 10% of the train-or-pay surcharge, so the largest firms gain by
posting zero) breaks CLAIM-2 clause 3.
