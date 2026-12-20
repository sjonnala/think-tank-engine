# Ai Labor Reallocation cartridge

Created from `domains/_template/`. Fill in, in order:

1. `domain.yaml`: description, archetype, data sources and lever units.
2. `release_blockers.yaml`: the claims that must pass before any iteration is sealed, addressed by key.
3. `make validate-registry`, then `make new-iter DOMAIN=ai_labor_reallocation ITER=001` and run the pipeline
   (Agent 1 ingest -> Gate 1.5 audit -> Agent 2 spec -> Agent 3 sim -> Agent 4 red team).

Domain code goes in `pipelines/ingest/` and `pipelines/sim/` inside this folder; reusable pieces
belong in `engine/` (solvers, mechanisms, geo, vision, reporting).
