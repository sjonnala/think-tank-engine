---
name: ingest-dataset
description: Ingest public empirical data into domains/<slug>/runs/iter_XXX/01_dataset.parquet and a raw 01_world_state.json. Use when starting a new iteration or refreshing data for a domain.
---

# Ingest Dataset (Agent 1)

## Steps
1. Confirm the target iteration (`make new-iter DOMAIN=<slug> ITER=XXX`) and read `engine/contracts/c1_world_state.py`.
2. List candidate sources. For each, record `source_id`, `publisher`, `source_type`, `incentive_bias` and a `cui_bono_note`. Prefer primary empirical sources (BLS, Census, Fed DFA, World Bank, OWID, IEA).
3. Write an ETL script in `domains/<slug>/pipelines/ingest/` (one file per source, deterministic, idempotent). Save raw downloads to `data/raw/` (git-ignored).
4. Normalize into one Parquet file at `domains/<slug>/runs/iter_XXX/01_dataset.parquet` with units in column metadata.
5. Compute min, max, mean, median and p90 locally; set `is_skewed_domain: true` where appropriate.
6. Separate hard invariants (measured, neutral sources) from `uncertain_priors` (projections, advocacy) and `tunable_levers`.
7. Draft at least 2 `counter_hypotheses`; the auditor will sharpen them.
8. Write `01_world_state.json` with `epistemic_status: "raw"` and the SHA-256 of the Parquet file.
9. Run `make validate-c1 DOMAIN=<slug> ITER=XXX`, fix errors, then stop and hand off to the `epistemic-auditor`.

## Do not
- Paste raw rows into chat or into JSON.
- Mark the state `audited` yourself.
