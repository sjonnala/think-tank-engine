---
trigger: glob
globs: "pipelines/ingest/**,runs/**/01_*"
description: Enforces Parquet/JSON schema compliance and source tagging for ingested data.
---

# Data Hygiene

1. Tabular data goes to `runs/iter_XXX/01_dataset.parquet` (Apache Parquet). Never CSV in `runs/`.
2. `01_world_state.json` must conform to `contracts/c1_world_state.py`. Write it with `epistemic_status: "raw"`; only the `epistemic-auditor` may set `"audited"`.
3. Record `checksum_sha256` of the Parquet file and explicit units for every metric.
4. Every metric references a `source_id` listed in `sources`, each tagged with `source_type`, `incentive_bias` and `cui_bono_note`. Never silently drop a source.
5. For skewed domains (wealth, income, adoption, market size) compute `median` and `p90` locally from the dataset; never report only a mean.
6. Put projections and advocacy/media figures in `uncertain_priors`, never in `hard_invariants`.
7. Never overwrite a previous `runs/iter_*` directory. Raw downloads live outside `runs/` (e.g. `data/raw/`, git-ignored).
8. Run `make validate-c1 ITER=XXX` before handoff.
