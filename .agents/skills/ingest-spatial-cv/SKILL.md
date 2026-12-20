---
name: ingest-spatial-cv
description: Add the optional H3 GeoParquet spatial layer and computer-vision asset inventories (Prithvi / SAM 3, or the seeded mock) to a raw 01_world_state.json. Use only when an iteration's question needs spatial or imagery-derived asset counts.
---

# Ingest Spatial + CV Layer (Agent 1 add-on)

Optional. Iterations without it (elder_care_raas iter_001-008) stay valid; the contract fields are additive. The layer path is recorded in canonical form (`domains/<slug>/runs/iter_XXX/01_spatial_state.geoparquet`).

## Steps
1. Run the main ingest first (`ingest-dataset` skill) so `domains/<slug>/runs/iter_XXX/01_world_state.json` exists with `epistemic_status: "raw"` and `make validate-c1 DOMAIN=<slug> ITER=XXX` passes.
2. Read `engine/contracts/c1_world_state.py` (`SpatialLayerSpec`, `CVAssetInventory`, `ConfidenceInterval`).
3. Run the add-on. The default mode is the seeded mock, which needs no weights:
   `python engine/geo/ingest_spatial_cv.py --domain <slug> --iter XXX --mode mock_calibrated --seed 7`
   Defaults: City of Seattle bbox, H3 resolution 8, `h3_hex` aggregation, `sam3` profile. Use `--bbox min_lat,min_lon,max_lat,max_lon`, `--res` and `--aggregation region_total` to change them.
4. The script refuses a sealed iteration or an audited world state. It writes `domains/<slug>/runs/iter_XXX/01_spatial_state.geoparquet`, adds a `remote_sensing_foundation` source (the layer) and a `cv_inference` source (the inventories), sets `spatial_layer` and `cv_asset_inventories`, keeps the status `raw`, and runs the C1 gate.
5. Run `make validate-c1 DOMAIN=<slug> ITER=XXX`, then hand off to the `epistemic-auditor`.

## Rules the contract enforces
- `remote_sensing_foundation` and `cv_inference` sources can never back `hard_invariants`.
- Every estimate (count, optional capacity) must sit inside its CI; capacity value, unit and CI come together or not at all.
- `h3_hex` inventories need a `spatial_layer` at the same `h3_resolution`.
- An audited world state rejects any inventory with `validation_precision < 0.70`.
- Every `source_id` must be listed in `sources`. C1 checks the GeoParquet path, presence, SHA-256, declared columns and row count.

## Real models (local weights only)
The Prithvi and SAM 3 adapters in `engine/vision/asset_extractor.py` never download weights and import torch only when called. To use one:
1. Install the vision stack yourself (not in `requirements.txt`): torch plus `terratorch` for Prithvi, or the `sam3` package for SAM 3. Ask before adding any of these to the repo.
2. Put the weights on local disk and point the adapter at them:
   - Prithvi: `--weights /models/prithvi-eo` or `export THINK_TANK_PRITHVI_WEIGHTS=/models/prithvi-eo`
   - SAM 3: `--weights /models/sam3` or `export THINK_TANK_SAM3_WEIGHTS=/models/sam3`
   The adapter sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` before importing anything.
3. `--mode model` checks the weights and imports, then stops: `detect()` is not wired in yet. Fill it in so it returns per-hex detections; calibration and the contract stay the same.

## Do not
- Put raw imagery, tiles, base64 or per-detection rows in any JSON. Per-hex counts go in the GeoParquet only.
- Cite `mock_calibrated` numbers as real-world evidence; its source notes say so.
- Write into `domains/<slug>/runs/` of a sealed or audited iteration, or mark the state `audited` yourself.
