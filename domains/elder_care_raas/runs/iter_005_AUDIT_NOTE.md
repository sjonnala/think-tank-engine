---
iteration: iter_005
status: sealed_with_known_blocker_claim12
acknowledged_claims:
  - CLAIM-12
  - CLAIM-38
---

# iter_005 Post-Seal Audit Note & Historical Override

## Summary Status

`runs/iter_005/` is re-labeled in pipeline summary metadata (`make status`, `contracts/validate.py status --json`, `make verify-seal ITER=005`) as **`sealed_with_known_blocker_claim12`**.

All five artifacts hashed in `runs/iter_005/MANIFEST.sha256` (`01_dataset.parquet`, `01_world_state.json`, `02_mechanism_spec.yaml`, `03_sim_results.json`, `04_redteam_audit.json`) remain **byte-for-byte unmodified** to preserve the sealed historical record.

## Known Failures & Historical Override Scope

1. **`CLAIM-12` (`no perverse mortality`) — Release Blocker (`FAIL`)**
   - In `runs/iter_005/02_mechanism_spec.yaml`, `CLAIM-12` is tagged:
     `Release blocker: no decision is sealed while it fails [D30].`
   - In `runs/iter_005/03_sim_results.json`, `CLAIM-12` failed with **89 violations** across 5 of 14 `R` members × 10 calibrated seeds (e.g., seed 104 `V0_tau0.015_F30_I1_cf4_sc1_L0_cap2_sb0_rm0`: `J_ref 1.1788 < 1.2090` under `SC_PANDEMIC`), yet `iter_005` was sealed before automated claim-gate enforcement existed in `contracts/validate.py`.
2. **`CLAIM-38` (`no Goodhart on authorization`) — Unverified / Failing Second Clause (`PASS` printed with `0/14` J-clause pass)**
   - `runs/iter_005/03_sim_results.json` logged `[CLAIM-38 no Goodhart on authorization] PASS: ... J_ref(AUTH_CUT) >= J(CENTRAL) in most seeds for 0/14 members` because `pipelines/sim/sim_iter_005.py` enforced only the `K1` clause and ignored the `J_ref` clause.
3. **Dropped Constraints (`K4`, `K1s`) & Leader Verdict**
   - `K4` (`O1_alive` coverage gain) and `K1s` (`SC_IDX_SUSPEND_CUT` access >= 0.90) were dropped in final selection (`0/14` passed `K1s`); the leader decision remained `SQ` (`[SQ-PREFERRED]`, `J(x_rec) - J(SQ) = +0.4081`).

## Gatekeeper Enforcement & Remediation Tracking

- `contracts/lineage.py`, `contracts/validate.py`, and `Makefile` now enforce release-blocker and multi-clause claim gates on `validate-c3`, `seal`, and `verify-seal`.
- `seal` never accepts an audit-note override; this note solely records the historical acknowledgment for the already-sealed `iter_005` (`--strict` / `STRICT=1` still fails on `CLAIM-12` and `CLAIM-38`).
- Remediation is queued in `runs/iter_005/04_redteam_audit.json` (`next_iter_shocks`) for `iter_006`:
  - `objective_post_death_charge_rule` (`matched_survivor_cohort_forward_mean`)
  - `medicaid_authorized_hours_multiplier` (enforce `CLAIM-38` `J_ref` clause)
  - `objective_unmet_need_shadow_price_usd_per_hour` (`45.24`)
