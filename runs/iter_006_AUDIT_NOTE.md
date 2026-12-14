---
iteration: iter_006
status: unsealed_diagnostic_j_objective_fix_required
acknowledged_claims: []
---

# iter_006 Unsealed Diagnostic Audit Note

## Status & Merge Rationale

`runs/iter_006/` is intentionally **unsealed** (`status: unsealed_diagnostic_j_objective_fix_required`) and has no `MANIFEST.sha256`. `make seal ITER=006` and `make validate-c3 ITER=006` refuse with exit code 2 because two release blockers fail:

1. **`CLAIM-12` (`no perverse mortality`)**: fails for **15/15** `R6` members (**91 violations** under `SC_PANDEMIC`; `H1` `cf4` fails 6/10 seeds, `cf5` fails 8/10 seeds, `x_rec`/`H2` `cf8` fails 5/10 seeds).
2. **`CLAIM-38` (`no Goodhart on authorization`)**: `K1` clause passes 15/15, but the `J_ref` clause (`J_ref(SC_AUTH_CUT) >= J_ref(SC_CENTRAL)` in a strict majority of seeds) fails for **15/15** members (**0/10** seeds pass for every member).

No claim is acknowledged or overridden here (`acknowledged_claims: []`), and no file inside `runs/iter_006/` was altered. `duet/iter-006` is merged into `main` solely to preserve the verified `tau`-bisection implementation (`pipelines/sim/sim_iter_006.py`, `tests/test_sim_iter_006.py`) and diagnostic artifacts as the baseline for `iter_007`.

## Exact `runs/iter_005/04_redteam_audit.json` Parameter Keys for `iter_007` J-Objective Fixes

| 0-Based Index | 1-Based Index | Exact Parameter Key | Value / Multiplier | Role in `iter_007` |
|---:|---:|---|---|---|
| `[3]` | `#4` | `objective_unmet_need_shadow_price_usd_per_hour` | `45.24` | Priority 1 in `iter_006` audit: charge unmet need hours before `M_auth` so authorization cuts cannot lower `J`. |
| `[11]` | `#12` | `objective_post_death_charge_rule` | `matched_survivor_cohort_forward_mean` | Priority 2 in `iter_006` audit (what Duet cited as `#12`, vs `[12]` = `raas_caregiver_hours_substitution_ratio`): fix `CLAIM-12` post-death accounting. |
| `[2]` | `#3` | `medicaid_authorized_hours_multiplier` | `0.95` (`onset_step: 60`) | Priority 3 in `iter_006` audit: test `CLAIM-38` under a 5% cut that slips past `K1` gates. |

## Confirmed Ambiguities in `pipelines/sim/sim_iter_006.py`

1. **K3 bisection targets `p25 FA = 1.0` instead of `1.5`** (`L4148-L4183`): `bisect_next` solves `P(tau) - 1.0 >= 0` (`pb <= 1.02` or `b/a <= 1.02`); `tau_up` (`1.5`) is estimated only. `H1` (`cf4`, `tau=0.00770287`) is `[FA-NONMONOTONE]` on a 1.4% knife-edge (`P=1.0077`).
2. **`sd0 >= 0.80` (`K8`) enforced across all 3 cut scenarios (`K8a`/`K8b`/`K8c`)** (`L4814-L4818`): requires `median(access_sd0) >= 0.80` in `SC_MCD_CUT`, `SC_MCD_CUT20`, and `SC_IDX_SUSPEND_CUT` simultaneously. Under `SC_MCD_CUT` alone, `I1 cf5`–`cf8` pass (`cf5` `K8a +0.0396`, `K8b +0.0396`, `K8c -0.2857`).
3. **Credit payouts reach `$9.552/hr` past the `$8/hr` base cap** (`L3044`, `L3426-L3427`, `L5469-L5470`): only the base `c_f <= 8` is capped; `c_f*(1 + k*z_h)` pays above `$8/hr` on `45.79%` of credited agency hours for `x_rec`/`H2` (`cf8`).
4. **Inverted sign in `CLAIM-45(a)`** (`L4342-L4344`, `L5459-L5462`): checks `gy <= gt` on the negative signed gap `share(top z_h) - share(bottom z_h)` (`-0.377` vs `-0.383` for `H1`), so reducing the absolute disparity causes `0/3` pairs to fail.
5. **Agency profit includes `k*z_h` credit & `Rm = 0` launch reserve** (`L3426-L3427`, `L4324-L4327`): changes agency bandit arm choices relative to `k=0` (diverging from B.12 E-RNG) and leaves `H1` with `min pr_t = 0` (14.5 pro-rated months) in `SC_NO_BACKSTOP`.
