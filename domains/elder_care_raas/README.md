# elder_care_raas cartridge

Wealth transfer + domestic elder-care robotics-as-a-service (RaaS) in Seattle, WA: a Stackelberg
planner over a Mesa agent-based model (`archetype: stackelberg_abm`).

| Path | What it holds |
|---|---|
| `domain.yaml` | slug, archetype, main data sources, lever units, dependency notes |
| `release_blockers.yaml` | key-addressed release blockers (enforced from iter_009) |
| `runs/iter_001` ... `runs/iter_008` | the iteration artifacts, moved byte-for-byte from the old root `runs/` |
| `runs/iter_009`, `runs/iter_010` | later iterations, written in place |
| `runs/iter_009`, `runs/iter_010` | later iterations, written in place |
| `runs/iter_005_AUDIT_NOTE.md`, `runs/iter_006_AUDIT_NOTE.md` | audit-note overrides read by the gates |
| `pipelines/ingest/ingest_iter_NNN.py` | Agent 1 ingest per iteration (archived) |
| `pipelines/sim/sim_iter_NNN.py` | Agent 3 simulation per iteration (archived) |
| `pipelines/analysis/` | one-off audit report generators (write to the repo-root `reports/`) |

Status: iter_001-005 sealed (iter_005 as `sealed_with_known_blocker_claim12`); iter_006-010 are
unsealed diagnostics (each fails a release blocker; see `reports/iter_0NN_*summary.md`). Run
`make status DOMAIN=elder_care_raas`.

The world states in `runs/` record legacy paths such as `runs/iter_003/01_dataset.parquet`. The gates
resolve them to `domains/elder_care_raas/runs/iter_003/...` in memory; the files are never edited.
Archived scripts changed only in how they locate `runs/` (see the refactor PR).

## v1 closure (stopping rule)

Adopted by the project owner on 2026-12-20. The cartridge reaches **v1 closure** ("mature / frozen") at
iteration `NNN` when both hold:

1. `make verify-seal DOMAIN=elder_care_raas ITER=NNN STRICT=1` passes: every `release_blockers.yaml` claim
   and hard feasibility gate is verified across 64 seeds, with zero audit-note exceptions.
2. `runs/iter_NNN/04_redteam_audit.json` has zero `critical` or `high` vulnerabilities that demonstrate,
   with a probe, a break of a `release_blockers.yaml` claim or a hard feasibility gate (`K1`-`K8`, `K3s`)
   on the recommended policy.

`medium` and `low` findings, and extensions that do not break a gate, go to the v2 backlog instead of
forcing another iteration. A further iteration runs only if a red-team probe shows that a deferred shock
flips a hard gate or a release blocker to FAIL.

The rule lives here and in the closure reports (`reports/iter_NNN_closure_summary.md`) and the registry
`notes`; it adds no keys to `domain.yaml` or `release_blockers.yaml`, whose schemas forbid extra fields.

### Evaluation: iter_010 (2026-12-20)

- Condition 1: **not met.** `make validate-all ITER=010 STRICT=1` fails at C3 on CLAIM-47 (no feasible policy, 0/11 members),
  so iter_010 is not sealed. CLAIM-12 and CLAIM-38 pass.
- Condition 2: **not met.** The red team found one critical break (K3s / CLAIM-47 under estate avoidance that rises with a rate
  cut) and one high break (TRP when the payer pays 90% of the clawback) on the closest member, T09.
- iter_011 trigger: **not fired.** No deferred shock flipped a gate in the red team's probes.

v1 closure is not reached. Details and the v2 backlog: `reports/iter_010_closure_summary.md`.
