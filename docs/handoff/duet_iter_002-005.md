# Handoff to Duet: iterations iter_002 → iter_005

Written 2026-12-13 after `iter_001` was sealed. This file is the starting brief for an unattended overnight run.
Read it, then `CLAUDE.md`, `AGENTS.md` and `README.md`, before touching anything.

## 1. Where the repo stands on `main`

| Commit | Stage | Who |
|---|---|---|
| `8e31d3d` | Bootstrap: contracts, agent rules, 3 sample artifacts | bootstrap agent |
| `bef4df3` | iter_001 C1: raw world state ingested | Antigravity (Agent 1) |
| `c16c545` | iter_001 C1: epistemic audit passed (Gate 1.5) | Claude `epistemic-auditor` |
| `b5137be` | iter_001 C2: mechanism spec validated | Claude `formal-modeler` |
| `89faf22` | iter_001 C3: simulation results validated | Antigravity (Agent 3) |
| `d6aefaf` | Contracts hardened with lineage checks, tests, `advance-pipeline` skill | Claude |
| `df5b1d1` | iter_001 C4: red-team audit validated | Claude `adversarial-red-teamer` |
| `f348811` | iter_001 sealed (`runs/iter_001/MANIFEST.sha256`) | Claude |
| this commit | Bootstrap samples moved to `examples/bootstrap/`; this handoff | Claude |

`make status` should show only `iter_001 [sealed]` with C1–C4 PASS. `make test` passes (41 tests).

### Preserved evidence from other agents
- `runs/iter_001/` is sealed and immutable. Every artifact there is evidence: never edit, move or re-seal it.
  `make verify-seal ITER=001` must keep passing.
- `examples/bootstrap/` holds the three bootstrap sample artifacts that used to sit at `runs/iter_002..004/`
  (see its README). They are a different scenario and do not validate. Keep them; do not move them back.
- Each commit above is the audit trail of which agent produced which stage. Keep one commit per validated stage.

## 2. What has been researched and decided so far (iter_001)

**Domain:** wealth transfer + domestic elder-care robotics-as-a-service (RaaS) in Seattle / King County, WA.

**Sources (world state, audited):** `fed_dfa_2026`, `census_acs_king_county`, `bls_oews_seattle_2025` (empirical primary,
low bias); `carescout_cost_of_care_2025` (secondary, commercial stake); `raas_industry_projections_2026` (projection,
commercial stake — never a hard invariant).

**Policy levers (`tunable_levers`):** RaaS means-tested voucher V ∈ [0, 500] USD/month; estate-transfer care earmark
τ ∈ [0, 0.05]; human caregiver wage floor F ∈ [20, 35] USD/h.

**Objectives (minimise):** O1 ADL-weighted unmet care share; O2 net public cost per household-month; O3 catastrophic
care-spending rate in the bottom income half. Leader score J = 0.40·O1/O1_SQ + 0.30·(O2−O2_SQ)/max(|O2_SQ|,50) + 0.30·O3/O3_SQ.

**Model:** monthly Stackelberg ABM, 144 months, 2,000 households, 10 agencies in 5 zones, 1 vendor, Shapley-shared pooled
shifts, spatial matching, 4 scenarios (SC_CENTRAL, SC_VENDOR, SC_CH2, SC_CH3), 16 seeds. 13,920 runs.
Code: `pipelines/sim/sim_iter_001.py`. Pareto frontier: 18 policies.

**Red-team verdict on the top policy `SC_CENTRAL_V200_tau0.0500_F23`:** it wins on estate revenue, not on care.
Coverage is no better than status quo (O1 0.6323 vs 0.6305). Critical findings: J is dominated by revenue (all 18
frontier points at τ = 0.05); the wage floor is inert because the gray wage is pegged to the agency wage (gray share 97%
of paid hours); agencies accept 0.49% of Medicaid hours and O2 counts that rationing as savings; a 30% gray-aide loss
or a 30% asset drawdown makes x* worse than status quo. Full list: `runs/iter_001/04_redteam_audit.json` (16 findings).

**Shocks iter_002 must integrate (all 16 appear in `next_iter_shocks`; `make validate-c2` checks each one is in
`shock_integration`):** `O2_definition`, `medicaid_access_constraint` (proposed lever `r_mcd_index`), `pi_det`,
`gray_sector_aide_headcount`, `household_assets_L_R_E`, `eps_av`, `m0`, `c_full`, `r_mcd0`, `o_j`, `fr`,
`vendor_oop_rebate`, `m_kt`, `p_gray_t`, `formal_hour_credit_usd` (proposed lever), `sweep_grid.seeds`.
Two of these add new policy levers and one redefines O2. They are model changes for Agent 2 to formalise, not just
parameter shocks. A new lever needs a bounded entry in `tunable_levers`, which means a new audited world state (step 1b).

**Known defects to fix in iter_002 sim code:** `ch1_rev_coverage` divides by zero when outlays are 0; the calibration
sanity check ran on the 16-seed aggregate instead of per run (seeds 105, 109, 111, 112, 114, 115 fail individually).

## 3. The overnight prompt (paste this to Duet)

```text
Repository: git@github.com:sjonnala/think-tank-engine.git. Clone it, run `make setup`, and create branch
`duet/iter-002-005` from main. First read docs/handoff/duet_iter_002-005.md, CLAUDE.md, AGENTS.md and README.md.
Run `make status` and `make test`; both must show iter_001 sealed and all tests passing before you start.

Run 4 consecutive think-tank iterations, iter_002 through iter_005. For each iteration N (previous = N-1):

0. Run `make status`. Run `make next-iter` (never FORCE=1, never `new-iter` on an existing folder).
1. World state.
   a. If no shock in iter_{N-1}/04_redteam_audit.json needs a new variable or lever: copy
      runs/iter_{N-1}/01_world_state.json and 01_dataset.parquet into runs/iter_N/, set run_id to iter_N,
      keep epistemic_status "audited", and pass `make validate-c1-audited ITER=N`.
   b. If a shock needs a new variable or lever (iter_002 does: r_mcd_index, formal_hour_credit_usd): extend the
      ingest in pipelines/ingest/ (new file ingest_iter_N.py; keep older versions), harvest primary empirical data with
      your browser, record each source's URL, access date, source_type, incentive_bias and cui_bono_note, write the
      world state with epistemic_status "raw", pass `make validate-c1 ITER=N`, then invoke the `epistemic-auditor`
      subagent in a fresh context and pass `make validate-c1-audited ITER=N`. Projections, press releases and
      advocacy figures never go in hard_invariants.
2. Invoke the `formal-modeler` subagent in a fresh context to integrate every shock from
   runs/iter_{N-1}/04_redteam_audit.json into runs/iter_N/02_mechanism_spec.yaml (each one in shock_integration).
   Pass `make validate-c2 ITER=N`.
3. Simulation. Copy the previous sim to pipelines/sim/sim_iter_N.py (keep older versions unchanged) and implement the
   new spec exactly; if the spec is ambiguous or infeasible, stop and report the line instead of patching the math.
   Fix the known iter_001 defects listed in the handoff. Seed every RNG from sweep_grid.seeds. Record spec_sha256,
   seeds_run, n_runs and code_ref. Compute budget: up to [BUDGET — e.g. 15,000 runs and 2 hours] per iteration is
   pre-approved; anything larger is not, so reduce the grid and say so in anomalies. Pass `make validate-c3 ITER=N`.
   Note: this step edits Antigravity-owned code with the owner's approval for this run only; list every sim change
   per iteration in the PR.
4. Invoke the `adversarial-red-teamer` subagent in a fresh context (no auditor or modeler output in its prompt beyond
   the file paths) to attack the top Pareto policy of runs/iter_N/03_sim_results.json. Pass `make validate-c4 ITER=N`.
5. Run `make seal ITER=N` and `make verify-seal ITER=N`.
6. Commit after each validated stage with messages in the existing style, e.g. "iter_002: c2 mechanism spec validated",
   and "iter_002: sealed" for the manifest. Push the branch after every commit.

Never edit, move or re-seal runs/iter_001/ or anything in examples/bootstrap/. Never change contracts/ except to add
optional fields; run `make test` after any contract change. Never push to main or merge anything.

Stop rule: if any gate still fails after 3 repair attempts, commit what validates, push, and open the PR as a draft
titled "[blocked] iter_N stage CX", stating the failing command, its output and what you tried. Do not continue to
later iterations past a failed gate.

When iter_005 is sealed: run `make test` and `make status`, then open a PR from duet/iter-002-005 to main with an
executive summary:
- which policies (lever combinations) stayed on the Pareto frontier in every iteration, and which were knocked off,
  in which iteration, by which shock;
- for each surviving policy, J, O1, O2 and O3 medians and p90 per iteration;
- which iter_001 critical findings were fixed by the mechanism changes and which still bite;
- every change to world state sources, levers, contracts and sim code, per iteration;
- open shocks from iter_005 that the next run must integrate.
```

Set `[BUDGET]` before sending. `AGENTS.md` requires a human-approved plan for sweeps over 500 runs or 10 minutes, and
nobody is awake to approve one overnight, so the prompt must state the pre-approved budget explicitly.

## 4. How to hand off
1. Confirm `main` on GitHub includes this commit (`git log origin/main --oneline -1`).
2. Fill in `[BUDGET]` in the prompt above.
3. Post the prompt in the Duet channel with a link to this file on `main`.
4. In the morning: open the PR (or the `[blocked]` draft), run `make status` and `make verify-seal` for each new
   iteration on the branch, and review the sim-code changes separately from the results before merging.
5. Tell Antigravity and any other local checkout to `git pull` before working: `runs/iter_002..004` no longer exist on main.
