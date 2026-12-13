# Bootstrap sample artifacts (preserved, not part of the iteration chain)

These three files were added by the bootstrap commit `8e31d3d` ("chore: bootstrap think-tank-engine contracts and agent rules")
at `runs/iter_002/`, `runs/iter_003/` and `runs/iter_004/`. Each is a format sample for one handoff stage, from a different
scenario (junior-worker retraining and apprenticeship credits), and each is labelled `run_id: iter_001`.

They were moved here unchanged with `git mv` on 2026-12-13, after `iter_001` (elder-care wealth transfer, Seattle) was sealed.
In `runs/` they blocked `make next-iter` and `make new-iter ITER=002`, because the gatekeeper treats every `runs/iter_XXX/`
folder as a real iteration. Their history is intact: `git log --follow examples/bootstrap/iter_002/02_mechanism_spec.yaml`.

| Original path | Stage | Content |
|---|---|---|
| `runs/iter_002/02_mechanism_spec.yaml` | C2 sample | Stackelberg ABM for junior workers (employment, Gini, fiscal cost) |
| `runs/iter_003/03_sim_results.json` | C3 sample | One Pareto policy `pol_14` (retraining voucher, apprenticeship credit) |
| `runs/iter_004/04_redteam_audit.json` | C4 sample | Apprentice-cycling Goodhart exploit; two shocks |

They predate the hardened contracts in `d6aefaf` and do not validate against current C2–C4. Use them as reference only.
Do not move them back into `runs/`.
