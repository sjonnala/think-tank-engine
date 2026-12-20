---
name: advance-pipeline
description: Advance the think-tank pipeline by one Claude-owned gate. Reads `make status`, then delegates to the right isolated subagent (epistemic-auditor, formal-modeler or adversarial-red-teamer) and verifies its contract. Use when asked to "run the next step", "audit", "model" or "red-team" an iteration.
argument-hint: "[ITER e.g. 002]"
---

# Advance Pipeline

Pipeline: Agent 1 (Antigravity) -> Gate 1.5 epistemic-auditor -> Agent 2 formal-modeler -> Agent 3 (Antigravity) -> Agent 4 adversarial-red-teamer -> seal -> next iteration.

## Steps
1. Run `make status` (or `make status DOMAIN=<slug> ITER=$ARGUMENTS` if an iteration was given). Pick the lowest open iteration unless one was named.
2. Read its `next:` line and act:
   | next action | what you do |
   |---|---|
   | `epistemic-auditor` | Launch the **epistemic-auditor** subagent with the iteration number. |
   | `formal-modeler` | Launch the **formal-modeler** subagent with the iteration number. |
   | `adversarial-red-teamer` | Launch the **adversarial-red-teamer** subagent with the iteration number. |
   | Agent 1 / Agent 3 (Antigravity) | Stop. Tell the user Antigravity must run that stage; do not write its artifacts or pipeline code. |
   | `make seal` | Ask the user before sealing; then run `make seal DOMAIN=<slug> ITER=XXX` and `make next-iter`. |
3. Give each subagent only: the iteration number, the file paths it must read, and the validation command. Never pass your own opinions of the data, the spec or the results; isolation prevents anchoring (CLAUDE.md rule 1). Run one subagent at a time, never two Claude gates in one subagent.
4. After the subagent returns, run its gate yourself (`make validate-c1-audited|validate-c2|validate-c4 DOMAIN=<slug> ITER=XXX`) and report PASS/FAIL with the errors verbatim. Do not fix the artifact in the main context; send it back to the same subagent.
5. Finish with `make status DOMAIN=<slug> ITER=XXX` so the user sees the next action.
