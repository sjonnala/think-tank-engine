"""Claim gates: Release blocker claims and unverified PASS clauses in C3 anomalies.

Moved verbatim from contracts/lineage.py (check_claim_gates and its three regexes). A spec invariant
containing the words "Release blocker" makes its [CLAIM-N] a blocker; C3 must report it as PASS.
`extra_release_blockers` lets a cartridge's release_blockers.yaml add blockers by claim key for
iterations at or after its `enforce_from_iter` (engine/gates/release_blockers.py); for archived
iterations it is empty, so their gate outcomes are unchanged.
"""
from __future__ import annotations

import re
from typing import Iterable

from engine.contracts.c2_mechanism_spec import MechanismSpecContract
from engine.contracts.c3_sim_results import SimResultsContract

CLAIM_ID_RE = re.compile(r"\[(CLAIM-\d+)\b[^\]]*\]")
CLAIM_RESULT_RE = re.compile(r"^\[(CLAIM-\d+)\b[^\]]*\]\s+(PASS|FAIL):(.*)$")
UNVERIFIED_CLAUSE_RE = re.compile(
    r"(?:\b(?:for|in)\s+0/[1-9]\d*\b|\b(?:unverified|not\s+(?:verified|checked|enforced|exercised|evaluated)|clause\s+omitted|skipped|omitted)\b)",
    re.I,
)


def check_claim_gates(
    spec: MechanismSpecContract,
    obj: SimResultsContract,
    *,
    acknowledged_claims: set[str] | None = None,
    extra_release_blockers: Iterable[str] = (),
) -> list[str]:
    """Fail if any Release blocker claim fails/is missing, or any PASS claim admits an unverified/0-of-N clause."""
    errors: list[str] = []
    acked = acknowledged_claims or set()

    release_blockers: list[str] = []
    for inv in spec.invariants_to_assert:
        if "release blocker" in inv.lower():
            m = CLAIM_ID_RE.search(inv)
            if m and m.group(1) not in release_blockers:
                release_blockers.append(m.group(1))
    for cid in extra_release_blockers:
        if cid not in release_blockers:
            release_blockers.append(cid)

    claim_results: dict[str, tuple[str, str]] = {}
    for anom in obj.anomalies:
        m = CLAIM_RESULT_RE.match(anom)
        if not m:
            continue
        cid, verdict, rest = m.groups()
        if cid not in claim_results or claim_results[cid][0] == "PASS":
            claim_results[cid] = (verdict, rest)
        if verdict == "PASS" and cid not in acked and UNVERIFIED_CLAUSE_RE.search(rest):
            errors.append(
                f"{cid}: reported PASS with an unverified or 0/N clause ({rest.strip()[:160]})."
            )

    for cid in release_blockers:
        if cid in acked:
            continue
        if cid not in claim_results:
            errors.append(f"{cid}: marked 'Release blocker' in spec but has no PASS/FAIL entry in anomalies.")
        elif claim_results[cid][0] != "PASS":
            errors.append(f"{cid}: marked 'Release blocker' in spec and failed ({claim_results[cid][0]}).")

    return errors
