"""Gatekeeper CLI for the think-tank pipeline.

Usage (run from anywhere; paths resolve to the repository root):
    python contracts/validate.py <c1|c2|c3|c4> <ITER> [--require-audited] [--strict]
    python contracts/validate.py status [ITER]                              # pipeline status / next action
    python contracts/validate.py seal <ITER>                                # freeze a completed iteration
    python contracts/validate.py verify-seal <ITER> [--strict]              # detect edits or claim-gate failures
    python contracts/validate.py next-iter                                  # create the next iteration dir

C1 also checks 01_dataset.parquet's SHA-256 and, when the optional spatial_layer is set,
01_spatial_state.geoparquet (path, presence, SHA-256, declared columns, row count).

Exit code 0 = pass, 1 = fail.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lineage  # noqa: E402

ROOT = Path(os.environ.get("THINK_TANK_ROOT", Path(__file__).resolve().parent.parent))


def _iter_arg(value: str) -> str:
    value = value.removeprefix("iter_")
    if not (value.isdigit() and len(value) == 3):
        sys.exit(f"[FAIL] ITER must be a 3-digit number like 001, got '{value}'")
    return value


def cmd_stage(stage: str, iter_num: str, require_audited: bool, strict: bool) -> int:
    if require_audited and stage != "c1":
        sys.exit("[FAIL] --require-audited applies to c1 only")
    if strict and stage != "c3":
        sys.exit("[FAIL] --strict applies to c3 or verify-seal only")
    r = lineage.validate_stage(
        ROOT,
        stage,
        iter_num,
        require_audited=require_audited,
        allow_audit_override=not strict,
    )
    path = f"runs/iter_{iter_num}/{lineage.STAGES[stage][0]}"
    if r.passed:
        print(f"[PASS] {stage.upper()} validated (schema + lineage): {path}")
        return 0
    print(f"[FAIL] {stage.upper()} {path}")
    for e in r.errors:
        print(f"  - {e}")
    return 1


def cmd_status(iter_num: str | None, as_json: bool) -> int:
    iters = [iter_num] if iter_num else lineage.list_iterations(ROOT)
    if not iters:
        print("No iterations under runs/. Start with: make new-iter ITER=001")
        return 0
    report = [lineage.iteration_status(ROOT, n) for n in iters]
    if as_json:
        print(json.dumps(report, indent=2))
        return 0
    for st in report:
        seal = st.get("status", "sealed" if st["sealed"] else "open")
        if st["sealed"] and not st["seal_intact"]:
            seal = "SEAL BROKEN"
        print(f"{st['iteration']}  [{seal}]")
        if st.get("audit_note"):
            acked = ", ".join(st.get("acknowledged_claims") or []) or "none"
            print(f"  note: {st['audit_note']} (acknowledged: {acked})")
        for stage, s in st["stages"].items():
            mark = "PASS" if s["passed"] else ("FAIL" if s["present"] else " -- ")
            print(f"  {stage.upper()} {mark}")
            for e in s["errors"] if s["present"] else []:
                print(f"       {e[:220]}")
        for e in st["seal_errors"]:
            print(f"  ! {e}")
        print(f"  next: {st['next_action']}\n")
    return 0


def cmd_seal(iter_num: str) -> int:
    errors = lineage.seal(ROOT, iter_num)
    if errors:
        print(f"[FAIL] cannot seal iter_{iter_num}:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(f"[PASS] sealed runs/iter_{iter_num}/{lineage.MANIFEST_NAME}")
    return 0


def cmd_verify_seal(iter_num: str, strict: bool) -> int:
    errors = lineage.verify_seal(ROOT, iter_num, allow_audit_override=not strict)
    if errors:
        print(f"[FAIL] iter_{iter_num} seal check:")
        for e in errors:
            print(f"  - {e}")
        return 1
    note = lineage.load_audit_note(ROOT, iter_num)
    if not strict and note.get("status"):
        print(
            f"[PASS] iter_{iter_num} matches its manifest "
            f"[status: {note['status']}; override in {note['path']}]"
        )
    else:
        print(f"[PASS] iter_{iter_num} matches its manifest")
    return 0


def cmd_next_iter(force: bool) -> int:
    iters = lineage.list_iterations(ROOT)
    nxt = f"{int(iters[-1]) + 1:03d}" if iters else "001"
    if iters and not lineage.is_sealed(ROOT, iters[-1]) and not force:
        print(
            f"[FAIL] iter_{iters[-1]} is not sealed. Finish it (all 4 gates) and run "
            f"`make seal ITER={iters[-1]}` first, or pass FORCE=1."
        )
        return 1
    d = lineage.iter_dir(ROOT, nxt)
    d.mkdir(parents=True, exist_ok=False)
    print(f"Initialized runs/iter_{nxt}/")
    return 0


def cmd_new_iter(iter_num: str) -> int:
    d = lineage.iter_dir(ROOT, iter_num)
    if d.exists():
        print(f"[FAIL] runs/iter_{iter_num}/ already exists; iterations are immutable.")
        return 1
    d.mkdir(parents=True)
    print(f"Initialized runs/iter_{iter_num}/")
    return 0


def main(argv: list[str]) -> int:
    flags = {a for a in argv if a.startswith("--")}
    args = [a for a in argv if not a.startswith("--")]
    if not args:
        print(__doc__)
        return 1
    cmd = args[0]
    if cmd in lineage.STAGES and len(args) == 2:
        return cmd_stage(
            cmd,
            _iter_arg(args[1]),
            "--require-audited" in flags,
            "--strict" in flags,
        )
    if cmd == "status":
        return cmd_status(_iter_arg(args[1]) if len(args) > 1 else None, "--json" in flags)
    if cmd == "seal" and len(args) == 2:
        return cmd_seal(_iter_arg(args[1]))
    if cmd == "verify-seal" and len(args) == 2:
        return cmd_verify_seal(_iter_arg(args[1]), "--strict" in flags)
    if cmd == "next-iter":
        return cmd_next_iter("--force" in flags)
    if cmd == "new-iter" and len(args) == 2:
        return cmd_new_iter(_iter_arg(args[1]))
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
