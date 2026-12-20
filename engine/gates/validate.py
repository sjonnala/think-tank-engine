"""Gatekeeper CLI for the think-tank pipeline.

Usage (run from anywhere; paths resolve to the repository root):
    python engine/gates/validate.py [--domain SLUG] <c1|c2|c3|c4> <ITERS> [--require-audited] [--strict]
    python engine/gates/validate.py [--domain SLUG] all <ITERS> [--strict]       # C1 (audited), C2, C3, C4
    python engine/gates/validate.py [--domain SLUG] status [ITERS] [--json]       # pipeline status / next action
    python engine/gates/validate.py [--domain SLUG] seal <ITER>                   # freeze a completed iteration
    python engine/gates/validate.py [--domain SLUG] verify-seal <ITERS> [--strict]
    python engine/gates/validate.py [--domain SLUG] next-iter [--force]           # create the next iteration dir
    python engine/gates/validate.py [--domain SLUG] new-iter <ITER>
    python engine/gates/validate.py validate-registry                            # registry.yaml + every cartridge
    python engine/gates/validate.py list-domains
    python engine/gates/validate.py new-domain <SLUG> [--archetype A] [--display-name NAME]

SLUG defaults to elder_care_raas; iterations live under domains/<SLUG>/runs/iter_NNN/.
ITERS is one iteration (005 or iter_005), a range (001..005) or a comma list (001,003).
`all` runs the four gates in order for each iteration and stops that iteration at its first failing
gate (as `make validate-all` always has), then goes on to the next iteration.

C1 also checks 01_dataset.parquet's SHA-256 and, when the optional spatial_layer is set,
01_spatial_state.geoparquet (path, presence, SHA-256, declared columns, row count). Legacy paths
recorded as runs/iter_NNN/... are resolved to the cartridge in memory; no artifact is rewritten.

Exit code 0 = pass, 1 = fail.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path

import yaml

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_DEFAULT))

from engine.gates import lineage, paths, registry  # noqa: E402
from engine.gates.paths import DEFAULT_DOMAIN  # noqa: E402

ROOT = Path(os.environ.get("THINK_TANK_ROOT", REPO_ROOT_DEFAULT))
_RANGE_RE = re.compile(r"^(?:iter_)?(\d{3})\.\.(?:iter_)?(\d{3})$")


def _iter_arg(value: str) -> str:
    value = value.removeprefix("iter_")
    if not (value.isdigit() and len(value) == 3):
        sys.exit(f"[FAIL] ITER must be a 3-digit number like 001, got '{value}'")
    return value


def _iter_args(value: str) -> list[str]:
    """'005' -> ['005']; '001..003' -> ['001', '002', '003']; '001,003' -> ['001', '003']."""
    m = _RANGE_RE.fullmatch(value)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo > hi:
            sys.exit(f"[FAIL] ITER range '{value}' runs backwards")
        return [f"{n:03d}" for n in range(lo, hi + 1)]
    return [_iter_arg(v) for v in value.split(",") if v]


def _single_iter(value: str) -> str:
    iters = _iter_args(value)
    if len(iters) != 1:
        sys.exit(f"[FAIL] this command takes one iteration, got '{value}'")
    return iters[0]


def cmd_stage(stage: str, iter_num: str, require_audited: bool, strict: bool, domain: str) -> int:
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
        domain=domain,
    )
    path = paths.canonical_artifact_path(iter_num, lineage.STAGES[stage][0], domain)
    if r.passed:
        print(f"[PASS] {stage.upper()} validated (schema + lineage): {path}")
        return 0
    print(f"[FAIL] {stage.upper()} {path}")
    for e in r.errors:
        print(f"  - {e}")
    return 1


def cmd_all(iters: list[str], strict: bool, domain: str) -> int:
    worst = 0
    for n in iters:
        for stage in lineage.STAGES:
            rc = cmd_stage(stage, n, stage == "c1", strict and stage == "c3", domain)
            if rc:
                worst = rc
                break
    return worst


def cmd_status(iters: list[str] | None, as_json: bool, domain: str) -> int:
    iters = iters or lineage.list_iterations(ROOT, domain)
    if not iters:
        print(f"No iterations under {paths.runs_rel(domain)}/. Start with: make new-iter DOMAIN={domain} ITER=001")
        return 0
    report = [lineage.iteration_status(ROOT, n, domain) for n in iters]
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


def cmd_seal(iter_num: str, domain: str) -> int:
    errors = lineage.seal(ROOT, iter_num, domain)
    if errors:
        print(f"[FAIL] cannot seal iter_{iter_num}:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(f"[PASS] sealed {paths.iter_rel(iter_num, domain)}/{lineage.MANIFEST_NAME}")
    return 0


def cmd_verify_seal(iter_num: str, strict: bool, domain: str) -> int:
    errors = lineage.verify_seal(ROOT, iter_num, allow_audit_override=not strict, domain=domain)
    if errors:
        print(f"[FAIL] iter_{iter_num} seal check:")
        for e in errors:
            print(f"  - {e}")
        return 1
    note = lineage.load_audit_note(ROOT, iter_num, domain)
    if not strict and note.get("status"):
        print(
            f"[PASS] iter_{iter_num} matches its manifest "
            f"[status: {note['status']}; override in {note['path']}]"
        )
    else:
        print(f"[PASS] iter_{iter_num} matches its manifest")
    return 0


def cmd_next_iter(force: bool, domain: str) -> int:
    iters = lineage.list_iterations(ROOT, domain)
    nxt = f"{int(iters[-1]) + 1:03d}" if iters else "001"
    if iters and not lineage.is_sealed(ROOT, iters[-1], domain) and not force:
        print(
            f"[FAIL] iter_{iters[-1]} is not sealed. Finish it (all 4 gates) and run "
            f"`make seal ITER={iters[-1]}` first, or pass FORCE=1."
        )
        return 1
    d = lineage.iter_dir(ROOT, nxt, domain)
    d.mkdir(parents=True, exist_ok=False)
    print(f"Initialized {paths.iter_rel(nxt, domain)}/")
    return 0


def cmd_new_iter(iter_num: str, domain: str) -> int:
    d = lineage.iter_dir(ROOT, iter_num, domain)
    if d.exists():
        print(f"[FAIL] {paths.iter_rel(iter_num, domain)}/ already exists; iterations are immutable.")
        return 1
    d.mkdir(parents=True)
    print(f"Initialized {paths.iter_rel(iter_num, domain)}/")
    return 0


def cmd_validate_registry() -> int:
    errors = registry.validate_registry(ROOT)
    if errors:
        print(f"[FAIL] {registry.REGISTRY_FILE}:")
        for e in errors:
            print(f"  - {e}")
        return 1
    reg = registry.load_registry(ROOT)
    print(f"[PASS] {registry.REGISTRY_FILE}: {len(reg.domains)} cartridge(s) valid "
          f"({', '.join(d.slug for d in reg.domains)})")
    return 0


def cmd_list_domains() -> int:
    try:
        reg = registry.load_registry(ROOT)
    except Exception as e:  # noqa: BLE001 - report any registry read failure plainly
        print(f"[FAIL] cannot read {registry.REGISTRY_FILE}: {e}")
        return 1
    print(f"{'slug':<22} {'status':<9} {'archetype':<16} {'latest':<9} {'last sealed':<12} path")
    for d in reg.domains:
        print(f"{d.slug:<22} {d.status:<9} {d.archetype:<16} {d.latest_iter or '-':<9} "
              f"{d.last_sealed_iter or '-':<12} {d.path}")
    return 0


def cmd_new_domain(slug: str, archetype: str, display_name: str | None) -> int:
    try:
        paths.check_slug(slug)
    except paths.DomainError as e:
        print(f"[FAIL] {e}")
        return 1
    if archetype not in registry.ARCHETYPES:
        print(f"[FAIL] archetype must be one of {', '.join(registry.ARCHETYPES)}")
        return 1
    src = ROOT / paths.DOMAINS_DIR / registry.TEMPLATE_DIR
    dst = ROOT / paths.DOMAINS_DIR / slug
    if dst.exists():
        print(f"[FAIL] {paths.DOMAINS_DIR}/{slug}/ already exists.")
        return 1
    if not src.is_dir():
        print(f"[FAIL] missing template {paths.DOMAINS_DIR}/{registry.TEMPLATE_DIR}/")
        return 1
    reg_path = ROOT / registry.REGISTRY_FILE
    raw = yaml.safe_load(reg_path.read_text(encoding="utf-8")) if reg_path.is_file() else None
    listed = {d.get("slug") for d in ((raw or {}).get("domains") or []) if isinstance(d, dict)}
    if slug in listed:
        print(f"[FAIL] {slug} is already listed in {registry.REGISTRY_FILE}.")
        return 1
    if not reg_path.is_file():
        reg_path.write_text("schema_version: 1\ndomains:\n", encoding="utf-8")
    shutil.copytree(src, dst)
    name = display_name or slug.replace("_", " ").title()
    for f in ("domain.yaml", "release_blockers.yaml", "README.md"):
        p = dst / f
        text = p.read_text(encoding="utf-8").replace("my_domain", slug).replace("My Domain", name)
        text = text.replace("archetype: stackelberg_abm", f"archetype: {archetype}")
        p.write_text(text, encoding="utf-8")
    (dst / "runs").mkdir(exist_ok=True)
    (dst / "runs" / ".gitkeep").write_text("", encoding="utf-8")
    entry = (
        f"  - slug: {slug}\n"
        f"    display_name: {json.dumps(name)}\n"
        f"    status: draft\n"
        f"    archetype: {archetype}\n"
        f"    path: {paths.DOMAINS_DIR}/{slug}\n"
        f"    latest_iter: null\n"
        f"    last_sealed_iter: null\n"
        f"    notes: \"Created by `make new-domain`; fill in domain.yaml and release_blockers.yaml.\"\n"
    )
    with reg_path.open("a", encoding="utf-8") as fh:
        fh.write(entry)
    errs = registry.validate_domain_dir(dst, slug)
    print(f"Initialized {paths.DOMAINS_DIR}/{slug}/ from {paths.DOMAINS_DIR}/{registry.TEMPLATE_DIR}/ "
          f"and registered it in {registry.REGISTRY_FILE} (status: draft).")
    for e in errs:
        print(f"  ! {e}")
    return 1 if errs else 0


def _parse(argv: list[str]) -> tuple[list[str], set[str], dict[str, str]]:
    """Split argv into positionals, boolean flags and valued options (--domain, --archetype, --display-name)."""
    valued = {"--domain", "--archetype", "--display-name"}
    args: list[str] = []
    flags: set[str] = set()
    opts: dict[str, str] = {}
    it = iter(argv)
    for a in it:
        if a.startswith("--"):
            key, eq, val = a.partition("=")
            if key in valued:
                if not eq:
                    val = next(it, "")
                opts[key] = val
            else:
                flags.add(a)
        else:
            args.append(a)
    return args, flags, opts


def main(argv: list[str]) -> int:
    args, flags, opts = _parse(argv)
    if not args:
        print(__doc__)
        return 1
    domain = opts.get("--domain") or DEFAULT_DOMAIN
    try:
        paths.check_slug(domain)
    except paths.DomainError as e:
        print(f"[FAIL] {e}")
        return 1
    cmd = args[0]
    if cmd in lineage.STAGES and len(args) == 2:
        worst = 0
        for n in _iter_args(args[1]):
            worst = max(worst, cmd_stage(cmd, n, "--require-audited" in flags, "--strict" in flags, domain))
        return worst
    if cmd == "all" and len(args) == 2:
        return cmd_all(_iter_args(args[1]), "--strict" in flags, domain)
    if cmd == "status":
        return cmd_status(_iter_args(args[1]) if len(args) > 1 else None, "--json" in flags, domain)
    if cmd == "seal" and len(args) == 2:
        return cmd_seal(_single_iter(args[1]), domain)
    if cmd == "verify-seal" and len(args) == 2:
        worst = 0
        for n in _iter_args(args[1]):
            worst = max(worst, cmd_verify_seal(n, "--strict" in flags, domain))
        return worst
    if cmd == "next-iter":
        return cmd_next_iter("--force" in flags, domain)
    if cmd == "new-iter" and len(args) == 2:
        return cmd_new_iter(_single_iter(args[1]), domain)
    if cmd == "validate-registry":
        return cmd_validate_registry()
    if cmd == "list-domains":
        return cmd_list_domains()
    if cmd == "new-domain" and len(args) == 2:
        return cmd_new_domain(args[1], opts.get("--archetype") or "stackelberg_abm", opts.get("--display-name"))
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
