"""Cross-artifact (lineage) checks between pipeline stages.

Schema checks live in the c*_ contract modules; this module checks that each
artifact agrees with the artifacts it was built from:

    C1 (audited) -> C2 -> C3 -> C4 -> C2 of the next iteration

Every function takes the repository root explicitly so tests can run against a
temporary directory, plus a `domain` keyword (default "elder_care_raas") naming the cartridge
whose iterations live under domains/<domain>/runs/. Each check returns a list of error strings
(empty = pass). Legacy artifact paths recorded in world states (`runs/iter_NNN/...`) are resolved
to the cartridge in memory by engine/gates/paths.py; no artifact is ever rewritten.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import yaml
from pydantic import BaseModel, ValidationError

from engine.contracts.c1_world_state import WorldStateContract
from engine.contracts.c2_mechanism_spec import MechanismSpecContract
from engine.contracts.c3_sim_results import SimResultsContract
from engine.contracts.c4_redteam_audit import RedTeamAuditContract
from engine.gates import paths
from engine.gates.claim_gates import (  # noqa: F401  (re-exported for historical imports)
    CLAIM_ID_RE,
    CLAIM_RESULT_RE,
    UNVERIFIED_CLAUSE_RE,
    check_claim_gates,
)
from engine.gates.paths import DEFAULT_DOMAIN

STAGES: dict[str, tuple[str, type[BaseModel]]] = {
    "c1": ("01_world_state.json", WorldStateContract),
    "c2": ("02_mechanism_spec.yaml", MechanismSpecContract),
    "c3": ("03_sim_results.json", SimResultsContract),
    "c4": ("04_redteam_audit.json", RedTeamAuditContract),
}
DATASET_NAME = "01_dataset.parquet"
SPATIAL_LAYER_NAME = "01_spatial_state.geoparquet"
MANIFEST_NAME = "MANIFEST.sha256"
ITER_RE = re.compile(r"^iter_(\d{3})$")


# --------------------------------------------------------------------------- helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_dir(root: Path, iter_num: str, domain: str = DEFAULT_DOMAIN) -> Path:
    return paths.runs_dir(root, domain) / f"iter_{iter_num}"


def rel(root: Path, path: Path) -> str:
    """Repo-relative POSIX path for messages."""
    try:
        return Path(path).relative_to(root).as_posix()
    except ValueError:
        return str(path)


def audit_note_path(root: Path, iter_num: str, domain: str = DEFAULT_DOMAIN) -> Path:
    return paths.runs_dir(root, domain) / f"iter_{iter_num}_AUDIT_NOTE.md"


def load_audit_note(root: Path, iter_num: str, domain: str = DEFAULT_DOMAIN) -> dict[str, Any]:
    """Read optional YAML frontmatter from domains/<domain>/runs/iter_XXX_AUDIT_NOTE.md."""
    path = audit_note_path(root, iter_num, domain)
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return {}
    end = text.find("\n---", 4)
    if end == -1:
        return {}
    try:
        meta = yaml.safe_load(text[4:end]) or {}
    except yaml.YAMLError:
        return {}
    if not isinstance(meta, dict):
        return {}
    acked = meta.get("acknowledged_claims") or []
    if isinstance(acked, str):
        acked = [acked]
    return {
        "path": rel(root, path),
        "status": str(meta["status"]) if meta.get("status") else None,
        "acknowledged_claims": [str(c) for c in acked],
    }


def prev_iter_num(iter_num: str) -> Optional[str]:
    n = int(iter_num)
    return f"{n - 1:03d}" if n > 1 else None


def list_iterations(root: Path, domain: str = DEFAULT_DOMAIN) -> list[str]:
    runs = paths.runs_dir(root, domain)
    if not runs.exists():
        return []
    return sorted(m.group(1) for p in runs.iterdir() if p.is_dir() and (m := ITER_RE.match(p.name)))


def load_raw(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    return yaml.safe_load(text) if path.suffix in (".yaml", ".yml") else json.loads(text)


def load_stage(root: Path, stage: str, iter_num: str, domain: str = DEFAULT_DOMAIN) -> BaseModel:
    """Load and schema-validate one stage artifact. Raises FileNotFoundError / ValidationError."""
    filename, model_cls = STAGES[stage]
    path = iter_dir(root, iter_num, domain) / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing artifact: {rel(root, path)}")
    return model_cls.model_validate(load_raw(path))


def _try_load(
    root: Path, stage: str, iter_num: str, errors: list[str], why: str, domain: str = DEFAULT_DOMAIN
) -> Optional[BaseModel]:
    try:
        return load_stage(root, stage, iter_num, domain)
    except FileNotFoundError as e:
        errors.append(f"{why}: {e}")
    except ValidationError as e:
        errors.append(f"{why}: upstream {stage.upper()} for iter_{iter_num} fails its schema ({e.error_count()} errors)")
    return None


# --------------------------------------------------------------------------- per-stage lineage
def check_c1(
    root: Path, iter_num: str, obj: WorldStateContract, require_audited: bool, domain: str = DEFAULT_DOMAIN
) -> list[str]:
    errors: list[str] = []
    if require_audited and obj.epistemic_status != "audited":
        errors.append(
            f"epistemic_status is '{obj.epistemic_status}', expected 'audited' (run the epistemic-auditor gate first)"
        )
    resolved, path_errors = paths.resolve_recorded_path(
        root, obj.dataset_path, iter_num=iter_num, expected_name=DATASET_NAME, domain=domain
    )
    errors += [f"dataset_path {e}" for e in path_errors]
    if resolved is not None:
        if not resolved.path.exists():
            errors.append(f"Missing dataset: {obj.dataset_path}")
        else:
            actual = sha256_file(resolved.path)
            if actual != obj.checksum_sha256.lower():
                errors.append(f"Checksum mismatch: expected {obj.checksum_sha256}, got {actual}")
    if obj.spatial_layer is not None:
        errors += check_spatial_layer(root, iter_num, obj, domain)
    return errors


def check_spatial_layer(
    root: Path, iter_num: str, obj: WorldStateContract, domain: str = DEFAULT_DOMAIN
) -> list[str]:
    """Optional H3 GeoParquet layer: own-iteration path, file present, SHA-256 match, columns and row count."""
    layer = obj.spatial_layer
    assert layer is not None
    errors: list[str] = []
    resolved, path_errors = paths.resolve_recorded_path(
        root, layer.geoparquet_path, iter_num=iter_num, expected_name=SPATIAL_LAYER_NAME, domain=domain
    )
    errors += [f"spatial_layer.geoparquet_path {e}" for e in path_errors]
    if resolved is None:
        return errors
    path = resolved.path
    if not path.exists():
        errors.append(f"Missing spatial layer: {layer.geoparquet_path}")
        return errors
    actual = sha256_file(path)
    if actual != layer.checksum_sha256.lower():
        errors.append(f"Spatial layer checksum mismatch: expected {layer.checksum_sha256}, got {actual}")
        return errors
    try:
        import pyarrow.parquet as pq  # local import: only needed when a spatial layer exists

        pf = pq.ParquetFile(path)
        columns = set(pf.schema_arrow.names)
        rows = pf.metadata.num_rows
    except Exception as e:  # noqa: BLE001 - any read failure is a gate failure
        errors.append(f"Spatial layer is not readable Parquet: {e}")
        return errors
    missing = [c for c in [layer.h3_index_column, *layer.layer_columns] if c not in columns]
    if missing:
        errors.append(f"Spatial layer is missing declared columns {missing}.")
    if rows != layer.hex_count:
        errors.append(f"Spatial layer has {rows} rows but spatial_layer.hex_count is {layer.hex_count}.")
    return errors


def check_c2(root: Path, iter_num: str, obj: MechanismSpecContract, domain: str = DEFAULT_DOMAIN) -> list[str]:
    errors: list[str] = []
    ws = _try_load(root, "c1", iter_num, errors, "C2 requires an audited world state", domain)
    if isinstance(ws, WorldStateContract):
        if ws.epistemic_status != "audited":
            errors.append("C2 written against a world state that is not 'audited' (Gate 1.5 has not passed).")
        if obj.world_state_sha256:
            actual = sha256_file(iter_dir(root, iter_num, domain) / STAGES["c1"][0])
            if actual != obj.world_state_sha256.lower():
                errors.append(
                    "world_state_sha256 does not match 01_world_state.json: the world state changed after the spec "
                    "was written. Re-run the formal-modeler."
                )
        for lever, values in obj.lever_grid.items():
            if lever in ws.hard_invariants:
                errors.append(f"lever_grid.{lever} is a hard invariant, not a tunable lever.")
                continue
            bounds = ws.tunable_levers.get(lever)
            if bounds is None:
                errors.append(f"lever_grid.{lever} is not a key of world_state.tunable_levers.")
                continue
            bad = [v for v in values if not (bounds.min - 1e-9 <= v <= bounds.max + 1e-9)]
            if bad:
                errors.append(f"lever_grid.{lever} values {bad} fall outside [{bounds.min}, {bounds.max}].")

    prev = prev_iter_num(iter_num)
    if prev is not None:
        audit = _try_load(
            root, "c4", prev, errors, f"C2 for iter_{iter_num} must integrate the iter_{prev} red-team audit", domain
        )
        if isinstance(audit, RedTeamAuditContract):
            integrated = {s.parameter for s in obj.shock_integration}
            missing = [s.parameter for s in audit.next_iter_shocks if s.parameter not in integrated]
            if missing:
                errors.append(
                    f"shock_integration is missing prior red-team shocks from iter_{prev}: {missing}. "
                    "Each next_iter_shocks parameter needs an explicit encoding."
                )
    return errors


def check_c3(
    root: Path,
    iter_num: str,
    obj: SimResultsContract,
    *,
    allow_audit_override: bool = True,
    domain: str = DEFAULT_DOMAIN,
) -> list[str]:
    errors: list[str] = []
    spec = _try_load(root, "c2", iter_num, errors, "C3 requires a valid mechanism spec", domain)
    if isinstance(spec, MechanismSpecContract):
        if obj.spec_sha256:
            actual = sha256_file(iter_dir(root, iter_num, domain) / STAGES["c2"][0])
            if actual != obj.spec_sha256.lower():
                errors.append("spec_sha256 does not match 02_mechanism_spec.yaml: results are from a different spec.")
        seeds = set(spec.sweep_grid.seeds)
        stray = sorted(set(obj.seeds_run) - seeds)
        if stray:
            errors.append(f"seeds_run {stray} are not in sweep_grid.seeds (non-reproducible).")
        objectives = [o.name for o in spec.planner_objectives]
        scenario_names = {s.name for s in spec.scenarios}
        for pol in obj.pareto_frontier:
            missing = [o for o in objectives if o not in pol.metrics]
            if missing:
                errors.append(f"{pol.policy_id}: metrics missing planner objectives {missing}.")
            if pol.scenario and scenario_names and pol.scenario not in scenario_names:
                errors.append(f"{pol.policy_id}: scenario '{pol.scenario}' is not defined in the spec.")
            if spec.lever_grid:
                stray_levers = sorted(set(pol.levers) - set(spec.lever_grid))
                if stray_levers:
                    errors.append(f"{pol.policy_id}: levers {stray_levers} are not in spec.lever_grid.")
        acked = (
            set(load_audit_note(root, iter_num, domain).get("acknowledged_claims", []))
            if allow_audit_override and is_sealed(root, iter_num, domain)
            else set()
        )
        errors.extend(
            check_claim_gates(
                spec,
                obj,
                acknowledged_claims=acked,
                extra_release_blockers=_declared_blockers(root, iter_num, domain, errors),
            )
        )

    ws = _try_load(root, "c1", iter_num, errors, "C3 requires the iteration's world state", domain)
    if isinstance(ws, WorldStateContract):
        for pol in obj.pareto_frontier:
            for lever, value in pol.levers.items():
                if lever in ws.hard_invariants:
                    errors.append(f"{pol.policy_id}: '{lever}' is a hard invariant and cannot be a policy lever.")
                elif lever not in ws.tunable_levers:
                    errors.append(f"{pol.policy_id}: '{lever}' is not a world_state tunable lever.")
                elif not isinstance(value, bool):
                    b = ws.tunable_levers[lever]
                    if not (b.min - 1e-9 <= float(value) <= b.max + 1e-9):
                        errors.append(f"{pol.policy_id}: {lever}={value} outside [{b.min}, {b.max}].")
    return errors


def check_c4(root: Path, iter_num: str, obj: RedTeamAuditContract, domain: str = DEFAULT_DOMAIN) -> list[str]:
    errors: list[str] = []
    results = _try_load(root, "c3", iter_num, errors, "C4 requires simulation results", domain)
    if isinstance(results, SimResultsContract):
        ids = {p.policy_id for p in results.pareto_frontier}
        if obj.target_policy_id not in ids:
            errors.append(
                f"target_policy_id '{obj.target_policy_id}' is not on the iter_{iter_num} Pareto frontier {sorted(ids)}."
            )
    return errors


LINEAGE: dict[str, Callable[..., list[str]]] = {"c2": check_c2, "c3": check_c3, "c4": check_c4}


def _declared_blockers(root: Path, iter_num: str, domain: str, errors: list[str]) -> list[str]:
    """Claim keys a cartridge's release_blockers.yaml enforces for this iteration (none before enforce_from_iter).

    A malformed file is a gate failure (appended to `errors`), never a silent drop of blockers."""
    from engine.gates.release_blockers import enforced_claims_for_iteration  # local: avoids import cycles

    try:
        return enforced_claims_for_iteration(paths.domain_root(root, domain), iter_num)
    except (ValueError, ValidationError, yaml.YAMLError) as e:
        errors.append(f"release_blockers.yaml for domain '{domain}' is invalid: {e}")
        return []


# --------------------------------------------------------------------------- full stage validation
@dataclass
class StageResult:
    stage: str
    iter_num: str
    present: bool
    errors: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.present and not self.errors


def validate_stage(
    root: Path,
    stage: str,
    iter_num: str,
    require_audited: bool = False,
    allow_audit_override: bool = True,
    domain: str = DEFAULT_DOMAIN,
) -> StageResult:
    filename, model_cls = STAGES[stage]
    path = iter_dir(root, iter_num, domain) / filename
    if not path.exists():
        return StageResult(stage, iter_num, False, [f"Missing artifact: {rel(root, path)}"])
    try:
        obj = model_cls.model_validate(load_raw(path))
    except (ValidationError, ValueError, yaml.YAMLError) as e:
        return StageResult(stage, iter_num, True, [f"Schema: {e}"])
    errors: list[str] = []
    if obj.run_id != f"iter_{iter_num}":
        errors.append(f"run_id mismatch: expected 'iter_{iter_num}', got '{obj.run_id}'")
    if stage == "c1":
        errors += check_c1(root, iter_num, obj, require_audited, domain)
    elif stage == "c3":
        errors += check_c3(root, iter_num, obj, allow_audit_override=allow_audit_override, domain=domain)
    else:
        errors += LINEAGE[stage](root, iter_num, obj, domain)
    return StageResult(stage, iter_num, True, errors)


# --------------------------------------------------------------------------- sealing (immutability)
def manifest_entries(d: Path) -> dict[str, str]:
    return {
        p.name: sha256_file(p)
        for p in sorted(d.iterdir())
        if p.is_file() and p.name not in (MANIFEST_NAME, ".gitkeep", ".DS_Store")
    }


def is_sealed(root: Path, iter_num: str, domain: str = DEFAULT_DOMAIN) -> bool:
    return (iter_dir(root, iter_num, domain) / MANIFEST_NAME).exists()


def seal(root: Path, iter_num: str, domain: str = DEFAULT_DOMAIN) -> list[str]:
    """Write MANIFEST.sha256 once all four stages pass. Returns errors (empty = sealed)."""
    d = iter_dir(root, iter_num, domain)
    if is_sealed(root, iter_num, domain):
        return [f"iter_{iter_num} is already sealed."]
    errors: list[str] = []
    for stage in STAGES:
        r = validate_stage(
            root,
            stage,
            iter_num,
            require_audited=(stage == "c1"),
            allow_audit_override=False,
            domain=domain,
        )
        errors += [f"{stage.upper()}: {e}" for e in r.errors]
    if errors:
        return errors
    lines = [f"{digest}  {name}" for name, digest in manifest_entries(d).items()]
    (d / MANIFEST_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return []


def verify_seal(
    root: Path, iter_num: str, *, allow_audit_override: bool = True, domain: str = DEFAULT_DOMAIN
) -> list[str]:
    d = iter_dir(root, iter_num, domain)
    mf = d / MANIFEST_NAME
    if not mf.exists():
        return [f"iter_{iter_num} is not sealed (no {MANIFEST_NAME})."]
    recorded = {}
    for line in mf.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            recorded[name.strip()] = digest
    actual = manifest_entries(d)
    errors = []
    for name in sorted(set(recorded) | set(actual)):
        if name not in actual:
            errors.append(f"{name} was deleted after sealing.")
        elif name not in recorded:
            errors.append(f"{name} was added after sealing.")
        elif recorded[name] != actual[name]:
            errors.append(f"{name} was modified after sealing.")
    if (d / STAGES["c2"][0]).exists() and (d / STAGES["c3"][0]).exists():
        try:
            spec = load_stage(root, "c2", iter_num, domain)
            res = load_stage(root, "c3", iter_num, domain)
        except (FileNotFoundError, ValidationError, ValueError, yaml.YAMLError) as e:
            errors.append(f"Claim-gate check failed to load c2/c3: {e}")
        else:
            assert isinstance(spec, MechanismSpecContract) and isinstance(res, SimResultsContract)
            acked = (
                set(load_audit_note(root, iter_num, domain).get("acknowledged_claims", []))
                if allow_audit_override
                else set()
            )
            errors.extend(
                check_claim_gates(
                    spec,
                    res,
                    acknowledged_claims=acked,
                    extra_release_blockers=_declared_blockers(root, iter_num, domain, errors),
                )
            )
    return errors


# --------------------------------------------------------------------------- pipeline status
NEXT_ACTION = {
    "c1_missing": "Agent 1 (Antigravity): ingest -> 01_world_state.json + 01_dataset.parquet",
    "c1_raw": "Gate 1.5 (Claude): epistemic-auditor",
    "c1_fail": "Fix 01_world_state.json (Agent 1 if raw, epistemic-auditor if audited)",
    "c2": "Agent 2 (Claude): formal-modeler -> 02_mechanism_spec.yaml",
    "c3": "Agent 3 (Antigravity): run-monte-carlo -> 03_sim_results.json",
    "c4": "Agent 4 (Claude): adversarial-red-teamer -> 04_redteam_audit.json",
    "seal": "make seal ITER={n}, then make next-iter",
    "done": "Sealed. Start the next iteration.",
}


def iteration_status(root: Path, iter_num: str, domain: str = DEFAULT_DOMAIN) -> dict[str, Any]:
    results = {s: validate_stage(root, s, iter_num, require_audited=(s == "c1"), domain=domain) for s in STAGES}
    sealed = is_sealed(root, iter_num, domain)
    c1 = results["c1"]
    if not c1.present:
        nxt = NEXT_ACTION["c1_missing"]
    elif not c1.passed:
        raw_only = all("expected 'audited'" in e for e in c1.errors)
        nxt = NEXT_ACTION["c1_raw"] if raw_only else NEXT_ACTION["c1_fail"]
    elif not results["c2"].passed:
        nxt = NEXT_ACTION["c2"]
    elif not results["c3"].passed:
        nxt = NEXT_ACTION["c3"]
    elif not results["c4"].passed:
        nxt = NEXT_ACTION["c4"]
    elif not sealed:
        nxt = NEXT_ACTION["seal"].format(n=iter_num)
    else:
        nxt = NEXT_ACTION["done"]
    note = load_audit_note(root, iter_num, domain)
    seal_errors = verify_seal(root, iter_num, domain=domain) if sealed else []
    if sealed and not seal_errors:
        status_label = note.get("status") or "sealed"
    elif sealed and seal_errors:
        status_label = "seal_broken"
    else:
        status_label = "open"
    return {
        "iteration": f"iter_{iter_num}",
        "status": status_label,
        "audit_note": note.get("path"),
        "acknowledged_claims": note.get("acknowledged_claims", []),
        "stages": {s: {"present": r.present, "passed": r.passed, "errors": r.errors} for s, r in results.items()},
        "dataset_present": (iter_dir(root, iter_num, domain) / DATASET_NAME).exists(),
        "sealed": sealed,
        "seal_intact": sealed and not seal_errors,
        "seal_errors": seal_errors,
        "next_action": nxt,
    }
