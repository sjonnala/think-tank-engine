import hashlib
import json
import sys
from pathlib import Path
import yaml

from c1_world_state import WorldStateContract
from c2_mechanism_spec import MechanismSpecContract
from c3_sim_results import SimResultsContract
from c4_redteam_audit import RedTeamAuditContract

STAGES = {
    "c1": ("01_world_state.json", WorldStateContract),
    "c2": ("02_mechanism_spec.yaml", MechanismSpecContract),
    "c3": ("03_sim_results.json", SimResultsContract),
    "c4": ("04_redteam_audit.json", RedTeamAuditContract),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--require-audited"]
    require_audited = "--require-audited" in sys.argv[1:]
    if len(args) != 2 or args[0] not in STAGES or (require_audited and args[0] != "c1"):
        sys.exit(
            "Usage: python contracts/validate.py <c1|c2|c3|c4> <ITER_NUM e.g. 001> "
            "[--require-audited (c1 only)]"
        )

    stage, iter_num = args
    expected_run_id = f"iter_{iter_num}"
    filename, model_cls = STAGES[stage]
    artifact_path = Path("runs") / expected_run_id / filename

    if not artifact_path.exists():
        sys.exit(f"[FAIL] Missing artifact: {artifact_path}")

    raw_text = artifact_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text) if filename.endswith(".yaml") else json.loads(raw_text)

    obj = model_cls.model_validate(data)
    if obj.run_id != expected_run_id:
        sys.exit(f"[FAIL] run_id mismatch: expected '{expected_run_id}', got '{obj.run_id}'")

    if stage == "c1":
        if require_audited and obj.epistemic_status != "audited":
            sys.exit(
                f"[FAIL] epistemic_status is '{obj.epistemic_status}', expected 'audited' "
                "(run the epistemic-auditor gate first)"
            )
        dataset_path = Path(obj.dataset_path)
        if not dataset_path.exists():
            sys.exit(f"[FAIL] Missing dataset: {dataset_path}")
        actual_hash = sha256_file(dataset_path)
        if actual_hash != obj.checksum_sha256:
            sys.exit(f"[FAIL] Checksum mismatch: expected {obj.checksum_sha256}, got {actual_hash}")

    print(f"[PASS] {stage.upper()} validated: {artifact_path}")


if __name__ == "__main__":
    main()
