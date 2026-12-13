"""Cross-artifact checks, sealing and the gatekeeper CLI."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import lineage
from conftest import ROOT, audit, results, spec, world_state, write_iteration


def errors(repo, stage, n="001", **kw):
    return lineage.validate_stage(repo, stage, n, **kw).errors


def test_full_valid_iteration(repo):
    write_iteration(repo)
    for stage in lineage.STAGES:
        assert errors(repo, stage, require_audited=(stage == "c1")) == [], stage


def test_c1_checksum_and_status(repo):
    d = write_iteration(repo, stages=("c1",), c1=world_state(status="raw"))
    assert any("expected 'audited'" in e for e in errors(repo, "c1", require_audited=True))
    (d / "01_dataset.parquet").write_bytes(b"tampered")
    assert any("Checksum mismatch" in e for e in errors(repo, "c1"))


def test_c1_dataset_path_must_be_own_iteration(repo):
    ws = world_state("iter_002")
    ws["dataset_path"] = "runs/iter_001/01_dataset.parquet"
    write_iteration(repo, "002", stages=("c1",), c1=ws)
    assert any("own iteration" in e for e in errors(repo, "c1", "002"))


def test_c2_requires_audited_world_state(repo):
    write_iteration(repo, stages=("c1", "c2"), c1=world_state(status="raw"))
    assert any("not 'audited'" in e for e in errors(repo, "c2"))


def test_c2_lever_grid_bounds_and_keys(repo):
    s = spec()
    s["lever_grid"] = {"voucher_usd": [0, 900], "income_usd": [1], "made_up": [1]}
    write_iteration(repo, stages=("c1", "c2"), c2=s)
    errs = " ".join(errors(repo, "c2"))
    assert "outside" in errs and "hard invariant" in errs and "not a key" in errs


def test_c2_world_state_hash_pin(repo):
    s = spec()
    s["world_state_sha256"] = "a" * 64
    write_iteration(repo, stages=("c1", "c2"), c2=s)
    assert any("world_state_sha256" in e for e in errors(repo, "c2"))


def test_c2_must_integrate_prior_shocks(repo):
    write_iteration(repo, "001")
    write_iteration(repo, "002", stages=("c1", "c2"))
    errs = errors(repo, "c2", "002")
    assert any("audit_rate" in e and "ai_shock_t30" in e for e in errs)

    s = spec("iter_002")
    s["shock_integration"] = [
        {"parameter": "audit_rate", "encoding": "lever a in [0,0.2]"},
        {"parameter": "ai_shock_t30", "encoding": "s_h *= 1.8 for t >= 30"},
    ]
    write_iteration(repo, "002", stages=("c2",), c2=s)
    assert errors(repo, "c2", "002") == []


def test_c2_needs_prior_audit_to_exist(repo):
    write_iteration(repo, "001", stages=("c1", "c2", "c3"))
    write_iteration(repo, "002", stages=("c1", "c2"))
    assert any("Missing artifact: runs/iter_001/04" in e for e in errors(repo, "c2", "002"))


def test_c3_lineage(repo):
    r = results()
    r["seeds_run"] = [1, 99]
    r["pareto_frontier"][0]["metrics"] = {"unmet_need": 0.1}
    r["pareto_frontier"][0]["levers"] = {"voucher_usd": 9999, "income_usd": 1}
    r["pareto_frontier"][0]["scenario"] = "ghost"
    r["spec_sha256"] = "b" * 64
    write_iteration(repo, stages=("c1", "c2", "c3"), c3=r)
    errs = " ".join(errors(repo, "c3"))
    for needle in ("[99]", "fiscal_cost", "outside", "hard invariant", "ghost", "spec_sha256"):
        assert needle in errs, needle


def test_c4_target_must_be_on_frontier(repo):
    a = audit()
    a["target_policy_id"] = "pol_404"
    write_iteration(repo, c4=a)
    assert any("pol_404" in e for e in errors(repo, "c4"))


def test_run_id_mismatch(repo):
    write_iteration(repo, c4=audit("iter_009"))
    assert any("run_id mismatch" in e for e in errors(repo, "c4"))


def test_seal_and_tamper_detection(repo):
    d = write_iteration(repo)
    assert lineage.seal(repo, "001") == []
    assert lineage.verify_seal(repo, "001") == []
    assert lineage.seal(repo, "001") == ["iter_001 is already sealed."]
    (d / "04_redteam_audit.json").write_text(json.dumps(audit() | {"target_policy_id": "pol_1"}, indent=4))
    assert any("modified" in e for e in lineage.verify_seal(repo, "001"))
    (d / "notes.txt").write_text("x")
    assert any("added" in e for e in lineage.verify_seal(repo, "001"))


def test_seal_refuses_incomplete(repo):
    write_iteration(repo, stages=("c1", "c2"))
    errs = lineage.seal(repo, "001")
    assert errs and not lineage.is_sealed(repo, "001")


def test_status_next_action(repo):
    write_iteration(repo, stages=("c1",), c1=world_state(status="raw"))
    assert "epistemic-auditor" in lineage.iteration_status(repo, "001")["next_action"]
    write_iteration(repo, stages=("c1", "c2"))
    assert "run-monte-carlo" in lineage.iteration_status(repo, "001")["next_action"]
    write_iteration(repo)
    assert "seal" in lineage.iteration_status(repo, "001")["next_action"]


def _cli(repo, *args):
    env = dict(os.environ, THINK_TANK_ROOT=str(repo))
    return subprocess.run([sys.executable, str(ROOT / "contracts" / "validate.py"), *args],
                          capture_output=True, text=True, env=env)


def test_cli_next_iter_requires_seal(repo):
    write_iteration(repo)
    r = _cli(repo, "next-iter")
    assert r.returncode == 1 and "not sealed" in r.stdout
    assert _cli(repo, "seal", "001").returncode == 0
    r = _cli(repo, "next-iter")
    assert r.returncode == 0 and (repo / "runs" / "iter_002").is_dir()
    assert _cli(repo, "new-iter", "002").returncode == 1  # never overwrite


def test_cli_stage_and_status(repo):
    write_iteration(repo)
    assert _cli(repo, "c3", "001").returncode == 0
    assert _cli(repo, "c1", "001", "--require-audited").returncode == 0
    out = json.loads(_cli(repo, "status", "--json").stdout)
    assert out[0]["iteration"] == "iter_001"


def test_real_iter_001_still_valid():
    """The committed iter_001 artifacts must keep passing after contract changes."""
    assert lineage.validate_stage(ROOT, "c1", "001", require_audited=True).errors == []
    assert lineage.validate_stage(ROOT, "c2", "001").errors == []
