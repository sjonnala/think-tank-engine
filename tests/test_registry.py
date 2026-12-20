"""registry.yaml, domain.yaml and release_blockers.yaml validation, new-domain, and blocker enforcement."""
from __future__ import annotations

import copy
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

import lineage
from conftest import ROOT, results, runs_dir, spec, write_iteration
from engine.gates import registry, release_blockers

ECR = ROOT / "domains" / "elder_care_raas"


def _rb() -> dict:
    return yaml.safe_load((ECR / "release_blockers.yaml").read_text())


def _cli(*args, root=None):
    env = dict(os.environ)
    if root is not None:
        env["THINK_TANK_ROOT"] = str(root)
    return subprocess.run([sys.executable, str(ROOT / "engine" / "gates" / "validate.py"), *args],
                          capture_output=True, text=True, env=env)


# --------------------------------------------------------------------------- committed files
def test_committed_registry_and_cartridges_are_valid():
    assert registry.validate_registry(ROOT) == []
    reg = registry.load_registry(ROOT)
    e = {d.slug: d for d in reg.domains}["elder_care_raas"]
    assert (e.status, e.archetype, e.latest_iter, e.last_sealed_iter) == ("active", "stackelberg_abm", "iter_009", "iter_005")
    assert e.last_sealed_iter_status == "sealed_with_known_blocker_claim12"
    assert registry.validate_domain_dir(ROOT / "domains" / "_template", "my_domain") == []


def test_elder_care_release_blockers_use_exact_keys():
    rb = release_blockers.load(ECR / "release_blockers.yaml")
    assert set(rb.parameters) == {
        "objective_unmet_need_shadow_price_usd_per_hour",
        "objective_post_death_charge_rule",
        "medicaid_authorized_hours_multiplier",
    }
    assert {"CLAIM-12", "CLAIM-38"} <= set(rb.claims)
    assert set(rb.claims["CLAIM-38"].clauses) == {"K1", "J_ref"}
    assert rb.enforce_from_iter == "iter_009"


def test_cli_validate_registry_and_list_domains():
    r = _cli("validate-registry")
    assert r.returncode == 0 and "[PASS]" in r.stdout and "elder_care_raas" in r.stdout
    r = _cli("list-domains")
    assert r.returncode == 0 and "elder_care_raas" in r.stdout and "iter_009" in r.stdout


# --------------------------------------------------------------------------- release_blockers rules
@pytest.mark.parametrize("mutate,needle", [
    (lambda d: d["parameters"].update({"#3": {"description": "ordinal key"}}), "ordinal"),
    (lambda d: d["parameters"].update({"[12]": {"description": "ordinal key"}}), "ordinal"),
    (lambda d: d["claims"].update({"#3": {"title": "x y", "description": "ordinal claim"}}), "ordinal"),
    (lambda d: d["claims"]["CLAIM-38"]["clauses"].update({"[12]": {"description": "ordinal clause"}}), "ordinal"),
    (lambda d: d["parameters"]["medicaid_authorized_hours_multiplier"]["refs"].append("shock 3"), "ordinal"),
    (lambda d: d["parameters"]["medicaid_authorized_hours_multiplier"]["refs"].append("#3"), "ordinal"),
    (lambda d: d["claims"]["CLAIM-38"]["clauses"]["K1"]["refs"].append("[12]"), "ordinal"),
    (lambda d: d["claims"]["CLAIM-12"]["parameters"].append("[12]"), "ordinal"),
    (lambda d: d.__setitem__("claims", [{"title": "a b", "description": "listed claim"}]), "mapping"),
    (lambda d: d.__setitem__("parameters", [{"description": "listed param"}]), "mapping"),
    (lambda d: d["parameters"].update({"Not-Snake": {"description": "bad key"}}), "snake_case"),
    (lambda d: d["claims"].update({"CLAIM_12b": {"title": "x y", "description": "bad claim key"}}), "CLAIM-12"),
    (lambda d: d["claims"]["CLAIM-12"]["parameters"].append("no_such_param"), "not a key"),
    (lambda d: d["claims"]["CLAIM-38"]["clauses"]["K1"]["refs"].append("CLAIM-38.ZZ"), "refers to"),
    (lambda d: d.__setitem__("enforce_from_iter", "9"), "iter_NNN"),
])
def test_release_blockers_rejects(tmp_path, mutate, needle):
    data = _rb()
    mutate(data)
    p = tmp_path / "release_blockers.yaml"
    p.write_text(yaml.safe_dump(data))
    errs = release_blockers.validate_file(p, "elder_care_raas")
    assert errs and any(needle in e for e in errs), errs


def test_release_blockers_requires_a_shadow_cost_or_perverse_incentive_check(tmp_path):
    data = {"schema_version": 1, "domain": "x_domain",
            "parameters": {"some_bound": {"description": "only a bound", "sanity_check": "bound"}},
            "claims": {"CLAIM-1": {"title": "plain", "description": "no sanity kind"}}}
    with pytest.raises(ValidationError, match="shadow_cost"):
        release_blockers.ReleaseBlockers.model_validate(data)
    data["claims"]["CLAIM-1"]["sanity_check"] = "perverse_incentive"
    assert release_blockers.ReleaseBlockers.model_validate(data).claims


def test_release_blockers_domain_must_match(tmp_path):
    p = tmp_path / "release_blockers.yaml"
    p.write_text(yaml.safe_dump(_rb()))
    assert any("does not match" in e for e in release_blockers.validate_file(p, "other"))


# --------------------------------------------------------------------------- domain.yaml / registry rules
def _tmp_repo(tmp_path: Path) -> Path:
    shutil.copytree(ROOT / "domains" / "_template", tmp_path / "domains" / "_template")
    return tmp_path


def test_new_domain_creates_and_registers_a_valid_cartridge(tmp_path):
    root = _tmp_repo(tmp_path)  # no registry.yaml yet: new-domain creates it
    r = _cli("new-domain", "water_rights", "--archetype", "matching", root=root)
    assert r.returncode == 0, r.stdout + r.stderr
    d = root / "domains" / "water_rights"
    assert yaml.safe_load((d / "domain.yaml").read_text())["slug"] == "water_rights"
    assert yaml.safe_load((d / "domain.yaml").read_text())["archetype"] == "matching"
    assert yaml.safe_load((d / "release_blockers.yaml").read_text())["domain"] == "water_rights"
    assert (d / "runs").is_dir()
    assert registry.validate_registry(root) == []
    assert _cli("new-domain", "water_rights", root=root).returncode == 1          # never overwrite
    assert _cli("new-domain", "Bad-Slug", root=root).returncode == 1
    assert _cli("new-domain", "x_y", "--archetype", "auction", root=root).returncode == 1


@pytest.mark.parametrize("mutate,needle", [
    (lambda e: e.update(path="domains/somewhere_else"), "must be 'domains/elder_care_raas'"),
    (lambda e: e.update(slug="Elder"), "pattern"),
    (lambda e: e.update(latest_iter="iter_099"), "latest_iter iter_099"),
    (lambda e: e.update(last_sealed_iter="iter_008"), "no MANIFEST.sha256"),
    (lambda e: e.update(archetype="matching"), "archetype"),
    (lambda e: e.update(status="live"), "status"),
])
def test_registry_entry_rules(tmp_path, mutate, needle):
    reg = yaml.safe_load((ROOT / "registry.yaml").read_text())
    entry = reg["domains"][0]
    mutate(entry)
    root = tmp_path
    (root / "domains").mkdir()
    os.symlink(ECR, root / "domains" / "elder_care_raas")
    (root / "registry.yaml").write_text(yaml.safe_dump(reg))
    errs = registry.validate_registry(root)
    assert errs and any(needle in e for e in errs), errs


def test_registry_flags_unlisted_cartridges_and_missing_files(tmp_path):
    root = _tmp_repo(tmp_path)
    reg = yaml.safe_load((ROOT / "registry.yaml").read_text())
    (root / "domains" / "elder_care_raas").mkdir()
    (root / "domains" / "stray").mkdir()
    (root / "registry.yaml").write_text(yaml.safe_dump(reg))
    errs = " ".join(registry.validate_registry(root))
    assert "missing" in errs and "domain.yaml" in errs and "release_blockers.yaml" in errs
    assert "domains/stray is not listed" in errs


def test_domain_yaml_rules(tmp_path):
    d = tmp_path / "c"
    shutil.copytree(ROOT / "domains" / "_template", d)
    y = yaml.safe_load((d / "domain.yaml").read_text())
    y["archetype"] = "auction"
    (d / "domain.yaml").write_text(yaml.safe_dump(y))
    assert any("archetype" in e for e in registry.validate_domain_dir(d, "my_domain"))
    y["archetype"], y["runs_dir"] = "matching", "data"
    (d / "domain.yaml").write_text(yaml.safe_dump(y))
    assert any("runs_dir" in e for e in registry.validate_domain_dir(d, "my_domain"))
    assert any("does not match" in e for e in registry.validate_domain_dir(d, "other_slug"))


# --------------------------------------------------------------------------- enforcement from enforce_from_iter
def _cartridge_blockers(repo: Path, enforce: str | None) -> None:
    data = _rb()
    data["enforce_from_iter"] = enforce
    (repo / "domains" / "elder_care_raas" / "release_blockers.yaml").write_text(yaml.safe_dump(data))


def test_declared_blockers_apply_only_from_enforce_from_iter(repo):
    write_iteration(repo, "001")  # spec marks no Release blocker; anomalies report no claims
    assert lineage.validate_stage(repo, "c3", "001").errors == []
    _cartridge_blockers(repo, "iter_002")
    assert lineage.validate_stage(repo, "c3", "001").errors == []  # before enforce_from_iter: unchanged
    _cartridge_blockers(repo, "iter_001")
    errs = lineage.validate_stage(repo, "c3", "001").errors
    assert any("CLAIM-12" in e and "no PASS/FAIL entry" in e for e in errs)
    r = results()
    r["anomalies"] = [f"[{c} x] PASS: ok" for c in ("CLAIM-12", "CLAIM-38", "CLAIM-47")]
    write_iteration(repo, "001", stages=("c3",), c3=r)
    assert lineage.validate_stage(repo, "c3", "001").errors == []


def test_malformed_release_blockers_is_a_gate_error_not_a_crash(repo):
    write_iteration(repo, "001")
    (repo / "domains" / "elder_care_raas" / "release_blockers.yaml").write_text("parameters: [1, 2]\n")
    errs = lineage.validate_stage(repo, "c3", "001").errors
    assert any("release_blockers.yaml" in e and "invalid" in e for e in errs)


def test_committed_blockers_do_not_change_archived_outcomes():
    for n in ("001", "002", "003", "004", "005", "006", "007", "008"):
        assert release_blockers.enforced_claims_for_iteration(ECR, n) == []
    assert release_blockers.enforced_claims_for_iteration(ECR, "009") == ["CLAIM-12", "CLAIM-38", "CLAIM-47"]
