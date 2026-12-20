"""registry.yaml (repo root) and per-cartridge domain.yaml checks.

registry.yaml indexes every domain cartridge. `make validate-registry` requires each entry to point at
an existing domains/<slug>/ directory with a valid domain.yaml and release_blockers.yaml, and checks
that latest_iter / last_sealed_iter exist (and that the last sealed one has a MANIFEST.sha256).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from engine.gates import paths, release_blockers

REGISTRY_FILE = "registry.yaml"
DOMAIN_FILE = "domain.yaml"
TEMPLATE_DIR = "_template"
ARCHETYPES = ("stackelberg_abm", "matching", "shapley", "network_flow")
ITER_ID_RE = re.compile(r"^iter_\d{3}$")


class DataSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    source_type: str = Field(min_length=1)
    notes: Optional[str] = None


class DomainSpec(BaseModel):
    """domains/<slug>/domain.yaml"""

    model_config = ConfigDict(extra="forbid")

    slug: str = Field(pattern=paths.SLUG_RE.pattern)
    display_name: str = Field(min_length=1)
    archetype: Literal["stackelberg_abm", "matching", "shapley", "network_flow"]
    description: str = Field(min_length=5)
    runs_dir: str = "runs"
    data_sources: list[DataSource] = Field(default_factory=list)
    lever_units: dict[str, str] = Field(default_factory=dict)
    dependency_notes: list[str] = Field(default_factory=list)
    # True if world states in this cartridge record pre-cartridge 'runs/iter_NNN/...' paths that the
    # gates resolve in memory (engine/gates/paths.py). New cartridges record canonical paths.
    legacy_relative_paths: bool = False

    @model_validator(mode="after")
    def check(self) -> "DomainSpec":
        if self.runs_dir != "runs":
            raise ValueError("runs_dir must be 'runs' (the gates resolve domains/<slug>/runs/iter_NNN)")
        return self


class RegistryEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slug: str = Field(pattern=paths.SLUG_RE.pattern)
    display_name: str = Field(min_length=1)
    status: Literal["active", "draft", "archived"]
    archetype: Literal["stackelberg_abm", "matching", "shapley", "network_flow"]
    path: str
    latest_iter: Optional[str] = None
    latest_iter_status: Optional[str] = None
    last_sealed_iter: Optional[str] = None
    last_sealed_iter_status: Optional[str] = None
    notes: Optional[str] = None

    @model_validator(mode="after")
    def check(self) -> "RegistryEntry":
        if self.path != f"{paths.DOMAINS_DIR}/{self.slug}":
            raise ValueError(f"path '{self.path}' must be '{paths.DOMAINS_DIR}/{self.slug}'")
        for name in ("latest_iter", "last_sealed_iter"):
            v = getattr(self, name)
            if v is not None and not ITER_ID_RE.fullmatch(v):
                raise ValueError(f"{name} '{v}' must look like iter_NNN")
        return self


class Registry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    domains: list[RegistryEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def unique(self) -> "Registry":
        slugs = [d.slug for d in self.domains]
        if len(set(slugs)) != len(slugs):
            raise ValueError("registry.yaml slugs must be unique")
        return self


def _yaml(path: Path) -> object:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _fmt(e: ValidationError, path: Path) -> list[str]:
    return [f"{path}: {err['msg']} at {'.'.join(str(x) for x in err['loc']) or '<root>'}" for err in e.errors()]


def load_registry(root: Path) -> Registry:
    return Registry.model_validate(_yaml(Path(root) / REGISTRY_FILE))


def validate_domain_dir(domain_dir: Path, expected_slug: Optional[str] = None) -> list[str]:
    """Errors for one cartridge directory's domain.yaml and release_blockers.yaml."""
    errors: list[str] = []
    domain_dir = Path(domain_dir)
    if not domain_dir.is_dir():
        return [f"missing cartridge directory {domain_dir}"]
    dy = domain_dir / DOMAIN_FILE
    try:
        spec = DomainSpec.model_validate(_yaml(dy))
        if expected_slug is not None and spec.slug != expected_slug:
            errors.append(f"{dy}: slug '{spec.slug}' does not match '{expected_slug}'")
    except FileNotFoundError:
        errors.append(f"missing {dy}")
    except ValidationError as e:
        errors += _fmt(e, dy)
    except yaml.YAMLError as e:
        errors.append(f"{dy}: {e}")
    errors += release_blockers.validate_file(domain_dir / release_blockers.FILE_NAME, expected_slug)
    return errors


def validate_registry(root: Path) -> list[str]:
    root = Path(root)
    rp = root / REGISTRY_FILE
    try:
        reg = load_registry(root)
    except FileNotFoundError:
        return [f"missing {REGISTRY_FILE}"]
    except ValidationError as e:
        return _fmt(e, rp)
    except yaml.YAMLError as e:
        return [f"{rp}: {e}"]
    errors: list[str] = []
    for entry in reg.domains:
        d = root / entry.path
        errs = validate_domain_dir(d, entry.slug)
        if not errs:
            spec = DomainSpec.model_validate(_yaml(d / DOMAIN_FILE))
            if spec.archetype != entry.archetype:
                errs.append(f"{entry.slug}: registry archetype '{entry.archetype}' != domain.yaml '{spec.archetype}'")
        runs = d / "runs"
        if entry.latest_iter and not (runs / entry.latest_iter).is_dir():
            errs.append(f"{entry.slug}: latest_iter {entry.latest_iter} has no directory under {entry.path}/runs")
        if entry.last_sealed_iter:
            sealed = runs / entry.last_sealed_iter
            if not (sealed / "MANIFEST.sha256").is_file():
                errs.append(f"{entry.slug}: last_sealed_iter {entry.last_sealed_iter} has no MANIFEST.sha256")
        errors += [f"{entry.slug}: {e}" if not e.startswith(entry.slug) else e for e in errs]
    # Cartridges on disk that the registry does not list (the template is exempt).
    ddir = root / paths.DOMAINS_DIR
    listed = {e.slug for e in reg.domains}
    if ddir.is_dir():
        for child in sorted(ddir.iterdir()):
            if child.is_dir() and child.name != TEMPLATE_DIR and child.name not in listed:
                errors.append(f"domains/{child.name} is not listed in {REGISTRY_FILE}")
    return errors
