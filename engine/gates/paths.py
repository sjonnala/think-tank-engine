"""Domain cartridge layout and in-memory resolution of artifact paths recorded in world states.

Layout: <repo>/domains/<slug>/runs/iter_NNN/<artifact>

01_world_state.json files written before the engine/domains split record legacy paths such as
`runs/iter_003/01_dataset.parquet`. Those files are sealed or archived and are never rewritten; this
module maps a legacy path onto `domains/<slug>/runs/iter_NNN/...` in memory only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Optional

DEFAULT_DOMAIN = "elder_care_raas"
DOMAINS_DIR = "domains"
RUNS_DIR = "runs"
SLUG_RE = re.compile(r"^[a-z0-9_]+$")
ITER_NUM_RE = re.compile(r"^\d{3}$")
_ARTIFACT_RE = re.compile(
    r"^(?:domains/(?P<slug>[^/]+)/)?runs/iter_(?P<iter>\d{3})/(?P<name>[^/]+)$"
)


class DomainError(ValueError):
    """Malformed slug or a path outside the cartridge layout."""


def check_slug(slug: str) -> str:
    if not isinstance(slug, str) or not SLUG_RE.fullmatch(slug):
        raise DomainError(f"invalid domain slug '{slug}': use lowercase letters, digits and '_' only")
    return slug


def domain_root(root: Path, domain: str = DEFAULT_DOMAIN) -> Path:
    return Path(root) / DOMAINS_DIR / check_slug(domain)


def runs_dir(root: Path, domain: str = DEFAULT_DOMAIN) -> Path:
    return domain_root(root, domain) / RUNS_DIR


def runs_rel(domain: str = DEFAULT_DOMAIN) -> str:
    """Repo-relative runs directory, e.g. 'domains/elder_care_raas/runs'."""
    return f"{DOMAINS_DIR}/{check_slug(domain)}/{RUNS_DIR}"


def iter_rel(iter_num: str, domain: str = DEFAULT_DOMAIN) -> str:
    return f"{runs_rel(domain)}/iter_{iter_num}"


def canonical_artifact_path(iter_num: str, name: str, domain: str = DEFAULT_DOMAIN) -> str:
    return f"{iter_rel(iter_num, domain)}/{name}"


def legacy_artifact_path(iter_num: str, name: str) -> str:
    return f"{RUNS_DIR}/iter_{iter_num}/{name}"


@dataclass(frozen=True)
class ResolvedPath:
    recorded: str        # exactly as written in the JSON
    path: Path           # absolute location on disk
    legacy: bool         # True if the recorded path was the pre-cartridge 'runs/...' form


def resolve_recorded_path(
    root: Path,
    recorded: str,
    *,
    iter_num: str,
    expected_name: str,
    domain: str = DEFAULT_DOMAIN,
) -> tuple[Optional[ResolvedPath], list[str]]:
    """Resolve a dataset/geoparquet path recorded in a world state, without modifying anything.

    Accepts canonical `domains/<domain>/runs/iter_<iter_num>/<expected_name>` or legacy
    `runs/iter_<iter_num>/<expected_name>`. Rejects absolute paths, '..' or '.' segments, backslashes,
    malformed or foreign slugs, other iterations and other file names. Returns (resolved, errors).
    """
    check_slug(domain)
    errors: list[str] = []
    text = recorded if isinstance(recorded, str) else ""
    pure = PurePosixPath(text)
    if not text or pure.is_absolute() or "\\" in text or re.match(r"^[A-Za-z]:", text):
        return None, [f"'{recorded}' must be a relative repository path (absolute or Windows paths are rejected)"]
    if any(part in ("..", ".") for part in text.split("/")) or "//" in text:
        return None, [f"'{recorded}' must not contain '.', '..' or empty path segments"]
    m = _ARTIFACT_RE.fullmatch(text)
    if not m:
        return None, [f"'{recorded}' is not a domains/<slug>/runs/iter_NNN/<file> or runs/iter_NNN/<file> path"]
    slug, it, name = m.group("slug"), m.group("iter"), m.group("name")
    if slug is not None:
        if not SLUG_RE.fullmatch(slug):
            errors.append(f"'{recorded}' names a malformed domain slug '{slug}'")
        elif slug != domain:
            errors.append(f"'{recorded}' points into domain '{slug}', not '{domain}'")
    if it != iter_num or name != expected_name:
        errors.append(
            f"'{recorded}' must point into its own iteration "
            f"('{canonical_artifact_path(iter_num, expected_name, domain)}' "
            f"or legacy '{legacy_artifact_path(iter_num, expected_name)}')"
        )
    if errors:
        return None, errors
    path = runs_dir(root, domain) / f"iter_{it}" / name
    return ResolvedPath(recorded=text, path=path, legacy=slug is None), []
