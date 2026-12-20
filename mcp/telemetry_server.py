"""Optional local MCP server exposing read-only telemetry about think-tank runs.

Run:  python mcp/telemetry_server.py   (requires `pip install mcp`)
Tools: list_domains, list_iterations, get_stage_status, get_pareto_frontier, get_pipeline_status
Every iteration tool takes an optional `domain` (cartridge slug, default elder_care_raas).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))  # appended, so the installed `mcp` package still wins over this folder
from engine.gates import lineage, paths, registry  # noqa: E402
from engine.gates.paths import DEFAULT_DOMAIN  # noqa: E402
STAGE_FILES = {
    "c1": "01_world_state.json",
    "c2": "02_mechanism_spec.yaml",
    "c3": "03_sim_results.json",
    "c4": "04_redteam_audit.json",
}

mcp = FastMCP("think-tank-telemetry")


def _iter_dir(iteration: str, domain: str = DEFAULT_DOMAIN) -> Path:
    if not iteration.startswith("iter_") or "/" in iteration or ".." in iteration:
        raise ValueError("iteration must look like 'iter_001'")
    return paths.runs_dir(ROOT, domain) / iteration  # runs_dir validates the slug


@mcp.tool()
def list_domains() -> list[dict]:
    """Cartridges listed in registry.yaml."""
    return [d.model_dump() for d in registry.load_registry(ROOT).domains]


@mcp.tool()
def list_iterations(domain: str = DEFAULT_DOMAIN) -> list[str]:
    """List existing iteration directories of a cartridge."""
    return sorted(p.name for p in paths.runs_dir(ROOT, domain).glob("iter_*") if p.is_dir())


@mcp.tool()
def get_stage_status(iteration: str, domain: str = DEFAULT_DOMAIN) -> dict[str, bool]:
    """Report which stage artifacts exist for an iteration."""
    d = _iter_dir(iteration, domain)
    status = {k: (d / f).exists() for k, f in STAGE_FILES.items()}
    status["dataset"] = (d / "01_dataset.parquet").exists()
    status["sealed"] = (d / lineage.MANIFEST_NAME).exists()
    return status


@mcp.tool()
def get_pipeline_status(iteration: str, domain: str = DEFAULT_DOMAIN) -> dict:
    """Schema + lineage verdict for every stage of an iteration, seal state and the next action."""
    _iter_dir(iteration, domain)
    return lineage.iteration_status(ROOT, iteration.removeprefix("iter_"), domain)


@mcp.tool()
def get_pareto_frontier(iteration: str, domain: str = DEFAULT_DOMAIN) -> dict:
    """Return the Pareto frontier, anomalies and invariant status from 03_sim_results.json."""
    path = _iter_dir(iteration, domain) / STAGE_FILES["c3"]
    if not path.exists():
        return {"error": f"missing {path.name}"}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "invariants_passed": data.get("invariants_passed"),
        "convergence_step_median": data.get("convergence_step_median"),
        "pareto_frontier": data.get("pareto_frontier", []),
        "anomalies": data.get("anomalies", []),
        "seeds_run": data.get("seeds_run", []),
        "spec_sha256": data.get("spec_sha256"),
    }


if __name__ == "__main__":
    mcp.run()
