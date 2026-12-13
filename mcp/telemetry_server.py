"""Optional local MCP server exposing read-only telemetry about think-tank runs.

Run:  python mcp/telemetry_server.py   (requires `pip install mcp`)
Tools: list_iterations, get_stage_status, get_pareto_frontier
"""
from __future__ import annotations

import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
STAGE_FILES = {
    "c1": "01_world_state.json",
    "c2": "02_mechanism_spec.yaml",
    "c3": "03_sim_results.json",
    "c4": "04_redteam_audit.json",
}

mcp = FastMCP("think-tank-telemetry")


def _iter_dir(iteration: str) -> Path:
    if not iteration.startswith("iter_") or "/" in iteration or ".." in iteration:
        raise ValueError("iteration must look like 'iter_001'")
    return RUNS / iteration


@mcp.tool()
def list_iterations() -> list[str]:
    """List existing iteration directories."""
    return sorted(p.name for p in RUNS.glob("iter_*") if p.is_dir())


@mcp.tool()
def get_stage_status(iteration: str) -> dict[str, bool]:
    """Report which stage artifacts exist for an iteration."""
    d = _iter_dir(iteration)
    status = {k: (d / f).exists() for k, f in STAGE_FILES.items()}
    status["dataset"] = (d / "01_dataset.parquet").exists()
    return status


@mcp.tool()
def get_pareto_frontier(iteration: str) -> dict:
    """Return the Pareto frontier, anomalies and invariant status from 03_sim_results.json."""
    path = _iter_dir(iteration) / STAGE_FILES["c3"]
    if not path.exists():
        return {"error": f"missing {path.name}"}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "invariants_passed": data.get("invariants_passed"),
        "convergence_step_median": data.get("convergence_step_median"),
        "pareto_frontier": data.get("pareto_frontier", []),
        "anomalies": data.get("anomalies", []),
    }


if __name__ == "__main__":
    mcp.run()
