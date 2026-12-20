"""Reusable, domain-agnostic numeric helpers. Archived sim_iter_* scripts keep their own inline
implementations unchanged; new cartridges should use these."""
from engine.solvers.bisection import BisectionResult, bisect
from engine.solvers.paired_ci import PairedCI, paired_ci, paired_differences
from engine.solvers.pareto import pareto_frontier, pareto_mask

__all__ = [
    "BisectionResult", "bisect",
    "PairedCI", "paired_ci", "paired_differences",
    "pareto_frontier", "pareto_mask",
]
