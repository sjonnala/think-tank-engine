"""Non-dominated (Pareto) frontier with an explicit direction per objective.

x dominates y if x is at least as good on every objective and strictly better on one, where "good"
follows each objective's direction ("maximize" or "minimize"). Exact ties are kept: two identical
points do not dominate each other, so both stay on the frontier.
"""
from __future__ import annotations

from typing import Any, Literal, Mapping, Sequence, TypeVar

T = TypeVar("T")
Direction = Literal["maximize", "minimize"]


def _oriented(item: Mapping[str, float], objectives: Mapping[str, Direction]) -> list[float]:
    out = []
    for name, direction in objectives.items():
        if name not in item:
            raise KeyError(f"item is missing objective '{name}'")
        v = float(item[name])
        out.append(v if direction == "maximize" else -v)
    return out


def pareto_mask(items: Sequence[Mapping[str, float]], objectives: Mapping[str, Direction]) -> list[bool]:
    """True for each item not dominated by any other."""
    if not objectives:
        raise ValueError("need at least one objective")
    for name, d in objectives.items():
        if d not in ("maximize", "minimize"):
            raise ValueError(f"objective '{name}' direction must be 'maximize' or 'minimize', got '{d}'")
    pts = [_oriented(it, objectives) for it in items]
    mask = []
    for i, p in enumerate(pts):
        dominated = any(
            j != i and all(qk >= pk for qk, pk in zip(q, p)) and any(qk > pk for qk, pk in zip(q, p))
            for j, q in enumerate(pts)
        )
        mask.append(not dominated)
    return mask


def pareto_frontier(
    items: Sequence[T],
    objectives: Mapping[str, Direction],
    *,
    metrics: Any = None,
) -> list[T]:
    """Items on the frontier, in input order. `metrics(item)` maps an item to its objective values
    (default: the item itself is the mapping)."""
    vals = [metrics(it) if metrics else it for it in items]
    return [it for it, keep in zip(items, pareto_mask(vals, objectives)) if keep]
