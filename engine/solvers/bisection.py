"""Parameterized bisection for a monotone scalar condition.

Each step evaluates the interior point `low + split * (high - low)`; the default split 0.5 is the
interior midpoint 0.5 * (low + high). `split` must lie strictly inside (0, 1), so the evaluation point
never sits on a bracket end (an end point was already evaluated and would stall the search).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class BisectionResult:
    x: float                      # best estimate of the crossing (midpoint of the final bracket)
    low: float
    high: float
    iterations: int
    converged: bool
    history: list[tuple[float, float]] = field(default_factory=list)  # (point, f(point) - target)


def interior_point(low: float, high: float, split: float = 0.5) -> float:
    if not (0.0 < split < 1.0):
        raise ValueError(f"split must lie strictly inside (0, 1), got {split}")
    if split == 0.5:
        return 0.5 * (low + high)
    return low + split * (high - low)


def bisect(
    f: Callable[[float], float],
    low: float,
    high: float,
    *,
    target: float = 0.0,
    tol: float = 1e-9,
    max_iter: int = 200,
    split: float = 0.5,
) -> BisectionResult:
    """Find x in [low, high] where f(x) crosses `target`.

    f(low) - target and f(high) - target must have opposite signs (or one of them be zero).
    Stops when the bracket is narrower than `tol` or an evaluation hits the target exactly.
    """
    if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
        raise ValueError(f"need finite low < high, got [{low}, {high}]")
    if tol <= 0 or max_iter < 1:
        raise ValueError("tol must be > 0 and max_iter >= 1")
    flo, fhi = f(low) - target, f(high) - target
    if flo == 0.0:
        return BisectionResult(low, low, low, 0, True, [(low, flo)])
    if fhi == 0.0:
        return BisectionResult(high, high, high, 0, True, [(high, fhi)])
    if (flo > 0) == (fhi > 0):
        raise ValueError(f"f(low) and f(high) do not bracket the target (signs {flo:+g}, {fhi:+g})")
    history: list[tuple[float, float]] = []
    for i in range(1, max_iter + 1):
        x = interior_point(low, high, split)
        fx = f(x) - target
        history.append((x, fx))
        if fx == 0.0:
            return BisectionResult(x, x, x, i, True, history)
        if (fx > 0) == (flo > 0):
            low, flo = x, fx
        else:
            high = x
        if high - low < tol:
            return BisectionResult(0.5 * (low + high), low, high, i, True, history)
    return BisectionResult(0.5 * (low + high), low, high, max_iter, False, history)
