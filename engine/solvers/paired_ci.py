"""Paired-seed differences and their confidence intervals.

Two policies run on the same seeds share their random draws, so the per-seed difference removes the
common noise. `paired_differences` aligns two seed->value maps; `paired_ci` gives an empirical
(percentile of the differences) or a seeded bootstrap (percentile of resampled means) interval.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class PairedCI:
    n: int
    mean: float
    median: float
    lower: float
    upper: float
    level: float
    method: str


def paired_differences(a: Mapping[int, float], b: Mapping[int, float]) -> dict[int, float]:
    """a[s] - b[s] for every seed s. Both maps must cover exactly the same seeds."""
    if set(a) != set(b):
        only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        raise ValueError(f"seed sets differ (only in a: {only_a}, only in b: {only_b})")
    if not a:
        raise ValueError("no seeds to compare")
    return {s: float(a[s]) - float(b[s]) for s in sorted(a)}


def paired_ci(
    diffs: Sequence[float] | Mapping[int, float],
    *,
    level: float = 0.95,
    method: Literal["empirical", "bootstrap"] = "empirical",
    n_boot: int = 2000,
    seed: int = 0,
) -> PairedCI:
    """CI for paired differences: 'empirical' = percentiles of the differences themselves,
    'bootstrap' = percentiles of the mean over `n_boot` resamples drawn with a seeded generator."""
    values = np.asarray(list(diffs.values()) if isinstance(diffs, Mapping) else list(diffs), dtype=float)
    if values.size == 0:
        raise ValueError("no differences")
    if not np.all(np.isfinite(values)):
        raise ValueError("differences must be finite")
    if not (0.0 < level < 1.0):
        raise ValueError("level must lie in (0, 1)")
    alpha = (1.0 - level) / 2.0
    if method == "empirical":
        lo, hi = np.quantile(values, [alpha, 1.0 - alpha])
    elif method == "bootstrap":
        if n_boot < 1:
            raise ValueError("n_boot must be >= 1")
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, values.size, size=(n_boot, values.size))
        means = values[idx].mean(axis=1)
        lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    else:
        raise ValueError(f"unknown method '{method}'")
    return PairedCI(
        n=int(values.size),
        mean=float(values.mean()),
        median=float(np.median(values)),
        lower=float(lo),
        upper=float(hi),
        level=level,
        method=method,
    )
