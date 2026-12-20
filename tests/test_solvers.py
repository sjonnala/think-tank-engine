"""engine/solvers: bisection (interior midpoint), paired-seed CIs and the Pareto frontier."""
from __future__ import annotations

import math

import numpy as np
import pytest

from engine.solvers import bisect, paired_ci, paired_differences, pareto_frontier, pareto_mask
from engine.solvers.bisection import interior_point


# --------------------------------------------------------------------------- bisection
def test_first_evaluation_is_the_interior_midpoint():
    seen = []

    def f(x):
        seen.append(x)
        return x - 0.3

    bisect(f, 0.0, 1.0, tol=1e-6)
    assert seen[:2] == [0.0, 1.0]          # bracket check
    assert seen[2] == 0.5 * (0.0 + 1.0)    # first interior point is the midpoint
    assert seen[3] == 0.5 * (0.0 + 0.5)


def test_midpoint_is_exactly_half_sum():
    lo, hi = 0.1, 0.7
    assert interior_point(lo, hi) == 0.5 * (lo + hi)
    assert interior_point(lo, hi, 0.25) == pytest.approx(0.25)


@pytest.mark.parametrize("split", [0.0, 1.0, -0.1, 1.5])
def test_split_must_be_strictly_interior(split):
    with pytest.raises(ValueError):
        bisect(lambda x: x - 0.5, 0.0, 1.0, split=split)


def test_bisection_finds_roots_and_targets():
    r = bisect(lambda x: x * x, 0.0, 2.0, target=2.0, tol=1e-12)
    assert r.converged and abs(r.x - math.sqrt(2)) < 1e-10 and r.low <= r.x <= r.high
    r = bisect(lambda x: -x, -1.0, 3.0, target=-2.0)  # decreasing function
    assert abs(r.x - 2.0) < 1e-8
    assert bisect(lambda x: x - 0.5, 0.0, 1.0).iterations == 1  # exact hit at the midpoint


def test_bisection_input_errors_and_non_convergence():
    with pytest.raises(ValueError, match="bracket"):
        bisect(lambda x: x + 5, 0.0, 1.0)
    with pytest.raises(ValueError):
        bisect(lambda x: x, 1.0, 0.0)
    r = bisect(lambda x: x - 0.3, 0.0, 1.0, tol=1e-15, max_iter=3)
    assert not r.converged and r.iterations == 3 and len(r.history) == 3


# --------------------------------------------------------------------------- paired CI
def test_paired_differences_align_seeds():
    d = paired_differences({101: 1.0, 102: 4.0}, {102: 1.5, 101: 0.5})
    assert d == {101: 0.5, 102: 2.5}
    with pytest.raises(ValueError, match="seed sets differ"):
        paired_differences({1: 1.0}, {2: 1.0})
    with pytest.raises(ValueError):
        paired_differences({}, {})


def test_empirical_ci_is_percentiles_of_differences():
    diffs = list(np.linspace(-1.0, 1.0, 101))
    ci = paired_ci(diffs, level=0.9)
    assert ci.n == 101 and ci.method == "empirical"
    assert ci.lower == pytest.approx(np.quantile(diffs, 0.05)) and ci.upper == pytest.approx(np.quantile(diffs, 0.95))
    assert ci.mean == pytest.approx(0.0) and ci.median == pytest.approx(0.0)


def test_bootstrap_ci_is_seeded_and_narrower():
    rng = np.random.default_rng(3)
    diffs = {s: float(v) for s, v in enumerate(rng.normal(-0.03, 0.01, 64))}
    a = paired_ci(diffs, method="bootstrap", seed=7)
    b = paired_ci(diffs, method="bootstrap", seed=7)
    assert a == b                                   # deterministic for a given seed
    e = paired_ci(diffs)
    assert a.lower > e.lower and a.upper < e.upper  # CI of the mean is narrower than the spread
    assert a.lower < a.mean < a.upper < 0


def test_paired_ci_input_errors():
    with pytest.raises(ValueError):
        paired_ci([])
    with pytest.raises(ValueError):
        paired_ci([1.0, float("nan")])
    with pytest.raises(ValueError):
        paired_ci([1.0], level=1.0)
    with pytest.raises(ValueError):
        paired_ci([1.0], method="normal")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- Pareto
def test_pareto_respects_directions():
    pts = [
        {"id": "a", "cost": 1.0, "access": 0.8},
        {"id": "b", "cost": 2.0, "access": 0.9},
        {"id": "c", "cost": 2.5, "access": 0.85},  # dominated by b
        {"id": "d", "cost": 0.5, "access": 0.5},
    ]
    front = pareto_frontier(pts, {"cost": "minimize", "access": "maximize"})
    assert [p["id"] for p in front] == ["a", "b", "d"]
    front = pareto_frontier(pts, {"cost": "maximize", "access": "maximize"})
    assert [p["id"] for p in front] == ["b", "c"]


def test_pareto_keeps_exact_ties_and_uses_metrics_fn():
    pts = [("x", {"j": 1.0}), ("y", {"j": 1.0}), ("z", {"j": 2.0})]
    assert [p[0] for p in pareto_frontier(pts, {"j": "minimize"}, metrics=lambda p: p[1])] == ["x", "y"]
    assert pareto_mask([{"j": 1.0}, {"j": 1.0}], {"j": "maximize"}) == [True, True]


def test_pareto_input_errors():
    with pytest.raises(ValueError):
        pareto_mask([{"a": 1}], {"a": "up"})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        pareto_mask([{"a": 1}], {})
    with pytest.raises(KeyError):
        pareto_mask([{"a": 1}], {"b": "minimize"})
