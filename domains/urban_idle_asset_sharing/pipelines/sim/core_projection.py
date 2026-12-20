"""Exact L2 projection onto the core (or least core) of a small TU game (iter_003 payout rule).

    x* = argmin ||x - phi||^2  s.t.  sum_i x_i = v(N),  x(S) >= v(S) - eps  for every proper coalition S,

with eps = max(0, eps*) and eps* the least-core value (min eps such that the eps-core is non-empty).
The core is a polytope, so the projection is unique and 1-Lipschitz in phi, and it inherits efficiency,
symmetry (a symmetric phi projected onto a symmetric polytope stays symmetric) and the dummy property
(x_d >= v({d}) = 0 and x(N - d) >= v(N - d) = v(N) force x_d = 0).

Solver: Goldfarb-Idnani dual active-set method specialised to an identity Hessian (exact up to round-off for
the tiny problems here: n <= 12 players, 2^n - 2 inequality rows). Feasibility of the eps-core is decided by
one HiGHS LP per game (scipy.optimize.linprog) only when phi itself is not already in the core.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import linprog

TOL = 1e-10


@lru_cache(maxsize=None)
def coalition_rows(n: int) -> np.ndarray:
    """(2^n - 2, n) 0/1 rows of every proper non-empty coalition, ordered by bitmask 1 .. 2^n - 2."""
    k = np.arange(1, 2 ** n - 1)
    return ((k[:, None] >> np.arange(n)) & 1).astype(float)


def least_core_eps(v: np.ndarray) -> float:
    """eps* = min eps s.t. x(N) = v(N), x(S) + eps >= v(S) for proper S (one HiGHS LP)."""
    n = int(round(np.log2(v.shape[-1])))
    A = coalition_rows(n)
    b = v[1:-1]
    # variables (x_1..x_n, eps); minimise eps; -x(S) - eps <= -v(S)
    c = np.zeros(n + 1)
    c[-1] = 1.0
    A_ub = -np.hstack([A, np.ones((A.shape[0], 1))])
    res = linprog(c, A_ub=A_ub, b_ub=-b, A_eq=np.hstack([np.ones((1, n)), np.zeros((1, 1))]), b_eq=[v[-1]],
                  bounds=[(None, None)] * (n + 1), method="highs")
    if not res.success:  # pragma: no cover - the LP is always feasible and bounded below
        raise RuntimeError(f"least-core LP failed: {res.message}")
    return float(res.x[-1])


def project_polytope(phi: np.ndarray, A: np.ndarray, b: np.ndarray, c_eq: float, max_iter: int = 500,
                     e: np.ndarray | None = None) -> np.ndarray:
    """argmin ||x - phi||^2 s.t. e.x = c_eq (e defaults to ones), A x >= b (Goldfarb-Idnani dual method,
    identity Hessian)."""
    n = phi.shape[0]
    e = np.ones(n) if e is None else np.asarray(e, dtype=float)
    x = phi + e * (c_eq - e @ phi) / (e @ e)
    act: list[int] = []        # active inequality rows
    u = np.zeros(0)            # their multipliers (>= 0)
    scale = 1.0 + np.abs(b).max(initial=0.0) + np.abs(phi).max(initial=0.0)
    for _ in range(max_iter):
        s = A @ x - b
        p = int(np.argmin(s))
        if s[p] >= -TOL * scale:
            return x
        n_p = A[p]
        u_p = 0.0
        for _inner in range(max_iter):
            N = np.column_stack([e] + [A[k] for k in act])            # (n, 1 + |act|)
            M = N.T @ N
            Minv_Nt = np.linalg.solve(M, N.T)                          # (1+|act|, n)
            r = Minv_Nt @ n_p                                          # dual step (eq first)
            z = n_p - N @ r                                            # primal step (projection onto null space)
            r_in = r[1:]
            # partial step: largest t keeping active multipliers >= 0
            t1, k_block = np.inf, -1
            for j, rj in enumerate(r_in):
                if rj > 1e-14:
                    tj = u[j] / rj
                    if tj < t1:
                        t1, k_block = tj, j
            zz = float(z @ n_p)
            t2 = np.inf if zz <= 1e-14 else -float(n_p @ x - b[p]) / zz
            t = min(t1, t2)
            if not np.isfinite(t):
                raise RuntimeError("projection infeasible (empty polytope)")
            if np.isfinite(t2):
                x = x + t * z
            u = u - t * r_in
            u_p += t
            if t2 <= t1:
                act.append(p)
                u = np.append(u, u_p)
                break
            # drop the blocking constraint and continue with the same p
            del act[k_block]
            u = np.delete(u, k_block)
        else:  # pragma: no cover
            raise RuntimeError("Goldfarb-Idnani inner loop did not converge")
    raise RuntimeError("Goldfarb-Idnani did not converge")  # pragma: no cover


def project_core(phi: np.ndarray, v: np.ndarray, tol: float = 1e-9) -> tuple[np.ndarray, float]:
    """Project phi (n,) onto the core of v (2^n,) or, if empty, onto the least core. Returns (x, eps_used)."""
    n = phi.shape[0]
    A = coalition_rows(n)
    b = v[1:-1]
    phi_eff = phi + (v[-1] - phi.sum()) / n
    if (A @ phi_eff - b).min() >= -tol:
        return phi_eff, 0.0
    eps = max(0.0, least_core_eps(v))
    if eps > 0:
        eps = eps * (1 + 1e-9) + 1e-12   # stay strictly inside numerically
    return project_polytope(phi, A, b - eps, float(v[-1])), eps


def project_core_batch(phi: np.ndarray, v: np.ndarray, active: np.ndarray | None = None):
    """Row-wise project_core over a batch: phi (F, n), v (F, 2^n). Players outside `active` (F, n) are
    removed from the game before projecting (their payout is 0). Returns (x (F, n), eps (F,))."""
    F, n = phi.shape
    x = np.zeros_like(phi)
    eps = np.zeros(F)
    act = np.ones_like(phi, dtype=bool) if active is None else active.astype(bool)
    for f in range(F):
        idx = np.flatnonzero(act[f])
        if idx.size == 0:
            continue
        if idx.size == 1:
            x[f, idx[0]] = v[f, 1 << idx[0]]
            continue
        sub = sub_game(v[f], idx, n)
        x[f, idx], eps[f] = project_core(phi[f, idx], sub)
    return x, eps


def sub_game(v_full: np.ndarray, idx: np.ndarray, n: int) -> np.ndarray:
    """Values of the sub-game on players idx (ordered), from full-game values indexed by bitmask over n."""
    m = idx.size
    k = np.arange(2 ** m)
    bits = (k[:, None] >> np.arange(m)) & 1
    full_mask = (bits * (1 << idx)[None, :]).sum(-1)
    return v_full[full_mask]


__all__ = ["coalition_rows", "least_core_eps", "project_core", "project_core_batch", "project_polytope", "sub_game"]
