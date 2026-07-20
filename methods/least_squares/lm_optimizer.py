"""
lm_optimizer.py
================
Pure-numpy bounded Levenberg-Marquardt least-squares optimizer.

Used as a drop-in replacement for scipy.optimize.least_squares (method
"trf"), which is unavailable in some environments this project runs in.
Operates in the optimiser-space coordinates already provided by
LSModelSpec.pack()/unpack() (log10 for loguniform params), so box bounds
are simple axis-aligned constraints there. Bounds are enforced by
clipping each proposed step back into the box (a standard, simple
approximation to a true trust-region-reflective method).
"""
from __future__ import annotations
import numpy as np


def _finite_diff_jacobian(fun, x, r0, bounds_lo, bounds_hi, eps=1e-6):
    n = len(x)
    m = len(r0)
    J = np.zeros((m, n))
    for j in range(n):
        dx = eps * max(1.0, abs(x[j]))
        xp = x.copy()
        xp[j] = min(x[j] + dx, bounds_hi[j])
        if xp[j] == x[j]:
            xp[j] = max(x[j] - dx, bounds_lo[j])
            rp = fun(xp)
            J[:, j] = (r0 - rp) / (x[j] - xp[j] + 1e-300)
        else:
            rp = fun(xp)
            J[:, j] = (rp - r0) / (xp[j] - x[j] + 1e-300)
    return J


def bounded_lm(fun, x0, bounds_lo, bounds_hi, max_iter=60, ftol=1e-10):
    """Minimise sum(fun(x)**2) subject to box bounds via damped Gauss-Newton.

    Args:
        fun:         callable(x) -> residual vector.
        x0:          starting point (optimiser-space coordinates).
        bounds_lo/hi: box bounds (same coordinate space as x0).
        max_iter:    max outer (Gauss-Newton) iterations.
        ftol:        relative cost-improvement stopping tolerance.

    Returns:
        (x_best, cost_best, success, n_evals)
    """
    x = np.clip(np.asarray(x0, dtype=float), bounds_lo, bounds_hi)
    r = fun(x)
    cost = float(np.sum(r ** 2))
    lam = 1e-3
    n_evals = 1
    success = False

    for it in range(max_iter):
        J = _finite_diff_jacobian(fun, x, r, bounds_lo, bounds_hi)
        n_evals += len(x)
        JTJ = J.T @ J
        JTr = J.T @ r
        diag = np.diag(JTJ).copy()
        diag[diag < 1e-12] = 1e-12

        improved = False
        for _ in range(12):  # inner damping search
            A = JTJ + lam * np.diag(diag)
            try:
                delta = np.linalg.solve(A, -JTr)
            except np.linalg.LinAlgError:
                delta, *_ = np.linalg.lstsq(A, -JTr, rcond=None)

            x_new = np.clip(x + delta, bounds_lo, bounds_hi)
            r_new = fun(x_new)
            n_evals += 1
            cost_new = float(np.sum(r_new ** 2))

            if np.isfinite(cost_new) and cost_new < cost:
                improvement = cost - cost_new
                x, r, cost = x_new, r_new, cost_new
                lam = max(lam / 3.0, 1e-12)
                improved = True
                if improvement < ftol * max(1.0, cost):
                    success = True
                break
            else:
                lam *= 4.0
                if lam > 1e10:
                    break

        if not improved:
            success = True
            break

    return x, cost, success, n_evals
