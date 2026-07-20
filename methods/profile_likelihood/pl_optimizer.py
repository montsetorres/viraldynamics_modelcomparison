"""
pl_optimizer.py
===============
Bounded numerical optimisation used in two places:

  * the global maximum-likelihood fit (``fit_mle``) over *all* free
    parameters, which anchors every profile at chi2(theta_hat); and
  * the constrained re-optimisation (``reoptimize``) that, at each grid value
    of a profiled parameter, minimises chi2 over *the remaining* free
    parameters.

All optimisation happens in "optimiser space" (log10 for loguniform
parameters, identity for uniform ones) so that parameters spanning many orders
of magnitude are well conditioned and the prior support becomes a simple box.
A multi-start L-BFGS-B search with an optional Nelder-Mead polish guards
against local minima and the penalty cliff created by the ``beta_inf < beta0``
constraint.

Inputs : ModelSpec (pl_config), SubjectData (data_loader), the chi2 objective
         (pl_likelihood).
Outputs: OptResult objects (best chi2, the natural-scale parameter dict, and
         the raw optimiser vector for warm-starting the next grid point).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from data_loader import SubjectData
from pl_config import ModelSpec
from pl_likelihood import chi2

try:
    from scipy.optimize import minimize as _scipy_minimize
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover - exercised when scipy is absent
    _HAVE_SCIPY = False


def _nelder_mead(func, x0, lo, hi, maxiter=400, tol=1e-8):
    """Bounded Nelder-Mead simplex (pure numpy fallback for when scipy is not
    installed). Points are clipped into [lo, hi]. Returns (x_best, f_best)."""
    x0 = np.clip(np.asarray(x0, dtype=float), lo, hi)
    n = len(x0)
    if n == 0:
        return x0, float(func(x0))
    # Build initial simplex.
    span = np.where(np.abs(x0) > 1e-8, 0.05 * np.abs(x0), 0.05)
    sim = [x0.copy()]
    for i in range(n):
        p = x0.copy()
        p[i] = np.clip(p[i] + span[i], lo[i], hi[i])
        sim.append(p)
    sim = np.array(sim)
    fval = np.array([func(p) for p in sim])

    a, g, r, s = 1.0, 2.0, 0.5, 0.5  # reflect, expand, contract, shrink
    for _ in range(maxiter):
        order = np.argsort(fval)
        sim, fval = sim[order], fval[order]
        if np.max(np.abs(fval[1:] - fval[0])) < tol:
            break
        centroid = sim[:-1].mean(axis=0)
        xr = np.clip(centroid + a * (centroid - sim[-1]), lo, hi)
        fr = func(xr)
        if fr < fval[0]:
            xe = np.clip(centroid + g * (xr - centroid), lo, hi)
            fe = func(xe)
            sim[-1], fval[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < fval[-2]:
            sim[-1], fval[-1] = xr, fr
        else:
            xc = np.clip(centroid + r * (sim[-1] - centroid), lo, hi)
            fc = func(xc)
            if fc < fval[-1]:
                sim[-1], fval[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    sim[i] = np.clip(sim[0] + s * (sim[i] - sim[0]), lo, hi)
                    fval[i] = func(sim[i])
    order = np.argsort(fval)
    return sim[order][0], float(fval[order][0])


def _local_min(func, start, lo, hi):
    """One bounded local minimisation: scipy L-BFGS-B if available, else the
    numpy Nelder-Mead fallback."""
    start = np.clip(np.asarray(start, dtype=float), lo, hi)
    if _HAVE_SCIPY:
        try:
            res = _scipy_minimize(func, start, method="L-BFGS-B",
                                  bounds=list(zip(lo, hi)),
                                  options={"maxiter": 300, "ftol": 1e-10})
            return np.asarray(res.x), float(res.fun)
        except Exception:
            pass
    return _nelder_mead(func, start, lo, hi)


@dataclass
class OptResult:
    chi2: float
    theta: dict[str, float]            # natural-scale values of ALL free params
    x: np.ndarray = field(default=None)  # optimiser-space vector of opt_names
    opt_names: list[str] = field(default_factory=list)
    success: bool = True


def _bounds_for(spec: ModelSpec, names: list[str]) -> list[tuple[float, float]]:
    out = []
    for n in names:
        p = spec.params[n]
        out.append((spec.to_opt(n, p.lower), spec.to_opt(n, p.upper)))
    return out


def optimize_subset(
    subject: SubjectData,
    spec: ModelSpec,
    opt_names: list[str],
    override: dict[str, float] | None = None,
    x0: np.ndarray | None = None,
    n_starts: int = 6,
    seed: int = 0,
    use_scipy: bool = True,
    polish: bool = True,
) -> OptResult:
    """Minimise chi2 over ``opt_names`` (in optimiser space), holding any
    ``override`` parameters fixed. Multi-start + optional Nelder-Mead polish.

    ``x0`` (optimiser-space vector for ``opt_names``) is used as the first
    start when provided, enabling warm starts along a profile sweep.
    """
    override = override or {}
    bounds = _bounds_for(spec, opt_names)
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    rng = np.random.default_rng(seed)

    nominal = spec.nominal()
    nominal_x = np.array([spec.to_opt(n, nominal[n]) for n in opt_names])

    def objective(x):
        free = {n: spec.from_opt(n, xi) for n, xi in zip(opt_names, x)}
        return chi2(free, subject, spec, override=override, use_scipy=use_scipy)

    starts: list[np.ndarray] = []
    if x0 is not None:
        starts.append(np.clip(np.asarray(x0, dtype=float), lo, hi))
    starts.append(np.clip(nominal_x, lo, hi))
    for _ in range(max(0, n_starts - len(starts))):
        starts.append(rng.uniform(lo, hi))

    best: OptResult | None = None
    for s in starts:
        try:
            xb, fb = _local_min(objective, s, lo, hi)
        except Exception:
            xb, fb = s, objective(s)
        if best is None or fb < best.chi2:
            theta = dict(override)
            theta.update({n: spec.from_opt(n, xi) for n, xi in zip(opt_names, xb)})
            best = OptResult(chi2=fb, theta=theta, x=np.asarray(xb),
                             opt_names=list(opt_names), success=True)

    if polish and best is not None:
        try:
            xb, fb = _nelder_mead(objective, best.x, lo, hi)
            if fb < best.chi2:
                theta = dict(override)
                theta.update({n: spec.from_opt(n, xi) for n, xi in zip(opt_names, xb)})
                best = OptResult(chi2=fb, theta=theta, x=np.asarray(xb),
                                 opt_names=list(opt_names), success=True)
        except Exception:
            pass

    return best


def fit_mle(subject: SubjectData, spec: ModelSpec, n_starts: int = 12,
            seed: int = 0, use_scipy: bool = True) -> OptResult:
    """Global maximum-likelihood fit over all free parameters."""
    return optimize_subset(subject, spec, spec.free_names,
                           override=None, x0=None, n_starts=n_starts,
                           seed=seed, use_scipy=use_scipy)


def reoptimize(subject: SubjectData, spec: ModelSpec, fixed_name: str,
               fixed_value: float, x0: np.ndarray | None = None,
               n_starts: int = 4, seed: int = 0,
               use_scipy: bool = True) -> OptResult:
    """Re-optimise all free parameters except ``fixed_name``, which is clamped
    at ``fixed_value`` (one point of a profile)."""
    opt_names = [n for n in spec.free_names if n != fixed_name]
    return optimize_subset(subject, spec, opt_names,
                           override={fixed_name: fixed_value},
                           x0=x0, n_starts=n_starts, seed=seed,
                           use_scipy=use_scipy)
