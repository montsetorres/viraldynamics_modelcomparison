"""
ls_optimizer.py
===============
Optimisation loop for Least Squares fitting of the Vaidya model.

Two solvers are available and can be selected via ``method``:

  "trf"  (default)
      scipy.optimize.least_squares with the Trust Region Reflective
      algorithm. Works directly on the residual vector, exploits the
      Jacobian structure of LS problems, and handles box bounds natively.
      This is the recommended solver for nonlinear LS.

  "nelder-mead" | "l-bfgs-b" | any scipy.minimize method
      scipy.optimize.minimize on the scalar SSR. Useful as a fallback
      or for benchmarking. Bounds are passed via the ``bounds`` keyword.

Multi-start is supported: pass ``n_starts > 1`` to draw random starting
points from the prior box and keep the best result.

Inputs : LSModelSpec (ls_config), SubjectData (data_loader)
Outputs: LSResult dataclass with best-fit parameters, SSR, and diagnostics
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares, minimize

from data_loader import SubjectData
from ls_config import LSModelSpec
from ls_objective import ssr_from_opt, residuals_from_opt, PENALTY


@dataclass
class LSResult:
    """Container for one Least Squares fit result."""
    subject_id: str
    success: bool
    free_params: dict[str, float]        # best-fit values, natural scale
    ssr: float                           # sum of squared residuals at best fit
    n_obs: int                           # number of data points
    n_free: int                          # number of free parameters
    dof: int                             # degrees of freedom = n_obs - n_free
    rmse: float                          # sqrt(SSR / n_obs)
    message: str = ""
    n_function_evals: int = 0
    wall_time_s: float = 0.0
    all_starts: list[dict] = field(default_factory=list)  # diagnostics per start


def _random_start(spec: LSModelSpec, rng: np.random.Generator) -> np.ndarray:
    """Draw a random starting point uniformly from the optimiser-space box."""
    bounds = spec.bounds_opt()
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    return lo + rng.random(len(lo)) * (hi - lo)


def fit_subject(
    subject: SubjectData,
    spec: LSModelSpec,
    method: str = "trf",
    n_starts: int = 5,
    seed: int | None = 42,
    use_scipy_ode: bool = True,
    verbose: bool = False,
) -> LSResult:
    """Fit the Vaidya model to one subject using Least Squares.

    Args:
        subject:        SubjectData with .t and .v_log10.
        spec:           LSModelSpec — defines free/fixed parameters and bounds.
        method:         "trf" (recommended) or any scipy.optimize.minimize method.
        n_starts:       number of random restarts; best result is returned.
        seed:           random seed for reproducibility.
        use_scipy_ode:  use LSODA integrator (True) or RK4 (False).
        verbose:        print progress per start.

    Returns:
        LSResult with the best-fit parameters and diagnostics.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    bounds = spec.bounds_opt()
    bounds_lo = np.array([b[0] for b in bounds])
    bounds_hi = np.array([b[1] for b in bounds])

    # Ensure the nominal start is tried first.
    nominal_natural = spec.nominal()
    x_nominal = spec.pack(nominal_natural)
    starts = [x_nominal] + [_random_start(spec, rng) for _ in range(n_starts - 1)]

    best_ssr = np.inf
    best_x = x_nominal
    best_msg = "not started"
    best_nfev = 0
    all_starts = []

    for i, x0 in enumerate(starts):
        # Clip to bounds just in case the nominal violates them.
        x0 = np.clip(x0, bounds_lo, bounds_hi)

        try:
            if method == "trf":
                res = least_squares(
                    fun=lambda x: residuals_from_opt(x, subject, spec,
                                                     use_scipy=use_scipy_ode),
                    x0=x0,
                    bounds=(bounds_lo, bounds_hi),
                    method="trf",
                    ftol=1e-10,
                    xtol=1e-10,
                    gtol=1e-10,
                    max_nfev=5000,
                )
                val = float(np.sum(res.fun ** 2))
                msg = res.message
                nfev = res.nfev
                ok = res.success
            else:
                res = minimize(
                    fun=lambda x: ssr_from_opt(x, subject, spec,
                                               use_scipy=use_scipy_ode),
                    x0=x0,
                    method=method,
                    bounds=bounds,
                    options={"maxiter": 5000, "ftol": 1e-12},
                )
                val = float(res.fun)
                msg = res.message
                nfev = res.nfev
                ok = res.success

            all_starts.append({"start": i, "ssr": val, "success": ok, "msg": msg})

            if verbose:
                print(f"  start {i+1}/{len(starts)}: SSR={val:.4g}  {'OK' if ok else 'FAIL'}")

            if val < best_ssr:
                best_ssr = val
                best_x = res.x.copy()
                best_msg = msg
                best_nfev += nfev

        except Exception as exc:
            all_starts.append({"start": i, "ssr": PENALTY, "success": False, "msg": str(exc)})
            if verbose:
                print(f"  start {i+1}/{len(starts)}: exception — {exc}")

    best_free = spec.unpack(best_x)
    n_obs = len(subject.t)
    n_free = len(spec.free_names)

    return LSResult(
        subject_id=subject.subject_id,
        success=(best_ssr < PENALTY),
        free_params=best_free,
        ssr=best_ssr,
        n_obs=n_obs,
        n_free=n_free,
        dof=max(n_obs - n_free, 1),
        rmse=float(np.sqrt(best_ssr / n_obs)) if n_obs > 0 else np.nan,
        message=best_msg,
        n_function_evals=best_nfev,
        wall_time_s=time.perf_counter() - t0,
        all_starts=all_starts,
    )


def fit_all_subjects(
    subjects: list[SubjectData],
    spec: LSModelSpec,
    **kwargs,
) -> list[LSResult]:
    """Run fit_subject for every subject and return the list of results."""
    results = []
    for s in subjects:
        if kwargs.get("verbose"):
            print(f"\n--- Fitting subject {s.subject_id} ---")
        results.append(fit_subject(s, spec, **kwargs))
    return results
