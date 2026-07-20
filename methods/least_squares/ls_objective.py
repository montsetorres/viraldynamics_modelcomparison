"""
ls_objective.py
===============
Residuals and sum-of-squares objective for Least Squares fitting.

The observation model:
    log10(V_model(t_i; theta)) ≈ log10(V_obs(t_i))  +  ε_i

The residual for observation i is:
    r_i = log10(V_model(t_i; theta)) - log10(V_obs(t_i))

The objective minimised by the optimiser is:
    SSR(theta) = Σ r_i²   (sum of squared residuals)

This is pure Least Squares — no sigma weighting. If you want to weight
by measurement uncertainty later, divide each r_i by its σ_i.

Note: under Gaussian noise SSR is proportional to -2 log L, so minimising
SSR is identical to MLE with Gaussian errors (see ReadMe_LeastSquares.md).

Inputs : LSModelSpec (ls_config), SubjectData (data_loader), parameter values
Outputs: scalar SSR, residual vector, or gradient-ready form for the solver
"""
from __future__ import annotations

import numpy as np

from viral_model import viral_load_log10
from data_loader import SubjectData
from ls_config import LSModelSpec


# Penalty returned when parameters are infeasible or the ODE blows up.
# Large but finite so gradient-based solvers can still find their way back.
PENALTY = 1e12


def residuals(free: dict[str, float], subject: SubjectData,
              spec: LSModelSpec,
              override: dict[str, float] | None = None,
              use_scipy: bool = True) -> np.ndarray:
    """Compute the residual vector  r_i = V_model_log10 - V_obs_log10.

    Args:
        free:      free-parameter dict in natural (linear) scale.
        subject:   SubjectData with .t and .v_log10.
        spec:      LSModelSpec describing the model version.
        override:  extra parameters to pin (e.g. grid scan value).
        use_scipy: use LSODA integrator; falls back to RK4 if unavailable.

    Returns:
        Array of residuals, length = len(subject.t).
        On failure, returns an array of sqrt(PENALTY) so that SSR == PENALTY.
    """
    theta = dict(free)
    if override:
        theta.update(override)
    if not spec.check_constraints(theta):
        return np.full(len(subject.t), np.sqrt(PENALTY))

    params = spec.build_params(free, override=override)
    try:
        v_pred = viral_load_log10(subject.t, params, use_scipy=use_scipy)
    except Exception:
        return np.full(len(subject.t), np.sqrt(PENALTY))

    if not np.all(np.isfinite(v_pred)):
        return np.full(len(subject.t), np.sqrt(PENALTY))

    return v_pred - subject.v_log10


def ssr(free: dict[str, float], subject: SubjectData,
        spec: LSModelSpec,
        override: dict[str, float] | None = None,
        use_scipy: bool = True) -> float:
    """Sum of squared residuals — the scalar LS objective.

    Args: same as residuals().
    Returns: float SSR value.
    """
    r = residuals(free, subject, spec, override=override, use_scipy=use_scipy)
    return float(np.sum(r ** 2))


def ssr_from_opt(x: np.ndarray, subject: SubjectData,
                 spec: LSModelSpec,
                 override: dict[str, float] | None = None,
                 use_scipy: bool = True) -> float:
    """SSR taking an optimiser-space vector x instead of a dict.

    This is the form scipy.optimize.minimize receives directly.
    """
    free = spec.unpack(x)
    return ssr(free, subject, spec, override=override, use_scipy=use_scipy)


def residuals_from_opt(x: np.ndarray, subject: SubjectData,
                       spec: LSModelSpec,
                       override: dict[str, float] | None = None,
                       use_scipy: bool = True) -> np.ndarray:
    """Residual vector taking an optimiser-space vector x.

    This is the form scipy.optimize.least_squares receives directly.
    """
    free = spec.unpack(x)
    return residuals(free, subject, spec, override=override, use_scipy=use_scipy)
