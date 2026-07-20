"""
pl_likelihood.py
================
The objective function that everything else minimises.

The observation model is Gaussian noise on log10 viral load with a *fixed*
standard deviation ``sigma`` (read from the config). For a parameter vector
theta the negative-twice-log-likelihood reduces to a chi-square:

    chi2(theta) = sum_i ( log10 V_model(t_i; theta) - log10 V_obs(t_i) )^2 / sigma^2

Up to an additive constant that is identical for every theta, this equals
-2 log L(theta). Because the profile-likelihood machinery only ever looks at
*differences* of chi-square (delta-chi2 against the best fit), that constant is
irrelevant and is dropped. The fixed sigma sets the absolute scale, and hence
the width of the confidence intervals.

Hard constraints (e.g. ``beta_inf < beta0``) and simulator failures (ODE
blow-up, non-finite output) return a large finite penalty rather than ``inf``
so the optimiser can still descend back into the feasible region.

Inputs : a ModelSpec (pl_config), a SubjectData (data_loader), parameter values.
Outputs: scalar chi-square values.
"""
from __future__ import annotations

import numpy as np

from viral_model import viral_load_log10
from data_loader import SubjectData
from pl_config import ModelSpec


# Returned when a parameter set is infeasible or the simulation fails. Large
# enough to be rejected by any optimiser, finite so gradients/descent still
# work near the boundary.
PENALTY = 1e12


def chi2(free: dict[str, float], subject: SubjectData, spec: ModelSpec,
         override: dict[str, float] | None = None, use_scipy: bool = True) -> float:
    """Chi-square (= -2 log L up to a constant) for free-parameter values.

    Args:
        free:     dict of free-parameter natural values.
        subject:  SubjectData with ``.t`` and ``.v_log10``.
        spec:     ModelSpec describing the model version + sigma.
        override: extra parameters to pin (used to clamp the profiled param).
        use_scipy: use the LSODA integrator (falls back to RK4 if unavailable).
    """
    theta = dict(free)
    if override:
        theta.update(override)
    if not spec.check_constraints(theta):
        return PENALTY

    params = spec.build_params(free, override=override)
    try:
        v_pred = viral_load_log10(subject.t, params, use_scipy=use_scipy)
    except Exception:
        return PENALTY
    if not np.all(np.isfinite(v_pred)):
        return PENALTY

    resid = v_pred - subject.v_log10
    sigma = spec.sigma_log10
    return float(np.sum(resid ** 2) / (sigma ** 2))


def chi2_from_opt(x, subject: SubjectData, spec: ModelSpec,
                  override: dict[str, float] | None = None,
                  use_scipy: bool = True) -> float:
    """Same as :func:`chi2` but takes an optimiser-space vector (the form the
    optimiser hands back). Out-of-bounds vectors are penalised."""
    free = spec.unpack(x)
    return chi2(free, subject, spec, override=override, use_scipy=use_scipy)


def neg_log_likelihood(free: dict[str, float], subject: SubjectData,
                       spec: ModelSpec, **kw) -> float:
    """Convenience: -log L = chi2 / 2 (constant dropped)."""
    return 0.5 * chi2(free, subject, spec, **kw)
