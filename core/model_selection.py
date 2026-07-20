"""
model_selection.py
==================
AIC and BIC for the Vaidya ABC pipeline.

Because ABC uses distances rather than an explicit likelihood, we derive a
Gaussian pseudo-likelihood from the MAP (minimum-distance) accepted sample:

    residual_i = log10(V_obs_i) - log10(V_pred_i)
    SSR        = sum(residual_i²)   [= map_distance²  for L2 distance]
    σ̂²        = SSR / n             [MLE variance]
    log_lik    = -n/2 · log(2π σ̂²) - n/2

    AIC  = -2 · log_lik + 2k
    BIC  = -2 · log_lik + k · log(n)

where k is the number of free (estimated) parameters and n is the number of
observed time points.

This lets you compare models with different numbers of parameters
(e.g. the 6-parameter time-dependent model vs. the 4-parameter
constant-beta model) on the same data.

Usage
-----
    from model_selection import compute_aic_bic

    metrics = compute_aic_bic(
        map_distance=result.distances[np.argmin(result.distances)],
        n_obs=len(subject.t),
        n_params=6,   # free parameters estimated by ABC
    )
    print(metrics)
    # {'log_likelihood': -3.14, 'AIC': 18.28, 'BIC': 21.05,
    #  'n_obs': 12, 'n_params': 6, 'map_distance': 0.47}
"""

from __future__ import annotations

import math
from typing import TypedDict


class ModelSelectionMetrics(TypedDict):
    log_likelihood: float
    AIC: float
    BIC: float
    n_obs: int
    n_params: int
    map_distance: float


def compute_aic_bic(
    map_distance: float,
    n_obs: int,
    n_params: int,
) -> ModelSelectionMetrics:
    """Compute AIC and BIC from the MAP ABC distance.

    Parameters
    ----------
    map_distance : float
        The minimum accepted distance in the ABC posterior (L2 distance
        between log10 observed and predicted viral loads).  Equals
        sqrt(SSR).
    n_obs : int
        Number of observed time points for this subject.
    n_params : int
        Number of free parameters estimated by ABC (e.g. 6 for the
        time-dependent model, 4 for the constant-beta model).  Do NOT
        count fixed parameters (c, V0, T0, I0) or the grid-searched tau.

    Returns
    -------
    dict with keys: log_likelihood, AIC, BIC, n_obs, n_params, map_distance
    """
    if n_obs <= 0:
        raise ValueError(f"n_obs must be positive, got {n_obs}")
    if n_params <= 0:
        raise ValueError(f"n_params must be positive, got {n_params}")
    if map_distance < 0:
        raise ValueError(f"map_distance must be non-negative, got {map_distance}")

    ssr = map_distance ** 2                  # sum of squared residuals
    n = n_obs

    # MLE variance (plug-in); guard against zero SSR (perfect fit)
    sigma2 = ssr / n if ssr > 0 else 1e-300

    log_lik = -0.5 * n * math.log(2 * math.pi * sigma2) - 0.5 * n

    aic = -2 * log_lik + 2 * n_params
    bic = -2 * log_lik + n_params * math.log(n)

    return ModelSelectionMetrics(
        log_likelihood=round(log_lik, 4),
        AIC=round(aic, 4),
        BIC=round(bic, 4),
        n_obs=n_obs,
        n_params=n_params,
        map_distance=round(map_distance, 6),
    )
