"""
pl_profile.py
=============
The profile-likelihood engine — the file that implements the method itself.

For one parameter at a time it:

  1. anchors on the global fit chi2(theta_hat) from pl_optimizer.fit_mle;
  2. sweeps the parameter across a grid spanning its full prior range
     (log-spaced for loguniform parameters, linear for uniform ones);
  3. at each grid value, clamps that parameter and re-optimises *all* the
     others (pl_optimizer.reoptimize), warm-starting from the previous grid
     point so the walk stays on the ridge of best fit;
  4. records the profile chi2 and the re-optimised values of the other
     parameters (the "functional relations");
  5. converts to delta-chi2 against the best fit and reads off confidence
     intervals where the profile crosses the Wilks threshold
     (delta-chi2 = 3.84 for 95%, 1.00 for 68%, 1 degree of freedom).

The shape of each profile classifies the parameter: a parabolic well with two
finite crossings is *identifiable*; a profile that stays below threshold out to
a prior edge is *practically non-identifiable* (one or both bounds open).

Inputs : ModelSpec (pl_config), SubjectData (data_loader).
Outputs: ProfileResult objects (grid, chi2, delta-chi2, parameter paths, CIs)
         and a ProfileRun bundling the MLE plus all per-parameter profiles.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from data_loader import SubjectData
from pl_config import ModelSpec
from pl_optimizer import fit_mle, reoptimize, OptResult


@dataclass
class ProfileResult:
    name: str
    values: np.ndarray              # grid of the profiled parameter (natural)
    chi2: np.ndarray                # profile chi2 at each grid value
    delta: np.ndarray               # chi2 - chi2_best
    theta_path: list[dict]          # re-optimised free params at each grid value
    mle_value: float
    threshold: float                # Wilks threshold used for the CI (95%)
    ci_lower: float
    ci_upper: float
    identifiable: bool

    def to_dataframe(self):
        import pandas as pd
        df = pd.DataFrame({"value": self.values, "chi2": self.chi2,
                           "delta_chi2": self.delta})
        # functional relations: re-optimised value of every other parameter.
        for k in (self.theta_path[0].keys() if self.theta_path else []):
            if k == self.name:
                continue
            df[f"reopt_{k}"] = [tp.get(k, np.nan) for tp in self.theta_path]
        return df


@dataclass
class ProfileRun:
    subject_id: str
    spec: ModelSpec
    mle: OptResult
    profiles: dict[str, ProfileResult] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Confidence-interval helpers
# ---------------------------------------------------------------------------

def _interp_cross(v0, d0, v1, d1, thr):
    if d1 == d0:
        return v1
    return v0 + (thr - d0) * (v1 - v0) / (d1 - d0)


def _confidence_interval(values, delta, thr, mle_value):
    """Find where the profile crosses ``thr`` on each side of the optimum.
    Returns (lower, upper); an open side is reported as -inf / +inf."""
    order = np.argsort(values)
    v = np.asarray(values)[order]
    d = np.asarray(delta)[order]
    finite = np.isfinite(d)
    v, d = v[finite], d[finite]
    if len(v) == 0:
        return (-np.inf, np.inf)
    anchor = int(np.argmin(np.abs(v - mle_value)))

    # upper crossing: walk to higher values until delta exceeds threshold
    upper = np.inf
    for i in range(anchor, len(v) - 1):
        if d[i] <= thr < d[i + 1]:
            upper = _interp_cross(v[i], d[i], v[i + 1], d[i + 1], thr)
            break
    # lower crossing: walk to lower values
    lower = -np.inf
    for i in range(anchor, 0, -1):
        if d[i] <= thr < d[i - 1]:
            lower = _interp_cross(v[i], d[i], v[i - 1], d[i - 1], thr)
            break
    return (lower, upper)


# ---------------------------------------------------------------------------
# Single-parameter profile
# ---------------------------------------------------------------------------

def profile_parameter(subject: SubjectData, spec: ModelSpec, name: str,
                      mle: OptResult, n_points: int = 25, n_starts: int = 3,
                      seed: int = 0, use_scipy: bool = True,
                      verbose: bool = False) -> ProfileResult:
    """Compute the profile likelihood of a single parameter."""
    grid = np.asarray(spec.grid_for(name, n_points), dtype=float)
    opt_names = [n for n in spec.free_names if n != name]

    def theta_to_x(theta):
        return np.array([spec.to_opt(n, theta[n]) for n in opt_names])

    mle_value = mle.theta[name]
    anchor = int(np.argmin(np.abs(grid - mle_value)))

    chi2s = np.full(n_points, np.nan)
    theta_path: list[dict] = [None] * n_points

    # Anchor point: warm-start from the global MLE.
    res = reoptimize(subject, spec, name, grid[anchor], x0=theta_to_x(mle.theta),
                     n_starts=n_starts, seed=seed, use_scipy=use_scipy)
    chi2s[anchor] = res.chi2
    theta_path[anchor] = res.theta

    # Sweep upward, warm-starting from the previous grid point.
    prev = res
    for i in range(anchor + 1, n_points):
        r = reoptimize(subject, spec, name, grid[i], x0=theta_to_x(prev.theta),
                       n_starts=max(1, n_starts - 1), seed=seed + i,
                       use_scipy=use_scipy)
        chi2s[i] = r.chi2
        theta_path[i] = r.theta
        prev = r
        if verbose:
            print(f"    {name}={grid[i]:.4g}  chi2={r.chi2:.3f}")

    # Sweep downward.
    prev = res
    for i in range(anchor - 1, -1, -1):
        r = reoptimize(subject, spec, name, grid[i], x0=theta_to_x(prev.theta),
                       n_starts=max(1, n_starts - 1), seed=seed + 1000 + i,
                       use_scipy=use_scipy)
        chi2s[i] = r.chi2
        theta_path[i] = r.theta
        prev = r
        if verbose:
            print(f"    {name}={grid[i]:.4g}  chi2={r.chi2:.3f}")

    # Re-baseline: the profile can never beat the true global minimum, so the
    # smallest chi2 seen anywhere is the best estimate of chi2_hat.
    baseline = float(np.nanmin([mle.chi2, np.nanmin(chi2s)]))
    delta = chi2s - baseline
    delta = np.where(np.isfinite(delta) & (delta < 0), 0.0, delta)

    thr = spec.ci_levels.get("95", 3.84)
    lower, upper = _confidence_interval(grid, delta, thr, mle_value)
    identifiable = np.isfinite(lower) and np.isfinite(upper)

    return ProfileResult(
        name=name, values=grid, chi2=chi2s, delta=delta, theta_path=theta_path,
        mle_value=mle_value, threshold=thr, ci_lower=lower, ci_upper=upper,
        identifiable=bool(identifiable),
    )


# ---------------------------------------------------------------------------
# Full run
# ---------------------------------------------------------------------------

def run_profiles(subject: SubjectData, spec: ModelSpec,
                 names: list[str] | None = None, n_points: int = 25,
                 n_starts: int = 3, mle_starts: int = 12, seed: int = 0,
                 use_scipy: bool = True, verbose: bool = True) -> ProfileRun:
    """Fit the MLE, then profile every requested parameter (all free params by
    default)."""
    if verbose:
        print(f"[{subject.subject_id}] fitting MLE over {spec.free_names} ...")
    mle = fit_mle(subject, spec, n_starts=mle_starts, seed=seed, use_scipy=use_scipy)
    if verbose:
        print(f"  MLE chi2 = {mle.chi2:.4f}")

    names = names or list(spec.free_names)
    run = ProfileRun(subject_id=subject.subject_id, spec=spec, mle=mle)
    for nm in names:
        if verbose:
            print(f"  profiling {nm} ...")
        run.profiles[nm] = profile_parameter(
            subject, spec, nm, mle, n_points=n_points, n_starts=n_starts,
            seed=seed, use_scipy=use_scipy, verbose=False,
        )
        if verbose:
            pr = run.profiles[nm]
            print(f"    CI95 = [{pr.ci_lower:.4g}, {pr.ci_upper:.4g}]  "
                  f"identifiable={pr.identifiable}")
    return run
