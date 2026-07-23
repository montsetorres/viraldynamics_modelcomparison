"""
abc_pipeline_constant.py
============================
Rejection ABC for the constant-infectivity version of the Vaidya model:

    beta(t) = beta0  for all t

This drops beta_inf, k, and tau entirely.

The 4 free parameters by default are: beta0, delta, p, d — matching the
time-dependent model's convention (d free by default, literature value
0.031/day available via ``fixed_extra={"d": 0.031}`` / run_abc.py's
``--fix d 0.031``; see Mohri et al. 2001, J Exp Med 194:1277-1288, and
Vaidya et al. 2018 Table 1 median d = 0.032/day).

c, V0, T0, I0 are fixed at the paper values (c=23, V0=1e-3, T0=1e4, I0=0) by
default, mirroring the time-dependent model. Pass ``free_names`` with c/V0/T0
added (run_abc.py's ``--free-all``) to estimate them jointly instead.

No tau grid search is needed — tau is irrelevant when beta is constant.
"""
from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np

from viral_model import ViralParams, viral_load_log10
from data_loader import SubjectData


# ---------------------------------------------------------------------------
# Priors over the 4 free parameters (constant-beta model), plus optional
# extra priors for the nominally-fixed c/V0/T0 (used only when a caller
# frees them, e.g. run_abc.py --free-all). Bounds match the least-squares /
# profile-likelihood priors so all methods agree.
# ---------------------------------------------------------------------------

PRIORS: dict[str, tuple[str, float, float]] = {
    "beta0": ("loguniform", 1e-8, 1e-4),
    "delta": ("uniform",    1e-2, 2.0),
    "p":     ("loguniform", 1e2,  1e6),
    "d":     ("uniform",    1e-3, 0.2),
    "c":     ("loguniform", 1.0,  1e2),
    "V0":    ("loguniform", 1e-5, 1e-1),
    "T0":    ("loguniform", 1e3,  1e5),
}

FREE_PARAM_NAMES = ("beta0", "delta", "p", "d")

# Fixed at paper values (Vaidya et al. 2018) by default.
FIXED_PARAMS = {"c": 23.0, "V0": 1e-3, "T0": 1e4, "I0": 0.0}


def sample_prior(
    rng: np.random.Generator,
    free_names: tuple[str, ...] = FREE_PARAM_NAMES,
    priors: dict[str, tuple[str, float, float]] | None = None,
) -> dict[str, float]:
    """One draw from the joint prior over ``free_names``."""
    priors = priors if priors is not None else PRIORS
    out: dict[str, float] = {}
    for name in free_names:
        kind, lo, hi = priors[name]
        if kind == "uniform":
            out[name] = rng.uniform(lo, hi)
        elif kind == "loguniform":
            out[name] = float(10.0 ** rng.uniform(np.log10(lo), np.log10(hi)))
    return out


# ---------------------------------------------------------------------------
# Distance
# ---------------------------------------------------------------------------

def _make_params(theta: dict[str, float],
                 fixed_values: dict[str, float] | None = None) -> ViralParams:
    """Build a constant-beta ViralParams: beta_inf = beta0, k = 0, tau = 0.

    Any name not in ``theta`` (i.e. not free) is taken from ``fixed_values``
    (default: FIXED_PARAMS), falling back to the ViralParams default.
    """
    fixed_values = fixed_values if fixed_values is not None else FIXED_PARAMS
    vals = ViralParams().as_dict()
    vals.update(fixed_values)
    vals.update(theta)
    return ViralParams(
        beta0=vals["beta0"],
        beta_inf=vals["beta0"],   # constant beta: beta_inf = beta0
        k=0.0,
        tau=0.0,
        delta=vals["delta"],
        p=vals["p"],
        d=vals["d"],
        c=vals["c"],
        V0=vals["V0"],
        T0=vals["T0"],
        I0=vals["I0"],
    )


def distance_log10_l2(theta: dict[str, float], subject: SubjectData,
                      use_scipy: bool = True,
                      fixed_values: dict[str, float] | None = None) -> float:
    """L2 distance between log10(VL) vectors for the constant-beta model."""
    params = _make_params(theta, fixed_values=fixed_values)
    try:
        v_pred = viral_load_log10(subject.t, params, use_scipy=use_scipy)
    except Exception:
        return np.inf
    if not np.all(np.isfinite(v_pred)):
        return np.inf
    return float(np.sqrt(np.sum((v_pred - subject.v_log10) ** 2)))


# ---------------------------------------------------------------------------
# Module-level worker (must be at module scope for multiprocessing on Windows)
# ---------------------------------------------------------------------------

def _draw_and_score(args):
    """args = (worker_seed, subject, use_scipy, free_names, priors, fixed_extra)

    ``fixed_extra`` (e.g. {"d": 0.031}) is merged with FIXED_PARAMS to build
    the simulator; passed explicitly (not read from module globals) so it
    survives being pickled to a spawned worker process on Windows.
    """
    worker_seed, subject, use_scipy, free_names, priors, fixed_extra = args
    rng = np.random.default_rng(worker_seed)
    theta = sample_prior(rng, free_names=free_names, priors=priors)
    fixed_values = {**FIXED_PARAMS, **fixed_extra} if fixed_extra else FIXED_PARAMS
    d = distance_log10_l2(theta, subject, use_scipy=use_scipy, fixed_values=fixed_values)
    return theta, d


# ---------------------------------------------------------------------------
# Rejection ABC (no tau grid — constant beta)
# ---------------------------------------------------------------------------

@dataclass
class ABCResult:
    samples: list[dict[str, float]]
    distances: list[float]
    n_attempts: int
    epsilon: float

    def to_dataframe(self):
        import pandas as pd
        df = pd.DataFrame(self.samples)
        df["distance"] = self.distances
        return df


def run_rejection_abc(
    subject: SubjectData,
    n_accept: int = 1000,
    epsilon: float | None = None,
    max_attempts: int = 200_000,
    seed: int = 0,
    use_scipy: bool = True,
    verbose: bool = True,
    n_workers: int | None = None,
    chunk_size: int = 256,
    free_names: tuple[str, ...] = FREE_PARAM_NAMES,
    priors: dict[str, tuple[str, float, float]] | None = None,
    fixed_extra: dict[str, float] | None = None,
) -> ABCResult:
    """Rejection ABC for the constant-beta model.

    ``free_names``/``priors``/``fixed_extra`` let a caller widen the
    estimated set (e.g. + c/V0/T0) or pin extra parameters (e.g. d), on top
    of the default 4 free params (beta0, delta, p, d) and c/V0/T0/I0 fixed.
    """
    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 1) - 1)
    priors = priors if priors is not None else PRIORS
    fixed_extra = fixed_extra or {}

    seed_seq = np.random.SeedSequence(seed)

    def _make_args(n: int) -> list:
        children = seed_seq.spawn(n)
        return [(int(c.generate_state(1)[0]), subject, use_scipy,
                 free_names, priors, fixed_extra)
                for c in children]

    def _run_batch(args, pool):
        if pool is None or n_workers == 1:
            return [_draw_and_score(a) for a in args]
        cs = max(1, len(args) // (n_workers * 4))
        return list(pool.map(_draw_and_score, args, chunksize=cs))

    pool = ProcessPoolExecutor(max_workers=n_workers) if n_workers > 1 else None

    try:
        accepted: list[dict[str, float]] = []
        dists: list[float] = []
        attempts = 0

        # Pilot to estimate epsilon
        if epsilon is None:
            pilot_n = 500
            pilot_results = _run_batch(_make_args(pilot_n), pool)
            attempts += pilot_n
            finite = [d for (_, d) in pilot_results if np.isfinite(d)]
            if not finite:
                raise RuntimeError("All pilot simulations failed.")
            epsilon = float(np.quantile(finite, 0.02))
            if verbose:
                print(f"  [pilot] epsilon={epsilon:.4f} "
                      f"({len(finite)}/{pilot_n} finite, {n_workers} workers)")
            accepted = [t for (t, d) in pilot_results if d <= epsilon]
            dists = [d for (_, d) in pilot_results if d <= epsilon]

        # Main loop
        while len(accepted) < n_accept and attempts < max_attempts:
            n_left = n_accept - len(accepted)
            if attempts > 0 and len(accepted) > 0:
                rate = len(accepted) / attempts
                est_needed = int(np.ceil(n_left / max(rate, 1e-4)))
                batch = min(max(chunk_size, est_needed), chunk_size * 8)
            else:
                batch = chunk_size
            batch = min(batch, max_attempts - attempts)
            if batch <= 0:
                break

            results = _run_batch(_make_args(batch), pool)
            attempts += batch
            for theta, d in results:
                if d <= epsilon and len(accepted) < n_accept:
                    accepted.append(theta)
                    dists.append(d)

            if verbose:
                rate = len(accepted) / max(attempts, 1)
                print(f"  accepted {len(accepted)}/{n_accept} "
                      f"(attempts {attempts}, rate {rate:.2%})")

    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    return ABCResult(samples=accepted, distances=dists,
                     n_attempts=attempts, epsilon=epsilon)
