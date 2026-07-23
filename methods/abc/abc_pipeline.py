"""
ABC pipeline for the Vaidya 2018 viral dynamic model.  (v2 — bug-fixed)

Changes from abc_pipeline.py:
  - FIX 1 (correctness): seed generation in _draw_chunk used
    seed_seq.spawn(base_idx + n)[base_idx:], which (a) generated and
    discarded base_idx seeds on every call — O(attempts^2) wasted work —
    and (b) placed seeds at positions 2*base_idx..2*base_idx+n instead of
    base_idx..base_idx+n in the spawn sequence.  Fixed to seed_seq.spawn(n):
    SeedSequence maintains its own counter, so successive calls produce
    non-overlapping children automatically.
  - FIX 2 (parallelization): ProcessPoolExecutor was created inside
    _draw_chunk, meaning a new process pool was spawned and torn down on
    every batch.  On Windows (spawn start-method) this relaunches N worker
    processes per batch — far slower than keeping the pool alive for the
    duration of the ABC run.  Pool is now created once in run_rejection_abc
    and shared across all batches.
  - FIX 3 (correctness): sample_prior used tail-recursion to enforce the
    beta_inf < beta0 constraint (~23 % rejection rate).  Under adversarial
    seeds this can hit Python's default recursion limit (1000).  Replaced
    with an explicit retry loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np

from viral_model import ViralParams, FREE_PARAM_NAMES, viral_load_log10
from data_loader import SubjectData


# ---------------------------------------------------------------------------
# Priors over the 6 estimated parameters
# ---------------------------------------------------------------------------

PRIORS: dict[str, tuple[str, float, float]] = {
    "beta0":    ("loguniform", 1e-8,  1e-4),
    "beta_inf": ("loguniform", 1e-10, 1e-5),
    "k":        ("uniform",    1e-3,  0.5),
    "delta":    ("uniform",    1e-2,  2),
    "p":        ("loguniform", 1e2,   1e6),
    "d":        ("uniform",    1e-3,  0.2),
    # Nominally-fixed paper params (c, V0, T0). Not sampled unless a caller
    # explicitly frees them (e.g. run_abc.py --free-all). Bounds match the
    # least-squares / profile-likelihood priors so all methods agree.
    "c":        ("loguniform", 1.0,   1e2),
    "V0":       ("loguniform", 1e-5,  1e-1),
    "T0":       ("loguniform", 1e3,   1e5),
}


def sample_prior(
    rng: np.random.Generator,
    free_names: tuple[str, ...] = FREE_PARAM_NAMES,
    priors: dict[str, tuple[str, float, float]] | None = None,
    max_tries: int = 10_000,
) -> dict[str, float]:
    """One independent draw from the joint prior over ``free_names``.

    ``free_names``/``priors`` default to the standard 6 free params, but a
    caller may pass a different set (e.g. with c/V0/T0 added and/or d
    removed) to change which parameters are estimated.

    FIX 3: replaced tail-recursion with an explicit loop so the
    beta_inf < beta0 constraint can never overflow the call stack.
    """
    priors = priors if priors is not None else PRIORS
    for _ in range(max_tries):
        out: dict[str, float] = {}
        for name in free_names:
            kind, lo, hi = priors[name]
            if kind == "uniform":
                out[name] = rng.uniform(lo, hi)
            elif kind == "loguniform":
                out[name] = float(10.0 ** rng.uniform(np.log10(lo), np.log10(hi)))
            else:
                raise ValueError(f"Unknown prior kind: {kind!r}")
        # beta_inf < beta0 only applies when both are being sampled.
        if "beta_inf" in out and "beta0" in out and out["beta_inf"] >= out["beta0"]:
            continue
        return out
    raise RuntimeError(
        f"sample_prior: could not draw a valid sample satisfying "
        f"beta_inf < beta0 after {max_tries} attempts."
    )


def prior_log_density(
    theta: dict[str, float],
    free_names: tuple[str, ...] = FREE_PARAM_NAMES,
    priors: dict[str, tuple[str, float, float]] | None = None,
) -> float:
    """log p(theta) up to a constant."""
    priors = priors if priors is not None else PRIORS
    lp = 0.0
    for name in free_names:
        kind, lo, hi = priors[name]
        v = theta[name]
        if not (lo <= v <= hi):
            return -np.inf
        if kind == "loguniform":
            lp += -np.log(v)
    if "beta_inf" in theta and "beta0" in theta and theta["beta_inf"] >= theta["beta0"]:
        return -np.inf
    return lp


# ---------------------------------------------------------------------------
# Distance
# ---------------------------------------------------------------------------

def distance_log10_l2(theta: dict[str, float], subject: SubjectData,
                      tau: float, use_scipy: bool = True) -> float:
    """L2 (Euclidean) distance between log10(VL) vectors at fixed tau."""
    params = ViralParams(tau=tau, **theta)
    try:
        v_pred = viral_load_log10(subject.t, params, use_scipy=use_scipy)
    except Exception:
        return np.inf
    if not np.all(np.isfinite(v_pred)):
        return np.inf
    resid = v_pred - subject.v_log10
    return float(np.sqrt(np.sum(resid ** 2)))


# Backwards-compatible alias.
distance_log10_mse = distance_log10_l2


# ---------------------------------------------------------------------------
# Rejection ABC at fixed tau
# ---------------------------------------------------------------------------

@dataclass
class ABCResult:
    samples: list[dict[str, float]]
    distances: list[float]
    n_attempts: int
    epsilon: float
    tau: float

    def to_dataframe(self):
        import pandas as pd
        df = pd.DataFrame(self.samples)
        df["distance"] = self.distances
        df["tau"] = self.tau
        return df


# ---------------------------------------------------------------------------
# Module-level worker — must be at module scope to pickle cleanly across
# processes (required by the spawn start-method used on Windows).
# ---------------------------------------------------------------------------

def _draw_and_score(args):
    """Worker: reproducible seed -> one prior draw + distance.

    args = (worker_seed_int, subject, tau, use_scipy, free_names, priors, fixed_extra)

    ``free_names``/``priors``/``fixed_extra`` are passed explicitly (not read
    from module globals) because worker processes are spawned fresh on
    Windows and re-import this module, so any runtime overrides made by the
    parent process would otherwise be silently lost.
    """
    worker_seed, subject, tau, use_scipy, free_names, priors, fixed_extra = args
    rng = np.random.default_rng(worker_seed)
    theta = sample_prior(rng, free_names=free_names, priors=priors)
    theta_full = {**fixed_extra, **theta} if fixed_extra else theta
    d = distance_log10_l2(theta_full, subject, tau=tau, use_scipy=use_scipy)
    return theta, d


def run_rejection_abc(
    subject: SubjectData,
    tau: float,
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
    """Rejection ABC at a fixed tau, parallelized via a persistent process pool.

    Args:
        n_workers: number of parallel worker processes.  None -> cpu_count - 1.
            Set to 1 for serial execution (useful for debugging).
        chunk_size: base batch size when estimating how many draws to submit.
        free_names: parameters to sample from the prior (default: the 6
            standard free params). Pass a superset (e.g. + c/V0/T0) to widen
            the estimated set, or a subset to narrow it.
        priors: prior dict covering every name in ``free_names``. Defaults to
            the module-level ``PRIORS``.
        fixed_extra: extra parameters pinned at a fixed value (e.g.
            ``{"d": 0.031}``), on top of the always-fixed c/V0/T0/I0.

    FIX 2: the ProcessPoolExecutor is created once and kept alive for the
    entire ABC run, eliminating per-batch process-spawn overhead.

    FIX 1: seeds are generated by successive seed_seq.spawn(n) calls;
    SeedSequence advances its internal counter automatically, so each call
    yields a non-overlapping block of child seeds.
    """
    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 1) - 1)
    priors = priors if priors is not None else PRIORS
    fixed_extra = fixed_extra or {}

    # Master seed sequence — successive .spawn(n) calls produce non-overlapping
    # children automatically (FIX 1).
    seed_seq = np.random.SeedSequence(seed)

    def _make_args(n: int) -> list:
        """Draw n child seeds from the master sequence and build worker arg tuples."""
        children = seed_seq.spawn(n)          # FIX 1: just spawn(n), not spawn(base+n)[base:]
        return [
            (int(c.generate_state(1)[0]), subject, tau, use_scipy,
             free_names, priors, fixed_extra)
            for c in children
        ]

    def _run_batch(args: list, pool: ProcessPoolExecutor | None) -> list:
        if pool is None or n_workers == 1:
            return [_draw_and_score(a) for a in args]
        cs = max(1, len(args) // (n_workers * 4))
        return list(pool.map(_draw_and_score, args, chunksize=cs))

    # FIX 2: create the pool once here, reuse across pilot + all main batches.
    pool = ProcessPoolExecutor(max_workers=n_workers) if n_workers > 1 else None

    try:
        accepted: list[dict[str, float]] = []
        dists: list[float] = []
        attempts = 0

        # ---- pilot to estimate epsilon ----
        if epsilon is None:
            pilot_n = 500
            pilot_results = _run_batch(_make_args(pilot_n), pool)
            attempts += pilot_n
            finite = [d for (_, d) in pilot_results if np.isfinite(d)]
            if not finite:
                raise RuntimeError(
                    f"All {pilot_n} pilot simulations failed (all distances "
                    f"infinite). Check that the ODE is solvable for tau={tau}."
                )
            epsilon = float(np.quantile(finite, 0.02))
            if verbose:
                print(f"  [pilot tau={tau:g}] epsilon={epsilon:.4f} "
                      f"({len(finite)}/{pilot_n} finite, {n_workers} workers)")
            # Harvest any pilot acceptances.
            accepted = [t for (t, d) in pilot_results if d <= epsilon]
            dists    = [d for (_, d) in pilot_results if d <= epsilon]

        # ---- main loop ----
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
                print(f"  tau={tau:g} accepted {len(accepted)}/{n_accept} "
                      f"(attempts {attempts}, rate {rate:.2%})")

    finally:
        # FIX 2: shut down pool cleanly even if an exception is raised.
        if pool is not None:
            pool.shutdown(wait=True)

    return ABCResult(samples=accepted, distances=dists,
                     n_attempts=attempts, epsilon=epsilon, tau=tau)


# ---------------------------------------------------------------------------
# tau grid search (paper protocol)
# ---------------------------------------------------------------------------

@dataclass
class TauGridResult:
    best_tau: float
    best_result: ABCResult
    per_tau_min_distance: dict[float, float]
    per_tau_n_accepted: dict[float, int]


def run_rejection_abc_tau_grid(
    subject: SubjectData,
    tau_grid: Iterable[float],
    n_accept: int = 1000,
    max_attempts: int = 200_000,
    seed: int = 0,
    use_scipy: bool = True,
    verbose: bool = True,
    n_workers: int | None = None,
    free_names: tuple[str, ...] = FREE_PARAM_NAMES,
    priors: dict[str, tuple[str, float, float]] | None = None,
    fixed_extra: dict[str, float] | None = None,
) -> TauGridResult:
    """For each tau in `tau_grid`, run rejection ABC for ``free_names``,
    then return the posterior at the tau with the smallest minimum accepted
    distance.  Mirrors the Vaidya 2018 protocol.

    Note: each tau value gets its own independent process pool (created and
    torn down inside run_rejection_abc).  This keeps memory usage bounded and
    avoids pool-state leaking between tau values.
    """
    tau_grid = list(tau_grid)
    if not tau_grid:
        raise ValueError("tau_grid is empty")

    results: dict[float, ABCResult] = {}
    min_dists: dict[float, float] = {}
    n_acc: dict[float, int] = {}

    for i, tau in enumerate(tau_grid):
        if verbose:
            print(f"\n[tau-grid {i+1}/{len(tau_grid)}] tau={tau:g}")
        res = run_rejection_abc(
            subject, tau=tau, n_accept=n_accept, epsilon=None,
            max_attempts=max_attempts, seed=seed + int(tau * 1000),
            use_scipy=use_scipy, verbose=verbose,
            n_workers=n_workers,
            free_names=free_names, priors=priors, fixed_extra=fixed_extra,
        )
        results[tau] = res
        min_dists[tau] = float(min(res.distances)) if res.distances else float("inf")
        n_acc[tau] = len(res.samples)
        if verbose:
            print(f"  tau={tau:g}: min_dist={min_dists[tau]:.4f}, "
                  f"n_accepted={n_acc[tau]}")

    candidates = {t: d for t, d in min_dists.items() if n_acc[t] > 0}
    if not candidates:
        candidates = min_dists
    best_tau = min(candidates, key=candidates.get)
    if verbose:
        print(f"\n[tau-grid] best tau={best_tau:g} "
              f"(min_dist={min_dists[best_tau]:.4f})")

    return TauGridResult(
        best_tau=best_tau,
        best_result=results[best_tau],
        per_tau_min_distance=min_dists,
        per_tau_n_accepted=n_acc,
    )
