"""
abc_pipeline_constant_v2.py
============================
Rejection ABC for the constant-infectivity version of the Vaidya model:

    beta(t) = beta0  for all t

This drops beta_inf, k, and tau entirely, same as abc_pipeline_constant.py.

CHANGE FROM abc_pipeline_constant.py: d IS NOW FIXED, NOT SAMPLED.
d = 0.031 /day, the target-cell (uninfected CD4+ T cell) per-capita net
turnover rate. This value is adopted from Mohri et al. 2001 (J Exp Med
194:1277-1288), who measured a fractional CD4+ T cell replacement rate of
~0.031/day in untreated HIV-1-infected subjects via in vivo deuterated-glucose
labeling. It is also essentially identical to the Vaidya et al. 2018 paper's
own median fitted d (0.032/day, Table 1), so it is both literature-grounded
and consistent with this project's source model.

The 3 free parameters are now: beta0, delta, p (was 4: beta0, delta, p, d).

c, V0, T0 are fixed at the paper values (c=23, V0=1e-3, T0=1e4), mirroring
the paper's approach for the time-dependent model.

No tau grid search is needed — tau is irrelevant when beta is constant.

Mirrors the structure of abc_pipeline_constant.py so run_abc_constant_v3.py
can follow the same pattern.
"""
from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np

from viral_model import ViralParams, viral_load_log10
from data_loader import SubjectData


# ---------------------------------------------------------------------------
# Priors over the 3 free parameters (constant-beta model, d fixed)
# ---------------------------------------------------------------------------

PRIORS: dict[str, tuple[str, float, float]] = {
    "beta0": ("loguniform", 1e-8, 1e-4),
    "delta": ("uniform",    1e-2, 2.0),
    "p":     ("loguniform", 1e2,  1e6),
}

FREE_PARAM_NAMES = ("beta0", "delta", "p")

# Fixed at paper values / literature value.
# d = 0.031/day: Mohri et al. 2001 fractional CD4+ T cell replacement rate in
# HIV-1 infection; matches Vaidya et al. 2018 Table 1 median d = 0.032/day.
FIXED_PARAMS = {"c": 23.0, "V0": 1e-3, "T0": 1e4, "I0": 0.0, "d": 0.031}


def sample_prior(rng: np.random.Generator) -> dict[str, float]:
    """One draw from the joint prior over the 3 free parameters."""
    out: dict[str, float] = {}
    for name in FREE_PARAM_NAMES:
        kind, lo, hi = PRIORS[name]
        if kind == "uniform":
            out[name] = rng.uniform(lo, hi)
        elif kind == "loguniform":
            out[name] = float(10.0 ** rng.uniform(np.log10(lo), np.log10(hi)))
    return out


# ---------------------------------------------------------------------------
# Distance
# ---------------------------------------------------------------------------

def _make_params(theta: dict[str, float]) -> ViralParams:
    """Build a constant-beta ViralParams: beta_inf = beta0, k = 0, tau = 0.

    d is taken from FIXED_PARAMS, not from theta.
    """
    return ViralParams(
        beta0=theta["beta0"],
        beta_inf=theta["beta0"],   # constant beta: beta_inf = beta0
        k=0.0,
        tau=0.0,
        delta=theta["delta"],
        p=theta["p"],
        d=FIXED_PARAMS["d"],
        c=FIXED_PARAMS["c"],
        V0=FIXED_PARAMS["V0"],
        T0=FIXED_PARAMS["T0"],
        I0=FIXED_PARAMS["I0"],
    )


def distance_log10_l2(theta: dict[str, float], subject: SubjectData,
                      use_scipy: bool = True) -> float:
    """L2 distance between log10(VL) vectors for the constant-beta model."""
    params = _make_params(theta)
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
    worker_seed, subject, use_scipy = args
    rng = np.random.default_rng(worker_seed)
    theta = sample_prior(rng)
    d = distance_log10_l2(theta, subject, use_scipy=use_scipy)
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
) -> ABCResult:
    """Rejection ABC for the constant-beta model (d fixed)."""
    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 1) - 1)

    seed_seq = np.random.SeedSequence(seed)

    def _make_args(n: int) -> list:
        children = seed_seq.spawn(n)
        return [(int(c.generate_state(1)[0]), subject, use_scipy)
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
