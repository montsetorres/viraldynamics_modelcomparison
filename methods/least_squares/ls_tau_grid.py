"""
ls_tau_grid.py
==============
Tau grid-search for Least Squares fitting, mirroring the Vaidya 2018 / ABC
protocol exactly:

  For each tau in {1, 2, ..., 30} (integer days):
    - Fix tau at that value
    - Run LS over all other free parameters
    - Record the best SSR

  The tau with the lowest SSR is the best-fit tau.

This makes the LS result directly comparable to the ABC pipeline, which
also grid-searches tau in 1-day increments and picks the best tau by
minimum accepted distance.

Inputs : LSModelSpec (ls_config), SubjectData (data_loader)
Outputs: TauGridLSResult dataclass with best tau, best parameters, and
         per-tau SSR table
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from data_loader import SubjectData
from ls_config import LSModelSpec
from ls_optimizer import fit_subject, LSResult


@dataclass
class TauGridLSResult:
    """Result of a tau grid-search for one subject."""
    subject_id: str
    best_tau: int
    best_ssr: float
    best_result: LSResult           # full LSResult at the best tau
    per_tau_ssr: dict[int, float]   # SSR at every tau tried
    per_tau_results: dict[int, LSResult] = field(default_factory=dict)


def run_tau_grid(
    subject: SubjectData,
    spec: LSModelSpec,
    tau_grid: list[int] | None = None,
    method: str = "trf",
    n_starts: int = 5,
    seed: int = 42,
    use_scipy_ode: bool = True,
    verbose: bool = False,
) -> TauGridLSResult:
    """Grid-search tau, re-optimising all other free parameters at each value.

    Args:
        subject:      SubjectData with .t and .v_log10.
        spec:         LSModelSpec. tau must be a recognised parameter; it will
                      be temporarily fixed at each grid value regardless of its
                      current role in the spec.
        tau_grid:     Integer tau values to try. Defaults to range(1, 31).
        method:       Optimiser passed to fit_subject ("trf" recommended).
        n_starts:     Random restarts per tau value.
        seed:         Base RNG seed; each tau gets seed + tau for independence.
        use_scipy_ode: Use LSODA integrator.
        verbose:      Print SSR at each tau.

    Returns:
        TauGridLSResult with best tau and full per-tau diagnostics.
    """
    if tau_grid is None:
        tau_grid = list(range(1, 31))

    per_tau_ssr: dict[int, float] = {}
    per_tau_results: dict[int, LSResult] = {}

    for tau in tau_grid:
        # Build a spec variant with tau fixed at this grid value.
        tau_spec = LSModelSpec.from_json.__func__ if False else _spec_with_tau(spec, float(tau))

        result = fit_subject(
            subject=subject,
            spec=tau_spec,
            method=method,
            n_starts=n_starts,
            seed=seed + tau,        # independent seed per tau, mirrors ABC
            use_scipy_ode=use_scipy_ode,
            verbose=False,
        )
        # Store tau in the result's free_params for reference
        result.free_params["tau"] = float(tau)

        per_tau_ssr[tau] = result.ssr
        per_tau_results[tau] = result

        if verbose:
            print(f"  tau={tau:2d}: SSR={result.ssr:.4g}  "
                  f"{'OK' if result.success else 'FAIL'}")

    best_tau = min(per_tau_ssr, key=per_tau_ssr.get)

    if verbose:
        print(f"\n  Best tau={best_tau}  (SSR={per_tau_ssr[best_tau]:.4g})")

    return TauGridLSResult(
        subject_id=subject.subject_id,
        best_tau=best_tau,
        best_ssr=per_tau_ssr[best_tau],
        best_result=per_tau_results[best_tau],
        per_tau_ssr=per_tau_ssr,
        per_tau_results=per_tau_results,
    )


def _spec_with_tau(spec: LSModelSpec, tau_value: float) -> LSModelSpec:
    """Return a copy of spec with tau forced fixed at tau_value.

    Creates a lightweight clone by re-using the same params dict with tau
    overridden, so the original spec is never mutated.
    """
    import copy
    new_spec = copy.deepcopy(spec)
    if "tau" in new_spec.params:
        new_spec.params["tau"].role = "fixed"
        new_spec.params["tau"].value = tau_value
    return new_spec


def run_tau_grid_all_subjects(
    subjects: list[SubjectData],
    spec: LSModelSpec,
    **kwargs,
) -> list[TauGridLSResult]:
    """Run tau grid-search for every subject."""
    results = []
    for s in subjects:
        if kwargs.get("verbose"):
            print(f"\n--- Tau grid: subject {s.subject_id} ---")
        results.append(run_tau_grid(s, spec, **kwargs))
    return results


def tau_grid_results_to_ls_results(grid_results: list[TauGridLSResult]) -> list[LSResult]:
    """Extract the best LSResult from each TauGridLSResult.

    Useful for passing directly to ls_plot.plot_all().
    """
    return [gr.best_result for gr in grid_results]


def print_tau_grid_summary(gr: TauGridLSResult) -> None:
    """Print a compact per-tau SSR table for one subject."""
    print(f"\nSubject: {gr.subject_id}  —  best tau={gr.best_tau}  "
          f"SSR={gr.best_ssr:.4g}")
    print(f"  {'tau':>4}  {'SSR':>12}  {'RMSE':>8}")
    for tau in sorted(gr.per_tau_ssr):
        r = gr.per_tau_results[tau]
        marker = " ◀" if tau == gr.best_tau else ""
        print(f"  {tau:>4}  {gr.per_tau_ssr[tau]:>12.4g}  "
              f"{r.rmse:>8.4f}{marker}")
