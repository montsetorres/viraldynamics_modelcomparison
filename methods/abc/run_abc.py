"""
run_abc_both_models_v5.py
=========================
Rejection ABC for ALL subjects from the Vaidya 2018 paper under BOTH
model versions in one shot.

Changes from v4
---------------
- Fit plots show BOTH the posterior median (LAV dashed) AND the MAP
  curve (PLUM solid), so within-subject uncertainty and the point
  estimate are visible together.
- AIC / BIC are explicitly computed from the MAP distance (minimum
  accepted distance = MAP under the ABC uniform-tolerance posterior).
  A helper `_map_distance` makes this unambiguous in the code.

Changes from v2
---------------
- Both models use IDENTICAL plot functions (same graph type, same
  grey-lavender palette, same x-axis range).
- Marginals:  density-normalised histograms + prior overlay + median
              line, 3-column grid for any number of parameters.
- X-axis for both models: np.linspace(0, max(t_max + 5, 60), 300) days,
  so panels are directly comparable.

Data source
-----------
Reads a single combined CSV with columns PIN, time, LogVL — the raw
Vaidya_ExperimentalData_v1.csv format.  Each unique PIN becomes one subject.

Models
------
  time_dependent  — beta(t) decays from beta0 to beta_inf after tau days
                    Free params: beta0, beta_inf, k, delta, p, d  (6)
                    tau is grid-searched in 1-day increments (not a free param)

  constant_beta   — beta(t) = beta0 for all t
                    Free params: beta0, delta, p, d  (4)

Fixed params (paper values, both models)
-----------------------------------------
  c   = 23 /day          — clearance rate of virus
  V0  = 1e-3 vRNA/ml    — initial viral load at infection
  T0  = 1e4 cells/ml    — initial target cell count
  I0  = 0 cells/ml      — initial infected cell count

Outputs  (results/vaidya_paper/abc_both_models_v5/)
----------------------------------------------------
  time_dependent/<PIN>/
      posterior_rejection.csv
      tau_grid_scan.csv
      summary_rejection.csv
      model_selection.csv
      fit_rejection.png
      marginals_rejection.png

  constant_beta/<PIN>/
      posterior_rejection.csv
      summary_rejection.csv
      model_selection.csv
      fit_rejection.png
      marginals_rejection.png

  model_comparison.csv          — per-subject AIC/BIC both models + winner
  model_comparison_summary.txt  — human-readable summary
  run_config.json               — full run parameters for reproducibility

Usage
-----
  python run_abc.py --data ../../data/example_data.csv
  python run_abc.py --data ../../data/example_data.csv --n-accept 2000 --max-attempts 500000
  python run_abc.py --data ../../data/example_data.csv --n-workers 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# core/ holds viral_model.py, data_loader.py, etc., which this module and its
# sibling pipeline modules import bare (e.g. `from viral_model import ...`),
# so it must be on sys.path before those imports run.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "core"))

from data_loader import SubjectData
from abc_pipeline import run_rejection_abc_tau_grid, PRIORS as TD_PRIORS
from abc_pipeline_constant import (
    run_rejection_abc as run_constant_abc,
    PRIORS as CB_PRIORS,
    FREE_PARAM_NAMES as CB_FREE_PARAMS,
    FIXED_PARAMS as CB_FIXED,
    _make_params as _cb_make_params,
)
from plot_results import summarize_posterior
from viral_model import ViralParams, viral_load_log10, FREE_PARAM_NAMES as TD_FREE_PARAMS
from model_selection import compute_aic_bic

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HERE = Path(__file__).parent
# Real sample file shipped with the repo (any CSV can be passed via --data).
DEFAULT_DATA_CSV = HERE.parent.parent / "data" / "example_data.csv"
DEFAULT_OUT_DIR  = HERE / "results" / "abc_both_models"

# ---------------------------------------------------------------------------
# Grey-lavender palette (project standard)
# ---------------------------------------------------------------------------
PLUM  = "#3D3268"
LAV   = "#8278B4"
LIGHT = "#A89EC4"
FILL  = "#D8D3EC"
BG    = "#EDE9F6"
INK   = "#2A2833"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Parameters that should be displayed on a log10 axis in marginal plots.
# c/V0/T0 are included so the axis is correct if they are freed via --free-all.
LOG_PARAMS_TD = {"beta0", "beta_inf", "p", "c", "V0", "T0"}
LOG_PARAMS_CB = {"beta0", "p", "c", "V0", "T0"}

# Parameters that can be freed on top of the default free set (I0 stays
# fixed no matter what).
FREEABLE_EXTRA = ("c", "V0", "T0")


# ---------------------------------------------------------------------------
# Load subjects from the combined Vaidya CSV
# ---------------------------------------------------------------------------

def load_vaidya_csv(
    path: Path,
    pin_col: str = "PIN",
    time_col: str = "time",
    vl_col: str = "LogVL",
) -> list[SubjectData]:
    """
    Read the combined Vaidya CSV (PIN, time, LogVL) and return one
    SubjectData per unique PIN.  LogVL is already on the log10 scale.
    """
    df = pd.read_csv(path)
    col_map = {c.lower(): c for c in df.columns}
    pin_col  = col_map.get(pin_col.lower(),  pin_col)
    time_col = col_map.get(time_col.lower(), time_col)
    vl_col   = col_map.get(vl_col.lower(),  vl_col)

    subjects = []
    for pin, grp in df.groupby(pin_col):
        grp = grp.sort_values(time_col).dropna(subset=[time_col, vl_col])
        subjects.append(SubjectData(
            subject_id=str(pin).strip(),
            t=grp[time_col].to_numpy(dtype=float),
            v_log10=grp[vl_col].to_numpy(dtype=float),
        ))
    return subjects


# ---------------------------------------------------------------------------
# Shared x-axis helper
# ---------------------------------------------------------------------------

def _t_grid(subject: SubjectData, n: int = 300) -> np.ndarray:
    """
    Common time grid used by BOTH models.
    Runs from 0 to max(t_max + 5, 60) days so plots always span at
    least 60 days and extend 5 days beyond the last observation.
    """
    t_end = max(float(np.max(subject.t)) + 5.0, 60.0)
    return np.linspace(0.0, t_end, n)


# ---------------------------------------------------------------------------
# Unified fit plot  (same for both models)
# ---------------------------------------------------------------------------

def _unified_plot_fit(
    subject: SubjectData,
    df: pd.DataFrame,
    param_names: tuple[str, ...],
    make_params_fn: Callable[[dict[str, float]], ViralParams],
    out_path: Path,
    title: str = "",
    n_draws: int = 300,
    rng_seed: int = 0,
) -> None:
    """
    95% predictive band + posterior median + MAP curve, grey-lavender palette.

    Works for both time-dependent and constant-beta models — the only
    difference is `param_names` and `make_params_fn`.
    """
    t_grid = _t_grid(subject)
    rng = np.random.default_rng(rng_seed)

    # --- build posterior-predictive curves ----------------------------------
    n_draws = min(n_draws, len(df))
    idx = rng.choice(len(df), size=n_draws, replace=False)
    curves = np.full((n_draws, len(t_grid)), np.nan)

    for j, i in enumerate(idx):
        theta = {name: df[name].iloc[i] for name in param_names}
        try:
            v = viral_load_log10(t_grid, make_params_fn(theta))
            if np.all(np.isfinite(v)):
                curves[j] = v
        except Exception:
            pass

    finite_mask = np.all(np.isfinite(curves), axis=1)
    curves = curves[finite_mask]

    # --- MAP = lowest-distance accepted sample ------------------------------
    map_curve = None
    if "distance" in df.columns and len(df) > 0:
        map_row = df.loc[df["distance"].idxmin()]
        map_theta = {name: float(map_row[name]) for name in param_names}
        try:
            mc = viral_load_log10(t_grid, make_params_fn(map_theta))
            if np.all(np.isfinite(mc)):
                map_curve = mc
        except Exception:
            pass

    # --- plot ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=130)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    if len(curves) > 0:
        med = np.median(curves, axis=0)
        lo, hi = np.quantile(curves, [0.025, 0.975], axis=0)
        ax.fill_between(t_grid, lo, hi, color=FILL, alpha=0.9,
                        label="95% predictive band")
        ax.plot(t_grid, med, color=LAV, lw=1.5, ls="--",
                label="Posterior median")

    if map_curve is not None:
        ax.plot(t_grid, map_curve, color=PLUM, lw=2.0,
                label="MAP curve")

    ax.scatter(subject.t, subject.v_log10, color=PLUM, zorder=5,
               s=40, edgecolors=PLUM, linewidths=0.5, label="Observed")

    ax.set_xlabel("Time (days)", color=INK, fontsize=11)
    ax.set_ylabel(r"$\log_{10}$ Viral Load", color=INK, fontsize=11)
    ax.set_title(title or subject.subject_id, color=PLUM,
                 fontsize=12, fontweight="bold")
    ax.grid(True, color=BG, lw=0.8)
    for sp in ax.spines.values():
        sp.set_color(LIGHT)
    ax.tick_params(colors=INK, labelsize=9)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Unified marginals plot  (same for both models)
# ---------------------------------------------------------------------------

def _prior_density(x: np.ndarray, kind: str, lo: float, hi: float,
                   log_axis: bool) -> np.ndarray:
    """Prior density on the axis the histogram is plotted on."""
    out = np.zeros_like(x, dtype=float)
    if log_axis:
        log_lo, log_hi = np.log10(lo), np.log10(hi)
        mask = (x >= log_lo) & (x <= log_hi)
        if log_hi > log_lo:
            out[mask] = 1.0 / (log_hi - log_lo)
    else:
        if kind == "uniform":
            mask = (x >= lo) & (x <= hi)
            if hi > lo:
                out[mask] = 1.0 / (hi - lo)
        else:  # loguniform on linear axis
            mask = (x > 0) & (x >= lo) & (x <= hi)
            denom = np.log(10) * (np.log10(hi) - np.log10(lo))
            if denom > 0:
                out[mask] = 1.0 / (x[mask] * denom)
    return out


def _unified_plot_marginals(
    df: pd.DataFrame,
    param_names: tuple[str, ...],
    log_params: set[str],
    priors: dict | None,
    out_path: Path,
    subject_id: str = "",
    model_label: str = "",
    n_cols: int = 3,
) -> None:
    """
    Density-normalised marginal histograms + prior overlay + median line.

    Layout: up to `n_cols` columns, as many rows as needed.
    Works for any number of parameters (TD has 6, CB has 4).
    """
    n = len(param_names)
    n_rows = int(np.ceil(n / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.5 * n_cols, 3.2 * n_rows), dpi=120)
    fig.patch.set_facecolor("white")

    # Ensure axes is always a flat array
    axes_flat = np.array(axes).ravel()

    for i, name in enumerate(param_names):
        ax = axes_flat[i]
        ax.set_facecolor("white")

        vals = df[name].to_numpy()
        log_axis = name in log_params
        plot_vals = np.log10(np.maximum(vals, 1e-30)) if log_axis else vals
        xlabel = f"log₁₀({name})" if log_axis else name

        # Histogram (density-normalised so prior density is on the same scale)
        ax.hist(plot_vals, bins=30, color=LAV, edgecolor=PLUM,
                linewidth=0.4, density=True, alpha=0.85, label="posterior")

        # Prior overlay
        if priors is not None and name in priors:
            kind, lo, hi = priors[name]
            xs = (np.linspace(np.log10(lo), np.log10(hi), 300)
                  if log_axis else np.linspace(lo, hi, 300))
            pr = _prior_density(xs, kind, lo, hi, log_axis)
            ax.plot(xs, pr, color=PLUM, lw=1.5, ls="--", label="prior")

        # Median line
        med = float(np.median(plot_vals))
        ax.axvline(med, color=PLUM, lw=1.2, ls="-", alpha=0.7, label="median")

        ax.set_xlabel(xlabel, color=INK, fontsize=9)
        ax.set_ylabel("density", color=INK, fontsize=9)
        ax.set_title(name, color=PLUM, fontsize=10, fontweight="bold")
        ax.grid(True, color=BG, lw=0.6)
        for sp in ax.spines.values():
            sp.set_color(LIGHT)
        ax.tick_params(colors=INK, labelsize=8)

        if i == 0:
            ax.legend(frameon=False, fontsize=8)

    # Hide unused axes
    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")

    suptitle = f"Posterior marginals — {subject_id}"
    if model_label:
        suptitle += f"  ({model_label})"
    fig.suptitle(suptitle, color=PLUM, fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# MAP distance helper
# ---------------------------------------------------------------------------

def _map_distance(df: pd.DataFrame) -> float:
    """Return the MAP distance: minimum accepted L2 distance in the posterior.

    Under the ABC uniform-tolerance posterior and a flat prior, the sample
    with the smallest distance is the MAP estimate.  AIC and BIC are both
    derived from this value (SSR = map_distance²), so it must be the true
    minimum — not the median or mean distance.
    """
    if "distance" not in df.columns or df.empty:
        return float("nan")
    return float(df["distance"].min())


# ---------------------------------------------------------------------------
# make_params helpers for time-dependent model
# ---------------------------------------------------------------------------

def _td_make_params_fn(
    tau: float, fixed_extra: dict[str, float] | None = None,
) -> Callable[[dict[str, float]], ViralParams]:
    """Return a make_params closure that fixes tau (and any extra fixed
    params, e.g. d) for the TD model."""
    fixed_extra = fixed_extra or {}
    def _fn(theta: dict[str, float]) -> ViralParams:
        return ViralParams(tau=tau, **fixed_extra, **theta)
    return _fn


# ---------------------------------------------------------------------------
# Constant-beta summary helper
# ---------------------------------------------------------------------------

def _cb_make_params_fn(
    fixed_extra: dict[str, float] | None = None,
) -> Callable[[dict[str, float]], ViralParams]:
    """Return a make_params closure that merges any extra fixed params
    (e.g. d) for the CB model."""
    fixed_extra = fixed_extra or {}
    def _fn(theta: dict[str, float]) -> ViralParams:
        return _cb_make_params({**fixed_extra, **theta})
    return _fn


def _summarize_cb(result, free_params: tuple[str, ...], ci: float = 0.95) -> pd.DataFrame:
    df = result.to_dataframe()
    lo_q = (1 - ci) / 2
    hi_q = 1 - lo_q
    rows = []
    for name in free_params:
        v = df[name].to_numpy()
        rows.append({
            "param":  name,
            "median": float(np.median(v)),
            "mean":   float(np.mean(v)),
            "low":    float(np.quantile(v, lo_q)),
            "high":   float(np.quantile(v, hi_q)),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",          default=str(DEFAULT_DATA_CSV), type=Path,
                   help="Combined Vaidya CSV (PIN, time, LogVL).")
    p.add_argument("--out-dir",       default=str(DEFAULT_OUT_DIR),  type=Path)
    p.add_argument("--n-accept",      type=int, default=1000)
    p.add_argument("--max-attempts",  type=int, default=200_000)
    p.add_argument("--tau-min",       type=int, default=0)
    p.add_argument("--tau-max",       type=int, default=30)
    p.add_argument("--tau-step",      type=int, default=1)
    p.add_argument("--seed",          type=int, default=0)
    p.add_argument("--n-workers",     type=int, default=None,
                   help="Parallel workers. Default = CPU count - 1.")
    p.add_argument("--skip-td",       action="store_true",
                   help="Skip time-dependent model.")
    p.add_argument("--skip-cb",       action="store_true",
                   help="Skip constant-beta model.")
    p.add_argument("--free-all",      action="store_true",
                   help="Also estimate c, V0, T0 (fixed at paper values by "
                        "default) in both models. I0 is always fixed.")
    p.add_argument("--fix", nargs=2, action="append", default=None,
                   metavar=("NAME", "VALUE"),
                   help="Fix an additional parameter at a value, e.g. "
                        "--fix d 0.031. Repeatable. Applies to both models "
                        "(ignored by a model if the name isn't one of its "
                        "parameters).")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    td_dir = args.out_dir / "time_dependent"
    cb_dir = args.out_dir / "constant_beta"
    td_dir.mkdir(parents=True, exist_ok=True)
    cb_dir.mkdir(parents=True, exist_ok=True)

    # ---- resolve free/fixed parameter sets ---------------------------------
    # Default: c, V0, T0, I0 fixed at paper values; I0 can never be freed.
    # --free-all adds c/V0/T0 to the estimated set for BOTH models.
    # --fix NAME VALUE pins an extra parameter (e.g. d) at a value, removing
    # it from the estimated set, on top of whatever --free-all resolved to.
    fixed_extra: dict[str, float] = {}
    if args.fix:
        for name, val in args.fix:
            if name == "I0":
                raise SystemExit("I0 is always fixed and cannot be freed or "
                                 "re-fixed via --fix.")
            fixed_extra[name] = float(val)

    free_extra = FREEABLE_EXTRA if args.free_all else ()
    td_free_names = tuple(n for n in (*TD_FREE_PARAMS, *free_extra)
                          if n not in fixed_extra)
    cb_free_names = tuple(n for n in (*CB_FREE_PARAMS, *free_extra)
                          if n not in fixed_extra)
    N_FREE_TD = len(td_free_names)
    N_FREE_CB = len(cb_free_names)

    print(f"Time-dependent free params ({N_FREE_TD}): {td_free_names}")
    print(f"Constant-beta free params  ({N_FREE_CB}): {cb_free_names}")
    if fixed_extra:
        print(f"Extra fixed params: {fixed_extra}")

    # ---- persist run config ------------------------------------------------
    with open(args.out_dir / "run_config.json", "w") as fh:
        json.dump({
            "data_csv":     str(args.data),
            "n_accept":     args.n_accept,
            "max_attempts": args.max_attempts,
            "tau_grid":     {"min": args.tau_min, "max": args.tau_max,
                             "step": args.tau_step},
            "seed":         args.seed,
            "fixed_params": CB_FIXED,
            "free_all":     args.free_all,
            "fixed_extra":  fixed_extra,
            "td_free_names": td_free_names,
            "cb_free_names": cb_free_names,
            "td_priors":    TD_PRIORS,
            "cb_priors":    CB_PRIORS,
        }, fh, indent=2, default=str)

    # ---- load all subjects -------------------------------------------------
    subjects = load_vaidya_csv(args.data)
    print(f"Loaded {len(subjects)} subjects from {args.data}")
    for s in subjects:
        print(f"  {s.subject_id}: {len(s)} time points")

    tau_grid = list(range(args.tau_min, args.tau_max + 1, args.tau_step))
    ms_rows: list[dict] = []

    # =========================================================================
    # Loop over subjects
    # =========================================================================
    for s in subjects:
        print(f"\n{'='*60}")
        print(f"Subject: {s.subject_id}  ({len(s)} obs)")
        print(f"{'='*60}")

        # ------------------------------------------------------------------ #
        # MODEL 1 — time-dependent beta                                       #
        # ------------------------------------------------------------------ #
        if not args.skip_td:
            print("\n--- Time-dependent model ---")
            sub_td = td_dir / s.subject_id
            sub_td.mkdir(parents=True, exist_ok=True)

            grid = run_rejection_abc_tau_grid(
                s,
                tau_grid=tau_grid,
                n_accept=args.n_accept,
                max_attempts=args.max_attempts,
                seed=args.seed,
                n_workers=args.n_workers,
                free_names=td_free_names,
                priors=TD_PRIORS,
                fixed_extra=fixed_extra,
            )

            res_td = grid.best_result
            df_td  = res_td.to_dataframe()
            df_td.to_csv(sub_td / "posterior_rejection.csv", index=False)

            pd.DataFrame({
                "tau":          list(grid.per_tau_min_distance.keys()),
                "min_distance": list(grid.per_tau_min_distance.values()),
                "n_accepted":   [grid.per_tau_n_accepted[t]
                                 for t in grid.per_tau_min_distance.keys()],
            }).to_csv(sub_td / "tau_grid_scan.csv", index=False)

            summary_td = summarize_posterior(df_td, tau=grid.best_tau)
            summary_td.to_csv(sub_td / "summary_rejection.csv", index=False)
            print(summary_td.to_string(index=False))

            map_dist_td = _map_distance(df_td)   # MAP = min accepted distance
            ms_td = compute_aic_bic(map_distance=map_dist_td,
                                    n_obs=len(s.t), n_params=N_FREE_TD)
            pd.DataFrame([{"subject": s.subject_id, "model": "time_dependent",
                           "best_tau": grid.best_tau, **ms_td}]).to_csv(
                sub_td / "model_selection.csv", index=False)

            print(f"  best_tau={grid.best_tau}  AIC={ms_td['AIC']:.2f}  "
                  f"BIC={ms_td['BIC']:.2f}  map_dist={map_dist_td:.4f}")

            # Unified fit plot — time-dependent model
            _unified_plot_fit(
                s, df_td,
                param_names=td_free_names,
                make_params_fn=_td_make_params_fn(grid.best_tau, fixed_extra),
                out_path=sub_td / "fit_rejection.png",
                title=f"{s.subject_id} — ABC (time-dependent β, τ={grid.best_tau:g} d)",
            )

            # Unified marginals — time-dependent model
            _unified_plot_marginals(
                df_td,
                param_names=td_free_names,
                log_params=LOG_PARAMS_TD,
                priors=TD_PRIORS,
                out_path=sub_td / "marginals_rejection.png",
                subject_id=s.subject_id,
                model_label="time-dependent β",
            )

            ms_rows.append({"subject": s.subject_id, "model": "time_dependent",
                            "n_free": N_FREE_TD, "best_tau": grid.best_tau,
                            **ms_td})

        # ------------------------------------------------------------------ #
        # MODEL 2 — constant beta                                             #
        # ------------------------------------------------------------------ #
        if not args.skip_cb:
            print("\n--- Constant-beta model ---")
            sub_cb = cb_dir / s.subject_id
            sub_cb.mkdir(parents=True, exist_ok=True)

            result_cb = run_constant_abc(
                s,
                n_accept=args.n_accept,
                max_attempts=args.max_attempts,
                seed=args.seed,
                n_workers=args.n_workers,
                verbose=True,
                free_names=cb_free_names,
                priors=CB_PRIORS,
                fixed_extra=fixed_extra,
            )

            df_cb = result_cb.to_dataframe()
            df_cb.to_csv(sub_cb / "posterior_rejection.csv", index=False)

            summary_cb = _summarize_cb(result_cb, cb_free_names)
            summary_cb.to_csv(sub_cb / "summary_rejection.csv", index=False)
            print(summary_cb.to_string(index=False))

            map_dist_cb = _map_distance(df_cb)   # MAP = min accepted distance
            ms_cb = compute_aic_bic(map_distance=map_dist_cb,
                                    n_obs=len(s.t), n_params=N_FREE_CB)
            pd.DataFrame([{"subject": s.subject_id, "model": "constant_beta",
                           **ms_cb}]).to_csv(
                sub_cb / "model_selection.csv", index=False)

            print(f"  AIC={ms_cb['AIC']:.2f}  BIC={ms_cb['BIC']:.2f}  "
                  f"map_dist={map_dist_cb:.4f}")

            # Unified fit plot — constant-beta model
            _unified_plot_fit(
                s, df_cb,
                param_names=cb_free_names,
                make_params_fn=_cb_make_params_fn(fixed_extra),
                out_path=sub_cb / "fit_rejection.png",
                title=f"{s.subject_id} — ABC (constant β)",
            )

            # Unified marginals — constant-beta model
            _unified_plot_marginals(
                df_cb,
                param_names=cb_free_names,
                log_params=LOG_PARAMS_CB,
                priors=CB_PRIORS,
                out_path=sub_cb / "marginals_rejection.png",
                subject_id=s.subject_id,
                model_label="constant β",
            )

            ms_rows.append({"subject": s.subject_id, "model": "constant_beta",
                            "n_free": N_FREE_CB, "best_tau": None, **ms_cb})

    # =========================================================================
    # Cross-model comparison
    # =========================================================================
    if ms_rows and not args.skip_td and not args.skip_cb:
        comp_df = pd.DataFrame(ms_rows)
        comp_df.to_csv(args.out_dir / "model_comparison.csv", index=False)

        td_rows = comp_df[comp_df.model == "time_dependent"].set_index("subject")
        cb_rows = comp_df[comp_df.model == "constant_beta"].set_index("subject")
        common  = td_rows.index.intersection(cb_rows.index)

        lines = ["Model comparison — Vaidya 2018 paper subjects",
                 "Fixed: c=23, V0=1e-3, T0=1e4, I0=0  (Vaidya et al. 2018)",
                 ""]

        td_wins = cb_wins = tie = 0
        for sid in common:
            aic_td, bic_td = td_rows.loc[sid, "AIC"], td_rows.loc[sid, "BIC"]
            aic_cb, bic_cb = cb_rows.loc[sid, "AIC"], cb_rows.loc[sid, "BIC"]
            d_aic = aic_td - aic_cb
            d_bic = bic_td - bic_cb
            winner = ("time_dep" if d_aic < 0 else "constant" if d_aic > 0 else "tie")
            if winner == "time_dep": td_wins += 1
            elif winner == "constant": cb_wins += 1
            else: tie += 1
            tau_val = td_rows.loc[sid, "best_tau"]
            tau_str = f"  best_tau={int(tau_val)} d" if pd.notna(tau_val) else ""
            lines += [
                f"Subject {sid}{tau_str}",
                f"  Time-dep:  AIC={aic_td:.2f}  BIC={bic_td:.2f}",
                f"  Constant:  AIC={aic_cb:.2f}  BIC={bic_cb:.2f}",
                f"  ΔAIC={d_aic:+.2f}  ΔBIC={d_bic:+.2f}  "
                f"Preferred (AIC): {winner}",
                "",
            ]

        lines += [
            "Overall (by AIC):",
            f"  time-dependent wins: {td_wins}/{len(common)}",
            f"  constant-beta wins:  {cb_wins}/{len(common)}",
            f"  ties:                {tie}/{len(common)}",
        ]
        txt = "\n".join(lines)
        (args.out_dir / "model_comparison_summary.txt").write_text(txt)
        print(f"\nModel comparison summary saved: "
              f"{args.out_dir / 'model_comparison_summary.txt'}")

    print(f"\nDone. Results written to {args.out_dir}")


if __name__ == "__main__":
    main()
