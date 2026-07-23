"""
Posterior summaries and posterior-predictive viral load curves.

Only the 6 paper parameters are sampled (beta0, beta_inf, k, delta, p, d).
tau is fixed (best value from the 1-day grid search) and is passed through
explicitly so we can reconstruct ViralParams.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    # Works when core/ itself is on sys.path (bare-import convention used by
    # run_abc.py, run_ls.py, run_pl.py, run_morris.py and their sibling
    # pipeline modules, e.g. `from viral_model import ...`).
    from viral_model import ViralParams, FREE_PARAM_NAMES, viral_load_log10
    from data_loader import SubjectData
except ImportError:
    # Fallback when this module is imported as part of the `core` package
    # (e.g. `from core.plot_results import ...`) without core/ itself on
    # sys.path.
    from .viral_model import ViralParams, FREE_PARAM_NAMES, viral_load_log10
    from .data_loader import SubjectData


# Parameters drawn on a log axis (because their priors span many orders of
# magnitude). Used by both marginals and pairwise plots.
LOG_PARAMS = ("beta0", "beta_inf", "p")


# ---------------------------------------------------------------------------
# Posterior summary
# ---------------------------------------------------------------------------

def summarize_posterior(samples: list[dict[str, float]] | pd.DataFrame,
                        ci: float = 0.95,
                        tau: float | None = None) -> pd.DataFrame:
    """Median + 95% CI per estimated parameter. If `tau` is passed, append
    a row reporting the fixed tau used (constant — no spread)."""
    df = pd.DataFrame(samples) if not isinstance(samples, pd.DataFrame) else samples
    lo_q = (1 - ci) / 2
    hi_q = 1 - lo_q
    rows = []
    for name in FREE_PARAM_NAMES:
        v = df[name].to_numpy()
        rows.append({
            "param":   name,
            "median":  float(np.median(v)),
            "mean":    float(np.mean(v)),
            "low":     float(np.quantile(v, lo_q)),
            "high":    float(np.quantile(v, hi_q)),
        })
    if tau is not None:
        rows.append({
            "param": "tau", "median": float(tau), "mean": float(tau),
            "low": float(tau), "high": float(tau),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Posterior-predictive viral load curves
# ---------------------------------------------------------------------------

def posterior_predictive_curves(
    samples: list[dict[str, float]] | pd.DataFrame,
    t_grid: np.ndarray,
    tau: float,
    n_draws: int = 200,
    rng: np.random.Generator | None = None,
    use_scipy: bool = True,
) -> np.ndarray:
    """Returns (n_draws, len(t_grid)) array of log10 viral load curves."""
    df = pd.DataFrame(samples) if not isinstance(samples, pd.DataFrame) else samples
    rng = rng or np.random.default_rng(0)
    n_draws = min(n_draws, len(df))
    idx = rng.choice(len(df), size=n_draws, replace=False)
    curves = np.empty((n_draws, len(t_grid)))
    for j, i in enumerate(idx):
        theta = {k: df.iloc[i][k] for k in FREE_PARAM_NAMES}
        params = ViralParams(tau=tau, **theta)
        try:
            curves[j] = viral_load_log10(t_grid, params, use_scipy=use_scipy)
        except Exception:
            curves[j] = np.nan
    return curves


def _map_theta(samples: pd.DataFrame) -> dict[str, float]:
    """Maximum A Posteriori under a flat / uniform-tolerance model: the
    accepted sample with the smallest distance."""
    if "distance" not in samples.columns:
        # Fall back to the first sample if distances weren't recorded.
        row = samples.iloc[0]
    else:
        row = samples.loc[samples["distance"].idxmin()]
    return {k: float(row[k]) for k in FREE_PARAM_NAMES}


def plot_subject_fit(
    subject: SubjectData,
    samples: list[dict[str, float]] | pd.DataFrame,
    out_path: str | Path,
    tau: float,
    t_grid: np.ndarray | None = None,
    n_draws: int = 200,
    use_scipy: bool = True,
    title: str | None = None,
) -> None:
    """Plot data + posterior median + 95% predictive band + MAP curve."""
    df = pd.DataFrame(samples) if not isinstance(samples, pd.DataFrame) else samples
    if t_grid is None:
        t_grid = np.linspace(0.0, max(float(np.max(subject.t)) + 5.0, 60.0), 300)
    curves = posterior_predictive_curves(
        df, t_grid, tau=tau, n_draws=n_draws, use_scipy=use_scipy,
    )
    curves = curves[np.all(np.isfinite(curves), axis=1)]
    med = np.median(curves, axis=0)
    lo, hi = np.quantile(curves, [0.025, 0.975], axis=0)

    # MAP curve = lowest-distance accepted parameter set.
    map_theta = _map_theta(df)
    try:
        map_curve = viral_load_log10(
            t_grid, ViralParams(tau=tau, **map_theta), use_scipy=use_scipy,
        )
    except Exception:
        map_curve = None

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.fill_between(t_grid, lo, hi, alpha=0.25,
                    color="steelblue", label="95% predictive band")
    ax.plot(t_grid, med, lw=2, color="steelblue", label="posterior median")
    if map_curve is not None and np.all(np.isfinite(map_curve)):
        ax.plot(t_grid, map_curve, lw=2, color="crimson",
                ls="--", label="MAP curve")
    ax.plot(subject.t, subject.v_log10, "o", ms=6, label="observed",
            color="black", zorder=10)
    ax.set_xlabel("Days since infection")
    ax.set_ylabel(r"$\log_{10}$(vRNA copies / ml)")
    ax.set_title(title or f"Viral Load of Individual {subject.subject_id}")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Marginal histograms with prior overlay
# ---------------------------------------------------------------------------

def _prior_density(x: np.ndarray, kind: str, lo: float, hi: float,
                   log_axis: bool) -> np.ndarray:
    """Prior density on the axis the histogram is plotted on.

    - If `log_axis` is True, the histogram x-axis is log10(parameter), so the
      prior density on that axis is uniform on [log10 lo, log10 hi] for both
      'uniform' and 'loguniform' on the linear scale of the parameter.
      (Strictly: a log-uniform parameter is uniform on the log axis. A linear
      uniform parameter is not, but we plot uniform priors on linear axes.)
    - If `log_axis` is False, the prior on the linear x-axis is uniform on
      [lo, hi] for kind=='uniform', and log-uniform for kind=='loguniform'.
    """
    out = np.zeros_like(x, dtype=float)
    if log_axis:
        log_lo, log_hi = np.log10(lo), np.log10(hi)
        mask = (x >= log_lo) & (x <= log_hi)
        out[mask] = 1.0 / (log_hi - log_lo)
    else:
        if kind == "uniform":
            mask = (x >= lo) & (x <= hi)
            out[mask] = 1.0 / (hi - lo)
        else:  # loguniform on linear axis
            mask = (x > 0) & (x >= lo) & (x <= hi)
            out[mask] = 1.0 / (x[mask] * np.log(10) * (np.log10(hi) - np.log10(lo)))
    return out


def plot_marginals(samples: list[dict[str, float]] | pd.DataFrame,
                   out_path: str | Path,
                   subject_id: str = "",
                   priors: dict | None = None) -> None:
    """Posterior marginals (histograms) with the prior density overlaid.

    Pass `priors` from abc_pipeline.PRIORS; if omitted, the function tries to
    import it.
    """
    df = pd.DataFrame(samples) if not isinstance(samples, pd.DataFrame) else samples
    if priors is None:
        try:
            from abc_pipeline import PRIORS as priors
        except Exception:
            priors = None

    n = len(FREE_PARAM_NAMES)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.8 * rows))
    axes = axes.ravel()

    for i, name in enumerate(FREE_PARAM_NAMES):
        ax = axes[i]
        vals = df[name].to_numpy()
        log_axis = name in LOG_PARAMS
        plot_vals = np.log10(np.maximum(vals, 1e-30)) if log_axis else vals

        # Histogram (density=True so we can overlay the prior).
        ax.hist(plot_vals, bins=30, color="steelblue", edgecolor="white",
                density=True, alpha=0.7, label="posterior")

        # Prior overlay on the same axis.
        if priors is not None and name in priors:
            kind, lo, hi = priors[name]
            if log_axis:
                xs = np.linspace(np.log10(lo), np.log10(hi), 200)
            else:
                xs = np.linspace(lo, hi, 200)
            pr = _prior_density(xs, kind, lo, hi, log_axis)
            ax.plot(xs, pr, color="crimson", lw=2, ls="--", label="prior")

        med = float(np.median(plot_vals))
        ax.axvline(med, color="black", lw=1)

        ax.set_xlabel(f"log10({name})" if log_axis else name)
        ax.set_ylabel("density")
        if i == 0:
            ax.legend(loc="best", fontsize=8)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"Posterior marginals (vs. prior) — {subject_id}", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Pairwise posterior scatter plots (corner-style)
# ---------------------------------------------------------------------------

def plot_pairwise(samples: list[dict[str, float]] | pd.DataFrame,
                  out_path: str | Path,
                  subject_id: str = "",
                  max_points: int = 1000) -> None:
    """Corner-style pairwise scatter of the 6 posterior parameters.

    Lower triangle: scatter (with log10 axis where appropriate).
    Diagonal:        marginal histogram.
    Upper triangle:  Pearson correlation coefficient (on the plotting scale).
    """
    df = pd.DataFrame(samples) if not isinstance(samples, pd.DataFrame) else samples
    n = len(FREE_PARAM_NAMES)

    if len(df) > max_points:
        df = df.sample(max_points, random_state=0)

    # Build the (n_samples, n_params) matrix on the plotting scale.
    plot_mat = np.empty((len(df), n))
    labels = []
    for j, name in enumerate(FREE_PARAM_NAMES):
        v = df[name].to_numpy()
        if name in LOG_PARAMS:
            plot_mat[:, j] = np.log10(np.maximum(v, 1e-30))
            labels.append(f"log10({name})")
        else:
            plot_mat[:, j] = v
            labels.append(name)

    corr = np.corrcoef(plot_mat, rowvar=False)

    fig, axes = plt.subplots(n, n, figsize=(2.0 * n, 2.0 * n))
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if i == j:
                ax.hist(plot_mat[:, i], bins=25, color="steelblue",
                        edgecolor="white")
                ax.set_yticks([])
            elif j < i:
                ax.scatter(plot_mat[:, j], plot_mat[:, i],
                           s=6, alpha=0.4, color="steelblue",
                           edgecolors="none")
            else:  # upper triangle: correlation coefficient
                ax.axis("off")
                r = corr[i, j]
                color = "crimson" if abs(r) > 0.5 else "black"
                ax.text(0.5, 0.5, f"r = {r:+.2f}",
                        ha="center", va="center",
                        fontsize=12, color=color,
                        transform=ax.transAxes)

            if i == n - 1:
                ax.set_xlabel(labels[j], fontsize=9)
            else:
                ax.set_xticklabels([])
            if j == 0 and i != 0:
                ax.set_ylabel(labels[i], fontsize=9)
            else:
                ax.set_yticklabels([])

            ax.tick_params(axis="both", which="major", labelsize=7)

    fig.suptitle(f"Pairwise posterior — {subject_id}", y=1.00, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
