"""
run_ls.py
=========
Least Squares fitting for ALL subjects under BOTH model versions,
reading from a single combined CSV file.

  1. CROSS-MODEL PERFORMANCE COMPARISON
     After fitting both models, AIC and BIC are compared per subject
     between the constant-beta and time-dependent-beta versions. A
     comparison summary is written (model_comparison.csv) plus a short
     human-readable text summary (model_comparison_summary.txt) that
     reports, for each subject and overall, which model is preferred.

  2. 3x3 SUBJECT GRID PLOTS
     In addition to one PNG per subject, the code produces grid figures
     of up to 9 subjects (3x3) per page. All panels in every grid share
     the SAME time axis and the SAME viral-load axis so subjects can be
     compared at a glance. One grid set is produced per model version.

Expected file format (tab- or comma-separated):
    PIN    time    LogVL
    ...

  PIN   — subject identifier
  time  — days post infection
  LogVL — log10 viral load (copies/ml)

Column names are matched case-insensitively. Separator is auto-detected.

Two model versions are run. By default c, V0, T0, I0 are FIXED at the paper
values (I0 is always fixed; use --free-all to also estimate c, V0, T0):

  Model 1 — time_dependent  : beta0, beta_inf, k, tau, delta, p, d free (7 params)
  Model 2 — constant_beta   : beta0, delta, p, d free (4 params;
                               beta_inf / k / tau inactive)

d is FREE by default in both models. Use --fix-d (shorthand for
--fix d 0.031) to fix d at the literature value from Mohri et al. 2001
(J Exp Med 194:1277-1288; matches Vaidya et al. 2018 Table 1 median
d = 0.032/day). Use --fix NAME VALUE to pin any other parameter.

Outputs (written to results/least_squares_both_models/):

  time_dependent/
    ls_fit_<PIN>.png            — one plot per subject
    ls_grid_01.png, ...         — 3x3 subject grids (shared scales)
    ls_results.csv              — all-subjects summary

  constant_beta/
    ls_fit_<PIN>.png            — one plot per subject
    ls_grid_01.png, ...         — 3x3 subject grids (shared scales)
    ls_results.csv              — all-subjects summary

  model_comparison.csv          — per-subject AIC/BIC for both models + winner
  model_comparison_summary.txt  — human-readable comparison summary

Metrics in the per-model CSV
----------------------------
  PIN, model, success, n_obs, n_free, dof,
  SSR, RMSE, R2, AIC, BIC, wall_time_s,
  <free_param_1>, <free_param_2>, ...

AIC  = n * ln(SSR/n) + 2*k
BIC  = n * ln(SSR/n) + k * ln(n)
R²   = 1 - SSR / SST   (SST = Σ(y_i - ȳ)²)

Lower AIC / BIC is better. ΔAIC = AIC_constant − AIC_time_dependent
(positive ΔAIC favours the time-dependent model).

Usage
-----
    python run_ls.py --data ../../data/example_data.csv
    python run_ls.py --data ../../data/example_data.csv --n-starts 10 --verbose
"""
from __future__ import annotations

# Must happen before numpy is imported (including transitively) so BLAS
# libraries pick up the 1-thread setting -- otherwise each worker *process*
# spawned by --n-workers below would also spawn multiple BLAS *threads* and
# oversubscribe the CPU.
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import csv
import math
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

# core/ holds viral_model.py, data_loader.py, etc., which this module and its
# sibling pipeline modules import bare (e.g. `from viral_model import ...`),
# so it must be on sys.path before those imports run.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "core"))

from data_loader import SubjectData
from ls_config import LSModelSpec
from ls_optimizer import fit_subject, fit_all_subjects, LSResult

# ── palette (grey-lavender) ──────────────────────────────────────────────────
PLUM   = "#3D3268"
PURPLE = "#5C5490"
LAV    = "#8278B4"
LIGHT  = "#A89EC4"
FILL   = "#D8D3EC"
BG     = "#EDE9F6"
INK    = "#2A2833"

# ── paths ────────────────────────────────────────────────────────────────────
HERE = Path(__file__).parent
# LS shares its priors/free-fixed config schema with profile likelihood
# (ls_config.LSModelSpec mirrors pl_config.ModelSpec), so it reads the same
# JSON files rather than duplicating them.
PL_DIR = HERE.parent / "profile_likelihood"

# Default: c, V0, T0 fixed at paper values (I0 always fixed).
PRIORS_TIME_DEP = PL_DIR / "pl_priors_time_dependent_cV0T0_fixed_v1.json"
PRIORS_CONSTANT = PL_DIR / "pl_priors_constant_beta.json"

# --free-all: every parameter free except I0.
PRIORS_TIME_DEP_FREE_ALL = PL_DIR / "pl_priors.json"
PRIORS_CONSTANT_FREE_ALL = PL_DIR / "pl_priors_constant_beta_free_all.json"

RESULTS_ROOT = HERE / "results" / "least_squares_both_models"

# d fixed at the literature/paper-consistent value for the constant-beta model.
# See Mohri et al. 2001 (J Exp Med 194:1277-1288): ~0.031/day fractional CD4+ T
# cell replacement rate in untreated HIV-1 infection; matches Vaidya et al. 2018
# Table 1 median d = 0.032/day.
D_FIXED = 0.031


def _rel(path: Path) -> str:
    """Path relative to the project dir for tidy logging; falls back to absolute."""
    try:
        return str(path.relative_to(HERE))
    except ValueError:
        return str(path)


# ── model definitions ────────────────────────────────────────────────────────
# "priors" / "priors_free_all" are resolved in main() based on --free-all.
MODEL_CONFIGS = [
    {
        "key":             "time_dependent",
        "label":           "Time-dependent β (Vaidya 2018)",
        "priors":          PRIORS_TIME_DEP,
        "priors_free_all": PRIORS_TIME_DEP_FREE_ALL,
        "overrides":       {"beta_mode": "time_dependent"},
    },
    {
        "key":             "constant_beta",
        "label":           "Constant β",
        "priors":          PRIORS_CONSTANT,
        "priors_free_all": PRIORS_CONSTANT_FREE_ALL,
        "overrides":       {"beta_mode": "constant"},
    },
]


# ── data loading ──────────────────────────────────────────────────────────────
def load_combined_csv(
    path: str | Path,
    pin_col: str = "PIN",
    time_col: str = "time",
    vl_col: str = "LogVL",
) -> list[SubjectData]:
    """Load a single combined CSV/TSV with columns PIN, time, LogVL.

    Column matching is case-insensitive. Separator is auto-detected (tab or comma).
    LogVL is assumed to already be on the log10 scale (all values < 20).

    Returns one SubjectData per unique PIN, sorted by PIN.
    """
    path = Path(path)

    # Auto-detect separator
    with open(path, "r", encoding="utf-8-sig") as fh:
        first_line = fh.readline()
    sep = "\t" if "\t" in first_line else ","

    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")

    # Case-insensitive column lookup
    col_map = {c.lower(): c for c in df.columns}

    def _find(name: str) -> str:
        if name in df.columns:
            return name
        if name.lower() in col_map:
            return col_map[name.lower()]
        raise KeyError(
            f"Column '{name}' not found in {path.name}. "
            f"Available columns: {list(df.columns)}"
        )

    pin_col  = _find(pin_col)
    time_col = _find(time_col)
    vl_col   = _find(vl_col)

    subjects: list[SubjectData] = []
    for pin, group in df.groupby(pin_col, sort=True):
        group = group.sort_values(time_col).dropna(subset=[time_col, vl_col])
        t       = group[time_col].to_numpy(dtype=float)
        v_log10 = group[vl_col].to_numpy(dtype=float)
        subjects.append(SubjectData(subject_id=str(pin), t=t, v_log10=v_log10))

    print(f"Loaded {len(subjects)} PIN(s) from {path.name}: "
          f"{[s.subject_id for s in subjects]}")
    return subjects


# ── metrics ───────────────────────────────────────────────────────────────────
def _extra_metrics(r: LSResult, v_obs: np.ndarray) -> dict:
    """Compute R², AIC, BIC from an LSResult."""
    n   = r.n_obs
    k   = r.n_free
    sst = float(np.sum((v_obs - v_obs.mean()) ** 2)) if n > 1 else np.nan

    r2  = (1.0 - r.ssr / sst) if (sst > 0 and np.isfinite(sst)) else np.nan
    aic = (n * math.log(r.ssr / n) + 2 * k)          if (r.ssr > 0 and n > 0) else np.nan
    bic = (n * math.log(r.ssr / n) + k * math.log(n)) if (r.ssr > 0 and n > 0) else np.nan

    return {"R2": r2, "AIC": aic, "BIC": bic}


# ── plotting helpers ──────────────────────────────────────────────────────────
def _global_axis_limits(subjects: list[SubjectData]) -> tuple[tuple, tuple]:
    """Return ((x_lo, x_hi), (y_lo, y_hi)) shared across all subjects.

    The time axis starts at 0; the viral-load axis is padded by 5% of its
    range on each side so markers are not clipped.
    """
    t_max = max((float(s.t.max()) for s in subjects if len(s.t)), default=1.0)
    v_all = np.concatenate([s.v_log10 for s in subjects if len(s.v_log10)])
    v_lo, v_hi = float(v_all.min()), float(v_all.max())
    pad = 0.05 * (v_hi - v_lo if v_hi > v_lo else 1.0)
    return (0.0, t_max * 1.05), (v_lo - pad, v_hi + pad)


def _draw_fit(ax, subject: SubjectData, r: LSResult, spec: LSModelSpec,
              t_hi: float, show_legend: bool = True, compact: bool = False) -> None:
    """Draw observed points + fitted curve onto a given axes."""
    from viral_model import viral_load_log10

    t_obs  = subject.t
    v_obs  = subject.v_log10
    t_fine = np.linspace(0.0, float(t_hi), 400)

    vp = spec.build_params(r.free_params)
    try:
        v_fit = viral_load_log10(t_fine, vp, use_scipy=True)
    except Exception:
        v_fit = None

    ax.scatter(t_obs, v_obs, color=PLUM, s=(22 if compact else 38), zorder=5,
               edgecolors=PLUM, linewidths=0.6, label="Observed")

    if v_fit is not None and np.any(np.isfinite(v_fit)):
        ax.plot(t_fine, v_fit, color=LAV, lw=(1.6 if compact else 2.2), zorder=4,
                label="Least Squares fit")

    ax.grid(True, color=BG, lw=0.8)
    for sp in ax.spines.values():
        sp.set_color(LIGHT)
    ax.tick_params(colors=INK, labelsize=(8 if compact else 9))
    if show_legend:
        ax.legend(frameon=False, fontsize=(7 if compact else 9), loc="upper right")


def _plot_subject(subject: SubjectData, r: LSResult, spec: LSModelSpec,
                  model_label: str, out_path: Path) -> None:
    """Save one PNG: observed data + LS fitted curve."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v_obs = subject.v_log10

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=130)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    _draw_fit(ax, subject, r, spec, t_hi=float(subject.t.max()) * 1.05)

    extra = _extra_metrics(r, v_obs)
    ax.annotate(
        f"RMSE = {r.rmse:.4f}   SSR = {r.ssr:.4f}   R² = {extra['R2']:.4f}",
        xy=(0.03, 0.05), xycoords="axes fraction",
        color=LAV, fontsize=8,
    )

    ax.set_xlabel("Time (days post infection)", color=INK, fontsize=11)
    ax.set_ylabel(r"$\log_{10}$ Viral Load (copies/ml)", color=INK, fontsize=11)
    ax.set_title(f"PIN {subject.subject_id}  |  {model_label}",
                 color=PLUM, fontsize=12, fontweight="bold")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    print(f"  Plot saved: {_rel(out_path)}")


def _plot_grid(subjects: list[SubjectData], results: list[LSResult],
               spec: LSModelSpec, model_label: str, plot_dir: Path,
               xlim: tuple, ylim: tuple) -> None:
    """Save 3x3 grids of subjects, all panels sharing xlim / ylim.

    Subjects are chunked into pages of 9. One file per page is written:
    ls_grid_01.png, ls_grid_02.png, ...
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res_map = {r.subject_id: r for r in results}
    # Keep subject order, only those with a fit result
    items = [(s, res_map[s.subject_id]) for s in subjects
             if s.subject_id in res_map]

    per_page = 9
    n_pages = math.ceil(len(items) / per_page) if items else 0

    for page in range(n_pages):
        chunk = items[page * per_page:(page + 1) * per_page]

        fig, axes = plt.subplots(3, 3, figsize=(13.5, 10.5), dpi=130,
                                 sharex=True, sharey=True)
        fig.patch.set_facecolor("white")
        axes_flat = axes.flatten()

        for ax in axes_flat:
            ax.set_facecolor("white")

        for idx, (ax, (subject, r)) in enumerate(zip(axes_flat, chunk)):
            # Legend only on the first panel (upper-right corner is empty for
            # a decaying viral-load curve); avoids a fragile figure-level legend.
            _draw_fit(ax, subject, r, spec, t_hi=xlim[1],
                      show_legend=(idx == 0), compact=True)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            extra = _extra_metrics(r, subject.v_log10)
            ax.set_title(f"PIN {subject.subject_id}",
                         color=PLUM, fontsize=10, fontweight="bold")
            ax.annotate(
                f"R²={extra['R2']:.3f}  BIC={extra['BIC']:.1f}",
                xy=(0.03, 0.04), xycoords="axes fraction",
                color=LAV, fontsize=7,
            )

        # Blank any unused panels
        for ax in axes_flat[len(chunk):]:
            ax.axis("off")

        # Shared axis labels
        fig.supxlabel("Time (days post infection)", color=INK, fontsize=12)
        fig.supylabel(r"$\log_{10}$ Viral Load (copies/ml)", color=INK, fontsize=12)
        page_tag = f" (page {page + 1}/{n_pages})" if n_pages > 1 else ""
        fig.suptitle(f"{model_label} — LS fits{page_tag}",
                     color=PLUM, fontsize=14, fontweight="bold")

        fig.tight_layout(rect=(0.02, 0.03, 1, 0.95))
        plot_dir.mkdir(parents=True, exist_ok=True)
        out_path = plot_dir / f"ls_grid_{page + 1:02d}.png"
        fig.savefig(out_path, facecolor="white")
        plt.close(fig)
        print(f"  Grid saved: {_rel(out_path)}")


# ── CSV writing ───────────────────────────────────────────────────────────────
def _save_csv(results: list[LSResult], subjects_map: dict,
              spec: LSModelSpec, model_key: str, out_path: Path) -> None:
    """Write one CSV with all metrics and free-parameter estimates."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_param_names = list(dict.fromkeys(
        name for r in results for name in r.free_params
    ))

    fieldnames = (
        ["PIN", "model", "success", "n_obs", "n_free", "dof",
         "SSR", "RMSE", "R2", "AIC", "BIC", "wall_time_s"]
        + all_param_names
    )

    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            subject = subjects_map.get(r.subject_id)
            v_obs   = subject.v_log10 if subject is not None else np.array([])
            extra   = _extra_metrics(r, v_obs)

            row = {
                "PIN":         r.subject_id,
                "model":       model_key,
                "success":     r.success,
                "n_obs":       r.n_obs,
                "n_free":      r.n_free,
                "dof":         r.dof,
                "SSR":         r.ssr,
                "RMSE":        r.rmse,
                "R2":          extra["R2"],
                "AIC":         extra["AIC"],
                "BIC":         extra["BIC"],
                "wall_time_s": r.wall_time_s,
            }
            row.update(r.free_params)
            writer.writerow(row)

    print(f"  CSV saved:  {_rel(out_path)}")


# ── cross-model comparison ────────────────────────────────────────────────────
def _build_comparison(model_metrics: dict, subjects: list[SubjectData]) -> list[dict]:
    """Build per-subject AIC/BIC comparison rows between the two models.

    model_metrics maps model_key -> {pin: {"AIC":.., "BIC":.., "R2":.., "SSR":..}}.
    ΔAIC = AIC_constant − AIC_time_dependent (positive favours time-dependent).
    """
    td   = model_metrics.get("time_dependent", {})
    cb   = model_metrics.get("constant_beta", {})
    rows = []

    for s in subjects:
        pin = s.subject_id
        m_td = td.get(pin, {})
        m_cb = cb.get(pin, {})

        aic_td = m_td.get("AIC", np.nan)
        aic_cb = m_cb.get("AIC", np.nan)
        bic_td = m_td.get("BIC", np.nan)
        bic_cb = m_cb.get("BIC", np.nan)

        d_aic = (aic_cb - aic_td) if np.isfinite(aic_cb) and np.isfinite(aic_td) else np.nan
        d_bic = (bic_cb - bic_td) if np.isfinite(bic_cb) and np.isfinite(bic_td) else np.nan

        pref_aic = (
            "time_dependent" if (np.isfinite(aic_td) and (not np.isfinite(aic_cb) or aic_td < aic_cb))
            else "constant_beta" if np.isfinite(aic_cb) else "n/a"
        )
        pref_bic = (
            "time_dependent" if (np.isfinite(bic_td) and (not np.isfinite(bic_cb) or bic_td < bic_cb))
            else "constant_beta" if np.isfinite(bic_cb) else "n/a"
        )

        rows.append({
            "PIN":                  pin,
            "n_obs":                s.t.size,
            "AIC_time_dependent":   aic_td,
            "AIC_constant_beta":    aic_cb,
            "dAIC_const_minus_td":  d_aic,
            "preferred_AIC":        pref_aic,
            "BIC_time_dependent":   bic_td,
            "BIC_constant_beta":    bic_cb,
            "dBIC_const_minus_td":  d_bic,
            "preferred_BIC":        pref_bic,
            "R2_time_dependent":    m_td.get("R2", np.nan),
            "R2_constant_beta":     m_cb.get("R2", np.nan),
        })

    return rows


def _plot_model_comparison(rows: list[dict], out_dir: Path) -> None:
    """Create AIC/BIC comparison plots between the two models.

    Generates:
    - model_comparison_aic_bic.png: Side-by-side AIC and BIC comparisons
    - model_comparison_deltas.png: Difference plots (ΔAIC, ΔBIC)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not rows:
        return

    # Extract data
    pins = [r["PIN"] for r in rows]
    aic_td = np.array([r["AIC_time_dependent"] for r in rows])
    aic_cb = np.array([r["AIC_constant_beta"] for r in rows])
    bic_td = np.array([r["BIC_time_dependent"] for r in rows])
    bic_cb = np.array([r["BIC_constant_beta"] for r in rows])
    daic = np.array([r["dAIC_const_minus_td"] for r in rows])
    dbic = np.array([r["dBIC_const_minus_td"] for r in rows])

    # Filter out NaNs
    valid = np.isfinite(aic_td) & np.isfinite(aic_cb) & np.isfinite(bic_td) & np.isfinite(bic_cb)
    pins_valid = [p for p, v in zip(pins, valid) if v]
    aic_td_valid = aic_td[valid]
    aic_cb_valid = aic_cb[valid]
    bic_td_valid = bic_td[valid]
    bic_cb_valid = bic_cb[valid]
    daic_valid = daic[valid]
    dbic_valid = dbic[valid]

    if len(pins_valid) == 0:
        return

    # ──────────────────────────────────────────────────────────────────────────
    # Plot 1: Side-by-side AIC and BIC comparisons
    # ──────────────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=130)
    fig.patch.set_facecolor("white")

    x = np.arange(len(pins_valid))
    width = 0.35

    # AIC subplot
    ax = axes[0]
    ax.set_facecolor("white")
    bars1 = ax.bar(x - width / 2, aic_td_valid, width, label="Time-dependent",
                   color=LAV, edgecolor=PLUM, linewidth=1.2)
    bars2 = ax.bar(x + width / 2, aic_cb_valid, width, label="Constant-β",
                   color=LIGHT, edgecolor=PLUM, linewidth=1.2)

    ax.set_xlabel("Subject", color=INK, fontsize=11, fontweight="bold")
    ax.set_ylabel("AIC", color=INK, fontsize=11, fontweight="bold")
    ax.set_title("Akaike Information Criterion (AIC)", color=PLUM, fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(pins_valid, rotation=45, ha="right", fontsize=9)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3, color=BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color(LIGHT)

    # BIC subplot
    ax = axes[1]
    ax.set_facecolor("white")
    bars1 = ax.bar(x - width / 2, bic_td_valid, width, label="Time-dependent",
                   color=LAV, edgecolor=PLUM, linewidth=1.2)
    bars2 = ax.bar(x + width / 2, bic_cb_valid, width, label="Constant-β",
                   color=LIGHT, edgecolor=PLUM, linewidth=1.2)

    ax.set_xlabel("Subject", color=INK, fontsize=11, fontweight="bold")
    ax.set_ylabel("BIC", color=INK, fontsize=11, fontweight="bold")
    ax.set_title("Bayesian Information Criterion (BIC)", color=PLUM, fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(pins_valid, rotation=45, ha="right", fontsize=9)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3, color=BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color(LIGHT)

    fig.suptitle("Model Comparison: Time-Dependent vs Constant-β Infectivity",
                 color=PLUM, fontsize=13, fontweight="bold", y=1.00)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "model_comparison_aic_bic.png"
    fig.savefig(plot_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"  AIC/BIC comparison plot saved: {_rel(plot_path)}")

    # ──────────────────────────────────────────────────────────────────────────
    # Plot 2: Difference plots (ΔAIC, ΔBIC)
    # ──────────────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=130)
    fig.patch.set_facecolor("white")

    # ΔAIC subplot
    ax = axes[0]
    ax.set_facecolor("white")
    colors = [LAV if d > 0 else LIGHT for d in daic_valid]  # Blue if TD favored, gray if CB favored
    bars = ax.bar(x, daic_valid, color=colors, edgecolor=PLUM, linewidth=1.2)
    ax.axhline(y=0, color=INK, linestyle="-", linewidth=1.0, alpha=0.5)

    ax.set_xlabel("Subject", color=INK, fontsize=11, fontweight="bold")
    ax.set_ylabel("ΔAIC", color=INK, fontsize=11, fontweight="bold")
    ax.set_title("ΔAIC = AIC(Constant-β) − AIC(Time-Dependent)\n(Positive → Time-Dependent Favored)",
                 color=PLUM, fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(pins_valid, rotation=45, ha="right", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3, color=BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color(LIGHT)

    # ΔBIC subplot
    ax = axes[1]
    ax.set_facecolor("white")
    colors = [LAV if d > 0 else LIGHT for d in dbic_valid]
    bars = ax.bar(x, dbic_valid, color=colors, edgecolor=PLUM, linewidth=1.2)
    ax.axhline(y=0, color=INK, linestyle="-", linewidth=1.0, alpha=0.5)

    ax.set_xlabel("Subject", color=INK, fontsize=11, fontweight="bold")
    ax.set_ylabel("ΔBIC", color=INK, fontsize=11, fontweight="bold")
    ax.set_title("ΔBIC = BIC(Constant-β) − BIC(Time-Dependent)\n(Positive → Time-Dependent Favored)",
                 color=PLUM, fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(pins_valid, rotation=45, ha="right", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3, color=BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color(LIGHT)

    fig.suptitle("Model Preference Differences",
                 color=PLUM, fontsize=13, fontweight="bold", y=1.00)
    fig.tight_layout()

    plot_path = out_dir / "model_comparison_deltas.png"
    fig.savefig(plot_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"  Model preference plot saved: {_rel(plot_path)}")


def _save_comparison(rows: list[dict], csv_path: Path, txt_path: Path) -> None:
    """Write the comparison CSV and a human-readable text summary."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Generate comparison plots
    _plot_model_comparison(rows, csv_path.parent)

    fieldnames = [
        "PIN", "n_obs",
        "AIC_time_dependent", "AIC_constant_beta", "dAIC_const_minus_td", "preferred_AIC",
        "BIC_time_dependent", "BIC_constant_beta", "dBIC_const_minus_td", "preferred_BIC",
        "R2_time_dependent", "R2_constant_beta",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"\n  Comparison CSV saved: {_rel(csv_path)}")

    # Aggregate winners
    aic_td = sum(1 for r in rows if r["preferred_AIC"] == "time_dependent")
    aic_cb = sum(1 for r in rows if r["preferred_AIC"] == "constant_beta")
    bic_td = sum(1 for r in rows if r["preferred_BIC"] == "time_dependent")
    bic_cb = sum(1 for r in rows if r["preferred_BIC"] == "constant_beta")
    n = len(rows)

    def _fmt(x):
        return f"{x:8.2f}" if isinstance(x, float) and np.isfinite(x) else f"{'n/a':>8}"

    lines = []
    lines.append("=" * 78)
    lines.append("MODEL COMPARISON SUMMARY — Constant β (d fixed) vs Time-dependent β")
    lines.append("=" * 78)
    lines.append("")
    lines.append("Lower AIC / BIC indicates the better model.")
    lines.append("ΔAIC = AIC_constant − AIC_time_dependent  (positive favours time-dependent).")
    lines.append("ΔBIC = BIC_constant − BIC_time_dependent  (positive favours time-dependent).")
    lines.append("")
    header = (f"{'PIN':>10} {'AIC_td':>8} {'AIC_cb':>8} {'dAIC':>8} {'win_AIC':>14} "
              f"{'BIC_td':>8} {'BIC_cb':>8} {'dBIC':>8} {'win_BIC':>14}")
    lines.append(header)
    lines.append("-" * len(header))
    for r in rows:
        lines.append(
            f"{str(r['PIN']):>10} {_fmt(r['AIC_time_dependent'])} {_fmt(r['AIC_constant_beta'])} "
            f"{_fmt(r['dAIC_const_minus_td'])} {r['preferred_AIC']:>14} "
            f"{_fmt(r['BIC_time_dependent'])} {_fmt(r['BIC_constant_beta'])} "
            f"{_fmt(r['dBIC_const_minus_td'])} {r['preferred_BIC']:>14}"
        )
    lines.append("-" * len(header))
    lines.append("")
    lines.append(f"Subjects compared: {n}")
    lines.append(f"AIC prefers time-dependent: {aic_td}/{n}   |   constant β: {aic_cb}/{n}")
    lines.append(f"BIC prefers time-dependent: {bic_td}/{n}   |   constant β: {bic_cb}/{n}")
    lines.append("")
    overall_aic = "time-dependent β" if aic_td > aic_cb else "constant β" if aic_cb > aic_td else "tie"
    overall_bic = "time-dependent β" if bic_td > bic_cb else "constant β" if bic_cb > bic_td else "tie"
    lines.append(f"Overall AIC preference: {overall_aic}")
    lines.append(f"Overall BIC preference: {overall_bic}")
    lines.append("=" * 78)

    text = "\n".join(lines)
    with open(txt_path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"  Comparison summary saved: {_rel(txt_path)}")
    print("\n" + text)


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LS fitting — both model versions, combined data file")
    p.add_argument("--data",      required=True,
                   help="Path to combined CSV/TSV with columns PIN, time, LogVL")
    p.add_argument("--priors-time-dep", default=None,
                   help="Override priors file for the time-dependent model")
    p.add_argument("--priors-constant", default=None,
                   help="Override priors file for the constant-beta model")
    p.add_argument("--free-all",  action="store_true",
                   help="Also estimate c, V0, T0 (fixed at paper values by "
                        "default) in both models. I0 is always fixed.")
    p.add_argument("--fix", nargs=2, action="append", default=None,
                   metavar=("NAME", "VALUE"),
                   help="Fix an additional parameter at a value, e.g. "
                        "--fix d 0.031. Repeatable.")
    p.add_argument("--fix-d",     action="store_true",
                   help="Shorthand for --fix d 0.031 (literature value from "
                        "Mohri et al. 2001) in both models. By default, d is "
                        "FREE and estimated from data.")
    p.add_argument("--pin-col",   default="PIN")
    p.add_argument("--time-col",  default="time")
    p.add_argument("--vl-col",    default="LogVL")
    p.add_argument("--method",    default="trf")
    p.add_argument("--n-starts",  type=int, default=10)
    p.add_argument("--seed",      type=int, default=42)
    p.add_argument("--out-dir",   default=str(RESULTS_ROOT))
    p.add_argument("--verbose",   action="store_true")
    p.add_argument("--n-workers", type=int, default=None,
                   help="Parallel worker processes, one subject fit per "
                        "worker. Default = CPU count - 1. Set to 1 for "
                        "serial execution (useful for debugging).")
    return p.parse_args()


# ── parallel fitting ─────────────────────────────────────────────────────────
def _fit_one_subject(args: tuple) -> tuple[str, LSResult | None, str | None]:
    """Worker: fit one subject. Must be at module scope to pickle cleanly
    across processes (required by the spawn start-method used on Windows).
    Returns (subject_id, result_or_None, error_traceback_or_None) so a single
    failed fit is reported and skipped instead of killing the whole pool."""
    subject, spec, method, n_starts, seed = args
    try:
        r = fit_subject(subject, spec, method=method, n_starts=n_starts,
                        seed=seed, verbose=False)
        return subject.subject_id, r, None
    except Exception:
        return subject.subject_id, None, traceback.format_exc()


def _fit_all_subjects_parallel(
    subjects: list[SubjectData], spec: LSModelSpec,
    method: str, n_starts: int, seed: int, n_workers: int,
) -> list[LSResult]:
    """Fit every subject independently, one per worker process."""
    tasks = [(s, spec, method, n_starts, seed) for s in subjects]
    results_map: dict[str, LSResult] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(_fit_one_subject, t): t[0].subject_id for t in tasks}
        for fut in as_completed(futures):
            sid, r, err = fut.result()
            if r is not None:
                results_map[sid] = r
                print(f"  ✓ {sid}")
            else:
                print(f"  ✗ {sid} FAILED:\n{err}")
    # Preserve the original subject order; drop any that failed.
    return [results_map[s.subject_id] for s in subjects if s.subject_id in results_map]


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()

    # --fix NAME VALUE (+ --fix-d shorthand) -> {name: value}, applied on top
    # of whichever priors file is loaded, for both models.
    fix_extra: dict[str, float] = {}
    if args.fix:
        for name, val in args.fix:
            if name == "I0":
                raise SystemExit("I0 is always fixed and cannot be freed or "
                                 "re-fixed via --fix.")
            fix_extra[name] = float(val)
    if args.fix_d:
        fix_extra.setdefault("d", D_FIXED)

    priors_override = {
        "time_dependent": args.priors_time_dep,
        "constant_beta":  args.priors_constant,
    }

    # Resolve the priors file + overrides for each model version.
    model_configs = []
    for cfg in MODEL_CONFIGS:
        cfg = dict(cfg)
        key = cfg["key"]
        if priors_override[key]:
            cfg["priors_path"] = Path(priors_override[key])
        elif args.free_all:
            cfg["priors_path"] = cfg["priors_free_all"]
        else:
            cfg["priors_path"] = cfg["priors"]
        overrides = dict(cfg["overrides"])
        if fix_extra:
            overrides["fix"] = fix_extra
        cfg["overrides"] = overrides
        model_configs.append(cfg)

    subjects = load_combined_csv(
        args.data,
        pin_col=args.pin_col,
        time_col=args.time_col,
        vl_col=args.vl_col,
    )
    subjects_map = {s.subject_id: s for s in subjects}
    out_root     = Path(args.out_dir)

    n_workers = args.n_workers
    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 1) - 1)

    # Shared axis limits for all grid plots (same time & VL scale everywhere).
    xlim, ylim = _global_axis_limits(subjects)

    d_status = f"d fixed at {fix_extra['d']} /day" if "d" in fix_extra else "d FREE (estimated)"
    free_all_status = "c/V0/T0 FREE (--free-all)" if args.free_all else "c/V0/T0 fixed at paper values"
    print(f"Method: {args.method}  |  starts: {args.n_starts}  "
          f"|  seed: {args.seed}  |  {d_status}  |  {free_all_status}  "
          f"|  n_workers: {n_workers}\n")

    # Collect AIC/BIC/R2 for both models to enable cross-model comparison.
    model_metrics: dict[str, dict] = {}

    for cfg in model_configs:
        key   = cfg["key"]
        label = cfg["label"]
        print(f"{'='*60}")
        print(f"  Model: {label}")
        print(f"{'='*60}")

        spec = LSModelSpec.from_json(
            cfg["priors_path"],
            overrides=cfg["overrides"] or None,
        )
        print(f"  Priors file : {cfg['priors_path']}")
        print(f"  Free params ({len(spec.free_names)}): {spec.free_names}")
        print(f"  Fixed params: {spec.fixed_values}\n")

        if n_workers > 1 and len(subjects) > 1:
            print(f"  Fitting {len(subjects)} subjects across {n_workers} "
                  f"worker processes...")
            results = _fit_all_subjects_parallel(
                subjects, spec,
                method=args.method, n_starts=args.n_starts,
                seed=args.seed, n_workers=n_workers,
            )
        else:
            results = fit_all_subjects(
                subjects, spec,
                method=args.method,
                n_starts=args.n_starts,
                seed=args.seed,
                verbose=args.verbose,
            )

        model_metrics[key] = {}
        for r in results:
            status = "✓" if r.success else "✗"
            extra  = _extra_metrics(r, subjects_map[r.subject_id].v_log10)
            model_metrics[key][r.subject_id] = {
                "AIC": extra["AIC"], "BIC": extra["BIC"],
                "R2":  extra["R2"],  "SSR": r.ssr,
            }
            print(f"\n{status} PIN {r.subject_id}")
            print(f"   SSR={r.ssr:.4g}  RMSE={r.rmse:.4f}  "
                  f"R²={extra['R2']:.4f}  AIC={extra['AIC']:.2f}  "
                  f"BIC={extra['BIC']:.2f}  DOF={r.dof}  "
                  f"time={r.wall_time_s:.1f}s")
            print("   Parameters:")
            for name, val in r.free_params.items():
                print(f"     {name:12s} = {val:.6g}")

        print()

        plot_dir = out_root / key
        for r in results:
            subject = subjects_map.get(r.subject_id)
            if subject is None:
                continue
            _plot_subject(
                subject=subject,
                r=r,
                spec=spec,
                model_label=label,
                out_path=plot_dir / f"ls_fit_{r.subject_id}.png",
            )

        # 3x3 grid pages with shared time & viral-load scales.
        _plot_grid(
            subjects=subjects,
            results=results,
            spec=spec,
            model_label=label,
            plot_dir=plot_dir,
            xlim=xlim,
            ylim=ylim,
        )

        _save_csv(
            results=results,
            subjects_map=subjects_map,
            spec=spec,
            model_key=key,
            out_path=plot_dir / "ls_results.csv",
        )

    # ── Cross-model performance comparison ───────────────────────────────────
    comparison_rows = _build_comparison(model_metrics, subjects)
    _save_comparison(
        rows=comparison_rows,
        csv_path=out_root / "model_comparison.csv",
        txt_path=out_root / "model_comparison_summary.txt",
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
