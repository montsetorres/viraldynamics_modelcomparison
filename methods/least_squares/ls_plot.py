"""
ls_plot.py
==========
Plots Least Squares fitted curves against observed viral load data,
with optional overlay of the Profile Likelihood MLE curve for comparison.

The PL MLE is read from the mle.csv file produced by run_profile_likelihood.py
(one row per parameter, columns: parameter, mle, chi2_min).

Palette: grey-lavender, matching pl_plot.py and the project document template.

Usage (standalone)
------------------
    python ls_plot.py --ls-results results/ls_results.csv \\
                      --pl-dir results/profile_likelihood_v12 \\
                      --data-dir data/

Or call plot_subject() / plot_all() directly from another script.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

# Grey-lavender palette — identical to pl_plot.py
PLUM   = "#3D3268"
PURPLE = "#5C5490"
LAV    = "#8278B4"
LIGHT  = "#A89EC4"
FILL   = "#D8D3EC"
BG     = "#EDE9F6"
INK    = "#2A2833"

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
DATA_DIR = HERE / "data"


# ---- data helpers ---------------------------------------------------------

def _load_ls_results(csv_path: str | Path) -> dict[str, dict[str, float]]:
    """Return {subject_id: {param: value, 'ssr': ..., 'rmse': ...}} from ls_results.csv."""
    out: dict[str, dict[str, float]] = {}
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sid = row["subject_id"]
            out[sid] = {k: float(v) for k, v in row.items()
                        if k != "subject_id" and v not in ("", "True", "False")}
            out[sid]["success"] = row.get("success", "True") == "True"
    return out


def _load_pl_mle(pl_subject_dir: str | Path) -> dict[str, float] | None:
    """Read mle.csv from a profile-likelihood subject directory.

    Returns {param_name: mle_value} or None if the file doesn't exist.
    """
    path = Path(pl_subject_dir) / "mle.csv"
    if not path.exists():
        return None
    out: dict[str, float] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            out[row["parameter"]] = float(row["mle"])
    return out


def _simulate_curve(params_dict: dict[str, float],
                    t_fine: np.ndarray,
                    spec,
                    use_scipy: bool = True) -> np.ndarray | None:
    """Run the ODE and return log10 viral load on t_fine. Returns None on failure."""
    from viral_model import viral_load_log10, ViralParams
    # Build a ViralParams from the dict, falling back to defaults for missing keys.
    defaults = ViralParams().as_dict()
    allowed = set(defaults.keys())
    merged = {k: params_dict[k] for k in allowed if k in params_dict}
    try:
        vp = ViralParams(**merged)
        return viral_load_log10(t_fine, vp, use_scipy=use_scipy)
    except Exception:
        return None


# ---- plotting -------------------------------------------------------------

def plot_subject(
    subject,                        # SubjectData
    ls_params: dict[str, float],    # best-fit LS parameters (natural scale)
    spec,                           # LSModelSpec
    out_path: str | Path,
    pl_params: dict[str, float] | None = None,   # PL MLE parameters (optional)
    use_scipy: bool = True,
) -> str:
    """Plot observed data + LS fit curve, optionally overlaid with PL MLE curve.

    Args:
        subject:    SubjectData with .t and .v_log10.
        ls_params:  Best-fit parameter dict from ls_optimizer (natural scale).
        spec:       LSModelSpec (used to build ViralParams for simulation).
        out_path:   Where to save the PNG.
        pl_params:  PL MLE parameter dict (from mle.csv). If None, no overlay.
        use_scipy:  Use LSODA integrator.

    Returns:
        str path to the saved PNG.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_obs = subject.t
    v_obs = subject.v_log10
    t_fine = np.linspace(0.0, float(t_obs.max()) * 1.05, 300)

    # Simulate LS curve
    ls_vp = spec.build_params(ls_params)
    ls_vp_dict = ls_vp.__dict__ if hasattr(ls_vp, "__dict__") else vars(ls_vp)
    from viral_model import viral_load_log10
    try:
        v_ls = viral_load_log10(t_fine, ls_vp, use_scipy=use_scipy)
    except Exception:
        v_ls = None

    # Simulate PL-MLE curve
    v_pl = None
    if pl_params is not None:
        from viral_model import ViralParams, viral_load_log10 as _vll
        from dataclasses import asdict
        defaults = asdict(ViralParams())
        merged = {k: pl_params.get(k, defaults[k]) for k in defaults}
        try:
            vp_pl = ViralParams(**merged)
            v_pl = _vll(t_fine, vp_pl, use_scipy=use_scipy)
        except Exception:
            v_pl = None

    # ---- figure -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=130)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Observed data
    ax.scatter(t_obs, v_obs, color=PLUM, zorder=5, s=36,
               label="Observed", edgecolors=PLUM, linewidths=0.5)

    # LS fitted curve
    if v_ls is not None and np.any(np.isfinite(v_ls)):
        ax.plot(t_fine, v_ls, color=LAV, lw=2.2, zorder=4,
                label="Least Squares fit")

    # PL MLE curve
    if v_pl is not None and np.any(np.isfinite(v_pl)):
        ax.plot(t_fine, v_pl, color=PURPLE, lw=1.8, ls="--", zorder=3,
                label="Profile Likelihood MLE")

    # Compute and annotate RMSE
    if v_ls is not None:
        resid = np.interp(t_obs, t_fine, v_ls) - v_obs
        rmse = float(np.sqrt(np.mean(resid ** 2)))
        ax.annotate(f"LS RMSE = {rmse:.3f}", xy=(0.03, 0.05),
                    xycoords="axes fraction", color=LAV, fontsize=8)

    ax.set_xlabel("Time (days post infection)", color=INK, fontsize=11)
    ax.set_ylabel(r"$\log_{10}$ Viral Load (copies/ml)", color=INK, fontsize=11)
    ax.set_title(f"Viral load fit — {subject.subject_id}",
                 color=PLUM, fontsize=12, fontweight="bold")

    ax.grid(True, color=BG, lw=0.8)
    for sp in ax.spines.values():
        sp.set_color(LIGHT)
    ax.tick_params(colors=INK, labelsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return str(out_path)


def plot_comparison_table(
    results: list,          # list of LSResult
    pl_dir: str | Path | None,
    spec,
    out_path: str | Path,
) -> str:
    """Bar chart comparing LS vs PL-MLE parameter estimates across subjects.

    One panel per free parameter; each subject gets two bars (LS vs PL MLE).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    free_names = spec.free_names
    n_params = len(free_names)
    if n_params == 0:
        return ""

    # Collect PL MLE values per subject
    pl_data: dict[str, dict[str, float]] = {}
    if pl_dir is not None:
        pl_dir = Path(pl_dir)
        for r in results:
            sid = r.subject_id
            mle = _load_pl_mle(pl_dir / sid)
            if mle:
                pl_data[sid] = mle

    subjects = [r.subject_id for r in results]
    n_subj = len(subjects)
    ncols = min(3, n_params)
    nrows = int(np.ceil(n_params / ncols))

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.5 * ncols, 3.2 * nrows), dpi=120)
    fig.patch.set_facecolor("white")
    axes_flat = np.array(axes).flatten() if n_params > 1 else [axes]

    x = np.arange(n_subj)
    width = 0.35

    for idx, name in enumerate(free_names):
        ax = axes_flat[idx]
        ax.set_facecolor("white")

        ls_vals = [r.free_params.get(name, np.nan) for r in results]
        pl_vals = [pl_data.get(sid, {}).get(name, np.nan) for sid in subjects]

        # Use log scale for loguniform parameters
        is_log = spec.params[name].is_log if name in spec.params else False

        ax.bar(x - width / 2, ls_vals, width, label="Least Squares",
               color=LAV, edgecolor=PLUM, linewidth=0.6)
        if any(np.isfinite(v) for v in pl_vals):
            ax.bar(x + width / 2, pl_vals, width, label="PL MLE",
                   color=FILL, edgecolor=PURPLE, linewidth=0.6)

        if is_log:
            ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(subjects, rotation=20, ha="right", fontsize=8)
        ax.set_title(name, color=PLUM, fontsize=10, fontweight="bold")
        ax.grid(True, axis="y", color=BG, lw=0.8)
        for sp in ax.spines.values():
            sp.set_color(LIGHT)
        ax.tick_params(colors=INK, labelsize=8)
        if idx == 0:
            ax.legend(frameon=False, fontsize=8)

    # Hide unused panels
    for idx in range(n_params, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle("LS vs PL-MLE parameter comparison",
                 color=PLUM, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_all(
    subjects,           # list[SubjectData]
    results,            # list[LSResult]
    spec,
    out_dir: str | Path,
    pl_dir: str | Path | None = None,
    use_scipy: bool = True,
) -> list[str]:
    """Plot a fit curve per subject + one parameter comparison chart.

    Args:
        subjects:   SubjectData list (from data_loader).
        results:    LSResult list (from ls_optimizer.fit_all_subjects).
        spec:       LSModelSpec.
        out_dir:    Directory to write PNGs into.
        pl_dir:     Root directory of a PL run (e.g. results/profile_likelihood_v12).
                    If provided, PL MLE curves and bars are overlaid.
        use_scipy:  Use LSODA integrator.

    Returns:
        List of paths to the saved PNG files.
    """
    out_dir = Path(out_dir)
    subject_map = {s.subject_id: s for s in subjects}
    saved: list[str] = []

    for r in results:
        subject = subject_map.get(r.subject_id)
        if subject is None:
            continue

        # Load PL MLE for this subject if available
        pl_params = None
        if pl_dir is not None:
            pl_params = _load_pl_mle(Path(pl_dir) / r.subject_id)

        path = plot_subject(
            subject=subject,
            ls_params=r.free_params,
            spec=spec,
            out_path=out_dir / f"ls_fit_{r.subject_id}.png",
            pl_params=pl_params,
            use_scipy=use_scipy,
        )
        saved.append(path)
        print(f"  Saved: {path}")

    # Parameter comparison chart (only if more than one subject or PL data exists)
    comp_path = plot_comparison_table(
        results=results,
        pl_dir=pl_dir,
        spec=spec,
        out_path=out_dir / "ls_vs_pl_params.png",
    )
    if comp_path:
        saved.append(comp_path)
        print(f"  Saved: {comp_path}")

    return saved


# ---- CLI ------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot LS fits with optional PL MLE overlay")
    p.add_argument("--ls-results", default=str(RESULTS_DIR / "ls_results.csv"),
                   help="Path to ls_results.csv")
    p.add_argument("--pl-dir", default=None,
                   help="Root dir of a PL run (e.g. results/profile_likelihood_v12). "
                        "Enables PL MLE overlay.")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--config", default=str(HERE / "pl_priors.json"))
    p.add_argument("--out-dir", default=str(RESULTS_DIR / "ls_plots"))
    return p.parse_args()


def main() -> None:
    args = parse_args()

    from data_loader import load_directory
    from ls_config import LSModelSpec
    from ls_optimizer import LSResult

    spec = LSModelSpec.from_json(args.config)
    subjects = load_directory(args.data_dir)
    ls_all = _load_ls_results(args.ls_results)

    # Reconstruct minimal LSResult objects for plotting
    results = []
    for s in subjects:
        if s.subject_id not in ls_all:
            print(f"  Warning: {s.subject_id} not in ls_results.csv — skipping")
            continue
        row = ls_all[s.subject_id]
        free_params = {k: v for k, v in row.items()
                       if k in spec.free_names}
        r = LSResult(
            subject_id=s.subject_id,
            success=row.get("success", True),
            free_params=free_params,
            ssr=row.get("ssr", np.nan),
            n_obs=len(s.t),
            n_free=len(spec.free_names),
            dof=max(len(s.t) - len(spec.free_names), 1),
            rmse=row.get("rmse", np.nan),
        )
        results.append(r)

    saved = plot_all(
        subjects=subjects,
        results=results,
        spec=spec,
        out_dir=args.out_dir,
        pl_dir=args.pl_dir,
    )
    print(f"\nDone. {len(saved)} plot(s) saved to {args.out_dir}")


if __name__ == "__main__":
    main()
