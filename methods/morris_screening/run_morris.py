"""
run_morris.py
=============
Unified Morris Elementary Effects screening for BOTH model versions.

Screened parameters. By default c, V0, T0, I0 are FIXED at the paper values
(I0 is always fixed; I0 is also never screened). Use --free-all to also
screen c, V0, T0, or --fix NAME VALUE to pin any other parameter (e.g. tau,
d) and drop it from the screen:

  time_dependent: 7 parameters by default
    - beta0, beta_inf, k, tau, delta, p, d
    - + c, V0, T0 with --free-all (10 total)

  constant_beta: 4 parameters by default
    - beta0, delta, p, d
    - + c, V0, T0 with --free-all (7 total)
    - Not used: beta_inf, k, tau

Usage
-----
  python run_morris.py --data ../../data/example_data.csv           # Both models
  python run_morris.py --data ../../data/example_data.csv --model time_dependent
  python run_morris.py --data ../../data/example_data.csv --model constant_beta
  python run_morris.py --data ../../data/example_data.csv --subject CHID46
  python run_morris.py --trajectories 25
  python run_morris.py --free-all                                   # also screen c, V0, T0
  python run_morris.py --fix d 0.031                                # pin d, drop from screen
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
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# core/ holds viral_model.py, data_loader.py, etc., which the sibling
# pipeline modules (abc_pipeline.py etc.) import bare (e.g.
# `from viral_model import ...`), so it must be on sys.path directly
# (not just the repo root) before those imports run.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "core"))
from viral_model import ViralParams, viral_load_log10
from data_loader import SubjectData

try:
    from SALib.sample.morris import sample as morris_sample
    from SALib.analyze.morris import analyze as morris_analyze
except ImportError as e:
    sys.exit(f"SALib not installed. Run: pip install SALib")

# ---------------------------------------------------------------------------
# Grey-lavender palette
# ---------------------------------------------------------------------------
PLUM   = "#3D3268"
LAV    = "#8278B4"
LIGHT  = "#A89EC4"
FILL   = "#D8D3EC"
BG     = "#EDE9F6"
INK    = "#2A2833"

HERE = Path(__file__).parent

# ---------------------------------------------------------------------------
# Model-specific parameter specs
# ---------------------------------------------------------------------------
# c/V0/T0 are fixed at the paper values by default (matching ABC/LS/PL) and
# are only added to the screen via --free-all. --fix NAME VALUE removes any
# parameter from the screen and pins it at the given value instead.
FREEABLE_EXTRA = ("c", "V0", "T0")


def _resolve_specs(
    base_names: tuple[str, ...],
    priors: dict[str, tuple[str, float, float]],
    tau_bounds: tuple[float, float] | None,
    free_extra: tuple[str, ...],
    fixed_extra: dict[str, float],
) -> tuple[list[str], list[list[float]], Callable]:
    """Build (param_names, bounds, decoder) for the parameters that remain
    free after applying ``free_extra`` (added) and ``fixed_extra`` (removed
    and pinned). The decoder always returns a full dict merging the sampled
    values with ``fixed_extra`` so callers never see missing keys."""
    screened = [n for n in (*base_names, *free_extra) if n not in fixed_extra]

    specs = []
    for name in screened:
        if name == "tau":
            lo, hi = tau_bounds
            specs.append((name, False, lo, hi))
        else:
            kind, lo, hi = priors[name]
            if kind == "loguniform":
                specs.append((name, True, np.log10(lo), np.log10(hi)))
            else:
                specs.append((name, False, lo, hi))

    names = [s[0] for s in specs]
    bounds = [[s[2], s[3]] for s in specs]

    def decoder(x_row: np.ndarray) -> dict[str, float]:
        out = dict(fixed_extra)
        for (name, is_log, _, _), val in zip(specs, x_row):
            out[name] = float(10.0 ** val) if is_log else float(val)
        return out

    return names, bounds, decoder


def _get_time_dependent_specs(
    free_extra: tuple[str, ...] = (),
    fixed_extra: dict[str, float] | None = None,
) -> tuple[list[str], list[list[float]], Callable]:
    """Return (param_names, bounds, decoder) for time-dependent model."""
    try:
        from abc_pipeline import PRIORS
    except ImportError:
        sys.path.insert(0, str(HERE.parent.parent))
        from methods.abc.abc_pipeline import PRIORS

    return _resolve_specs(
        base_names=("beta0", "beta_inf", "k", "tau", "delta", "p", "d"),
        priors=PRIORS, tau_bounds=(0.0, 30.0),
        free_extra=free_extra, fixed_extra=fixed_extra or {},
    )


def _get_constant_beta_specs(
    free_extra: tuple[str, ...] = (),
    fixed_extra: dict[str, float] | None = None,
) -> tuple[list[str], list[list[float]], Callable]:
    """Return (param_names, bounds, decoder) for constant-beta model."""
    try:
        from abc_pipeline_constant import PRIORS
    except ImportError:
        sys.path.insert(0, str(HERE.parent.parent))
        from methods.abc.abc_pipeline_constant import PRIORS

    return _resolve_specs(
        base_names=("beta0", "delta", "p", "d"),
        priors=PRIORS, tau_bounds=None,
        free_extra=free_extra, fixed_extra=fixed_extra or {},
    )


# ---------------------------------------------------------------------------
# Model output functions
# ---------------------------------------------------------------------------

def _model_output_time_dependent(
    x_row: np.ndarray,
    t_obs: np.ndarray,
    decoder: Callable,
) -> float:
    """Mean log10 viral load under time-dependent model.

    ``decoder`` returns a dict covering whatever is screened/fixed for this
    run; any parameter it omits (e.g. c/V0/T0/I0 when not freed or pinned)
    falls back to the ViralParams paper-value default.
    """
    params_dict = decoder(x_row)
    params = ViralParams(**params_dict)
    v_sim = viral_load_log10(t_obs, params)
    return float(np.mean(v_sim))


def _model_output_constant_beta(
    x_row: np.ndarray,
    t_obs: np.ndarray,
    decoder: Callable,
) -> float:
    """Mean log10 viral load under constant-beta model: beta(t) = beta0 for
    all t, i.e. beta_inf = beta0, k = 0, tau = 0 (these three are always
    inactive in this model, never screened/fixed)."""
    vals = decoder(x_row)
    defaults = ViralParams()
    params = ViralParams(
        beta0=vals["beta0"],
        beta_inf=vals["beta0"],
        k=0.0,
        tau=0.0,
        delta=vals["delta"],
        p=vals["p"],
        d=vals["d"],
        c=vals.get("c", defaults.c),
        V0=vals.get("V0", defaults.V0),
        T0=vals.get("T0", defaults.T0),
        I0=defaults.I0,
    )
    v_sim = viral_load_log10(t_obs, params)
    return float(np.mean(v_sim))


# ---------------------------------------------------------------------------
# Parallel model evaluation
# ---------------------------------------------------------------------------
# ``decoder`` above is a closure, which can't be pickled to a worker
# process. The worker instead re-derives it from (model, free_extra,
# fixed_extra) -- all plain, picklable data -- which is cheap (just
# rebuilding a handful of (name, bounds) tuples), not a real cost.

def _eval_one(args: tuple) -> float:
    """Worker: evaluate the model output for one Morris sample row. Must be
    at module scope to pickle cleanly across processes (required by the
    spawn start-method used on Windows)."""
    model, x_row, t_obs, free_extra, fixed_extra = args
    if model == "time_dependent":
        _, _, decoder = _get_time_dependent_specs(free_extra, fixed_extra)
        model_output = _model_output_time_dependent
    else:
        _, _, decoder = _get_constant_beta_specs(free_extra, fixed_extra)
        model_output = _model_output_constant_beta
    return model_output(x_row, t_obs, decoder)


# ---------------------------------------------------------------------------
# Morris screening engine
# ---------------------------------------------------------------------------

def run_morris_screening(
    model: str,
    t_obs: np.ndarray,
    trajectories: int = 10,
    levels: int = 4,
    out_dir: Path = None,
    seed: int = 42,
    free_extra: tuple[str, ...] = (),
    fixed_extra: dict[str, float] | None = None,
    n_workers: int = 1,
) -> dict:
    """
    Run Morris elementary effects screening.

    Args:
        model : 'time_dependent' or 'constant_beta'
        t_obs : Observation time points
        trajectories : Number of Morris trajectories
        levels : Grid resolution per trajectory
        out_dir : Output directory
        seed : Random seed
        free_extra : extra nominally-fixed params to screen too, e.g. ("c","V0","T0")
        fixed_extra : extra params to pin at a value and drop from the screen
        n_workers : parallel worker processes for model evaluation (1 = serial)

    Returns:
        Dictionary with results (mu_star, sigma, etc.)
    """
    if model == "time_dependent":
        param_names, bounds, decoder = _get_time_dependent_specs(free_extra, fixed_extra)
        model_output = _model_output_time_dependent
    elif model == "constant_beta":
        param_names, bounds, decoder = _get_constant_beta_specs(free_extra, fixed_extra)
        model_output = _model_output_constant_beta
    else:
        raise ValueError(f"Unknown model: {model}")

    # SALib problem dict
    problem = {
        "num_vars": len(param_names),
        "names": param_names,
        "bounds": bounds,
    }

    # Sample Morris trajectories
    rng = np.random.default_rng(seed)
    X = morris_sample(problem, N=trajectories, num_levels=levels, seed=rng)

    # Evaluate model at each sample point (independent, embarrassingly
    # parallel -- one process per row when n_workers > 1).
    if n_workers > 1 and len(X) > 1:
        tasks = [(model, x_row, t_obs, free_extra, fixed_extra or {}) for x_row in X]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            Y = np.array(list(ex.map(_eval_one, tasks)))
    else:
        Y = np.zeros(len(X))
        for i, x_row in enumerate(X):
            Y[i] = model_output(x_row, t_obs, decoder)

    # Analyze
    Si = morris_analyze(problem, X, Y, conf_level=0.95, print_to_console=False)

    results = {
        "mu_star": Si["mu_star"],
        "sigma": Si["sigma"],
        "param_names": param_names,
        "X": X,
        "Y": Y,
    }

    # Save outputs
    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Raw sample CSV: every Morris sample point (decoded parameter
        # values) and its model output, one row per sample.
        # (Previously this mixed per-parameter mu_star with a per-trajectory
        # index of different length, which raised a pandas length-mismatch
        # error; SALib's morris_analyze doesn't expose raw per-trajectory
        # elementary effects, only the aggregated mu_star/sigma below.)
        ee_df = pd.DataFrame([decoder(row) for row in X])
        ee_df.insert(0, "sample", np.arange(len(X)))
        ee_df["output_mean_log10_VL"] = Y
        ee_df.to_csv(out_dir / f"elementary_effects_{model}.csv", index=False)

        # Summary CSV
        summary_df = pd.DataFrame({
            "parameter": param_names,
            "mu_star": Si["mu_star"],
            "sigma": Si["sigma"],
        }).sort_values("mu_star", ascending=False)
        summary_df.to_csv(out_dir / f"morris_summary_{model}.csv", index=False)

        # Plot
        _plot_morris(param_names, Si["mu_star"], Si["sigma"], out_dir, model)

    return results


def _plot_morris(
    param_names: list[str],
    mu_star: np.ndarray,
    sigma: np.ndarray,
    out_dir: Path,
    model: str,
) -> None:
    """Create mu* vs sigma scatter plot."""
    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(mu_star, sigma, s=150, alpha=0.6, color=LAV, edgecolor=PLUM, linewidth=2)

    for i, name in enumerate(param_names):
        ax.annotate(name, (mu_star[i], sigma[i]), fontsize=9, ha="center", va="bottom")

    ax.set_xlabel("μ* (Mean Absolute Effect)", fontsize=12, fontweight="bold")
    ax.set_ylabel("σ (Std Dev of Effect)", fontsize=12, fontweight="bold")
    ax.set_title(f"Morris Screening: {model.replace('_', ' ').title()}", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, color=INK)
    ax.set_facecolor(BG)
    fig.patch.set_facecolor("white")

    plt.tight_layout()
    plt.savefig(out_dir / f"morris_plot_{model}.png", dpi=300, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Morris Elementary Effects screening for both model versions.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "-m", "--models",
        nargs="+",
        choices=["time_dependent", "constant_beta", "both"],
        default=["both"],
        help="Model(s) to screen (default: both)",
    )

    parser.add_argument(
        "-d", "--data",
        type=Path,
        default=None,
        help="Data CSV file (PIN, time, LogVL). If not provided, uses synthetic paper-default data.",
    )

    parser.add_argument(
        "-s", "--subject",
        type=str,
        default=None,
        help="Subject ID to screen (requires --data). If not provided, screens all subjects.",
    )

    parser.add_argument(
        "--tau",
        type=float,
        default=None,
        help="Transition time (days) for real data. Required when using --data with time-dependent model.",
    )

    parser.add_argument(
        "-t", "--trajectories",
        type=int,
        default=10,
        help="Number of Morris trajectories (default: 10)",
    )

    parser.add_argument(
        "-l", "--levels",
        type=int,
        default=4,
        help="Grid levels per trajectory (default: 4)",
    )

    parser.add_argument(
        "-o", "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: results/morris_screening)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )

    parser.add_argument(
        "--free-all",
        action="store_true",
        help="Also screen c, V0, T0 (fixed at paper values by default) in "
             "both models. I0 is never screened.",
    )

    parser.add_argument(
        "--fix", nargs=2, action="append", default=None,
        metavar=("NAME", "VALUE"),
        help="Pin an additional parameter at a value and drop it from the "
             "screen, e.g. --fix d 0.031. Repeatable.",
    )

    parser.add_argument(
        "--n-workers", type=int, default=None,
        help="Parallel worker processes, one Morris sample evaluation per "
             "worker. Default = CPU count - 1. Set to 1 for serial "
             "execution (useful for debugging).",
    )

    args = parser.parse_args()

    n_workers = args.n_workers
    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 1) - 1)

    fixed_extra: dict[str, float] = {}
    if args.fix:
        for name, val in args.fix:
            if name == "I0":
                raise SystemExit("I0 is never screened and cannot be freed "
                                 "or re-fixed via --fix.")
            fixed_extra[name] = float(val)
    free_extra = FREEABLE_EXTRA if args.free_all else ()

    # Expand 'both' to both model names
    if args.models == ["both"]:
        models = ["time_dependent", "constant_beta"]
    else:
        models = args.models

    # Set default output directory
    if args.out_dir is None:
        args.out_dir = Path.cwd() / "results" / "morris_screening"

    # Create output directory
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic or real data
    if args.data is None:
        # Synthetic: paper default parameters
        print("Using synthetic data (paper default parameters)...")
        t_obs = np.linspace(0, 100, 100)
    else:
        # Real data
        import pandas as pd

        if args.subject is None:
            print(f"Error: --subject required when using --data")
            sys.exit(1)

        df = pd.read_csv(args.data)
        col_map = {c.lower(): c for c in df.columns}
        subject_col = col_map.get("pin", "PIN")
        time_col = col_map.get("time", "time")
        vl_col = col_map.get("logvl", "LogVL")

        subj_data = df[df[subject_col].astype(str).str.strip() == str(args.subject).strip()]
        if len(subj_data) == 0:
            print(f"Error: Subject {args.subject} not found in data")
            sys.exit(1)

        t_obs = subj_data[time_col].to_numpy(dtype=float)
        print(f"Screening against subject {args.subject} data ({len(t_obs)} time points)")

    # Run screening for each model
    print(f"\nRunning Morris screening...")
    if fixed_extra:
        print(f"  Extra fixed params: {fixed_extra}")
    print(f"  c/V0/T0: {'FREE (--free-all)' if args.free_all else 'fixed at paper values'}")
    print(f"  n_workers: {n_workers}")
    for model in models:
        print(f"\n  {model.replace('_', ' ').title()}...", end=" ", flush=True)
        run_morris_screening(
            model=model,
            t_obs=t_obs,
            trajectories=args.trajectories,
            levels=args.levels,
            out_dir=args.out_dir,
            seed=args.seed,
            free_extra=free_extra,
            fixed_extra=fixed_extra,
            n_workers=n_workers,
        )
        print("✓")

    # Save config
    config = {
        "models": models,
        "trajectories": args.trajectories,
        "levels": args.levels,
        "seed": args.seed,
        "data": str(args.data) if args.data else "synthetic",
        "subject": args.subject,
        "tau": args.tau,
        "free_all": args.free_all,
        "fixed_extra": fixed_extra,
        "n_workers": n_workers,
        "output_dir": str(args.out_dir),
    }
    with open(args.out_dir / "run_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nResults saved to: {args.out_dir}")


if __name__ == "__main__":
    main()

# ========== MULTICORE SUPPORT ==========
# (Already implemented above via SALib + parallel model evaluations)
# The Morris sampling uses vectorized operations that benefit from NumPy's 
# built-in parallelization (if NumPy compiled with BLAS/LAPACK).
# For CPU-intensive parts, use numpy.vectorize or joblib for further speedup.
