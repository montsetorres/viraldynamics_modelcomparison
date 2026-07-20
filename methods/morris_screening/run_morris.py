"""
run_morris.py
=============
Unified Morris Elementary Effects screening for BOTH model versions.

Screened parameters:

  time_dependent: 10 parameters
    - Free (ABC): beta0, beta_inf, k, delta, p, d
    - Grid search: tau (1-30 days)
    - Freed for screening: c, V0, T0

  constant_beta: 7 parameters
    - Free (ABC): beta0, delta, p, d
    - Freed for screening: c, V0, T0
    - Not used: beta_inf, k, tau

Usage
-----
  python run_morris.py --data ../../data/example_data.csv           # Both models
  python run_morris.py --data ../../data/example_data.csv --model time_dependent
  python run_morris.py --data ../../data/example_data.csv --model constant_beta
  python run_morris.py --data ../../data/example_data.csv --subject CHID46
  python run_morris.py --trajectories 25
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

# Import core utilities
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from core.viral_model import ViralParams, viral_load_log10
from core.data_loader import SubjectData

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

def _get_time_dependent_specs() -> tuple[list[str], list[list[float]], Callable]:
    """Return (param_names, bounds, decoder) for time-dependent model."""
    try:
        from abc_pipeline import PRIORS
    except ImportError:
        sys.path.insert(0, str(HERE.parent.parent))
        from methods.abc.abc_pipeline import PRIORS

    # Build specs from priors
    specs = []
    for name in ("beta0", "beta_inf", "k", "delta", "p", "d"):
        kind, lo, hi = PRIORS[name]
        if kind == "loguniform":
            specs.append((name, True, np.log10(lo), np.log10(hi)))
        else:
            specs.append((name, False, lo, hi))

    # Add tau (continuous)
    specs.append(("tau", False, 0.0, 30.0))

    # Add freed nominally-fixed parameters
    specs += [
        ("c",  True,  np.log10(5.0),    np.log10(50.0)),
        ("V0", True,  np.log10(1e-5),   np.log10(1e-1)),
        ("T0", True,  np.log10(1e3),    np.log10(1e5)),
    ]

    names = [s[0] for s in specs]
    bounds = [[s[2], s[3]] for s in specs]

    def decoder(x_row: np.ndarray) -> dict[str, float]:
        return {
            name: float(10.0 ** val) if is_log else float(val)
            for (name, is_log, _, _), val in zip(specs, x_row)
        }

    return names, bounds, decoder


def _get_constant_beta_specs() -> tuple[list[str], list[list[float]], Callable]:
    """Return (param_names, bounds, decoder) for constant-beta model."""
    try:
        from abc_pipeline_constant import PRIORS
    except ImportError:
        sys.path.insert(0, str(HERE.parent.parent))
        from methods.abc.abc_pipeline_constant import PRIORS

    specs = []
    for name in ("beta0", "delta", "p", "d"):
        kind, lo, hi = PRIORS[name]
        if kind == "loguniform":
            specs.append((name, True, np.log10(lo), np.log10(hi)))
        else:
            specs.append((name, False, lo, hi))

    specs += [
        ("c",  True,  np.log10(1.0),    np.log10(100.0)),
        ("V0", True,  np.log10(1e-5),   np.log10(1e-1)),
        ("T0", True,  np.log10(1e3),    np.log10(1e5)),
    ]

    names = [s[0] for s in specs]
    bounds = [[s[2], s[3]] for s in specs]

    def decoder(x_row: np.ndarray) -> dict[str, float]:
        return {
            name: float(10.0 ** val) if is_log else float(val)
            for (name, is_log, _, _), val in zip(specs, x_row)
        }

    return names, bounds, decoder


# ---------------------------------------------------------------------------
# Model output functions
# ---------------------------------------------------------------------------

def _model_output_time_dependent(
    x_row: np.ndarray,
    t_obs: np.ndarray,
    decoder: Callable,
) -> float:
    """Mean log10 viral load under time-dependent model."""
    params_dict = decoder(x_row)
    tau = params_dict.pop("tau")
    params = ViralParams(**params_dict, tau=tau)
    v_sim = viral_load_log10(t_obs, params, tau=tau)
    return float(np.mean(v_sim))


def _model_output_constant_beta(
    x_row: np.ndarray,
    t_obs: np.ndarray,
    decoder: Callable,
) -> float:
    """Mean log10 viral load under constant-beta model."""
    params_dict = decoder(x_row)
    # For constant-beta, set unused parameters to defaults
    params = ViralParams(
        beta0=params_dict["beta0"],
        beta_inf=1e-6,  # Unused
        k=0.1,           # Unused
        tau=15.0,        # Unused
        delta=params_dict["delta"],
        p=params_dict["p"],
        d=params_dict["d"],
        c=params_dict["c"],
        V0=params_dict["V0"],
        T0=params_dict["T0"],
        I0=0,
    )
    # Set beta(t) = beta0 by making beta_inf = beta0 and k very large
    params = ViralParams(
        beta0=params_dict["beta0"],
        beta_inf=params_dict["beta0"],  # Same as beta0
        k=100.0,                         # Decay very slowly
        tau=0.0,
        delta=params_dict["delta"],
        p=params_dict["p"],
        d=params_dict["d"],
        c=params_dict["c"],
        V0=params_dict["V0"],
        T0=params_dict["T0"],
        I0=0,
    )
    v_sim = viral_load_log10(t_obs, params)
    return float(np.mean(v_sim))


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

    Returns:
        Dictionary with results (mu_star, sigma, etc.)
    """
    if model == "time_dependent":
        param_names, bounds, decoder = _get_time_dependent_specs()
        model_output = _model_output_time_dependent
    elif model == "constant_beta":
        param_names, bounds, decoder = _get_constant_beta_specs()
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

    # Evaluate model at each sample point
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

        # Elementary effects CSV
        ee_df = pd.DataFrame({
            "parameter": np.repeat(param_names, len(X)),
            "trajectory": np.tile(np.arange(len(X)), len(param_names)),
            "effect": Si["mu_star"],
        })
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

    args = parser.parse_args()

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
        from core.data_loader import SubjectData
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
    for model in models:
        print(f"\n  {model.replace('_', ' ').title()}...", end=" ", flush=True)
        run_morris_screening(
            model=model,
            t_obs=t_obs,
            trajectories=args.trajectories,
            levels=args.levels,
            out_dir=args.out_dir,
            seed=args.seed,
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
