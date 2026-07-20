"""
Morris (Elementary Effects) sensitivity screening for the Vaidya 2018 model.

Runs a Morris design over all 10 parameters — the 6 ABC free parameters,
tau, plus the nominally fixed parameters c, V0, and T0 — evaluates the ODE
model at each design point, and reports mu_star (mean absolute elementary
effect) and sigma (std). High mu_star = strong influence; high sigma relative
to mu_star = nonlinear or interactive behaviour.

Usage
-----
# Screen against synthetic data at the paper's default parameters:
    python morris_screening.py

# Screen against a real subject CSV:
    python morris_screening.py --data path/to/CHID46.csv --tau 11

# Adjust number of trajectories (more = better estimate, more ODE solves):
    python morris_screening.py --trajectories 20

# Save the elementary-effects table and plots to a directory:
    python morris_screening.py --out-dir ./results/morris

Requirements
------------
    pip install SALib numpy scipy matplotlib pandas
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Imports from this project
# ---------------------------------------------------------------------------
try:
    from viral_model import ViralParams, FREE_PARAM_NAMES, viral_load_log10
    from abc_pipeline import PRIORS
except ImportError as e:
    sys.exit(f"[morris_screening] Could not import project modules: {e}\n"
             "Run this script from the project root directory.")


# ---------------------------------------------------------------------------
# Parameter bounds for Morris (mapped to [0,1] internally by SALib)
# ---------------------------------------------------------------------------

# For log-uniform parameters we work in log10 space so the Morris grid is
# uniform in log10 — matching the prior geometry.
# Each entry: (morris_name, is_log, lo, hi)
#   morris_name — label used in SALib problem dict
#   is_log      — if True, the value passed to the ODE is 10**x
#   lo, hi      — bounds in the *sampled* space (log10 for log-uniform params)
_PARAM_SPECS: list[tuple[str, bool, float, float]] = []
for _name in FREE_PARAM_NAMES:
    _kind, _lo, _hi = PRIORS[_name]
    if _kind == "loguniform":
        _PARAM_SPECS.append((_name, True, np.log10(_lo), np.log10(_hi)))
    else:
        _PARAM_SPECS.append((_name, False, _lo, _hi))

# tau is treated as a continuous parameter here (the grid search is for ABC;
# for sensitivity we want to know how sensitive the output is to tau).
_TAU_LO, _TAU_HI = 0.0, 30.0
_PARAM_SPECS.append(("tau", False, _TAU_LO, _TAU_HI))

# Nominally fixed parameters — freed for screening only.
# Bounds are biologically motivated ranges from the HIV literature:
#   c  (virion clearance):   5–50 /day   (log-uniform; paper uses 23)
#   V0 (initial viral load): 1e-5–1e-1   (log-uniform; paper uses 1e-3)
#   T0 (initial target cells): 1e3–1e5   (log-uniform; paper uses 1e4)
_FIXED_SPECS: list[tuple[str, bool, float, float]] = [
    ("c",  True,  np.log10(5.0),  np.log10(50.0)),
    ("V0", True,  np.log10(1e-5), np.log10(1e-1)),
    ("T0", True,  np.log10(1e3),  np.log10(1e5)),
]
_PARAM_SPECS.extend(_FIXED_SPECS)

MORRIS_NAMES = [s[0] for s in _PARAM_SPECS]
MORRIS_BOUNDS = [[s[2], s[3]] for s in _PARAM_SPECS]


def _decode(x_row: np.ndarray) -> dict[str, float]:
    """Convert a SALib sample row back to model parameters."""
    theta: dict[str, float] = {}
    for (name, is_log, _lo, _hi), val in zip(_PARAM_SPECS, x_row):
        theta[name] = float(10.0 ** val) if is_log else float(val)
    return theta


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------

def _model_output(x_row: np.ndarray, t_obs: np.ndarray) -> float:
    """
    Single scalar output: mean log10 viral load across observation times.
    Using mean log10 VL gives a single number that captures the overall curve
    level while being sensitive to both early and late dynamics.

    Returns NaN on solver failure (SALib handles NaN gracefully — those rows
    are dropped when computing statistics).
    """
    theta = _decode(x_row)
    tau   = theta.pop("tau")
    # Enforce beta_inf < beta0 (if violated, clamp beta_inf silently).
    if "beta_inf" in theta and "beta0" in theta:
        if theta["beta_inf"] >= theta["beta0"]:
            theta["beta_inf"] = theta["beta0"] * 0.5
    try:
        # c, V0, T0 are in theta if freed; otherwise ViralParams uses its defaults.
        params = ViralParams(tau=tau, **theta)
        vl = viral_load_log10(t_obs, params, use_scipy=True)
        if not np.all(np.isfinite(vl)):
            return np.nan
        return float(np.mean(vl))
    except Exception:
        return np.nan


def evaluate_model(X: np.ndarray, t_obs: np.ndarray,
                   verbose: bool = True) -> np.ndarray:
    """Evaluate the model for all rows in X (shape N × k). Returns Y (shape N,)."""
    N = X.shape[0]
    Y = np.empty(N)
    for i, row in enumerate(X):
        Y[i] = _model_output(row, t_obs)
        if verbose and (i + 1) % max(1, N // 10) == 0:
            print(f"  evaluated {i+1}/{N} ({100*(i+1)/N:.0f}%)")
    n_nan = int(np.sum(~np.isfinite(Y)))
    if verbose and n_nan:
        print(f"  [warning] {n_nan}/{N} evaluations failed — "
              "replacing with penalty value so trajectories remain intact.")
    # SALib propagates NaN across entire trajectories, so replace failures
    # with a large penalty (far outside the range of valid outputs).
    finite = Y[np.isfinite(Y)]
    penalty = float(np.min(finite) - 10.0) if len(finite) > 0 else -100.0
    Y = np.where(np.isfinite(Y), Y, penalty)
    return Y


# ---------------------------------------------------------------------------
# Morris analysis
# ---------------------------------------------------------------------------

def run_morris(
    t_obs: np.ndarray,
    trajectories: int = 10,
    num_levels: int = 4,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Run Morris screening and return a dict with keys:
        names, mu, mu_star, sigma, mu_star_conf, X, Y
    """
    try:
        from SALib.sample.morris import sample as morris_sample
        from SALib.analyze.morris import analyze as morris_analyze
    except ImportError:
        sys.exit(
            "[morris_screening] SALib is required. Install with:\n"
            "    pip install SALib"
        )

    problem = {
        "num_vars": len(MORRIS_NAMES),
        "names": MORRIS_NAMES,
        "bounds": MORRIS_BOUNDS,
    }

    if verbose:
        print(f"Generating Morris sample: {trajectories} trajectories × "
              f"{len(MORRIS_NAMES)+1} steps = "
              f"{trajectories*(len(MORRIS_NAMES)+1)} model runs ...")

    X = morris_sample(problem, N=trajectories, num_levels=num_levels,
                      seed=seed)

    if verbose:
        print(f"Evaluating {len(X)} ODE solutions ...")
    Y = evaluate_model(X, t_obs, verbose=verbose)

    if verbose:
        print("Running Morris analysis ...")
    Si = morris_analyze(problem, X, Y, num_resamples=1000, conf_level=0.95,
                        print_to_console=False, num_levels=num_levels,
                        seed=seed)

    return {
        "names":        list(Si["names"]),
        "mu":           np.array(Si["mu"]),
        "mu_star":      np.array(Si["mu_star"]),
        "sigma":        np.array(Si["sigma"]),
        "mu_star_conf": np.array(Si["mu_star_conf"]),
        "X": X,
        "Y": Y,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_results(results: dict) -> None:
    names     = results["names"]
    mu_star   = results["mu_star"]
    sigma     = results["sigma"]
    conf      = results["mu_star_conf"]

    # Sort by mu_star descending.
    order = np.argsort(mu_star)[::-1]

    print("\n" + "="*62)
    print(f"{'Parameter':<12} {'mu_star':>10} {'±conf':>8} "
          f"{'sigma':>10}  {'interpretation'}")
    print("-"*62)
    for i in order:
        ratio = sigma[i] / mu_star[i] if mu_star[i] > 0 else 0.0
        if ratio > 1.0:
            interp = "nonlinear/interactive"
        elif ratio > 0.5:
            interp = "moderate nonlinearity"
        else:
            interp = "approximately linear"
        print(f"{names[i]:<12} {mu_star[i]:>10.4f} {conf[i]:>8.4f} "
              f"{sigma[i]:>10.4f}  {interp}")
    print("="*62)
    print("\nmu_star: overall influence (higher = more important)")
    print("sigma:   nonlinearity / interaction (high sigma/mu_star = complex)")


def save_results(results: dict, out_dir: str | Path) -> None:
    import pandas as pd
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- CSV table ---
    df = pd.DataFrame({
        "parameter":    results["names"],
        "mu":           results["mu"],
        "mu_star":      results["mu_star"],
        "sigma":        results["sigma"],
        "mu_star_conf": results["mu_star_conf"],
    }).sort_values("mu_star", ascending=False)
    csv_path = out_dir / "morris_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved table → {csv_path}")

    # --- mu_star bar chart ---
    fig, ax = plt.subplots(figsize=(8, 4))
    order = np.argsort(results["mu_star"])
    names_sorted    = [results["names"][i]     for i in order]
    mu_star_sorted  = [results["mu_star"][i]   for i in order]
    conf_sorted     = [results["mu_star_conf"][i] for i in order]
    y_pos = range(len(names_sorted))
    ax.barh(y_pos, mu_star_sorted, xerr=conf_sorted,
            color="steelblue", ecolor="black", capsize=4)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(names_sorted)
    ax.set_xlabel("μ* (mean absolute elementary effect)")
    ax.set_title("Morris screening — parameter importance")
    ax.axvline(0, color="black", linewidth=0.5)
    fig.tight_layout()
    bar_path = out_dir / "morris_mu_star.png"
    fig.savefig(bar_path, dpi=150)
    plt.close(fig)
    print(f"Saved bar chart → {bar_path}")

    # --- mu_star vs sigma scatter (Morris classification plot) ---
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(results["mu_star"], results["sigma"], color="mediumpurple", zorder=3)
    texts = []
    for name, ms, sg in zip(results["names"], results["mu_star"], results["sigma"]):
        texts.append(ax.text(ms, sg, name, fontsize=9))
    try:
        from adjustText import adjust_text
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="gray", lw=0.5))
    except ImportError:
        pass  # fallback: labels stay at point, no overlap correction
    # Reference lines: sigma/mu_star = 0.5 and 1.0
    xlim = ax.get_xlim()
    x_line = np.linspace(0, max(xlim[1], max(results["mu_star"]) * 1.1), 100)
    ax.plot(x_line, 0.5 * x_line, "k--", linewidth=0.8, label="σ/μ*=0.5")
    ax.plot(x_line, 1.0 * x_line, "k:",  linewidth=0.8, label="σ/μ*=1.0")
    ax.set_xlim(left=0, right=10)
    ax.set_ylim(bottom=0, top=10)
    ax.set_xlabel("μ* (importance)")
    ax.set_ylabel("σ (nonlinearity / interaction)")
    ax.set_title("Morris classification plot")
    ax.legend(fontsize=8)
    fig.tight_layout()
    scatter_path = out_dir / "morris_classification.png"
    fig.savefig(scatter_path, dpi=150)
    plt.close(fig)
    print(f"Saved classification plot → {scatter_path}")


# ---------------------------------------------------------------------------
# Default synthetic observation times (no real data)
# ---------------------------------------------------------------------------

def _default_t_obs() -> np.ndarray:
    """Observation times similar to the Vaidya paper: days 3–120."""
    return np.array([3, 7, 10, 14, 21, 28, 42, 56, 84, 112], dtype=float)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Morris screening for the Vaidya 2018 viral dynamic model.")
    parser.add_argument(
        "--data", default=None,
        help="Path to a subject CSV (time, viral_load). "
             "If omitted, uses synthetic observation times.")
    parser.add_argument(
        "--tau", type=float, default=11.0,
        help="Fixed tau (days) when --data is given. "
             "Ignored when screening tau as a free param (default behaviour).")
    parser.add_argument(
        "--trajectories", type=int, default=10,
        help="Number of Morris trajectories (default: 10). "
             "Increase for more stable estimates (20–50 recommended).")
    parser.add_argument(
        "--num-levels", type=int, default=4,
        help="Number of grid levels for Morris sampling (default: 4).")
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42).")
    parser.add_argument(
        "--out-dir", default=None,
        help="If provided, save CSV table and plots here.")
    args = parser.parse_args()

    # --- observation times ---
    if args.data:
        try:
            from data_loader import load_subject_csv
            subject = load_subject_csv(args.data)
            t_obs = subject.t
            print(f"Loaded {len(t_obs)} observations from {args.data}")
        except Exception as e:
            sys.exit(f"[morris_screening] Failed to load data: {e}")
    else:
        t_obs = _default_t_obs()
        print(f"Using synthetic observation times: {t_obs.tolist()}")

    # --- run ---
    results = run_morris(
        t_obs=t_obs,
        trajectories=args.trajectories,
        num_levels=args.num_levels,
        seed=args.seed,
        verbose=True,
    )

    print_results(results)

    if args.out_dir:
        save_results(results, args.out_dir)
    else:
        print("\nTip: use --out-dir ./results/morris to save plots and CSV.")


if __name__ == "__main__":
    main()
