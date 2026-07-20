"""
morris_screening_constant.py
=============================
Morris (Elementary Effects) sensitivity screening for the constant-beta
version of the Vaidya model (beta(t) = beta0 for all t).

Screened parameters (7 total, mirroring the PL setup):
    beta0, delta, p, d          — biological free parameters
    c, V0, T0                   — nominally fixed, freed for screening

beta_inf, k, and tau are dropped entirely (irrelevant for constant beta).

Usage
-----
    python morris_screening_constant.py

    python morris_screening_constant.py --data data/ID10066.csv

    python morris_screening_constant.py --trajectories 20 \\
        --out-dir results/constant_beta/morris
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    from viral_model import ViralParams, viral_load_log10
    from abc_pipeline_constant import PRIORS as ABC_PRIORS
except ImportError as e:
    sys.exit(f"[morris_screening_constant] Could not import project modules: {e}\n"
             "Run from the project root directory.")

# Grey-lavender palette
PLUM   = "#3D3268"
LAV    = "#8278B4"
LIGHT  = "#A89EC4"
FILL   = "#D8D3EC"
BG     = "#EDE9F6"
INK    = "#2A2833"

# ---------------------------------------------------------------------------
# Parameter specs for Morris
# Each entry: (name, is_log, lo, hi)  — bounds in sampled (log10 or linear) space
# ---------------------------------------------------------------------------

_PARAM_SPECS: list[tuple[str, bool, float, float]] = []

# 4 biological free parameters (from ABC priors)
for _name in ("beta0", "delta", "p", "d"):
    _kind, _lo, _hi = ABC_PRIORS[_name]
    if _kind == "loguniform":
        _PARAM_SPECS.append((_name, True, np.log10(_lo), np.log10(_hi)))
    else:
        _PARAM_SPECS.append((_name, False, _lo, _hi))

# 3 nominally fixed parameters freed for screening (same ranges as PL priors)
_PARAM_SPECS += [
    ("c",  True,  np.log10(1.0),  np.log10(100.0)),
    ("V0", True,  np.log10(1e-5), np.log10(1e-1)),
    ("T0", True,  np.log10(1e3),  np.log10(1e5)),
]

MORRIS_NAMES  = [s[0] for s in _PARAM_SPECS]
MORRIS_BOUNDS = [[s[2], s[3]] for s in _PARAM_SPECS]


def _decode(x_row: np.ndarray) -> dict[str, float]:
    """Convert a SALib sample row to model parameter values."""
    return {
        name: float(10.0 ** val) if is_log else float(val)
        for (name, is_log, _, _), val in zip(_PARAM_SPECS, x_row)
    }


def _model_output(x_row: np.ndarray, t_obs: np.ndarray) -> float:
    """Mean log10 viral load under the constant-beta model."""
    theta = _decode(x_row)
    try:
        params = ViralParams(
            beta0=theta["beta0"],
            beta_inf=theta["beta0"],   # constant beta
            k=0.0,
            tau=0.0,
            delta=theta["delta"],
            p=theta["p"],
            d=theta["d"],
            c=theta["c"],
            V0=theta["V0"],
            T0=theta["T0"],
            I0=0.0,
        )
        vl = viral_load_log10(t_obs, params, use_scipy=True)
        if not np.all(np.isfinite(vl)):
            return np.nan
        return float(np.mean(vl))
    except Exception:
        return np.nan


def evaluate_model(X: np.ndarray, t_obs: np.ndarray,
                   verbose: bool = True) -> np.ndarray:
    N = X.shape[0]
    Y = np.empty(N)
    for i, row in enumerate(X):
        Y[i] = _model_output(row, t_obs)
        if verbose and (i + 1) % max(1, N // 10) == 0:
            print(f"  evaluated {i+1}/{N} ({100*(i+1)/N:.0f}%)")
    n_nan = int(np.sum(~np.isfinite(Y)))
    if verbose and n_nan:
        print(f"  [warning] {n_nan}/{N} evaluations failed — replacing with penalty.")
    finite = Y[np.isfinite(Y)]
    penalty = float(np.min(finite) - 10.0) if len(finite) > 0 else -100.0
    return np.where(np.isfinite(Y), Y, penalty)


def run_morris(t_obs: np.ndarray, trajectories: int = 10,
               num_levels: int = 4, seed: int = 42,
               verbose: bool = True) -> dict:
    try:
        from SALib.sample.morris import sample as morris_sample
        from SALib.analyze.morris import analyze as morris_analyze
    except ImportError:
        sys.exit("SALib is required: pip install SALib")

    problem = {"num_vars": len(MORRIS_NAMES),
               "names": MORRIS_NAMES,
               "bounds": MORRIS_BOUNDS}

    if verbose:
        print(f"Morris sample: {trajectories} trajectories × "
              f"{len(MORRIS_NAMES)+1} steps = "
              f"{trajectories*(len(MORRIS_NAMES)+1)} model runs")

    X = morris_sample(problem, N=trajectories, num_levels=num_levels, seed=seed)
    Y = evaluate_model(X, t_obs, verbose=verbose)

    Si = morris_analyze(problem, X, Y, num_resamples=1000, conf_level=0.95,
                        print_to_console=False, num_levels=num_levels, seed=seed)
    return {
        "names":        list(Si["names"]),
        "mu":           np.array(Si["mu"]),
        "mu_star":      np.array(Si["mu_star"]),
        "sigma":        np.array(Si["sigma"]),
        "mu_star_conf": np.array(Si["mu_star_conf"]),
        "X": X, "Y": Y,
    }


def print_results(results: dict) -> None:
    names   = results["names"]
    mu_star = results["mu_star"]
    sigma   = results["sigma"]
    conf    = results["mu_star_conf"]
    order   = np.argsort(mu_star)[::-1]

    print("\n" + "="*62)
    print(f"{'Parameter':<12} {'mu_star':>10} {'±conf':>8} "
          f"{'sigma':>10}  {'interpretation'}")
    print("-"*62)
    for i in order:
        ratio = sigma[i] / mu_star[i] if mu_star[i] > 0 else 0.0
        interp = ("nonlinear/interactive" if ratio > 1.0
                  else "moderate nonlinearity" if ratio > 0.5
                  else "approximately linear")
        print(f"{names[i]:<12} {mu_star[i]:>10.4f} {conf[i]:>8.4f} "
              f"{sigma[i]:>10.4f}  {interp}")
    print("="*62)


def save_results(results: dict, out_dir: str | Path) -> None:
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame({
        "parameter":    results["names"],
        "mu":           results["mu"],
        "mu_star":      results["mu_star"],
        "sigma":        results["sigma"],
        "mu_star_conf": results["mu_star_conf"],
    }).sort_values("mu_star", ascending=False)
    df.to_csv(out_dir / "morris_results.csv", index=False)
    print(f"Saved table → {out_dir / 'morris_results.csv'}")

    # Bar chart
    fig, ax = plt.subplots(figsize=(7, 4), dpi=130)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    order = np.argsort(results["mu_star"])
    names_s   = [results["names"][i]        for i in order]
    mu_star_s = [results["mu_star"][i]      for i in order]
    conf_s    = [results["mu_star_conf"][i] for i in order]
    y_pos = range(len(names_s))
    ax.barh(y_pos, mu_star_s, xerr=conf_s,
            color=LAV, ecolor=PLUM, capsize=4)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(names_s, color=INK)
    ax.set_xlabel("μ* (mean absolute elementary effect)", color=INK)
    ax.set_title("Morris screening — constant-β model", color=PLUM,
                 fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", color=BG, lw=0.8)
    for sp in ax.spines.values():
        sp.set_color(LIGHT)
    ax.tick_params(colors=INK)
    fig.tight_layout()
    fig.savefig(out_dir / "morris_mu_star.png", facecolor="white")
    plt.close(fig)
    print(f"Saved bar chart → {out_dir / 'morris_mu_star.png'}")

    # Classification scatter
    fig, ax = plt.subplots(figsize=(6, 5), dpi=120)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.scatter(results["mu_star"], results["sigma"], color=LAV,
               edgecolors=PLUM, linewidths=0.6, zorder=3)
    for name, ms, sg in zip(results["names"], results["mu_star"], results["sigma"]):
        ax.text(ms, sg, f"  {name}", fontsize=9, color=INK)
    x_line = np.linspace(0, max(results["mu_star"]) * 1.2, 100)
    ax.plot(x_line, 0.5 * x_line, color=LIGHT, ls="--", lw=1.0, label="σ/μ*=0.5")
    ax.plot(x_line, 1.0 * x_line, color=PLUM,  ls=":",  lw=1.0, label="σ/μ*=1.0")
    ax.set_xlabel("μ* (importance)", color=INK)
    ax.set_ylabel("σ (nonlinearity)", color=INK)
    ax.set_title("Morris classification — constant-β", color=PLUM,
                 fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, color=BG, lw=0.6)
    for sp in ax.spines.values():
        sp.set_color(LIGHT)
    ax.tick_params(colors=INK)
    fig.tight_layout()
    fig.savefig(out_dir / "morris_classification.png", facecolor="white")
    plt.close(fig)
    print(f"Saved classification plot → {out_dir / 'morris_classification.png'}")


def _default_t_obs() -> np.ndarray:
    return np.array([3, 7, 10, 14, 21, 28, 42, 56, 84, 112], dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Morris screening — constant-beta Vaidya model")
    parser.add_argument("--data", default=None,
                        help="Subject CSV. If omitted, uses synthetic times.")
    parser.add_argument("--trajectories", type=int, default=10)
    parser.add_argument("--num-levels", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=None,
                        help="Directory to save CSV and plots.")
    args = parser.parse_args()

    if args.data:
        from data_loader import load_subject_csv
        subject = load_subject_csv(args.data)
        t_obs = subject.t
        print(f"Loaded {len(t_obs)} observations from {args.data}")
    else:
        t_obs = _default_t_obs()
        print(f"Using synthetic observation times: {t_obs.tolist()}")

    results = run_morris(t_obs=t_obs, trajectories=args.trajectories,
                         num_levels=args.num_levels, seed=args.seed, verbose=True)
    print_results(results)

    if args.out_dir:
        save_results(results, args.out_dir)
    else:
        print("\nTip: use --out-dir results/constant_beta/morris to save outputs.")


if __name__ == "__main__":
    main()
