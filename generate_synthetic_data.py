"""
generate_synthetic_data.py
==========================
Generate synthetic viral load trajectories from least-squares fitted parameters.

Pipeline:
  1. Read real data from CSV
  2. Fit least squares (both models) to each subject
  3. Use fitted parameters to integrate ODE and generate synthetic trajectories
  4. Add Gaussian noise on log₁₀ scale (σ = 0.3)
  5. Save synthetic data and ground-truth parameters

This enables:
  - Testing inference methods on data with known ground truth
  - Comparing model performance on synthetic data
  - Validating parameter recovery

Output structure:
  synthetic_data/
    ground_truth_<model>_v1.csv      - fitted parameters + metadata
    synthetic_<model>_v1.csv         - noisy trajectories (long format)
    <model>/
      <PIN>_true_trajectory.csv      - true (noise-free) curve per subject
      <PIN>_noisy_points.csv         - observed synthetic points per subject
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

# Add parent to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent))

from core.data_loader import SubjectData, load_csv
from core.viral_model import ViralParams, viral_load_log10, simulate
from core.model_selection import compute_aic_bic

# LS imports - assume they exist in methods/least_squares
sys.path.insert(0, str(Path(__file__).parent / "methods" / "least_squares"))
try:
    from ls_optimizer import fit_subject as ls_fit_subject
    from ls_config import LSModelSpec, MODELS
except ImportError as e:
    print(f"Warning: Could not import LS modules: {e}")
    print("Make sure you have methods/least_squares in your path.")

# Grey-lavender palette
PLUM = "#3D3268"
LAV = "#8278B4"
LIGHT = "#A89EC4"
FILL = "#D8D3EC"
BG = "#EDE9F6"

# Observation noise level (log₁₀ scale)
SIGMA_LOG10 = 0.3


@dataclass
class SyntheticDataSpec:
    """Configuration for synthetic data generation."""
    model: str  # "time_dependent" or "constant_beta"
    n_points: int = 100  # points per trajectory
    t_max: float = 90.0  # max time (days)
    sigma_log10: float = SIGMA_LOG10
    seed: int = 42


def generate_trajectory(
    params: ViralParams,
    t_grid: np.ndarray,
    use_scipy: bool = True,
) -> np.ndarray:
    """Generate noise-free trajectory from parameters.

    Args:
        params: ViralParams object with all parameters
        t_grid: Time points (days)
        use_scipy: Use scipy LSODA integrator

    Returns:
        V: viral load at each time point
    """
    return viral_load_log10(t_grid, params, use_scipy=use_scipy)


def add_noise(
    v_log10: np.ndarray,
    sigma: float = SIGMA_LOG10,
    seed: int | None = None,
) -> np.ndarray:
    """Add Gaussian noise on log₁₀ scale.

    Args:
        v_log10: log₁₀(V) trajectory (noise-free)
        sigma: std dev of noise (log₁₀ units)
        seed: RNG seed

    Returns:
        Noisy log₁₀(V)
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, len(v_log10))
    return v_log10 + noise


def generate_synthetic_data_for_subject(
    subject: SubjectData,
    spec: SyntheticDataSpec,
    ls_spec: LSModelSpec,
    seed: int = 42,
    verbose: bool = False,
) -> dict:
    """Generate synthetic data for one subject by fitting LS then adding noise.

    Args:
        subject: Real data for one subject
        spec: SyntheticDataSpec
        ls_spec: LSModelSpec for the model version
        seed: Random seed
        verbose: Print progress

    Returns:
        dict with keys:
            - pin: subject ID
            - params_fit: fitted ViralParams
            - t_grid: time grid used
            - v_true: noise-free trajectory
            - v_noisy: noisy observations
            - fit_success: whether LS fit succeeded
            - fit_residuals: residuals at observed times
    """
    rng = np.random.default_rng(seed)

    if verbose:
        print(f"  {subject.subject_id}: fitting LS...")

    # Fit least squares
    try:
        res = ls_fit_subject(subject, ls_spec, n_starts=10, seed=seed)
        if res is None or res.chi2 >= 1e10:
            if verbose:
                print(f"    LS fit failed (chi2={res.chi2 if res else 'None'})")
            return None
        params_fit = res.params
        chi2_fit = res.chi2
        n_free = len(ls_spec.free_names)
        fit_success = True
    except Exception as e:
        if verbose:
            print(f"    Exception during LS fit: {e}")
        return None

    # Generate noise-free trajectory
    t_grid = np.linspace(0, spec.t_max, spec.n_points)
    v_true = generate_trajectory(params_fit, t_grid)

    # Add noise
    noise_seed = seed + 1000 if seed is not None else None
    v_noisy = add_noise(v_true, sigma=spec.sigma_log10, seed=noise_seed)

    # Compute residuals at observed times
    v_pred_obs = np.interp(subject.t, t_grid, v_true)
    residuals = subject.v_log10 - v_pred_obs

    if verbose:
        print(f"    Generated {len(t_grid)} noise-free points, "
              f"chi2={chi2_fit:.2f}, SSR={np.sum(residuals**2):.2f}")

    return {
        "pin": subject.subject_id,
        "model": spec.model,
        "params_fit": params_fit,
        "t_grid": t_grid,
        "v_true": v_true,
        "v_noisy": v_noisy,
        "fit_success": fit_success,
        "chi2_fit": chi2_fit,
        "residuals_obs": residuals,
        "t_obs": subject.t,
        "v_obs": subject.v_log10,
    }


def save_synthetic_run(
    results: list[dict],
    spec: SyntheticDataSpec,
    out_dir: Path = Path("synthetic_data"),
) -> None:
    """Save synthetic data and ground truth parameters.

    Args:
        results: List of dicts from generate_synthetic_data_for_subject
        spec: SyntheticDataSpec
        out_dir: Output directory
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_dir = out_dir / spec.model
    model_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ground truth parameters CSV
    gt_rows = []
    for res in results:
        if res is None:
            continue
        p = res["params_fit"]
        gt_rows.append({
            "PIN": res["pin"],
            "model": res["model"],
            "beta0": p.beta0,
            "beta_inf": p.beta_inf if spec.model == "time_dependent" else "",
            "k": p.k if spec.model == "time_dependent" else "",
            "tau": p.tau if spec.model == "time_dependent" else "",
            "delta": p.delta,
            "p": p.p,
            "d": p.d,
            "c": p.c,
            "V0": p.V0,
            "T0": p.T0,
            "I0": p.I0,
            "chi2_fit": res["chi2_fit"],
            "fit_success": res["fit_success"],
        })

    gt_file = out_dir / f"ground_truth_{spec.model}_v1.csv"
    if gt_rows:
        gt_df = pd.DataFrame(gt_rows)
        gt_df.to_csv(gt_file, index=False)
        print(f"  Saved ground truth: {gt_file}")

    # 2. Synthetic data (long format)
    syn_rows = []
    for res in results:
        if res is None:
            continue
        pin = res["pin"]
        t_grid = res["t_grid"]
        v_true = res["v_true"]
        v_noisy = res["v_noisy"]

        for t, vt, vn in zip(t_grid, v_true, v_noisy):
            syn_rows.append({
                "PIN": pin,
                "time": t,
                "LogVL_true": vt,
                "LogVL_noisy": vn,
            })

        # Also save per-subject CSVs
        subj_file = model_dir / f"{pin}_synthetic.csv"
        subj_df = pd.DataFrame({
            "time": t_grid,
            "LogVL_true": v_true,
            "LogVL_noisy": v_noisy,
        })
        subj_df.to_csv(subj_file, index=False)

    syn_file = out_dir / f"synthetic_{spec.model}_v1.csv"
    if syn_rows:
        syn_df = pd.DataFrame(syn_rows)
        syn_df.to_csv(syn_file, index=False)
        print(f"  Saved synthetic data: {syn_file}")

    # 3. Summary
    n_success = sum(1 for r in results if r is not None and r["fit_success"])
    n_total = sum(1 for r in results if r is not None)
    print(f"  Summary: {n_success}/{n_total} subjects fit successfully")


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic viral load data from LS fitted parameters"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/example_data.csv",
        help="Real data CSV file",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["time_dependent", "constant_beta", "both"],
        default="both",
        help="Model version",
    )
    parser.add_argument(
        "--subjects",
        nargs="*",
        default=None,
        help="Subset of subjects (all if not specified)",
    )
    parser.add_argument(
        "--n-points",
        type=int,
        default=100,
        help="Number of synthetic points per trajectory",
    )
    parser.add_argument(
        "--t-max",
        type=float,
        default=90.0,
        help="Maximum time for synthetic trajectory (days)",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=SIGMA_LOG10,
        help="Observation noise std dev (log₁₀ scale)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="synthetic_data",
        help="Output directory",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print progress",
    )

    args = parser.parse_args()

    # Load real data
    print(f"Loading data from {args.data}...")
    df = load_csv(args.data)
    print(f"  Loaded {len(df)} observations from {df['PIN'].nunique()} subjects")

    # Filter subjects if specified
    if args.subjects and args.subjects != ["all"]:
        df = df[df["PIN"].isin(args.subjects)]
        print(f"  Filtered to {df['PIN'].nunique()} subjects")

    # Determine models to run
    models = ["time_dependent", "constant_beta"] if args.model == "both" else [args.model]

    # Generate synthetic data for each model
    for model_name in models:
        print(f"\nGenerating synthetic data for {model_name} model...")

        # Load model spec
        ls_spec = MODELS[model_name]
        spec = SyntheticDataSpec(
            model=model_name,
            n_points=args.n_points,
            t_max=args.t_max,
            sigma_log10=args.sigma,
            seed=args.seed,
        )

        results = []
        for pin in sorted(df["PIN"].unique()):
            subject_df = df[df["PIN"] == pin].copy()
            subject = SubjectData(pin, subject_df["time"].values, subject_df["LogVL"].values)

            result = generate_synthetic_data_for_subject(
                subject, spec, ls_spec, seed=args.seed, verbose=args.verbose
            )
            results.append(result)

        # Save results
        save_synthetic_run(results, spec, Path(args.out_dir))


if __name__ == "__main__":
    main()
