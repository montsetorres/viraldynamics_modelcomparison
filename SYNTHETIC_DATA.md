# Synthetic Data Generation

Generate synthetic viral load trajectories with known ground-truth parameters for validation, benchmarking, and method comparison.

## Overview

The synthetic data pipeline:

1. **Fit real data** using least squares (LS)
2. **Extract fitted parameters** as ground truth
3. **Generate noise-free trajectories** by integrating the ODE
4. **Add realistic noise** on log₁₀ scale
5. **Save** both noise-free and noisy observations

This enables:
- Testing inference methods on data with known ground truth
- Comparing model performance on controlled benchmarks
- Validating parameter recovery (identifiability)
- Assessing sensitivity to noise levels

## Quick Start

### Basic Usage

```bash
# Both models (time-dependent and constant-beta)
python generate_synthetic_data.py --data data/example_data.csv

# Single model
python generate_synthetic_data.py --data data/example_data.csv --model constant_beta

# Custom parameters
python generate_synthetic_data.py --data data/example_data.csv \
    --n-points 150 \
    --t-max 120 \
    --sigma 0.2
```

### Output Files

```
synthetic_data/
├── ground_truth_time_dependent_v1.csv    # Fitted parameters
├── synthetic_time_dependent_v1.csv       # All subjects, long format
├── ground_truth_constant_beta_v1.csv
├── synthetic_constant_beta_v1.csv
│
└── time_dependent/
    ├── CHID46_synthetic.csv              # Per-subject data
    ├── CHID77_synthetic.csv
    └── ...
```

## Data Format

### Ground Truth File

```
PIN,model,beta0,beta_inf,k,tau,delta,p,d,c,V0,T0,I0,chi2_fit,fit_success
CHID46,time_dependent,1.23e-7,3.45e-8,0.051,11.2,0.812,12500,0.032,23,1e-3,1e4,0,42.5,True
```

- **PIN**: Subject identifier
- **model**: "time_dependent" or "constant_beta"
- **β₀, β∞, k, τ, δ, p, d**: Fitted parameters
- **c, V₀, T₀, I₀**: Fixed parameters
- **χ² fit**: Goodness of fit (lower is better)
- **fit_success**: Whether LS optimization converged

### Synthetic Data File (Long Format)

```
PIN,time,LogVL_true,LogVL_noisy
CHID46,0.0,2.43,2.51
CHID46,0.9,2.65,2.74
CHID46,1.8,2.87,2.92
...
```

- **PIN**: Subject ID
- **time**: Days post-infection
- **LogVL_true**: Noise-free log₁₀(V) from ODE integration
- **LogVL_noisy**: Observed synthetic data with noise added

## Parameters

### Main Options

| Flag | Default | Description |
|------|---------|-------------|
| `--data` | `data/example_data.csv` | Real data CSV file |
| `--model` | `both` | `time_dependent`, `constant_beta`, or `both` |
| `--subjects` | all | Subset of subjects to process |
| `--n-points` | 100 | Number of synthetic points per trajectory |
| `--t-max` | 90.0 | Maximum time (days) |
| `--sigma` | 0.3 | Observation noise std dev (log₁₀ units) |
| `--out-dir` | `synthetic_data` | Output directory |
| `--seed` | 42 | Random seed for reproducibility |
| `--verbose` | False | Print progress messages |

## Observation Model

Synthetic observations are generated as:

```
log₁₀(V_obs) = log₁₀(V_model(t; θ_fit)) + ε

where ε ~ N(0, σ²)
```

**Default:** σ = 0.3 log₁₀ units (approximately ±1-fold observation uncertainty at the mean)

This matches the observation model used throughout the project.

## Workflow Example

### 1. Generate Synthetic Data

```bash
python generate_synthetic_data.py --data data/example_data.csv --verbose
```

Output:
```
Loading data from data/example_data.csv...
  Loaded 68 observations from 6 subjects

Generating synthetic data for time_dependent model...
  CHID46: fitting LS...
    Generated 100 noise-free points, chi2=12.34, SSR=0.45
  CHID77: fitting LS...
    Generated 100 noise-free points, chi2=8.21, SSR=0.32
  ...
  Saved ground truth: synthetic_data/ground_truth_time_dependent_v1.csv
  Saved synthetic data: synthetic_data/synthetic_time_dependent_v1.csv
  Summary: 6/6 subjects fit successfully
```

### 2. Run Inference on Synthetic Data

```bash
# Test ABC on synthetic data
cd methods/abc
python run_abc.py --data ../../synthetic_data/synthetic_time_dependent_v1.csv \
    --subjects all --n-accept 5000

# Test Profile Likelihood on synthetic data
cd ../profile_likelihood
python run_pl.py --data ../../synthetic_data/synthetic_time_dependent_v1.csv \
    --subjects CHID46 CHID77 --n-points 25
```

### 3. Validate Parameter Recovery

Compare estimated parameters (from ABC/LS/PL) with ground truth:

```python
import pandas as pd

# Load ground truth
gt = pd.read_csv("synthetic_data/ground_truth_time_dependent_v1.csv")

# Load estimates from, e.g., ABC results
estimates = pd.read_csv("results/abc/constant_beta/all_subjects_summary.csv")

# Compare (example for beta0)
print(f"β₀ ground truth:  {gt['beta0'].values}")
print(f"β₀ estimated:     {estimates['beta0_median'].values}")
print(f"β₀ error:         {np.abs(gt['beta0'] - estimates['beta0_median']).values}")
```

## Quality Control

### Checking Synthetic Data Quality

1. **Ground truth file:** Verify `fit_success=True` for all subjects
   - Low `chi2_fit` indicates good LS convergence
   - If any `fit_success=False`, investigate the real data quality

2. **Synthetic trajectories:** Compare noise-free and noisy curves visually
   - Noise should be ±~1 log₁₀ unit at typical viral load levels
   - No systematic bias (noise symmetric)

3. **Parameter ranges:** Check that fitted parameters are within priors
   - Extreme values suggest poor fit or data issues

### Example Validation

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load synthetic data
syn = pd.read_csv("synthetic_data/synthetic_time_dependent_v1.csv")
gt = pd.read_csv("synthetic_data/ground_truth_time_dependent_v1.csv")

# Plot first subject
pin = syn["PIN"].unique()[0]
data = syn[syn["PIN"] == pin]

plt.figure(figsize=(10, 6))
plt.plot(data["time"], data["LogVL_true"], "b-", label="Noise-free", linewidth=2)
plt.scatter(data["time"], data["LogVL_noisy"], c="r", s=30, alpha=0.6, label="Observed (noisy)")
plt.xlabel("Time (days)")
plt.ylabel("log₁₀(Viral Load)")
plt.title(f"Synthetic Data: {pin}")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(f"synthetic_data_check_{pin}.png", dpi=150, bbox_inches="tight")
plt.show()

# Check fit quality
print(gt[["PIN", "chi2_fit", "fit_success"]])
```

## Reproducibility

All synthetic data generation is deterministic given:
- Input data file
- Random seed (`--seed`)
- Model version

To regenerate the same synthetic data:
```bash
python generate_synthetic_data.py --data data/example_data.csv --seed 42
```

## Troubleshooting

### Issue: Low fit success rate

**Symptoms:** `fit_success=False` for many subjects

**Causes:**
- Real data quality issues
- Parameter prior bounds too restrictive
- LS optimization didn't converge

**Solutions:**
- Check real data for outliers
- Run with `--verbose` to inspect individual fits
- Verify real data passes data cleaning rules

### Issue: Unrealistic noise

**Symptoms:** Noise level doesn't match observation model

**Causes:**
- `--sigma` value incorrect
- Scaling issue in parameter units

**Solutions:**
- Verify σ = 0.3 log₁₀ units is appropriate
- Check viral load units in real data

### Issue: ODE integration failures

**Symptoms:** NaN values in synthetic trajectories

**Causes:**
- Fitted parameters cause ODE blow-up
- Numerical instability in ODE solver

**Solutions:**
- Reduce `--t-max` to shorter time window
- Check real data for extreme values
- Verify parameter units match model specification

## References

**Observation Model:**
- Gaussian noise on log scale widely used in viral dynamics (e.g., Perelson et al. 1997)
- σ = 0.3 based on typical HIV-1 viral load assay precision

**Vaidya Model:**
Vaidya NK, Ribeiro RM, Miller CJ, Perelson AS. (2018). "Viral dynamics during acute SIV infection." *J Virol*.

