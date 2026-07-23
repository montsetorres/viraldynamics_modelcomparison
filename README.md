# Vaidya Viral Dynamics Model: Parameter Estimation & Analysis

A comprehensive Python framework for fitting and analyzing the Vaidya *et al.* (2018) viral dynamics model to HIV-1 patient data using multiple inference methods.

## What's New (2026-07-23)

This version standardizes parameter handling and adds real multicore support across all four inference methods, plus a round of bug fixes found while auditing the codebase.

**Parameter fixing, unified across ABC/LS/PL/Morris:**
- c, V₀, T₀, I₀ are now fixed at paper values by default in every method (previously inconsistent between methods, and undocumented in several cases).
- `--free-all` frees c, V₀, T₀ in any method; I₀ can never be freed.
- `--fix NAME VALUE` (repeatable) pins any additional parameter, e.g. `--fix d 0.031` for the Mohri et al. (2001) literature value — see `D_PARAMETER_REFERENCE.md`.

**Parallelism, new `--n-workers` flag on every method:**
- Least Squares: parallel per-subject fitting.
- Profile Likelihood: parallel (model, subject) MLE-fit + profile-scan jobs.
- Morris Screening: parallel Morris sample-row evaluation.
- ABC already supported this; behavior is now consistent across all four (`--n-workers N`, omit for CPU count − 1, `1` for serial/debugging).

**Bug fixes:**
- ABC: `run_abc.py` was missing its `if __name__ == "__main__"` guard — the script silently did nothing when run. Also fixed a broken default `--data` path.
- Least Squares: `run_ls.py`'s default config path pointed at a nonexistent file, so the script could not run with default arguments.
- Morris: time-dependent screening crashed on every call (`viral_load_log10()` was passed an invalid `tau=` kwarg); the elementary-effects CSV export also had a pandas length-mismatch bug.
- `core/__init__.py` re-exported a function (`plot_posterior_grid`) that no longer exists.

**Everything now accepts arbitrary data files** — `--data` was already designed to take any CSV path (not just files under `data/`); this is now verified and documented for all four methods.

**Documentation:** every README (top-level + 4 method READMEs + `MULTICORE_GUIDE.md` + `D_PARAMETER_REFERENCE.md`) was rewritten to match the actual current CLI and behavior — several previously documented flags never existed in the code, and several documented defaults were wrong.

## Overview

The Vaidya model describes HIV-1 viral kinetics with a system of three coupled ordinary differential equations capturing target cell dynamics, infected cell dynamics, and viral replication.

### Model Versions

**Time-Dependent Model (Vaidya et al. 2018):**
- β(t) decays exponentially over time
- Free parameters (default): β₀, β∞, k, δ, p, d (τ grid-searched by ABC; profiled/optimized as a 7th free parameter by LS and PL)
- Captures declining infectivity over disease course

**Constant-Beta Model:**
- β(t) = β₀ (constant)
- Free parameters (default): β₀, δ, p, d
- Simpler comparison model

**Fixed parameters by default (paper values):** c=23 /day, V₀=10⁻³ vRNA/ml, T₀=10⁴ cells/ml, I₀=0

Every method (ABC, LS, PL, Morris) and both models share the same convention:
- **I₀ is always fixed** at 0 — it is never a free parameter, with or without any flag.
- **c, V₀, T₀ are fixed by default.** Pass `--free-all` to also estimate them (I₀ still stays fixed).
- **Any other parameter can be pinned too** with `--fix NAME VALUE` (repeatable), e.g. `--fix d 0.031` to hold d at the literature value from Mohri et al. 2001. See `D_PARAMETER_REFERENCE.md` for the justification.

```bash
# Default: c, V0, T0, I0 fixed; beta0, beta_inf, k, delta, p, d free
python run_pl.py --data mydata.csv

# Also estimate c, V0, T0
python run_pl.py --data mydata.csv --free-all

# Also hold d fixed at the literature value (on top of the default fixed set)
python run_pl.py --data mydata.csv --fix d 0.031

# Combine both
python run_pl.py --data mydata.csv --free-all --fix d 0.031
```

**Target cell turnover (d):**
- **Default:** FREE, estimated from data (uniform prior: 0.001–0.2 /day)
- **Optional:** Fixed at 0.031 /day via `--fix d 0.031` (literature value from Mohri et al. 2001)
- See `D_PARAMETER_REFERENCE.md` for justification

### Mathematical Formulation

**ODE System (both models):**

```
dT/dt = d·T₀ - d·T - β(t)·T·V
dI/dt = β(t)·T·V - δ·I
dV/dt = p·I - c·V
```

Where:
- T = target cells (CD4+ T cells), cells/ml
- I = productively infected cells, cells/ml
- V = free viral particles, copies/ml
- β(t) = time-dependent infectivity rate, ml/(virion·day)
- δ = infected cell death rate, 1/day
- p = viral production rate, virions/(cell·day)
- d = target cell turnover rate, 1/day
- c = viral clearance rate, 1/day

**Time-Dependent Infectivity:**

```
β(t) = β₀  if t ≤ τ
β(t) = β∞ + (β₀ - β∞)·exp(-k·(t - τ))  if t > τ
```

Where:
- β₀ = initial (peak) infectivity, ml/(virion·day)
- β∞ = asymptotic infectivity, ml/(virion·day)
- k = decay rate, 1/day
- τ = transition time, days

**Constant Infectivity:**

```
β(t) = β₀  for all t
```

**Observation Model (log-scale Gaussian):**

```
log₁₀(V_obs) ~ N(log₁₀(V_model(t; θ)), σ²)
```

Where σ = 0.3 log₁₀ units (fixed observation noise level)

## Synthetic Data Generation

Generate synthetic viral load trajectories from fitted parameters for validation and method testing:

```bash
# Generate synthetic data using both models
python generate_synthetic_data.py --data data/example_data.csv

# Constant-beta model only
python generate_synthetic_data.py --data data/example_data.csv --model constant_beta

# With custom noise level and time range
python generate_synthetic_data.py --data data/example_data.csv --sigma 0.25 --t-max 120
```

**Output:**
- `synthetic_data/ground_truth_<model>_v1.csv` — fitted parameters (ground truth)
- `synthetic_data/synthetic_<model>_v1.csv` — noisy trajectories (long format)
- `synthetic_data/<model>/<PIN>_synthetic.csv` — per-subject data

**Pipeline:**
1. Fit least squares to real data
2. Generate noise-free trajectories from fitted parameters
3. Add Gaussian noise (σ = 0.3 log₁₀, customizable)
4. Save both noise-free and noisy observations

## Methods

### 1. Approximate Bayesian Computation (ABC)
- Posterior distribution without explicit likelihood
- Rejection sampling with tolerance on viral load distance
- Output: Posterior samples, MAP & median estimates, marginal credible intervals
- Location: `methods/abc/`

### 2. Least Squares (LS)
- Maximum likelihood under Gaussian observation error
- Nonlinear optimization with multi-start initialization
- Output: Point estimates, residual analysis, AIC/BIC model comparison, R²
- Location: `methods/least_squares/`

### 3. Profile Likelihood (PL)
- Identifiability analysis and Wilks confidence intervals
- 1D profile chi-squared scans per parameter
- **Features:** 
  - Centering at MLE (global fit center)
  - Centering at range middle (uniform prior middle)
  - Functional relations along profiles
- Output: CIs, identifiability classification, profile curves
- Location: `methods/profile_likelihood/`

### 4. Morris Elementary Effects Screening
- Global sensitivity analysis and parameter influence ranking
- One-at-a-time sampling design
- Output: μ* (mean absolute effect), σ (interaction measure)
- Location: `methods/morris_screening/`

## Data Format

All methods read a single CSV file with columns:

```
PIN,time,LogVL
CHID46,13,4.0378
CHID46,16,5.0338
...
```

- **PIN** = patient identifier (e.g., subject ID)
- **time** = days post infection
- **LogVL** = log₁₀(viral load, copies/ml)

Column names are matched case-insensitively; separator (tab/comma) auto-detected.

**Example data:** `data/example_data.csv` contains 6 subjects from Vaidya et al. (2018)

**Any CSV file works** — `--data` takes any path, not just files under `data/`. Point it at your own dataset (e.g. `--data /path/to/your_cohort.csv`) as long as it has PIN/time/LogVL-style columns (case-insensitive).

## Installation

```bash
git clone <repo-url>
cd vaidya_viral_dynamics
pip install -r requirements.txt
```

**Requirements:** Python ≥3.9, numpy, scipy, pandas, matplotlib, SALib, scikit-optimize

## Quick Start

Every command below also accepts `--free-all` (also estimate c, V0, T0), `--fix NAME VALUE` (pin any extra parameter, repeatable), and `--n-workers N` (parallel worker processes; defaults to CPU count − 1, use `--n-workers 1` for serial/debugging). `--data` accepts any CSV path, not just files under `data/`.

### ABC Fitting
```bash
cd methods/abc
python run_abc.py --data ../../data/example_data.csv --n-accept 2000
python run_abc.py --data /path/to/your_data.csv --free-all --n-workers 8
```

### Least Squares Fitting
```bash
cd methods/least_squares
python run_ls.py --data ../../data/example_data.csv
python run_ls.py --data /path/to/your_data.csv --fix d 0.031 --n-workers 8
```

### Profile Likelihood Analysis
```bash
cd methods/profile_likelihood
python run_pl.py --data ../../data/example_data.csv --subjects CHID46 CHID77
python run_pl.py --data /path/to/your_data.csv --n-workers 8
```

### Morris Screening
```bash
cd methods/morris_screening
python run_morris.py --data ../../data/example_data.csv
python run_morris.py --data /path/to/your_data.csv --free-all --n-workers 8
```

### Synthetic Data Generation
```bash
# Generate synthetic trajectories from fitted LS parameters
python generate_synthetic_data.py --data data/example_data.csv

# Then test inference methods on synthetic data
cd methods/abc
python run_abc.py --data ../../synthetic_data/synthetic_time_dependent_v1.csv
```

See individual README files in each method folder for full parameter documentation.

## Project Structure

```
vaidya_viral_dynamics/
├── core/                           # Shared utilities
│   ├── viral_model.py             # ODE system & parameters
│   ├── data_loader.py             # CSV parsing
│   ├── fast_ode.py                # Optimized solver
│   ├── model_selection.py         # AIC/BIC
│   └── plot_results.py            # Visualization
│
├── methods/
│   ├── abc/                       # Approximate Bayesian Computation
│   ├── least_squares/             # Least squares optimization
│   ├── profile_likelihood/        # Profile likelihood analysis
│   └── morris_screening/          # Sensitivity analysis
│
├── data/
│   └── example_data.csv           # Sample dataset (6 Vaidya subjects)
│
├── generate_synthetic_data.py     # Synthetic data generation from LS fits
├── DATA_CLEANING.md               # Data cleaning documentation
├── SYNTHETIC_DATA.md              # Synthetic data generation guide
├── D_PARAMETER_REFERENCE.md       # Target cell turnover (d) parameter reference
├── MULTICORE_GUIDE.md             # Parallelization guide
│
└── results/                       # Output directory
```

## Configuration

**Common options (all methods):**
- `--data <path>` : CSV file path — any file, not just under `data/`
- `--subjects <ID> [<ID> ...]` : Run subset (ABC/LS/PL; Morris uses `--subject <ID>`)
- `--models time_dependent constant_beta` : Model version(s) to run (default: both)
- `--out-dir <path>` : Results directory
- `--free-all` : Also estimate c, V0, T0 (fixed at paper values by default). I0 is always fixed.
- `--fix NAME VALUE` : Pin an additional parameter at a value, e.g. `--fix d 0.031`. Repeatable.
- `--n-workers <N>` : Parallel worker processes. Default = CPU count − 1. Use `1` for serial/debugging.

**Method-specific settings:** See individual method READMEs for ABC tolerance, LS convergence, PL grid resolution, Morris trajectories, etc.

## Color Scheme

All plots use grey-lavender palette:
- PLUM (#3D3268), LAV (#8278B4), LIGHT (#A89EC4), FILL (#D8D3EC), BG (#EDE9F6)

## References

**Primary Model:**
- Vaidya NK, Ribeiro RM, Miller CJ, Perelson AS. (2018). "Correlation between anti-gp41 antibodies and virus infectivity decay during primary HIV-1 infection." *J Virol* 92(11):e02075-17.
  DOI: 10.1128/JVI.02075-17

**Inference Methods:**
- ABC: Pritchard et al. (1999). "Inference of population structure using multilocus genotype data." *Genetics*, 155(2):945-959.
- Profile Likelihood: Raue A, Kreutz C, Maiwald T, et al. (2009). "Structural and practical identifiability analysis of partially observed dynamical systems." *Bioinformatics*, 25(15):1923-1929.
- Morris Screening: Morris MD. (1991). "Factorial sampling plans for preliminary computational experiments." *Technometrics*, 33(2):161-174.

**Observation Model:**
- Log-scale Gaussian observation error following standard practice in viral dynamics (e.g., Perelson et al. 1997)

---

**Status:** Final v1.0  
**Updated:** 2026-07-23  
**Example Data:** Vaidya et al. (2018), 6 subjects from acute HIV-1 infection cohort
