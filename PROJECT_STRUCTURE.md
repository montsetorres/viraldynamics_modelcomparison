# Vaidya GitHub Project Structure

## Overview

This document describes the final GitHub-ready project structure with all code, tests, and documentation organized for publication.

## Directory Organization

```
vaidya_github_project/
├── README.md                          # Main project documentation
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Git ignore rules
│
├── core/                              # Shared utilities (importable module)
│   ├── __init__.py
│   ├── viral_model.py                # ODE model, ViralParams class, FREE_PARAM_NAMES
│   ├── data_loader.py                # SubjectData class, CSV parsing
│   ├── fast_ode.py                   # Optimized ODE solver (scipy.integrate)
│   ├── model_selection.py            # compute_aic_bic() function
│   └── plot_results.py               # Visualization utilities (grey-lavender palette)
│
├── methods/                           # Four inference methods
│   ├── __init__.py
│   │
│   ├── abc/                          # Approximate Bayesian Computation
│   │   ├── __init__.py
│   │   ├── README.md                 # ABC documentation & usage guide
│   │   ├── abc_pipeline.py           # Main ABC engine (Vaidya time-dependent)
│   │   ├── abc_pipeline_constant.py  # ABC engine (constant-beta variant)
│   │   └── run_abc.py                # Entry point (runner script, both models)
│   │
│   ├── least_squares/                # Least Squares Optimization
│   │   ├── __init__.py
│   │   ├── README.md                 # LS documentation & usage guide
│   │   ├── ls_config.py              # Configuration, priors, model specs
│   │   ├── ls_objective.py           # Objective function (sum of squared residuals)
│   │   ├── ls_optimizer.py           # Optimization algorithms (L-M, SLSQP)
│   │   ├── ls_plot.py                # Fit visualization (single & grid plots)
│   │   ├── ls_tau_grid.py            # Tau grid search for time-dependent model
│   │   ├── lm_optimizer.py           # Levenberg-Marquardt wrapper
│   │   └── run_ls.py                 # Entry point (runner script, both models)
│   │
│   ├── profile_likelihood/           # Profile Likelihood Analysis
│   │   ├── __init__.py
│   │   ├── README.md                 # PL documentation & centering strategies
│   │   ├── pl_config.py              # Model specs, priors from JSON
│   │   ├── pl_likelihood.py          # Likelihood computation (log-scale residuals)
│   │   ├── pl_optimizer.py           # MLE search & re-optimization
│   │   ├── pl_profile.py             # Profile likelihood engine (core method)
│   │   ├── pl_plot.py                # Profile curve visualization
│   │   ├── pl_priors.json            # Parameter priors (time-dependent model)
│   │   ├── pl_priors_constant_beta.json  # Parameter priors (constant-beta model)
│   │   ├── run_pl.py                 # Main runner (range-centered grids, both models)
│   │   └── run_pl_centering_comparison.py  # Compare MLE-centered vs range-centered
│   │
│   └── morris_screening/             # Morris Elementary Effects Screening
│       ├── __init__.py
│       ├── README.md                 # Morris documentation & interpretation guide
│       ├── morris_screening_vaidya.py      # Sensitivity screening (time-dependent)
│       └── morris_screening_constant.py    # Sensitivity screening (constant-beta)
│
├── data/                             # Data files
│   └── example_data.csv              # Multi-subject sample dataset
│       (Format: PIN, time, LogVL)
│       (Subjects: 10066, 10203, 10220, ... from Vaidya paper)
│
└── results/                          # Output directory (created at runtime)
    (Will contain: abc/, least_squares/, profile_likelihood/, morris_screening/)
```

## File Descriptions

### Core Module (`core/`)

**viral_model.py**
- `ViralParams` dataclass: Container for all 10 model parameters
- `FREE_PARAM_NAMES` : List of free parameter names by model version
- `viral_load_log10(t, params, tau=None)` : ODE solver, returns log₁₀ VL at times t
- Defines the three ODE equations (dT/dt, dI/dt, dV/dt)

**data_loader.py**
- `SubjectData` dataclass: (subject_id, t array, v_log10 array)
- `load_csv(path, ...)` : Parse CSV with auto-detection of separator/columns

**fast_ode.py**
- Thin wrapper around scipy.integrate.odeint
- Optimized for repeated calls with different parameters

**model_selection.py**
- `compute_aic_bic(n_obs, n_params, objective)` : Model comparison
- AIC = 2k + χ², BIC = k ln(n) + χ²

**plot_results.py**
- Grey-lavender color palette constants
- Plotting utilities shared across all methods

### ABC Method (`methods/abc/`)

**abc_pipeline.py (Vaidya time-dependent)**
- `run_rejection_abc_tau_grid(subject, n_accept, tolerance, ...)` : Main ABC routine
- Priors: PRIORS dict with (distribution, lower, upper)
- Performs tau grid search internally
- Returns: posterior samples (n_accept × 7 array)

**abc_pipeline_constant.py (constant-beta)**
- `run_rejection_abc(subject, n_accept, tolerance, ...)` : ABC for 4-parameter model
- Priors and pipeline similar to above

**run_abc.py (Runner)**
- Orchestrates ABC for all subjects
- Handles both models in single run
- Generates plots and CSVs
- Options: --n-accept, --tolerance, --max-attempts, --n-workers

**Output:** posterior_rejection.csv, tau_grid_scan.csv, fit/marginal plots, model_comparison.csv

### Least Squares Method (`methods/least_squares/`)

**ls_config.py**
- `LSConfig` class: Model specification, priors, bounds
- Handles time-dependent vs constant-beta variants
- Free parameter list per model

**ls_objective.py**
- Computes χ² = Σ (log observed - log predicted)²
- Used by optimizers

**ls_optimizer.py**
- Multi-start optimization wrapper
- Interfaces with scipy.optimize (L-M or SLSQP)
- Returns: best fit across starts

**ls_plot.py**
- Single-subject fit plots (data, best-fit curve, residuals)
- Grid plots (3×3 subjects, shared axes)

**run_ls.py (Runner)**
- Fits all subjects (both models)
- Model comparison: AIC/BIC rankings
- Options: --n-starts, --opt-method, --no-plots

**Output:** ls_fit_summary.csv, point_estimates.csv, fit/grid plots, model_comparison.csv

### Profile Likelihood (`methods/profile_likelihood/`)

**pl_config.py**
- `ModelSpec` class: Loads priors from JSON, manages free/fixed parameters
- Converts between natural and optimizer space (log10 for loguniform)

**pl_likelihood.py**
- Likelihood computation (log-scale residuals)
- Assumes log-normal observation error

**pl_optimizer.py**
- `fit_mle(...)` : Multi-start MLE search
- `reoptimize(...)` : Re-optimize others while holding one parameter fixed

**pl_profile.py (Core Method)**
- `run_profile(subject, spec, ...)` : Main profile likelihood engine
- Returns: ProfileRun with MLE + per-parameter profiles
- Computes CIs and identifiability

**pl_plot.py**
- Profile curve plots (Δχ² vs parameter value)
- Marks Wilks thresholds and CIs

**pl_priors.json & pl_priors_constant_beta.json**
- Parameter ranges, distributions (uniform/loguniform)
- Free/fixed specification per model
- Editable for custom analysis

**run_pl.py (Standard Runner)**
- Range-centered profiles (prior middle as center)
- All subjects, both models
- Options: --n-points (grid resolution), --mle-starts, --mle-iter

**run_pl_centering_comparison.py**
- Compares range-centered vs MLE-centered strategies
- Two complete PL runs with different grid centers
- Shows how centering affects CI widths

**Output:** mle.csv, profile_*.csv/.png, summary.csv, model_comparison.csv, identifiability count

### Morris Screening (`methods/morris_screening/`)

**morris_screening_vaidya.py (Time-Dependent)**
- Elementary effects sampling via SALib
- Ranks parameter importance by μ* and σ
- Supports synthetic data (paper defaults) or real subject data

**morris_screening_constant.py (Constant-Beta)**
- Same pipeline for 4-parameter model

**Usage:** python morris_screening_vaidya.py [--data FILE --subject ID --tau VALUE]

**Output:** elementary_effects.csv, morris_summary.csv, morris_plot.png, ranking.txt

## Entry Points (Runner Scripts)

### For Users

Run these from the method directories:

```bash
cd methods/abc
python run_abc.py --data ../../data/example_data.csv

cd methods/least_squares
python run_ls.py --data ../../data/example_data.csv

cd methods/profile_likelihood
python run_pl.py --data ../../data/example_data.csv --subjects 10066 10203

cd methods/morris_screening
python morris_screening_vaidya.py
```

### Common Options (All Methods)

```
--data <PATH>              CSV file (PIN, time, LogVL columns)
--subjects <ID> [<ID>...]  Run specific subjects (default: all)
--models <MODEL>           time_dependent | constant_beta | both
--out-dir <PATH>           Output directory
```

## Data Format

**CSV Input:**
```
PIN,time,LogVL
10066,1.0,4.76
10066,4.0,5.83
10203,2.0,3.96
...
```

- **PIN:** Patient/subject identifier (string, e.g., "10066")
- **time:** Days post infection (numeric)
- **LogVL:** log₁₀(viral load in copies/ml) — must be pre-computed

Column names matched case-insensitively. Separator (tab/comma) auto-detected.

## Key Design Decisions

### 1. Separate ABC Pipelines (Vaidya vs Constant-Beta)
- `abc_pipeline.py` : Time-dependent model (6 free params + tau grid)
- `abc_pipeline_constant.py` : Constant-beta model (4 free params)
- Rationale: Different parameter sets, different prior distributions; separation keeps code clean

### 2. Unified Runners
- `run_abc.py`, `run_ls.py`, `run_pl.py` : Run both models in one command
- Rationale: Users do model comparison naturally; don't force separate runs

### 3. JSON Priors for PL
- `pl_priors*.json` : Editable parameter specs
- Rationale: Easy to customize analysis without editing Python

### 4. Modular LS Components
- Separate config, objective, optimizer, plot files
- Rationale: Facilitates reuse and modification

### 5. Grey-Lavender Palette
- `PLUM`, `LAV`, `LIGHT`, `FILL`, `BG` constants in plot_results.py
- Rationale: Project standard; consistent across all plots

## Import Structure

**For method developers:**
```python
# Inside methods/abc/run_abc.py:
from data_loader import SubjectData
from abc_pipeline import run_rejection_abc_tau_grid, PRIORS

# Inside methods/least_squares/run_ls.py:
from data_loader import SubjectData
from ls_config import LSConfig
from ls_optimizer import fit_ls
```

All core utilities importable:
```python
from core import ViralParams, SubjectData, viral_load_log10
```

## Dependencies

See `requirements.txt`:
- numpy, scipy : Numerical computation
- pandas : Data handling
- matplotlib : Plotting
- SALib : Morris screening
- scikit-optimize : Advanced LS optimization

## Testing & Validation

Each method folder includes:
- `run_*.py` : Can be executed directly
- `*_README.md` : Documents parameters & outputs
- Example data: `data/example_data.csv` (ready to use)

**Quick validation:**
```bash
# Test ABC
cd methods/abc
python run_abc.py --data ../../data/example_data.csv --subjects 10066 --n-accept 100 --max-attempts 10000

# Test LS
cd methods/least_squares
python run_ls.py --data ../../data/example_data.csv --subjects 10066 --n-starts 3

# Test PL
cd methods/profile_likelihood
python run_pl.py --data ../../data/example_data.csv --subjects 10066 --n-points 21 --mle-starts 5

# Test Morris
cd methods/morris_screening
python morris_screening_vaidya.py --trajectories 5
```

## Output Structure

Each method creates its own `results/<method>/` directory:

```
results/
├── abc_both_models/
│   ├── time_dependent/
│   ├── constant_beta/
│   └── model_comparison.csv
│
├── least_squares_both_models/
│   ├── time_dependent/
│   ├── constant_beta/
│   └── model_comparison.csv
│
├── profile_likelihood_both_models/
│   ├── time_dependent/
│   ├── constant_beta/
│   └── model_comparison.csv
│
└── morris_screening_vaidya/
    ├── elementary_effects.csv
    └── morris_summary.csv
```

## Version History

**v1.0 (2026-07-17): GitHub Release**
- Organized code into clean GitHub structure
- Comprehensive README files for each method
- Example data included
- Support for both Vaidya and constant-beta models
- Centering strategies for profile likelihood

## Next Steps for Users

1. **Install dependencies:** `pip install -r requirements.txt`
2. **Read main README.md** for overview
3. **Choose a method** and read `methods/<method>/README.md`
4. **Try quick test** with example data
5. **Modify data/settings** for your project

---

**Last Updated:** 2026-07-17
