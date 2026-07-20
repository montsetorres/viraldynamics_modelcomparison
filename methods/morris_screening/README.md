# Morris Elementary Effects Screening

## Overview

Morris elementary effects screening ranks parameter importance through global sensitivity analysis. Unlike LS/ABC/PL which fit parameters to data, Morris tests how model *output* responds to parameter changes—revealing which parameters have the strongest influence on predicted viral dynamics.

**Output metrics:**
- **μ* (mu-star)**: Mean absolute elementary effect; strong influence
- **σ (sigma)**: Standard deviation of effects; high σ indicates nonlinear or interactive behavior

## How It Works

1. **Design space:** k parameters × N trajectories (one-at-a-time changes)
2. **Each trajectory:** p grid points where each parameter is perturbed
3. **Elementary effect:** Compute output change for each parameter shift
4. **Aggregate:** Report μ* and σ per parameter

Result: Quick, global ranking of influence (suitable for 10+ parameters).

## Parameters Screened

### Time-Dependent Model (10 parameters)

**Free ABC parameters (6):**
- β₀ (log-uniform)
- β∞ (log-uniform)
- k (uniform)
- δ (uniform)
- p (log-uniform)
- d (uniform)

**Grid-searched:**
- τ (1–30 days)

**Nominally fixed (freed for screening):**
- c (log-uniform): 5–50 /day
- V₀ (log-uniform): 10⁻⁵–10⁻¹ vRNA/ml
- T₀ (log-uniform): 10³–10⁵ cells/ml

### Constant-Beta Model (7 parameters)

Same, except no β∞, k (β(t) = β₀ only).

## Data & Usage

### Synthetic Data (Default)

Screen sensitivity using paper's default parameters:

```bash
cd methods/morris_screening
python run_morris.py
```

Both models run by default (time-dependent and constant-beta).

### Real Subject Data

Screen against one subject's observations:

```bash
python run_morris.py \
  --data ../../data/example_data.csv \
  --subject 10066 \
  --tau 11
```

(Must specify `--tau` for time-dependent model when fitting real data)

## Settings & Parameters

### Basic Options

```bash
python run_morris.py [OPTIONS]

-m, --models <model> [<model> ...]
                            time_dependent, constant_beta, or both
                            Default: both

-d, --data <PATH>          Data CSV file (PIN, time, LogVL)
                            Default: synthetic (paper default params)

-s, --subject <ID>         Subject ID to screen (requires --data)
                            Default: None

--tau <VALUE>              Transition time (days, required for real data)
                            Default: None
```

### Algorithm Options

```bash
-t, --trajectories <N>    Number of one-at-a-time Morris paths
                            Default: 10 (coarse); 25+ for publication

-l, --levels <N>          Grid resolution within each trajectory
                            Default: 4 (reasonable; increase for finer grid)
```

### Output Options

```bash
-o, --out-dir <DIR>       Output directory
                            Default: results/morris_screening

--seed <SEED>             Random seed for reproducibility
                            Default: 42
```

## Usage Examples

### Basic screening (both models, synthetic data)
```bash
python run_morris.py
```

### High-resolution sensitivity (both models)
```bash
python run_morris.py \
  --trajectories 25 \
  --levels 6 \
  --out-dir ../../results/morris_fine
```

### Time-dependent model only
```bash
python run_morris.py --models time_dependent --trajectories 20
```

### Constant-beta model only
```bash
python run_morris.py --models constant_beta --trajectories 15
```

### Against real subject data (single subject)
```bash
python run_morris.py \
  --data ../../data/example_data.csv \
  --subject 10066 \
  --tau 11 \
  --models time_dependent \
  --trajectories 25
```

### Constant-beta against real data
```bash
python run_morris.py \
  --data ../../data/example_data.csv \
  --subject 10203 \
  --models constant_beta \
  --trajectories 25
```

## Expected Outputs

```
results/morris_screening/

├── elementary_effects_time_dependent.csv   (N*k rows: one per effect)
├── elementary_effects_constant_beta.csv
├── morris_summary_time_dependent.csv       (k rows: mu_star, sigma per param)
├── morris_summary_constant_beta.csv
├── morris_plot_time_dependent.png          (μ* vs σ scatter; parameter labels)
├── morris_plot_constant_beta.png
└── run_config.json                         (all settings)
```

### Elementary Effects CSV

```
parameter,trajectory,effect
beta0,1,0.042
beta_inf,1,0.018
k,1,0.0031
...
(N*k total rows)
```

### Summary CSV

```
parameter,mu_star,sigma
V0,0.089,0.072
p,0.062,0.041
tau,0.053,0.042
...
```

Sorted by μ* (descending).

### Morris Plot (PNG)

Scatter plot:
- **X-axis:** μ* (mean absolute effect)
- **Y-axis:** σ (std dev of effects)
- **Each point:** One parameter, labeled
- **Interpretation:**
  - **High μ*, low σ:** Strong, linear effect
  - **High μ*, high σ:** Strong, nonlinear/interactive effect
  - **Low μ*, low σ:** Weak, negligible effect
  - **Low μ*, high σ:** Weak but nonlinear (rare)

## Interpretation Guide

### High μ*, Low σ (Linear effects)
- Parameter has clear, predictable influence
- Easy to estimate (LS/PL should work well)
- Example: V₀ (initial VL strongly affects trajectory shape)

### High μ*, High σ (Nonlinear/Interactive)
- Parameter effects depend on other parameters
- More difficult to estimate independently
- Example: p (viral production interacts with clearance c)

### Low μ*, Low σ (Negligible)
- Parameter has minimal influence
- Could potentially be fixed without much loss
- Example: k (decay rate has small effect)

### Low μ*, High σ (Rare)
- Parameter effects mostly cancel out or are highly nonlinear
- Challenging to interpret; investigate further

## Tips for Use

1. **Run Morris first** before investing in LS/ABC/PL
2. **Use 25+ trajectories** for publication-quality results
3. **Compare synthetic vs real data screening** to understand model adequacy
4. **Use results to:**
   - Guide parameter fixing decisions
   - Interpret LS/ABC/PL results (why some hard to estimate)
   - Design follow-up studies (which parameters matter most)
5. **High σ parameters** warrant deeper analysis via profile likelihood

## Troubleshooting

**Issue:** All μ* values very small
- **Cause:** Parameter ranges too narrow or model insensitive
- **Solution:** Check priors, increase `--levels`

**Issue:** Runtime very slow
- **Cause:** Many trajectories × many levels
- **Solution:** Start with `--trajectories 10 --levels 4`, increase later

**Issue:** Results differ between runs
- **Cause:** Random seed not fixed
- **Solution:** Set `--seed <VALUE>` for reproducibility

## Advanced: Real Subject Data Workflow

When screening against real subject data:

1. **Pre-fit LS/ABC** to estimate parameters (especially τ)
2. **Use best-fit τ** in Morris call (required for time-dependent model)
3. **Interpret differently:** Now screening around data-inferred nominal, not paper defaults
4. **Expect different patterns:** Real data noise may dampen some effects

Example workflow:

```bash
# Step 1: Fit
cd methods/least_squares
python run_ls.py --data ../../data/example_data.csv --subjects 10066 --no-plots

# Step 2: Read tau from ls_fit_summary.csv (e.g., tau = 11.3)

# Step 3: Screen
cd ../morris_screening
python run_morris.py \
  --data ../../data/example_data.csv \
  --subject 10066 \
  --tau 11.3 \
  --models time_dependent \
  --trajectories 25
```

## References

- Morris MD (1991). "Factorial sampling plans for preliminary computational experiments." *Technometrics* 33(2):161–174.
- Campolongo F, Cariboni J, Saltelli A (2007). "An effective screening design for sensitivity analysis of large models." *Environ. Model. Softw.* 22(10):1509–1518.

---

**Last Updated:** 2026-07-17
