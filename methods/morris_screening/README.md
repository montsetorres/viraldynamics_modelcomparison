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

By default, c, V₀, T₀ are **fixed** at the paper values and left out of the
screen (I₀ is never screened, with or without any flag) — matching the
ABC/LS/PL default convention. Pass `--free-all` to also screen c, V₀, T₀,
or `--fix NAME VALUE` to pin any other parameter (e.g. tau, d) and drop it
from the screen instead.

### Time-Dependent Model (7 parameters by default)

- β₀ (log-uniform), β∞ (log-uniform), k (uniform), τ (uniform, 0–30 days), δ (uniform), p (log-uniform), d (uniform)
- With `--free-all`, +3: c (log-uniform, 1–100 /day), V₀ (log-uniform, 10⁻⁵–10⁻¹ vRNA/ml), T₀ (log-uniform, 10³–10⁵ cells/ml) — 10 total

### Constant-Beta Model (4 parameters by default)

- β₀, δ, p, d (no β∞, k, τ — β(t) = β₀ only)
- With `--free-all`, +3: c, V₀, T₀ (same ranges as above) — 7 total

```bash
# Also screen c, V0, T0
python run_morris.py --free-all

# Pin d and drop it from the screen
python run_morris.py --fix d 0.031
```

## Data & Usage

### Synthetic Data (Default)

Screen sensitivity using paper's default parameters:

```bash
cd methods/morris_screening
python run_morris.py
```

Both models run by default (time-dependent and constant-beta).

### Real Subject Data

Screen against one subject's observations (any CSV path works, not just
files under `data/`):

```bash
python run_morris.py \
  --data ../../data/example_data.csv \
  --subject 10066
```

Note: `--tau` is accepted and recorded in `run_config.json` for reference,
but does not currently constrain the screen — τ is already one of the
screened parameters for the time-dependent model (continuous, 0–30 days),
so a fixed nominal τ isn't needed to run it.

## Settings & Parameters

### Basic Options

```bash
python run_morris.py [OPTIONS]

-m, --models <model> [<model> ...]
                            time_dependent, constant_beta, or both
                            Default: both

-d, --data <PATH>          Data CSV file (PIN, time, LogVL); any path
                            Default: synthetic (paper default params)

-s, --subject <ID>         Subject ID to screen (requires --data)
                            Default: None

--tau <VALUE>              Recorded for reference only; does not currently
                            constrain the screen (see note above)
                            Default: None
```

### Parameter fixing

```bash
--free-all                  Also screen c, V0, T0 (fixed at paper values by default). I0 is never screened.
--fix <NAME> <VALUE>        Pin an extra parameter and drop it from the screen, e.g. --fix d 0.031. Repeatable.
```

### Algorithm Options

```bash
-t, --trajectories <N>    Number of one-at-a-time Morris paths
                            Default: 10 (coarse); 25+ for publication

-l, --levels <N>          Grid resolution within each trajectory
                            Default: 4 (reasonable; increase for finer grid)

--n-workers <N>            Parallel worker processes, one Morris sample
                            evaluation per worker
                            Default: CPU count - 1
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

### Also screen c, V0, T0, run in parallel
```bash
python run_morris.py --free-all --n-workers 8
```

### Pin d, screen everything else
```bash
python run_morris.py --fix d 0.031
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

One row per Morris sample point: the decoded parameter values SALib sampled
and the resulting model output (mean log₁₀ viral load over the time grid).
SALib's `morris_analyze` only exposes the aggregated μ*/σ per parameter
(the Summary CSV below), not raw per-trajectory elementary effects, so this
file is the raw sample data instead:

```
sample,beta0,beta_inf,k,tau,delta,p,d,output_mean_log10_VL
0,3.1e-6,2.4e-8,0.21,14.0,0.65,1.2e4,0.05,4.83
1,8.7e-7,1.1e-9,0.05,3.0,1.40,3.4e5,0.15,6.12
...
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

1. **Pre-fit LS/ABC** first to get a sense of expected parameter ranges
2. **Screen against that subject's observation times** (`t_obs`), which shapes the sensitivity results
3. **Interpret differently:** Now screening around real observation times, not the synthetic default grid
4. **Expect different patterns:** Real data noise may dampen some effects

Example workflow:

```bash
# Step 1: Fit (for context / sanity check on parameter ranges)
cd methods/least_squares
python run_ls.py --data ../../data/example_data.csv

# Step 2: Screen against that subject's actual observation times
cd ../morris_screening
python run_morris.py \
  --data ../../data/example_data.csv \
  --subject 10066 \
  --models time_dependent \
  --trajectories 25
```

## References

- Morris MD (1991). "Factorial sampling plans for preliminary computational experiments." *Technometrics* 33(2):161–174.
- Campolongo F, Cariboni J, Saltelli A (2007). "An effective screening design for sensitivity analysis of large models." *Environ. Model. Softw.* 22(10):1509–1518.

---

**Last Updated:** 2026-07-23
