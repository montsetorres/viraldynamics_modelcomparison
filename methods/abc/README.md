# Approximate Bayesian Computation (ABC) Method

## Overview

Rejection-based ABC estimates the posterior distribution over model parameters without requiring an explicit likelihood function. Instead, it simulates data at candidate parameter values and accepts samples where simulated data is "close enough" to observed data.

## How It Works

1. **Draw** candidate parameters from the prior
2. **Simulate** viral load trajectory under those parameters
3. **Compare** simulated vs observed viral loads using a distance metric
4. **Accept** parameters where distance < tolerance ε
5. **Repeat** until n_accept samples collected

For τ (transition time), ABC uses a **grid search** over discrete τ ∈ {1, 2, 3, ...} days rather than treating it as a free parameter (tau_grid_scan.csv contains likelihoods for each τ value).

## Data Input

**File format:**
```
PIN,time,LogVL
CHID46,13,4.0378
CHID46,16,5.0338
CHID46,20,5.9031
...
```

- One row per observation
- LogVL must be log₁₀(copies/ml)
- Multiple subjects (PIN values) supported in one file
- Separator and column names auto-detected

**Example:** `data/example_data.csv`

## Model Configuration

### Time-Dependent Model (Vaidya)

**Free parameters (6):** (by default)
- β₀ (log-uniform): Initial infectivity, 10⁻⁸ to 10⁻⁴
- β∞ (log-uniform): Long-term infectivity, 10⁻¹⁰ to 10⁻⁵
- k (uniform): Decay rate, 10⁻³ to 0.5 /day
- δ (uniform): Infected cell death rate, 10⁻² to 2 /day
- p (log-uniform): Viral production, 10² to 10⁶ virions/cell/day
- d (uniform): Target cell turnover, 10⁻³ to 0.2 /day

**Grid search:**
- τ (transition time): 1 to 30 days (1-day steps)
- ABC evaluates all τ values for each parameter sample
- Best-fitting τ selected per subject

**Fixed parameters by default:**
- c = 23 /day (virion clearance)
- V₀ = 10⁻³ vRNA/ml (initial VL)
- T₀ = 10⁴ cells/ml (initial target cells)
- I₀ = 0 cells/ml (initial infected cells) — **always fixed, cannot be freed**

### Constant-Beta Model

**Free parameters (4):** (by default)
- β₀ (log-uniform): Constant infectivity, 10⁻⁸ to 10⁻⁴
- δ, p, d: Same as time-dependent model

**Fixed by default:**
- c, V₀, T₀, I₀: Same as time-dependent
- β∞, k, τ: Not applicable (constant β)

### Freeing c/V0/T0, or fixing extra parameters

```bash
# Also estimate c, V0, T0 (in both models). I0 always stays fixed.
python run_abc.py --data ../../data/example_data.csv --free-all

# Pin d at the literature value (Mohri et al. 2001), on top of the default 4
python run_abc.py --data ../../data/example_data.csv --fix d 0.031

# Combine: free c/V0/T0, but still hold d fixed
python run_abc.py --data ../../data/example_data.csv --free-all --fix d 0.031
```

`--fix` accepts any parameter name (`beta0`, `beta_inf`, `k`, `delta`, `p`, `d`, `c`, `V0`, `T0`) and is repeatable. `I0` cannot be targeted by `--fix` or `--free-all` — it is always fixed at 0.

## Settings & Parameters

### Basic Options

```bash
python run_abc.py [OPTIONS]

--data <PATH>              Data CSV file (any path, not just under data/)
                            Default: ../../data/example_data.csv

--out-dir <DIR>             Output directory
                            Default: results/abc_both_models

--skip-td                   Skip the time-dependent model
--skip-cb                   Skip the constant-beta model
```

ABC runs every subject found in `--data` and both models by default; there
is no `--subjects`/`--models` subsetting flag (unlike LS/PL) — filter your
input CSV, or use `--skip-td`/`--skip-cb` to run one model at a time.

### Parameter fixing

```bash
--free-all                  Also estimate c, V0, T0 (fixed by default). I0 always stays fixed.
--fix <NAME> <VALUE>        Pin an extra parameter at a value, e.g. --fix d 0.031. Repeatable.
```

### ABC Algorithm Options

```bash
--n-accept <N>              Target number of accepted samples per subject
                            Default: 1000

--max-attempts <N>          Maximum draws from prior before stopping
                            Default: 200000

--tau-min/--tau-max/--tau-step <N>
                            Grid range/step for tau (time-dependent model)
                            Default: 0 to 30, step 1

--seed <N>                  Random seed. Default: 0

--n-workers <N>              Parallel worker processes
                            Default: CPU count - 1
```

Note: ABC has no `--tolerance`/`--n-draws` flags. The acceptance tolerance
(epsilon) is estimated automatically per subject from a pilot batch of
draws (2nd percentile of pilot distances); predictive-plot draw count is
fixed at 300 internally.

## Usage Examples

### Basic run (both models, all subjects in the file, defaults)
```bash
cd methods/abc
python run_abc.py --data ../../data/example_data.csv
```

### Your own data file, larger sample, more parallelization
```bash
python run_abc.py \
  --data /path/to/your_data.csv \
  --n-accept 5000 \
  --max-attempts 1000000 \
  --n-workers 8
```

### Also estimate c, V0, T0
```bash
python run_abc.py --data ../../data/example_data.csv --free-all
```

### Pin d at the literature value, time-dependent model only
```bash
python run_abc.py \
  --data ../../data/example_data.csv \
  --fix d 0.031 \
  --skip-cb
```

## Expected Outputs

Output directory structure:

```
results/abc_both_models/

├── time_dependent/
│   ├── 10066/
│   │   ├── posterior_rejection.csv      (n_accept × 7 columns: params + tau)
│   │   ├── tau_grid_scan.csv            (tau=1..30 with chi² values)
│   │   ├── summary_rejection.csv        (posterior median & credible intervals)
│   │   ├── model_selection.csv          (AIC, BIC for this subject)
│   │   ├── fit_rejection.png            (data + posterior-predictive band)
│   │   └── marginals_rejection.png      (parameter marginal posteriors)
│   ├── 10203/
│   │   ├── ...
│   │
│   ├── all_subjects_summary.csv         (summary across all subjects)
│   └── priors_used.json                 (copy of parameter priors)
│
├── constant_beta/
│   ├── 10066/
│   │   ├── posterior_rejection.csv      (n_accept × 5 columns: params only)
│   │   ├── summary_rejection.csv
│   │   ├── model_selection.csv
│   │   ├── fit_rejection.png
│   │   └── marginals_rejection.png
│   ├── 10203/
│   │   ├── ...
│   │
│   ├── all_subjects_summary.csv
│   └── priors_used.json
│
├── model_selection_summary.txt          (ABC model selection summary)
├── run_config.json                      (all settings from this run)
└── run_config.json                      (all settings from this run)
```

### Posterior CSV Format

**Time-Dependent:**
```
beta0,beta_inf,k,delta,p,d,tau
1.2e-6,3.4e-8,0.15,0.82,4.5e4,0.031,11
...
(n_accept rows)
```

**Constant-Beta:**
```
beta0,delta,p,d
1.5e-6,0.95,5.2e4,0.031
...
(n_accept rows)
```

### Summary CSV Format

```
parameter,posterior_median,credible_lower_95,credible_upper_95,prior_lower,prior_upper
beta0,1.2e-6,8.5e-7,1.8e-6,1e-8,1e-4
...
```

### Model Selection CSV (ABC-based)

```
subject,model,chi2_min,n_params,aic,bic,model_winner
CHID46,time_dependent,45.3,7,59.3,78.5,time_dependent
CHID46,constant_beta,52.1,4,60.1,68.4,
CHID77,time_dependent,38.7,7,52.7,71.9,constant_beta
CHID77,constant_beta,36.5,4,44.5,52.7,
```

**Note:** These AIC/BIC values are computed from the ABC MAP estimate for informational purposes. For formal model comparison between the two models, **use the Least Squares method** which provides maximum-likelihood estimates with proper AIC/BIC calculation.

## Visualization: Fit Plots

Each fit_rejection.png shows:

1. **Grey band** (95% predictive interval): 300 posterior-predictive samples
2. **Dashed LAV line** (posterior median): Central estimate of expected curve
3. **Solid PLUM line** (MAP): Best-fit curve (minimum accepted distance)
4. **Blue dots**: Observed viral load measurements

## Visualization: Marginals

Each marginals_rejection.png shows a 3-column grid with parameter posteriors:

- **Histogram**: Normalized density of accepted samples
- **Black overlay curve**: Prior density
- **Vertical dashed line**: Posterior median
- **Log-scale axes** for β₀, β∞, p (loguniform parameters)
- **Linear axes** for k, δ, d (uniform parameters)

## Troubleshooting

**Issue:** Very few or no accepted samples / runs seem stuck
- **Cause:** Epsilon (auto-estimated from a pilot batch) is too tight for `--max-attempts`
- **Solution:** Increase `--max-attempts`, or reduce `--n-accept`

**Issue:** Runtime very slow
- **Cause:** max-attempts too large or n-accept too large
- **Solution:** Reduce both or increase `--n-workers` for parallelization

**Issue:** tau_grid_scan.csv is empty
- **Cause:** All τ values rejected (fundamental model mismatch)
- **Solution:** Check data format (LogVL should be log₁₀), verify model assumptions

## Tips for Best Results

1. **Start with a small input CSV** (a handful of subjects) to debug settings before running the full cohort
2. **Run LS first** to estimate expected parameter ranges and check data quality
3. **Use `--n-workers` ≥ number of CPU cores** for speedup (`--n-workers 1` for serial/debugging)
5. **For formal model comparison** (time-dependent vs constant-beta), use the **Least Squares method** which provides proper AIC/BIC values from maximum-likelihood fits. ABC provides posterior inference over individual parameters.

## ABC vs Least Squares: When to Use Each

| Aspect | ABC | Least Squares |
|--------|-----|---------------|
| **Purpose** | Posterior inference; uncertainty quantification | Point estimates; model comparison |
| **Output** | Posterior samples; credible intervals | MLE; confidence intervals |
| **Model Comparison** | Informational AIC/BIC only | Formal AIC/BIC (recommended) |
| **Speed** | Slower (sampling) | Faster (optimization) |
| **Use Case** | Parameter uncertainty; marginal effects | Identifying best-fit parameters; model selection |

**Recommendation:** Use **Least Squares** (run_ls.py) for formal model comparison between time-dependent and constant-beta models. Use **ABC** for posterior inference and understanding parameter uncertainty.

## Column Reference

### posterior_rejection.csv (Time-Dependent)
- `beta0`: Initial infectivity (per virion per cell per day)
- `beta_inf`: Long-term infectivity (same units)
- `k`: Exponential decay rate of infectivity (/day)
- `delta`: Infected cell death rate (/day)
- `p`: Viral production rate (virions/infected cell/day)
- `d`: Target cell turnover rate (/day)
- `tau`: Transition time (days)

### posterior_rejection.csv (Constant-Beta)
- `beta0`, `delta`, `p`, `d`: As above
- (no `beta_inf`, `k`, `tau`)

## References

- Pritchard JK, Seielstad MT, Perez-Lezaun A, Feldman MW (1999). "Populations and evolution of the human mitochondrial DNA." *Mol. Biol. Evol.* 16(12):1791–1798.
- Beaumont MA, Zhang W, Balding DJ (2002). "Approximate Bayesian computation in population genetics." *Genetics* 162(4):2025–2035.

---

**Last Updated:** 2026-07-23
