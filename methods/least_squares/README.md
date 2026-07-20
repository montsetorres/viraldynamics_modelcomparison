# Least Squares (LS) Method

## Overview

Least squares optimization finds maximum-likelihood parameter estimates by minimizing the sum of squared residuals under a Gaussian observation model. This method is fast, provides single point estimates per subject and model, and enables **formal AIC/BIC-based model comparison** between the time-dependent and constant-beta models.

## How It Works

1. **Define objective:** Sum of squared log-scale residuals
   - Objective = Σ(log₁₀(V_obs) - log₁₀(V_sim))²

2. **Initialize:** Multiple starting points sampled from prior

3. **Optimize:** Levenberg-Marquardt or bounded SLSQP, warm-starting from previous initialization

4. **Select:** Best fit (lowest objective) across all starts

5. **Evaluate:** Report point estimate, residuals, and AIC/BIC for model comparison

## Data Input

**File format (same as ABC):**
```
PIN,time,LogVL
CHID46,13,4.0378
CHID46,16,5.0338
...
```

- One row per observation
- LogVL = log₁₀(copies/ml)
- Multiple subjects (PIN values) in one file
- Separator and column names auto-detected

**Example:** `data/example_data.csv`

## Model Configuration

### Time-Dependent Model

**Free parameters (10):** (by default)
- β₀, β∞, k, δ, p, d: Same priors as ABC
- τ: 1–30 days (continuous, unlike ABC grid search)
- c, V₀, T₀: Free (unlike ABC where fixed)

**Fixed:**
- I₀ = 0

### Constant-Beta Model

**Free parameters (7):** (by default)
- β₀, δ, p, d: From priors
- c, V₀, T₀: Free
- β∞, k, τ: Inactive (constant β)

**Optional: Fix d at 0.031 /day**

Use `--fix-d` flag to fix d = 0.031 /day in **both models**:

```bash
python run_ls.py --data ../../data/example_data.csv --fix-d
```

**Justification for d = 0.031:**
- Mohri et al. (2001) measured CD4+ T cell turnover rate: ~0.031 /day via in vivo deuterated-glucose labeling
- Vaidya et al. (2018, Table 1) estimated median d = 0.032 /day from data
- Fixes d for robustness; reduces constant-beta model to 6 free parameters

**When to use `--fix-d`:**
- Comparing with older analyses that fixed d
- Constraining the parameter space for identifiability
- Sensitivity analysis (test robustness to d assumptions)

## Settings & Parameters

### Basic Options

```bash
python run_ls.py [OPTIONS]

-d, --data <PATH>           Data CSV file
                            Default: data/example_data.csv

-s, --subjects <ID> [<ID> ...]
                            Run specific subjects
                            Default: all subjects in file

-m, --models <model> [<model> ...]
                            time_dependent, constant_beta, or both
                            Default: both

-o, --out-dir <DIR>        Output directory
                            Default: results/least_squares_both_models
```

### Optimization Options

```bash
--n-starts <N>            Number of random initializations per subject
                            Default: 10

--opt-method <METHOD>     Optimization algorithm
                            lm (Levenberg-Marquardt) - default, fastest
                            slsqp (SLSQP with bounds) - more robust

--max-iter <N>            Maximum iterations per optimization
                            Default: 5000

--ftol <TOL>              Objective tolerance for convergence
                            Default: 1e-9

--xtol <TOL>              Parameter tolerance for convergence
                            Default: 1e-9
```

### Output Options

```bash
--n-grid <N>              Time points for fit visualization
                            Default: 300

--no-plots                Don't generate PNG visualizations

--grid-subjects <N>       Max subjects per 3x3 grid figure
                            Default: 9
```

## Usage Examples

### Basic run (both models, all subjects)
```bash
cd methods/least_squares
python run_ls.py --data ../../data/example_data.csv
```

### Single subject with more starts (more thorough search)
```bash
python run_ls.py \
  --data ../../data/example_data.csv \
  --subjects 10066 \
  --n-starts 20
```

### Use SLSQP instead of L-M (for difficult cases)
```bash
python run_ls.py \
  --data ../../data/example_data.csv \
  --opt-method slsqp \
  --max-iter 10000
```

### Time-dependent only, no plots (CSV output only, fastest)
```bash
python run_ls.py \
  --data ../../data/example_data.csv \
  --models time_dependent \
  --no-plots
```

## Expected Outputs

Output directory structure:

```
results/least_squares_both_models/

├── time_dependent/
│   ├── ls_fit_10066.png               (single-subject fit)
│   ├── ls_fit_10203.png
│   ├── ls_grid_01.png                 (3x3 grid of first 9 subjects, shared axes)
│   ├── ls_grid_02.png                 (next 9 subjects, etc.)
│   ├── ls_fit_summary.csv             (all subjects, one row each)
│   ├── ls_residuals_summary.csv       (residual statistics)
│   ├── model_selection.csv            (AIC/BIC this model)
│   └── priors_used.json
│
├── constant_beta/
│   ├── ls_fit_10066.png
│   ├── ls_fit_10203.png
│   ├── ls_grid_01.png
│   ├── ls_fit_summary.csv
│   ├── ls_residuals_summary.csv
│   ├── model_selection.csv
│   └── priors_used.json
│
├── model_comparison.csv               (both models side-by-side, per subject)
├── model_comparison_aic_bic.png       (AIC & BIC bar charts, both models)
├── model_comparison_deltas.png        (ΔAIC and ΔBIC differences)
├── model_comparison_summary.txt       (human-readable model rankings)
└── run_config.json                    (all settings from this run)
```

### Fit Summary CSV

```
subject,model,n_params,objective,aic,bic,converged,n_iterations
10066,time_dependent,10,42.5,62.5,105.2,True,1543
10066,constant_beta,6,48.3,60.3,76.1,True,892
10203,time_dependent,10,38.7,58.7,101.4,True,2011
10203,constant_beta,6,36.2,48.2,64.0,True,654
```

**Columns:**
- `subject`: PIN identifier
- `model`: time_dependent or constant_beta
- `n_params`: Number of free parameters
- `objective`: Sum of squared residuals (log-scale)
- `aic`: Akaike Information Criterion (lower is better)
- `bic`: Bayesian Information Criterion (lower is better)
- `converged`: Whether optimizer declared convergence
- `n_iterations`: Iterations used

### Residuals Summary CSV

```
subject,model,mean_residual,std_residual,min_residual,max_residual,rmse_log10
10066,time_dependent,-0.02,0.35,-0.85,0.92,0.35
...
```

### Point Estimates CSV

A separate CSV may exist with point estimates (parameter values at optimum):

```
subject,model,beta0,beta_inf,k,tau,delta,p,d,c,V0,T0,objective
10066,time_dependent,1.2e-6,8.5e-8,0.18,11.3,0.82,4.5e4,0.031,23.0,1e-3,1e4,42.5
...
```

Exact columns depend on model version and what's free vs fixed.

## Visualization: Fit Plots

Each ls_fit_XXXXXX.png shows:

1. **Data points** (blue circles): Observed log₁₀ viral load
2. **Solid PLUM curve**: Best-fit trajectory
3. **Grey shaded region** (optional): ±1 residual std dev
4. **X-axis**: Days post infection (0 to ~60 or max(data)+5)
5. **Y-axis**: log₁₀(viral load)
6. **Title**: Subject ID, model type, objective value

## Visualization: Grid Plots

Grid plots show up to 9 subjects (3×3) per figure:

- **Shared time axis**: 0 to max(data)+5 days
- **Shared VL axis**: min(data)-1 to max(data)+1 on log10 scale
- **Enables direct comparison** of trajectories across subjects
- Generated separately for each model version

## Visualization: Model Comparison Plots

Two comparison plots are automatically generated showing AIC/BIC differences between models:

### model_comparison_aic_bic.png

Side-by-side bar charts showing absolute AIC and BIC values for each subject:

- **Left panel (AIC)**: Lavender bars = time-dependent, light bars = constant-β
- **Right panel (BIC)**: Same color scheme
- **Interpretation**: Lower bar = better model fit
- **Subject order**: Same as in the input data

**When to use:** Identify which subjects favor which model and spot outliers with extreme differences.

### model_comparison_deltas.png

Difference plots showing ΔAIC and ΔBIC (constant-β minus time-dependent):

- **ΔAIC panel**: Bar above 0 = time-dependent favored (blue/lavender), below 0 = constant-β favored (light)
- **ΔBIC panel**: Same interpretation
- **Interpretation:** 
  - Positive value → time-dependent model is better
  - Negative value → constant-β model is better
  - Large |Δ| → strong preference; small |Δ| → ambiguous

**When to use:** Quick visual summary of overall model preference across all subjects.

## Model Comparison via AIC/BIC

**Least Squares is the recommended method for formal model comparison** between time-dependent and constant-beta models.

**Why LS for model selection:**
- Provides maximum-likelihood estimates (MLEs) directly
- AIC/BIC computed from the true log-likelihood of the best fit
- Fair comparison: both models fit with identical method and data
- Fast enough to compare many subjects

**How to compare:**
1. Run: `python run_ls.py --data data/example_data.csv --models both`
2. Check outputs: `model_comparison.csv` shows AIC/BIC for each subject and model
3. Lower AIC/BIC indicates preferred model
4. ΔAIC = AIC(constant) − AIC(time_dependent): positive favors time-dependent

**Example interpretation:**
```
subject,model,AIC,BIC,winner
CHID46,time_dependent,59.3,78.5,time_dependent
CHID46,constant_beta,60.1,68.4,
CHID77,time_dependent,52.7,71.9,constant_beta
CHID77,constant_beta,44.5,52.7,
```

In this example:
- CHID46: Time-dependent model fits better (lower AIC)
- CHID77: Constant-beta model fits better
- Overall: model preference varies by subject

**Caution:** Using ABC's AIC/BIC for model selection is not recommended; ABC's rejection-based approach does not provide true likelihoods.

## Troubleshooting

**Issue:** Poor fit despite many starts
- **Cause:** Model structural mismatch or data quality
- **Solution:** Check data format, try time_dependent model (more flexible), compare to ABC results

**Issue:** Optimization fails to converge
- **Cause:** Difficult objective landscape or bounds
- **Solution:** Increase `--max-iter`, use `--opt-method slsqp`, or reduce parameter ranges

**Issue:** Different results from ABC/PL
- **Cause:** LS finds local minimum; ABC/PL more global
- **Solution:** Increase `--n-starts` for broader exploration, or use ABC for posterior uncertainty

**Issue:** AIC/BIC shows opposite trend in LS vs other methods
- **Cause:** Different likelihoods or penalization
- **Solution:** LS uses chi², ABC/PL use explicit likelihoods; trends may differ, both valid

## Tips for Best Results

1. **Run LS first** — it's fast (minutes per subject) and provides initial estimates
2. **Use LS results as warm-starts** for ABC or PL (reduces computation time)
3. **For model comparison**, use LS's AIC/BIC (not ABC's)
4. **Examine residuals** for systematic bias or outliers (suggests model mismatch)
5. **Check convergence flags** — unreliable fits have fit_success=False
6. **Compare both models** (`--models both`) to identify subject-specific preference

## Parameter Ranges (Priors)

These are used to initialize optimization:

### Time-Dependent Model
- β₀: loguniform(10⁻⁸, 10⁻⁴)
- β∞: loguniform(10⁻¹⁰, 10⁻⁵)
- k: uniform(10⁻³, 0.5)
- τ: continuous(1, 30)
- δ: uniform(10⁻², 2)
- p: loguniform(10², 10⁶)
- d: uniform(10⁻³, 0.2)
- c: uniform(5, 50)
- V₀: loguniform(10⁻⁵, 10⁻¹)
- T₀: loguniform(10³, 10⁵)

### Constant-Beta Model
- β₀, δ, p, c, V₀, T₀: Same ranges as above
- d: Fixed at 0.031 (not optimized)
- β∞, k, τ: Not used

## Objective Function Details

**Observation model:** Log-normal (work in log-scale)

**Residual:** r_i = log₁₀(V_obs,i) - log₁₀(V_sim(t_i; θ))

**Objective:** χ² = Σ r_i²

**AIC:** 2k + χ²  (k = number of free parameters)

**BIC:** k·ln(n) + χ²  (n = number of observations)

Lower AIC/BIC indicates better fit relative to complexity.

## Performance Expectations

**Typical runtimes (single subject):**
- Time-dependent: 30–60 seconds (10 params, ~20 time points)
- Constant-beta: 10–30 seconds (6 params)
- With `--n-starts 20`: multiply by 2–3x
- Parallel processing (multiple subjects): ~linear speedup with CPU cores

## References

- Levenberg K (1944). "A method for the solution of certain non-linear problems in least squares." *Q. Appl. Math.* 2(2):164–168.
- Marquardt DW (1963). "An algorithm for least-squares estimation of nonlinear parameters." *J. SIAM* 11(2):431–441.
- Kraft D (1988). "A software package for sequential quadratic programming." Forschungsbericht 88-28, Deutsche Forschungs- und Versuchsanstalt für Luft- und Raumfahrt.

---

**Last Updated:** 2026-07-17
