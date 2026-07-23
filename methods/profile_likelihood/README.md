# Profile Likelihood (PL) Method

## Overview

Profile likelihood analysis identifies confidence intervals and parameter identifiability. It finds the global MLE, then scans each parameter across its prior range while re-optimizing all others. Parameters are classified as identifiable or practically non-identifiable based on profile shape.

**Key feature:** Two centering strategies for grids:
- **Range-centered:** Scan centered at prior midpoint (conservative, exploratory)
- **MLE-centered:** Scan centered at found MLE (tighter, focused)

## How It Works

### Phase 1: Global MLE
Multi-start optimization to find best fit.

### Phase 2: 1D Profile Scans
For each parameter, fix it at grid points and re-optimize others. Record chi² at each point. Compute Δχ² = chi² - chi²_min.

### Phase 3: Confidence Intervals
Find where profile crosses Wilks threshold (Δχ² = 3.84 for 95% CI).
- Finite CI on both sides → identifiable
- Open CI (extends to prior edge) → practically non-identifiable

## Data & Models

Same format and configuration as least squares method. By default, c, V₀,
T₀, I₀ are **fixed** at the paper values in both models (I₀ is always
fixed — with or without any flag).

### Time-Dependent Model
**Free (by default):** β₀, β∞, k, τ, δ, p, d
**Fixed by default:** c, V₀, T₀, I₀ (uses `pl_priors_time_dependent_cV0T0_fixed_v1.json`)

### Constant-Beta Model
**Free (by default):** β₀, δ, p, d
**Fixed:** β∞, k, τ (inactive); c, V₀, T₀, I₀ fixed by default (uses `pl_priors_constant_beta.json`)

### Freeing c/V0/T0, or fixing extra parameters

```bash
# Also estimate c, V0, T0 (in both models). I0 always stays fixed.
python run_pl.py --data ../../data/example_data.csv --free-all

# Pin d at the literature value (Mohri et al. 2001), on top of the default 4
python run_pl.py --data ../../data/example_data.csv --fix d 0.031

# Point at a fully custom priors JSON instead
python run_pl.py --data ../../data/example_data.csv \
  --priors-time-dep my_custom_priors.json
```

- `--free-all` switches to `pl_priors.json` (time-dependent) /
  `pl_priors_constant_beta_free_all.json` (constant-beta), which have
  bounds defined for c, V₀, T₀.
- `--fix NAME VALUE` works with any parameter and is repeatable; combine
  with `--free-all` to free c/V0/T0 but still pin something else.
- Justification for d = 0.031: Mohri et al. (2001); Vaidya et al. (2018, Table 1 median).

## Usage

### Standard Run (Range-Centered)

```bash
python run_pl.py --data ../../data/example_data.csv
```

**Options:**
- `--subjects <ID> [<ID> ...]` : Run subset (or `all`, the default)
- `--models time_dependent constant_beta` : Model choice(s) (default: both)
- `--free-all` : Also estimate c, V0, T0
- `--fix <NAME> <VALUE>` : Pin an extra parameter (repeatable)
- `--n-points 30` : Grid resolution (higher = finer; default 30, not 41)
- `--n-starts 6` : Restarts per profile re-optimization
- `--mle-starts 20` : Multi-start initializations for the global MLE
- `--n-workers <N>` : Parallel worker processes, one (model, subject) job per worker. Default: CPU count − 1
- `--out-dir <path>` : Output directory
- `--no-plots` : Skip PNG generation (CSVs only)

### Parallel Run

`run_pl.py` dispatches every (model, subject) MLE-fit + profile-scan job to
its own worker process when `--n-workers` > 1 (default: CPU count − 1):

```bash
python run_pl.py --data ../../data/example_data.csv --n-workers 8
```

Use `--n-workers 1` to force serial execution (useful for debugging — you
get per-subject progress printed live, which is suppressed in parallel mode
in favor of a `done N/total` line per completed job).

(`run_pl_parallel.py`/`run_pl_parallel_v2.py` were earlier standalone
wrapper scripts that added this same parallelism before it was folded into
`run_pl.py` directly; `--n-workers` on `run_pl.py` is now the supported way
to run PL in parallel.)

### Centering Comparison

Compare range-centered vs MLE-centered strategies:

```bash
python run_pl_centering_comparison.py \
  --data ../../data/example_data.csv \
  --subjects 10066 10203 \
  --n-points 41
```

**Output directories:**
- `range1_original_paper/` : Range-centered (prior middle)
- `range2_mle_centered/` : MLE-centered
- `centering_comparison.csv` : Side-by-side comparison

## Outputs

```
results/profile_likelihood_both_models/
├── time_dependent/
│   ├── 10066/
│   │   ├── mle.csv               (MLE parameter values)
│   │   ├── profile_beta0.csv      (grid values, chi², CIs)
│   │   ├── profile_beta0.png      (curve visualization)
│   │   ├── profile_beta_inf.csv
│   │   ├── profile_beta_inf.png
│   │   └── summary.csv            (all params with 95% CI, identifiability)
│   ├── 10203/
│   │   ├── ...
│   │
│   ├── all_subjects_summary.csv   (concatenated summaries)
│   └── priors_used.json
│
├── constant_beta/
│   └── (similar structure)
│
└── model_comparison.csv           (chi²_min, identifiable count per model)
```

### Profile CSV Columns

```
subject,parameter,value,chi2,delta_chi2,reopt_beta0,reopt_beta_inf,...
10066,beta0,1e-8,125.3,82.8,1.1e-6,8.8e-8,...
...
```

- `value` : Grid point (natural scale)
- `chi2` : Objective value at this point
- `delta_chi2` : χ² - χ²_min (Wilks statistic)
- `reopt_*` : Re-optimized values of other parameters

### Summary CSV Columns

```
subject,model,parameter,mle_value,ci_lower,ci_upper,identifiable
10066,time_dependent,beta0,1.2e-6,8.5e-7,1.8e-6,True
```

- `identifiable` : Both CI bounds finite?
- Open CI shown as `-inf` / `+inf`

## Plots

Each profile_PARAM.png shows:
- **X-axis:** Parameter value (log scale for loguniform)
- **Y-axis:** Δχ² = chi² - chi²_min
- **Curve:** Profile likelihood
- **Horizontal line at 3.84:** Wilks threshold for 95% CI
- **Shaded region:** Confidence interval
- **Vertical line:** MLE value

**Parabolic well** = identifiable; **flat** = non-identifiable

## Tips

1. Use `--list-subjects` to see available PINs
2. Start with `--n-points 21` for testing
3. Check convergence flags in profile CSV
4. Use MLE-centered grids when prior very broad
5. Compare identifiability counts between models

## Confidence Intervals: Wilks Theorem

Δχ² = 1.00 → 68% CI
Δχ² = 3.84 → 95% CI

Uses χ²₁ critical values (1 degree of freedom).

---

**Last Updated:** 2026-07-23
