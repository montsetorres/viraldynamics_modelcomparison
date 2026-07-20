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

Same format and configuration as least squares method.

### Time-Dependent Model
**Free (by default):** β₀, β∞, k, δ, p, d + c, V₀, T₀
**Fixed:** I₀ = 0

### Constant-Beta Model
**Free (by default):** β₀, δ, p, d + c, V₀, T₀
**Fixed:** β∞, k, τ (inactive), I₀ = 0

**Optional: Fix d at 0.031 /day**
Edit `pl_priors_constant_beta.json` to change d from `"role": "free"` to `"role": "fixed", "value": 0.031`
- Justification: Mohri et al. (2001); Vaidya et al. (2018, Table 1 median)
- Reduces constant-beta model to 4 free parameters

## Usage

### Standard Run (Range-Centered)

```bash
python run_pl.py --data ../../data/example_data.csv
```

**Options:**
- `--subjects <ID> [<ID> ...]` : Run subset
- `--models time_dependent | constant_beta` : Model choice
- `--n-points 41` : Grid resolution (higher = finer)
- `--mle-starts 20` : Multi-start initializations for MLE
- `--out-dir <path>` : Output directory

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

**Last Updated:** 2026-07-17
