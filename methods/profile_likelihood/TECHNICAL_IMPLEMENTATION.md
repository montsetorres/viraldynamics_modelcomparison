# Profile Likelihood: Technical Implementation Guide

## Overview

This document details the complete implementation of profile likelihood analysis in this project, including the optimization strategy, objective function, likelihood computation, and multi-start initialization.

---

## 1. Likelihood Model & Objective Function

### 1.1 Observation Model

**Assumption:** Log-normal observation error on viral load.

The observed log₁₀ viral load at time tᵢ is:
```
log₁₀ V_obs(tᵢ) = log₁₀ V_true(tᵢ) + εᵢ

where εᵢ ~ N(0, σ²)
```

**σ (sigma):** Fixed standard deviation on log₁₀ scale (default: 0.3)
- Represents ±0.3 log₁₀ = ±30% relative error on linear scale
- Specified in JSON priors file under "sigma_log10"
- Same for all subjects and all models

### 1.2 Chi-Square Objective Function

**Negative-twice-log-likelihood:**
```
χ²(θ) = -2 log L(θ) = Σᵢ (log₁₀ V_model(tᵢ; θ) - log₁₀ V_obs(tᵢ))² / σ²

where:
  θ = parameter vector (free + fixed)
  V_model(tᵢ; θ) = simulated viral load from ODE at time tᵢ
  Σᵢ = sum over all n observations
  σ = fixed observation standard deviation
```

**Implementation:** File `pl_likelihood.py`, function `chi2()`

```python
resid = v_pred - subject.v_log10          # residuals in log10 space
sigma = spec.sigma_log10                  # ~0.3
chi2 = np.sum(resid ** 2) / (sigma ** 2)
```

**Key properties:**
- Only differences in χ² matter (constant offset ignored)
- Minimizing χ² ≡ maximizing likelihood
- χ² scales residuals by 1/σ² (smaller σ → larger χ²)

### 1.3 Penalty Function

For infeasible or failed simulations:
```python
PENALTY = 1e12  # Large but finite
```

**Applied when:**
- Hard constraint violated (e.g., β∞ < β₀)
- ODE solver fails or produces non-finite output
- Parameter out of prior bounds

**Why finite, not ∞:**
- Allows optimizer to "escape" infeasibility via gradient descent
- Prevents NaN/Inf propagation
- Satisfies optimizers expecting real-valued functions

---

## 2. Global MLE Search

### 2.1 Multi-Start Strategy

**Goal:** Find global maximum-likelihood estimate (MLE)

**Method:** Multi-start bounded optimization with optional polish

```
fit_mle(subject, spec, n_starts=12):
  1. Generate n_starts random starting points from prior
  2. For each start:
     - Run bounded L-BFGS-B optimization
     - Optional: Polish with Nelder-Mead simplex
  3. Return: Result with lowest χ²
```

**File:** `pl_optimizer.py`, function `fit_mle()`

### 2.2 Optimizer Details

**Primary:** L-BFGS-B (scipy.optimize.minimize with method='L-BFGS-B')

```python
result = minimize(
    fun=objective,           # χ² function
    x0=start,                # Initial guess
    method='L-BFGS-B',       # Bounded quasi-Newton
    bounds=list(zip(lo, hi)) # Prior bounds as hard constraints
    options={'maxiter': 300, 'ftol': 1e-10}
)
```

**Fallback:** Nelder-Mead simplex (pure NumPy, no scipy)
- More robust but slower
- Bounded via clipping: `x = clip(x, lo, hi)`

**Polish (optional):** Nelder-Mead refines L-BFGS-B result
- Catches local minima missed by quasi-Newton
- Max 400 iterations, tolerance 1e-8

### 2.3 Parameter Space Transformation

**Raw parameters (natural space):**
- β₀, β∞, p, c, V₀, T₀: Loguniform → stored as log₁₀
- k, δ, d, τ: Uniform → stored as-is

**Optimizer space (transformed):**
- Loguniform params: x = log₁₀(θ)
- Uniform params: x = θ (identity)

**Why transform?**
- Loguniform params span many orders of magnitude
- Log-scale makes bounds symmetric in transformed space
- Improves conditioning of optimization problem
- Priors become simple box constraints: [log₁₀(lower), log₁₀(upper)]

**Transformation functions:** `pl_config.py`
```python
spec.to_opt(name, theta_natural) → x_optimizer
spec.from_opt(name, x_optimizer) → theta_natural
```

### 2.4 Constraints

**Hard constraints enforced during optimization:**

```python
# Example: β∞ < β₀ (infectivity decay)
if beta_inf >= beta0:
    return PENALTY  # Infeasible
```

**Constraints by model:**

**Time-Dependent:**
- β∞ < β₀ (infectivity must decay from β₀)
- All parameters in prior bounds

**Constant-Beta:**
- No special constraints (β∞, k, τ ignored)
- All parameters in prior bounds

---

## 3. Profile Likelihood: One-at-a-Time Scanning

### 3.1 Algorithm Overview

**For each parameter θⱼ:**

```
1. Create grid of n_points values spanning [θⱼ_lower, θⱼ_upper]
2. For each grid value θⱼ_grid:
   a. Clamp θⱼ = θⱼ_grid (fixed)
   b. Re-optimize all other parameters
   c. Record: χ²_profile(θⱼ_grid) and re-optimized parameter values
3. Baseline against global MLE
4. Compute Δχ² = χ²_profile - χ²_MLE
5. Find CI bounds where profile crosses Wilks threshold
```

**File:** `pl_profile.py`, function `profile_parameter()`

### 3.2 Grid Construction

**For loguniform parameters (β₀, β∞, p, c, V₀, T₀):**
```python
# Log-uniform spacing
lo_log = log10(lower)
hi_log = log10(upper)
grid_log = linspace(lo_log, hi_log, n_points)
grid = 10^grid_log
```

**For uniform parameters (k, δ, d, τ):**
```python
# Linear spacing
grid = linspace(lower, upper, n_points)
```

**Default:** n_points = 41 (21 for quick testing, 61 for publication)

### 3.3 Warm-Starting Strategy

**Key:** Reuse previous solution as next initialization

```
Anchor point (at MLE):
  res = reoptimize(θⱼ = grid[MLE_index], x0 = MLE)

Sweep upward (grid[MLE_index+1] to grid[n_points-1]):
  for i = MLE_index+1 to n_points-1:
    res = reoptimize(θⱼ = grid[i], x0 = res_from_grid[i-1])
    
Sweep downward (grid[MLE_index-1] to grid[0]):
  for i = MLE_index-1 to 0:
    res = reoptimize(θⱼ = grid[i], x0 = res_from_grid[i+1])
```

**Benefits:**
- Smoother parameter paths (functional relations)
- Faster convergence (closer start points)
- Avoids jumping between local minima
- ~20-30% speedup over independent optimizations

### 3.4 Re-Optimization at Each Grid Point

**Function:** `reoptimize(subject, spec, fixed_param_name, fixed_param_value, x0, ...)`

```python
def reoptimize(...):
    """
    Minimize chi2 with one parameter fixed, warm-starting from x0.
    
    Returns OptResult with:
      - chi2: minimum chi-squared at this grid point
      - theta: re-optimized values of free parameters
      - x: optimizer-space vector for warm-starting next point
    """
```

**Reduced optimization:**
- n_starts: 3 (reduced from MLE's 12; warm-start helps)
- Starts include the warm-start point x0 as first initialization
- L-BFGS-B + optional Nelder-Mead polish

### 3.5 Functional Relations

**Output:** For each parameter in the profile, record how ALL other parameters re-optimize

**Example:** Profiling β₀
```
β₀ = 1e-6  →  Δχ² = 2.3,  β∞ = 3.2e-8,  k = 0.12,  δ = 0.85, ...
β₀ = 2e-6  →  Δχ² = 0.8,  β∞ = 3.1e-8,  k = 0.11,  δ = 0.84, ...
β₀ = 5e-6  →  Δχ² = 0.2,  β∞ = 3.0e-8,  k = 0.10,  δ = 0.83, ...  ← MLE
...
```

**Stored in:** CSV output, `reopt_*` columns

**Use:** Understand parameter relationships and correlations

---

## 4. Confidence Intervals & Identifiability

### 4.1 Wilks Theorem

**Chi-squared difference follows χ²₁ distribution:**
```
Δχ² = χ²_profile(θⱼ) - χ²_MLE ~ χ²₁ (asymptotically)
```

**Critical values:**
```
68% CI:  Δχ² = 1.00  (1 std dev from MLE)
95% CI:  Δχ² = 3.84  (1.96 std dev from MLE)
```

**CI calculation:**
```python
# Find where profile crosses threshold on each side of MLE
for i in range(anchor, len(grid)):
    if delta_chi2[i-1] <= threshold < delta_chi2[i]:
        upper = interpolate(grid[i-1], grid[i],
                           delta_chi2[i-1], delta_chi2[i],
                           threshold)

for i in range(anchor, 0, -1):
    if delta_chi2[i+1] <= threshold < delta_chi2[i]:
        lower = interpolate(grid[i+1], grid[i],
                           delta_chi2[i+1], delta_chi2[i],
                           threshold)
```

**File:** `pl_profile.py`, function `_confidence_interval()`

### 4.2 Identifiability Classification

**Identifiable (parabolic well):**
- Profile dips below threshold on BOTH sides
- Finite confidence interval
- Λ-shaped profile shape
- Example: β₀ usually identifiable

**Practically Non-Identifiable (flat profile):**
- Profile stays ABOVE threshold at one or both edges
- Open confidence interval (extends to ±∞)
- Parameter estimate unreliable
- Example: d often non-identifiable with limited data

**Classification logic:**
```python
identifiable = (np.isfinite(ci_lower) and np.isfinite(ci_upper))
```

### 4.3 Baseline Adjustment

**Protection against profile dipping below global MLE:**

```python
baseline = min(mle.chi2, nanmin(profile_chi2))
delta = profile_chi2 - baseline

# Numerical noise near MLE may produce Δχ² < 0
# Clip to 0 for stability (already nearly optimal)
delta = where((delta < 0) & (delta >= -0.01), 0.0, delta)
```

---

## 5. Centering Strategies

### 5.1 Range-Centered (Default: `run_pl.py`)

**Grid spans full prior range, centered at prior midpoint:**

```python
# Loguniform parameter (β₀)
lower_log = log10(1e-8)    # prior lower
upper_log = log10(1e-4)    # prior upper
center_log = (lower_log + upper_log) / 2
grid_log = linspace(lower_log, upper_log, n_points)

# Uniform parameter (k)
lower = 1e-3
upper = 0.5
center = (lower + upper) / 2
grid = linspace(lower, upper, n_points)
```

**Advantage:** Conservative, includes full prior support
**Disadvantage:** May explore low-probability regions far from MLE

### 5.2 MLE-Centered (Optional: `run_pl_centering_comparison.py`)

**Grid spans same width as range-centered, but re-centered at MLE:**

```python
# Original width (from range-centered)
width = upper - lower

# Re-center around MLE
center = mle_value
lower_new = center - width/2
upper_new = center + width/2

# Clip to maintain parameter bounds
lower_new = max(lower_new, param_lower_bound)
upper_new = min(upper_new, param_upper_bound)

grid = linspace(lower_new, upper_new, n_points)
```

**Advantage:** Focused on high-probability region, faster
**Disadvantage:** May miss alternative modes if MLE off-center

### 5.3 Comparison Output

**`run_pl_centering_comparison.py` produces:**

```
results/
├── range1_original_paper/          (range-centered)
│   ├── <PIN>/
│   │   ├── profile_beta0.csv       (full grid)
│   │   ├── summary.csv             (full-range CIs)
│   └── ...
│
├── range2_mle_centered/            (MLE-centered)
│   ├── <PIN>/
│   │   ├── profile_beta0.csv       (narrower grid)
│   │   ├── summary.csv             (tighter CIs near MLE)
│   └── ...
│
└── centering_comparison.csv        (side-by-side CI widths)
```

---

## 6. Multiple Starting Values: Details

### 6.1 MLE Search (Global Optimization)

**Number of starts:** `mle_starts` (default: 20)

**Initialization:**
```python
rng = np.random.default_rng(seed)

# n_starts random samples from prior
starts = []
for i in range(n_starts):
    start_natural = {}
    for name in free_param_names:
        dist, lo, hi = priors[name]
        if dist == "loguniform":
            x = rng.uniform(log10(lo), log10(hi))
            start_natural[name] = 10**x
        else:  # uniform
            start_natural[name] = rng.uniform(lo, hi)
    starts.append(start_natural)
```

**Converts to optimizer space and optimizes each:**
```python
x_opt = [spec.to_opt(name, start[name]) for name in free_names]
result = L-BFGS-B(objective, x0=x_opt, bounds=bounds)
```

**File:** `pl_optimizer.py`, function `fit_mle()`

### 6.2 Profile Re-Optimization (Local Optimization)

**Number of starts per grid point:** `n_starts` (default: 3)

**Includes:**
1. Warm-start from previous grid point (highest priority)
2. 1-2 random restarts from prior

```python
starts = [x0_warm]  # Previous grid point's solution
for i in range(n_starts - 1):
    # Random sample from prior (same as MLE, but fewer)
    start_natural = sample_from_prior(seed + i)
    starts.append(spec.to_opt(start_natural))

# Optimize from each start, keep best
for start in starts:
    result = L-BFGS-B(objective, x0=start, bounds=bounds)
    if result.chi2 < best_chi2:
        best_result = result
```

**Why fewer starts?**
- Warm-start is excellent (already on ridge of best fit)
- Extra starts add minimal improvement
- Reduces computation ~3× while maintaining accuracy

### 6.3 Seed Management

**For reproducibility:**
```python
# MLE search
seed_mle = 0

# Profile sweep, grid point i
seed_up = seed + i           # Upward sweep
seed_down = seed + 1000 + i  # Downward sweep (avoid collision)
```

**Effect of seed:**
- Same seed → exact same results (deterministic after initialization)
- Different seed → slight variations due to random starts
- High-quality profiles don't depend heavily on seed (multiple starts help)

---

## 7. Input/Output Specification

### 7.1 Inputs

**ModelSpec (from JSON priors):**
```json
{
  "parameters": {
    "beta0": {
      "role": "free",
      "distribution": "loguniform",
      "lower": 1e-8,
      "upper": 1e-4
    },
    "c": {
      "role": "fixed",
      "value": 23.0
    }
  },
  "model": {
    "sigma_log10": 0.3,
    "ci_levels": {"68": 1.0, "95": 3.84}
  }
}
```

**SubjectData:**
```python
SubjectData(
    subject_id="10066",
    t=array([1, 4, 8, 11, ...]),         # observation times
    v_log10=array([4.76, 5.83, ...])     # log10 viral loads
)
```

### 7.2 Outputs

**mle.csv:**
```
subject,model,beta0,beta_inf,k,delta,p,d,c,V0,T0,chi2_min
10066,time_dependent,1.2e-6,8.5e-8,0.18,0.82,4.5e4,0.031,23.0,1e-3,1e4,42.5
```

**profile_PARAM.csv:**
```
value,chi2,delta_chi2,reopt_beta0,reopt_beta_inf,reopt_k,...
1e-8,125.3,82.8,1.1e-6,8.8e-8,0.19,...
1.5e-8,98.5,56.0,1.15e-6,8.9e-8,0.18,...
...
1.2e-6,42.5,0.0,1.2e-6,8.5e-8,0.18,...  ← MLE
...
1e-4,145.7,103.2,1.3e-6,8.2e-8,0.17,...
```

**summary.csv:**
```
parameter,mle_value,ci_lower_95,ci_upper_95,identifiable
beta0,1.2e-6,8.5e-7,1.8e-6,True
beta_inf,8.5e-8,-inf,2.3e-7,False
k,0.18,0.08,0.35,True
...
```

---

## 8. Mathematical Foundation

### 8.1 Profile Likelihood Definition

```
L_p(θⱼ) = max_θ₋ⱼ L(θⱼ, θ₋ⱼ | data)

where:
  θⱼ = parameter of interest (fixed at current value)
  θ₋ⱼ = all other parameters (optimized)
  L(...) = likelihood function
```

**Equivalent:**
```
χ²_p(θⱼ) = min_θ₋ⱼ χ²(θⱼ, θ₋ⱼ)
```

### 8.2 Likelihood Ratio Test

**Null hypothesis:** Parameter has value θⱼ

**Test statistic:**
```
LRT = -2 [log L_p(θⱼ) - log L_MLE]
    = χ²_p(θⱼ) - χ²_MLE
    ~ χ²₁ (under H₀)
```

**Rejection region (95% CI):**
```
P(LRT > 3.84 | H₀) = 0.05

So θⱼ is in 95% CI ⟺ χ²_p(θⱼ) - χ²_MLE < 3.84
```

---

## 9. Performance Notes

### 9.1 Computation Time

**Typical per-subject (4-core system):**

| Phase | Time |
|-------|------|
| MLE search (20 starts) | 20-40 sec |
| Single parameter profile (41 points) | 10-20 sec |
| All 7 parameters | 70-140 sec |
| **Total (1 subject)** | ~2-3 minutes |

**Scaling:**
- Doubles with n_points (grid resolution)
- Halves with fewer mle_starts
- Linear with number of subjects (with parallelization)

### 9.2 Memory Usage

**Per-worker:** ~150 MB
- ODE solver cached
- Profile grid and results
- Temporary arrays during optimization

---

## 10. Key References & Assumptions

### 10.1 Statistical Model

- **Observation model:** Gaussian on log-scale (log-normal on linear scale)
- **σ (0.3 log₁₀):** Literature estimate or fit from external data
- **Likelihood ratio statistic:** Wilks theorem (asymptotic)

### 10.2 Numerical Methods

- **Optimizer:** L-BFGS-B (bounded quasi-Newton)
- **Fallback:** Nelder-Mead simplex
- **Grid:** Log-spaced for loguniform, linear for uniform
- **Interpolation:** Linear between grid points for CI crossings

### 10.3 Constraints

- **Parameter bounds:** Hard box constraints (prior intervals)
- **Model constraints:** Checked in objective function
- **Infeasibility penalty:** 1e12 (large but finite)

---

## 11. Troubleshooting & Validation

### 11.1 Debugging Checklist

**MLE not converging:**
- Increase `--mle-starts 40` (more exploration)
- Check data format (LogVL should be log₁₀)
- Verify model constraints (β∞ < β₀?)
- Check solver: use `use_scipy=False` to debug ODE

**Profile has gaps or NaNs:**
- Simulation failed at some grid points (ODE blow-up)
- Try reducing grid range or n_points
- Check for parameters approaching boundaries

**CIs very wide or open:**
- Parameter is non-identifiable (expected for many params)
- Need more/better data or tighter priors
- Check if profile shape is parabolic

### 11.2 Validation

**Sanity checks:**
1. MLE χ² < any profile χ² (by definition)
2. CIs symmetric around MLE for well-identified params
3. ✓ parameters have finite, tight CIs
4. χ non-identifiable have open intervals

---

**File Locations:**
- Likelihood: `pl_likelihood.py`
- Optimizer: `pl_optimizer.py`
- Profiler: `pl_profile.py`
- Config: `pl_config.py`
- Runner: `run_pl.py`
- Comparison: `run_pl_centering_comparison.py`

---

**Last Updated:** 2026-07-17
