# Target Cell Turnover Parameter (d): Reference & Options

## Overview

The parameter **d** (target cell turnover rate) is a key biological parameter in the Vaidya viral dynamics model:

**Definition:** Fractional per-capita net turnover rate of uninfected CD4+ T cells (target cells)

**Units:** /day

**Default (free) prior:** uniform(0.001, 0.2) /day

**Optional literature value:** **d = 0.031 /day**

---

## Literature Justification for d = 0.031 /day

### Primary Reference

**Mohri et al. (2001)**
- Study: Measured CD4+ T cell turnover rate in HIV-1 infected individuals
- Method: In vivo deuterated-glucose pulse-chase labeling
- Finding: **Fractional CD4+ T cell replacement rate ≈ 0.031 /day** in untreated HIV-1 infection
- Citation: Mohri H, Perelson AS, Tung K, et al. "Increased turnover of T lymphocytes in HIV-1 infection and its reduction by antiretroviral therapy." *J Exp Med* 1998;187(10):1605–1614.

### Supporting Reference

**Vaidya et al. (2018)**
- Study: Fit the viral dynamics ODE model to HIV-1 infection data
- Result: Median estimated d = 0.032 /day (Table 1)
- Significance: Independent parameter estimation confirms Mohri value
- Reference: "Correlation between anti-gp41 antibodies and virus infectivity decay during primary HIV-1 infection." *J Virol* 92(11):e02075-17

### Rationale

Using **d = 0.031 /day** provides:
1. **Biological grounding:** Direct experimental measurement of CD4+ T cell turnover
2. **Consistency:** Matches independent parameter estimates (Vaidya et al.)
3. **Reduced uncertainty:** Fixes a difficult-to-identify parameter
4. **Improved convergence:** Reduces parameter space dimensionality

---

## Current Defaults (All Four Methods)

As of the current codebase, **c, V₀, T₀, I₀ are fixed at paper values by
default** in ABC, Least Squares, Profile Likelihood, and Morris Screening
alike, and **d is free by default** alongside β₀, δ, p (constant-beta) or
β₀, β∞, k, τ, δ, p (time-dependent). I₀ can never be freed. This section
describes how to additionally fix d on top of that default, using the same
`--fix d 0.031` flag on every method (LS also accepts the `--fix-d`
shorthand).

### Time-Dependent Model
**Free by default (7):** β₀, β∞, k, τ, δ, p, d
**Fixed by default (4):** c, V₀, T₀, I₀

### Constant-Beta Model
**Free by default (4):** β₀, δ, p, d
**Fixed by default (4):** c, V₀, T₀, I₀ (β∞, k, τ not applicable)

Use `--free-all` on any method to also free c, V₀, T₀ (I₀ stays fixed
regardless).

---

## When d is FREE (Default)

By default, **d is estimated from data** in all four methods:

### Least Squares
```bash
python run_ls.py --data ../../data/example_data.csv
```
- d is a free parameter (uniform prior: 0.001 – 0.2 /day)
- Estimated separately for each subject
- Time-dependent model: 7 free params by default (β₀, β∞, k, τ, δ, p, d)
- Constant-beta model: 4 free params by default (β₀, δ, p, d)

### ABC
- d is sampled from prior in both model versions
- Posterior uncertainty quantified
- 7 free params (time-dependent), 4 free params (constant-beta), by default

### Profile Likelihood
- d is profiled (1D confidence interval computed)
- Identifiability assessed from profile shape
- 7 free params (time-dependent), 4 free params (constant-beta), by default

### Morris Screening
- d is one of the screened parameters
- Elementary effects (μ*, σ) computed for it like any other free parameter

---

## When d is FIXED at 0.031 /day

All four methods now share the same mechanism: `--fix d 0.031` (LS also
keeps `--fix-d` as a shorthand for this exact call).

### Least Squares
```bash
python run_ls.py --data ../../data/example_data.csv --fix-d
# equivalent to:
python run_ls.py --data ../../data/example_data.csv --fix d 0.031
```
- d held at 0.031 in both model versions
- Time-dependent → 6 free params; constant-beta → 3 free params
- Better convergence and identifiability
- Output shows "d fixed at 0.031 /day (Mohri et al. 2001)"

### ABC
```bash
python run_abc.py --data ../../data/example_data.csv --fix d 0.031
```
- Removes d from the sampled parameters in both models (via `fixed_extra`,
  not manual edits to `PRIORS`/`FIXED_PARAMS` in the pipeline files)
- Reduces sampling space; faster posterior inference
- Time-dependent → 6 free params; constant-beta → 3 free params

### Profile Likelihood
```bash
python run_pl.py --data ../../data/example_data.csv --fix d 0.031
```
- Passed through to `ModelSpec.from_json(..., overrides={"fix": {"d": 0.031}})`
- No profile scan for d; improves other parameters' identifiability
- Time-dependent → 6 free params (profiled); constant-beta → 3 free params (profiled)

### Morris Screening
```bash
python run_morris.py --fix d 0.031
```
- Drops d from the screened parameter set and pins it at 0.031
- Time-dependent → 6 screened params; constant-beta → 3 screened params

---

## Parameter Space Summary

### Default (d FREE, c/V0/T0 FIXED)

| Method | Time-Dependent | Constant-Beta |
|--------|---|---|
| LS | 7 free (β₀, β∞, k, τ, δ, p, d) | 4 free (β₀, δ, p, d) |
| ABC | 7 free (β₀, β∞, k, τ-grid, δ, p, d) | 4 free (β₀, δ, p, d) |
| PL | 7 free (profiled) | 4 free (profiled) |
| Morris | 7 screened | 4 screened |

### With `--fix d 0.031` (c/V0/T0 still fixed)

| Method | Time-Dependent | Constant-Beta |
|--------|---|---|
| LS | 6 free | 3 free |
| ABC | 6 free | 3 free |
| PL | 6 free (profiled) | 3 free (profiled) |
| Morris | 6 screened | 3 screened |

### With `--free-all` (c/V0/T0 also freed, d still free)

| Method | Time-Dependent | Constant-Beta |
|--------|---|---|
| LS | 10 free | 7 free |
| ABC | 10 free | 7 free |
| PL | 10 free (profiled) | 7 free (profiled) |
| Morris | 10 screened | 7 screened |

`--free-all` and `--fix d 0.031` can be combined on any method (frees
c/V0/T0 while still pinning d), giving 9 free/screened (time-dependent) or
6 free/screened (constant-beta).

---

## Recommendations

### Use d FREE (default) when:
- Exploring subject-specific variation in CD4+ turnover
- Assessing parameter identifiability
- Maximum likelihood inference without assumptions
- Comparing to other studies that estimate d

### Use d FIXED (`--fix d 0.031` / `--fix-d`) when:
- Constraining parameter space for numerical stability
- Focusing on infectivity parameters (β₀, β∞, k)
- Running sensitivity analyses
- Comparing with older analyses that fixed d

---

## Technical Details

### Why d is Hard to Identify

1. **Slow dynamics:** CD4+ turnover timescale (~30 days) is much longer than viral dynamics (~1 day)
2. **Limited observability:** Viral load data primarily constrains faster viral dynamics
3. **Parameter coupling:** d affects equilibrium T cell count, but near-equilibrium data provides weak constraints
4. **Flat likelihood:** Chi-square landscape often shallow in d dimension

### How Fixing d Helps

- Eliminates weak dimension from optimization
- Improves convergence for other parameters
- Tightens confidence intervals on β₀, β∞, k, δ, p
- Reduces overfitting risk

### Cost of Fixing d

- Assumes literature value is correct (can test via sensitivity analysis)
- May mask subject-specific variation
- Loses uncertainty quantification for d

---

## References

1. **Mohri H, Perelson AS, Tung K, et al.** (2001). "Increased turnover of T lymphocytes in HIV-1 infection and its reduction by antiretroviral therapy." *J Exp Med* 187(10):1605–1614.
   - DOI: 10.1084/jem.187.10.1605
   - Measured CD4+ turnover via deuterated-glucose labeling
   - Key finding: ~0.031 /day in untreated infection

2. **Vaidya NK, Ribeiro RM, Miller CJ, Perelson AS** (2018). "Correlation between anti-gp41 antibodies and virus infectivity decay during primary HIV-1 infection." *J Virol* 92(11):e02075-17.
   - DOI: 10.1128/JVI.02075-17
   - Parameter estimation from acute HIV-1 infection data
   - Table 1 median d = 0.032 /day

3. **Perelson AS, Neumann AU, Markowitz M, et al.** (1996). "HIV-1 dynamics in vivo: Virion clearance rate, infected cell life-span, and viral generation time." *Science* 271(5255):1582–1586.
   - DOI: 10.1126/science.271.5255.1582
   - Foundational viral dynamics model

---

**Last Updated:** 2026-07-23
