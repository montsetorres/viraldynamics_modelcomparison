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

## When d is FREE (Default)

By default, **d is estimated from data** in all three methods:

### Least Squares
```bash
python run_ls.py --data ../../data/example_data.csv
```
- d is free parameter (uniform prior: 0.001 – 0.2 /day)
- Estimated separately for each subject
- Time-dependent model: 10 free params (includes d, c, V₀, T₀)
- Constant-beta model: 7 free params (includes d, c, V₀, T₀)

### ABC
- d is sampled from prior in both model versions
- Posterior uncertainty quantified
- 6 free params (time-dependent), 4 free params (constant-beta)

### Profile Likelihood
- d is profiled (1D confidence interval computed)
- Identifiability assessed from profile shape
- Can switch to fixed via JSON configuration

---

## When d is FIXED at 0.031 /day

### Least Squares
```bash
python run_ls.py --data ../../data/example_data.csv --fix-d
```
- d held at 0.031 in both model versions
- Reduces dimensionality: LS constant-beta → 6 free params
- Better convergence and identifiability
- Output shows "d fixed at 0.031 /day (Mohri et al. 2001)"

### ABC
Edit `abc_pipeline.py` and `abc_pipeline_constant.py`:
```python
# Remove d from PRIORS dict, or set to fixed value
```
- Reduces sampling space
- Faster posterior inference

### Profile Likelihood
Edit `pl_priors.json` (time-dependent) and `pl_priors_constant_beta.json`:
```json
"d": { "role": "fixed", "value": 0.031 }
```
- No profile scan for d
- Improves other parameter identifiability
- Constant-beta model → 4 free parameters

---

## Parameter Space Summary

### Default (d FREE)

| Method | Time-Dependent | Constant-Beta |
|--------|---|---|
| LS | 10 free (d, c, V₀, T₀ + β₀, β∞, k, τ, δ, p) | 7 free (d, c, V₀, T₀ + β₀, δ, p) |
| ABC | 6 free (d + β₀, β∞, k, δ, p; τ grid-searched) | 4 free (d + β₀, δ, p) |
| PL | 10 free (d, c, V₀, T₀ + others; profiled) | 7 free (d, c, V₀, T₀ + others; profiled) |

### With --fix-d / d FIXED = 0.031

| Method | Time-Dependent | Constant-Beta |
|--------|---|---|
| LS | 9 free | 6 free |
| ABC | 5 free | 3 free |
| PL | 9 free (profiled) | 4 free (profiled) |

---

## Recommendations

### Use d FREE (default) when:
- Exploring subject-specific variation in CD4+ turnover
- Assessing parameter identifiability
- Maximum likelihood inference without assumptions
- Comparing to other studies that estimate d

### Use d FIXED (--fix-d or manual config) when:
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

**Last Updated:** 2026-07-20
