# Data Cleaning & Preprocessing Rules

## Overview

This document describes data cleaning and preprocessing procedures for the Vaidya viral dynamics analysis.

---

## 1. Data Source

**Example Data:** `data/example_data.csv`

**Origin:** Vaidya et al. (2018) experimental data
- **Reference:** Vaidya NK, Ribeiro RM, Miller CJ, Perelson AS. (2018). "Correlation between anti-gp41 antibodies and virus infectivity decay during primary HIV-1 infection." *J Virol* 92(11):e02075-17. DOI: 10.1128/JVI.02075-17
- **Subjects:** CHID08, CHID32, CHID40, CHID46, CHID77, CHID79 (6 subjects from the paper)
- **Observations:** Viral load measurements (log₁₀ copies/ml) at multiple timepoints post-infection
- **Format:** PIN (patient ID), time (days post-infection), LogVL (log₁₀ copies/ml)

---

## 2. Data Format Requirements

### 2.1 CSV Structure

```
PIN,time,LogVL
CHID46,13,4.0378
CHID46,16,5.0338
CHID46,20,5.9031
...
```

**Columns:**
- **PIN:** Patient identifier (string, can be numeric or alphanumeric)
- **time:** Days post-infection (numeric, ≥ 0)
- **LogVL:** log₁₀(viral load in copies/ml) (numeric, typically 1-8)

**Column names:**
- Case-insensitive matching
- Exact spelling not required (system auto-detects)
- Examples: "PIN", "pin", "ID", "id", "LogVL", "logvl", "log10vl"

**Separator:**
- Auto-detected: comma, tab, semicolon, space
- No manual specification needed

### 2.2 Data Types

| Column | Type | Range | Notes |
|--------|------|-------|-------|
| PIN | string | any | Subject identifier |
| time | numeric | [0, ∞) | Days post-infection |
| LogVL | numeric | [0, 10] | log₁₀(copies/ml) |

---

## 3. Data Cleaning Rules

### 3.1 Missing Data Handling

**Rule:** Drop observations with missing (NaN) values

```
Before:
  PIN=10066, time=8, LogVL=6.26
  PIN=10066, time=11, LogVL=NaN        ← DROP
  PIN=10066, time=15, LogVL=6.76

After:
  PIN=10066, time=8, LogVL=6.26
  PIN=10066, time=15, LogVL=6.76
```

**Rationale:** Likelihood computation requires complete data; NaNs propagate

---

### 3.2 Time Ordering & Duplicates

**Rule:** Sort by time within each subject; remove exact duplicates

```
Before:
  PIN=10066, time=15, LogVL=6.76
  PIN=10066, time=8, LogVL=6.26
  PIN=10066, time=8, LogVL=6.26      ← DUPLICATE

After (sorted, unique):
  PIN=10066, time=8, LogVL=6.26
  PIN=10066, time=15, LogVL=6.76
```

**Rationale:** 
- ODE solver requires non-decreasing time points
- Duplicates don't add information

---

### 3.3 Last-Nadir Filtering with 90-Day Hard Cutoff

**Rule:** Keep data up to the LAST LOCAL MINIMUM in the VL trajectory after the acute-phase peak. If no local minimum found, apply hard cutoff at 90 days.

**Algorithm:**

```
For each subject:
  1. Find acute-phase peak: peak_idx = argmax(LogVL)
  
  2. Scan forward from peak, collecting ALL local minima
     Local minimum at index i: LogVL[i] ≤ LogVL[i-1] AND LogVL[i] ≤ LogVL[i+1]
  
  3. If local minima found:
     - cutoff_time = time at LAST (rightmost) local minimum
     - Keep all observations up to and including cutoff_time
     - Flag: nadir_found = True
  
  4. If NO local minima found:
     - Hard cutoff: cutoff_time = 90 days
     - Keep all observations where time ≤ 90 days
     - Flag: nadir_found = False
  
  5. Report: nadir_found status, observations kept vs removed
```

**Example 1: Clear nadir with local minimum**

```
Original data:
  time: [1, 4, 8, 11, 15, 22, 25, 29, 34, 57, 85, 135]
  LogVL: [4.76, 5.83, 6.26, 7.51, 6.76, 5.61, 5.14, 4.78, 4.29, 3.83, 4.0, 3.5]

Step 1: Find peak
  Max LogVL = 7.51 at time = 11 days (peak_idx = 3)

Step 2: Scan forward from peak for local minima
  Index 4: LogVL[4]=6.76  > LogVL[3]=7.51? No, skip
  Index 5: LogVL[5]=5.61  < LogVL[4]=6.76? Yes  < LogVL[6]=5.14? No, skip
  Index 6: LogVL[6]=5.14  < LogVL[5]=5.61? Yes  < LogVL[7]=4.78? No, skip
  Index 7: LogVL[7]=4.78  < LogVL[6]=5.14? Yes  < LogVL[8]=4.29? No, skip
  Index 8: LogVL[8]=4.29  < LogVL[7]=4.78? Yes  < LogVL[9]=3.83? No, skip
  Index 9: LogVL[9]=3.83  < LogVL[8]=4.29? Yes  < LogVL[10]=4.0? Yes ✓ LOCAL MINIMUM
  Index 10: LogVL[10]=4.0 < LogVL[9]=3.83? No, skip

Step 3: Local minima found
  Last local minimum at index 9: time = 57 days
  cutoff_time = 57 days
  nadir_found = True

Step 4: Filter
  Keep: all observations ≤ 57 days
  Result: [1, 4, 8, 11, 15, 22, 25, 29, 34, 57] (10 observations)
  Remove: [85, 135] (2 observations)
```

**Example 2: No local minimum - use hard cutoff**

```
Original data (monotonic decline after peak):
  time: [1, 4, 8, 11, 15, 22, 25, 29, 34, 57, 85, 135]
  LogVL: [6.26, 5.83, 4.76, 5.51, 6.76, 5.61, 5.14, 4.78, 4.29, 3.83, 3.5, 3.2]

Step 1: Find peak
  Max LogVL = 6.76 at time = 15 days (peak_idx = 4)

Step 2: Scan forward from peak
  Index 5: LogVL[5]=5.61 < LogVL[4]=6.76? Yes  < LogVL[6]=5.14? No, skip
  Index 6: LogVL[6]=5.14 < LogVL[5]=5.61? Yes  < LogVL[7]=4.78? No, skip
  ... (monotonically decreasing, no local minima)

Step 3: No local minima found
  Use hard cutoff: cutoff_time = 90 days
  nadir_found = False

Step 4: Filter
  Keep: all observations ≤ 90 days
  Result: [1, 4, 8, 11, 15, 22, 25, 29, 34, 57, 85] (11 observations)
  Remove: [135] (1 observation)
```

**Rationale:**
- Last local minimum marks end of acute-phase decline
- Multiple nadirs possible (noise, clinical fluctuations)
- 90-day hard cutoff for subjects without clear nadir
- Removes chronic-phase data (not relevant for acute-phase model)
- Captures full acute-to-chronic transition window

**Implementation:**
```python
def find_last_local_minimum(v):
    """Find index of last local minimum after peak."""
    peak_idx = np.argmax(v)  # acute-phase peak
    
    nadirs = []
    for i in range(peak_idx + 1, len(v) - 1):
        # Local minimum: v[i] <= v[i-1] AND v[i] <= v[i+1]
        if v[i] <= v[i - 1] and v[i] <= v[i + 1]:
            nadirs.append(i)
    
    return nadirs[-1] if nadirs else None  # last (rightmost) nadir

def clean_by_last_nadir_90day(df, fallback_days=90):
    """Filter data using last local minimum, with 90-day hard cutoff."""
    results = []
    cutoff_log = []
    
    for subject_id, group in df.groupby('PIN'):
        group = group.sort_values('time').reset_index(drop=True)
        t = group['time'].values
        v = group['LogVL'].values
        
        # Find last local minimum
        nadir_idx = find_last_local_minimum(v)
        
        if nadir_idx is not None:
            # Nadir found
            time_cutoff = t[nadir_idx]
            nadir_found = True
        else:
            # No nadir - use hard cutoff
            time_cutoff = fallback_days
            nadir_found = False
        
        # Filter
        filtered = group[group['time'] <= time_cutoff]
        results.append(filtered)
        
        # Log
        cutoff_log.append({
            'PIN': subject_id,
            'total_points': len(group),
            'kept_points': len(filtered),
            'cut_day': time_cutoff,
            'nadir_found': nadir_found,
        })
    
    return pd.concat(results), pd.DataFrame(cutoff_log)
```

---

### 3.4 Minimum Observations Per Subject

**Rule:** Require at least 4 observations per subject (after all other cleaning)

**Rationale:**
- 4 points needed for meaningful ODE fitting
- Provides adequate resolution for identifying temporal patterns
- Prevents under-determined problems in optimization
- Applied both before cutoff (filtering subjects with < 4 initial points)
  AND after cutoff (removing subjects where cutoff leaves < 4 points)

```python
def filter_min_observations(df, min_n=4):
    """Remove subjects with too few observations."""
    counts = df.groupby('PIN').size()
    keep = counts[counts >= min_n].index
    n_removed = len(counts) - len(keep)
    if n_removed > 0:
        print(f"Dropped {n_removed} subject(s) with < {min_n} observations")
    return df[df['PIN'].isin(keep)]
```

---

### 3.5 LogVL Validity

**Rule:** LogVL must be numeric and finite (not NaN, ±Inf)

```python
def validate_logvl(df):
    """Check LogVL is valid."""
    invalid = ~df['LogVL'].apply(lambda x: isinstance(x, (int, float)) and np.isfinite(x))
    if invalid.any():
        print(f"Warning: {invalid.sum()} invalid LogVL values")
        return df[~invalid]
    return df
```

**Typical range:** LogVL ∈ [1, 8]
- < 1: Detection limit issues
- > 8: Data quality concerns (>10⁸ copies/ml unusual)

---

### 3.6 Time Validity

**Rule:** time ≥ 0 (non-negative, time flows forward)

```python
def validate_time(df):
    """Check time is non-negative."""
    invalid = df['time'] < 0
    if invalid.any():
        print(f"Warning: {invalid.sum()} negative time values")
        return df[~invalid]
    return df
```

---

## 4. Complete Cleaning Pipeline

```python
def clean_data(df, nadir_cutoff_days=90, min_obs=3, verbose=True):
    """
    Apply all data cleaning rules.
    
    Args:
        df: DataFrame with PIN, time, LogVL columns
        nadir_cutoff_days: Days after nadir to include
        min_obs: Minimum observations per subject
        verbose: Print cleaning report
    
    Returns:
        Cleaned DataFrame
    """
    n_orig = len(df)
    
    # 1. Remove missing values
    df = df.dropna(subset=['PIN', 'time', 'LogVL'])
    
    # 2. Validate data types
    df = validate_time(df)
    df = validate_logvl(df)
    
    # 3. Sort by time within each subject
    df = df.sort_values(['PIN', 'time'])
    
    # 4. Remove exact duplicates
    df = df.drop_duplicates(['PIN', 'time', 'LogVL'])
    
    # 5. Apply nadir + 90-day cutoff
    df = clean_by_nadir_90day(df)
    
    # 6. Filter minimum observations
    df = filter_min_observations(df, min_n=min_obs)
    
    if verbose:
        print(f"Data cleaning report:")
        print(f"  Original: {n_orig} observations")
        print(f"  Cleaned:  {len(df)} observations")
        print(f"  Removed:  {n_orig - len(df)} ({100*(n_orig-len(df))/n_orig:.1f}%)")
        print(f"  Subjects: {df['PIN'].nunique()}")
    
    return df
```

---

## 5. Data Cleaning in Practice

### 5.1 Using the Runners

All runners support the `--clean` flag:

```bash
# Clean data before analysis
python run_abc.py --data raw_data.csv --clean

# With custom nadir cutoff
python run_ls.py --data raw_data.csv --clean --nadir-cutoff 120

# Minimal subjects (< 3 obs filtered out)
python run_pl.py --data raw_data.csv --clean --min-obs 3
```

### 5.2 Preprocessing Workflow

```
Raw data
    ↓
[Validate format]
    ↓
[Remove missing]
    ↓
[Validate time/LogVL]
    ↓
[Sort by time]
    ↓
[Remove duplicates]
    ↓
[Nadir + 90-day cutoff]
    ↓
[Minimum observations filter]
    ↓
Cleaned data → Analysis
```

---

## 6. Quality Assurance

### 6.1 Cleaning Report

After cleaning, check:
```
Original observations:  N
Cleaned observations:   M
Removed observations:   N - M
Removal rate:          (N - M) / N

Subjects:
  Original:  K₁
  Remaining: K₂
  Removed:   K₁ - K₂
```

### 6.2 Sanity Checks

```python
def sanity_check(df):
    """Post-cleaning validation."""
    for subject_id, group in df.groupby('PIN'):
        # Time should be increasing
        assert (group['time'].diff().dropna() > 0).all(), \
            f"{subject_id}: time not strictly increasing"
        
        # LogVL should be reasonable
        assert (group['LogVL'] >= 0).all(), \
            f"{subject_id}: negative LogVL"
        assert (group['LogVL'] <= 10).all(), \
            f"{subject_id}: LogVL > 10"
        
        # At least 3 observations
        assert len(group) >= 3, \
            f"{subject_id}: < 3 observations"
    
    print("✓ All sanity checks passed")
```

---

## 7. Example: Cleaning the Provided Data

The file `data/example_data.csv` contains data from Vaidya et al. (2018) and is already cleaned:

**Subjects:** CHID46, CHID77, CHID79, CHID32, CHID40, CHID08 (6 patients from the paper)

**Quality checks:**
- ✓ No missing values
- ✓ Sorted by time within each subject
- ✓ No duplicates
- ✓ All LogVL ∈ [1, 8]
- ✓ Time ≥ 0
- ✓ Observations span acute-to-chronic transition phase
- ✓ All subjects have ≥ 4 observations
- ✓ Ready for analysis

Use it directly without further preprocessing:

```bash
python run_abc.py --data data/example_data.csv
python run_ls.py --data data/example_data.csv
python run_pl.py --data data/example_data.csv
```

---

## 8. References

- **Nadir definition:** Minimum viral load in acute phase (typically 1-3 weeks post-infection)
- **90-day window:** Balances clinically relevant data with practical fitting window
- **Data quality:** Based on Vaidya et al. 2018 supplementary protocols

---

**Last Updated:** 2026-07-17
