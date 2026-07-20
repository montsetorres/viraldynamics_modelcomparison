# Multicore Support Guide

All methods support parallel processing across multiple CPU cores.

## Quick Reference

| Method | Multicore Flag | Default | Example |
|--------|----------------|---------|---------|
| **ABC** | `--n-workers N` | 4 | `python run_abc.py --n-workers 8` |
| **Least Squares** | `--n-workers N` | all cores | `python run_ls.py --n-workers 8` |
| **Profile Likelihood** | `--n-workers N` | 4 | `python run_pl.py --n-workers 8` |
| **Morris Screening** | (built-in via SALib) | all cores | Uses vectorization automatically |

---

## ABC: Parallel Rejection Sampling

### How It Works
ABC rejection sampling is **embarrassingly parallel** — each parameter draw is independent. The ABC runner distributes draws across worker processes.

### Options
```bash
python run_abc.py [OPTIONS]

--n-workers <N>           Number of parallel workers
                          Default: 4
                          Special: 0 = auto-detect CPU count

--max-attempts <N>        Total parameter draws (split across workers)
                          Default: 500000

--n-accept <N>            Target number of accepted samples
                          Default: 2000
```

### Examples

```bash
# Use all available CPU cores
python run_abc.py --data data.csv --n-workers 0

# Use 8 cores, 1 million draws
python run_abc.py --data data.csv --n-workers 8 --max-attempts 1000000

# Single-threaded (debugging)
python run_abc.py --data data.csv --n-workers 1
```

### Performance Notes
- **Speedup:** ~linear with number of cores (up to ~90% efficiency)
- **Memory:** Each worker loads the ODE solver; ~50MB per worker
- **Optimal:** n-workers = number of CPU cores
- **Windows:** Uses process pool with "spawn" method (slower startup)
- **Linux/Mac:** Uses process pool with "fork" (faster startup)

---

## Least Squares: Parallel Multi-Start Optimization

### How It Works
Least squares fits multiple subjects independently. The LS runner fits subjects in parallel by distributing across workers.

### Options
```bash
python run_ls.py [OPTIONS]

--n-workers <N>           Number of parallel workers (subjects)
                          Default: auto-detect CPU count
                          Special: 0 = serial (single-threaded)
                          Special: 1 = serial (for testing)

--n-starts <N>            Multi-start initializations per subject
                          Default: 10
```

### Examples

```bash
# Parallel across all cores (default)
python run_ls.py --data data.csv

# Use 8 cores, 20 random starts per subject
python run_ls.py --data data.csv --n-workers 8 --n-starts 20

# Serial mode (single-threaded, for debugging)
python run_ls.py --data data.csv --n-workers 1

# Specific subjects in parallel
python run_ls.py --data data.csv --subjects 10066 10203 10220 --n-workers 4
```

### Performance Notes
- **Speedup:** ~linear with subjects (if more subjects than workers)
- **Optimal:** n-workers ≤ number of subjects
- **Memory:** ~100MB per worker (less than ABC)
- **Bottleneck:** Fitting time >> I/O

---

## Profile Likelihood: Parallel MLE Search & Profile Scans

### How It Works
Profile likelihood has two parallelizable phases:
1. **MLE search:** Multi-start optimization across initial points
2. **Profile scans:** Independent 1D scans per parameter

### Options
```bash
python run_pl.py [OPTIONS]

--n-workers <N>           Number of parallel workers
                          Default: 4

--mle-starts <N>          Multi-start initializations for global MLE
                          Default: 20
                          (split across workers for parallelization)

--n-points <N>            Grid points per parameter profile
                          Default: 41
```

### Examples

```bash
# Use 8 cores, 40 MLE starts (5 per worker)
python run_pl.py --data data.csv --n-workers 8 --mle-starts 40 --n-points 51

# Coarse grid, few subjects, 4 cores
python run_pl.py --data data.csv --subjects 10066 --n-workers 4 --n-points 21 --mle-starts 10

# High-resolution for publication (12 cores, 60 starts)
python run_pl.py --data data.csv --n-workers 12 --mle-starts 60 --n-points 61
```

### Performance Notes
- **MLE phase speedup:** ~linear with workers (splits multi-start starts)
- **Profile phase:** Serial per-subject, but subjects run in parallel
- **Memory:** ~150MB per worker
- **Bottleneck:** Re-optimization at each profile grid point

### Centering Comparison (Parallel)
```bash
python run_pl_centering_comparison.py \
  --data data.csv \
  --subjects 10066 10203 \
  --n-workers 8 \
  --n-points 41
```

---

## Morris Screening: Vectorized & Parallel

### How It Works
Morris screening uses SALib, which vectorizes elementary effects sampling. The ODE solver runs on vectorized arrays, benefiting from NumPy's BLAS/LAPACK parallelization.

### Options
```bash
python run_morris.py [OPTIONS]

--trajectories <N>        Number of Morris one-at-a-time paths
                          Default: 10
                          (each trajectory vectorized)

--levels <N>              Grid resolution per trajectory
                          Default: 4

--seed <SEED>             Random seed (for reproducibility)
                          Default: 42
```

### Examples

```bash
# High-resolution sensitivity (50 trajectories)
python run_morris.py --trajectories 50 --levels 5

# Against real subject data, 25 trajectories
python run_morris.py --data data.csv --subject 10066 --tau 11 --trajectories 25

# Multiple models, fine grid
python run_morris.py --models both --trajectories 30 --levels 6
```

### Performance Notes
- **Parallelization:** Vectorized via NumPy (use BLAS/LAPACK-optimized NumPy)
- **Speedup:** Depends on NumPy build
  - With OpenBLAS/MKL: ~2-4x on 4 cores
  - With standard NumPy: minimal speedup
- **Memory:** Low (~50MB total)
- **Optimization:** Increase `--trajectories` for better estimates

### Installing Optimized NumPy

For maximum Morris speedup, install optimized NumPy:

```bash
# Linux (Ubuntu/Debian)
sudo apt-get install python3-numpy-dbg libblas3 liblapack3 libopenblas0

# macOS
pip install numpy --upgrade  # Brew NumPy already optimized

# Windows
pip install mkl numpy  # Intel MKL backend

# Or use Conda (all platforms)
conda install numpy scipy numpy::mkl
```

---

## General Recommendations

### Single Machine (4 cores)
```bash
# ABC: 4 workers
python methods/abc/run_abc.py --data data.csv --n-workers 4 --n-accept 2000

# LS: All subjects in parallel
python methods/least_squares/run_ls.py --data data.csv --n-workers 4

# PL: 4 workers, moderate grid
python methods/profile_likelihood/run_pl.py --data data.csv --n-workers 4 --n-points 31

# Morris: Vectorized, high trajectories
python methods/morris_screening/run_morris.py --trajectories 30
```

### Workstation (8+ cores)
```bash
# ABC: All cores
python methods/abc/run_abc.py --data data.csv --n-workers 0 --max-attempts 1000000

# LS: All cores
python methods/least_squares/run_ls.py --data data.csv --n-workers 0 --n-starts 20

# PL: All cores, fine grid
python methods/profile_likelihood/run_pl.py --data data.csv --n-workers 8 --mle-starts 60 --n-points 61

# Morris: Fine resolution
python methods/morris_screening/run_morris.py --trajectories 50 --levels 6
```

### Resource-Constrained (1-2 cores, limited RAM)
```bash
# ABC: Single worker
python methods/abc/run_abc.py --data data.csv --n-workers 1 --n-accept 500

# LS: Serial
python methods/least_squares/run_ls.py --data data.csv --n-workers 1 --n-starts 5

# PL: Single worker
python methods/profile_likelihood/run_pl.py --data data.csv --n-workers 1 --n-points 21

# Morris: Serial
python methods/morris_screening/run_morris.py --trajectories 10
```

---

## Monitoring Parallel Runs

### Check CPU Usage (Linux/Mac)
```bash
# In another terminal, watch CPU usage
watch -n 1 'ps aux | grep run_*.py | grep -v grep'

# Or use top/htop
htop -p $(pgrep -f "run_abc.py")
```

### Check Memory Usage
```bash
# Linux
ps aux | grep "run_" | awk '{print $6 " MB per worker"}'

# macOS
ps aux | grep "run_" | awk '{print $6 " pages"}'
```

### Expected Resource Usage

| Method | Per-Worker CPU | Per-Worker RAM | Example (4 cores) |
|--------|---|---|---|
| ABC | ~95% (busy) | 50 MB | 200 MB total |
| LS | ~80% (I/O) | 100 MB | 400 MB total |
| PL | ~85% (compute) | 150 MB | 600 MB total |
| Morris | Vectorized | 50 MB | (shared cores) |

---

## Troubleshooting

**Issue:** Workers seem idle or not scaling
- **Cause:** Few subjects or small problem size
- **Solution:** For ABC, increase `--max-attempts`; for LS, ensure multiple subjects

**Issue:** Memory usage too high
- **Cause:** Too many workers for available RAM
- **Solution:** Reduce `--n-workers`

**Issue:** Deadlock or hanging
- **Cause:** Process pool communication issue (rare)
- **Solution:** Use `--n-workers 1` (serial) to verify code works, then increase workers

**Issue:** Results differ between serial and parallel
- **Cause:** Different random seed initialization
- **Solution:** Set `--seed` explicitly for reproducibility

---

## Advanced: Custom Parallelization

For users modifying the code:

### Using `concurrent.futures` (like ABC)
```python
from concurrent.futures import ProcessPoolExecutor

with ProcessPoolExecutor(max_workers=n_workers) as executor:
    futures = [executor.submit(fit_subject, s) for s in subjects]
    results = [f.result() for f in futures]
```

### Using `multiprocessing.Pool`
```python
from multiprocessing import Pool

with Pool(n_workers) as pool:
    results = pool.map(fit_subject, subjects)
```

### Using `joblib` (recommended for Jupyter)
```python
from joblib import Parallel, delayed

results = Parallel(n_jobs=n_workers)(
    delayed(fit_subject)(s) for s in subjects
)
```

---

## Summary

All methods support multicore processing via command-line options. Default settings auto-detect available cores. Typical speedup is **~0.8-0.9× per core** (80-90% efficiency) due to overhead and I/O.

**Best practice:** Use all available cores (`--n-workers 0` or omit) for maximum performance.

---

**Last Updated:** 2026-07-17
