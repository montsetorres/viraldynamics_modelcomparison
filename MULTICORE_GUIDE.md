# Multicore Support Guide

All four methods (ABC, Least Squares, Profile Likelihood, Morris Screening)
support parallel processing across multiple CPU cores via a `--n-workers`
flag, using `concurrent.futures.ProcessPoolExecutor` under the hood.

## Quick Reference

| Method | Multicore Flag | Default | Parallelizes over | Example |
|--------|----------------|---------|--------------------|---------|
| **ABC** | `--n-workers N` | CPU count − 1 | prior draws (per subject, per tau) | `python run_abc.py --n-workers 8` |
| **Least Squares** | `--n-workers N` | CPU count − 1 | subjects | `python run_ls.py --n-workers 8` |
| **Profile Likelihood** | `--n-workers N` | CPU count − 1 | (model, subject) MLE-fit + profile jobs | `python run_pl.py --n-workers 8` |
| **Morris Screening** | `--n-workers N` | CPU count − 1 | Morris sample evaluations | `python run_morris.py --n-workers 8` |

Use `--n-workers 1` on any of the four for serial execution (useful for
debugging — verbose per-item progress is only printed in serial mode).

---

## ABC: Parallel Rejection Sampling

### How It Works
ABC rejection sampling is **embarrassingly parallel** — each parameter draw is independent. The ABC runner distributes draws across worker processes.

### Options
```bash
python run_abc.py [OPTIONS]

--n-workers <N>           Number of parallel worker processes
                          Default: CPU count - 1 (omit the flag for this)

--max-attempts <N>        Total parameter draws (split across workers)
                          Default: 200000

--n-accept <N>            Target number of accepted samples
                          Default: 1000
```

### Examples

```bash
# Use the default (CPU count - 1) worker processes
python run_abc.py --data data.csv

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

--n-workers <N>           Number of parallel worker processes (one subject fit per worker)
                          Default: CPU count - 1 (omit the flag for this)

--n-starts <N>            Multi-start initializations per subject
                          Default: 10
```

### Examples

```bash
# Parallel across CPU count - 1 workers (default)
python run_ls.py --data data.csv

# Use 8 cores, 20 random starts per subject
python run_ls.py --data data.csv --n-workers 8 --n-starts 20

# Serial mode (single-threaded, for debugging)
python run_ls.py --data data.csv --n-workers 1
```

LS has no `--subjects` filter — it always fits every subject in `--data`;
filter your input CSV if you want a subset.

### Performance Notes
- **Speedup:** ~linear with subjects (if more subjects than workers)
- **Optimal:** n-workers ≤ number of subjects
- **Memory:** ~100MB per worker (less than ABC)
- **Bottleneck:** Fitting time >> I/O

---

## Profile Likelihood: Parallel Across (Model, Subject) Jobs

### How It Works
Each **(model, subject) pair** — e.g. (time_dependent, CHID46) — is one
independent job: global MLE search + every parameter's 1D profile scan for
that subject under that model. `run_pl.py` builds the full job list across
every selected model and subject, then dispatches all of them to a shared
`ProcessPoolExecutor`, one job per worker. Within a single job, the MLE
multi-start and profile scans still run serially (that work is not further
split across workers) — the parallelism is across jobs, not within one.

### Options
```bash
python run_pl.py [OPTIONS]

--n-workers <N>           Number of parallel worker processes
                          Default: CPU count - 1 (omit the flag for this)

--mle-starts <N>          Multi-start initializations for the global MLE
                          Default: 20

--n-points <N>            Grid points per parameter profile
                          Default: 30
```

### Examples

```bash
# Use 8 workers -- up to 8 (model, subject) jobs running simultaneously
python run_pl.py --data data.csv --n-workers 8 --mle-starts 40 --n-points 51

# Coarse grid, one subject, serial (debugging)
python run_pl.py --data data.csv --subjects 10066 --n-workers 1 --n-points 21 --mle-starts 10

# High-resolution for publication (12 workers, 60 starts)
python run_pl.py --data data.csv --n-workers 12 --mle-starts 60 --n-points 61
```

### Performance Notes
- **Speedup:** ~linear with workers, up to the number of (model, subject) jobs (2 models × N subjects)
- **Memory:** ~150MB per worker
- **Bottleneck:** Re-optimization at each profile grid point, within each job

### Centering Comparison
```bash
python run_pl_centering_comparison.py \
  --data data.csv \
  --subjects 10066 10203 \
  --n-points 41
```
This is a separate, older script for comparing range-centered vs
MLE-centered profile grids; it predates `--n-workers` on `run_pl.py` and
does not itself take an `--n-workers` flag.

---

## Morris Screening: Parallel Sample Evaluation

### How It Works
SALib generates `N` Morris trajectories (each visiting every screened
parameter once), producing a batch of sample rows to evaluate. Each row is
an independent ODE-solve-and-summarize call, so `run_morris.py` evaluates
the whole batch through a shared `ProcessPoolExecutor` when `--n-workers` >
1 — one sample row per worker.

### Options
```bash
python run_morris.py [OPTIONS]

--trajectories <N>        Number of Morris one-at-a-time paths
                          Default: 10

--levels <N>              Grid resolution per trajectory
                          Default: 4

--n-workers <N>            Number of parallel worker processes
                          Default: CPU count - 1 (omit the flag for this)

--seed <SEED>             Random seed (for reproducibility)
                          Default: 42
```

### Examples

```bash
# High-resolution sensitivity (50 trajectories), parallel
python run_morris.py --trajectories 50 --levels 5 --n-workers 8

# Against real subject data
python run_morris.py --data data.csv --subject 10066 --trajectories 25

# Serial (debugging)
python run_morris.py --n-workers 1
```

### Performance Notes
- **Speedup:** ~linear with workers, up to `trajectories × (num_screened_params + 1)` sample rows
- **Memory:** ~50MB per worker
- **Optimization:** Increase `--trajectories` for better μ*/σ estimates; increase `--n-workers` to run the larger sample batch faster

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

# Morris: parallel evaluation, high trajectories
python methods/morris_screening/run_morris.py --trajectories 30 --n-workers 4
```

### Workstation (8+ cores)
```bash
# ABC: default is already CPU count - 1; explicit --n-workers overrides it
python methods/abc/run_abc.py --data data.csv --n-workers 8 --max-attempts 1000000

# LS
python methods/least_squares/run_ls.py --data data.csv --n-workers 8 --n-starts 20

# PL: fine grid
python methods/profile_likelihood/run_pl.py --data data.csv --n-workers 8 --mle-starts 60 --n-points 61

# Morris: fine resolution
python methods/morris_screening/run_morris.py --trajectories 50 --levels 6 --n-workers 8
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
python methods/morris_screening/run_morris.py --trajectories 10 --n-workers 1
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
| Morris | ~90% (busy) | 50 MB | 200 MB total |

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

All four methods (ABC, LS, PL, Morris) support multicore processing via the
same `--n-workers` command-line option. Omitting the flag defaults to CPU
count − 1 worker processes. Typical speedup is **~0.8–0.9× per core**
(80–90% efficiency) due to process-spawn overhead and I/O.

**Best practice:** Omit `--n-workers` (defaults to CPU count − 1) for
near-maximum performance while leaving one core free for the OS; pass
`--n-workers 1` only when debugging.

---

**Last Updated:** 2026-07-23
