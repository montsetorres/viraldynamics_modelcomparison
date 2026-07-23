"""
run_pl_both_models_v1.py
========================
Profile-Likelihood (PL) analysis for ALL subjects under BOTH model versions,
reading from a single combined CSV file and letting you pick which subjects
to run.

This is the PL counterpart of ``run_ls_both_models_v3.py``. Where that script
fits each subject by least squares, this one runs the full profile-likelihood
machinery (MLE + per-parameter profiles + Wilks confidence intervals +
identifiability) for every selected subject, under each model version.

What it gives you that the older PL runner did not
--------------------------------------------------
  1. ONE COMBINED INPUT FILE
     Reads a single CSV/TSV with columns PIN, time, LogVL (the same format the
     LS "both models" runner uses) instead of one CSV per subject. Column
     names are matched case-insensitively and the separator (tab/comma) is
     auto-detected.

  2. A COMMAND TO CHOOSE WHICH SUBJECTS TO RUN
     ``--subjects 10066 10203``  runs only those PINs.
     ``--subjects all`` (the default) runs every PIN in the file.
     ``--exclude 99999``         drops PINs from whatever was selected.
     ``--limit N``               keeps only the first N selected subjects.
     ``--list-subjects``         prints the PINs in the file and exits, so you
                                 can see what is available before committing to
                                 a (slow) PL run.

  3. BOTH MODEL VERSIONS IN ONE GO  (choose with ``--models``)
     By default c, V0, T0, I0 are FIXED at the paper values in both models
     (I0 is always fixed; use --free-all to also estimate c, V0, T0).
     Model 1 — time_dependent : full Vaidya beta(t); free params
                                beta0, beta_inf, k, tau, delta, p, d.
     Model 2 — constant_beta  : beta(t) = beta0 for all t; free params
                                beta0, delta, p, d (beta_inf/k/tau inactive).
     Each version automatically uses the matching priors file
     (pl_priors_time_dependent_cV0T0_fixed_v1.json vs
     pl_priors_constant_beta.json) unless you override it with
     --priors-time-dep/--priors-constant or --free-all. Use --fix NAME VALUE
     to additionally pin any parameter (e.g. --fix d 0.031).

Pipeline reused unchanged:
    data (combined CSV) -> pl_config.ModelSpec -> pl_profile.run_profiles
                        -> CSVs + pl_plot (grey-lavender PNGs)

Outputs (under --out-dir, default results/profile_likelihood_both_models/)
--------------------------------------------------------------------------
  time_dependent/
    <PIN>/ mle.csv, profile_<name>.csv, summary.csv, profile_<name>.png
    all_subjects_summary.csv
    priors_used.json
  constant_beta/
    <PIN>/ ...
    all_subjects_summary.csv
    priors_used.json
  model_comparison.csv          — per-subject chi2_min + identifiability count
                                   for both models, side by side.
  model_comparison_summary.txt  — human-readable comparison.

Usage
-----
    # see which subjects are in the file
    python run_pl.py --data ../../data/example_data.csv --list-subjects

    # run two subjects, both models, a quick (coarse) grid
    python run_pl.py --data ../../data/example_data.csv \
        --subjects CHID46 CHID77 --n-points 21 --mle-starts 12 --n-starts 4

    # run everyone, time-dependent model only
    python run_pl.py --data ../../data/example_data.csv \
        --subjects all --models time_dependent

Note: profile likelihood is much heavier than least squares. Start with a
small subject subset and a modest --n-points, then scale up.
"""
from __future__ import annotations

# Must happen before numpy is imported (including transitively) so BLAS
# libraries pick up the 1-thread setting -- otherwise each worker *process*
# spawned by --n-workers below would also spawn multiple BLAS *threads* and
# oversubscribe the CPU.
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

# core/ holds viral_model.py, data_loader.py, etc., which this module and its
# sibling pipeline modules import bare (e.g. `from viral_model import ...`),
# so it must be on sys.path before those imports run.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "core"))

from data_loader import SubjectData
from pl_config import ModelSpec
from pl_profile import run_profiles
from pl_plot import plot_run

# ── paths ─────────────────────────────────────────────────────────────────────
HERE             = Path(__file__).parent

# Default: c, V0, T0 fixed at paper values (I0 always fixed). Only beta0,
# beta_inf, k, tau, delta, p, d (time-dependent) / beta0, delta, p, d
# (constant-beta) are estimated.
PRIORS_TIME_DEP  = HERE / "pl_priors_time_dependent_cV0T0_fixed_v1.json"
PRIORS_CONSTANT  = HERE / "pl_priors_constant_beta.json"

# --free-all: every parameter free except I0.
PRIORS_TIME_DEP_FREE_ALL = HERE / "pl_priors.json"
PRIORS_CONSTANT_FREE_ALL = HERE / "pl_priors_constant_beta_free_all.json"

RESULTS_ROOT     = HERE / "results" / "profile_likelihood_both_models"


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(HERE))
    except ValueError:
        return str(path)


# ── model definitions ─────────────────────────────────────────────────────────
# Each version names the priors file that holds the correct free/fixed split.
# "priors" / "priors_free_all" are resolved in main() based on --free-all.
MODEL_CONFIGS = {
    "time_dependent": {
        "label":           "Time-dependent beta (Vaidya 2018)",
        "priors":          PRIORS_TIME_DEP,
        "priors_free_all": PRIORS_TIME_DEP_FREE_ALL,
        "overrides":       {"beta_mode": "time_dependent"},
    },
    "constant_beta": {
        "label":           "Constant beta",
        "priors":          PRIORS_CONSTANT,
        "priors_free_all": PRIORS_CONSTANT_FREE_ALL,
        "overrides":       {"beta_mode": "constant"},
    },
}


# ── data loading ───────────────────────────────────────────────────────────────
def load_combined_csv(
    path: str | Path,
    pin_col: str = "PIN",
    time_col: str = "time",
    vl_col: str = "LogVL",
) -> list[SubjectData]:
    """Load a single combined CSV/TSV with columns PIN, time, LogVL.

    Column matching is case-insensitive; the separator (tab or comma) is
    auto-detected. LogVL is assumed to already be on the log10 scale.
    Returns one SubjectData per unique PIN, sorted by PIN.
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8-sig") as fh:
        first_line = fh.readline()
    sep = "\t" if "\t" in first_line else ","

    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    col_map = {c.lower(): c for c in df.columns}

    def _find(name: str) -> str:
        if name in df.columns:
            return name
        if name.lower() in col_map:
            return col_map[name.lower()]
        raise KeyError(
            f"Column '{name}' not found in {path.name}. "
            f"Available columns: {list(df.columns)}"
        )

    pin_col, time_col, vl_col = _find(pin_col), _find(time_col), _find(vl_col)

    subjects: list[SubjectData] = []
    for pin, group in df.groupby(pin_col, sort=True):
        group = group.sort_values(time_col).dropna(subset=[time_col, vl_col])
        t       = group[time_col].to_numpy(dtype=float)
        v_log10 = group[vl_col].to_numpy(dtype=float)
        sid = str(pin).strip()
        for ch in " \t\n\r":
            sid = sid.replace(ch, "_")
        subjects.append(SubjectData(subject_id=sid, t=t, v_log10=v_log10))

    return subjects


def select_subjects(
    subjects: list[SubjectData],
    requested: list[str] | None,
    exclude: list[str] | None,
    limit: int | None,
) -> list[SubjectData]:
    """Filter the loaded subjects by the --subjects / --exclude / --limit flags.

    ``requested`` may be None or ["all"] to keep everyone; otherwise it is a
    list of PINs to keep (matched as strings, in the order the file provides
    them). Unknown PINs raise a clear error so a typo never silently runs the
    wrong cohort.
    """
    by_id = {s.subject_id: s for s in subjects}

    if requested and [r.lower() for r in requested] != ["all"]:
        wanted = [str(r).strip() for r in requested]
        missing = [w for w in wanted if w not in by_id]
        if missing:
            raise SystemExit(
                f"These requested PIN(s) are not in the file: {missing}\n"
                f"Available PINs: {list(by_id.keys())}"
            )
        chosen = [by_id[w] for w in wanted]
    else:
        chosen = list(subjects)

    if exclude:
        drop = {str(e).strip() for e in exclude}
        chosen = [s for s in chosen if s.subject_id not in drop]

    if limit is not None and limit >= 0:
        chosen = chosen[:limit]

    return chosen


# ── per-subject writing ────────────────────────────────────────────────────────
def _summary_frame(run) -> pd.DataFrame:
    rows = []
    for name, pr in run.profiles.items():
        rows.append({
            "parameter":    name,
            "mle":          run.mle.theta.get(name, np.nan),
            "ci_lower":     pr.ci_lower,
            "ci_upper":     pr.ci_upper,
            "identifiable": pr.identifiable,
            "threshold":    pr.threshold,
        })
    return pd.DataFrame(rows)


def _write_subject(run, model_dir: Path, make_plots: bool) -> pd.DataFrame:
    sub_dir = model_dir / run.subject_id
    sub_dir.mkdir(parents=True, exist_ok=True)

    # MLE table.
    mle_df = pd.DataFrame(
        [{"parameter": k, "mle": v} for k, v in run.mle.theta.items()]
    )
    mle_df["chi2_min"] = run.mle.chi2
    mle_df.to_csv(sub_dir / "mle.csv", index=False)

    # Per-parameter profile CSVs.
    for name, pr in run.profiles.items():
        pr.to_dataframe().to_csv(sub_dir / f"profile_{name}.csv", index=False)

    # Summary.
    summ = _summary_frame(run)
    summ.insert(0, "subject_id", run.subject_id)
    summ.to_csv(sub_dir / "summary.csv", index=False)

    if make_plots:
        plot_run(run, sub_dir)

    return summ


def _write_resolved_config(spec: ModelSpec, priors_file: Path,
                           settings: dict, model_dir: Path) -> None:
    resolved = {
        "priors_file": str(priors_file),
        "model": {
            "name":        spec.name,
            "beta_mode":   spec.beta_mode,
            "sigma_log10": spec.sigma_log10,
            "ci_levels":   spec.ci_levels,
        },
        "free_parameters": spec.free_names,
        "fixed_values":    spec.fixed_values,
        "constraints":     spec.constraints,
        "run_settings":    settings,
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "priors_used.json", "w", encoding="utf-8") as fh:
        json.dump(resolved, fh, indent=2)


# ── cross-model comparison ─────────────────────────────────────────────────────
def _build_comparison(model_runs: dict[str, dict[str, "object"]],
                      subjects: list[SubjectData]) -> list[dict]:
    """Per-subject side-by-side of the two model versions.

    For PL the natural per-subject scalars are the minimum chi-square (goodness
    of fit) and how many free parameters came out identifiable. Lower chi2_min
    is a better fit; ``dchi2 = chi2_const - chi2_td`` is positive when the
    time-dependent model fits better (as it must, having more free params).
    """
    td = model_runs.get("time_dependent", {})
    cb = model_runs.get("constant_beta", {})
    rows = []

    for s in subjects:
        pin = s.subject_id
        r_td, r_cb = td.get(pin), cb.get(pin)

        def _chi2(r):
            return float(r.mle.chi2) if r is not None else np.nan

        def _ident(r):
            return (sum(1 for p in r.profiles.values() if p.identifiable)
                    if r is not None else np.nan)

        def _nfree(r):
            return len(r.spec.free_names) if r is not None else np.nan

        chi2_td, chi2_cb = _chi2(r_td), _chi2(r_cb)
        dchi2 = (chi2_cb - chi2_td) if np.isfinite(chi2_td) and np.isfinite(chi2_cb) else np.nan

        rows.append({
            "PIN":                  pin,
            "n_obs":                int(s.t.size),
            "chi2_time_dependent":  chi2_td,
            "chi2_constant_beta":   chi2_cb,
            "dchi2_const_minus_td": dchi2,
            "n_free_time_dependent": _nfree(r_td),
            "n_free_constant_beta":  _nfree(r_cb),
            "identifiable_time_dependent": _ident(r_td),
            "identifiable_constant_beta":  _ident(r_cb),
        })
    return rows


def _save_comparison(rows: list[dict], csv_path: Path, txt_path: Path) -> None:
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"\n  Comparison CSV saved: {_rel(csv_path)}")

    def _fmt(x):
        return f"{x:9.3f}" if isinstance(x, float) and np.isfinite(x) else f"{'n/a':>9}"

    lines = ["=" * 86,
             "PROFILE-LIKELIHOOD MODEL COMPARISON — Constant beta vs Time-dependent beta",
             "=" * 86,
             "",
             "chi2_min is the best-fit chi-square (lower = better fit).",
             "dchi2 = chi2_constant - chi2_time_dependent (positive favours time-dependent).",
             "ident = number of free parameters with a finite two-sided 95% CI.",
             ""]
    header = (f"{'PIN':>10} {'chi2_td':>9} {'chi2_cb':>9} {'dchi2':>9} "
              f"{'ident_td':>9} {'ident_cb':>9} {'nfree_td':>9} {'nfree_cb':>9}")
    lines += [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{str(r['PIN']):>10} {_fmt(r['chi2_time_dependent'])} "
            f"{_fmt(r['chi2_constant_beta'])} {_fmt(r['dchi2_const_minus_td'])} "
            f"{str(r['identifiable_time_dependent']):>9} "
            f"{str(r['identifiable_constant_beta']):>9} "
            f"{str(r['n_free_time_dependent']):>9} "
            f"{str(r['n_free_constant_beta']):>9}"
        )
    lines += ["-" * len(header), "",
              f"Subjects compared: {len(rows)}", "=" * 86]
    text = "\n".join(lines)
    with open(txt_path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"  Comparison summary saved: {_rel(txt_path)}")
    print("\n" + text)


# ── CLI ────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Profile-likelihood — both model versions, combined data "
                    "file, with subject selection.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--data", required=True,
                   help="Combined CSV/TSV with columns PIN, time, LogVL")
    p.add_argument("--pin-col",  default="PIN")
    p.add_argument("--time-col", default="time")
    p.add_argument("--vl-col",   default="LogVL")

    # Subject selection.
    p.add_argument("--subjects", nargs="*", default=None,
                   help="PINs to run (space-separated), or 'all' (default). "
                        "Example: --subjects 10066 10203")
    p.add_argument("--exclude", nargs="*", default=None,
                   help="PINs to drop from the selection")
    p.add_argument("--limit", type=int, default=None,
                   help="Keep only the first N selected subjects")
    p.add_argument("--list-subjects", action="store_true",
                   help="Print the PINs available in the file and exit")

    # Model selection.
    p.add_argument("--models", nargs="*",
                   choices=["time_dependent", "constant_beta"],
                   default=["time_dependent", "constant_beta"],
                   help="Which model version(s) to run (default: both)")
    p.add_argument("--priors-time-dep", default=None,
                   help="Override priors file for the time-dependent model")
    p.add_argument("--priors-constant", default=None,
                   help="Override priors file for the constant-beta model")
    p.add_argument("--free-all", action="store_true",
                   help="Also estimate c, V0, T0 (fixed at paper values by "
                        "default) in both models. I0 is always fixed.")
    p.add_argument("--fix", nargs=2, action="append", default=None,
                   metavar=("NAME", "VALUE"),
                   help="Fix an additional parameter at a value, e.g. "
                        "--fix d 0.031. Repeatable.")

    # PL run settings.
    p.add_argument("--n-points",   type=int, default=30,
                   help="grid points per profile (default 30)")
    p.add_argument("--n-starts",   type=int, default=6,
                   help="restarts per profile re-optimisation (default 6)")
    p.add_argument("--mle-starts", type=int, default=20,
                   help="restarts for the global MLE (default 20)")
    p.add_argument("--params", nargs="*", default=None,
                   help="subset of parameters to profile (default: all free)")
    p.add_argument("--sigma", type=float, default=None,
                   help="override sigma_log10")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=str(RESULTS_ROOT))
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--no-scipy", action="store_true",
                   help="force the RK4 / numpy fallback integrator")
    p.add_argument("--n-workers", type=int, default=None,
                   help="Parallel worker processes, one (model, subject) "
                        "MLE-fit + profile-scan job per worker. Default = "
                        "CPU count - 1. Set to 1 for serial execution "
                        "(useful for debugging).")
    return p.parse_args()


# ── parallel fitting ─────────────────────────────────────────────────────────
def _run_profile_task(task: dict) -> dict:
    """Worker: MLE fit + profile every free parameter for one (model,
    subject) pair. Must be at module scope to pickle cleanly across
    processes (required by the spawn start-method used on Windows). Returns
    a plain dict (never raises) so one failed fit is reported and skipped,
    not fatal to the whole pool."""
    try:
        spec = ModelSpec.from_json(task["priors_path"], overrides=task["overrides"])
        run = run_profiles(
            task["subject"], spec,
            names=task["params"],
            n_points=task["n_points"],
            n_starts=task["n_starts"],
            mle_starts=task["mle_starts"],
            seed=task["seed"],
            use_scipy=not task["no_scipy"],
            verbose=False,
        )
        return {"key": task["key"], "pin": task["subject"].subject_id,
                "ok": True, "run": run, "error": None}
    except Exception:
        return {"key": task["key"], "pin": task["subject"].subject_id,
                "ok": False, "run": None, "error": traceback.format_exc()}


# ── main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()

    all_subjects = load_combined_csv(
        args.data, pin_col=args.pin_col,
        time_col=args.time_col, vl_col=args.vl_col,
    )
    print(f"Loaded {len(all_subjects)} PIN(s) from {Path(args.data).name}: "
          f"{[s.subject_id for s in all_subjects]}")

    if args.list_subjects:
        print("\nAvailable PINs:")
        for s in all_subjects:
            print(f"  {s.subject_id:>12}  ({s.t.size} data points)")
        return

    subjects = select_subjects(
        all_subjects, args.subjects, args.exclude, args.limit,
    )
    if not subjects:
        raise SystemExit("No subjects selected — nothing to do.")
    print(f"Selected {len(subjects)} subject(s): "
          f"{[s.subject_id for s in subjects]}")

    # Resolve priors-file overrides.
    priors_override = {
        "time_dependent": args.priors_time_dep,
        "constant_beta":  args.priors_constant,
    }

    # --fix NAME VALUE -> {name: value} applied on top of whichever priors
    # file is loaded (works for any parameter, e.g. --fix d 0.031).
    fix_extra: dict[str, float] = {}
    if args.fix:
        for name, val in args.fix:
            if name == "I0":
                raise SystemExit("I0 is always fixed and cannot be freed or "
                                 "re-fixed via --fix.")
            fix_extra[name] = float(val)

    out_root = Path(args.out_dir)
    run_settings = {
        "n_points":   args.n_points,
        "n_starts":   args.n_starts,
        "mle_starts": args.mle_starts,
        "seed":       args.seed,
        "params":     args.params,
    }

    n_workers = args.n_workers
    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 1) - 1)

    # Resolve each model's spec once (prints its header, writes the resolved
    # config), then build the full task list across all (model, subject)
    # pairs so they can be dispatched to a single shared worker pool.
    model_runs: dict[str, dict] = {}          # model_key -> {pin: ProfileRun}
    model_dirs: dict[str, Path] = {}
    specs: dict[str, ModelSpec] = {}
    tasks: list[dict] = []

    for key in args.models:
        cfg = MODEL_CONFIGS[key]
        label = cfg["label"]
        if priors_override[key]:
            priors_pth = Path(priors_override[key])
        elif args.free_all:
            priors_pth = cfg["priors_free_all"]
        else:
            priors_pth = cfg["priors"]

        overrides = dict(cfg["overrides"])
        if args.sigma is not None:
            overrides["sigma_log10"] = args.sigma
        if fix_extra:
            overrides["fix"] = fix_extra

        spec = ModelSpec.from_json(str(priors_pth), overrides=overrides)

        print(f"\n{'='*64}")
        print(f"  Model: {label}")
        print(f"{'='*64}")
        print(f"  Priors file : {_rel(priors_pth) if priors_pth.exists() else priors_pth}")
        print(f"  beta_mode   : {spec.beta_mode}   sigma={spec.sigma_log10}")
        print(f"  Free params ({len(spec.free_names)}): {spec.free_names}")
        print(f"  Fixed values: {spec.fixed_values}")

        model_dir = out_root / key
        _write_resolved_config(spec, priors_pth, run_settings, model_dir)
        model_runs[key] = {}
        model_dirs[key] = model_dir
        specs[key] = spec

        for subject in subjects:
            tasks.append({
                "key": key, "subject": subject,
                "priors_path": str(priors_pth), "overrides": overrides,
                "params": args.params, "n_points": args.n_points,
                "n_starts": args.n_starts, "mle_starts": args.mle_starts,
                "seed": args.seed, "no_scipy": args.no_scipy,
            })

    n_tasks = len(tasks)
    print(f"\n{n_tasks} (model, subject) PL job(s) to run, "
          f"{n_workers} worker process(es)")

    if n_workers > 1 and n_tasks > 1:
        # Parallel: every (model, subject) MLE-fit + profile-scan is an
        # independent job, dispatched one per worker process.
        t0 = time.time()
        completed = 0
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futures = {ex.submit(_run_profile_task, t): t for t in tasks}
            for fut in as_completed(futures):
                result = fut.result()
                completed += 1
                elapsed = time.time() - t0
                tag = f"[{result['key']}] {result['pin']}"
                if result["ok"]:
                    model_runs[result["key"]][result["pin"]] = result["run"]
                    print(f"  done   {completed}/{n_tasks}  {tag}  "
                          f"chi2={result['run'].mle.chi2:.3f}  ({elapsed:.0f}s elapsed)")
                else:
                    print(f"  FAILED {completed}/{n_tasks}  {tag}  "
                          f"({elapsed:.0f}s elapsed)\n{result['error']}")
    else:
        # Serial (default when there's only one job, or --n-workers 1).
        for t in tasks:
            spec = specs[t["key"]]
            print(f"\n--- [{t['key']}] {t['subject'].subject_id} "
                  f"({len(t['subject'])} data points) ---")
            run = run_profiles(
                t["subject"], spec,
                names=t["params"],
                n_points=t["n_points"],
                n_starts=t["n_starts"],
                mle_starts=t["mle_starts"],
                seed=t["seed"],
                use_scipy=not t["no_scipy"],
                verbose=True,
            )
            model_runs[t["key"]][t["subject"].subject_id] = run

    # Serial write-out (CSVs + plots) -- cheap I/O, same regardless of how
    # the fitting itself was dispatched.
    for key in args.models:
        model_dir = model_dirs[key]
        per_subject_summaries = []
        for subject in subjects:
            run = model_runs[key].get(subject.subject_id)
            if run is None:
                continue
            per_subject_summaries.append(
                _write_subject(run, model_dir, make_plots=not args.no_plots)
            )

        if per_subject_summaries:
            combined = pd.concat(per_subject_summaries, ignore_index=True)
            combined.insert(0, "model", key)
            combined.to_csv(model_dir / "all_subjects_summary.csv", index=False)
            print(f"\n  Summary saved: {_rel(model_dir / 'all_subjects_summary.csv')}")

    # Cross-model comparison only makes sense when both versions ran.
    if len(args.models) == 2:
        rows = _build_comparison(model_runs, subjects)
        _save_comparison(
            rows,
            csv_path=out_root / "model_comparison.csv",
            txt_path=out_root / "model_comparison_summary.txt",
        )

    print(f"\nDone. Results written to {out_root}")


if __name__ == "__main__":
    main()
