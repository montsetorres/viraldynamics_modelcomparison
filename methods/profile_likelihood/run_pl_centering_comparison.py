"""
run_pl_centering_comparison.py
===============================
** REFERENCE ONLY ** This file is provided for reference documentation of a
comparison study that uses synthetic data. It cannot be run with the current
project structure (requires a data generation pipeline). It demonstrates an
advanced technique: comparing different search-interval centering strategies
for profile-likelihood analysis.

Profile-likelihood (PL) for the constant-beta Vaidya model on simulated
noisy data, comparing TWO search-interval choices for all four free
parameters (beta0, delta, p, d), independently per subject:

  range 1 -- "original paper range": exactly the bounds in
             pl_priors_constant_beta.json (the interval already used
             throughout this project for the constant-beta analysis).

  range 2 -- "MLE-centered": the SAME width as range 1 (in log10 space for
             beta0/p, linear space for delta/d), but re-centered so that
             subject's range-1 MLE sits at the middle of the interval.
             Because keeping the exact original width AND centering on the
             MLE is only possible without clipping (clipping to the original
             box would shrink the window and pull it off-center whenever the
             MLE is not already near the box's own midpoint), this range is
             allowed to extend beyond the original [lower, upper] on
             whichever side the MLE is nearer to. The only safeguard is
             physical: linear parameters (delta, d) are not allowed to go
             negative -- the window slides up (keeping its width) if it
             would.

NOTE: This analysis requires synthetic data generated externally. See the
TECHNICAL_IMPLEMENTATION.md file (Section 5: Centering Strategies) for the
methodology behind different grid centering approaches.

Parallelism
-----------
Uses ProcessPoolExecutor. Scheduled in 3 waves to keep cores busy, where N =
number of subjects (44 by default) and each subject has 4 free parameters:
  wave 1: N range-1 MLE fits
  wave 2: 4*N range-1 profiles + N range-2 MLE fits, submitted together
          (range-2 MLE only depends on that subject's range-1 MLE, not on
          the range-1 profiles, so they don't need to wait for each other)
  wave 3: 4*N range-2 profiles
--n-jobs caps worker processes (default: up to 60, or fewer if the machine
has fewer cores). With N=44 subjects, wave 2 alone submits 220 tasks, so a
60-core machine stays fully busy across all three waves.

Outputs (under --out-dir, default results/constant_beta/pl_range_compare_lsfit_v3/)
  range1_original_paper/priors_used.json
  range1_original_paper/all_subjects_summary.csv
  range1_original_paper/<PIN>/mle.csv, profile_<name>.{csv,png}, summary.csv
  range2_mle_centered/priors_used.json          (includes resolved per-subject bounds)
  range2_mle_centered/all_subjects_summary.csv
  range2_mle_centered/<PIN>/mle.csv, profile_<name>.{csv,png}, summary.csv
  range_comparison_summary.csv                  (range1 vs range2, side by side, all subjects)

Usage
-----
    python run_pl_constant_beta_range_compare_v4.py --n-jobs 60
    python run_pl_constant_beta_range_compare_v4.py --n-jobs 60 --n-points 25 --mle-starts 20 --n-starts 6
    python run_pl_constant_beta_range_compare_v4.py --n-jobs 60 --subjects 10066 10220 10203   # restrict, like v3

Requires scipy for reasonable runtime (LSODA integration + L-BFGS-B); without
it, pl_optimizer/viral_model fall back to a pure-numpy Nelder-Mead + RK4 path
that is roughly 100x slower per fit -- fine for a smoke test, not for the
full grid across 44 subjects.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import SubjectData
from pl_config import ModelSpec
from pl_optimizer import fit_mle, OptResult
from pl_profile import profile_parameter, ProfileResult, ProfileRun
from pl_plot import plot_run

# ── paths ────────────────────────────────────────────────────────────────────
HERE = Path(__file__).parent
DEFAULT_DATA = (HERE / "results" / "constant_beta" / "synthetic_lsfit_v3" /
                "noisy_pl_input_constant_beta_allsubj_lsfit_v3.csv")
BASE_PRIORS = HERE / "pl_priors_constant_beta.json"
DEFAULT_OUT = HERE / "results" / "constant_beta" / "pl_range_compare_lsfit_v3"


# ── data loading (PIN, time, LogVL combined CSV) ────────────────────────────
def load_combined_csv(path, pin_col="PIN", time_col="time", vl_col="LogVL"):
    path = Path(path)
    with open(path, "r", encoding="utf-8-sig") as fh:
        first_line = fh.readline()
    sep = "\t" if "\t" in first_line else ","
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    col_map = {c.lower(): c for c in df.columns}

    def _find(name):
        if name in df.columns:
            return name
        if name.lower() in col_map:
            return col_map[name.lower()]
        raise KeyError(f"Column '{name}' not found in {path.name}. Available: {list(df.columns)}")

    pin_col, time_col, vl_col = _find(pin_col), _find(time_col), _find(vl_col)
    subjects = []
    for pin, grp in df.groupby(pin_col, sort=True):
        grp = grp.sort_values(time_col).dropna(subset=[time_col, vl_col])
        t = grp[time_col].to_numpy(dtype=float)
        v = grp[vl_col].to_numpy(dtype=float)
        v_log10 = np.log10(v) if v.max() > 20 else v
        sid = str(pin).strip().replace(" ", "_")
        subjects.append(SubjectData(subject_id=sid, t=t, v_log10=v_log10))
    return subjects


def select_subjects(subjects, requested):
    if not requested or [r.lower() for r in requested] == ["all"]:
        return list(subjects)
    by_id = {s.subject_id: s for s in subjects}
    wanted = [str(r).strip() for r in requested]
    missing = [w for w in wanted if w not in by_id]
    if missing:
        raise SystemExit(f"PIN(s) not found in file: {missing}\nAvailable: {list(by_id.keys())}")
    return [by_id[w] for w in wanted]


# ── range 2: same width as range 1, re-centered on the range-1 MLE ─────────
def recentre_same_width(base_spec: ModelSpec, center: dict[str, float]) -> ModelSpec:
    """Deep-copy base_spec and shift each free parameter's bounds so the
    window keeps EXACTLY the same width as base_spec but is centered on
    ``center[name]``. Log-scale parameters (beta0, p) are centered/widthed in
    log10 space, so the result is always positive. Linear-scale parameters
    (delta, d) are additionally prevented from going negative: if centering
    would push the lower bound below 0, the whole window slides up by just
    enough to keep the lower bound at 0, preserving the width. This means
    range 2 can legitimately extend past the original [lower, upper] on
    whichever side the MLE sits nearer to -- that is the intended behaviour
    (an exact-width recenter and a clip-to-original-box are mutually
    exclusive whenever the MLE isn't already at the box's own midpoint)."""
    spec = copy.deepcopy(base_spec)
    for name, c in center.items():
        if name not in spec.params:
            continue
        p = spec.params[name]
        if p.role != "free":
            continue
        orig_lo, orig_hi = p.lower, p.upper
        if p.is_log:
            llo, lhi = np.log10(orig_lo), np.log10(orig_hi)
            w = lhi - llo
            lc = np.log10(c)
            new_lo, new_hi = lc - w / 2.0, lc + w / 2.0
            p.lower, p.upper = float(10 ** new_lo), float(10 ** new_hi)
        else:
            w = orig_hi - orig_lo
            new_lo, new_hi = c - w / 2.0, c + w / 2.0
            if new_lo < 0.0:
                shift = -new_lo
                new_lo, new_hi = 0.0, new_hi + shift
            p.lower, p.upper = float(new_lo), float(new_hi)
    return spec


# ── worker functions (top-level so ProcessPoolExecutor can pickle them) ────
def _fit_mle_worker(subject: SubjectData, spec: ModelSpec, mle_starts: int,
                    seed: int, use_scipy: bool) -> tuple[str, OptResult]:
    mle = fit_mle(subject, spec, n_starts=mle_starts, seed=seed, use_scipy=use_scipy)
    return subject.subject_id, mle


def _profile_worker(tag: str, subject: SubjectData, spec: ModelSpec, name: str,
                    mle: OptResult, n_points: int, n_starts: int, seed: int,
                    use_scipy: bool) -> tuple[str, str, str, ProfileResult]:
    pr = profile_parameter(subject, spec, name, mle, n_points=n_points,
                           n_starts=n_starts, seed=seed, use_scipy=use_scipy,
                           verbose=False)
    return tag, subject.subject_id, name, pr


# ── output helpers ───────────────────────────────────────────────────────────
def _summary_frame(run: ProfileRun) -> pd.DataFrame:
    rows = []
    for name, pr in run.profiles.items():
        rows.append({
            "parameter": name,
            "mle": run.mle.theta.get(name, np.nan),
            "ci_lower": pr.ci_lower,
            "ci_upper": pr.ci_upper,
            "identifiable": pr.identifiable,
            "threshold": pr.threshold,
        })
    return pd.DataFrame(rows)


def _write_subject(run: ProfileRun, out_dir: Path, make_plots: bool) -> pd.DataFrame:
    sub_dir = out_dir / run.subject_id
    sub_dir.mkdir(parents=True, exist_ok=True)

    mle_df = pd.DataFrame([{"parameter": k, "mle": v} for k, v in run.mle.theta.items()])
    mle_df["chi2_min"] = run.mle.chi2
    mle_df.to_csv(sub_dir / "mle.csv", index=False)

    for name, pr in run.profiles.items():
        pr.to_dataframe().to_csv(sub_dir / f"profile_{name}.csv", index=False)

    summ = _summary_frame(run)
    summ.insert(0, "subject_id", run.subject_id)
    summ.to_csv(sub_dir / "summary.csv", index=False)

    if make_plots:
        plot_run(run, sub_dir)

    return summ


def _bounds_dict(spec: ModelSpec, free_names: list[str]) -> dict:
    return {n: {"lower": spec.params[n].lower, "upper": spec.params[n].upper}
           for n in free_names}


# ── CLI ──────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Constant-beta PL, all subjects: original-paper range vs MLE-centered range.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--pin-col", default="PIN")
    p.add_argument("--time-col", default="time")
    p.add_argument("--vl-col", default="LogVL")
    p.add_argument("--base-priors", default=str(BASE_PRIORS))
    p.add_argument("--subjects", nargs="*", default=None,
                   help="PINs to run, default all in the data file")
    p.add_argument("--params", nargs="*", default=None,
                   help="Subset of parameters to profile (default: all 4 free)")
    p.add_argument("--n-points", type=int, default=25)
    p.add_argument("--n-starts", type=int, default=6)
    p.add_argument("--mle-starts", type=int, default=20)
    p.add_argument("--n-jobs", type=int, default=min(os.cpu_count() or 4, 60))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--no-scipy", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    use_scipy = not args.no_scipy

    all_subjects = load_combined_csv(args.data, args.pin_col, args.time_col, args.vl_col)
    subjects = select_subjects(all_subjects, args.subjects)
    if not subjects:
        raise SystemExit("No subjects selected.")

    base_spec = ModelSpec.from_json(args.base_priors)
    free_names = list(base_spec.free_names)
    names = args.params or free_names

    print(f"Data          : {args.data}")
    print(f"Base priors   : {args.base_priors}")
    print(f"Free params   ({len(free_names)}): {free_names}")
    print(f"Subjects      ({len(subjects)}): {[s.subject_id for s in subjects]}")
    print(f"n_jobs        : {args.n_jobs}")
    print("Range 1 (original paper) bounds: " + ", ".join(
        f"{n}=[{base_spec.params[n].lower:.4g},{base_spec.params[n].upper:.4g}]" for n in free_names))

    out_dir = Path(args.out_dir)
    r1_dir = out_dir / "range1_original_paper"
    r2_dir = out_dir / "range2_mle_centered"
    r1_dir.mkdir(parents=True, exist_ok=True)
    r2_dir.mkdir(parents=True, exist_ok=True)

    n_subj = len(subjects)
    n_prof_per_range = n_subj * len(names)
    print(f"\nWave 1: {n_subj} range-1 MLE fits")
    print(f"Wave 2: {n_prof_per_range} range-1 profiles + {n_subj} range-2 MLE fits "
         f"({n_prof_per_range + n_subj} concurrent tasks)")
    print(f"Wave 3: {n_prof_per_range} range-2 profiles\n")

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
        # ---- wave 1: range-1 MLE ------------------------------------------
        fut1 = {ex.submit(_fit_mle_worker, subj, base_spec, args.mle_starts,
                          args.seed, use_scipy): subj for subj in subjects}
        r1_mle: dict[str, OptResult] = {}
        for fut in as_completed(fut1):
            sid, mle = fut.result()
            r1_mle[sid] = mle
            print(f"  [range1][{sid}] MLE done  chi2={mle.chi2:.4f}  theta={mle.theta}")

        # build range-2 specs now that range-1 MLEs are known
        r2_specs: dict[str, ModelSpec] = {
            subj.subject_id: recentre_same_width(base_spec, r1_mle[subj.subject_id].theta)
            for subj in subjects
        }
        for subj in subjects:
            b = r2_specs[subj.subject_id]
            print(f"  [range2][{subj.subject_id}] bounds: " + ", ".join(
                f"{n}=[{b.params[n].lower:.4g},{b.params[n].upper:.4g}]" for n in free_names))

        # ---- wave 2: range-1 profiles + range-2 MLE, submitted together ---
        wave2 = {}
        for subj in subjects:
            for nm in names:
                fut = ex.submit(_profile_worker, "range1", subj, base_spec, nm,
                                r1_mle[subj.subject_id], args.n_points, args.n_starts,
                                args.seed, use_scipy)
                wave2[fut] = ("profile", subj.subject_id, nm)
        fut2_mle = {ex.submit(_fit_mle_worker, subj, r2_specs[subj.subject_id],
                              args.mle_starts, args.seed, use_scipy): subj
                   for subj in subjects}
        for fut, subj_for_fut in fut2_mle.items():
            wave2[fut] = ("mle", subj_for_fut.subject_id, None)

        r1_profiles: dict[str, dict] = {s.subject_id: {} for s in subjects}
        r2_mle: dict[str, OptResult] = {}
        for fut in as_completed(wave2):
            kind = wave2[fut][0]
            if kind == "profile":
                tag, sid, nm, pr = fut.result()
                r1_profiles[sid][nm] = pr
                print(f"  [range1][{sid}] profiled {nm:8s}  "
                     f"CI95=[{pr.ci_lower:.4g}, {pr.ci_upper:.4g}]  identifiable={pr.identifiable}")
            else:
                sid, mle = fut.result()
                r2_mle[sid] = mle
                print(f"  [range2][{sid}] MLE done  chi2={mle.chi2:.4f}  theta={mle.theta}")

        # ---- wave 3: range-2 profiles ---------------------------------------
        fut3 = {}
        for subj in subjects:
            for nm in names:
                fut = ex.submit(_profile_worker, "range2", subj, r2_specs[subj.subject_id],
                                nm, r2_mle[subj.subject_id], args.n_points, args.n_starts,
                                args.seed, use_scipy)
                fut3[fut] = (subj.subject_id, nm)

        r2_profiles: dict[str, dict] = {s.subject_id: {} for s in subjects}
        for fut in as_completed(fut3):
            tag, sid, nm, pr = fut.result()
            r2_profiles[sid][nm] = pr
            print(f"  [range2][{sid}] profiled {nm:8s}  "
                 f"CI95=[{pr.ci_lower:.4g}, {pr.ci_upper:.4g}]  identifiable={pr.identifiable}")

    elapsed = time.time() - t0
    print(f"\nAll optimisation done in {elapsed:.1f}s wall-clock (n_jobs={args.n_jobs}).")

    # ---- write range 1 -------------------------------------------------------
    r1_summaries = []
    for subj in subjects:
        run = ProfileRun(subject_id=subj.subject_id, spec=base_spec, mle=r1_mle[subj.subject_id])
        run.profiles = r1_profiles[subj.subject_id]
        r1_summaries.append(_write_subject(run, r1_dir, make_plots=not args.no_plots))
    r1_combined = pd.concat(r1_summaries, ignore_index=True)
    r1_combined.to_csv(r1_dir / "all_subjects_summary.csv", index=False)
    with open(r1_dir / "priors_used.json", "w", encoding="utf-8") as fh:
        json.dump({
            "range": "range1_original_paper",
            "model": {"name": base_spec.name, "beta_mode": base_spec.beta_mode,
                     "sigma_log10": base_spec.sigma_log10, "ci_levels": base_spec.ci_levels},
            "free_parameters": free_names,
            "fixed_values": base_spec.fixed_values,
            "bounds": _bounds_dict(base_spec, free_names),
            "run_settings": {"n_points": args.n_points, "n_starts": args.n_starts,
                             "mle_starts": args.mle_starts, "seed": args.seed,
                             "subjects": [s.subject_id for s in subjects], "params": names},
        }, fh, indent=2)

    # ---- write range 2 -------------------------------------------------------
    r2_summaries = []
    for subj in subjects:
        spec = r2_specs[subj.subject_id]
        run = ProfileRun(subject_id=subj.subject_id, spec=spec, mle=r2_mle[subj.subject_id])
        run.profiles = r2_profiles[subj.subject_id]
        r2_summaries.append(_write_subject(run, r2_dir, make_plots=not args.no_plots))
    r2_combined = pd.concat(r2_summaries, ignore_index=True)
    r2_combined.to_csv(r2_dir / "all_subjects_summary.csv", index=False)
    with open(r2_dir / "priors_used.json", "w", encoding="utf-8") as fh:
        json.dump({
            "range": "range2_mle_centered",
            "note": ("Same width as range 1 per parameter, re-centered on that subject's "
                    "range-1 MLE. Allowed to extend past range 1's [lower, upper] when the "
                    "MLE sits off-center; linear params (delta, d) are clamped >= 0."),
            "model": {"name": base_spec.name, "beta_mode": base_spec.beta_mode,
                     "sigma_log10": base_spec.sigma_log10, "ci_levels": base_spec.ci_levels},
            "free_parameters": free_names,
            "fixed_values": base_spec.fixed_values,
            "per_subject_bounds": {sid: _bounds_dict(r2_specs[sid], free_names) for sid in r2_specs},
            "per_subject_center_(range1_mle)": {sid: r1_mle[sid].theta for sid in r1_mle},
            "run_settings": {"n_points": args.n_points, "n_starts": args.n_starts,
                             "mle_starts": args.mle_starts, "seed": args.seed,
                             "subjects": [s.subject_id for s in subjects], "params": names},
        }, fh, indent=2)

    # ---- comparison summary ---------------------------------------------------
    r1c = r1_combined.copy(); r1c["range"] = "range1_original_paper"
    r2c = r2_combined.copy(); r2c["range"] = "range2_mle_centered"
    comparison = pd.concat([r1c, r2c], ignore_index=True)
    comparison = comparison.sort_values(["subject_id", "parameter", "range"])
    comparison.to_csv(out_dir / "range_comparison_summary.csv", index=False)

    print(f"\nDone.")
    print(f"  Range 1 (original paper) -> {r1_dir}")
    print(f"  Range 2 (MLE-centered)   -> {r2_dir}")
    print(f"  Comparison               -> {out_dir / 'range_comparison_summary.csv'}")


if __name__ == "__main__":
    main()
