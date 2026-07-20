"""
pl_plot.py
==========
Rendering of profile-likelihood curves in the project's grey-lavender palette.

Each plot shows delta-chi2 against the profiled parameter, the Wilks 95%
threshold line, the location of the maximum-likelihood estimate, and a shaded
confidence band between the two threshold crossings. Loguniform parameters are
drawn on a log x-axis. These are diagnostic plots: a parabolic well means the
parameter is identifiable; a curve that stays under the threshold out to a
prior edge means it is practically non-identifiable on that side.

Inputs : ProfileResult / ProfileRun objects (pl_profile).
Outputs: one PNG per parameter, written to the run's output directory.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Grey-lavender palette (matches the project document template).
PLUM   = "#3D3268"
PURPLE = "#5C5490"
LAV    = "#8278B4"
LIGHT  = "#A89EC4"
FILL   = "#D8D3EC"
BG     = "#EDE9F6"
INK    = "#2A2833"


def _is_log(spec, name) -> bool:
    try:
        return spec.params[name].is_log
    except Exception:
        return False


def plot_profile(pr, out_path, spec=None, ci_label: str = "95%"):
    """Plot a single ProfileResult to ``out_path``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=130)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    v = np.asarray(pr.values, dtype=float)
    d = np.asarray(pr.delta, dtype=float)
    good = np.isfinite(d)

    ax.plot(v[good], d[good], "-o", color=PURPLE, mfc=LAV, mec=PLUM,
            ms=4.5, lw=1.8, zorder=3, label="profile  $\\Delta\\chi^2$")

    # Threshold line + CI band.
    thr = pr.threshold
    ax.axhline(thr, color=LAV, ls="--", lw=1.4, zorder=2,
               label=f"{ci_label} threshold ({thr:.2f})")
    lo, hi = pr.ci_lower, pr.ci_upper
    if np.isfinite(lo) and np.isfinite(hi):
        ax.axvspan(lo, hi, color=FILL, alpha=0.55, zorder=1,
                   label=f"{ci_label} CI")
    # MLE marker.
    ax.axvline(pr.mle_value, color=PLUM, ls=":", lw=1.4, zorder=2,
               label="MLE")

    if spec is not None and _is_log(spec, pr.name):
        ax.set_xscale("log")

    ax.set_xlabel(pr.name, color=INK, fontsize=11)
    ax.set_ylabel(r"$\Delta\chi^2$", color=INK, fontsize=11)
    title = f"Profile likelihood — {pr.name}"
    title += "   (identifiable)" if pr.identifiable else "   (non-identifiable)"
    ax.set_title(title, color=PLUM, fontsize=12, fontweight="bold")

    finite_d = d[good]
    ymax = max(thr * 1.6, float(np.nanpercentile(finite_d, 95)) if finite_d.size else thr * 1.6)
    ax.set_ylim(-0.2, ymax)
    ax.grid(True, color=BG, lw=0.8)
    for s in ax.spines.values():
        s.set_color(LIGHT)
    ax.tick_params(colors=INK, labelsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def plot_run(run, out_dir):
    """Plot every profile in a ProfileRun. Returns the list of PNG paths."""
    out_dir = Path(out_dir)
    paths = []
    for name, pr in run.profiles.items():
        p = out_dir / f"profile_{name}.png"
        plot_profile(pr, p, spec=run.spec)
        paths.append(str(p))
    return paths
