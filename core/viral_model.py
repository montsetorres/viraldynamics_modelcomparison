"""
Viral dynamic model with time-dependent infectivity (Vaidya et al. 2018).
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Sequence
import numpy as np


@dataclass
class ViralParams:
    beta0: float = 4.20e-7
    beta_inf: float = 7.60e-8
    k: float = 0.049
    tau: float = 11.0
    delta: float = 0.812
    p: float = 12962.0
    d: float = 0.032
    c: float = 23.0
    V0: float = 1e-3
    T0: float = 1e4
    I0: float = 0.0


    def as_dict(self) -> dict:
        return asdict(self)


# Free parameters estimated jointly per the paper:
#   "We estimated six parameters β∞, β0, k, δ, d, and p from the data fitting"
#   (Vaidya et al. 2018, Methods).
FREE_PARAM_NAMES = ("beta0", "beta_inf", "k", "delta", "p", "d")

# Special parameter handling:
#   tau (transition time):
#     - TIME-DEPENDENT MODEL: Grid-searched 1-day increments (1-30 days)
#       NOT a free parameter; handled separately in abc_pipeline
#     - CONSTANT-BETA MODEL: Not used (ignored; beta(t) = beta0 always)
#
# Per-paper fixed values (Vaidya et al. 2018):
#   c = 23/day (virion clearance)
#   V0 = 1e-3 vRNA/ml (initial viral load)
#   T0 = 1e4 cells/ml (initial target cells)
#   I0 = 0 cells/ml (initial infected cells)
#
# These can be optimized in LS/PL methods but are fixed in ABC.
FIXED_PARAM_NAMES = ("c", "V0", "I0", "T0")


def beta_of_t(t: float, p: ViralParams) -> float:
    if t <= p.tau:
        return p.beta0
    return p.beta_inf + (p.beta0 - p.beta_inf) * np.exp(-p.k * (t - p.tau))


def rhs(t: float, y: np.ndarray, p: ViralParams) -> np.ndarray:
    T, I, V = y
    b = beta_of_t(t, p)
    dT = p.d*p.T0 - p.d * T - b * T * V #1e4: is the fixed value for T0
    dI = b * T * V - p.delta * I
    dV = p.p * I - p.c * V
    return np.array([dT, dI, dV])


_VL_HARD_CAP = 1e15


def _scipy_solve(t_grid: np.ndarray, p: ViralParams) -> np.ndarray:
    from scipy.integrate import solve_ivp
    y0 = np.array([p.T0, p.I0, p.V0])
    t_end = max(float(t_grid[-1]), 1e-9)
    sol = solve_ivp(
        fun=lambda t, y: rhs(t, y, p),
        t_span=(0.0, t_end), y0=y0, t_eval=t_grid,
        method="LSODA", rtol=1e-6, atol=1e-9,
    )
    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")
    return sol.y


def _rk4_solve(t_grid: np.ndarray, p: ViralParams, dt_max: float = 0.05) -> np.ndarray:
    t_grid = np.asarray(t_grid, dtype=float)
    out = np.empty((3, len(t_grid)))
    y = np.array([p.T0, p.I0, p.V0], dtype=float)
    eval_times = np.unique(np.concatenate([[0.0], t_grid]))
    idx_map = {float(tt): k_idx for k_idx, tt in enumerate(t_grid)}
    t_cur = 0.0
    if 0.0 in idx_map:
        out[:, idx_map[0.0]] = y
    with np.errstate(over="ignore", invalid="ignore"):
        for j in range(1, len(eval_times)):
            t_target = float(eval_times[j])
            n_steps = max(1, int(np.ceil((t_target - t_cur) / dt_max)))
            h = (t_target - t_cur) / n_steps
            for _ in range(n_steps):
                k1 = rhs(t_cur, y, p)
                k2 = rhs(t_cur + 0.5 * h, y + 0.5 * h * k1, p)
                k3 = rhs(t_cur + 0.5 * h, y + 0.5 * h * k2, p)
                k4 = rhs(t_cur + h, y + h * k3, p)
                y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                y = np.maximum(y, 0.0)
                t_cur = t_cur + h
                if not np.all(np.isfinite(y)) or np.any(y > _VL_HARD_CAP):
                    raise RuntimeError("ODE blow-up")
            if t_target in idx_map:
                out[:, idx_map[t_target]] = y
    return out


def simulate(t_grid, params, use_scipy=True):
    t_grid = np.asarray(t_grid, dtype=float)
    if use_scipy:
        try:
            Y = _scipy_solve(t_grid, params)
        except ImportError:
            Y = _rk4_solve(t_grid, params)
    else:
        Y = _rk4_solve(t_grid, params)
    return {"t": t_grid, "T": Y[0], "I": Y[1], "V": Y[2]}


def viral_load_log10(t_grid, params, floor=1e-3, use_scipy=True):
    out = simulate(t_grid, params, use_scipy=use_scipy)
    V = np.maximum(out["V"], floor)
    return np.log10(V)
