"""
pl_config.py
============
Model-version configuration for the profile-likelihood analysis.

This module turns the JSON prior file (``pl_priors.json``) into a single
``ModelSpec`` object that the rest of the pipeline asks questions of:

  * which parameters are *free* (profiled and re-optimised) and which are
    *fixed*;
  * what prior range / scale (linear vs log) each free parameter has;
  * how to map a parameter between its natural (linear) value and the
    "optimiser space" the optimiser actually works in (log10 for loguniform
    parameters, identity for uniform parameters);
  * how to assemble a full ``ViralParams`` object for the simulator, applying
    the chosen *model version* (time-dependent vs constant infectivity).

The "versions of the model" the user asked for are all expressed here:
changing ``beta_mode`` to ``"constant"`` automatically drops ``beta_inf``,
``k`` and ``tau`` from the free set and forces the simulator to a constant
``beta(t) = beta0``; flipping any parameter's ``role`` between ``"free"`` and
``"fixed"`` in the JSON (or via ``overrides``) reshapes the analysis without
touching any other file. The ODE system is always the same three equations.

Inputs : pl_priors.json (path) and optional Python overrides.
Outputs: a ModelSpec instance used by pl_likelihood, pl_optimizer, pl_profile.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from viral_model import ViralParams


# Parameters that the constant-infectivity version does not use. When
# beta_mode == "constant", beta(t) collapses to beta0 for all t, so these are
# removed from the free set and neutralised in the simulator.
_BETA_SHAPE_PARAMS = ("beta_inf", "k", "tau")


@dataclass
class ParamSpec:
    """Prior / role description for a single parameter."""
    name: str
    role: str                      # "free" or "fixed"
    distribution: str | None = None  # "uniform" | "loguniform" (free only)
    lower: float | None = None
    upper: float | None = None
    value: float | None = None     # fixed value (fixed only)

    @property
    def is_log(self) -> bool:
        return self.distribution == "loguniform"


@dataclass
class ModelSpec:
    """A fully-resolved description of one model version + its priors."""
    params: dict[str, ParamSpec]
    beta_mode: str = "time_dependent"
    sigma_log10: float = 0.3
    ci_levels: dict[str, float] = field(default_factory=lambda: {"68": 1.0, "95": 3.84})
    constraints: list[str] = field(default_factory=list)
    name: str = "vaidya2018"

    # ---- construction -----------------------------------------------------
    @classmethod
    def from_json(cls, path: str | Path, overrides: dict | None = None) -> "ModelSpec":
        """Build a ModelSpec from the JSON prior file.

        ``overrides`` may contain:
          * ``beta_mode``: "time_dependent" | "constant"
          * ``sigma_log10``: float
          * ``fix``: {name: value}  -> force a parameter fixed at value
          * ``free``: [names]       -> force parameters free (use prior bounds)
        This lets a caller spin up a model *version* programmatically without
        editing the JSON.
        """
        with open(path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)

        model = cfg.get("model", {})
        params: dict[str, ParamSpec] = {}
        for name, entry in cfg["parameters"].items():
            if name.startswith("_"):
                continue
            params[name] = ParamSpec(
                name=name,
                role=entry.get("role", "free"),
                distribution=entry.get("distribution"),
                lower=entry.get("lower"),
                upper=entry.get("upper"),
                value=entry.get("value"),
            )

        spec = cls(
            params=params,
            beta_mode=model.get("beta_mode", "time_dependent"),
            sigma_log10=float(model.get("sigma_log10", 0.3)),
            ci_levels={k: float(v) for k, v in model.get("ci_levels", {"68": 1.0, "95": 3.84}).items()},
            constraints=[c for c in cfg.get("constraints", []) if isinstance(c, str)],
            name=model.get("name", "vaidya2018"),
        )

        if overrides:
            spec._apply_overrides(overrides)
        return spec

    def _apply_overrides(self, ov: dict) -> None:
        if "beta_mode" in ov:
            self.beta_mode = ov["beta_mode"]
        if "sigma_log10" in ov:
            self.sigma_log10 = float(ov["sigma_log10"])
        for name, val in (ov.get("fix") or {}).items():
            self.params[name].role = "fixed"
            self.params[name].value = float(val)
        for name in (ov.get("free") or []):
            self.params[name].role = "free"

    # ---- parameter sets ---------------------------------------------------
    @property
    def free_names(self) -> list[str]:
        """Names of parameters that are estimated/profiled, in a stable order,
        after applying the model version (constant beta drops beta-shape
        parameters)."""
        names = [n for n, p in self.params.items() if p.role == "free"]
        if self.beta_mode == "constant":
            names = [n for n in names if n not in _BETA_SHAPE_PARAMS]
        return names

    @property
    def fixed_values(self) -> dict[str, float]:
        """Fixed values for every parameter not in ``free_names`` for which a
        constant value is known (role == fixed, or beta-shape params that the
        constant-beta version neutralises)."""
        out: dict[str, float] = {}
        for n, p in self.params.items():
            if p.role == "fixed":
                out[n] = float(p.value)
        if self.beta_mode == "constant":
            # k and tau are inert; beta_inf is tied to beta0 at build time.
            out.setdefault("k", 0.0)
            out.setdefault("tau", 0.0)
        return out

    # ---- optimiser-space transforms --------------------------------------
    def to_opt(self, name: str, value: float) -> float:
        """Natural (linear) value -> optimiser coordinate."""
        return float(np.log10(value)) if self.params[name].is_log else float(value)

    def from_opt(self, name: str, x: float) -> float:
        """Optimiser coordinate -> natural (linear) value."""
        return float(10.0 ** x) if self.params[name].is_log else float(x)

    def bounds_opt(self) -> list[tuple[float, float]]:
        """Box bounds (in optimiser space) for the free parameters, ordered as
        ``free_names``."""
        b = []
        for n in self.free_names:
            p = self.params[n]
            b.append((self.to_opt(n, p.lower), self.to_opt(n, p.upper)))
        return b

    def pack(self, theta: dict[str, float]) -> np.ndarray:
        """Free-parameter dict (natural values) -> optimiser-space vector."""
        return np.array([self.to_opt(n, theta[n]) for n in self.free_names], dtype=float)

    def unpack(self, x: Sequence[float]) -> dict[str, float]:
        """Optimiser-space vector -> free-parameter dict (natural values)."""
        return {n: self.from_opt(n, xi) for n, xi in zip(self.free_names, x)}

    # ---- nominal / starting values ---------------------------------------
    def nominal(self) -> dict[str, float]:
        """A reasonable nominal value per free parameter, used for warm starts.
        Uses the ViralParams defaults where available, else the geometric or
        arithmetic midpoint of the prior."""
        defaults = ViralParams().as_dict()
        out: dict[str, float] = {}
        for n in self.free_names:
            p = self.params[n]
            v = defaults.get(n)
            if v is None or not (p.lower <= v <= p.upper):
                v = (np.sqrt(p.lower * p.upper) if p.is_log
                     else 0.5 * (p.lower + p.upper))
            out[n] = float(v)
        return out

    def grid_for(self, name: str, n_points: int) -> np.ndarray:
        """A sweep grid across a parameter's full prior range, on the natural
        scale, spaced according to its distribution (log for loguniform)."""
        p = self.params[name]
        if p.is_log:
            return np.logspace(np.log10(p.lower), np.log10(p.upper), n_points)
        return np.linspace(p.lower, p.upper, n_points)

    # ---- simulator assembly ----------------------------------------------
    def build_params(self, free: dict[str, float],
                     override: dict[str, float] | None = None) -> ViralParams:
        """Assemble a full ViralParams object from free values + fixed values,
        applying the model version. ``override`` pins extra parameters (used to
        clamp the profiled parameter at a grid value)."""
        vals = dict(self.fixed_values)
        vals.update(free)
        if override:
            vals.update(override)
        if self.beta_mode == "constant":
            # beta(t) = beta0 for all t  <=>  beta_inf = beta0, k = 0.
            vals["beta_inf"] = vals.get("beta0", ViralParams().beta0)
            vals["k"] = 0.0
            vals["tau"] = 0.0
        # Keep only recognised ViralParams fields.
        allowed = set(ViralParams().as_dict().keys())
        vals = {k: v for k, v in vals.items() if k in allowed}
        return ViralParams(**vals)

    def check_constraints(self, theta: dict[str, float]) -> bool:
        """Return True if all hard constraints hold for these natural values."""
        if self.beta_mode == "constant":
            return True
        for c in self.constraints:
            if c.replace(" ", "") == "beta_inf<beta0":
                if "beta_inf" in theta and "beta0" in theta:
                    if not (theta["beta_inf"] < theta["beta0"]):
                        return False
        return True
