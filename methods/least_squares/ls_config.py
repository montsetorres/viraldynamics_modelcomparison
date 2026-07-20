"""
ls_config.py
============
Model-version configuration for Least Squares fitting.

Mirrors the structure of pl_config.py so both pipelines share the same
vocabulary: free vs. fixed parameters, log vs. linear scale, beta_mode,
and constraint checking.

The key idea is that *all model variations live here*. To change the model:
  - Edit pl_priors.json to toggle a parameter's role between "free" / "fixed"
  - Or pass ``overrides`` at runtime without touching the JSON at all

The ODE in viral_model.py is never modified. Only which parameters are
estimated vs. held constant changes.

Inputs : pl_priors.json (or any compatible JSON), optional Python overrides
Outputs: an LSModelSpec used by ls_objective.py and ls_optimizer.py
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from viral_model import ViralParams


# Parameters that are irrelevant when beta_mode == "constant".
_BETA_SHAPE_PARAMS = ("beta_inf", "k", "tau")


@dataclass
class ParamSpec:
    """Prior / role description for one parameter."""
    name: str
    role: str                        # "free" or "fixed"
    distribution: str | None = None  # "loguniform" | "uniform"
    lower: float | None = None
    upper: float | None = None
    value: float | None = None       # used when role == "fixed"

    @property
    def is_log(self) -> bool:
        return self.distribution == "loguniform"


@dataclass
class LSModelSpec:
    """Fully-resolved description of one model version for LS fitting."""
    params: dict[str, ParamSpec]
    beta_mode: str = "time_dependent"
    constraints: list[str] = field(default_factory=list)
    name: str = "vaidya2018"

    # ---- construction -------------------------------------------------
    @classmethod
    def from_json(cls, path: str | Path, overrides: dict | None = None) -> "LSModelSpec":
        """Build from a JSON config file (same format as pl_priors.json).

        ``overrides`` keys:
          - ``beta_mode``: "time_dependent" | "constant"
          - ``fix``:  {param_name: value}  — force parameters fixed
          - ``free``: [param_names]         — force parameters free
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
            constraints=[c for c in cfg.get("constraints", []) if isinstance(c, str)],
            name=model.get("name", "vaidya2018"),
        )
        if overrides:
            spec._apply_overrides(overrides)
        return spec

    def _apply_overrides(self, ov: dict) -> None:
        if "beta_mode" in ov:
            self.beta_mode = ov["beta_mode"]
        for name, val in (ov.get("fix") or {}).items():
            if name in self.params:
                self.params[name].role = "fixed"
                self.params[name].value = float(val)
        for name in (ov.get("free") or []):
            if name in self.params:
                self.params[name].role = "free"

    # ---- parameter sets -----------------------------------------------
    @property
    def free_names(self) -> list[str]:
        """Ordered list of parameters that will be estimated."""
        names = [n for n, p in self.params.items() if p.role == "free"]
        if self.beta_mode == "constant":
            names = [n for n in names if n not in _BETA_SHAPE_PARAMS]
        return names

    @property
    def fixed_values(self) -> dict[str, float]:
        """Values for all parameters held constant during fitting."""
        out: dict[str, float] = {}
        for n, p in self.params.items():
            if p.role == "fixed" and p.value is not None:
                out[n] = float(p.value)
        if self.beta_mode == "constant":
            out.setdefault("k", 0.0)
            out.setdefault("tau", 0.0)
        return out

    # ---- optimiser-space transforms -----------------------------------
    def to_opt(self, name: str, value: float) -> float:
        """Natural value → optimiser coordinate (log10 for loguniform params)."""
        return float(np.log10(value)) if self.params[name].is_log else float(value)

    def from_opt(self, name: str, x: float) -> float:
        """Optimiser coordinate → natural value."""
        return float(10.0 ** x) if self.params[name].is_log else float(x)

    def bounds_opt(self) -> list[tuple[float, float]]:
        """Box bounds in optimiser space for each free parameter."""
        bounds = []
        for n in self.free_names:
            p = self.params[n]
            bounds.append((self.to_opt(n, p.lower), self.to_opt(n, p.upper)))
        return bounds

    def pack(self, theta: dict[str, float]) -> np.ndarray:
        """Free-parameter dict (natural scale) → optimiser vector."""
        return np.array([self.to_opt(n, theta[n]) for n in self.free_names], dtype=float)

    def unpack(self, x: Sequence[float]) -> dict[str, float]:
        """Optimiser vector → free-parameter dict (natural scale)."""
        return {n: self.from_opt(n, xi) for n, xi in zip(self.free_names, x)}

    # ---- starting values ----------------------------------------------
    def nominal(self) -> dict[str, float]:
        """Reasonable starting point for each free parameter.

        Uses ViralParams defaults when they fall inside prior bounds,
        otherwise falls back to the geometric or arithmetic midpoint.
        """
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

    # ---- simulator assembly -------------------------------------------
    def build_params(self, free: dict[str, float],
                     override: dict[str, float] | None = None) -> ViralParams:
        """Merge free + fixed values into a ViralParams object.

        ``override`` pins additional parameters (e.g. during a grid scan).
        """
        vals = dict(self.fixed_values)
        vals.update(free)
        if override:
            vals.update(override)
        if self.beta_mode == "constant":
            vals["beta_inf"] = vals.get("beta0", ViralParams().beta0)
            vals["k"] = 0.0
            vals["tau"] = 0.0
        allowed = set(ViralParams().as_dict().keys())
        vals = {k: v for k, v in vals.items() if k in allowed}
        return ViralParams(**vals)

    def check_constraints(self, theta: dict[str, float]) -> bool:
        """Return True if all hard constraints are satisfied."""
        if self.beta_mode == "constant":
            return True
        for c in self.constraints:
            if c.replace(" ", "") == "beta_inf<beta0":
                if "beta_inf" in theta and "beta0" in theta:
                    if not (theta["beta_inf"] < theta["beta0"]):
                        return False
        return True
