"""
Core modules for the Vaidya viral dynamics model.

Exports:
  - ViralParams, FREE_PARAM_NAMES, viral_load_log10  (viral_model)
  - SubjectData  (data_loader)
  - fast_ode_solver  (fast_ode)
  - compute_aic_bic  (model_selection)
  - summarize_posterior, plot_posterior_grid  (plot_results)
"""

from .viral_model import ViralParams, FREE_PARAM_NAMES, viral_load_log10
from .data_loader import SubjectData
from .fast_ode import fast_ode_solver
from .model_selection import compute_aic_bic
from .plot_results import summarize_posterior, plot_posterior_grid

__all__ = [
    "ViralParams",
    "FREE_PARAM_NAMES",
    "viral_load_log10",
    "SubjectData",
    "fast_ode_solver",
    "compute_aic_bic",
    "summarize_posterior",
    "plot_posterior_grid",
]
