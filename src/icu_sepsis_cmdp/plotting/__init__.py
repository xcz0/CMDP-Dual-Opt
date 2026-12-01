"""Experiment figure renderers for clinical-LP and trajectory-KL lines."""

from .clinical import plot_benchmark, plot_pareto
from .trajectory import plot_exp_benchmark, plot_kl_frontier

__all__ = [
    "plot_benchmark",
    "plot_exp_benchmark",
    "plot_kl_frontier",
    "plot_pareto",
]
