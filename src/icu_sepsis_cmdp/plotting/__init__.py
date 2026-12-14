"""Render figures from experiment tables and reference solutions."""

from .clinical import plot_benchmark
from .frontier import plot_kl_frontier
from .pareto import plot_pareto
from .stability import plot_spectrum
from .trajectory import plot_exp_benchmark, plot_exp_race

__all__ = [
    "plot_benchmark",
    "plot_exp_benchmark",
    "plot_exp_race",
    "plot_kl_frontier",
    "plot_pareto",
    "plot_spectrum",
]
