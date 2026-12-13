"""Seaborn/Matplotlib figure renderers for clinical-LP and trajectory-KL experiments."""

from .clinical import plot_benchmark, plot_dual_phase
from .data import (
    format_action_tick,
    prepare_clinical_trace,
    prepare_exp_trace,
    prepare_frontier_frame,
    prepare_pareto_table,
)
from .frontier import plot_kl_frontier
from .pareto import plot_pareto
from .stability import plot_spectrum
from .theme import (
    LOG_FLOOR,
    PALETTE,
    SAVE_DPI,
    configure_symlog_x,
    configure_symlog_y,
    figure_legend,
    finalize_grid_legend,
    publication_context,
    save_figure,
    series_style_maps,
    set_panel_title,
    shade_feasibility_region,
)
from .trajectory import plot_exp_benchmark, plot_exp_race

__all__ = [
    "LOG_FLOOR",
    "PALETTE",
    "SAVE_DPI",
    "configure_symlog_x",
    "configure_symlog_y",
    "figure_legend",
    "finalize_grid_legend",
    "format_action_tick",
    "plot_benchmark",
    "plot_dual_phase",
    "plot_exp_benchmark",
    "plot_exp_race",
    "plot_kl_frontier",
    "plot_pareto",
    "plot_spectrum",
    "prepare_clinical_trace",
    "prepare_exp_trace",
    "prepare_frontier_frame",
    "prepare_pareto_table",
    "publication_context",
    "save_figure",
    "series_style_maps",
    "set_panel_title",
    "shade_feasibility_region",
]
