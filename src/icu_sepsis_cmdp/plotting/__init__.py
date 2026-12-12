"""Publication-grade figure renderers for clinical-LP and trajectory-KL experiments."""

from .clinical import plot_benchmark, plot_dual_phase
from .data import (
    ClinicalTrace,
    ParetoGrid,
    TableInput,
    as_dataframe,
    bool_column,
    float_column,
    format_action_tick,
    prepare_clinical_trace,
    prepare_exp_trace,
    prepare_frontier_frame,
    prepare_pareto_grid,
    prepare_profiles_frame,
)
from .frontier import plot_kl_frontier
from .pareto import plot_pareto
from .theme import (
    GRID_ALPHA,
    LOG_FLOOR,
    PALETTE,
    PUBLICATION_RC,
    SAVE_DPI,
    SeriesStyle,
    configure_symlog_x,
    configure_symlog_y,
    figure_legend,
    publication_context,
    resolve_series_style,
    save_figure,
    set_panel_title,
    shade_feasibility_region,
    style_axes,
)
from .stability import plot_spectrum
from .trajectory import plot_exp_benchmark

__all__ = [
    "ClinicalTrace",
    "GRID_ALPHA",
    "LOG_FLOOR",
    "PALETTE",
    "PUBLICATION_RC",
    "ParetoGrid",
    "SAVE_DPI",
    "SeriesStyle",
    "TableInput",
    "as_dataframe",
    "bool_column",
    "configure_symlog_x",
    "configure_symlog_y",
    "figure_legend",
    "float_column",
    "format_action_tick",
    "plot_benchmark",
    "plot_dual_phase",
    "plot_exp_benchmark",
    "plot_kl_frontier",
    "plot_pareto",
    "plot_spectrum",
    "prepare_clinical_trace",
    "prepare_exp_trace",
    "prepare_frontier_frame",
    "prepare_pareto_grid",
    "prepare_profiles_frame",
    "publication_context",
    "resolve_series_style",
    "save_figure",
    "set_panel_title",
    "shade_feasibility_region",
    "style_axes",
]
