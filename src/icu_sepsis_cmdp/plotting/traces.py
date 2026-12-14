"""Shared LP and EXP checkpoint plots."""

from pathlib import Path

import pandas as pd
import seaborn as sns

from ..solvers import FEASIBILITY_TOL
from .theme import save

# Keep method colors consistent when a panel contains only a subset of the runs.
COLORS = {
    "NPG-PD": "#0072B2",
    "ADMM": "#D55E00",
    "PD-PG": "#475569",
    "NPG-PD normalized": "#CC79A7",
    "ALM-NPG": "#009E73",
    "ALM-NPG normalized": "#7C3AED",
    "Optimistic NPG-PD": "#E69F00",
    "Optimistic NPG-PD normalized": "#56B4E9",
    "Fixed entropy NPG": "#9A3412",
    "Annealed entropy NPG": "#BE123C",
    "ADMM relaxed": "#E69F00",
    "ADMM adaptive": "#0F766E",
    "ADMM rho=4": "#92400E",
    "Clarabel": "#475569",
    "L-BFGS-B": "#56B4E9",
    "Newton": "#009E73",
}


def method_palette(frame: pd.DataFrame) -> dict[str, str] | str:
    # Supplementary step-size controls have run-specific method names.
    return COLORS if frame.method.isin(COLORS).all() else "husl"


def ordered_trace(rows: pd.DataFrame) -> pd.DataFrame:
    keys = ["problem", "method", "variant", "iteration"]
    if rows.duplicated(keys).any():
        raise ValueError("Duplicate checkpoint")
    return rows.sort_values("iteration", kind="stable")


def trace_grid(frame: pd.DataFrame, metrics: dict[str, str]) -> sns.FacetGrid:
    """Compare groups side by side, sharing the scale of each metric."""
    data = frame.melt(
        id_vars=["group", "method", "variant", "updates"],
        value_vars=list(metrics),
        var_name="metric",
    )
    data["metric"] = data.metric.replace(metrics)
    grid = sns.relplot(
        data=data,
        x="updates",
        y="value",
        row="metric",
        col="group",
        hue="method",
        style="variant" if frame.variant.nunique() > 1 else "method",
        palette=method_palette(frame),
        kind="line",
        estimator=None,
        errorbar=None,
        sort=False,
        height=3.3,
        aspect=1.45,
        facet_kws={"sharey": "row"},
    )
    grid.set_titles("{col_name} · {row_name}")
    grid.set_axis_labels("Updates", "")
    grid.axes[0, 0].set_xscale("symlog", linthresh=10)
    grid.set(xlim=(0, None))
    if "tau" in metrics or "violation_kl" in metrics:
        # LP has no KL constraint. Expose ticks normally hidden by shared axes.
        grid.axes[-1, 0].set_visible(False)
        grid.axes[-2, 0].tick_params(labelbottom=True)
        grid.axes[-2, 0].set_xlabel("Updates", visible=True)
        grid.axes[-1, 1].tick_params(labelleft=True)
    return grid


def signed_scale(grid: sns.FacetGrid) -> None:
    """Keep both signs and zero visible at the budget tolerance."""
    for ax in grid.axes[:, 0]:
        ax.set_yscale("symlog", linthresh=FEASIBILITY_TOL)
        ax.yaxis.get_major_locator().set_params(numticks=6)
        ax.margins(y=0.05)
    grid.refline(y=0, color="0.4", linestyle="-", lw=0.8)
    grid.tight_layout()


def plot_deviations(frame: pd.DataFrame, out: Path) -> None:
    metrics = {
        "violation1": "High SOFA (steps)",
        "violation2": "Weighted dose (steps)",
    }
    if "EXP" in frame.group.values:
        metrics["violation_kl"] = "Trajectory KL (nat)"
    grid = trace_grid(frame, metrics)
    signed_scale(grid)
    grid.refline(y=FEASIBILITY_TOL, color="green", linestyle="--", lw=1)
    grid.figure.suptitle(
        f"Cost − budget   ·   Green dashed line at +{FEASIBILITY_TOL:g} (feasibility limit)",
        y=1.03,
    )
    save(grid.figure, out / "budget_deviations.png")
