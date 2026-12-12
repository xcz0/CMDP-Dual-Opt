"""Render side-by-side LP vs. EXP last-iterate stability benchmark figures."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .._types import PathLike
from ..solvers import FEASIBILITY_TOL
from .data import EXP_METHODS, TableInput, prepare_exp_trace
from .frontier import plot_kl_frontier
from .theme import (
    PALETTE,
    configure_symlog_x,
    configure_symlog_y,
    figure_legend,
    publication_context,
    save_figure,
    set_panel_title,
    shade_feasibility_region,
    style_axes,
)

_METHOD_COLORS: dict[str, str] = {
    "NPG-PD": PALETTE["blue"],
    "ADMM": PALETTE["vermilion"],
}

_PROBLEM_TITLES: dict[str, str] = {
    "LP": "Clinical LP",
    "EXP": "Trajectory-KL EXP",
}


@dataclass(frozen=True)
class _ExpPanelSpec:
    filename: str
    fields: tuple[str, ...]
    short_names: tuple[str, ...]
    ylabels: tuple[str, ...]
    kind: Literal["gap", "deviation", "multipliers"]


_EXP_PANEL_SPECS: tuple[_ExpPanelSpec, ...] = (
    _ExpPanelSpec(
        filename="duality_gap.png",
        fields=("duality_gap",),
        short_names=("signed Bellman gap",),
        ylabels=(r"Signed gap $g(\lambda_+) - J_R(\pi)$",),
        kind="gap",
    ),
    _ExpPanelSpec(
        filename="budget_deviations.png",
        fields=("violation1", "violation2", "violation_kl"),
        short_names=("high-SOFA", "high-dose", "path KL"),
        ylabels=(
            r"SOFA $J_{\mathrm{SOFA}} - d_{\mathrm{SOFA}}$",
            r"Dose $J_{\mathrm{dose}} - d_{\mathrm{dose}}$",
            r"Path KL $J_{\mathrm{KL}} - d_{\mathrm{KL}}$ (nat)",
        ),
        kind="deviation",
    ),
    _ExpPanelSpec(
        filename="multipliers.png",
        fields=("lambda1", "lambda2", "tau"),
        short_names=("SOFA price", "dose price", "KL temperature"),
        ylabels=(
            r"SOFA price $\lambda_{\mathrm{SOFA}}$ (/step)",
            r"Dose price $\lambda_{\mathrm{dose}}$ (/step)",
            r"KL temperature $\tau$ (/nat)",
        ),
        kind="multipliers",
    ),
)


def _render_exp_benchmark_figure(
    spec: _ExpPanelSpec,
    last_df: pd.DataFrame,
    references: Mapping[str, Mapping[str, Any]],
) -> Figure:
    nrows = len(spec.fields)
    fig = Figure(
        figsize=(9.8, 4.1 if nrows == 1 else 8.2),
        layout="constrained",
    )
    gs = fig.add_gridspec(nrows, 2)

    by_problem = {
        problem: (
            last_df.loc[last_df["problem"] == problem]
            if not last_df.empty and "problem" in last_df.columns
            else pd.DataFrame()
        )
        for problem in ("LP", "EXP")
    }
    max_updates = (
        float(last_df["updates"].to_numpy(dtype=float).max())
        if not last_df.empty and "updates" in last_df.columns
        else 50.0
    )

    handles: list[Artist] = []
    labels: list[str] = []
    has_feasible_dots = False
    has_reference_line = False
    panel_idx = 0

    for row_idx, (field, short_name, ylabel) in enumerate(
        zip(spec.fields, spec.short_names, spec.ylabels, strict=True)
    ):
        row_axes: dict[str, Axes] = {}
        if row_idx < 2:
            ax_lp = fig.add_subplot(gs[row_idx, 0])
            ax_exp = fig.add_subplot(gs[row_idx, 1], sharey=ax_lp)
            ax_exp.tick_params(labelleft=False)
            row_axes["LP"] = ax_lp
            row_axes["EXP"] = ax_exp
        else:
            # Row 3 (trajectory KL) exists only for EXP: keep an independent y-axis
            # with full left tick labels instead of suppressing ticks via sharey.
            row_axes["EXP"] = fig.add_subplot(gs[row_idx, 1])

        # Compute combined row values so shared LP/EXP panels cover both series cleanly.
        row_values_list: list[np.ndarray] = []
        for problem in row_axes:
            prob_df = by_problem[problem]
            if not prob_df.empty and field in prob_df.columns:
                vals = np.asarray(
                    pd.to_numeric(prob_df[field], errors="coerce"),
                    dtype=float,
                )
                row_values_list.append(vals[np.isfinite(vals)])
        combined_vals = (
            np.concatenate(row_values_list)
            if row_values_list
            else np.empty(0, dtype=float)
        )

        for problem, ax in row_axes.items():
            prob_df = by_problem[problem]
            present_methods = (
                [m for m in EXP_METHODS if m in set(prob_df["method"].tolist())]
                if not prob_df.empty
                else []
            )

            if present_methods and field in prob_df.columns:
                for method in present_methods:
                    sub = prob_df.loc[prob_df["method"] == method]
                    if sub.empty:
                        continue
                    x_vals = sub["updates"].to_numpy(dtype=float)
                    y_vals = sub[field].to_numpy(dtype=float)
                    if not np.isfinite(y_vals).any():
                        continue
                    color = _METHOD_COLORS[method]
                    lw = 1.45 if method == "NPG-PD" else 1.25
                    ax.plot(
                        x_vals,
                        y_vals,
                        color=color,
                        lw=lw,
                        alpha=0.90,
                        zorder=3,
                    )
                    handles.append(Line2D([0], [0], color=color, lw=1.5))
                    labels.append(method)

                    if spec.kind == "gap" and "feasible" in sub.columns:
                        feas = sub.loc[sub["feasible"]]
                        if not feas.empty:
                            has_feasible_dots = True
                            ax.scatter(
                                feas["updates"].to_numpy(dtype=float),
                                feas[field].to_numpy(dtype=float),
                                s=18,
                                color=color,
                                edgecolors="white",
                                linewidths=0.35,
                                zorder=5,
                            )
            else:
                status = str(references.get(problem, {}).get("status", "unavailable"))
                ax.text(
                    0.5,
                    0.5,
                    f"{status} (no iterates)",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color="#475569",
                )

            if spec.kind == "multipliers":
                prices = references.get(problem, {}).get("prices")
                if prices is not None and row_idx < len(prices):
                    has_reference_line = True
                    ax.axhline(
                        float(prices[row_idx]),
                        color=PALETTE["charcoal"],
                        ls="--",
                        lw=1.0,
                        alpha=0.85,
                        zorder=2,
                    )
            else:
                configure_symlog_y(
                    ax,
                    combined_vals,
                    linthresh=FEASIBILITY_TOL,
                )
                if spec.kind == "deviation":
                    shade_feasibility_region(ax, tol=FEASIBILITY_TOL)
                else:
                    ax.axhspan(
                        -FEASIBILITY_TOL,
                        FEASIBILITY_TOL,
                        color="#CBD5E1",
                        alpha=0.22,
                        lw=0,
                        zorder=0,
                    )
                    ax.axhline(0.0, color="#475569", lw=0.75, alpha=0.75, zorder=1)

            configure_symlog_x(ax, max_updates, linthresh=10.0)
            style_axes(ax)

            title = (
                f"{_PROBLEM_TITLES[problem]} ({'two budgets' if problem == 'LP' else 'three budgets'})"
                if nrows == 1
                else f"{_PROBLEM_TITLES[problem]}: {short_name}"
            )
            set_panel_title(ax, title, panel_index=panel_idx)
            panel_idx += 1

            show_ylabel = (problem == "LP") or (row_idx == 2)
            ax.set_ylabel(ylabel if show_ylabel else "")

            is_column_bottom = (problem == "LP" and row_idx == min(nrows - 1, 1)) or (
                problem == "EXP" and row_idx == nrows - 1
            )
            if is_column_bottom:
                ax.set_xlabel("Updates")
            else:
                ax.set_xlabel("")
                ax.tick_params(labelbottom=False)

    if spec.kind == "gap" and has_feasible_dots:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor=PALETTE["slate"],
                markeredgecolor="white",
                markeredgewidth=0.4,
                markersize=5.2,
            )
        )
        labels.append(r"Feasible checkpoint ($\leq 10^{-8}$)")
    elif spec.kind == "deviation":
        handles.append(Line2D([0], [0], color=PALETTE["teal"], lw=1.0, ls="--"))
        labels.append(r"Feasibility bound ($\leq 10^{-8}$)")
    elif spec.kind == "multipliers" and has_reference_line:
        handles.append(Line2D([0], [0], color=PALETTE["charcoal"], lw=1.05, ls="--"))
        labels.append("Reference price")

    figure_legend(fig, handles, labels, ncols=4, frameon=False)
    return fig


def plot_exp_benchmark(
    rows: TableInput,
    references: Mapping[str, Mapping[str, Any]],
    out_dir: PathLike,
    *,
    formats: Sequence[str] = ("png",),
) -> tuple[Path, ...]:
    """Render side-by-side LP/EXP last-iterate stability figures."""
    last_df = prepare_exp_trace(rows)
    with publication_context():
        return tuple(
            save_figure(
                _render_exp_benchmark_figure(spec, last_df, references),
                out_dir,
                spec.filename,
                formats=formats,
            )
            for spec in _EXP_PANEL_SPECS
        )


def plot_exp_race(summary: pd.DataFrame, out_dir: PathLike) -> Path:
    """Show core time at the first accepted checkpoint and final numerical error."""
    with publication_context():
        fig = Figure(figsize=(9, 3.7), layout="constrained")
        timing, accuracy = fig.subplots(1, 2)
        radii = np.unique(summary["radius"].to_numpy(dtype=float))
        styles = {
            "Clarabel": (PALETTE["slate"], "s"),
            "L-BFGS-B": (PALETTE["sky"], "^"),
            "Newton": (PALETTE["teal"], "o"),
            "NPG-PD": (_METHOD_COLORS["NPG-PD"], "D"),
            "ADMM": (_METHOD_COLORS["ADMM"], "v"),
        }
        for method, (color, marker) in styles.items():
            group = summary.loc[summary["method"] == method].sort_values("radius")
            hit = group.get("first_core_s", pd.Series(np.nan, index=group.index))
            timing.plot(
                group["radius"], hit, marker=marker, ms=4, color=color, label=method
            )
            error = group[["duality_gap", "max_excess"]].abs().max(axis=1)
            accuracy.plot(
                group["radius"],
                error.clip(lower=1e-16),
                marker=marker,
                ms=4,
                color=color,
            )
        for ax in (timing, accuracy):
            ax.set(xscale="log", yscale="log", xlabel="Trajectory KL radius (nat)")
            ax.set_xticks(radii, [f"{r:g}" for r in radii])
            style_axes(ax)
        set_panel_title(timing, "First accepted checkpoint", panel_index=0)
        set_panel_title(accuracy, "Last policy", panel_index=1)
        timing.set_ylabel("Core time (s)")
        accuracy.set_ylabel("Maximum of budget excess and |gap|")
        accuracy.axhline(FEASIBILITY_TOL, color="0.4", ls="--", lw=1)
        handles, labels = timing.get_legend_handles_labels()
        figure_legend(fig, handles, labels, ncols=5)
        return save_figure(fig, out_dir, "exp_race.png")


__all__ = [
    "_EXP_PANEL_SPECS",
    "_render_exp_benchmark_figure",
    "plot_exp_benchmark",
    "plot_kl_frontier",
    "plot_exp_race",
]
