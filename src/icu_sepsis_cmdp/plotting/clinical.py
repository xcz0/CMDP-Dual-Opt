"""Render stratified clinical-LP solver benchmark figures."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .._types import PathLike
from ..solvers import FEASIBILITY_TOL
from .data import ClinicalTrace, TableInput, prepare_clinical_trace
from .pareto import plot_pareto
from .theme import (
    LOG_FLOOR,
    PALETTE,
    SeriesStyle,
    configure_symlog_x,
    configure_symlog_y,
    figure_legend,
    publication_context,
    save_figure,
    set_panel_title,
    shade_feasibility_region,
    style_axes,
)


def _legend_proxy(style: SeriesStyle, *, marker: str | None = None) -> Line2D:
    line = Line2D(
        [0],
        [0],
        color=style.color,
        lw=max(style.lw, 1.35),
        alpha=0.95,
        marker=marker,
        markersize=4.0 if marker else 0.0,
    )
    if style.dashes:
        line.set_dashes(style.dashes)
    return line


def _draw_series_lines(
    ax: Axes,
    data: pd.DataFrame,
    names: Sequence[str],
    styles: Mapping[str, SeriesStyle],
    *,
    x: str,
    y: str,
    marker: str | None = None,
    markersize: float = 2.6,
) -> tuple[list[Artist], list[str]]:
    """Plot ordered deterministic series without x-axis sorting or statistical aggregation."""
    handles: list[Artist] = []
    labels: list[str] = []
    if data.empty or x not in data.columns or y not in data.columns:
        return handles, labels

    for name in names:
        sub = data.loc[data["series"] == name]
        if sub.empty:
            continue
        x_vals = sub[x].to_numpy(dtype=float)
        y_vals = sub[y].to_numpy(dtype=float)
        if not np.isfinite(y_vals).any():
            continue
        style = styles[name]
        (line,) = ax.plot(
            x_vals,
            y_vals,
            color=style.color,
            lw=style.lw,
            alpha=style.alpha,
            zorder=style.zorder,
            marker=marker,
            markersize=markersize if marker else 0.0,
        )
        if style.dashes:
            line.set_dashes(style.dashes)
        handles.append(_legend_proxy(style, marker=marker))
        labels.append(style.label)
    return handles, labels


def _convergence_figure(trace: ClinicalTrace, optimum: float) -> Figure:
    strata = trace.paradigms
    nrows = len(strata)
    fig = Figure(
        figsize=(10.2, 4.1 if nrows == 1 else 6.8),
        layout="constrained",
    )
    axes = fig.subplots(nrows, 2, squeeze=False, sharey=True)
    data = trace.frame.assign(
        abs_reward_error=np.maximum(
            np.abs(trace.frame["reward"].to_numpy(dtype=float) - optimum),
            LOG_FLOOR,
        )
    )

    handles: list[Artist] = []
    labels: list[str] = []
    has_time = "core_s" in data.columns and bool(data["core_s"].notna().any())

    for row_idx, (paradigm_key, paradigm_title, names) in enumerate(strata):
        sub = data.loc[data["paradigm"] == paradigm_key]
        by_step, by_time = axes[row_idx, 0], axes[row_idx, 1]

        h_step, l_step = _draw_series_lines(
            by_step,
            sub,
            names,
            trace.styles,
            x="updates",
            y="abs_reward_error",
        )
        handles.extend(h_step)
        labels.extend(l_step)
        configure_symlog_x(
            by_step,
            float(sub["updates"].to_numpy(dtype=float).max())
            if not sub.empty
            else 10.0,
            linthresh=10.0,
        )
        by_step.set_yscale("log")
        style_axes(by_step)

        if has_time:
            _draw_series_lines(
                by_time,
                sub,
                names,
                trace.styles,
                x="core_s",
                y="abs_reward_error",
            )
            max_t = (
                float(sub["core_s"].to_numpy(dtype=float).max())
                if not sub.empty
                else 1.0
            )
            by_time.set_xlim(0.0, max(max_t * 1.05, 1e-3))
        by_time.set_yscale("log")
        style_axes(by_time)

        if nrows == 2:
            set_panel_title(
                by_step,
                f"{paradigm_title}: by updates",
                panel_index=2 * row_idx,
            )
            set_panel_title(
                by_time,
                f"{paradigm_title}: by core time",
                panel_index=2 * row_idx + 1,
            )
        else:
            set_panel_title(by_step, "Convergence by updates", panel_index=0)
            set_panel_title(by_time, "Convergence by core compute time", panel_index=1)

        by_step.set(
            xlabel="Updates",
            ylabel=r"Absolute survival gap $|J_R(\pi) - J_R^\star|$",
        )
        by_time.set(xlabel="Core compute time (s)", ylabel="")

    figure_legend(fig, handles, labels, ncols=4)
    return fig


def _budget_figure(trace: ClinicalTrace) -> Figure:
    strata = trace.paradigms
    nrows = len(strata)
    fig = Figure(
        figsize=(10.2, 4.1 if nrows == 1 else 6.8),
        layout="constrained",
    )
    axes = fig.subplots(nrows, 2, squeeze=False)
    specs = (
        (
            "violation1",
            "High-SOFA exposure",
            r"SOFA deviation $J_{\mathrm{SOFA}} - d_{\mathrm{SOFA}}$",
        ),
        (
            "violation2",
            "Weighted high-dose exposure",
            r"Dose deviation $J_{\mathrm{dose}} - d_{\mathrm{dose}}$",
        ),
    )

    handles: list[Artist] = []
    labels: list[str] = []

    for row_idx, (paradigm_key, _paradigm_title, names) in enumerate(strata):
        sub = trace.frame.loc[trace.frame["paradigm"] == paradigm_key]
        max_updates = (
            float(sub["updates"].to_numpy(dtype=float).max()) if not sub.empty else 10.0
        )
        short_group = "Policy-space" if paradigm_key == "policy" else "ADMM splitting"

        for col_idx, (col_name, title_noun, ylabel) in enumerate(specs):
            ax = axes[row_idx, col_idx]
            h_col, l_col = _draw_series_lines(
                ax,
                sub,
                names,
                trace.styles,
                x="updates",
                y=col_name,
            )
            if col_idx == 0:
                handles.extend(h_col)
                labels.extend(l_col)

            configure_symlog_x(ax, max_updates, linthresh=10.0)
            configure_symlog_y(
                ax,
                sub[col_name].to_numpy(dtype=float),
                linthresh=FEASIBILITY_TOL,
            )
            shade_feasibility_region(ax, tol=FEASIBILITY_TOL)
            style_axes(ax)

            if nrows == 2:
                lowered = title_noun[0].lower() + title_noun[1:]
                set_panel_title(
                    ax,
                    f"{short_group}: {lowered}",
                    panel_index=2 * row_idx + col_idx,
                )
            else:
                set_panel_title(ax, title_noun, panel_index=col_idx)
            ax.set(xlabel="Updates", ylabel=ylabel)

    tol_proxy = Line2D(
        [0],
        [0],
        color=PALETTE["teal"],
        lw=1.0,
        ls="--",
    )
    handles.append(tol_proxy)
    labels.append(r"Feasibility bound ($\leq 10^{-8}$)")
    figure_legend(fig, handles, labels, ncols=4)
    return fig


def _phase_figure(
    trace: ClinicalTrace, ref: Mapping[str, Any], *, tail_detail: bool = False
) -> Figure:
    fig = Figure(figsize=(10.2, 4.7), layout="constrained")
    dual, detail = fig.subplots(1, 2)
    p1, p2 = float(ref["lambda1"]), float(ref["lambda2"])

    last_df = trace.frame.loc[~trace.frame["averaged"]]
    present = set(last_df["series"].tolist())
    last_order = [name for name in trace.order if name in present]
    by_series = last_df.groupby("series", sort=False)
    endpoints = by_series.tail(1)
    local = last_df
    if tail_detail:
        # Each matched method uses the same evaluation grid and trailing 10% window.
        n_tail = int(np.ceil(0.1 * by_series.size().iloc[0]))
        local = by_series.tail(n_tail)

    handles: list[Artist] = []
    labels: list[str] = []

    for idx, ax in enumerate((dual, detail)):
        h_ax, l_ax = _draw_series_lines(
            ax,
            last_df if idx == 0 else local,
            last_order,
            trace.styles,
            x="lambda1",
            y="lambda2",
        )
        if idx == 0:
            handles.extend(h_ax)
            labels.extend(l_ax)

        for _, row in endpoints.iterrows():
            style = trace.styles[str(row["series"])]
            ax.scatter(
                float(row["lambda1"]),
                float(row["lambda2"]),
                s=28,
                color=style.color,
                edgecolors="white",
                linewidths=0.6,
                zorder=6,
            )

        ax.scatter(
            0.0,
            0.0,
            marker="o",
            s=34,
            facecolors="white",
            edgecolors="#334155",
            linewidths=1.0,
            zorder=5,
        )
        ax.scatter(
            p1,
            p2,
            marker="*",
            s=155,
            facecolors="#F59E0B",
            edgecolors="#111827",
            linewidths=0.85,
            zorder=8,
        )
        style_axes(ax)
        ax.set(
            xlabel=r"High-SOFA shadow price $\lambda_{\mathrm{SOFA}}$",
            ylabel=r"High-dose shadow price $\lambda_{\mathrm{dose}}$",
        )

    radius = 0.4 * max(abs(p1), abs(p2), 1e-3)
    width = height = radius
    if tail_detail:
        # PD-PG excursions are visible in full on the global panel.
        nearby = local.loc[local["method"] != "PD-PG"]
        if not nearby.empty:
            width = max(radius * 0.25, 1.1 * (nearby["lambda1"] - p1).abs().max())
            height = max(radius * 0.25, 1.1 * (nearby["lambda2"] - p2).abs().max())
    xlim_zoom = (max(0.0, p1 - width), p1 + width)
    ylim_zoom = (max(0.0, p2 - height), p2 + height)
    detail.axvline(p1, color="#64748B", ls=":", lw=0.75, zorder=1)
    detail.axhline(p2, color="#64748B", ls=":", lw=0.75, zorder=1)
    detail.set_xlim(*xlim_zoom)
    detail.set_ylim(*ylim_zoom)

    full_x = last_df["lambda1"].to_numpy(dtype=float)
    full_y = last_df["lambda2"].to_numpy(dtype=float)
    if full_x.size and (
        float(np.nanmax(full_x)) > xlim_zoom[1] * 1.6
        or float(np.nanmax(full_y)) > ylim_zoom[1] * 1.6
    ):
        zoom_box = Rectangle(
            (xlim_zoom[0], ylim_zoom[0]),
            xlim_zoom[1] - xlim_zoom[0],
            ylim_zoom[1] - ylim_zoom[0],
            fill=False,
            edgecolor="#475569",
            linestyle="--",
            linewidth=0.85,
            zorder=2,
        )
        dual.add_patch(zoom_box)

    set_panel_title(dual, "Global multiplier trajectory", panel_index=0)
    set_panel_title(
        detail,
        r"Final 10% of checkpoints near $\lambda^\star$"
        if tail_detail
        else r"Neighborhood of exact LP prices $\lambda^\star$",
        panel_index=1,
    )

    init_proxy = Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markerfacecolor="white",
        markeredgecolor="#334155",
        markeredgewidth=1.0,
        markersize=5.5,
    )
    ref_proxy = Line2D(
        [0],
        [0],
        marker="*",
        linestyle="none",
        markerfacecolor="#F59E0B",
        markeredgecolor="#111827",
        markeredgewidth=0.85,
        markersize=10.0,
    )
    handles.extend([init_proxy, ref_proxy])
    labels.extend([r"Initial $\lambda^{(0)}=(0,0)$", "LP reference"])
    figure_legend(fig, handles, labels, ncols=4)
    return fig


def _gap_figure(trace: ClinicalTrace) -> Figure:
    fig = Figure(figsize=(10.2, 4.6), layout="constrained")
    policy_gap, dual_error = fig.subplots(1, 2)
    frame = trace.frame

    feasible = (
        np.maximum(
            frame["violation1"].to_numpy(dtype=float),
            frame["violation2"].to_numpy(dtype=float),
        )
        <= FEASIBILITY_TOL
    )
    signed = frame["duality_gap"].to_numpy(dtype=float)
    data = frame.assign(
        certified_gap=np.where(
            feasible & (signed >= 0.0),
            np.maximum(signed, LOG_FLOOR),
            np.nan,
        ),
        dual_err=np.maximum(
            frame["dual_suboptimality"].to_numpy(dtype=float),
            LOG_FLOOR,
        ),
    )

    max_updates = (
        float(data["updates"].to_numpy(dtype=float).max()) if not data.empty else 10.0
    )
    handles: list[Artist] = []
    labels: list[str] = []

    has_feasible = bool(data["certified_gap"].notna().any())
    if has_feasible:
        h_left, l_left = _draw_series_lines(
            policy_gap,
            data,
            trace.order,
            trace.styles,
            x="updates",
            y="certified_gap",
            marker="o",
            markersize=2.4,
        )
        handles.extend(h_left)
        labels.extend(l_left)
        policy_gap.set_yscale("log")
    else:
        policy_gap.text(
            0.5,
            0.5,
            "No feasible checkpoint",
            ha="center",
            va="center",
            color="#475569",
            transform=policy_gap.transAxes,
        )

    last_df = data.loc[~data["averaged"]]
    last_order = [
        name for name in trace.order if name in set(last_df["series"].tolist())
    ]
    h_right, l_right = _draw_series_lines(
        dual_error,
        last_df,
        last_order,
        trace.styles,
        x="updates",
        y="dual_err",
    )
    handles.extend(h_right)
    labels.extend(l_right)
    dual_error.set_yscale("log")

    for ax in (policy_gap, dual_error):
        configure_symlog_x(ax, max_updates, linthresh=10.0)
        style_axes(ax)
        ax.set_xlabel("Updates")

    policy_gap.set_ylabel(r"Certified primal–dual gap $g(\lambda_+) - J_R(\pi)$")
    dual_error.set_ylabel(r"Dual suboptimality $g(\lambda_+) - J_R^\star$")
    set_panel_title(
        policy_gap,
        "Certified gap at feasible checkpoints",
        panel_index=0,
    )
    set_panel_title(
        dual_error,
        "Fixed-price dual suboptimality",
        panel_index=1,
    )
    figure_legend(fig, handles, labels, ncols=4)
    return fig


def plot_dual_phase(
    trace_rows: TableInput,
    ref: Mapping[str, Any],
    out_dir: PathLike,
) -> Path:
    """Render the matched-evaluation price trajectories using saved LP prices."""
    with publication_context():
        fig = _phase_figure(prepare_clinical_trace(trace_rows), ref, tail_detail=True)
        return save_figure(fig, out_dir, "dual_phase.png")


def plot_benchmark(
    trace_rows: TableInput,
    ref: Mapping[str, Any],
    out_dir: PathLike,
    *,
    formats: Sequence[str] = ("png",),
) -> tuple[Path, ...]:
    """Render the four clinical-LP solver benchmark figures at publication quality."""
    trace = prepare_clinical_trace(trace_rows)
    optimum = float(ref["reward"])
    with publication_context():
        specs = (
            ("convergence.png", _convergence_figure(trace, optimum)),
            ("budget_deviations.png", _budget_figure(trace)),
            ("dual_phase.png", _phase_figure(trace, ref)),
            ("duality_gap.png", _gap_figure(trace)),
        )
        return tuple(
            save_figure(fig, out_dir, name, formats=formats) for name, fig in specs
        )


__all__ = [
    "_budget_figure",
    "_convergence_figure",
    "_gap_figure",
    "_phase_figure",
    "plot_benchmark",
    "plot_dual_phase",
    "plot_pareto",
]
