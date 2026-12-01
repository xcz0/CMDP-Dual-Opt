"""Render clinical-LP benchmark and Pareto-frontier figures."""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import colormaps, colors
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D

from .._types import BoolArray, FloatArray, PathLike
from .style import (
    FEASIBILITY_TOL,
    GRID_ALPHA,
    LOG_FLOOR,
    TraceSeries,
    bottom_legend,
    float_column,
    group_trace_series,
    save_figure,
)


def _convergence_figure(
    series: list[TraceSeries], optimum: float, step_label: str, time_label: str
) -> Figure:
    fig = Figure(figsize=(10.8, 6), layout="constrained")
    by_step, by_time = fig.subplots(1, 2, sharey=True)
    for line in series:
        error = np.abs(float_column(line.rows, "reward") - optimum)
        error = np.maximum(error, np.finfo(float).eps)
        for ax, x in ((by_step, line.steps), (by_time, line.seconds)):
            ax.semilogy(x, error, lw=1.7, **line.style)
    by_step.set(xlabel=step_label, ylabel="Absolute reward gap to LP")
    by_step.set_xscale("symlog", linthresh=10)
    by_time.set_xlabel(time_label)
    for ax in (by_step, by_time):
        ax.grid(alpha=GRID_ALPHA)
    fig.suptitle("Convergence to the LP reward")
    bottom_legend(fig, by_step)
    return fig


def _budget_figure(series: list[TraceSeries], step_label: str) -> Figure:
    fig = Figure(figsize=(10.8, 6), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, key, title in zip(
        axes,
        ("violation1", "violation2"),
        ("High-SOFA exposure", "Weighted high-dose exposure"),
        strict=True,
    ):
        for line in series:
            ax.plot(line.steps, float_column(line.rows, key), lw=1.7, **line.style)
        ax.axhline(0, color="0.25", ls="--", lw=1)
        ax.set(xlabel=step_label, ylabel="Expected cost minus budget", title=title)
        ax.set_xscale("symlog", linthresh=10)
        ax.grid(alpha=GRID_ALPHA)
    fig.suptitle("Signed budget deviations")
    bottom_legend(fig, axes[0])
    return fig


def _phase_figure(series: list[TraceSeries], ref: Mapping[str, Any]) -> Figure:
    fig = Figure(figsize=(10.8, 6), layout="constrained")
    dual, detail = fig.subplots(1, 2)
    p1, p2 = float(ref["lambda1"]), float(ref["lambda2"])
    for ax in (dual, detail):
        for line in series:
            if line.averaged:
                continue
            first = float_column(line.rows, "lambda1")
            second = float_column(line.rows, "lambda2")
            ax.plot(first, second, lw=1.4, alpha=0.9, **line.style)
            ax.scatter(first[-1], second[-1], color=line.color, s=22, zorder=3)
        ax.scatter(
            p1, p2, marker="*", s=120, color="black", zorder=4, label="LP reference"
        )
        ax.set(
            xlabel=r"High-SOFA multiplier $\lambda_{\mathrm{SOFA}}$",
            ylabel=r"High-dose multiplier $\lambda_{\mathrm{dose}}$",
        )
        ax.grid(alpha=GRID_ALPHA)
    radius = max(abs(p1), abs(p2), 1e-3) * 1.5
    dual.set_title("Full trajectory")
    detail.set(
        title="Around the LP solution",
        xlim=(p1 - radius, p1 + radius),
        ylim=(p2 - radius, p2 + radius),
    )
    fig.suptitle("Dual trajectories (dots mark last iterates)")
    bottom_legend(fig, dual)
    return fig


def _gap_figure(series: list[TraceSeries]) -> Figure:
    fig = Figure(figsize=(11, 6), layout="constrained")
    policy_gap, dual_error = fig.subplots(1, 2)
    for line in series:
        feasible = (
            np.maximum(
                float_column(line.rows, "violation1"),
                float_column(line.rows, "violation2"),
            )
            <= FEASIBILITY_TOL
        )
        signed = float_column(line.rows, "duality_gap")
        certified = np.where(
            feasible & (signed >= 0), np.maximum(signed, LOG_FLOOR), np.nan
        )
        policy_gap.plot(line.steps, certified, marker=".", ms=3, lw=1.3, **line.style)
        if not line.averaged:
            dual_error.plot(
                line.steps,
                np.maximum(float_column(line.rows, "dual_suboptimality"), LOG_FLOOR),
                **line.style,
            )
    if not any(np.isfinite(line.get_ydata()).any() for line in policy_gap.lines):
        policy_gap.text(
            0.5,
            0.5,
            "No feasible checkpoint",
            ha="center",
            transform=policy_gap.transAxes,
        )
    policy_gap.set_ylabel("Dual bound minus feasible policy reward")
    dual_error.set_ylabel("Dual bound minus LP optimum")
    for ax in (policy_gap, dual_error):
        ax.set(xlabel="Updates", yscale="log")
        ax.set_xscale("symlog", linthresh=10)
        ax.grid(alpha=GRID_ALPHA)
    fig.suptitle("Fixed-price dual bounds at policy checkpoints")
    bottom_legend(fig, policy_gap)
    return fig


def plot_benchmark(
    trace_rows: Iterable[dict[str, Any]],
    ref: Mapping[str, Any],
    out_dir: PathLike,
) -> tuple[Path, ...]:
    """Draw the clinical-LP benchmark figures supported by the trace schema."""
    series, modern = group_trace_series(trace_rows)
    step_label = "Updates" if modern else "Iteration"
    time_label = "Core update time (seconds)" if modern else "Elapsed time (seconds)"
    figures = [
        (
            "convergence.png",
            _convergence_figure(series, float(ref["reward"]), step_label, time_label),
        ),
        ("budget_deviations.png", _budget_figure(series, step_label)),
        ("dual_phase.png", _phase_figure(series, ref)),
    ]
    if modern:
        figures.append(("duality_gap.png", _gap_figure(series)))
    return tuple(save_figure(fig, out_dir, name) for name, fig in figures)


def _build_pareto_grid(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[FloatArray, FloatArray, FloatArray, BoolArray]:
    d1 = np.unique(float_column(rows, "d1"))
    d2 = np.unique(float_column(rows, "d2"))
    z = np.full((len(d2), len(d1)), np.nan)
    for row in rows:
        if row["status"] == "optimal":
            ix = np.searchsorted(d1, float(row["d1"]))
            iy = np.searchsorted(d2, float(row["d2"]))
            z[iy, ix] = float(row["reward"])
    x, y = np.meshgrid(d1, d2)
    return x, y, z, np.isfinite(z)


def _render_pareto_surface(
    fig: Figure,
    surface: Axes3D,
    contour: Axes,
    x: FloatArray,
    y: FloatArray,
    z: FloatArray,
    feasible: BoolArray,
) -> None:
    cmap = colormaps["viridis"]
    if feasible.any():
        low, high = float(z[feasible].min()), float(z[feasible].max())
        if high == low:
            low, high = low - 1e-6, high + 1e-6
        norm = colors.Normalize(low, high)
        # Drawing only complete cells prevents a surface from spanning holes.
        good_cells = (
            feasible[:-1, :-1]
            & feasible[1:, :-1]
            & feasible[:-1, 1:]
            & feasible[1:, 1:]
        )
        if good_cells.any():
            vertices = np.stack((x, y, z), axis=-1)
            cells = np.stack(
                (
                    vertices[:-1, :-1],
                    vertices[1:, :-1],
                    vertices[1:, 1:],
                    vertices[:-1, 1:],
                ),
                axis=2,
            )[good_cells]
            cell_colors = cmap(norm(cells[:, :, 2].mean(axis=1)))
            surface.add_collection3d(
                Poly3DCollection(
                    cells, facecolors=cell_colors, alpha=0.86, linewidths=0
                )
            )
            contour.contourf(
                x,
                y,
                np.ma.masked_invalid(z),
                levels=np.linspace(low, high, 17),
                cmap=cmap,
                norm=norm,
                corner_mask=False,
            )
        surface.scatter(
            x[feasible],
            y[feasible],
            z[feasible],  # pyright: ignore[reportArgumentType]
            c=z[feasible],
            cmap=cmap,
            norm=norm,
            s=8,
            depthshade=False,
        )
        points = contour.scatter(
            x[feasible], y[feasible], c=z[feasible], cmap=cmap, norm=norm, s=12
        )
        fig.colorbar(points, ax=contour, shrink=0.76, label="Optimal model reward")

    if (~feasible).any():
        contour.scatter(
            x[~feasible],
            y[~feasible],
            marker="x",
            color=".5",
            s=20,
            label="Unsolved grid point",
        )


def _overlay_pareto_baselines(
    surface: Axes3D, contour: Axes, baselines: Iterable[Mapping[str, Any]]
) -> None:
    markers = ("o", "s", "^", "D")
    for i, row in enumerate(baselines):
        x0, y0, z0 = (float(row[key]) for key in ("cost1", "cost2", "reward"))
        marker = markers[i % len(markers)]
        color = colormaps["Set1"](i % 9)
        contour.scatter(
            x0,
            y0,
            label=row["name"],
            marker=marker,
            s=54,
            edgecolors="black",
            color=color,
            linewidths=0.7,
        )
        surface.scatter(
            x0,
            y0,
            z0,  # pyright: ignore[reportArgumentType]
            depthshade=False,
            marker=marker,
            s=54,
            edgecolors="black",
            color=color,
            linewidths=0.7,
        )


def plot_pareto(
    rows: Iterable[Mapping[str, Any]],
    baselines: Iterable[Mapping[str, Any]],
    out_dir: PathLike,
) -> tuple[Path, ...]:
    """Plot the LP value as a function of both budgets, masking unsolved points."""
    row_list = list(rows)
    if not row_list:
        raise ValueError("Pareto plots require at least one budget point.")

    x, y, z, feasible = _build_pareto_grid(row_list)
    fig = Figure(figsize=(12, 6.2), layout="constrained")
    surface: Axes3D = fig.add_subplot(121, projection="3d")
    contour = fig.add_subplot(122)

    _render_pareto_surface(fig, surface, contour, x, y, z, feasible)
    _overlay_pareto_baselines(surface, contour, baselines)

    contour.margins(x=0.04, y=0.04)
    contour.use_sticky_edges = False
    contour.autoscale_view()
    for ax in (contour, surface):
        ax.set_xlabel("High-SOFA budget")
        ax.set_ylabel("High-dose budget")
    surface.set_zlabel("Model reward")
    surface.view_init(elev=25, azim=-125)
    surface.set_title("Budget surface and policy outcomes")
    contour.set_title("LP value on the budget grid")
    bottom_legend(fig, contour)
    return (save_figure(fig, out_dir, "pareto.png"),)
