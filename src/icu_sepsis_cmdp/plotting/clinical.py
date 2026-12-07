"""Render clinical-LP benchmark and Pareto-frontier figures."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import colormaps, colors
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D

from .._types import BoolArray, FloatArray, PathLike
from ..solvers import FEASIBILITY_TOL
from .style import (
    GRID_ALPHA,
    LOG_FLOOR,
    ClinicalTrace,
    TableInput,
    as_dataframe,
    bottom_legend,
    prepare_clinical_trace,
    save_figure,
    trace_lineplot,
)


def _convergence_figure(trace: ClinicalTrace, optimum: float) -> Figure:
    fig = Figure(figsize=(10.8, 6), layout="constrained")
    by_step, by_time = fig.subplots(1, 2, sharey=True)
    data = trace.frame.assign(
        abs_reward_error=np.maximum(
            np.abs(trace.frame["reward"].to_numpy(dtype=float) - optimum),
            np.finfo(float).eps,
        )
    )
    for ax, x_col, keep_legend in (
        (by_step, "updates", True),
        (by_time, "core_s", False),
    ):
        trace_lineplot(
            ax,
            data,
            x=x_col,
            y="abs_reward_error",
            trace=trace,
            legend=keep_legend,
            lw=1.7,
        )
        ax.set_yscale("log")
        ax.grid(alpha=GRID_ALPHA)
    by_step.set(xlabel="Updates", ylabel="Absolute reward gap to LP")
    by_step.set_xscale("symlog", linthresh=10)
    by_time.set(xlabel="Core update time (seconds)", ylabel="")
    fig.suptitle("Convergence to the LP reward")
    bottom_legend(fig, by_step)
    return fig


def _budget_figure(trace: ClinicalTrace) -> Figure:
    fig = Figure(figsize=(10.8, 6), layout="constrained")
    axes = fig.subplots(1, 2)
    for idx, (ax, key, title) in enumerate(
        zip(
            axes,
            ("violation1", "violation2"),
            ("High-SOFA exposure", "Weighted high-dose exposure"),
            strict=True,
        )
    ):
        trace_lineplot(
            ax,
            trace.frame,
            x="updates",
            y=key,
            trace=trace,
            legend=(idx == 0),
            lw=1.7,
        )
        ax.axhline(0, color="0.25", ls="--", lw=1)
        ax.set(xlabel="Updates", ylabel="Expected cost minus budget", title=title)
        ax.set_xscale("symlog", linthresh=10)
        ax.grid(alpha=GRID_ALPHA)
    fig.suptitle("Signed budget deviations")
    bottom_legend(fig, axes[0])
    return fig


def _phase_figure(trace: ClinicalTrace, ref: Mapping[str, Any]) -> Figure:
    fig = Figure(figsize=(10.8, 6), layout="constrained")
    dual, detail = fig.subplots(1, 2)
    p1, p2 = float(ref["lambda1"]), float(ref["lambda2"])
    last_df = trace.frame.loc[~trace.frame["averaged"]]
    endpoints = last_df.groupby("series", sort=False).tail(1)
    for ax in (dual, detail):
        trace_lineplot(
            ax,
            last_df,
            x="lambda1",
            y="lambda2",
            trace=trace,
            legend=(ax is dual),
            lw=1.4,
            alpha=0.9,
        )
        if not endpoints.empty:
            sns.scatterplot(
                data=endpoints,
                x="lambda1",
                y="lambda2",
                hue="series",
                palette=trace.palette,
                s=22,
                edgecolor="none",
                zorder=3,
                legend=False,
                ax=ax,
            )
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


def _gap_figure(trace: ClinicalTrace) -> Figure:
    fig = Figure(figsize=(11, 6), layout="constrained")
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
            feasible & (signed >= 0), np.maximum(signed, LOG_FLOOR), np.nan
        ),
        dual_error=np.maximum(
            frame["dual_suboptimality"].to_numpy(dtype=float), LOG_FLOOR
        ),
    )
    has_feasible = bool(data["certified_gap"].notna().any())
    if has_feasible:
        trace_lineplot(
            policy_gap,
            data,
            x="updates",
            y="certified_gap",
            trace=trace,
            legend=True,
            marker=".",
            ms=3,
            lw=1.3,
        )
    else:
        policy_gap.text(
            0.5,
            0.5,
            "No feasible checkpoint",
            ha="center",
            transform=policy_gap.transAxes,
        )

    last_df = data.loc[~data["averaged"]]
    trace_lineplot(
        dual_error,
        last_df,
        x="updates",
        y="dual_error",
        trace=trace,
        legend=not has_feasible,
    )
    policy_gap.set_ylabel("Dual bound minus feasible policy reward")
    dual_error.set_ylabel("Dual bound minus LP optimum")
    for ax in (policy_gap, dual_error):
        ax.set(xlabel="Updates", yscale="log")
        ax.set_xscale("symlog", linthresh=10)
        ax.grid(alpha=GRID_ALPHA)
    fig.suptitle("Fixed-price dual bounds at policy checkpoints")
    bottom_legend(fig, policy_gap if has_feasible else dual_error)
    return fig


def plot_benchmark(
    trace_rows: TableInput,
    ref: Mapping[str, Any],
    out_dir: PathLike,
) -> tuple[Path, ...]:
    """Draw the clinical-LP benchmark figures supported by the trace schema."""
    trace = prepare_clinical_trace(trace_rows)
    figures = [
        ("convergence.png", _convergence_figure(trace, float(ref["reward"]))),
        ("budget_deviations.png", _budget_figure(trace)),
        ("dual_phase.png", _phase_figure(trace, ref)),
        ("duality_gap.png", _gap_figure(trace)),
    ]
    return tuple(save_figure(fig, out_dir, name) for name, fig in figures)


def _build_pareto_grid(
    frame: pd.DataFrame,
) -> tuple[FloatArray, FloatArray, FloatArray, BoolArray]:
    d1 = np.unique(np.asarray(pd.to_numeric(frame["d1"], errors="raise"), dtype=float))
    d2 = np.unique(np.asarray(pd.to_numeric(frame["d2"], errors="raise"), dtype=float))
    optimal = frame.loc[frame["status"] == "optimal"].copy()
    if optimal.empty:
        z = np.full((len(d2), len(d1)), np.nan, dtype=float)
    else:
        optimal["d1"] = pd.to_numeric(optimal["d1"], errors="raise")
        optimal["d2"] = pd.to_numeric(optimal["d2"], errors="raise")
        optimal["reward"] = pd.to_numeric(optimal["reward"], errors="raise")
        z = (
            optimal.pivot(index="d2", columns="d1", values="reward")
            .reindex(index=d2, columns=d1)
            .to_numpy(dtype=float)
        )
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
    surface: Axes3D, contour: Axes, baselines: pd.DataFrame
) -> None:
    if baselines.empty:
        return
    markers = ("o", "s", "^", "D")
    palette = sns.color_palette("Set1", 9)
    cost1 = np.asarray(pd.to_numeric(baselines["cost1"], errors="raise"), dtype=float)
    cost2 = np.asarray(pd.to_numeric(baselines["cost2"], errors="raise"), dtype=float)
    reward = np.asarray(pd.to_numeric(baselines["reward"], errors="raise"), dtype=float)
    names = baselines["name"].astype(str).tolist()
    for i, (name, x0, y0, z0) in enumerate(
        zip(names, cost1, cost2, reward, strict=True)
    ):
        marker = markers[i % len(markers)]
        color = palette[i % 9]
        contour.scatter(
            x0,
            y0,
            label=name,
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
    rows: TableInput,
    baselines: TableInput,
    out_dir: PathLike,
) -> tuple[Path, ...]:
    """Plot the LP value as a function of both budgets, masking unsolved points."""
    frame = as_dataframe(rows)
    if frame.empty:
        raise ValueError("Pareto plots require at least one budget point.")
    baselines_df = as_dataframe(baselines)

    x, y, z, feasible = _build_pareto_grid(frame)
    fig = Figure(figsize=(12, 6.2), layout="constrained")
    surface: Axes3D = fig.add_subplot(121, projection="3d")
    contour = fig.add_subplot(122)

    _render_pareto_surface(fig, surface, contour, x, y, z, feasible)
    _overlay_pareto_baselines(surface, contour, baselines_df)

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
