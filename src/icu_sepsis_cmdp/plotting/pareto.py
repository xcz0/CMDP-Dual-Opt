"""Render the two-budget LP Pareto survival surface and isoline contour map."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import colormaps, colors
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D

from .._types import PathLike
from .data import ParetoGrid, prepare_pareto_grid
from .theme import (
    PALETTE,
    figure_legend,
    publication_context,
    save_figure,
    set_panel_title,
    style_axes,
)

_BASELINE_MARKERS: dict[str, tuple[str, str]] = {
    "Raw expert": ("o", PALETTE["magenta"]),
    "Safe expert": ("s", PALETTE["doctor"]),
    "Safe clinician": ("s", PALETTE["doctor"]),
    "Safe uniform": ("^", PALETTE["sky"]),
    "Reward optimum": ("D", PALETTE["violet"]),
}

_FALLBACK_BASELINE_STYLES: tuple[tuple[str, str], ...] = (
    ("o", PALETTE["magenta"]),
    ("s", PALETTE["doctor"]),
    ("^", PALETTE["sky"]),
    ("D", PALETTE["violet"]),
)


def _style_3d_panes(surface: Axes3D) -> None:
    pane_rgb = (0.97, 0.98, 0.99, 1.0)
    edge_rgb = (0.82, 0.85, 0.89, 1.0)
    for axis in (surface.xaxis, surface.yaxis, surface.zaxis):
        axis.set_pane_color(pane_rgb)  # pyright: ignore[reportAttributeAccessIssue]
        info = getattr(axis, "_axinfo", None)
        if isinstance(info, dict) and "grid" in info:
            info["grid"]["color"] = edge_rgb
            info["grid"]["linewidth"] = 0.5


def _render_surface_and_contours(
    fig: Figure,
    surface: Axes3D,
    contour: Axes,
    grid: ParetoGrid,
) -> tuple[list[Artist], list[str], float]:
    handles: list[Artist] = []
    labels: list[str] = []
    cmap = colormaps["viridis"]
    x, y, z, feasible = grid.x, grid.y, grid.survival_pct, grid.feasible

    z_floor = 77.5
    if not grid.baselines.empty:
        z_floor = min(
            z_floor,
            float(grid.baselines["survival_pct"].to_numpy(dtype=float).min()) - 0.8,
        )
    if feasible.any():
        z_floor = min(z_floor, float(z[feasible].min()) - 1.0)

    if feasible.any():
        low, high = float(z[feasible].min()), float(z[feasible].max())
        if np.isclose(high, low):
            low, high = low - 0.05, high + 0.05
        norm = colors.Normalize(low, high)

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
                    cells,
                    facecolors=cell_colors,
                    edgecolors=(1.0, 1.0, 1.0, 0.28),
                    linewidths=0.35,
                    alpha=0.90,
                )
            )
            masked_z = np.ma.masked_invalid(z)
            contour.contourf(
                x,
                y,
                masked_z,
                levels=np.linspace(low, high, 19),
                cmap=cmap,
                norm=norm,
                corner_mask=False,
            )
            if (
                high - low >= 0.2
                and x.shape[0] >= 3
                and x.shape[1] >= 3
                and int(good_cells.sum()) >= 4
            ):
                line_levels = np.linspace(
                    low + 0.12 * (high - low), high - 0.06 * (high - low), 5
                )
                isolines = contour.contour(
                    x,
                    y,
                    masked_z,
                    levels=line_levels,
                    colors="#0F172A",
                    linewidths=0.65,
                    alpha=0.65,
                )
                contour.clabel(
                    isolines,
                    fmt="%.1f%%",
                    fontsize=7.8,
                    inline=True,
                )

        surface.scatter(
            x[feasible],
            y[feasible],
            z[feasible],  # pyright: ignore[reportArgumentType]
            c=z[feasible],
            cmap=cmap,
            norm=norm,
            s=10,
            depthshade=False,
        )
        grid_pts = contour.scatter(
            x[feasible],
            y[feasible],
            c=z[feasible],
            cmap=cmap,
            norm=norm,
            s=13,
            edgecolors=(1.0, 1.0, 1.0, 0.45),
            linewidths=0.35,
            zorder=3,
        )
        cbar = fig.colorbar(
            grid_pts,
            ax=contour,
            shrink=0.84,
            pad=0.03,
            label="Optimal model survival (%)",
        )
        cbar.outline.set_linewidth(0.65)

    if (~feasible).any():
        contour.scatter(
            x[~feasible],
            y[~feasible],
            marker="x",
            color="#64748B",
            s=26,
            linewidths=1.1,
            zorder=4,
        )
        handles.append(
            Line2D(
                [0],
                [0],
                marker="x",
                linestyle="none",
                color="#64748B",
                markersize=6.0,
                markeredgewidth=1.1,
            )
        )
        labels.append("Infeasible budget point")

    return handles, labels, z_floor


def _overlay_baselines_and_primary(
    surface: Axes3D,
    contour: Axes,
    grid: ParetoGrid,
    z_floor: float,
) -> tuple[list[Artist], list[str]]:
    handles: list[Artist] = []
    labels: list[str] = []

    has_tight_grid = (
        grid.feasible.any()
        and np.unique(grid.x).size >= 2
        and np.unique(grid.y).size >= 2
    )
    if has_tight_grid:
        x_min, x_max = float(grid.x.min()), float(grid.x.max())
        y_min, y_max = float(grid.y.min()), float(grid.y.max())
        dx = max((x_max - x_min) * 0.04, 1e-3)
        dy = max((y_max - y_min) * 0.04, 1e-3)
        x_bounds = (x_min - dx, x_max + dx)
        y_bounds = (y_min - dy, y_max + dy)
    else:
        x_bounds = None
        y_bounds = None

    if grid.primary_point is not None:
        px, py, pz = grid.primary_point
        contour.axvline(px, color="#334155", ls=":", lw=0.75, alpha=0.65, zorder=2)
        contour.axhline(py, color="#334155", ls=":", lw=0.75, alpha=0.65, zorder=2)
        contour.scatter(
            px,
            py,
            marker="*",
            s=145,
            facecolors="#F59E0B",
            edgecolors="#111827",
            linewidths=0.85,
            zorder=7,
        )
        surface.scatter(
            px,
            py,
            pz + 0.12,  # pyright: ignore[reportArgumentType]
            depthshade=False,
            marker="*",
            s=135,
            facecolors="#F59E0B",
            edgecolors="#111827",
            linewidths=0.8,
            zorder=7,
        )
        handles.append(
            Line2D(
                [0],
                [0],
                marker="*",
                linestyle="none",
                markerfacecolor="#F59E0B",
                markeredgecolor="#111827",
                markeredgewidth=0.85,
                markersize=9.5,
            )
        )
        labels.append(f"90% LP benchmark ({pz:.2f}%)")

    if not grid.baselines.empty:
        out_of_grid_offset = 0
        raw_names = grid.baselines["name"].astype(str).tolist()
        display_names = grid.baselines["display_name"].astype(str).tolist()
        costs1 = grid.baselines["cost1"].to_numpy(dtype=float)
        costs2 = grid.baselines["cost2"].to_numpy(dtype=float)
        survs = grid.baselines["survival_pct"].to_numpy(dtype=float)
        for idx, (raw_name, display_name, x0_val, y0_val, z0_val) in enumerate(
            zip(raw_names, display_names, costs1, costs2, survs, strict=True)
        ):
            x0, y0, z0 = float(x0_val), float(y0_val), float(z0_val)
            marker, color = _BASELINE_MARKERS.get(
                raw_name,
                _FALLBACK_BASELINE_STYLES[idx % len(_FALLBACK_BASELINE_STYLES)],
            )

            # 3D scatter with vertical drop-stem to base plane for depth clarity
            surface.plot(
                [x0, x0],
                [y0, y0],
                [z_floor, z0],
                color=color,
                ls=":",
                lw=0.95,
                alpha=0.75,
            )
            surface.scatter(
                x0,
                y0,
                z0,  # pyright: ignore[reportArgumentType]
                depthshade=False,
                marker=marker,
                s=54,
                color=color,
                edgecolors="#111827",
                linewidths=0.75,
                zorder=6,
            )

            in_2d_bounds = (
                x_bounds is None
                or y_bounds is None
                or (
                    x_bounds[0] <= x0 <= x_bounds[1]
                    and y_bounds[0] <= y0 <= y_bounds[1]
                )
            )
            if in_2d_bounds:
                contour.scatter(
                    x0,
                    y0,
                    marker=marker,
                    s=56,
                    color=color,
                    edgecolors="#111827",
                    linewidths=0.75,
                    zorder=6,
                )
            elif x_bounds is not None and y_bounds is not None:
                # Keep 2D contour focused on the scanned grid; annotate out-of-grid point cleanly.
                x_span = x_bounds[1] - x_bounds[0]
                y_span = y_bounds[1] - y_bounds[0]
                x_tip = float(
                    np.clip(
                        x0, x_bounds[0] + 0.02 * x_span, x_bounds[1] - 0.02 * x_span
                    )
                )
                y_tip = float(
                    np.clip(
                        y0, y_bounds[0] + 0.02 * y_span, y_bounds[1] - 0.015 * y_span
                    )
                )
                text_y = y_tip - (0.11 + 0.13 * out_of_grid_offset) * y_span
                text_x = min(x_tip - 0.04 * x_span, x_bounds[1] - 0.36 * x_span)
                out_of_grid_offset += 1
                contour.annotate(
                    f"{display_name}: {z0:.2f}%\n"
                    rf"($d=({x0:.2f},\,{y0:.2f})$)",
                    xy=(x_tip, y_tip),
                    xytext=(text_x, text_y),
                    fontsize=7.8,
                    color="#0F172A",
                    bbox=dict(
                        boxstyle="round,pad=0.25",
                        facecolor="white",
                        edgecolor=color,
                        alpha=0.93,
                        lw=0.85,
                    ),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=color,
                        lw=1.0,
                        shrinkA=2,
                        shrinkB=1,
                    ),
                    zorder=8,
                )

            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker=marker,
                    linestyle="none",
                    markerfacecolor=color,
                    markeredgecolor="#111827",
                    markeredgewidth=0.75,
                    markersize=6.8,
                )
            )
            labels.append(f"{display_name} ({z0:.2f}%)")

    if x_bounds is not None and y_bounds is not None:
        contour.set_xlim(*x_bounds)
        contour.set_ylim(*y_bounds)
    else:
        contour.margins(x=0.06, y=0.06)

    return handles, labels


def plot_pareto(
    rows: pd.DataFrame,
    baselines: pd.DataFrame,
    out_dir: PathLike,
    *,
    formats: Sequence[str] = ("png",),
) -> tuple[Path, ...]:
    """Plot the two-budget constrained LP survival surface and isoline contour grid."""
    grid = prepare_pareto_grid(rows, baselines)
    with publication_context():
        fig = Figure(figsize=(11.4, 5.2), layout="constrained")
        surface: Axes3D = fig.add_subplot(1, 2, 1, projection="3d")
        contour: Axes = fig.add_subplot(1, 2, 2)

        _style_3d_panes(surface)
        h_grid, l_grid, z_floor = _render_surface_and_contours(
            fig, surface, contour, grid
        )
        h_base, l_base = _overlay_baselines_and_primary(surface, contour, grid, z_floor)
        style_axes(contour, keep_box=True, grid_axis=None)

        z_top = 88.2
        if grid.feasible.any():
            z_top = max(z_top, float(grid.survival_pct[grid.feasible].max()) + 0.8)
        if not grid.baselines.empty:
            z_top = max(
                z_top,
                float(grid.baselines["survival_pct"].to_numpy(dtype=float).max()) + 0.8,
            )
        surface.set_zlim(z_floor, z_top)

        surface.set_xlabel(r"High-SOFA budget $d_{\mathrm{SOFA}}$", labelpad=6)
        surface.set_ylabel(r"High-dose budget $d_{\mathrm{dose}}$", labelpad=6)
        surface.set_zlabel("Model survival (%)", labelpad=5)
        surface.view_init(elev=24, azim=-126)

        contour.set_xlabel(r"High-SOFA budget $d_{\mathrm{SOFA}}$ (steps)")
        contour.set_ylabel(r"High-dose budget $d_{\mathrm{dose}}$ (steps)")

        set_panel_title(
            surface,
            "Constrained survival surface & baselines",
            panel_index=0,
        )
        set_panel_title(
            contour,
            "LP survival isolines on budget grid",
            panel_index=1,
        )

        figure_legend(
            fig,
            [*h_base, *h_grid],
            [*l_base, *l_grid],
            ncols=3,
        )
        return (save_figure(fig, out_dir, "pareto.png", formats=formats),)
