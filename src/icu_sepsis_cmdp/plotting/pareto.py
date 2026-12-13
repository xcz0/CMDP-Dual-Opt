"""Render the two-budget LP Pareto survival surface and isoline contour map."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colormaps, colors
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D

from .._types import PathLike
from .data import BASELINE_LABELS, prepare_pareto_table
from .theme import (
    PALETTE,
    figure_legend,
    publication_context,
    save_figure,
    set_panel_title,
)

_BASELINE_MARKERS: dict[str, tuple[str, str]] = {
    "Raw expert": ("o", PALETTE["magenta"]),
    "Safe expert": ("s", PALETTE["doctor"]),
    "Safe clinician": ("s", PALETTE["doctor"]),
    "Safe uniform": ("^", PALETTE["sky"]),
    "Reward optimum": ("D", PALETTE["violet"]),
}
_FALLBACK_MARKERS: tuple[tuple[str, str], ...] = (
    ("o", PALETTE["magenta"]),
    ("s", PALETTE["doctor"]),
    ("^", PALETTE["sky"]),
    ("D", PALETTE["violet"]),
)


def _render_surface_and_contours(
    fig: Figure,
    surface: Axes3D,
    contour: Axes,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
) -> None:
    cmap = colormaps["viridis"]
    feasible = np.isfinite(z)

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
            verts = np.stack((x, y, z), axis=-1)
            cells = np.stack(
                (verts[:-1, :-1], verts[1:, :-1], verts[1:, 1:], verts[:-1, 1:]), axis=2
            )[good_cells]
            surface.add_collection3d(
                Poly3DCollection(
                    cells,
                    facecolors=cmap(norm(cells[:, :, 2].mean(axis=1))),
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
                levels = np.linspace(
                    low + 0.12 * (high - low), high - 0.06 * (high - low), 5
                )
                isolines = contour.contour(
                    x,
                    y,
                    masked_z,
                    levels=levels,
                    colors="#0F172A",
                    linewidths=0.65,
                    alpha=0.65,
                )
                contour.clabel(isolines, fmt="%.1f%%", fontsize=7.8, inline=True)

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
        pts = contour.scatter(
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
            pts, ax=contour, shrink=0.84, pad=0.03, label="Optimal model survival (%)"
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
            label="Infeasible budget point",
        )


def _overlay_baselines_and_primary(
    surface: Axes3D,
    contour: Axes,
    rows: pd.DataFrame,
    baselines: pd.DataFrame,
    x: np.ndarray,
    y: np.ndarray,
    feasible: np.ndarray,
    z_floor: float,
) -> None:
    x_bounds = y_bounds = None
    if feasible.any() and np.unique(x).size >= 2 and np.unique(y).size >= 2:
        dx = max((float(x.max()) - float(x.min())) * 0.04, 1e-3)
        dy = max((float(y.max()) - float(y.min())) * 0.04, 1e-3)
        x_bounds = (float(x.min()) - dx, float(x.max()) + dx)
        y_bounds = (float(y.min()) - dy, float(y.max()) + dy)

    optimal = rows.loc[rows["status"] == "optimal"]
    if {"factor1", "factor2"}.issubset(optimal.columns):
        match = optimal.loc[
            np.isclose(optimal["factor1"], 0.9) & np.isclose(optimal["factor2"], 0.9)
        ]
        if not match.empty:
            row = match.iloc[0]
            px, py, pz = (
                float(row["d1"]),
                float(row["d2"]),
                100.0 * float(row["reward"]),
            )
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
                label=f"90% LP benchmark ({pz:.2f}%)",
            )

    out_offset = 0
    for idx, (raw_name, c1, c2, rew) in enumerate(
        baselines[["name", "cost1", "cost2", "reward"]].itertuples(
            index=False, name=None
        )
    ):
        raw = str(raw_name)
        display = BASELINE_LABELS.get(raw, raw)
        x0, y0, z0 = float(c1), float(c2), 100.0 * float(rew)
        marker, color = _BASELINE_MARKERS.get(
            raw, _FALLBACK_MARKERS[idx % len(_FALLBACK_MARKERS)]
        )
        surface.plot(
            [x0, x0], [y0, y0], [z_floor, z0], color=color, ls=":", lw=0.95, alpha=0.75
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
            label=f"{display} ({z0:.2f}%)",
        )
        if (
            x_bounds is None
            or y_bounds is None
            or (x_bounds[0] <= x0 <= x_bounds[1] and y_bounds[0] <= y0 <= y_bounds[1])
        ):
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
        else:
            x_span, y_span = x_bounds[1] - x_bounds[0], y_bounds[1] - y_bounds[0]
            x_tip = float(
                np.clip(x0, x_bounds[0] + 0.02 * x_span, x_bounds[1] - 0.02 * x_span)
            )
            y_tip = float(
                np.clip(y0, y_bounds[0] + 0.02 * y_span, y_bounds[1] - 0.015 * y_span)
            )
            text_x = min(x_tip - 0.04 * x_span, x_bounds[1] - 0.36 * x_span)
            text_y = y_tip - (0.11 + 0.13 * out_offset) * y_span
            out_offset += 1
            contour.annotate(
                f"{display}: {z0:.2f}%\n" rf"($d=({x0:.2f},\,{y0:.2f})$)",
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
                    arrowstyle="-|>", color=color, lw=1.0, shrinkA=2, shrinkB=1
                ),
                zorder=8,
            )

    if x_bounds is not None and y_bounds is not None:
        contour.set(xlim=x_bounds, ylim=y_bounds)
    else:
        contour.margins(x=0.06, y=0.06)


def plot_pareto(
    rows: pd.DataFrame,
    baselines: pd.DataFrame,
    out_dir: PathLike,
    *,
    formats: Sequence[str] = ("png",),
) -> tuple[Path, ...]:
    """Plot the two-budget constrained LP survival surface and isoline contour grid."""
    table = prepare_pareto_table(rows)
    x, y = np.meshgrid(table.columns.to_numpy(float), table.index.to_numpy(float))
    z = table.to_numpy(float)
    feasible = np.isfinite(z)

    z_floor, z_top = 77.5, 88.2
    if not baselines.empty:
        base_pct = 100.0 * baselines["reward"].to_numpy(float)
        z_floor, z_top = (
            min(z_floor, float(base_pct.min()) - 0.8),
            max(z_top, float(base_pct.max()) + 0.8),
        )
    if feasible.any():
        z_floor, z_top = (
            min(z_floor, float(z[feasible].min()) - 1.0),
            max(z_top, float(z[feasible].max()) + 0.8),
        )

    with publication_context():
        fig = plt.figure(figsize=(11.4, 5.2), layout="constrained")
        surface: Axes3D = fig.add_subplot(1, 2, 1, projection="3d")
        contour: Axes = fig.add_subplot(1, 2, 2)

        for axis in (surface.xaxis, surface.yaxis, surface.zaxis):
            axis.set_pane_color((0.97, 0.98, 0.99, 1.0))  # pyright: ignore[reportAttributeAccessIssue]
            info = getattr(axis, "_axinfo", None)
            if isinstance(info, dict) and "grid" in info:
                info["grid"]["color"] = (0.82, 0.85, 0.89, 1.0)
                info["grid"]["linewidth"] = 0.5

        _render_surface_and_contours(fig, surface, contour, x, y, z)
        _overlay_baselines_and_primary(
            surface, contour, rows, baselines, x, y, feasible, z_floor
        )
        for spine in ("top", "right"):
            contour.spines[spine].set_visible(True)
        contour.grid(False)

        surface.set_zlim(z_floor, z_top)
        surface.set_xlabel(r"High-SOFA budget $d_{\mathrm{SOFA}}$", labelpad=6)
        surface.set_ylabel(r"High-dose budget $d_{\mathrm{dose}}$", labelpad=6)
        surface.set_zlabel("Model survival (%)", labelpad=5)
        surface.view_init(elev=24, azim=-126)
        contour.set(
            xlabel=r"High-SOFA budget $d_{\mathrm{SOFA}}$ (steps)",
            ylabel=r"High-dose budget $d_{\mathrm{dose}}$ (steps)",
        )
        set_panel_title(
            surface, "Constrained survival surface & baselines", panel_index=0
        )
        set_panel_title(contour, "LP survival isolines on budget grid", panel_index=1)

        h_s, l_s = surface.get_legend_handles_labels()
        h_c, l_c = contour.get_legend_handles_labels()
        figure_legend(fig, [*h_s, *h_c], [*l_s, *l_c], ncols=3)
        return (save_figure(fig, out_dir, "pareto.png", formats=formats),)


__all__ = ["plot_pareto"]
