"""Render benchmark and Pareto figures from the recorded experiment rows."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib import colormaps, colors
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def _save(fig, out_dir, name):
    path = Path(out_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    return path


def _column(rows, key):
    return np.asarray([float(row[key]) for row in rows])


def _legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)


def plot_benchmark(trace_rows, ref, out_dir):
    """Plot re-evaluated policy performance and dual trajectories at checkpoints."""
    groups = defaultdict(list)
    for row in trace_rows:
        groups[row["algorithm"]].append(row)
    if not groups:
        raise ValueError("Benchmark plots require at least one trace row.")

    convergence = Figure(figsize=(10.8, 6), layout="constrained")
    errors = convergence.subplots(1, 2, sharey=True)
    deviations = Figure(figsize=(10.8, 6), layout="constrained")
    budgets = deviations.subplots(1, 2)
    phase = Figure(figsize=(10.8, 6), layout="constrained")
    dual, detail = phase.subplots(1, 2)

    modern = "core_s" in next(iter(groups.values()))[0]
    if modern:
        gap_figure = Figure(figsize=(11, 6), layout="constrained")
        gaps = gap_figure.subplots(1, 2)
        gap_figure.suptitle("Fixed-price dual bounds at policy checkpoints")
        gaps[0].set(ylabel="Dual bound minus feasible policy reward", xlabel="Updates")
        gaps[1].set(ylabel="Dual bound minus LP optimum", xlabel="Updates")
        for ax in gaps:
            ax.set_yscale("log")
            ax.set_xscale("symlog", linthresh=10)
            ax.grid(alpha=.2)
    palette = {}
    for name, rows in groups.items():
        rows = sorted(rows, key=lambda row: int(row["iteration"]))
        family = name.replace(" normalized", "")
        index = palette.setdefault(family, len(palette))
        color = colormaps["tab10"](index % 10)
        style = "--" if "normalized" in name else "-"
        iteration = _column(rows, "updates" if modern else "iteration")
        error = np.abs(_column(rows, "reward") - float(ref["reward"]))
        # An exact zero is shown at floating-point precision on the log scale.
        error = np.maximum(error, np.finfo(float).eps)
        for ax, x in zip(errors, (iteration, _column(rows, "core_s" if modern else "elapsed_s"))):
            ax.semilogy(x, error, label=name, color=color, lw=1.7, ls=style)
        for i, ax in enumerate(budgets, start=1):
            ax.plot(iteration, _column(rows, f"violation{i}"), label=name,
                    color=color, lw=1.7, ls=style)
        average = name.endswith((" mean", " tail"))
        if modern:
            feasible = np.maximum(_column(rows, "violation1"), _column(rows, "violation2")) <= 1e-8
            signed = _column(rows, "duality_gap")
            # Keep infeasible or negative signed differences out of log-gap lines.
            certified = np.where(feasible & (signed >= 0), np.maximum(signed, 1e-15), np.nan)
            gaps[0].plot(iteration, certified, marker=".", ls=style, ms=3, lw=1.3, color=color, label=name)
            if not average:
                gaps[1].plot(iteration, np.maximum(_column(rows, "dual_suboptimality"), 1e-15),
                             color=color, ls=style, label=name)
        if not average:
            first, second = _column(rows, "lambda1"), _column(rows, "lambda2")
            for ax in (dual, detail):
                ax.plot(first, second, label=name, color=color, lw=1.4, alpha=.9, ls=style)
                ax.scatter(first[-1], second[-1], color=color, s=22, zorder=3)

    errors[0].set(xlabel="Iteration", ylabel="Absolute reward gap to LP")
    errors[1].set_xlabel("Core update time (seconds)" if modern else "Elapsed time (seconds)")
    if modern:
        errors[0].set_xlabel("Updates")
    convergence.suptitle("Convergence to the LP reward")
    for ax, title in zip(budgets, ("High-SOFA exposure", "Weighted high-dose exposure")):
        ax.axhline(0, color="0.25", ls="--", lw=1)
        ax.set(xlabel="Updates" if modern else "Iteration", ylabel="Expected cost minus budget", title=title)
    deviations.suptitle("Signed budget deviations")

    for ax in (errors[0], *budgets):
        ax.set_xscale("symlog", linthresh=10)
    p1, p2 = float(ref["lambda1"]), float(ref["lambda2"])
    for ax in (dual, detail):
        ax.scatter(p1, p2, marker="*", s=120, color="black", zorder=4, label="LP reference")
        ax.set(xlabel=r"High-SOFA multiplier $\lambda_1$",
               ylabel=r"High-dose multiplier $\lambda_2$")
    phase.suptitle("Dual trajectories (dots mark last iterates)")
    radius = max(abs(p1), abs(p2), 1e-3) * 1.5
    dual.set_title("Full trajectory")
    detail.set(title="Around the LP solution", xlim=(p1-radius, p1+radius),
               ylim=(p2-radius, p2+radius))
    for ax in (*errors, *budgets, dual, detail):
        ax.grid(alpha=.2)
    for fig, ax in ((convergence, errors[0]), (deviations, budgets[0]), (phase, dual)):
        _legend(fig, ax)
    paths = (_save(convergence, out_dir, "convergence.png"),
            _save(deviations, out_dir, "budget_deviations.png"),
            _save(phase, out_dir, "dual_phase.png"))
    if modern:
        if not any(np.isfinite(line.get_ydata()).any() for line in gaps[0].lines):
            gaps[0].text(.5, .5, "No feasible checkpoint", ha="center",
                         transform=gaps[0].transAxes)
        _legend(gap_figure, gaps[0])
        paths += (_save(gap_figure, out_dir, "duality_gap.png"),)
    return paths


def plot_pareto(rows, baselines, out_dir):
    """Plot the LP value as a function of both budgets, masking unsolved points."""
    rows = list(rows)
    if not rows:
        raise ValueError("Pareto plots require at least one budget point.")
    d1 = np.unique(_column(rows, "d1"))
    d2 = np.unique(_column(rows, "d2"))
    z = np.full((len(d2), len(d1)), np.nan)
    for row in rows:
        if row["status"] == "optimal":
            ix = np.searchsorted(d1, float(row["d1"]))
            iy = np.searchsorted(d2, float(row["d2"]))
            z[iy, ix] = float(row["reward"])
    x, y = np.meshgrid(d1, d2)
    feasible = np.isfinite(z)
    fig = Figure(figsize=(12, 6.2), layout="constrained")
    surface = fig.add_subplot(121, projection="3d")
    contour = fig.add_subplot(122)
    cmap = colormaps["viridis"]
    if feasible.any():
        low, high = z[feasible].min(), z[feasible].max()
        if high == low:
            low, high = low - 1e-6, high + 1e-6
        norm = colors.Normalize(low, high)
        # Drawing only complete cells prevents a surface from spanning holes.
        good_cells = feasible[:-1, :-1] & feasible[1:, :-1] & feasible[:-1, 1:] & feasible[1:, 1:]
        if good_cells.any():
            vertices = np.stack((x, y, z), axis=-1)
            cells = np.stack((vertices[:-1, :-1], vertices[1:, :-1],
                              vertices[1:, 1:], vertices[:-1, 1:]), axis=2)[good_cells]
            cell_colors = cmap(norm(cells[:, :, 2].mean(axis=1)))
            surface.add_collection3d(Poly3DCollection(cells, facecolors=cell_colors,
                                                      alpha=.86, linewidths=0))
            contour.contourf(x, y, np.ma.masked_invalid(z), levels=np.linspace(low, high, 17),
                             cmap=cmap, norm=norm, corner_mask=False)
        # Axes3D.scatter accepts array-like and scalar floats for zs.
        surface.scatter(x[feasible], y[feasible],
                        z[feasible],  # pyright: ignore[reportArgumentType]
                        c=z[feasible], cmap=cmap, norm=norm, s=8, depthshade=False)
        points = contour.scatter(x[feasible], y[feasible], c=z[feasible],
                                 cmap=cmap, norm=norm, s=12)
        fig.colorbar(points, ax=contour, shrink=.76, label="Optimal model reward")
    if (~feasible).any():
        contour.scatter(x[~feasible], y[~feasible], marker="x", color=".5", s=20,
                        label="Unsolved grid point")
    for i, row in enumerate(baselines):
        x0, y0, z0 = (float(row[key]) for key in ("cost1", "cost2", "reward"))
        marker = ("o", "s", "^", "D")[i % 4]
        color = colormaps["Set1"](i % 9)
        contour.scatter(x0, y0, label=row["name"], marker=marker, s=54,
                        edgecolors="black", color=color, linewidths=.7)
        surface.scatter(x0, y0,
                        z0,  # pyright: ignore[reportArgumentType]
                        depthshade=False, marker=marker, s=54,
                        edgecolors="black", color=color, linewidths=.7)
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
    _legend(fig, contour)
    return (_save(fig, out_dir, "pareto.png"),)
