"""Render benchmark and Pareto figures from the recorded experiment rows."""

from collections import defaultdict
from dataclasses import dataclass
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


@dataclass
class _TraceSeries:
    name: str
    variant: str
    rows: list
    steps: np.ndarray
    seconds: np.ndarray
    color: tuple
    linestyle: str

    @property
    def style(self):
        return dict(label=self.name, color=self.color, ls=self.linestyle)

    @property
    def averaged(self):
        return self.variant != "last"


def _trace_series(trace_rows):
    groups = defaultdict(list)
    for row in trace_rows:
        groups[row["method"], row["variant"]].append(row)
    if not groups:
        raise ValueError("Benchmark plots require at least one trace row.")
    # Historic CSVs record elapsed time and outer iterations only.
    modern = "core_s" in next(iter(groups.values()))[0]
    step_column, time_column = (
        ("updates", "core_s") if modern else ("iteration", "elapsed_s")
    )
    palette = {}
    series = []
    for (method, variant), rows in groups.items():
        name = method + {"last": "", "avg": " mean", "tail": " tail"}[variant]
        rows.sort(key=lambda row: int(row["iteration"]))
        family = name.replace(" normalized", "")
        index = palette.setdefault(family, len(palette))
        series.append(
            _TraceSeries(
                name,
                variant,
                rows,
                _column(rows, step_column),
                _column(rows, time_column),
                colormaps["tab10"](index % 10),
                "--" if "normalized" in name else "-",
            )
        )
    return series, modern


def _convergence_figure(series, optimum, step_label, time_label):
    fig = Figure(figsize=(10.8, 6), layout="constrained")
    by_step, by_time = fig.subplots(1, 2, sharey=True)
    for line in series:
        error = np.abs(_column(line.rows, "reward") - optimum)
        error = np.maximum(error, np.finfo(float).eps)
        for ax, x in ((by_step, line.steps), (by_time, line.seconds)):
            ax.semilogy(x, error, lw=1.7, **line.style)
    by_step.set(xlabel=step_label, ylabel="Absolute reward gap to LP")
    by_step.set_xscale("symlog", linthresh=10)
    by_time.set_xlabel(time_label)
    for ax in (by_step, by_time):
        ax.grid(alpha=0.2)
    fig.suptitle("Convergence to the LP reward")
    _legend(fig, by_step)
    return fig


def _budget_figure(series, step_label):
    fig = Figure(figsize=(10.8, 6), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, key, title in zip(
        axes,
        ("violation1", "violation2"),
        ("High-SOFA exposure", "Weighted high-dose exposure"),
        strict=True,
    ):
        for line in series:
            ax.plot(line.steps, _column(line.rows, key), lw=1.7, **line.style)
        ax.axhline(0, color="0.25", ls="--", lw=1)
        ax.set(xlabel=step_label, ylabel="Expected cost minus budget", title=title)
        ax.set_xscale("symlog", linthresh=10)
        ax.grid(alpha=0.2)
    fig.suptitle("Signed budget deviations")
    _legend(fig, axes[0])
    return fig


def _phase_figure(series, ref):
    fig = Figure(figsize=(10.8, 6), layout="constrained")
    dual, detail = fig.subplots(1, 2)
    p1, p2 = float(ref["lambda1"]), float(ref["lambda2"])
    for ax in (dual, detail):
        for line in series:
            if line.averaged:
                continue
            first, second = _column(line.rows, "lambda1"), _column(line.rows, "lambda2")
            ax.plot(first, second, lw=1.4, alpha=0.9, **line.style)
            ax.scatter(first[-1], second[-1], color=line.color, s=22, zorder=3)
        ax.scatter(
            p1, p2, marker="*", s=120, color="black", zorder=4, label="LP reference"
        )
        ax.set(
            xlabel=r"High-SOFA multiplier $\lambda_{\mathrm{SOFA}}$",
            ylabel=r"High-dose multiplier $\lambda_{\mathrm{dose}}$",
        )
        ax.grid(alpha=0.2)
    radius = max(abs(p1), abs(p2), 1e-3) * 1.5
    dual.set_title("Full trajectory")
    detail.set(
        title="Around the LP solution",
        xlim=(p1 - radius, p1 + radius),
        ylim=(p2 - radius, p2 + radius),
    )
    fig.suptitle("Dual trajectories (dots mark last iterates)")
    _legend(fig, dual)
    return fig


def _gap_figure(series):
    fig = Figure(figsize=(11, 6), layout="constrained")
    policy_gap, dual_error = fig.subplots(1, 2)
    for line in series:
        feasible = (
            np.maximum(
                _column(line.rows, "violation1"), _column(line.rows, "violation2")
            )
            <= 1e-8
        )
        signed = _column(line.rows, "duality_gap")
        certified = np.where(
            feasible & (signed >= 0), np.maximum(signed, 1e-15), np.nan
        )
        policy_gap.plot(line.steps, certified, marker=".", ms=3, lw=1.3, **line.style)
        if not line.averaged:
            dual_error.plot(
                line.steps,
                np.maximum(_column(line.rows, "dual_suboptimality"), 1e-15),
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
        ax.grid(alpha=0.2)
    fig.suptitle("Fixed-price dual bounds at policy checkpoints")
    _legend(fig, policy_gap)
    return fig


def plot_benchmark(trace_rows, ref, out_dir):
    """Draw the figures supported by the recorded trace columns."""
    series, modern = _trace_series(trace_rows)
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
    return tuple(_save(fig, out_dir, name) for name, fig in figures)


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
        # Axes3D.scatter accepts array-like and scalar floats for zs.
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
    for i, row in enumerate(baselines):
        x0, y0, z0 = (float(row[key]) for key in ("cost1", "cost2", "reward"))
        marker = ("o", "s", "^", "D")[i % 4]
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


def plot_exp_benchmark(rows, references, out_dir):
    """Side-by-side LP/EXP last iterates, with signed gaps and native budget units."""
    budgets = ("High-SOFA steps", "Weighted dose steps", "Trajectory KL (nat)")
    groups = defaultdict(list)
    for row in rows:
        if row["variant"] == "last":
            groups[row["problem"], row["method"]].append(row)
    for filename, title, fields, labels in (
        (
            "duality_gap.png",
            "Fixed-price Bellman bound minus last policy reward",
            ("duality_gap",),
            ("Signed gap",),
        ),
        (
            "budget_deviations.png",
            "Last policy cost minus budget",
            ("violation1", "violation2", "violation_kl"),
            budgets,
        ),
        (
            "multipliers.png",
            "Budget prices at the last iterate",
            ("lambda1", "lambda2", "tau"),
            tuple("Price / " + unit for unit in budgets),
        ),
    ):
        fig = Figure(figsize=(10, 3 * len(fields) + 1), layout="constrained")
        axes = fig.subplots(len(fields), 2, squeeze=False, sharex=True, sharey="row")
        for column, problem in enumerate(("LP", "EXP")):
            axes[0, column].set_title(problem)
            for i, (field, label) in enumerate(zip(fields, labels, strict=True)):
                ax = axes[i, column]
                if problem == "LP" and i == 2:
                    ax.set_axis_off()
                    continue
                for method, color in (("NPG-PD", "C0"), ("ADMM", "C1")):
                    points = groups[problem, method]
                    if not points:
                        continue
                    steps, values = _column(points, "updates"), _column(points, field)
                    ax.plot(steps, values, color=color, label=method, lw=1.4)
                    if field == "duality_gap":
                        feasible = np.array([r["feasible"] for r in points], dtype=bool)
                        ax.scatter(steps[feasible], values[feasible], color=color, s=6)
                if not any(groups[problem, m] for m in ("NPG-PD", "ADMM")):
                    ax.text(
                        0.5,
                        0.5,
                        references[problem]["status"] + " (no iterates)",
                        transform=ax.transAxes,
                        ha="center",
                    )
                if filename == "multipliers.png":
                    prices = references[problem]["prices"]
                    if prices is not None:
                        ax.axhline(
                            prices[i], color=".4", ls=":", label="Reference price"
                        )
                else:
                    ax.axhline(0, color=".6", lw=0.6)
                    ax.set_yscale("symlog", linthresh=1e-8)
                ax.grid(alpha=0.2)
                ax.set(xlabel="Updates", ylabel=label)
                ax.set_xscale("symlog", linthresh=50)
        fig.suptitle(
            title + (" (dots indicate feasibility)" if len(fields) == 1 else "")
        )
        handles, names = axes[0, 1].get_legend_handles_labels()
        if not names:
            handles, names = axes[0, 0].get_legend_handles_labels()
        if names:
            fig.legend(handles, names, loc="outside lower center", ncols=len(names))
        _save(fig, out_dir, filename)


def plot_kl_frontier(rows, profiles, summary, out_dir):
    """Plot survival against achieved path KL and full focus-state distributions."""
    frontier = [r for r in rows if r["status"] == "optimal"]
    fig = Figure(figsize=(8, 4.6), layout="constrained")
    ax = fig.subplots()
    ax.plot(
        _column(frontier, "trajectory_kl"),
        100 * _column(frontier, "reward"),
        "o-",
        ms=4,
        color="#136e75",
        label="Feasible frontier",
    )
    for key, label, marker, color in [
        ("safe_doctor", "Safe clinician (reference)", "X", "#934d27"),
        ("clinical_lp", "Clinical LP", "s", "#333333"),
    ]:
        ref = summary[key]
        if ref["trajectory_kl"] is not None:
            ax.scatter(
                ref["trajectory_kl"],
                100 * ref["reward"],
                marker=marker,
                s=65,
                color=color,
                label=label,
                zorder=4,
            )
    candidate = summary["knee_refined"]
    if candidate is not None:
        ax.axvline(
            candidate["trajectory_kl"],
            ls="--",
            lw=1.2,
            color="#77717b",
            label=f"Chord-distance candidate ({candidate['kl_budget']:g} nat)",
        )
    ax.set(
        xlabel="Achieved trajectory KL (nat per episode)", ylabel="Model survival (%)"
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    _save(fig, out_dir, "frontier.png")

    fig = Figure(figsize=(9, 6.1), layout="constrained")
    axes = fig.subplots(2, 2, squeeze=False)
    for col, (state, focus_action) in enumerate(summary["targets"]):
        state_rows = [r for r in profiles if r["state"] == state]
        actions = sorted({r["action"] for r in state_rows})
        positions = np.arange(len(actions))
        ax, trend = axes[:, col]
        for i, (key, label, color) in enumerate(
            [
                ("safe_doctor", "Safe clinician", "#a7582e"),
                ("frontier", "KL-constrained policy", "#136e75"),
                ("clinical_lp", "Clinical LP", "#55566f"),
            ]
        ):
            reference = {
                r["action"]: r["probability"]
                for r in state_rows
                if r["source"] == key and (key != "frontier" or r["kl_budget"] == 1)
            }
            if reference:
                ax.bar(
                    positions + (i - 1) * 0.25,
                    [100 * reference[a] for a in actions],
                    0.25,
                    label=label,
                    color=color,
                )
                if key != "frontier":
                    trend.axhline(
                        100 * reference.get(focus_action, 0),
                        ls="--",
                        lw=1.3,
                        color=color,
                    )
        ax.set(
            title=f"State {state} at 1 nat",
            xlabel="Safe action",
            xticks=positions,
            xticklabels=[str(a) for a in actions],
            ylim=(0, 105),
        )
        by_radius = {
            r["kl_budget"]: r["probability"]
            for r in state_rows
            if r["source"] == "frontier" and r["action"] == focus_action
        }
        trend.plot(
            _column(frontier, "trajectory_kl"),
            [100 * by_radius.get(r["kl_budget"], 0) for r in frontier],
            "o-",
            ms=3.5,
            color="#136e75",
        )
        trend.set(
            title=f"Action {focus_action}",
            xlabel="Achieved trajectory KL (nat per episode)",
        )
        for panel in (ax, trend):
            panel.grid(axis="y", alpha=0.2)
            panel.set_axisbelow(True)
            if col == 0:
                panel.set_ylabel("Action probability (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    _save(fig, out_dir, "state_actions.png")
