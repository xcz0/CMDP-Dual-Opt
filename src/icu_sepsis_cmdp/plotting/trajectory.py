"""Render LP-vs-EXP benchmark comparisons and trajectory-KL frontier figures."""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from .._types import PathLike
from .style import GRID_ALPHA, bool_column, float_column, save_figure

_COLOR_FRONTIER = "#136e75"
_COLOR_DOCTOR = "#934d27"
_COLOR_DOCTOR_BAR = "#a7582e"
_COLOR_LP = "#333333"
_COLOR_LP_BAR = "#55566f"
_COLOR_KNEE = "#77717b"

_BUDGET_UNITS = (
    "High-SOFA steps",
    "Weighted dose steps",
    "Trajectory KL (nat)",
)


@dataclass(frozen=True)
class _ExpPanelSpec:
    filename: str
    title: str
    fields: tuple[str, ...]
    labels: tuple[str, ...]
    is_multipliers: bool = False


_EXP_PANEL_SPECS = (
    _ExpPanelSpec(
        "duality_gap.png",
        "Fixed-price Bellman bound minus last policy reward "
        "(dots indicate feasibility)",
        ("duality_gap",),
        ("Signed gap",),
    ),
    _ExpPanelSpec(
        "budget_deviations.png",
        "Last policy cost minus budget",
        ("violation1", "violation2", "violation_kl"),
        _BUDGET_UNITS,
    ),
    _ExpPanelSpec(
        "multipliers.png",
        "Budget prices at the last iterate",
        ("lambda1", "lambda2", "tau"),
        tuple("Price / " + unit for unit in _BUDGET_UNITS),
        is_multipliers=True,
    ),
)


def _render_exp_benchmark_figure(
    spec: _ExpPanelSpec,
    groups: Mapping[tuple[str, str], list[Mapping[str, Any]]],
    references: Mapping[str, Mapping[str, Any]],
) -> Figure:
    fig = Figure(figsize=(10, 3 * len(spec.fields) + 1), layout="constrained")
    axes = fig.subplots(len(spec.fields), 2, squeeze=False, sharex=True, sharey="row")
    for column, problem in enumerate(("LP", "EXP")):
        axes[0, column].set_title(problem)
        for i, (field, label) in enumerate(zip(spec.fields, spec.labels, strict=True)):
            ax = axes[i, column]
            if problem == "LP" and i == 2:
                ax.set_axis_off()
                continue
            for method, color in (("NPG-PD", "C0"), ("ADMM", "C1")):
                points = groups.get((problem, method), [])
                if not points:
                    continue
                steps = float_column(points, "updates")
                values = float_column(points, field)
                ax.plot(steps, values, color=color, label=method, lw=1.4)
                if field == "duality_gap":
                    feasible = bool_column(points, "feasible")
                    ax.scatter(steps[feasible], values[feasible], color=color, s=6)
            if not any(groups.get((problem, m)) for m in ("NPG-PD", "ADMM")):
                ax.text(
                    0.5,
                    0.5,
                    references[problem]["status"] + " (no iterates)",
                    transform=ax.transAxes,
                    ha="center",
                )
            if spec.is_multipliers:
                prices = references[problem]["prices"]
                if prices is not None:
                    ax.axhline(prices[i], color=".4", ls=":", label="Reference price")
            else:
                ax.axhline(0, color=".6", lw=0.6)
                ax.set_yscale("symlog", linthresh=1e-8)
            ax.grid(alpha=GRID_ALPHA)
            ax.set(xlabel="Updates", ylabel=label)
            ax.set_xscale("symlog", linthresh=50)

    fig.suptitle(spec.title)
    handles, names = axes[0, 1].get_legend_handles_labels()
    if not names:
        handles, names = axes[0, 0].get_legend_handles_labels()
    if names:
        fig.legend(handles, names, loc="outside lower center", ncols=len(names))
    return fig


def plot_exp_benchmark(
    rows: Iterable[Mapping[str, Any]],
    references: Mapping[str, Mapping[str, Any]],
    out_dir: PathLike,
) -> tuple[Path, ...]:
    """Side-by-side LP/EXP last iterates, with signed gaps and native budget units."""
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["variant"] == "last":
            groups[(row["problem"], row["method"])].append(row)
    return tuple(
        save_figure(
            _render_exp_benchmark_figure(spec, groups, references),
            out_dir,
            spec.filename,
        )
        for spec in _EXP_PANEL_SPECS
    )


def _frontier_figure(
    frontier: Sequence[Mapping[str, Any]], summary: Mapping[str, Any]
) -> Figure:
    fig = Figure(figsize=(8, 4.6), layout="constrained")
    ax = fig.subplots()
    ax.plot(
        float_column(frontier, "trajectory_kl"),
        100 * float_column(frontier, "reward"),
        "o-",
        ms=4,
        color=_COLOR_FRONTIER,
        label="Feasible frontier",
    )
    for key, label, marker, color in (
        ("safe_doctor", "Safe clinician (reference)", "X", _COLOR_DOCTOR),
        ("clinical_lp", "Clinical LP", "s", _COLOR_LP),
    ):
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
            color=_COLOR_KNEE,
            label=f"Chord-distance candidate ({candidate['kl_budget']:g} nat)",
        )
    ax.set(
        xlabel="Achieved trajectory KL (nat per episode)",
        ylabel="Model survival (%)",
    )
    ax.grid(axis="y", alpha=GRID_ALPHA)
    ax.legend(frameon=False)
    return fig


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _state_actions_figure(
    frontier: Sequence[Mapping[str, Any]],
    profiles: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
) -> Figure:
    fig = Figure(figsize=(9, 6.1), layout="constrained")
    axes = fig.subplots(2, 2, squeeze=False)
    sources = (
        ("safe_doctor", "Safe clinician", _COLOR_DOCTOR_BAR),
        ("frontier", "KL-constrained policy", _COLOR_FRONTIER),
        ("clinical_lp", "Clinical LP", _COLOR_LP_BAR),
    )
    for col, (raw_state, raw_action) in enumerate(summary["targets"]):
        state, focus_action = int(raw_state), int(raw_action)
        state_rows = [r for r in profiles if int(r["state"]) == state]
        actions = sorted({int(r["action"]) for r in state_rows})
        positions = np.arange(len(actions))
        ax, trend = axes[:, col]
        for i, (key, label, color) in enumerate(sources):
            reference = {
                int(r["action"]): float(r["probability"])
                for r in state_rows
                if r["source"] == key
                and (key != "frontier" or _optional_float(r["kl_budget"]) == 1.0)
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
                        100 * reference.get(focus_action, 0.0),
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
            _optional_float(r["kl_budget"]): float(r["probability"])
            for r in state_rows
            if r["source"] == "frontier" and int(r["action"]) == focus_action
        }
        trend.plot(
            float_column(frontier, "trajectory_kl"),
            [100 * by_radius.get(float(r["kl_budget"]), 0.0) for r in frontier],
            "o-",
            ms=3.5,
            color=_COLOR_FRONTIER,
        )
        trend.set(
            title=f"Action {focus_action}",
            xlabel="Achieved trajectory KL (nat per episode)",
        )
        for panel in (ax, trend):
            panel.grid(axis="y", alpha=GRID_ALPHA)
            panel.set_axisbelow(True)
            if col == 0:
                panel.set_ylabel("Action probability (%)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    return fig


def plot_kl_frontier(
    rows: Iterable[Mapping[str, Any]],
    profiles: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    out_dir: PathLike,
) -> tuple[Path, Path]:
    """Plot survival against achieved path KL and full focus-state distributions."""
    frontier = [r for r in rows if r["status"] == "optimal"]
    return (
        save_figure(_frontier_figure(frontier, summary), out_dir, "frontier.png"),
        save_figure(
            _state_actions_figure(frontier, profiles, summary),
            out_dir,
            "state_actions.png",
        ),
    )
