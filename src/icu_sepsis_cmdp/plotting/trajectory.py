"""Render LP-vs-EXP benchmark comparisons and trajectory-KL frontier figures."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from .._types import PathLike
from .style import (
    GRID_ALPHA,
    TableInput,
    as_dataframe,
    bool_column,
    bottom_legend,
    save_figure,
)

_COLOR_FRONTIER = "#136e75"
_COLOR_DOCTOR = "#934d27"
_COLOR_DOCTOR_BAR = "#a7582e"
_COLOR_LP = "#333333"
_COLOR_LP_BAR = "#55566f"
_COLOR_KNEE = "#77717b"

_EXP_METHODS = ("NPG-PD", "ADMM")
_BUDGET_UNITS = (
    "High-SOFA steps",
    "Weighted dose steps",
    "Trajectory KL (nat)",
)
_PROFILE_SOURCES = (
    ("safe_doctor", "Safe clinician", _COLOR_DOCTOR_BAR),
    ("frontier", "KL-constrained policy", _COLOR_FRONTIER),
    ("clinical_lp", "Clinical LP", _COLOR_LP_BAR),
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


def _prepare_exp_trace(rows: TableInput) -> pd.DataFrame:
    frame = as_dataframe(rows)
    if frame.empty or "variant" not in frame.columns:
        return pd.DataFrame()
    last_df = frame.loc[
        (frame["variant"].astype(str) == "last") & frame["method"].isin(_EXP_METHODS)
    ].copy()
    if last_df.empty:
        return last_df
    numeric_cols = (
        "iteration",
        "updates",
        "duality_gap",
        "violation1",
        "violation2",
        "violation_kl",
        "lambda1",
        "lambda2",
        "tau",
    )
    for col in numeric_cols:
        if col in last_df.columns:
            last_df[col] = pd.to_numeric(last_df[col], errors="raise")
    if "feasible" in last_df.columns:
        last_df["feasible"] = bool_column(last_df, "feasible")
    sort_col = "iteration" if "iteration" in last_df.columns else "updates"
    return last_df.sort_values(sort_col, kind="mergesort", ignore_index=True)


def _render_exp_benchmark_figure(
    spec: _ExpPanelSpec,
    last_df: pd.DataFrame,
    references: Mapping[str, Mapping[str, Any]],
) -> Figure:
    fig = Figure(figsize=(10, 3 * len(spec.fields) + 1), layout="constrained")
    axes = fig.subplots(len(spec.fields), 2, squeeze=False, sharex=True, sharey="row")
    palette = dict(zip(_EXP_METHODS, sns.color_palette("tab10", 2), strict=True))

    by_problem = {
        problem: (
            last_df.loc[last_df["problem"] == problem]
            if not last_df.empty
            else pd.DataFrame()
        )
        for problem in ("LP", "EXP")
    }
    legend_col = (
        1
        if (
            not by_problem["EXP"].empty
            or (spec.is_multipliers and references["EXP"].get("prices") is not None)
        )
        else 0
    )

    for column, problem in enumerate(("LP", "EXP")):
        axes[0, column].set_title(problem)
        problem_df = by_problem[problem]
        present_methods = (
            [m for m in _EXP_METHODS if m in set(problem_df["method"].tolist())]
            if not problem_df.empty
            else []
        )
        for i, (field, label) in enumerate(zip(spec.fields, spec.labels, strict=True)):
            ax = axes[i, column]
            if problem == "LP" and i == 2:
                ax.set_axis_off()
                continue
            is_legend_axis = i == 0 and column == legend_col
            if present_methods:
                sns.lineplot(
                    data=problem_df,
                    x="updates",
                    y=field,
                    hue="method",
                    hue_order=present_methods,
                    palette=palette,
                    sort=False,
                    estimator=None,
                    errorbar=None,
                    lw=1.4,
                    legend="auto" if is_legend_axis else False,
                    ax=ax,
                )
                if field == "duality_gap":
                    feasible_df = problem_df.loc[problem_df["feasible"]]
                    if not feasible_df.empty:
                        sns.scatterplot(
                            data=feasible_df,
                            x="updates",
                            y=field,
                            hue="method",
                            hue_order=present_methods,
                            palette=palette,
                            s=12,
                            edgecolor="none",
                            legend=False,
                            ax=ax,
                        )
            else:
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
                    ax.axhline(
                        prices[i],
                        color=".4",
                        ls=":",
                        label="Reference price" if is_legend_axis else None,
                    )
            else:
                ax.axhline(0, color=".6", lw=0.6)
                ax.set_yscale("symlog", linthresh=1e-8)
            ax.grid(alpha=GRID_ALPHA)
            show_ylabel = column == 0 or i == 2
            ax.set(xlabel="Updates", ylabel=label if show_ylabel else "")
            if column == 1 and i == 2:
                ax.yaxis.label.set_visible(True)
                ax.tick_params(labelleft=True)
            ax.set_xscale("symlog", linthresh=50)

    fig.suptitle(spec.title)
    bottom_legend(
        fig,
        axes[0, legend_col],
        ncols=len(_EXP_METHODS) + int(spec.is_multipliers),
        frameon=True,
    )
    return fig


def plot_exp_benchmark(
    rows: TableInput,
    references: Mapping[str, Mapping[str, Any]],
    out_dir: PathLike,
) -> tuple[Path, ...]:
    """Side-by-side LP/EXP last iterates, with signed gaps and native budget units."""
    last_df = _prepare_exp_trace(rows)
    return tuple(
        save_figure(
            _render_exp_benchmark_figure(spec, last_df, references),
            out_dir,
            spec.filename,
        )
        for spec in _EXP_PANEL_SPECS
    )


def _prepare_frontier_frame(rows: TableInput) -> pd.DataFrame:
    frame = as_dataframe(rows)
    if frame.empty:
        return frame
    optimal = frame.loc[frame["status"] == "optimal"].copy()
    if optimal.empty:
        return optimal
    for col in ("kl_budget", "trajectory_kl", "reward"):
        optimal[col] = pd.to_numeric(optimal[col], errors="raise")
    return optimal.sort_values("kl_budget", kind="mergesort", ignore_index=True)


def _prepare_profiles_frame(profiles: TableInput) -> pd.DataFrame:
    frame = as_dataframe(profiles)
    if frame.empty:
        return frame
    frame["state"] = np.asarray(
        pd.to_numeric(frame["state"], errors="raise"), dtype=int
    )
    frame["action"] = np.asarray(
        pd.to_numeric(frame["action"], errors="raise"), dtype=int
    )
    frame["probability"] = pd.to_numeric(frame["probability"], errors="raise")
    frame["kl_budget"] = pd.to_numeric(
        frame["kl_budget"].replace("", np.nan), errors="raise"
    )
    return frame


def _frontier_figure(frontier: pd.DataFrame, summary: Mapping[str, Any]) -> Figure:
    fig = Figure(figsize=(8, 4.6), layout="constrained")
    ax = fig.subplots()
    if not frontier.empty:
        curve = frontier.assign(survival_pct=100.0 * frontier["reward"])
        sns.lineplot(
            data=curve,
            x="trajectory_kl",
            y="survival_pct",
            marker="o",
            markersize=4,
            color=_COLOR_FRONTIER,
            label="Feasible frontier",
            sort=False,
            estimator=None,
            errorbar=None,
            ax=ax,
        )
    for key, label, marker, color in (
        ("safe_doctor", "Safe clinician (reference)", "X", _COLOR_DOCTOR),
        ("clinical_lp", "Clinical LP", "s", _COLOR_LP),
    ):
        ref = summary[key]
        if ref["trajectory_kl"] is not None:
            ax.scatter(
                ref["trajectory_kl"],
                100.0 * ref["reward"],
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


def _state_actions_figure(
    frontier: pd.DataFrame,
    profiles: pd.DataFrame,
    summary: Mapping[str, Any],
) -> Figure:
    fig = Figure(figsize=(9, 6.1), layout="constrained")
    axes = fig.subplots(2, 2, squeeze=False)
    label_map = {key: label for key, label, _ in _PROFILE_SOURCES}
    palette = {label: color for _, label, color in _PROFILE_SOURCES}
    label_order = [label for _, label, _ in _PROFILE_SOURCES]

    for col, (raw_state, raw_action) in enumerate(summary["targets"]):
        state, focus_action = int(raw_state), int(raw_action)
        ax, trend = axes[:, col]
        state_df = (
            profiles.loc[profiles["state"] == state]
            if not profiles.empty
            else pd.DataFrame()
        )
        actions = (
            sorted(int(a) for a in state_df["action"].unique())
            if not state_df.empty
            else []
        )
        if not state_df.empty:
            at_one_nat = (state_df["source"] != "frontier") | np.isclose(
                state_df["kl_budget"].to_numpy(dtype=float), 1.0
            )
            bar_df = state_df.loc[at_one_nat].copy()
            bar_df["source_label"] = bar_df["source"].map(label_map)
            bar_df["probability_pct"] = 100.0 * bar_df["probability"]
            present_labels = [
                label
                for label in label_order
                if label in set(bar_df["source_label"].dropna().tolist())
            ]
            if present_labels:
                sns.barplot(
                    data=bar_df,
                    x="action",
                    y="probability_pct",
                    hue="source_label",
                    order=actions,
                    hue_order=present_labels,
                    palette=palette,
                    width=0.75,
                    errorbar=None,
                    legend="auto" if col == 0 else False,
                    ax=ax,
                )
            for key, _, color in _PROFILE_SOURCES:
                if key == "frontier":
                    continue
                ref_rows = bar_df.loc[bar_df["source"] == key]
                if not ref_rows.empty:
                    match = ref_rows.loc[ref_rows["action"] == focus_action]
                    prob = (
                        float(match["probability"].iloc[0]) if not match.empty else 0.0
                    )
                    trend.axhline(100.0 * prob, ls="--", lw=1.3, color=color)

            if not frontier.empty:
                action_curve = state_df.loc[
                    (state_df["source"] == "frontier")
                    & (state_df["action"] == focus_action),
                    ["kl_budget", "probability"],
                ]
                trend_df = frontier[["kl_budget", "trajectory_kl"]].merge(
                    action_curve, on="kl_budget", how="left"
                )
                trend_df["probability_pct"] = 100.0 * trend_df["probability"].fillna(
                    0.0
                )
                sns.lineplot(
                    data=trend_df,
                    x="trajectory_kl",
                    y="probability_pct",
                    marker="o",
                    markersize=3.5,
                    color=_COLOR_FRONTIER,
                    sort=False,
                    estimator=None,
                    errorbar=None,
                    legend=False,
                    ax=trend,
                )

        ax.set(title=f"State {state} at 1 nat", xlabel="Safe action", ylim=(0, 105))
        trend.set(
            title=f"Action {focus_action}",
            xlabel="Achieved trajectory KL (nat per episode)",
        )
        for panel in (ax, trend):
            panel.grid(axis="y", alpha=GRID_ALPHA)
            panel.set_axisbelow(True)
            panel.set_ylabel("Action probability (%)" if col == 0 else "")

    bottom_legend(fig, axes[0, 0], ncols=3)
    return fig


def plot_kl_frontier(
    rows: TableInput,
    profiles: TableInput,
    summary: Mapping[str, Any],
    out_dir: PathLike,
) -> tuple[Path, Path]:
    """Plot survival against achieved path KL and full focus-state distributions."""
    frontier = _prepare_frontier_frame(rows)
    profiles_df = _prepare_profiles_frame(profiles)
    return (
        save_figure(_frontier_figure(frontier, summary), out_dir, "frontier.png"),
        save_figure(
            _state_actions_figure(frontier, profiles_df, summary),
            out_dir,
            "state_actions.png",
        ),
    )
