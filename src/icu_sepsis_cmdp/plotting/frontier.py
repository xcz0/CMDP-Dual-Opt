"""Render trajectory-KL survival frontier and critical-state action allocation figures."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .._types import PathLike
from .data import (
    TableInput,
    format_action_tick,
    prepare_frontier_frame,
    prepare_profiles_frame,
)
from .theme import (
    PALETTE,
    figure_legend,
    publication_context,
    save_figure,
    set_panel_title,
    style_axes,
)

_PROFILE_SOURCES: tuple[tuple[str, str, str], ...] = (
    ("safe_doctor", r"Safe clinician ($\pi_0$)", PALETTE["doctor"]),
    ("frontier", "1-nat EXP policy", PALETTE["frontier"]),
    ("clinical_lp", "Clinical LP", PALETTE["charcoal"]),
)


def _render_low_kl_inset(
    ax: Axes,
    frontier: pd.DataFrame,
    summary: Mapping[str, Any],
) -> None:
    """Embed a low-KL zoom inset (0 to 1.1 nat) when dense small-radius scan points exist."""
    if frontier.empty:
        return
    max_kl = float(frontier["trajectory_kl"].to_numpy(dtype=float).max())
    low_df = frontier.loc[frontier["trajectory_kl"] <= 1.15]
    if max_kl < 6.0 or len(low_df) < 4:
        return

    inset = ax.inset_axes((0.54, 0.09, 0.42, 0.38))
    inset.set_facecolor("#F8FAFC")
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#94A3B8")
        spine.set_linewidth(0.65)

    min_kl_info = summary.get("min_feasible_kl")
    exact_min_kl: float | None = None
    exact_min_surv: float | None = None
    if (
        isinstance(min_kl_info, Mapping)
        and min_kl_info.get("status") == "optimal"
        and min_kl_info.get("trajectory_kl") not in (None, "Infinity")
        and min_kl_info.get("reward") is not None
    ):
        exact_min_kl = float(min_kl_info["trajectory_kl"])
        exact_min_surv = 100.0 * float(min_kl_info["reward"])

    shade_limit = (
        exact_min_kl
        if exact_min_kl is not None
        else float(frontier["trajectory_kl"].iloc[0])
    )
    if shade_limit > 0.0:
        inset.axvspan(
            0.0,
            shade_limit,
            color=PALETTE["vermilion"],
            alpha=0.10,
            lw=0,
            zorder=0,
        )
    if exact_min_kl is not None and exact_min_surv is not None:
        inset.axvline(
            exact_min_kl,
            color=PALETTE["vermilion"],
            ls="--",
            lw=0.95,
            alpha=0.88,
            zorder=2,
        )
        inset.scatter(
            exact_min_kl,
            exact_min_surv,
            marker="^",
            s=36,
            color=PALETTE["vermilion"],
            edgecolors="#111827",
            linewidths=0.55,
            zorder=6,
        )
        inset.annotate(
            rf"$d_{{\mathrm{{KL}}}}^{{\min}}={exact_min_kl:.4f}$",
            xy=(exact_min_kl, exact_min_surv),
            xytext=(exact_min_kl + 0.14, exact_min_surv - 0.12),
            fontsize=7.3,
            color=PALETTE["vermilion"],
            va="center",
            ha="left",
            arrowprops={
                "arrowstyle": "-",
                "color": PALETTE["vermilion"],
                "lw": 0.7,
                "alpha": 0.85,
            },
            zorder=7,
        )

    inset.plot(
        low_df["trajectory_kl"].to_numpy(dtype=float),
        low_df["survival_pct"].to_numpy(dtype=float),
        color=PALETTE["frontier"],
        lw=1.55,
        marker="o",
        markersize=4.0,
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=3,
    )

    doc = summary.get("safe_doctor")
    if doc is not None and doc.get("trajectory_kl") is not None:
        inset.scatter(
            float(doc["trajectory_kl"]),
            100.0 * float(doc["reward"]),
            marker="X",
            s=52,
            color=PALETTE["doctor"],
            edgecolors="#111827",
            linewidths=0.6,
            zorder=5,
        )

    one_nat = low_df.loc[np.isclose(low_df["kl_budget"].to_numpy(dtype=float), 1.0)]
    if not one_nat.empty:
        row_1 = one_nat.iloc[0]
        inset.scatter(
            float(row_1["trajectory_kl"]),
            float(row_1["survival_pct"]),
            marker="D",
            s=46,
            facecolors="#F59E0B",
            edgecolors="#111827",
            linewidths=0.7,
            zorder=6,
        )

    low_surv = low_df["survival_pct"].to_numpy(dtype=float)
    y_min = float(low_surv.min())
    if exact_min_surv is not None:
        y_min = min(y_min, exact_min_surv)
    if doc is not None and doc.get("reward") is not None:
        y_min = min(y_min, 100.0 * float(doc["reward"]))
    y_max = float(low_surv.max())
    y_pad = max((y_max - y_min) * 0.14, 0.25)

    inset.set_xlim(-0.04, 1.12)
    inset.set_ylim(y_min - y_pad, y_max + y_pad)
    inset.grid(True, alpha=0.20, lw=0.45)
    inset.tick_params(labelsize=7.6)
    inset.set_title("Low-KL regime (0–1.1 nat)", fontsize=8.3, pad=3.5)


def _frontier_figure(
    frontier: pd.DataFrame,
    summary: Mapping[str, Any],
) -> Figure:
    fig = Figure(figsize=(8.0, 4.8), layout="constrained")
    ax = fig.subplots()
    handles: list[Artist] = []
    labels: list[str] = []

    if not frontier.empty:
        kl_vals = frontier["trajectory_kl"].to_numpy(dtype=float)
        surv_vals = frontier["survival_pct"].to_numpy(dtype=float)

        if len(frontier) >= 3:
            ax.plot(
                [kl_vals[0], kl_vals[-1]],
                [surv_vals[0], surv_vals[-1]],
                color="#94A3B8",
                ls=":",
                lw=1.05,
                zorder=1,
            )
            handles.append(Line2D([0], [0], color="#94A3B8", ls=":", lw=1.1))
            labels.append("Endpoint chord")

        ax.plot(
            kl_vals,
            surv_vals,
            color=PALETTE["frontier"],
            lw=1.85,
            marker="o",
            markersize=4.6,
            markeredgecolor="white",
            markeredgewidth=0.5,
            zorder=3,
        )
        handles.append(
            Line2D(
                [0],
                [0],
                color=PALETTE["frontier"],
                lw=1.85,
                marker="o",
                markersize=4.8,
                markeredgecolor="white",
                markeredgewidth=0.5,
            )
        )
        labels.append("Feasible EXP frontier")

    doc = summary.get("safe_doctor")
    if doc is not None and doc.get("trajectory_kl") is not None:
        ax.scatter(
            float(doc["trajectory_kl"]),
            100.0 * float(doc["reward"]),
            marker="X",
            s=76,
            color=PALETTE["doctor"],
            edgecolors="#111827",
            linewidths=0.7,
            zorder=6,
        )
        handles.append(
            Line2D(
                [0],
                [0],
                marker="X",
                linestyle="none",
                markerfacecolor=PALETTE["doctor"],
                markeredgecolor="#111827",
                markeredgewidth=0.7,
                markersize=7.4,
            )
        )
        labels.append(r"Safe clinician ($\pi_0$)")

    candidate = summary.get("knee_refined")
    knee_budget = float(candidate["kl_budget"]) if candidate is not None else np.nan
    if not frontier.empty:
        one_nat = frontier.loc[
            np.isclose(frontier["kl_budget"].to_numpy(dtype=float), 1.0)
        ]
        if not one_nat.empty and not np.isclose(knee_budget, 1.0):
            row_1 = one_nat.iloc[0]
            ax.scatter(
                float(row_1["trajectory_kl"]),
                float(row_1["survival_pct"]),
                marker="D",
                s=58,
                facecolors="#F59E0B",
                edgecolors="#111827",
                linewidths=0.75,
                zorder=6,
            )
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="D",
                    linestyle="none",
                    markerfacecolor="#F59E0B",
                    markeredgecolor="#111827",
                    markeredgewidth=0.75,
                    markersize=6.4,
                )
            )
            labels.append("1-nat EXP benchmark")

    if candidate is not None:
        knee_kl = float(candidate["trajectory_kl"])
        ax.axvline(
            knee_kl,
            ls="--",
            lw=1.15,
            color=PALETTE["violet"],
            alpha=0.85,
            zorder=2,
        )
        if not frontier.empty:
            knee_rows = frontier.loc[
                np.isclose(
                    frontier["kl_budget"].to_numpy(dtype=float),
                    knee_budget,
                )
            ]
            if not knee_rows.empty:
                kr = knee_rows.iloc[0]
                ax.scatter(
                    float(kr["trajectory_kl"]),
                    float(kr["survival_pct"]),
                    marker="o",
                    s=95,
                    facecolors="none",
                    edgecolors=PALETTE["violet"],
                    linewidths=1.4,
                    zorder=5,
                )
        handles.append(Line2D([0], [0], color=PALETTE["violet"], ls="--", lw=1.2))
        labels.append(f"Chord-distance knee ({knee_budget:g} nat)")

    lp_ref = summary.get("clinical_lp")
    lp_kl_val: float | None = None
    if lp_ref is not None and lp_ref.get("trajectory_kl") not in (None, "Infinity"):
        lp_kl_val = float(lp_ref["trajectory_kl"])
        lp_surv = 100.0 * float(lp_ref["reward"])
        ax.axhline(
            lp_surv,
            color=PALETTE["charcoal"],
            ls=":",
            lw=0.85,
            alpha=0.45,
            zorder=1,
        )
        ax.scatter(
            lp_kl_val,
            lp_surv,
            marker="s",
            s=66,
            color=PALETTE["charcoal"],
            edgecolors="white",
            linewidths=0.6,
            zorder=6,
        )
        handles.append(
            Line2D(
                [0],
                [0],
                marker="s",
                linestyle="none",
                markerfacecolor=PALETTE["charcoal"],
                markeredgecolor="white",
                markeredgewidth=0.6,
                markersize=6.8,
            )
        )
        labels.append("Clinical LP")

    sat_ref = summary.get("saturation_kl")
    if (
        isinstance(sat_ref, Mapping)
        and sat_ref.get("status") == "optimal"
        and sat_ref.get("trajectory_kl") not in (None, "Infinity")
        and sat_ref.get("reward") is not None
    ):
        sat_kl_val = float(sat_ref["trajectory_kl"])
        if lp_kl_val is None or abs(sat_kl_val - lp_kl_val) > 1e-4:
            sat_surv = 100.0 * float(sat_ref["reward"])
            ax.scatter(
                sat_kl_val,
                sat_surv,
                marker="*",
                s=105,
                color=PALETTE["teal"],
                edgecolors="#111827",
                linewidths=0.6,
                zorder=6,
            )
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="*",
                    linestyle="none",
                    markerfacecolor=PALETTE["teal"],
                    markeredgecolor="#111827",
                    markeredgewidth=0.6,
                    markersize=8.0,
                )
            )
            labels.append("Minimum saturation KL")

    _render_low_kl_inset(ax, frontier, summary)
    style_axes(ax)
    ax.set(
        xlabel=r"Achieved trajectory KL $J_{\mathrm{KL}}(\pi)$ (nat per episode)",
        ylabel="Model survival (%)",
    )
    figure_legend(fig, handles, labels, ncols=3)
    return fig


def _action_tick_labels(
    state_df: pd.DataFrame,
    actions: Sequence[int],
    focus_action: int,
) -> list[str]:
    has_levels = {"iv", "vp"}.issubset(state_df.columns)
    labels: list[str] = []
    for action in actions:
        iv_val: int | None = None
        vp_val: int | None = None
        if has_levels:
            sub = state_df.loc[state_df["action"] == action, ["iv", "vp"]].dropna()
            if not sub.empty:
                iv_val = int(sub["iv"].iloc[0])
                vp_val = int(sub["vp"].iloc[0])
        labels.append(
            format_action_tick(
                action,
                iv=iv_val,
                vp=vp_val,
                is_focus=(action == focus_action),
            )
        )
    return labels


def _state_actions_figure(
    frontier: pd.DataFrame,
    profiles: pd.DataFrame,
    summary: Mapping[str, Any],
) -> Figure:
    fig = Figure(figsize=(9.8, 6.4), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=(1.08, 1.0))

    top_left = fig.add_subplot(gs[0, 0])
    top_right = fig.add_subplot(gs[0, 1], sharey=top_left)
    top_right.tick_params(labelleft=False)

    bot_left = fig.add_subplot(gs[1, 0])
    bot_right = fig.add_subplot(gs[1, 1], sharey=bot_left)
    bot_right.tick_params(labelleft=False)

    top_axes = (top_left, top_right)
    bot_axes = (bot_left, bot_right)
    max_trend_pct = 0.0

    for col, (raw_state, raw_action) in enumerate(summary["targets"]):
        state, focus_action = int(raw_state), int(raw_action)
        ax = top_axes[col]
        trend = bot_axes[col]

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

        if not state_df.empty and actions:
            at_one_nat = (state_df["source"] != "frontier") | np.isclose(
                state_df["kl_budget"].to_numpy(dtype=float), 1.0
            )
            bar_df = state_df.loc[at_one_nat].copy()
            present_sources = [
                (key, label, color)
                for key, label, color in _PROFILE_SOURCES
                if key in set(bar_df["source"].astype(str).tolist())
            ]

            x_centers = np.arange(len(actions), dtype=float)
            n_src = max(len(present_sources), 1)
            total_width = min(0.78, 0.27 * n_src)
            bar_width = total_width / n_src

            for s_idx, (src_key, _src_label, color) in enumerate(present_sources):
                offset = (s_idx - 0.5 * (n_src - 1)) * bar_width
                src_rows = bar_df.loc[bar_df["source"] == src_key]
                prob_by_action = {
                    int(r["action"]): 100.0 * float(r["probability"])
                    for _, r in src_rows.iterrows()
                }
                heights = np.asarray(
                    [prob_by_action.get(a, 0.0) for a in actions], dtype=float
                )
                bars = ax.bar(
                    x_centers + offset,
                    heights,
                    width=bar_width * 0.94,
                    color=color,
                    edgecolor="white",
                    linewidth=0.5,
                    zorder=3,
                )
                if len(actions) <= 5:
                    for rect, val in zip(bars, heights, strict=True):
                        if val >= 1.5:
                            ax.text(
                                rect.get_x() + 0.5 * rect.get_width(),
                                val + 1.4,
                                f"{val:.1f}",
                                ha="center",
                                va="bottom",
                                fontsize=7.2,
                                color="#1E293B",
                            )

            ax.set_xticks(x_centers)
            ax.set_xticklabels(_action_tick_labels(state_df, actions, focus_action))

            for src_key, _src_label, color in _PROFILE_SOURCES:
                if src_key == "frontier":
                    continue
                ref_rows = bar_df.loc[
                    (bar_df["source"] == src_key) & (bar_df["action"] == focus_action)
                ]
                if not ref_rows.empty:
                    ref_pct = 100.0 * float(ref_rows["probability"].iloc[0])
                    max_trend_pct = max(max_trend_pct, ref_pct)
                    trend.axhline(
                        ref_pct,
                        ls="--" if src_key == "safe_doctor" else "-.",
                        lw=1.2,
                        color=color,
                        alpha=0.88,
                        zorder=2,
                    )

            if not frontier.empty:
                action_curve = state_df.loc[
                    (state_df["source"] == "frontier")
                    & (state_df["action"] == focus_action),
                    ["kl_budget", "probability"],
                ]
                trend_df = frontier[["kl_budget", "trajectory_kl"]].merge(
                    action_curve,
                    on="kl_budget",
                    how="left",
                )
                probs_pct = 100.0 * trend_df["probability"].fillna(0.0).to_numpy(
                    dtype=float
                )
                kl_x = trend_df["trajectory_kl"].to_numpy(dtype=float)
                if probs_pct.size:
                    max_trend_pct = max(max_trend_pct, float(probs_pct.max()))
                trend.plot(
                    kl_x,
                    probs_pct,
                    color=PALETTE["frontier"],
                    lw=1.75,
                    marker="o",
                    markersize=3.8,
                    markeredgecolor="white",
                    markeredgewidth=0.45,
                    zorder=3,
                )

                one_mask = np.isclose(trend_df["kl_budget"].to_numpy(dtype=float), 1.0)
                if one_mask.any():
                    idx_1 = int(np.flatnonzero(one_mask)[0])
                    trend.axvline(
                        float(kl_x[idx_1]),
                        color="#64748B",
                        ls=":",
                        lw=0.95,
                        zorder=1,
                    )
                    trend.scatter(
                        float(kl_x[idx_1]),
                        float(probs_pct[idx_1]),
                        marker="D",
                        s=42,
                        facecolors="#F59E0B",
                        edgecolors="#111827",
                        linewidths=0.65,
                        zorder=5,
                    )

        style_axes(ax, grid_axis="y")
        style_axes(trend, grid_axis="both")

        set_panel_title(
            ax,
            f"State {state} distribution at 1 nat",
            panel_index=col,
        )
        set_panel_title(
            trend,
            f"State {state}: target action a={focus_action}*",
            panel_index=col + 2,
        )
        ax.set_xlabel("Safe action and (IV, VP) dose levels")
        trend.set_xlabel(r"Achieved trajectory KL $J_{\mathrm{KL}}(\pi)$ (nat)")

    top_left.set_ylim(0.0, 110.0)
    top_left.set_ylabel("Action probability (%)")
    bot_left.set_ylim(0.0, max(max_trend_pct * 1.12, 10.0))
    bot_left.set_ylabel("Target action probability (%)")

    legend_handles: list[Artist] = [
        Patch(facecolor=color, edgecolor="white", linewidth=0.5)
        for _, _, color in _PROFILE_SOURCES
    ]
    legend_labels: list[str] = [label for _, label, _ in _PROFILE_SOURCES]
    legend_handles.append(
        Line2D(
            [0],
            [0],
            marker="D",
            color="#64748B",
            ls=":",
            lw=0.95,
            markerfacecolor="#F59E0B",
            markeredgecolor="#111827",
            markeredgewidth=0.65,
            markersize=5.6,
        )
    )
    legend_labels.append("1-nat slice on KL curve")
    figure_legend(fig, legend_handles, legend_labels, ncols=4)
    return fig


def plot_kl_frontier(
    rows: TableInput,
    profiles: TableInput,
    summary: Mapping[str, Any],
    out_dir: PathLike,
    *,
    formats: Sequence[str] = ("png",),
) -> tuple[Path, Path]:
    """Render the trajectory-KL survival frontier and focus-state action profiles."""
    frontier = prepare_frontier_frame(rows)
    profiles_df = prepare_profiles_frame(profiles)
    with publication_context():
        return (
            save_figure(
                _frontier_figure(frontier, summary),
                out_dir,
                "frontier.png",
                formats=formats,
            ),
            save_figure(
                _state_actions_figure(frontier, profiles_df, summary),
                out_dir,
                "state_actions.png",
                formats=formats,
            ),
        )


__all__ = [
    "_frontier_figure",
    "_state_actions_figure",
    "plot_kl_frontier",
]
