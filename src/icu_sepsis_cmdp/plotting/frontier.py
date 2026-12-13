"""Render trajectory-KL survival frontier and critical-state action allocation figures."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .._types import PathLike
from .data import assert_unique_keys, format_action_tick, prepare_frontier_frame
from .theme import (
    PALETTE,
    figure_legend,
    publication_context,
    save_figure,
    set_panel_title,
)

_PROFILE_SOURCES: tuple[tuple[str, str, str], ...] = (
    ("safe_doctor", r"Safe clinician ($\pi_0$)", PALETTE["doctor"]),
    ("frontier", "1-nat EXP policy", PALETTE["frontier"]),
    ("clinical_lp", "Clinical LP", PALETTE["charcoal"]),
)
_SOURCE_LABELS = {k: lbl for k, lbl, _ in _PROFILE_SOURCES}
_SOURCE_PALETTE = {lbl: color for _, lbl, color in _PROFILE_SOURCES}


def _plot_frontier_points(
    ax: Axes,
    df: pd.DataFrame,
    doc: Mapping[str, Any],
    *,
    lw: float,
    ms: float,
    doc_size: float,
    one_nat_size: float,
    include_one_nat: bool = True,
    with_labels: bool = False,
) -> None:
    """Plot the frontier curve, safe clinician point, and optional 1-nat benchmark."""
    if not df.empty:
        sns.lineplot(
            data=df,
            x="trajectory_kl",
            y="survival_pct",
            color=PALETTE["frontier"],
            lw=lw,
            marker="o",
            markersize=ms,
            markeredgecolor="white",
            markeredgewidth=0.45,
            estimator=None,
            sort=False,
            legend=False,
            zorder=3,
            label="Feasible EXP frontier" if with_labels else None,
            ax=ax,
        )
    ax.scatter(
        float(doc["trajectory_kl"]),
        100.0 * float(doc["reward"]),
        marker="X",
        s=doc_size,
        color=PALETTE["doctor"],
        edgecolors="#111827",
        linewidths=0.65,
        zorder=6,
        label=r"Safe clinician ($\pi_0$)" if with_labels else None,
    )
    if include_one_nat and not df.empty:
        one_nat = df.loc[np.isclose(df["kl_budget"].to_numpy(float), 1.0)]
        if not one_nat.empty:
            r1 = one_nat.iloc[0]
            ax.scatter(
                float(r1["trajectory_kl"]),
                float(r1["survival_pct"]),
                marker="D",
                s=one_nat_size,
                facecolors="#F59E0B",
                edgecolors="#111827",
                linewidths=0.7,
                zorder=6,
                label="1-nat EXP benchmark" if with_labels else None,
            )


def _render_low_kl_inset(
    ax: Axes, frontier: pd.DataFrame, summary: Mapping[str, Any]
) -> None:
    """Embed a low-KL zoom inset (0 to 1.1 nat) when dense small-radius points exist."""
    if frontier.empty:
        return
    low_df = frontier.loc[frontier["trajectory_kl"] <= 1.15]
    if float(frontier["trajectory_kl"].to_numpy(float).max()) < 6.0 or len(low_df) < 4:
        return

    inset = ax.inset_axes((0.54, 0.09, 0.42, 0.38))
    inset.set_facecolor("#F8FAFC")
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#94A3B8")
        spine.set_linewidth(0.65)

    min_info = summary["min_feasible_kl"]
    exact_min_kl = (
        float(min_info["trajectory_kl"]) if min_info["status"] == "optimal" else None
    )
    exact_min_surv = (
        100.0 * float(min_info["reward"]) if min_info["status"] == "optimal" else None
    )

    shade_limit = (
        exact_min_kl
        if exact_min_kl is not None
        else float(frontier["trajectory_kl"].iloc[0])
    )
    if shade_limit > 0.0:
        inset.axvspan(0.0, shade_limit, color=PALETTE["vermilion"], alpha=0.10, lw=0)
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

    doc = summary["safe_doctor"]
    _plot_frontier_points(
        inset, low_df, doc, lw=1.55, ms=4.0, doc_size=52, one_nat_size=46
    )
    low_surv = low_df["survival_pct"].to_numpy(float)
    y_min = min(
        float(low_surv.min()),
        100.0 * float(doc["reward"]),
        exact_min_surv if exact_min_surv is not None else np.inf,
    )
    y_max = float(low_surv.max())
    pad = max((y_max - y_min) * 0.14, 0.25)
    inset.set(xlim=(-0.04, 1.12), ylim=(y_min - pad, y_max + pad), xlabel="", ylabel="")
    inset.grid(True, alpha=0.20, lw=0.45)
    inset.tick_params(labelsize=7.6)
    inset.set_title("Low-KL regime (0–1.1 nat)", fontsize=8.3, pad=3.5)


def _frontier_figure(frontier: pd.DataFrame, summary: Mapping[str, Any]) -> Figure:
    fig, ax = plt.subplots(figsize=(8.0, 4.8), layout="constrained")
    if len(frontier) >= 3:
        ax.plot(
            [frontier["trajectory_kl"].iloc[0], frontier["trajectory_kl"].iloc[-1]],
            [frontier["survival_pct"].iloc[0], frontier["survival_pct"].iloc[-1]],
            color="#94A3B8",
            ls=":",
            lw=1.05,
            zorder=1,
            label="Endpoint chord",
        )

    candidate = summary["knee_refined"]
    knee_budget = float(candidate["kl_budget"]) if candidate is not None else np.nan
    _plot_frontier_points(
        ax,
        frontier,
        summary["safe_doctor"],
        lw=1.85,
        ms=4.6,
        doc_size=76,
        one_nat_size=58,
        include_one_nat=not np.isclose(knee_budget, 1.0),
        with_labels=True,
    )

    if candidate is not None:
        ax.axvline(
            float(candidate["trajectory_kl"]),
            ls="--",
            lw=1.15,
            color=PALETTE["violet"],
            alpha=0.85,
            zorder=2,
            label=f"Chord-distance knee ({knee_budget:g} nat)",
        )
        if not frontier.empty:
            knee_rows = frontier.loc[
                np.isclose(frontier["kl_budget"].to_numpy(float), knee_budget)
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

    lp_ref = summary["clinical_lp"]
    lp_kl = (
        float(lp_ref["trajectory_kl"]) if lp_ref["trajectory_kl"] is not None else None
    )
    if lp_kl is not None:
        lp_surv = 100.0 * float(lp_ref["reward"])
        ax.axhline(
            lp_surv, color=PALETTE["charcoal"], ls=":", lw=0.85, alpha=0.45, zorder=1
        )
        ax.scatter(
            lp_kl,
            lp_surv,
            marker="s",
            s=66,
            color=PALETTE["charcoal"],
            edgecolors="white",
            linewidths=0.6,
            zorder=6,
            label="Clinical LP",
        )

    sat_ref = summary["saturation_kl"]
    if sat_ref["status"] == "optimal":
        sat_kl = float(sat_ref["trajectory_kl"])
        if lp_kl is None or abs(sat_kl - lp_kl) > 1e-4:
            ax.scatter(
                sat_kl,
                100.0 * float(sat_ref["reward"]),
                marker="*",
                s=105,
                color=PALETTE["teal"],
                edgecolors="#111827",
                linewidths=0.6,
                zorder=6,
                label="Minimum saturation KL",
            )

    _render_low_kl_inset(ax, frontier, summary)
    ax.set(
        xlabel=r"Achieved trajectory KL $J_{\mathrm{KL}}(\pi)$ (nat per episode)",
        ylabel="Model survival (%)",
    )
    handles, labels = ax.get_legend_handles_labels()
    if (leg := ax.get_legend()) is not None:
        leg.remove()
    figure_legend(fig, handles, labels, ncols=3)
    return fig


def _state_actions_figure(
    frontier: pd.DataFrame, profiles: pd.DataFrame, summary: Mapping[str, Any]
) -> Figure:
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(9.8, 6.4),
        layout="constrained",
        gridspec_kw={"height_ratios": (1.08, 1.0)},
        sharey="row",
    )
    max_trend_pct = 0.0

    for col, (raw_state, raw_action) in enumerate(summary["targets"]):
        state, focus_action = int(raw_state), int(raw_action)
        ax, trend = axes[0, col], axes[1, col]
        state_df = profiles.loc[profiles["state"] == state]
        actions = sorted(int(a) for a in state_df["action"].unique())

        if actions:
            at_one = (state_df["source"] != "frontier") | np.isclose(
                state_df["kl_budget"].to_numpy(float), 1.0
            )
            bar_df = state_df.loc[at_one].copy()
            assert_unique_keys(
                bar_df, ("source", "action"), f"state {state} 1-nat profile"
            )
            levels = state_df.drop_duplicates("action").set_index("action")
            tick_map = {
                a: format_action_tick(
                    a,
                    iv=int(levels.at[a, "iv"]),
                    vp=int(levels.at[a, "vp"]),
                    is_focus=(a == focus_action),
                )
                for a in actions
            }
            bar_df["action_tick"] = bar_df["action"].replace(tick_map)
            bar_df["source_label"] = bar_df["source"].replace(_SOURCE_LABELS)
            bar_df["prob_pct"] = 100.0 * bar_df["probability"]
            present_labels = [
                lbl
                for k, lbl, _ in _PROFILE_SOURCES
                if k in set(bar_df["source"].astype(str))
            ]

            sns.barplot(
                data=bar_df,
                x="action_tick",
                y="prob_pct",
                hue="source_label",
                order=[tick_map[a] for a in actions],
                hue_order=present_labels,
                palette=_SOURCE_PALETTE,
                errorbar=None,
                edgecolor="white",
                linewidth=0.5,
                legend=(col == 0),
                zorder=3,
                ax=ax,
            )
            if len(actions) <= 5:
                for container in ax.containers:
                    vals = getattr(container, "datavalues", ())
                    ax.bar_label(
                        container,  # type: ignore[arg-type]
                        labels=[f"{v:.1f}" if v >= 1.5 else "" for v in vals],
                        padding=2,
                        fontsize=7.2,
                        color="#1E293B",
                    )

            for src_key, _lbl, color in _PROFILE_SOURCES:
                if src_key == "frontier":
                    continue
                ref_rows = bar_df.loc[
                    (bar_df["source"] == src_key) & (bar_df["action"] == focus_action)
                ]
                if not ref_rows.empty:
                    ref_pct = float(ref_rows["prob_pct"].iloc[0])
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
                curve = state_df.loc[
                    (state_df["source"] == "frontier")
                    & (state_df["action"] == focus_action),
                    ["kl_budget", "probability"],
                ]
                assert_unique_keys(
                    curve, ("kl_budget",), f"state {state} frontier curve"
                )
                trend_df = frontier[["kl_budget", "trajectory_kl"]].merge(
                    curve, on="kl_budget", how="left"
                )
                trend_df["prob_pct"] = 100.0 * trend_df["probability"].fillna(0.0)
                if not trend_df.empty:
                    max_trend_pct = max(
                        max_trend_pct, float(trend_df["prob_pct"].to_numpy(float).max())
                    )
                sns.lineplot(
                    data=trend_df,
                    x="trajectory_kl",
                    y="prob_pct",
                    color=PALETTE["frontier"],
                    lw=1.75,
                    marker="o",
                    markersize=4.0,
                    markeredgecolor="white",
                    markeredgewidth=0.45,
                    estimator=None,
                    sort=False,
                    zorder=3,
                    ax=trend,
                )
                one_rows = trend_df.loc[
                    np.isclose(trend_df["kl_budget"].to_numpy(float), 1.0)
                ]
                if not one_rows.empty:
                    r1 = one_rows.iloc[0]
                    trend.axvline(
                        float(r1["trajectory_kl"]),
                        color="#64748B",
                        ls=":",
                        lw=0.95,
                        zorder=1,
                    )
                    trend.scatter(
                        float(r1["trajectory_kl"]),
                        float(r1["prob_pct"]),
                        marker="D",
                        s=42,
                        facecolors="#F59E0B",
                        edgecolors="#111827",
                        linewidths=0.65,
                        zorder=5,
                    )

        ax.grid(False, axis="x")
        set_panel_title(ax, f"State {state} distribution at 1 nat", panel_index=col)
        set_panel_title(
            trend,
            f"State {state}: target action a={focus_action}*",
            panel_index=col + 2,
        )
        ax.set(
            xlabel="Safe action and (IV, VP) dose levels",
            ylabel="Action probability (%)" if col == 0 else "",
        )
        trend.set(
            xlabel=r"Achieved trajectory KL $J_{\mathrm{KL}}(\pi)$ (nat)",
            ylabel="Target action probability (%)" if col == 0 else "",
        )

    axes[0, 0].set_ylim(0.0, 110.0)
    axes[1, 0].set_ylim(0.0, max(max_trend_pct * 1.12, 10.0))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if (leg := axes[0, 0].get_legend()) is not None:
        leg.remove()
    handles.append(
        Line2D(
            [0],
            [0],
            marker="D",
            color="#64748B",
            ls=":",
            lw=0.95,
            mfc="#F59E0B",
            mec="#111827",
            mew=0.65,
            ms=5.6,
        )
    )
    labels.append("1-nat slice on KL curve")
    figure_legend(fig, handles, labels, ncols=4)
    return fig


def plot_kl_frontier(
    rows: pd.DataFrame,
    profiles: pd.DataFrame,
    summary: Mapping[str, Any],
    out_dir: PathLike,
    *,
    formats: Sequence[str] = ("png",),
) -> tuple[Path, Path]:
    """Render the trajectory-KL survival frontier and focus-state action profiles."""
    frontier = prepare_frontier_frame(rows)
    with publication_context():
        return (
            save_figure(
                _frontier_figure(frontier, summary),
                out_dir,
                "frontier.png",
                formats=formats,
            ),
            save_figure(
                _state_actions_figure(frontier, profiles, summary),
                out_dir,
                "state_actions.png",
                formats=formats,
            ),
        )


__all__ = ["plot_kl_frontier"]
