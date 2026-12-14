"""Achieved trajectory KL, model survival and target-state action probabilities."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .theme import save, style

_SOURCES = {
    "safe_doctor": "Safe clinician",
    "frontier": "EXP",
    "clinical_lp": "Clinical LP",
}
_COLORS = {"Safe clinician": "#D55E00", "EXP": "#0072B2", "Clinical LP": "#475569"}
_KL = "Achieved trajectory KL (nat per episode)"


@style
def plot_kl_frontier(
    rows: pd.DataFrame, profiles: pd.DataFrame, summary: dict, out: Path
) -> None:
    if rows.kl_budget.duplicated().any():
        raise ValueError("Duplicate KL budget")
    optimal = rows.loc[rows.status == "optimal"].sort_values("kl_budget")
    # Beyond saturation several budgets give the same policy.
    delta = optimal[["trajectory_kl", "reward"]].diff().abs()
    plateau = (delta.trajectory_kl <= 1e-7) & (delta.reward <= 1e-9)
    curve = optimal.loc[~plateau]

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    if not curve.empty:
        ax.plot(
            curve.trajectory_kl,
            100 * curve.reward,
            "o-",
            color=_COLORS["EXP"],
            label="EXP frontier",
        )
    if knee := summary["knee_refined"]:
        ends = curve.iloc[[0, -1]]
        ax.plot(
            ends.trajectory_kl,
            100 * ends.reward,
            ":",
            color="0.5",
            label="Endpoint chord",
        )
        ax.axvline(
            knee["trajectory_kl"],
            ls="--",
            color="purple",
            label=f"Knee ({knee['kl_budget']:g} nat)",
        )
    one = optimal.loc[optimal.kl_budget == 1]
    if not one.empty:
        ax.scatter(
            one.trajectory_kl,
            100 * one.reward,
            color="orange",
            marker="D",
            label="1-nat EXP",
            zorder=4,
        )
    for source, marker in (("safe_doctor", "X"), ("clinical_lp", "s")):
        point = summary[source]
        label = _SOURCES[source]
        if point["trajectory_kl"] is not None and np.isfinite(point["trajectory_kl"]):
            ax.scatter(
                point["trajectory_kl"],
                100 * point["reward"],
                marker=marker,
                color=_COLORS[label],
                label=label,
                s=65,
                zorder=3,
            )
    for key, label, marker in (
        ("min_feasible_kl", "Minimum feasible", "^"),
        ("saturation_kl", "Saturation", "o"),
    ):
        point = summary[key]
        if point["status"] == "optimal":
            kl = point["trajectory_kl"]
            ax.scatter(
                kl,
                100 * point["reward"],
                facecolors="none",
                marker=marker,
                edgecolors="black",
                s=160,
                label=f"{label} ({kl:.4f} nat)",
                zorder=5,
            )
    ax.set(xlabel=_KL, ylabel="Model survival (%)")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, out / "frontier.png")

    _state_actions(curve, profiles, summary["targets"], out)


def _state_actions(
    curve: pd.DataFrame, profiles: pd.DataFrame, targets, out: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharey="row", layout="constrained")
    data = profiles.assign(
        policy=profiles.source.replace(_SOURCES), pct=100 * profiles.probability
    )
    at_one = data.loc[(data.source != "frontier") | (data.kl_budget == 1)].sort_values(
        "action"
    )
    if at_one.duplicated(["state", "action", "source"]).any():
        raise ValueError("Duplicate action probability at 1 nat")
    for (state, action), (bar, trend) in zip(targets, axes.T, strict=True):
        part = data.loc[data.state == state]
        bars = at_one.loc[at_one.state == state]
        ticks = [
            f"{a}\n({iv}, {vp})"
            for a, iv, vp in bars[["action", "iv", "vp"]].itertuples(index=False)
        ]
        sns.barplot(
            data=bars,
            x=ticks,
            y="pct",
            hue="policy",
            palette=_COLORS,
            hue_order=[label for label in _COLORS if label in bars.policy.values],
            errorbar=None,
            saturation=1,
            legend=bar is axes[0, 0],
            ax=bar,
        )
        bar.set(
            title=f"State {state} at 1 nat"
            if "EXP" in bars.policy.values
            else f"State {state} (no 1-nat solution)",
            xlabel="Action (IV, VP)",
            ylabel="Probability (%)",
        )
        focus = part.loc[part.action == action]
        for point in focus.loc[focus.source != "frontier"].itertuples():
            trend.axhline(point.pct, ls="--", color=_COLORS[point.policy])
        exp = focus.loc[focus.source == "frontier", ["kl_budget", "pct"]]
        path = curve.merge(exp, on="kl_budget", how="left", validate="1:1")
        trend.plot(path.trajectory_kl, path.pct.fillna(0), "o-", color=_COLORS["EXP"])
        one = path.loc[path.kl_budget == 1]
        if not one.empty:
            trend.axvline(
                one.trajectory_kl.iloc[0],
                color="0.4",
                ls=":",
                label="1 nat" if trend is axes[1, 0] else None,
            )
        trend.set(
            title=f"State {state}, action {action}",
            xlabel=_KL,
            ylabel="Probability (%)",
        )
    axes[1, 0].set_ylim(bottom=0)
    axes[0, 0].get_legend().remove()
    fig.legend(loc="outside lower center", ncols=4)
    save(fig, out / "state_actions.png")
