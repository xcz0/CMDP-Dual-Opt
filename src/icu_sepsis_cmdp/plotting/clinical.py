"""Two-budget LP benchmark and matched-evaluation multiplier paths."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .theme import save, style
from .traces import method_palette, ordered_trace, plot_deviations


def _phase(rows: pd.DataFrame, ref: dict, out: Path) -> None:
    last = rows.loc[rows.variant == "last"]
    by_method = last.groupby("method", sort=False)
    tail = last.loc[
        by_method.cumcount(ascending=False)
        < 0.1 * by_method.iteration.transform("size")
    ]
    # Center the final window on the reference so distant endpoints stay visible.
    tail = tail.assign(
        lambda1=tail.lambda1 - ref["lambda1"], lambda2=tail.lambda2 - ref["lambda2"]
    )
    paths = pd.concat(
        [
            last.assign(window="All checkpoints"),
            tail.assign(window="Final 10% relative to LP prices"),
        ]
    )
    palette = method_palette(last)
    grid = sns.relplot(
        data=paths,
        palette=palette,
        x="lambda1",
        y="lambda2",
        col="window",
        hue="method",
        style="method",
        kind="line",
        estimator=None,
        errorbar=None,
        sort=False,
        height=4,
        aspect=1.2,
        facet_kws={"sharex": False, "sharey": False},
    )
    grid.set_titles("{col_name}")
    grid.set_axis_labels("High-SOFA price (/step)", "Dose price (/step)")
    for window, ax in grid.axes_dict.items():
        sns.scatterplot(
            data=paths.loc[paths.window == window].groupby("method").tail(1),
            x="lambda1",
            y="lambda2",
            hue="method",
            hue_order=last.method.unique(),
            palette=palette,
            legend=False,
            ax=ax,
            zorder=3,
        )
    full, detail = grid.axes[0]
    full.set_xscale("symlog", linthresh=0.01)
    full.set_yscale("symlog", linthresh=0.01)
    full.margins(0.05)
    full.scatter(ref["lambda1"], ref["lambda2"], marker="*", s=160, c="black", zorder=4)
    detail.scatter(0, 0, marker="*", s=160, c="black", zorder=4)
    detail.set(
        xlabel="High-SOFA price difference (/step)",
        ylabel="Dose price difference (/step)",
    )
    detail.set_xscale("symlog", linthresh=0.001)
    detail.set_yscale("symlog", linthresh=0.001)
    grid.tight_layout()
    grid.figure.suptitle(
        "Multiplier paths   ·   Dots mark endpoints, star marks LP optimum", y=1.03
    )
    save(grid.figure, out / "dual_phase.png")


@style
def plot_benchmark(
    rows: pd.DataFrame, ref: dict, out: Path, *, phase_only: bool = False
) -> None:
    frame = ordered_trace(rows)
    _phase(frame, ref, out)
    if phase_only:
        return
    frame["group"] = np.where(
        frame.method.str.startswith("ADMM"), "ADMM", "Policy space"
    )
    frame["error"] = (frame.reward - ref["reward"]).abs().clip(lower=1e-15)
    data = frame.melt(
        id_vars=["group", "method", "variant", "error"],
        value_vars=["updates", "core_s"],
        var_name="axis",
    )
    grid = sns.relplot(
        data=data,
        palette=method_palette(frame),
        x="value",
        y="error",
        hue="method",
        style="variant",
        row="group",
        col="axis",
        kind="line",
        estimator=None,
        errorbar=None,
        sort=False,
        height=3.3,
        aspect=1.45,
        facet_kws={"sharex": False, "sharey": "row"},
    )
    grid.set_titles("{row_name}")
    grid.set(yscale="log")
    grid.set_ylabels(r"Absolute survival gap $|J_R - J_R^\star|$")
    for updates, time in grid.axes:
        updates.set_xscale("symlog", linthresh=10)
        updates.set_xlim(left=0)
        time.set_xlim(left=0)
    grid.axes[-1, 0].set_xlabel("Updates")
    grid.axes[-1, 1].set_xlabel("Core time (s)")
    grid.tight_layout()
    save(grid.figure, out / "convergence.png")
    plot_deviations(frame, out)

    _gaps(frame, out)


def _gaps(frame: pd.DataFrame, out: Path) -> None:
    # Isolated feasible checkpoints must not be connected across infeasible ones.
    feasible = frame.loc[frame.feasible & (frame.duality_gap >= 0)]
    fig, (gap, dual) = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    order = frame.method.unique()
    palette = method_palette(frame)
    sns.scatterplot(
        data=feasible,
        x="updates",
        y="duality_gap",
        hue="method",
        hue_order=order,
        palette=palette,
        style="variant",
        style_order=frame.variant.unique(),
        s=22,
        ax=gap,
    )
    sns.lineplot(
        data=frame.loc[frame.variant == "last"],
        x="updates",
        y="dual_suboptimality",
        hue="method",
        hue_order=order,
        palette=palette,
        estimator=None,
        errorbar=None,
        sort=False,
        legend=feasible.empty,
        ax=dual,
    )
    if feasible.empty:
        gap.set_title("No feasible checkpoint with nonnegative gap")
    (dual if feasible.empty else gap).get_legend().remove()

    fig.legend(loc="outside right center")
    gap.set_ylabel(r"Feasible gap $g(\lambda_+) - J_R$")
    dual.set_ylabel(r"Dual suboptimality $g(\lambda_+) - J_R^\star$")
    for ax in (gap, dual):
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlim(left=0)
        ax.set_yscale("symlog", linthresh=1e-15)
        ax.margins(y=0.08)
        ax.set_xlabel("Updates")
    save(fig, out / "duality_gap.png")
