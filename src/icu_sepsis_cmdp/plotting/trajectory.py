"""Last-iterate LP versus EXP comparisons and the five-solver race."""

from pathlib import Path

import pandas as pd
import seaborn as sns

from ..solvers import FEASIBILITY_TOL
from .theme import save, style
from .traces import COLORS, ordered_trace, plot_deviations, signed_scale, trace_grid


@style
def plot_exp_benchmark(rows: pd.DataFrame, references: dict, out: Path) -> None:
    last = ordered_trace(rows.loc[rows.variant == "last"])
    # A zero or infeasible KL budget can leave EXP without any checkpoints.
    groups = [
        p
        if p in last.problem.values
        else f"{p} ({references[p]['status']}, no iterates)"
        for p in ("LP", "EXP")
    ]
    last["group"] = pd.Categorical(last.problem, categories=groups)
    plot_deviations(last, out)

    gap = trace_grid(last, {"duality_gap": r"Signed gap $g(\lambda_+) - J_R$"})
    for (_, problem), ax in gap.axes_dict.items():
        feasible = last.loc[last.feasible & (last.problem == problem)]
        if not feasible.empty:
            sns.scatterplot(
                data=feasible,
                x="updates",
                y="duality_gap",
                hue="method",
                palette=COLORS,
                s=20,
                legend=False,
                ax=ax,
                zorder=3,
            )

    gap.set_ylabels("")
    signed_scale(gap)
    gap.figure.suptitle(
        f"Dots mark budget-feasible checkpoints (tolerance {FEASIBILITY_TOL:g})", y=1.03
    )
    save(gap.figure, out / "duality_gap.png")

    if "tau" not in last:
        last["tau"] = float("nan")
    prices = trace_grid(
        last,
        {
            "lambda1": "High-SOFA price (/step)",
            "lambda2": "Dose price (/step)",
            "tau": "KL temperature (/nat)",
        },
    )
    for problem, axes in zip(("LP", "EXP"), prices.axes.T, strict=True):
        ref = references[problem]
        if ref["prices"] is not None:
            for ax, price in zip(axes, ref["prices"]):
                ax.axhline(price, ls=":", color="black")
    prices.tight_layout()
    prices.figure.suptitle("Dotted lines mark reference prices", y=1.03)
    save(prices.figure, out / "multipliers.png")


@style
def plot_exp_race(summary: pd.DataFrame, out: Path) -> None:
    if summary.duplicated(["method", "radius"]).any():
        raise ValueError("Duplicate solver at the same radius")
    data = summary.assign(
        final_error=summary[["duality_gap", "max_excess"]]
        .abs()
        .max(axis=1)
        .clip(lower=1e-16)
    ).melt(
        id_vars=["method", "radius"],
        value_vars=["first_core_s", "final_error"],
        var_name="metric",
    )
    # Missing times mean no checkpoint passed. Do not interpolate between radii.
    grid = sns.relplot(
        data=data,
        x="radius",
        y="value",
        col="metric",
        hue="method",
        style="method",
        palette=COLORS,
        height=3.8,
        aspect=1.3,
        facet_kws={"sharey": False},
    )
    grid.set(xscale="log", yscale="log", xlabel="Trajectory KL radius (nat)")
    radii = sorted(summary.radius.unique())
    grid.axes[0, 0].set_xticks(radii, [f"{r:g}" for r in radii])
    timing, accuracy = grid.axes[0]
    timing.set(title="First accepted checkpoint", ylabel="Core time (s)")
    accuracy.set(title="Last policy", ylabel="Maximum of budget excess and |gap|")
    accuracy.axhline(FEASIBILITY_TOL, color="0.4", ls="--")
    grid.tight_layout()
    save(grid.figure, out / "exp_race.png")
