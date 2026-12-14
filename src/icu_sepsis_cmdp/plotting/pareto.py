"""Two-budget LP survival at the sampled budget pairs."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .theme import save, style


@style
def plot_pareto(rows: pd.DataFrame, baselines: pd.DataFrame, out: Path) -> None:
    optimal = rows.status == "optimal"
    survival = 100 * rows.reward.where(optimal)
    table = rows.assign(survival=survival).pivot(
        index="d2", columns="d1", values="survival"
    )
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    if optimal.any():
        points = ax.scatter(rows.d1, rows.d2, c=survival, cmap="viridis", s=65)
        fig.colorbar(points, ax=ax, label="Optimal model survival (%)")
        if min(table.shape) >= 2:
            ax.contour(
                table.columns,
                table.index,
                table,
                levels=8,
                corner_mask=False,
                cmap=points.cmap,
                norm=points.norm,
            )
    if (~optimal).any():
        failed = rows.loc[~optimal]
        sns.scatterplot(data=failed, x="d1", y="d2", hue="status", marker="x", ax=ax)
    primary = rows.loc[optimal & (rows.factor1 == 0.9) & (rows.factor2 == 0.9)]
    if not primary.empty:
        ax.scatter(
            primary.d1,
            primary.d2,
            marker="*",
            s=230,
            color="orange",
            edgecolor="black",
            label=f"90% LP ({primary.reward.iloc[0]:.2%})",
            zorder=4,
        )
    labels = baselines.name.replace(
        {
            "Raw expert": "Raw clinician",
            "Safe expert": "Safe clinician",
            "Reward optimum": "Unconstrained optimum",
        }
    )
    sns.scatterplot(
        data=baselines,
        x="cost1",
        y="cost2",
        style=labels + " (" + baselines.reward.map("{:.2%}".format) + ")",
        s=100,
        color="black",
        ax=ax,
    )
    ax.use_sticky_edges = False
    ax.margins(0.05)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=2)
    ax.set(
        xlabel="High-SOFA budget or cost (steps)",
        ylabel="Weighted dose budget or cost (steps)",
    )
    save(fig, out / "pareto.png")
