"""Local spectral radius under one-factor perturbations."""

from pathlib import Path

import pandas as pd
import seaborn as sns

from .theme import save, style


@style
def plot_spectrum(table: pd.DataFrame, out: Path) -> None:
    # For annealing compare only the final frozen-temperature slice.
    annealed = table.family == "annealed"
    data = table.loc[
        ~annealed | (table.frozen_step == table.loc[annealed, "frozen_step"].max())
    ]
    sweeps = data.loc[data.sweep != "baseline"]
    baseline = data.loc[data.sweep == "baseline"].drop(columns="sweep")
    centers = (
        sweeps[["family", "sweep"]]
        .drop_duplicates()
        .merge(baseline, on="family", validate="m:1")
    )
    points = pd.concat([sweeps, centers], ignore_index=True)
    if points.duplicated(["family", "sweep", "factor"]).any():
        raise ValueError("Duplicate spectral radius for a sweep factor")
    points["parameter"] = points.sweep.replace(
        {
            "eta": r"Policy step $\eta_\pi$",
            "dual_step": r"Clinical step $\eta_\lambda$",
            "kl_step": r"KL step $\eta_\tau$",
            "tau": r"Temperature $\tau_0$",
        }
    )
    points["family"] = points.family.replace(
        {
            "lp": "Unregularized LP",
            "entropy": "Fixed entropy",
            "annealed": "Annealed entropy (final step)",
            "exact_kl": "Fixed KL, exact inner solve",
            "fixed_kl": "Fixed KL, one mirror step",
            "exp": "Learned KL, one mirror step",
        }
    )
    palette = dict(zip(points.parameter.unique(), sns.color_palette("colorblind")))
    grid = sns.relplot(
        data=points,
        x="factor",
        y="spectral_radius",
        hue="parameter",
        palette=palette,
        style="parameter",
        markers=True,
        col="family",
        col_wrap=3,
        kind="line",
        estimator=None,
        errorbar=None,
        height=3,
        aspect=1.25,
        facet_kws={"sharey": False},
    )
    grid.set_titles("{col_name}")
    grid.set_axis_labels(
        "Factor relative to baseline", r"Local spectral radius $\rho(J)$"
    )
    grid.refline(y=1, color="0.5")
    for family, ax in grid.axes_dict.items():
        panel = points.loc[points.family == family]
        branches = panel.loc[panel.projection == "directional"]
        ax.vlines(
            branches.factor,
            branches.branch_radius_min,
            branches.branch_radius_max,
            colors=branches.parameter.map(palette).tolist(),
        )
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.5, 1, 2], ["0.5×", "1×", "2×"])
        if branches.empty and (panel.spectral_radius - 1).abs().max() < 1e-10:
            ax.set_ylim(0.999, 1.001)
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    save(grid.figure, out / "spectrum.png")
