"""Local spectral radius across one-factor perturbations of each equilibrium."""

from pathlib import Path

import pandas as pd
import seaborn as sns
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from .data import assert_unique_keys
from .theme import PALETTE, finalize_grid_legend, publication_context, save_figure

_PANELS: dict[str, str] = {
    "lp": "Unregularized LP",
    "entropy": "Fixed entropy",
    "annealed": "Annealed entropy (final frozen step)",
    "exact_kl": "Fixed KL, exact inner solve",
    "fixed_kl": "Fixed KL, one mirror step",
    "exp": "Learned KL price, one mirror step",
}

_SWEEPS: tuple[tuple[str, str, str, str, tuple[float, ...]], ...] = (
    ("eta", r"Policy step $\eta_\pi$", PALETTE["blue"], "o", ()),
    (
        "dual_step",
        r"Clinical step $\eta_\lambda$",
        PALETTE["vermilion"],
        "s",
        (4.2, 1.8),
    ),
    ("kl_step", r"KL step $\eta_\tau$", PALETTE["teal"], "^", (1.4, 1.6)),
    ("tau", r"Temperature $\tau_0$", PALETTE["magenta"], "D", (4.5, 1.6, 1.2, 1.6)),
)


def plot_spectrum(table: pd.DataFrame, out: Path) -> None:
    """Show the final frozen-temperature slice for the annealed experiment."""
    annealed_max = table.loc[table["family"] == "annealed", "frozen_step"].max()
    sliced = table.loc[
        (table["family"] != "annealed") | (table["frozen_step"] == annealed_max)
    ]
    label_map = {key: label for key, label, *_ in _SWEEPS}
    frames = [
        pd.concat(
            [fam.loc[fam["sweep"] == "baseline"].assign(sweep=key), sweep_df],
            ignore_index=True,
        ).sort_values("factor", kind="mergesort")
        for family in _PANELS
        for fam in (sliced.loc[sliced["family"] == family],)
        for key in label_map
        if not (sweep_df := fam.loc[fam["sweep"] == key]).empty
    ]
    plot_df = pd.concat(frames, ignore_index=True)
    assert_unique_keys(plot_df, ("family", "sweep", "factor"), "spectrum table")
    plot_df["sweep_label"] = plot_df["sweep"].replace(label_map)

    hue_order = [label for _, label, *_ in _SWEEPS]
    palette = {label: color for _, label, color, _, _ in _SWEEPS}
    markers = {label: marker for _, label, _, marker, _ in _SWEEPS}
    dashes = {label: dash for _, label, _, _, dash in _SWEEPS}
    color_by_key = {key: color for key, _, color, _, _ in _SWEEPS}

    with publication_context():
        g = sns.relplot(
            data=plot_df,
            x="factor",
            y="spectral_radius",
            hue="sweep_label",
            style="sweep_label",
            hue_order=hue_order,
            style_order=hue_order,
            palette=palette,
            markers=markers,
            dashes=dashes,
            col="family",
            col_order=list(_PANELS),
            col_wrap=3,
            kind="line",
            estimator=None,
            sort=False,
            lw=1.45,
            markersize=5.5,
            height=2.8,
            aspect=1.2,
            facet_kws={"sharey": False},
        )
        for family, ax in g.axes_dict.items():
            sub = plot_df.loc[plot_df["family"] == family]
            ax.axhline(1.0, color="0.55", lw=0.8)
            for key, factor, low, high in sub.loc[
                sub["projection"] == "directional",
                ["sweep", "factor", "branch_radius_min", "branch_radius_max"],
            ].itertuples(index=False, name=None):
                ax.plot(
                    [factor, factor],
                    [low, high],
                    color=color_by_key[key],
                    marker="_",
                    lw=1.0,
                )
            ax.set_xscale("log", base=2)
            ax.set_xticks([0.5, 1.0, 2.0], ["0.5×", "1×", "2×"])
            if (sub["projection"] == "differentiable").all() and max(
                abs(sub["spectral_radius"].dropna() - 1.0), default=0.0
            ) < 1e-10:
                ax.set_ylim(0.999, 1.001)
            fmt = ScalarFormatter(useOffset=False)
            fmt.set_scientific(False)
            ax.yaxis.set_major_formatter(fmt)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_title(_PANELS[family], loc="center")
            ax.grid(False, axis="x")

        g.set_axis_labels(
            "Multiplier of baseline parameter", r"Local spectral radius $\rho(J)$"
        )
        save_figure(finalize_grid_legend(g, ncols=4), out, "spectrum.png")


__all__ = ["plot_spectrum"]
