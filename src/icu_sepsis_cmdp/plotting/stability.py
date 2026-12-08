"""Local spectral radius across one-factor perturbations of each equilibrium."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import pandas as pd

from .theme import PALETTE, publication_context, save_figure


def plot_spectrum(table: pd.DataFrame, out: Path) -> None:
    """Show the final frozen-temperature slice for the annealed experiment."""
    panels = {
        "lp": "Unregularized LP",
        "entropy": "Fixed entropy",
        "annealed": "Annealed entropy (final frozen step)",
        "exact_kl": "Fixed KL, exact inner solve",
        "fixed_kl": "Fixed KL, one mirror step",
        "exp": "Learned KL price, one mirror step",
    }
    styles = (
        ("eta", r"Policy step $\eta_\pi$", PALETTE["blue"], "o", "-"),
        ("dual_step", r"Clinical step $\eta_\lambda$", PALETTE["vermilion"], "s", "--"),
        ("kl_step", r"KL step $\eta_\tau$", PALETTE["teal"], "x", ":"),
        ("tau", r"Temperature $\tau_0$", PALETTE["magenta"], "+", "-."),
    )
    with publication_context():
        fig, axes = plt.subplots(2, 3, figsize=(10.3, 5.7), layout="constrained")
        legend = {}
        for ax, (family, title) in zip(axes.flat, panels.items(), strict=True):
            data = table.query("family == @family")
            if family == "annealed":
                data = data.query("frozen_step == frozen_step.max()")
            baseline = data.query("sweep == 'baseline'")
            ax.axhline(1, color="0.55", lw=0.8)
            for key, label, color, marker, ls in styles:
                sweep = data.query("sweep == @key")
                if sweep.empty:
                    continue
                rows = pd.DataFrame(pd.concat([baseline, sweep])).sort_values("factor")
                (line,) = ax.plot(
                    rows.factor,
                    rows.spectral_radius,
                    color=color,
                    marker=marker,
                    fillstyle="none",
                    ls=ls,
                    lw=1.45,
                    ms=5,
                )
                legend[label] = line
                branches = rows.query("projection == 'directional'")[
                    ["factor", "branch_radius_min", "branch_radius_max"]
                ]
                for factor, low, high in branches.itertuples(index=False, name=None):
                    ax.plot(
                        [factor] * 2,
                        [low, high],
                        color=color,
                        marker="_",
                        lw=1.0,
                    )
            ax.set_xscale("log", base=2)
            ax.set_xticks([0.5, 1.0, 2.0], ["0.5×", "1×", "2×"])
            if (data.projection == "differentiable").all() and max(
                abs(data.spectral_radius.dropna() - 1), default=0.0
            ) < 1e-10:
                ax.set_ylim(0.999, 1.001)
            fmt = ScalarFormatter(useOffset=False)
            fmt.set_scientific(False)
            ax.yaxis.set_major_formatter(fmt)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.2)
        for ax in axes[:, 0]:
            ax.set_ylabel(r"Local spectral radius $\rho(J)$")
        for ax in axes[1]:
            ax.set_xlabel("Multiplier of baseline parameter")
        fig.legend(
            list(legend.values()),
            list(legend),
            loc="outside lower center",
            ncol=4,
            frameon=False,
        )
        save_figure(fig, out, "spectrum.png")
        plt.close(fig)
