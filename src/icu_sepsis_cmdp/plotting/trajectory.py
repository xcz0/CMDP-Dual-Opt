"""Render LP vs. EXP stability comparisons and five-solver EXP race figures."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .._types import PathLike
from ..solvers import FEASIBILITY_TOL
from .data import EXP_METHODS, assert_unique_keys, prepare_exp_trace
from .frontier import plot_kl_frontier
from .theme import (
    PALETTE,
    configure_symlog_x,
    configure_symlog_y,
    finalize_grid_legend,
    publication_context,
    save_figure,
    set_panel_title,
    shade_feasibility_region,
)

_METHOD_COLORS = {"NPG-PD": PALETTE["blue"], "ADMM": PALETTE["vermilion"]}
_PROBLEMS = ("LP", "EXP")
_PROBLEM_TITLES = {"LP": "Clinical LP", "EXP": "Trajectory-KL EXP"}

_EXP_FIGURES: tuple[tuple[str, str, tuple[tuple[str, str, str], ...]], ...] = (
    (
        "duality_gap.png",
        "gap",
        (
            (
                "duality_gap",
                "signed Bellman gap",
                r"Signed gap $g(\lambda_+) - J_R(\pi)$",
            ),
        ),
    ),
    (
        "budget_deviations.png",
        "deviation",
        (
            (
                "violation1",
                "high-SOFA",
                r"SOFA $J_{\mathrm{SOFA}} - d_{\mathrm{SOFA}}$",
            ),
            (
                "violation2",
                "high-dose",
                r"Dose $J_{\mathrm{dose}} - d_{\mathrm{dose}}$",
            ),
            (
                "violation_kl",
                "path KL",
                r"Path KL $J_{\mathrm{KL}} - d_{\mathrm{KL}}$ (nat)",
            ),
        ),
    ),
    (
        "multipliers.png",
        "multipliers",
        (
            ("lambda1", "SOFA price", r"SOFA price $\lambda_{\mathrm{SOFA}}$ (/step)"),
            ("lambda2", "dose price", r"Dose price $\lambda_{\mathrm{dose}}$ (/step)"),
            ("tau", "KL temperature", r"KL temperature $\tau$ (/nat)"),
        ),
    ),
)


def _exp_benchmark_figure(
    kind: str,
    rows_spec: Sequence[tuple[str, str, str]],
    last_df: pd.DataFrame,
    references: Mapping[str, Mapping[str, Any]],
) -> Figure:
    fields = [f for f, _, _ in rows_spec]
    nrows = len(fields)
    long_df = last_df.melt(
        id_vars=["problem", "method", "updates", "feasible"],
        value_vars=fields,
        var_name="field",
        value_name="value",
    )
    if nrows == 3:
        long_df = long_df.loc[
            ~((long_df["problem"] == "LP") & (long_df["field"] == fields[2]))
        ]

    g = sns.relplot(
        data=long_df,
        x="updates",
        y="value",
        hue="method",
        hue_order=list(EXP_METHODS),
        palette=_METHOD_COLORS,
        row="field",
        row_order=fields,
        col="problem",
        col_order=list(_PROBLEMS),
        kind="line",
        estimator=None,
        sort=False,
        lw=1.4,
        alpha=0.90,
        height=3.8 if nrows == 1 else 2.7,
        aspect=1.3 if nrows == 1 else 1.8,
        facet_kws={"sharex": False, "sharey": False},
    )

    max_updates = (
        float(last_df["updates"].to_numpy(float).max()) if not last_df.empty else 50.0
    )
    extra: list[tuple[Artist, str]] = []
    has_feas = has_ref = False
    panel_idx = 0

    for row_idx, (field, short_name, ylabel) in enumerate(rows_spec):
        if row_idx == 2:
            g.axes[row_idx, 0].set_visible(False)
        active = _PROBLEMS if row_idx < 2 else ("EXP",)
        row_vals = long_df.loc[
            (long_df["field"] == field) & long_df["problem"].isin(active), "value"
        ].to_numpy(float)
        row_vals = row_vals[np.isfinite(row_vals)]
        ref_vals = [
            float(references[p]["prices"][row_idx])
            for p in active
            if kind == "multipliers"
            and references[p]["prices"] is not None
            and row_idx < len(references[p]["prices"])
        ]

        for col_idx, problem in enumerate(_PROBLEMS):
            if problem not in active:
                continue
            ax = g.axes[row_idx, col_idx]
            prob_df = last_df.loc[last_df["problem"] == problem]

            if prob_df.empty:
                ax.text(
                    0.5,
                    0.5,
                    f"{references[problem]['status']} (no iterates)",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color="#475569",
                )
            elif kind == "gap":
                feas = prob_df.loc[prob_df["feasible"]]
                if not feas.empty:
                    has_feas = True
                    sns.scatterplot(
                        data=feas,
                        x="updates",
                        y=field,
                        hue="method",
                        hue_order=list(EXP_METHODS),
                        palette=_METHOD_COLORS,
                        s=18,
                        edgecolor="white",
                        linewidth=0.35,
                        legend=False,
                        zorder=5,
                        ax=ax,
                    )

            if kind == "multipliers":
                prices = references[problem]["prices"]
                if prices is not None and row_idx < len(prices):
                    has_ref = True
                    ax.axhline(
                        float(prices[row_idx]),
                        color=PALETTE["charcoal"],
                        ls="--",
                        lw=1.0,
                        alpha=0.85,
                        zorder=2,
                    )
                combined = np.concatenate([row_vals, np.asarray(ref_vals, dtype=float)])
                if combined.size and row_idx < 2:
                    lo, hi = float(combined.min()), float(combined.max())
                    pad = max(0.06 * (hi - lo), 1e-3)
                    ax.set_ylim(lo - pad, hi + pad)
            else:
                configure_symlog_y(ax, row_vals, linthresh=FEASIBILITY_TOL)
                if kind == "deviation":
                    shade_feasibility_region(ax, tol=FEASIBILITY_TOL)
                else:
                    ax.axhspan(
                        -FEASIBILITY_TOL,
                        FEASIBILITY_TOL,
                        color="#CBD5E1",
                        alpha=0.22,
                        lw=0,
                        zorder=0,
                    )
                    ax.axhline(0.0, color="#475569", lw=0.75, alpha=0.75, zorder=1)

            configure_symlog_x(ax, max_updates, linthresh=10.0)
            title = (
                f"{_PROBLEM_TITLES[problem]} ({'two budgets' if problem == 'LP' else 'three budgets'})"
                if nrows == 1
                else f"{_PROBLEM_TITLES[problem]}: {short_name}"
            )
            set_panel_title(ax, title, panel_index=panel_idx)
            panel_idx += 1

            show_y = (problem == "LP") or (row_idx == 2)
            ax.set_ylabel(ylabel if show_y else "")
            if not show_y:
                ax.tick_params(labelleft=False)
            is_bottom = (problem == "LP" and row_idx == min(nrows - 1, 1)) or (
                problem == "EXP" and row_idx == nrows - 1
            )
            ax.set_xlabel("Updates" if is_bottom else "")
            if not is_bottom:
                ax.tick_params(labelbottom=False)

    if kind == "gap" and has_feas:
        extra.append(
            (
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    ls="none",
                    mfc=PALETTE["slate"],
                    mec="white",
                    mew=0.4,
                    ms=5.2,
                ),
                r"Feasible checkpoint ($\leq 10^{-8}$)",
            )
        )
    elif kind == "deviation":
        extra.append(
            (
                Line2D([0], [0], color=PALETTE["teal"], lw=1.0, ls="--"),
                r"Feasibility bound ($\leq 10^{-8}$)",
            )
        )
    elif kind == "multipliers" and has_ref:
        extra.append(
            (
                Line2D([0], [0], color=PALETTE["charcoal"], lw=1.05, ls="--"),
                "Reference price",
            )
        )

    return finalize_grid_legend(g, extra=extra, ncols=4)


def plot_exp_benchmark(
    rows: pd.DataFrame,
    references: Mapping[str, Mapping[str, Any]],
    out_dir: PathLike,
    *,
    formats: Sequence[str] = ("png",),
) -> tuple[Path, ...]:
    """Render side-by-side LP/EXP last-iterate stability figures."""
    last_df = prepare_exp_trace(rows)
    with publication_context():
        return tuple(
            save_figure(
                _exp_benchmark_figure(kind, spec, last_df, references),
                out_dir,
                name,
                formats=formats,
            )
            for name, kind, spec in _EXP_FIGURES
        )


def plot_exp_race(summary: pd.DataFrame, out_dir: PathLike) -> Path:
    """Show core time at the first accepted checkpoint and final numerical error."""
    assert_unique_keys(summary, ("method", "radius"), "EXP race summary")
    order = ["Clarabel", "L-BFGS-B", "Newton", "NPG-PD", "ADMM"]
    palette = {
        "Clarabel": PALETTE["slate"],
        "L-BFGS-B": PALETTE["sky"],
        "Newton": PALETTE["teal"],
        "NPG-PD": _METHOD_COLORS["NPG-PD"],
        "ADMM": _METHOD_COLORS["ADMM"],
    }
    markers = {
        "Clarabel": "s",
        "L-BFGS-B": "^",
        "Newton": "o",
        "NPG-PD": "D",
        "ADMM": "v",
    }
    radii = np.unique(summary["radius"].to_numpy(float))
    data = summary.sort_values("radius").assign(
        final_error=summary[["duality_gap", "max_excess"]]
        .abs()
        .max(axis=1)
        .clip(lower=1e-16)
    )
    long_df = data.melt(
        id_vars=["radius", "method"],
        value_vars=["first_core_s", "final_error"],
        var_name="panel",
        value_name="value",
    )
    with publication_context():
        g = sns.relplot(
            data=long_df,
            x="radius",
            y="value",
            hue="method",
            style="method",
            hue_order=order,
            style_order=order,
            palette=palette,
            markers=markers,
            dashes=False,
            col="panel",
            col_order=["first_core_s", "final_error"],
            kind="line",
            estimator=None,
            sort=False,
            markersize=5,
            height=3.6,
            aspect=1.25,
            facet_kws={"sharey": False},
        )
        timing, accuracy = g.axes[0, 0], g.axes[0, 1]
        for ax in (timing, accuracy):
            ax.set(xscale="log", yscale="log", xlabel="Trajectory KL radius (nat)")
            ax.set_xticks(radii, [f"{r:g}" for r in radii])
        set_panel_title(timing, "First accepted checkpoint", panel_index=0)
        set_panel_title(accuracy, "Last policy", panel_index=1)
        timing.set_ylabel("Core time (s)")
        accuracy.set_ylabel("Maximum of budget excess and |gap|")
        accuracy.axhline(FEASIBILITY_TOL, color="0.4", ls="--", lw=1)
        return save_figure(finalize_grid_legend(g, ncols=5), out_dir, "exp_race.png")


__all__ = ["plot_exp_benchmark", "plot_exp_race", "plot_kl_frontier"]
