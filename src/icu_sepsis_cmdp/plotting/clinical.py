"""Render stratified clinical-LP solver benchmark figures with Seaborn."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .._types import PathLike
from ..solvers import FEASIBILITY_TOL
from .data import OCCUPANCY_PARADIGM, POLICY_PARADIGM, prepare_clinical_trace
from .pareto import plot_pareto
from .theme import (
    LOG_FLOOR,
    PALETTE,
    configure_symlog_x,
    configure_symlog_y,
    figure_legend,
    finalize_grid_legend,
    publication_context,
    save_figure,
    series_style_maps,
    set_panel_title,
    shade_feasibility_region,
)


def _clinical_relplot(
    frame: pd.DataFrame,
    long_df: pd.DataFrame,
    *,
    x: str,
    y: str,
    col: str,
    col_order: Sequence[str],
    sharey: bool,
) -> tuple[sns.FacetGrid, list[str]]:
    paradigms = [
        p for p in (POLICY_PARADIGM, OCCUPANCY_PARADIGM) if p in set(frame["paradigm"])
    ]
    order = list(dict.fromkeys(frame["label"]))
    palette, dashes = series_style_maps(order)
    g = sns.relplot(
        data=long_df,
        x=x,
        y=y,
        hue="label",
        style="label",
        hue_order=order,
        style_order=order,
        palette=palette,
        dashes=dashes,
        row="paradigm",
        row_order=paradigms,
        col=col,
        col_order=list(col_order),
        kind="line",
        estimator=None,
        sort=False,
        lw=1.45,
        alpha=0.92,
        height=3.3 if len(paradigms) == 2 else 4.0,
        aspect=1.5 if len(paradigms) == 2 else 1.25,
        facet_kws={"sharex": False, "sharey": sharey},
    )
    return g, paradigms


def _convergence_figure(frame: pd.DataFrame, optimum: float) -> Figure:
    data = frame.assign(
        abs_reward_error=np.maximum(
            np.abs(frame["reward"].to_numpy(float) - optimum), LOG_FLOOR
        )
    )
    long_df = data.melt(
        id_vars=["paradigm", "label", "abs_reward_error"],
        value_vars=["updates", "core_s"],
        var_name="x_metric",
        value_name="x_value",
    )
    g, paradigms = _clinical_relplot(
        frame,
        long_df,
        x="x_value",
        y="abs_reward_error",
        col="x_metric",
        col_order=("updates", "core_s"),
        sharey=True,
    )
    for row_idx, paradigm in enumerate(paradigms):
        sub = data.loc[data["paradigm"] == paradigm]
        by_step, by_time = g.axes[row_idx, 0], g.axes[row_idx, 1]
        configure_symlog_x(
            by_step, float(sub["updates"].to_numpy(float).max()), linthresh=10.0
        )
        finite_t = sub["core_s"].to_numpy(float)
        finite_t = finite_t[np.isfinite(finite_t)]
        if finite_t.size:
            by_time.set_xlim(0.0, max(float(finite_t.max()) * 1.05, 1e-3))
        by_step.set(
            yscale="log",
            xlabel="Updates",
            ylabel=r"Absolute survival gap $|J_R(\pi) - J_R^\star|$",
        )
        by_time.set(yscale="log", xlabel="Core compute time (s)", ylabel="")
        if len(paradigms) == 2:
            set_panel_title(by_step, f"{paradigm}: by updates", panel_index=2 * row_idx)
            set_panel_title(
                by_time, f"{paradigm}: by core time", panel_index=2 * row_idx + 1
            )
        else:
            set_panel_title(by_step, "Convergence by updates", panel_index=0)
            set_panel_title(by_time, "Convergence by core compute time", panel_index=1)
    return finalize_grid_legend(g, ncols=4)


def _budget_figure(frame: pd.DataFrame) -> Figure:
    specs = (
        (
            "violation1",
            "High-SOFA exposure",
            r"SOFA deviation $J_{\mathrm{SOFA}} - d_{\mathrm{SOFA}}$",
        ),
        (
            "violation2",
            "Weighted high-dose exposure",
            r"Dose deviation $J_{\mathrm{dose}} - d_{\mathrm{dose}}$",
        ),
    )
    long_df = frame.melt(
        id_vars=["paradigm", "label", "updates"],
        value_vars=[s[0] for s in specs],
        var_name="metric",
        value_name="deviation",
    )
    g, paradigms = _clinical_relplot(
        frame,
        long_df,
        x="updates",
        y="deviation",
        col="metric",
        col_order=[s[0] for s in specs],
        sharey=False,
    )
    for row_idx, paradigm in enumerate(paradigms):
        sub = frame.loc[frame["paradigm"] == paradigm]
        max_updates = float(sub["updates"].to_numpy(float).max())
        group = "Policy-space" if paradigm == POLICY_PARADIGM else "ADMM splitting"
        for col_idx, (col_name, noun, ylabel) in enumerate(specs):
            ax = g.axes[row_idx, col_idx]
            configure_symlog_x(ax, max_updates, linthresh=10.0)
            configure_symlog_y(
                ax, sub[col_name].to_numpy(float), linthresh=FEASIBILITY_TOL
            )
            shade_feasibility_region(ax, tol=FEASIBILITY_TOL)
            ax.set(xlabel="Updates", ylabel=ylabel)
            title = (
                f"{group}: {noun[0].lower()}{noun[1:]}" if len(paradigms) == 2 else noun
            )
            set_panel_title(ax, title, panel_index=2 * row_idx + col_idx)

    tol_proxy = Line2D([0], [0], color=PALETTE["teal"], lw=1.0, ls="--")
    return finalize_grid_legend(
        g, extra=[(tol_proxy, r"Feasibility bound ($\leq 10^{-8}$)")], ncols=4
    )


def _phase_figure(
    frame: pd.DataFrame, ref: Mapping[str, Any], *, tail_detail: bool = False
) -> Figure:
    fig, (dual, detail) = plt.subplots(1, 2, figsize=(10.2, 4.7), layout="constrained")
    p1, p2 = float(ref["lambda1"]), float(ref["lambda2"])
    last_df = frame.loc[~frame["averaged"]]
    order = list(dict.fromkeys(last_df["label"]))
    palette, dashes = series_style_maps(order)
    by_series = last_df.groupby("label", sort=False)
    endpoints = by_series.tail(1)
    local = (
        by_series.tail(int(np.ceil(0.1 * by_series.size().iloc[0])))
        if tail_detail and not last_df.empty
        else last_df
    )

    for idx, (ax, sub) in enumerate(((dual, last_df), (detail, local))):
        if not sub.empty:
            sns.lineplot(
                data=sub,
                x="lambda1",
                y="lambda2",
                hue="label",
                style="label",
                hue_order=order,
                style_order=order,
                palette=palette,
                dashes=dashes,
                estimator=None,
                sort=False,
                lw=1.45,
                alpha=0.92,
                legend=(idx == 0),
                ax=ax,
            )
            sns.scatterplot(
                data=endpoints,
                x="lambda1",
                y="lambda2",
                hue="label",
                hue_order=order,
                palette=palette,
                s=28,
                edgecolor="white",
                linewidth=0.6,
                legend=False,
                zorder=6,
                ax=ax,
            )
        ax.scatter(
            0.0,
            0.0,
            marker="o",
            s=34,
            facecolors="white",
            edgecolors="#334155",
            linewidths=1.0,
            zorder=5,
            label=r"Initial $\lambda^{(0)}=(0,0)$" if idx == 0 else None,
        )
        ax.scatter(
            p1,
            p2,
            marker="*",
            s=155,
            facecolors="#F59E0B",
            edgecolors="#111827",
            linewidths=0.85,
            zorder=8,
            label="LP reference" if idx == 0 else None,
        )
        ax.set(
            xlabel=r"High-SOFA shadow price $\lambda_{\mathrm{SOFA}}$",
            ylabel=r"High-dose shadow price $\lambda_{\mathrm{dose}}$",
        )

    radius = 0.4 * max(abs(p1), abs(p2), 1e-3)
    width = height = radius
    if tail_detail:
        nearby = local.loc[local["method"] != "PD-PG"]
        if not nearby.empty:
            width = max(
                radius * 0.25,
                1.1 * float(np.abs(nearby["lambda1"].to_numpy(float) - p1).max()),
            )
            height = max(
                radius * 0.25,
                1.1 * float(np.abs(nearby["lambda2"].to_numpy(float) - p2).max()),
            )
    xlim_zoom = (max(0.0, p1 - width), p1 + width)
    ylim_zoom = (max(0.0, p2 - height), p2 + height)
    detail.axvline(p1, color="#64748B", ls=":", lw=0.75, zorder=1)
    detail.axhline(p2, color="#64748B", ls=":", lw=0.75, zorder=1)
    detail.set(xlim=xlim_zoom, ylim=ylim_zoom)

    if not last_df.empty and (
        float(last_df["lambda1"].to_numpy(float).max()) > xlim_zoom[1] * 1.6
        or float(last_df["lambda2"].to_numpy(float).max()) > ylim_zoom[1] * 1.6
    ):
        dual.add_patch(
            Rectangle(
                (xlim_zoom[0], ylim_zoom[0]),
                xlim_zoom[1] - xlim_zoom[0],
                ylim_zoom[1] - ylim_zoom[0],
                fill=False,
                edgecolor="#475569",
                linestyle="--",
                linewidth=0.85,
                zorder=2,
            )
        )

    set_panel_title(dual, "Global multiplier trajectory", panel_index=0)
    set_panel_title(
        detail,
        r"Final 10% of checkpoints near $\lambda^\star$"
        if tail_detail
        else r"Neighborhood of exact LP prices $\lambda^\star$",
        panel_index=1,
    )
    handles, labels = dual.get_legend_handles_labels()
    if (leg := dual.get_legend()) is not None:
        leg.remove()
    figure_legend(fig, handles, labels, ncols=4)
    return fig


def _gap_figure(frame: pd.DataFrame) -> Figure:
    fig, (policy_gap, dual_error) = plt.subplots(
        1, 2, figsize=(10.2, 4.6), layout="constrained"
    )
    order = list(dict.fromkeys(frame["label"]))
    palette, dashes = series_style_maps(order)
    signed = frame["duality_gap"].to_numpy(float)
    data = frame.assign(
        certified_gap=np.where(
            frame["feasible"].to_numpy() & (signed >= 0.0),
            np.maximum(signed, LOG_FLOOR),
            np.nan,
        ),
        dual_err=np.maximum(frame["dual_suboptimality"].to_numpy(float), LOG_FLOOR),
    )

    handles: list[Artist] = []
    labels: list[str] = []
    active_feas = set(data.loc[data["certified_gap"].notna(), "label"])
    if active_feas:
        feas_order = [lbl for lbl in order if lbl in active_feas]
        sns.lineplot(
            data=data.loc[data["label"].isin(feas_order)],
            x="updates",
            y="certified_gap",
            hue="label",
            style="label",
            hue_order=feas_order,
            style_order=feas_order,
            palette=palette,
            dashes=dashes,
            estimator=None,
            sort=False,
            marker="o",
            markersize=3.2,
            lw=1.4,
            alpha=0.92,
            ax=policy_gap,
        )
        policy_gap.set_yscale("log")
    else:
        policy_gap.text(
            0.5,
            0.5,
            "No feasible checkpoint",
            ha="center",
            va="center",
            color="#475569",
            transform=policy_gap.transAxes,
        )

    last_df = data.loc[~data["averaged"]]
    last_order = [lbl for lbl in order if lbl in set(last_df["label"])]
    if not last_df.empty:
        sns.lineplot(
            data=last_df,
            x="updates",
            y="dual_err",
            hue="label",
            style="label",
            hue_order=last_order,
            style_order=last_order,
            palette=palette,
            dashes=dashes,
            estimator=None,
            sort=False,
            lw=1.45,
            alpha=0.92,
            ax=dual_error,
        )
    dual_error.set_yscale("log")

    max_updates = float(data["updates"].to_numpy(float).max())
    for ax in (policy_gap, dual_error):
        h, l_ = ax.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(l_)
        if (leg := ax.get_legend()) is not None:
            leg.remove()
        configure_symlog_x(ax, max_updates, linthresh=10.0)
        ax.set_xlabel("Updates")

    policy_gap.set_ylabel(r"Certified primal–dual gap $g(\lambda_+) - J_R(\pi)$")
    dual_error.set_ylabel(r"Dual suboptimality $g(\lambda_+) - J_R^\star$")
    set_panel_title(policy_gap, "Certified gap at feasible checkpoints", panel_index=0)
    set_panel_title(dual_error, "Fixed-price dual suboptimality", panel_index=1)
    figure_legend(fig, handles, labels, ncols=4)
    return fig


def plot_dual_phase(
    trace_rows: pd.DataFrame, ref: Mapping[str, Any], out_dir: PathLike
) -> Path:
    """Render the matched-evaluation price trajectories using saved LP prices."""
    with publication_context():
        return save_figure(
            _phase_figure(prepare_clinical_trace(trace_rows), ref, tail_detail=True),
            out_dir,
            "dual_phase.png",
        )


def plot_benchmark(
    trace_rows: pd.DataFrame,
    ref: Mapping[str, Any],
    out_dir: PathLike,
    *,
    formats: Sequence[str] = ("png",),
) -> tuple[Path, ...]:
    """Render the four clinical-LP solver benchmark figures."""
    frame = prepare_clinical_trace(trace_rows)
    optimum = float(ref["reward"])
    with publication_context():
        specs = (
            ("convergence.png", _convergence_figure(frame, optimum)),
            ("budget_deviations.png", _budget_figure(frame)),
            ("dual_phase.png", _phase_figure(frame, ref)),
            ("duality_gap.png", _gap_figure(frame)),
        )
        return tuple(
            save_figure(fig, out_dir, name, formats=formats) for name, fig in specs
        )


__all__ = ["plot_benchmark", "plot_dual_phase", "plot_pareto"]
