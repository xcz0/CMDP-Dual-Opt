"""Prepare current experiment DataFrames for plotting."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .._types import BoolArray, FloatArray
from ..solvers import archive_label
from .theme import SeriesStyle, resolve_series_style

EXP_METHODS: tuple[str, ...] = ("NPG-PD", "ADMM")

BASELINE_LABELS: dict[str, str] = {
    "Raw expert": "Raw clinician",
    "Safe expert": r"Safe clinician ($\pi_0$)",
    "Safe uniform": "Safe uniform",
    "Reward optimum": "Unconstrained optimum",
}


@dataclass(frozen=True)
class ClinicalTrace:
    """Prepared clinical LP benchmark trace stratified by optimization paradigm."""

    frame: pd.DataFrame
    order: tuple[str, ...]
    policy_order: tuple[str, ...]
    occupancy_order: tuple[str, ...]
    styles: dict[str, SeriesStyle]

    @property
    def palette(self) -> dict[str, str]:
        return {name: style.color for name, style in self.styles.items()}

    @property
    def dashes(self) -> dict[str, tuple[float, ...]]:
        return {name: style.dashes for name, style in self.styles.items()}

    @property
    def paradigms(self) -> tuple[tuple[str, str, tuple[str, ...]], ...]:
        """Return active `(key, title, series_order)` paradigm strata."""
        groups: list[tuple[str, str, tuple[str, ...]]] = []
        if self.policy_order:
            groups.append(("policy", "Policy-space primal-dual", self.policy_order))
        if self.occupancy_order:
            groups.append(
                ("occupancy", "Occupancy-space splitting (ADMM)", self.occupancy_order)
            )
        return tuple(groups)


def prepare_clinical_trace(trace_rows: pd.DataFrame) -> ClinicalTrace:
    """Label trace variants and group series by optimization paradigm."""
    frame = trace_rows.copy()
    if frame.empty:
        raise ValueError("Benchmark plots require at least one trace row.")

    frame["series"] = [
        archive_label(method, variant)
        for method, variant in zip(frame["method"], frame["variant"], strict=True)
    ]
    frame["averaged"] = frame["variant"] != "last"
    frame["paradigm"] = np.where(
        frame["method"].str.upper().str.startswith("ADMM"),
        "occupancy",
        "policy",
    )
    order = tuple(dict.fromkeys(frame["series"].tolist()))
    frame = frame.sort_values("iteration", kind="mergesort", ignore_index=True)

    styles = {name: resolve_series_style(name, idx) for idx, name in enumerate(order)}
    policy_order = tuple(name for name in order if not name.upper().startswith("ADMM"))
    occupancy_order = tuple(name for name in order if name.upper().startswith("ADMM"))

    return ClinicalTrace(
        frame=frame,
        order=order,
        policy_order=policy_order,
        occupancy_order=occupancy_order,
        styles=styles,
    )


@dataclass(frozen=True)
class ParetoGrid:
    """Prepared two-budget LP Pareto grid in percentage survival units."""

    x: FloatArray
    y: FloatArray
    survival_pct: FloatArray
    feasible: BoolArray
    baselines: pd.DataFrame
    expert_cost1: float | None
    expert_cost2: float | None
    primary_point: tuple[float, float, float] | None


def prepare_pareto_grid(rows: pd.DataFrame, baselines: pd.DataFrame) -> ParetoGrid:
    """Build the 2D budget mesh, percentage survival matrix, and baseline metadata."""
    if rows.empty:
        raise ValueError("Pareto plots require at least one budget point.")

    d1 = np.unique(rows["d1"].to_numpy(dtype=float))
    d2 = np.unique(rows["d2"].to_numpy(dtype=float))
    optimal = rows.loc[rows["status"] == "optimal"]
    survival_pct = 100.0 * optimal.pivot(
        index="d2", columns="d1", values="reward"
    ).reindex(index=d2, columns=d1).to_numpy(dtype=float)
    primary_point: tuple[float, float, float] | None = None
    match = optimal.loc[
        np.isclose(optimal["factor1"], 0.9) & np.isclose(optimal["factor2"], 0.9)
    ]
    if not match.empty:
        row = match.iloc[0]
        primary_point = (
            float(row["d1"]),
            float(row["d2"]),
            100.0 * float(row["reward"]),
        )

    baselines_df = baselines.assign(
        survival_pct=100.0 * baselines["reward"],
        display_name=baselines["name"].replace(BASELINE_LABELS),
    )
    safe_rows = baselines_df.loc[baselines_df["name"] == "Safe expert"]
    expert_cost1 = expert_cost2 = None
    if not safe_rows.empty:
        expert_cost1 = float(safe_rows["cost1"].iloc[0])
        expert_cost2 = float(safe_rows["cost2"].iloc[0])

    x, y = np.meshgrid(d1, d2)
    return ParetoGrid(
        x=x,
        y=y,
        survival_pct=survival_pct,
        feasible=np.isfinite(survival_pct),
        baselines=baselines_df,
        expert_cost1=expert_cost1,
        expert_cost2=expert_cost2,
        primary_point=primary_point,
    )


def prepare_exp_trace(rows: pd.DataFrame) -> pd.DataFrame:
    """Select the last-iterate trajectories of the two comparison methods."""
    last_df = rows.loc[(rows["variant"] == "last") & rows["method"].isin(EXP_METHODS)]
    return last_df.sort_values("iteration", kind="mergesort", ignore_index=True)


def prepare_frontier_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """Extract sorted optimal trajectory-KL points, deduplicating saturation plateaus."""
    optimal = rows.loc[rows["status"] == "optimal"].copy()
    if optimal.empty:
        return optimal
    optimal = optimal.sort_values("kl_budget", kind="mergesort", ignore_index=True)
    optimal["survival_pct"] = 100.0 * optimal["reward"]

    # Deduplicate points whose achieved (trajectory_kl, reward) already saturated at LP.
    keep = np.ones(len(optimal), dtype=bool)
    kl_vals = optimal["trajectory_kl"].to_numpy(dtype=float)
    rew_vals = optimal["reward"].to_numpy(dtype=float)
    for idx in range(1, len(optimal)):
        if np.isclose(kl_vals[idx], kl_vals[idx - 1], rtol=0, atol=1e-7) and np.isclose(
            rew_vals[idx], rew_vals[idx - 1], rtol=0, atol=1e-9
        ):
            keep[idx] = False
    return optimal.loc[keep].reset_index(drop=True)


def format_action_tick(action: int, *, iv: int, vp: int, is_focus: bool = False) -> str:
    """Format an action index and its IV and VP dose levels."""
    head = f"a={action}*" if is_focus else f"a={action}"
    return f"{head}\n(IV {iv}, VP {vp})"
