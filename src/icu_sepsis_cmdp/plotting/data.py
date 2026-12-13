"""Prepare current experiment DataFrames for Seaborn and Matplotlib plots."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..solvers import archive_label
from .theme import SERIES_LABELS

EXP_METHODS: tuple[str, ...] = ("NPG-PD", "ADMM")

BASELINE_LABELS: dict[str, str] = {
    "Raw expert": "Raw clinician",
    "Safe expert": r"Safe clinician ($\pi_0$)",
    "Safe uniform": "Safe uniform",
    "Reward optimum": "Unconstrained optimum",
}

POLICY_PARADIGM = "Policy-space primal-dual"
OCCUPANCY_PARADIGM = "Occupancy-space splitting (ADMM)"


def assert_unique_keys(frame: pd.DataFrame, keys: Sequence[str], context: str) -> None:
    """Fail fast if duplicate records would silently merge runs or repeats."""
    if frame.duplicated(list(keys)).any():
        raise ValueError(
            f"Duplicate {tuple(keys)} rows in {context}; refusing to aggregate."
        )


def prepare_clinical_trace(trace_rows: pd.DataFrame) -> pd.DataFrame:
    """Annotate clinical trace rows with series labels and optimization paradigm."""
    if trace_rows.empty:
        raise ValueError("Benchmark plots require at least one trace row.")

    frame = trace_rows.copy()
    frame["series"] = [
        archive_label(method, variant)
        for method, variant in zip(frame["method"], frame["variant"], strict=True)
    ]
    assert_unique_keys(frame, ("series", "iteration"), "clinical trace")
    frame["label"] = frame["series"].replace(SERIES_LABELS)
    frame["averaged"] = frame["variant"] != "last"
    frame["paradigm"] = np.where(
        frame["method"].str.upper().str.startswith("ADMM"),
        OCCUPANCY_PARADIGM,
        POLICY_PARADIGM,
    )
    return frame.sort_values("iteration", kind="mergesort", ignore_index=True)


def prepare_pareto_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Pivot optimal two-budget LP rewards onto the full `(d2, d1)` grid in %."""
    if rows.empty:
        raise ValueError("Pareto plots require at least one budget point.")

    assert_unique_keys(rows, ("d1", "d2"), "pareto grid")
    d1 = np.unique(rows["d1"].to_numpy(dtype=float))
    d2 = np.unique(rows["d2"].to_numpy(dtype=float))
    optimal = rows.loc[rows["status"] == "optimal"]
    return 100.0 * optimal.pivot(index="d2", columns="d1", values="reward").reindex(
        index=d2, columns=d1
    )


def prepare_exp_trace(rows: pd.DataFrame) -> pd.DataFrame:
    """Select sorted last-iterate trajectories for the LP vs. EXP comparison."""
    last_df = rows.loc[(rows["variant"] == "last") & rows["method"].isin(EXP_METHODS)]
    assert_unique_keys(last_df, ("problem", "method", "iteration"), "EXP trace")
    return last_df.sort_values("iteration", kind="mergesort", ignore_index=True)


def prepare_frontier_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """Extract sorted optimal trajectory-KL points, deduplicating saturation plateaus."""
    optimal = rows.loc[rows["status"] == "optimal"].copy()
    if optimal.empty:
        return optimal
    optimal = optimal.sort_values("kl_budget", kind="mergesort", ignore_index=True)
    optimal["survival_pct"] = 100.0 * optimal["reward"]

    kl = optimal["trajectory_kl"].to_numpy(dtype=float)
    rew = optimal["reward"].to_numpy(dtype=float)
    keep = np.ones(len(optimal), dtype=bool)
    keep[1:] = ~(
        np.isclose(kl[1:], kl[:-1], rtol=0.0, atol=1e-7)
        & np.isclose(rew[1:], rew[:-1], rtol=0.0, atol=1e-9)
    )
    return optimal.loc[keep].reset_index(drop=True)


def format_action_tick(action: int, *, iv: int, vp: int, is_focus: bool = False) -> str:
    """Format an action index and its IV and VP dose levels."""
    star = "*" if is_focus else ""
    return f"a={action}{star}\n(IV {iv}, VP {vp})"
