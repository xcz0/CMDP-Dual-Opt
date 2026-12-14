"""Statistics on certified checkpoints, in solver order within each run."""

from typing import cast

import pandas as pd

from ..solvers import exp

TAIL_FRACTION = 0.1
RUN = ["problem", "method"]


def final_window(trace: pd.DataFrame, fraction: float = TAIL_FRACTION) -> pd.DataFrame:
    """Select ceil(fraction * n) last-policy checkpoints per problem and method."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must lie in (0, 1]")
    last = trace.loc[trace.variant == "last"]
    runs = last.groupby(RUN, sort=False)
    return last.loc[
        runs.cumcount(ascending=False) < fraction * runs.iteration.transform("size")
    ]


def window_summary(
    trace: pd.DataFrame, fraction: float = TAIL_FRACTION
) -> pd.DataFrame:
    """Aggregate deviations in original units. LP has no KL budget."""
    tail = final_window(trace, fraction).rename(
        columns={"violation1": "sofa", "violation2": "dose", "violation_kl": "kl"}
    )
    runs = tail.groupby(RUN, sort=False)
    fields = ["sofa", "dose", "kl"] if "kl" in tail else ["sofa", "dose"]
    low = cast(pd.DataFrame, runs[fields].min())
    high = cast(pd.DataFrame, runs[fields].max())
    return pd.concat(
        [
            runs.agg(
                first_iteration=("iteration", "first"),
                checkpoints=("iteration", "size"),
            ),
            (high - low).add_suffix("_peak_to_peak"),
            high.clip(lower=0).add_suffix("_max_excess"),
        ],
        axis=1,
    )


def race_summary(trace: pd.DataFrame) -> pd.DataFrame:
    """First pass and endpoint acceptance are distinct, even within one run."""
    last = trace.loc[trace.variant == "last"].copy()
    last["accepted"] = last.feasible & last.duality_gap.abs().le(exp.REFERENCE_TOL)
    last["max_excess"] = (
        last[["violation1", "violation2", "violation_kl"]].max(axis=1).clip(lower=0)
    )
    first = last.loc[last.accepted].drop_duplicates("method").set_index("method")
    final = last.drop_duplicates("method", keep="last").set_index("method")
    fields = [
        "iteration",
        "reward",
        "violation1",
        "violation2",
        "violation_kl",
        "duality_gap",
        "max_excess",
        "accepted",
        "init_s",
        "core_s",
        "diagnostic_s",
        "elapsed_s",
    ]
    return (
        final[fields]
        .join(first[["iteration", "core_s", "elapsed_s"]].add_prefix("first_"))
        .rename(columns={"iteration": "iterations"})
    )
