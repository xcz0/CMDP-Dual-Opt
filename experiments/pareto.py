"""Compute the constrained survival surface on a two-budget Pareto grid."""

from collections.abc import Mapping, Sequence
from itertools import product
from typing import Any

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd

from icu_sepsis_cmdp.analysis import clinical_baselines, solve_lp_budget_point
from icu_sepsis_cmdp.core import Model
from icu_sepsis_cmdp.plotting import plot_pareto

from .common import (
    ModelOptions,
    PlotOnlyOption,
    PositiveIntOption,
    read_csv,
    read_model,
    run_config,
    run_standalone,
    to_dataframe,
    write_csv,
    write_json,
)

GridPoint = tuple[float, float, float, float]


def _solve_point(model: Model, point: GridPoint) -> dict[str, Any]:
    f1, f2, d1, d2 = point
    return dict(factor1=f1, factor2=f2, **solve_lp_budget_point(model, [d1, d2]))


def check_monotonicity(rows: pd.DataFrame | Sequence[Mapping[str, Any]]) -> None:
    """Verify that relaxing both clinical budgets never reduces LP survival."""
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if frame.empty:
        return
    d1 = np.asarray(pd.to_numeric(frame["d1"], errors="raise"), dtype=float)
    d2 = np.asarray(pd.to_numeric(frame["d2"], errors="raise"), dtype=float)
    optimal = np.asarray(frame["status"] == "optimal", dtype=bool)
    reward = (
        np.asarray(pd.to_numeric(frame["reward"], errors="coerce"), dtype=float)
        if "reward" in frame.columns
        else np.full(len(frame), np.nan, dtype=float)
    )
    relaxed = (d1[None, :] >= d1[:, None]) & (d2[None, :] >= d2[:, None])
    bad = (
        optimal[:, None]
        & relaxed
        & (~optimal[None, :] | (reward[None, :] + 1e-7 < reward[:, None]))
    )
    if bad.any():
        _, bad_col = np.argwhere(bad)[0]
        raise ValueError(
            f"Budget relaxation failed monotonicity at {frame.iloc[int(bad_col)].to_dict()}"
        )


def run(
    opts: ModelOptions,
    jobs: PositiveIntOption = 1,
    plot_only: PlotOnlyOption = False,
) -> None:
    """Compute the constrained survival surface on a two-budget grid."""
    path = opts.out_dir / "pareto.csv"
    base_path = opts.out_dir / "pareto_baselines.csv"
    if plot_only:
        plot_pareto(read_csv(path), read_csv(base_path), opts.out_dir)
        return

    loaded = read_model(opts)
    model = loaded.model
    baselines = clinical_baselines(model, raw_metrics=loaded.raw_metrics)
    expert = next(x for x in baselines if x["name"] == "Safe expert")
    factors = np.arange(6, 13) / 10.0
    points: list[GridPoint] = [
        (float(f), float(g), float(f * expert["cost1"]), float(g * expert["cost2"]))
        for f, g in product(factors, repeat=2)
    ]
    worker_count = min(jobs, len(points))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        parallel_rows = Parallel(n_jobs=worker_count)(
            delayed(_solve_point)(model, point) for point in points
        )
    rows: list[dict[str, Any]] = [row for row in parallel_rows if row is not None]

    pareto_df = to_dataframe(rows).sort_values(["d1", "d2"], ignore_index=True)
    baselines_df = to_dataframe(baselines)
    check_monotonicity(pareto_df)
    write_csv(path, pareto_df)
    write_csv(base_path, baselines_df)
    write_json(opts.out_dir / "pareto_config.json", run_config(opts))
    plot_pareto(pareto_df, baselines_df, opts.out_dir)


if __name__ == "__main__":
    run_standalone(run)
