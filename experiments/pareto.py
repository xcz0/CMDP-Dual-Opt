"""Compute the constrained survival surface on a two-budget Pareto grid."""

from itertools import product
from pathlib import Path
from typing import Any

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
import typer

from icu_sepsis_cmdp.analysis import clinical_baselines, solve_lp_budget_point
from icu_sepsis_cmdp.core import Model
from icu_sepsis_cmdp.plotting import plot_pareto

from .common import (
    ModelOptions,
    PlotOnlyOption,
    PositiveIntOption,
    read_model,
    run_config,
    write_csv,
    write_json,
)

GridPoint = tuple[float, float, float, float]
PARETO_COLUMNS = (
    "factor1",
    "factor2",
    "d1",
    "d2",
    "status",
    "reward",
    "lambda1",
    "lambda2",
)


def _solve_point(model: Model, point: GridPoint) -> dict[str, Any]:
    f1, f2, d1, d2 = point
    return dict(factor1=f1, factor2=f2, **solve_lp_budget_point(model, [d1, d2]))


def check_monotonicity(frame: pd.DataFrame) -> None:
    """Verify that relaxing both clinical budgets never reduces LP survival."""
    d1 = frame["d1"].to_numpy(dtype=float)
    d2 = frame["d2"].to_numpy(dtype=float)
    optimal = (frame["status"] == "optimal").to_numpy()
    reward = frame["reward"].to_numpy(dtype=float)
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
    ctx: typer.Context,
    out_dir: Path = Path("results"),
    jobs: PositiveIntOption = 1,
    plot_only: PlotOnlyOption = False,
) -> None:
    """Compute the constrained survival surface on a two-budget grid."""
    opts: ModelOptions = ctx.obj
    path = out_dir / "pareto.csv"
    base_path = out_dir / "pareto_baselines.csv"
    if plot_only:
        plot_pareto(pd.read_csv(path), pd.read_csv(base_path), out_dir)
        return

    loaded = read_model(opts, with_audit=True)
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
    pareto_df = pd.DataFrame(parallel_rows, columns=PARETO_COLUMNS).sort_values(
        ["d1", "d2"], ignore_index=True
    )
    baselines_df = pd.DataFrame(baselines)
    check_monotonicity(pareto_df)
    write_csv(path, pareto_df)
    write_csv(base_path, baselines_df)
    write_json(
        out_dir / "pareto_config.json", run_config(opts, out_dir=out_dir, jobs=jobs)
    )
    plot_pareto(pareto_df, baselines_df, out_dir)
