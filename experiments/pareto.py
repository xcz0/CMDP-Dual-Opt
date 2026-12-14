"""Compute the constrained survival surface on a two-budget Pareto grid."""

from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import typer
from joblib import Parallel, delayed, parallel_config

from icu_sepsis_cmdp.analysis import clinical_baselines, solve_lp_budget_point
from icu_sepsis_cmdp.core import Model
from icu_sepsis_cmdp.plotting import plot_pareto

from .common import (
    ModelOptions,
    PlotOnlyOption,
    PositiveIntOption,
    read_model,
    run_config,
    write_json,
)


def _solve_point(
    model: Model, costs: np.ndarray, f1: float, f2: float
) -> dict[str, Any]:
    return dict(
        factor1=f1, factor2=f2, **solve_lp_budget_point(model, costs * [f1, f2])
    )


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
    costs = (
        baselines.set_index("name").loc["Safe expert", ["cost1", "cost2"]].to_numpy()
    )
    factors = np.arange(6, 13) / 10
    with parallel_config(backend="loky", inner_max_num_threads=1):
        rows = Parallel(n_jobs=min(jobs, len(factors) ** 2))(
            delayed(_solve_point)(model, costs, f, g)
            for f, g in product(factors, repeat=2)
        )
    grid = pd.DataFrame(rows)
    check_monotonicity(grid)
    write_json(
        out_dir / "pareto_config.json",
        run_config(opts, out_dir=out_dir, jobs=jobs, factors=factors),
    )
    grid.to_csv(path, index=False)
    baselines.to_csv(base_path, index=False)
    plot_pareto(grid, baselines, out_dir)
