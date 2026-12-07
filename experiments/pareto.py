"""Compute the constrained survival surface on a two-budget Pareto grid."""

import argparse
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from typing import Any

import numpy as np
import pandas as pd

from icu_sepsis_cmdp.analysis import clinical_baselines, solve_lp_budget_point
from icu_sepsis_cmdp.core import Model
from icu_sepsis_cmdp.plotting import plot_pareto

from . import (
    CommandSpec,
    positive_int,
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


def _solve_batch(model: Model, points: Sequence[GridPoint]) -> list[dict[str, Any]]:
    return [_solve_point(model, p) for p in points]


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


def add_arguments(cli: argparse.ArgumentParser) -> None:
    cli.add_argument("--jobs", type=positive_int, default=1)
    cli.add_argument("--plot-only", action="store_true")


def run(args: argparse.Namespace, _cli: argparse.ArgumentParser) -> None:
    path = args.out_dir / "pareto.csv"
    base_path = args.out_dir / "pareto_baselines.csv"
    if args.plot_only:
        plot_pareto(read_csv(path), read_csv(base_path), args.out_dir)
        return

    loaded = read_model(args)
    model = loaded.model
    baselines = clinical_baselines(model, raw_metrics=loaded.raw_metrics)
    expert = next(x for x in baselines if x["name"] == "Safe expert")
    factors = np.arange(6, 13) / 10.0
    points: list[GridPoint] = [
        (float(f), float(g), float(f * expert["cost1"]), float(g * expert["cost2"]))
        for f, g in product(factors, repeat=2)
    ]
    jobs = min(args.jobs, len(points))
    if jobs == 1:
        rows = _solve_batch(model, points)
    else:
        with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
            futures = [
                pool.submit(_solve_batch, model, points[i::jobs]) for i in range(jobs)
            ]
            rows = [row for future in futures for row in future.result()]

    pareto_df = to_dataframe(rows).sort_values(["d1", "d2"], ignore_index=True)
    baselines_df = to_dataframe(baselines)
    check_monotonicity(pareto_df)
    write_csv(path, pareto_df)
    write_csv(base_path, baselines_df)
    write_json(args.out_dir / "pareto_config.json", run_config(args))
    plot_pareto(pareto_df, baselines_df, args.out_dir)


SPEC = CommandSpec(
    name="pareto",
    help="Compute the constrained survival surface on a two-budget grid.",
    add_arguments=add_arguments,
    run=run,
)

if __name__ == "__main__":
    run_standalone(SPEC)
