"""Compute the constrained survival surface on a two-budget Pareto grid."""

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from typing import Any

import numpy as np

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
    write_csv,
    write_json,
)

GridPoint = tuple[float, float, float, float]


def _solve_point(model: Model, point: GridPoint) -> dict[str, Any]:
    f1, f2, d1, d2 = point
    return dict(factor1=f1, factor2=f2, **solve_lp_budget_point(model, [d1, d2]))


def _solve_batch(model: Model, points: Sequence[GridPoint]) -> list[dict[str, Any]]:
    return [_solve_point(model, p) for p in points]


def check_monotonicity(rows: Sequence[dict[str, Any]]) -> None:
    """Verify that relaxing both clinical budgets never reduces LP survival."""
    for row in rows:
        if row["status"] != "optimal":
            continue
        for relaxed in rows:
            if relaxed["d1"] >= row["d1"] and relaxed["d2"] >= row["d2"]:
                if relaxed["status"] != "optimal" or float(
                    relaxed["reward"]
                ) + 1e-7 < float(row["reward"]):
                    raise ValueError(
                        f"Budget relaxation failed monotonicity at {relaxed}"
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
        rows.sort(key=lambda row: (float(row["d1"]), float(row["d2"])))

    check_monotonicity(rows)
    write_csv(path, rows)
    write_csv(base_path, baselines)
    write_json(args.out_dir / "pareto_config.json", run_config(args))
    plot_pareto(rows, baselines, args.out_dir)


SPEC = CommandSpec(
    name="pareto",
    help="Compute the constrained survival surface on a two-budget grid.",
    add_arguments=add_arguments,
    run=run,
)

if __name__ == "__main__":
    run_standalone(SPEC)
