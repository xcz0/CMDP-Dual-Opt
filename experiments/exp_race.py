"""Benchmark five EXP solvers against a common last-policy certificate."""

import os
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Annotated, Any

import pandas as pd
import numpy as np
import typer

from icu_sepsis_cmdp.core import Model, expert_budgets
from icu_sepsis_cmdp.plotting import plot_exp_race
from icu_sepsis_cmdp.solvers import (
    Checkpoint,
    iterate_metrics,
    SolverResult,
    certify_trace,
)
from icu_sepsis_cmdp.solvers import exp

from .common import (
    BudgetFactorOption,
    ModelOptions,
    PlotOnlyOption,
    PositiveIntOption,
    read_model,
    require_undiscounted,
    run_config,
    write_csv,
    write_json,
    write_trace,
)

DEFAULT_OUT_DIR = Path("results/exp_race")
RADII = (0.05, 0.1, 1.0, 3.0, 4.0, 12.0)


def _cone_checkpoint(result: SolverResult, wall: float) -> None:
    # Even an uncertified cone candidate can have a measured policy excess.
    d = result.diagnostics
    if "clinical_costs" not in d or "cone_prices" not in d:
        return
    core, init = d["solve_time_s"] or 0.0, d["init_time_s"]
    k = int(d["iterations"] or 0)
    result.trace.append(
        Checkpoint(
            iteration=k,
            updates=k,
            evaluations=1,
            prices=d["cone_prices"],
            variants={
                "last": iterate_metrics(
                    np.r_[d["reward"], d["clinical_costs"]], d["trajectory_kl"]
                )
            },
            timing=dict(
                init_s=init,
                core_s=core,
                diagnostic_s=max(0.0, wall - init - core),
                elapsed_s=wall,
            ),
        )
    )


def _measure(
    model: Model,
    limits: np.ndarray,
    method: str,
    result: SolverResult,
    wall: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if method == "Clarabel":
        _cone_checkpoint(result, wall)
    summary: dict[str, Any] = dict(
        radius=float(limits[2]),
        method=method,
        status=result.status,
        accepted=False,
        first_iteration=None,
        first_core_s=np.nan,
        first_elapsed_s=np.nan,
        duality_gap=np.nan,
        max_excess=np.nan,
        iterations=result.diagnostics.get("iterations"),
        elapsed_s=wall,
        core_s=result.diagnostics.get("solve_time_s"),
    )
    # The reference reward is filled after all methods finish this radius. Its
    # value is not used to compute the independent bound or to decide acceptance.
    rows = certify_trace(
        model,
        result,
        problem="EXP",
        method=method,
        limits=limits,
        optimum=np.nan,
        include_diagnostic_time=True,
    )
    last_rows = [row for row in rows if row["variant"] == "last"]
    if last_rows:
        last = last_rows[-1]
        summary.update(
            iterations=last["iteration"],
            **{
                k: last[k]
                for k in (
                    "reward",
                    "violation1",
                    "violation2",
                    "violation_kl",
                    "duality_gap",
                    "init_s",
                    "core_s",
                    "diagnostic_s",
                    "elapsed_s",
                )
            },
        )
        summary["max_excess"] = max(
            0.0, last["violation1"], last["violation2"], last["violation_kl"]
        )
        passing = [
            r
            for r in last_rows
            if r["feasible"] and abs(r["duality_gap"]) <= exp.REFERENCE_TOL
        ]
        summary["accepted"] = bool(passing and passing[-1] is last)
        if passing:
            first = passing[0]
            summary.update(
                first_iteration=first["iteration"],
                first_core_s=first["core_s"],
                first_elapsed_s=first["elapsed_s"],
            )
    return summary, rows


def run(
    ctx: typer.Context,
    out_dir: Path = DEFAULT_OUT_DIR,
    budget_factor: BudgetFactorOption = 0.9,
    radii: Annotated[
        list[float] | None,
        typer.Option(help="Positive KL radius in nats. Repeat for multiple radii."),
    ] = None,
    iterations: PositiveIntOption = 5000,
    admm_iterations: PositiveIntOption = 20_000,
    log_every: PositiveIntOption = 50,
    plot_only: PlotOnlyOption = False,
) -> None:
    """Compare Clarabel, two three-price solvers, NPG-PD and ADMM at matched accuracy."""
    opts: ModelOptions = ctx.obj
    if plot_only:
        plot_exp_race(pd.read_csv(out_dir / "summary.csv"), out_dir)
        return
    require_undiscounted(opts.gamma)
    selected = list(dict.fromkeys(radii or RADII))
    if any(not np.isfinite(r) or r <= 0 for r in selected):
        raise typer.BadParameter("benchmark radii must be finite and positive")
    model = read_model(opts).model
    budgets = expert_budgets(model, budget_factor)
    summaries: list[dict[str, Any]] = []
    for radius in selected:
        limits = np.r_[budgets, radius]
        traces: list[dict[str, Any]] = []
        endpoints: list[dict[str, Any]] = []
        for method, solver in (
            ("Clarabel", exp.solve_exact),
            ("L-BFGS-B", partial(exp.solve_dual_second_order, method="lbfgsb")),
            ("Newton", partial(exp.solve_dual_second_order, method="newton")),
            (
                "NPG-PD",
                partial(exp.solve_npg_pd, max_iter=iterations, log_every=log_every),
            ),
            (
                "ADMM",
                partial(exp.solve_admm, max_iter=admm_iterations, log_every=log_every),
            ),
        ):
            start = perf_counter()
            result = solver(model, budgets, kl_budget=radius)
            end, rows = _measure(model, limits, method, result, perf_counter() - start)
            endpoints.append(end)
            traces.extend(rows)
            print(
                f"{radius:g} nat {method}: {end['status']}, accepted={end['accepted']}",
                flush=True,
            )
        reference = next((end["reward"] for end in endpoints if end["accepted"]), None)
        if reference is not None:
            for row in traces:
                row.update(
                    reward_error=row["reward"] - reference,
                    dual_suboptimality=row["dual_value"] - reference,
                )
        write_trace(out_dir / f"radius_{radius!s}" / "trace.csv", traces)
        summaries.extend(endpoints)
        write_csv(out_dir / "summary.csv", summaries)
    write_json(
        out_dir / "benchmark.json",
        run_config(
            opts,
            with_clarabel=True,
            out_dir=out_dir,
            budget_factor=budget_factor,
            iterations=iterations,
            admm_iterations=admm_iterations,
            log_every=log_every,
            radii=selected,
            clinical_budgets=budgets,
            tolerance=exp.REFERENCE_TOL,
            openblas_num_threads=os.getenv("OPENBLAS_NUM_THREADS"),
        ),
    )
    plot_exp_race(pd.read_csv(out_dir / "summary.csv"), out_dir)
