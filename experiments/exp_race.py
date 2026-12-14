"""Benchmark five EXP solvers against a common last-policy certificate."""

from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Annotated

import numpy as np
import pandas as pd
import typer

from icu_sepsis_cmdp.analysis.traces import race_summary
from icu_sepsis_cmdp.core import Model, expert_budgets
from icu_sepsis_cmdp.plotting import plot_exp_race
from icu_sepsis_cmdp.solvers import (
    Checkpoint,
    SolverResult,
    certify_trace,
    exp,
    iterate_metrics,
)

from .common import (
    BudgetFactorOption,
    ModelOptions,
    PlotOnlyOption,
    PositiveIntOption,
    read_model,
    require_undiscounted,
    run_config,
    write_json,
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


def _race(
    model: Model, budgets: np.ndarray, radius: float, methods
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run sequentially. Only compute reference errors after independent acceptance."""
    limits = np.r_[budgets, radius]
    rows, statuses = [], []
    for method, solver in methods:
        start = perf_counter()
        result = solver(model, budgets, kl_budget=radius)
        wall = perf_counter() - start
        if method == "Clarabel":
            _cone_checkpoint(result, wall)
        status = dict(method=method, status=result.status, radius=radius)
        if not result.trace:
            status.update(
                iterations=result.diagnostics.get("iterations"),
                elapsed_s=wall,
                core_s=result.diagnostics.get("solve_time_s"),
            )
        statuses.append(status)
        rows.extend(
            certify_trace(
                model,
                result,
                problem="EXP",
                method=method,
                limits=limits,
                optimum=np.nan,
                include_diagnostic_time=True,
            )
        )
    trace = pd.DataFrame(rows)
    info = pd.DataFrame(statuses).set_index("method")
    summary = race_summary(trace).combine_first(info).reindex(info.index).reset_index()
    summary["accepted"] = summary.accepted.eq(True)
    accepted = summary.loc[summary.accepted, "reward"]
    if not accepted.empty:
        trace["reward_error"] = trace.reward - accepted.iloc[0]
        trace["dual_suboptimality"] = trace.dual_value - accepted.iloc[0]
    return trace, summary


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
    methods = (
        ("Clarabel", exp.solve_exact),
        ("L-BFGS-B", partial(exp.solve_dual_second_order, method="lbfgsb")),
        ("Newton", partial(exp.solve_dual_second_order, method="newton")),
        ("NPG-PD", partial(exp.solve_npg_pd, max_iter=iterations, log_every=log_every)),
        (
            "ADMM",
            partial(exp.solve_admm, max_iter=admm_iterations, log_every=log_every),
        ),
    )
    summaries = []
    for radius in selected:
        trace, summary = _race(model, budgets, radius, methods)
        folder = out_dir / f"radius_{radius}"
        folder.mkdir(parents=True, exist_ok=True)
        trace.to_csv(folder / "trace.csv", index=False)
        summaries.append(summary)
    combined = pd.concat(summaries, ignore_index=True)
    combined.to_csv(out_dir / "summary.csv", index=False)
    write_json(
        out_dir / "benchmark.json",
        run_config(
            opts,
            out_dir=out_dir,
            budget_factor=budget_factor,
            iterations=iterations,
            admm_iterations=admm_iterations,
            log_every=log_every,
            radii=selected,
            clinical_budgets=budgets,
            tolerance=exp.REFERENCE_TOL,
        ),
    )
    plot_exp_race(combined, out_dir)
