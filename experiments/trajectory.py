"""Compare last iterates of policy-space NPG-PD and occupancy ADMM under LP and EXP."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import typer

from icu_sepsis_cmdp.core import evaluate, expert_budgets
from icu_sepsis_cmdp.plotting import plot_exp_benchmark
from icu_sepsis_cmdp.solvers import (
    FEASIBILITY_TOL,
    SolverResult,
    final_window_summary,
)
from icu_sepsis_cmdp.solvers import exp as exp_solvers
from icu_sepsis_cmdp.solvers import lp as lp_solvers

from .common import (
    BudgetFactorOption,
    KlBudgetOption,
    ModelOptions,
    PlotOnlyOption,
    PositiveIntOption,
    read_json,
    read_model,
    read_trace,
    require_undiscounted,
    run_benchmark_method,
    run_config,
    trace_frame,
    write_benchmark,
)

DEFAULT_OUT_DIR = Path("results/trajectory_benchmark")


def _comparison_methods(
    problem: str,
    *,
    iterations: int,
    admm_iterations: int,
    log_every: int,
    kl_budget: float,
) -> tuple[tuple[str, Callable[..., SolverResult], dict[str, Any]], ...]:
    npg = dict(max_iter=iterations, eta=0.5, dual_step=0.02, log_every=log_every)
    admm = dict(
        max_iter=admm_iterations,
        rho=1.0,
        alpha=1.0,
        tol=1e-9,
        log_every=log_every,
    )
    if problem == "LP":
        return (
            ("NPG-PD", lp_solvers.solve_npg_pd, npg),
            ("ADMM", lp_solvers.solve_admm, admm),
        )
    return (
        (
            "NPG-PD",
            exp_solvers.solve_npg_pd,
            dict(npg, kl_budget=kl_budget, kl_step=0.02),
        ),
        ("ADMM", exp_solvers.solve_admm, dict(admm, kl_budget=kl_budget)),
    )


def run(
    ctx: typer.Context,
    out_dir: Path = DEFAULT_OUT_DIR,
    budget_factor: BudgetFactorOption = 0.9,
    kl_budget: KlBudgetOption = 1.0,
    iterations: PositiveIntOption = 5000,
    admm_iterations: PositiveIntOption = 20_000,
    log_every: PositiveIntOption = 50,
    plot_only: PlotOnlyOption = False,
) -> None:
    """Compare last iterates of NPG-PD and ADMM under LP and trajectory-KL EXP."""
    opts: ModelOptions = ctx.obj
    if plot_only:
        references = read_json(out_dir / "benchmark.json")["references"]
        plot_exp_benchmark(read_trace(out_dir / "trace.csv"), references, out_dir)
        return

    require_undiscounted(opts.gamma)
    model = read_model(opts).model
    budgets = expert_budgets(model, budget_factor)
    limits = np.r_[budgets, kl_budget]
    refs: dict[str, SolverResult] = {
        "LP": lp_solvers.solve_exact(model, budgets),
        "EXP": exp_solvers.solve_exact(model, budgets, kl_budget=kl_budget),
    }

    rows: list[dict[str, Any]] = []
    methods: dict[str, Any] = {}
    references: dict[str, Any] = {}
    arrays: dict[str, Any] = dict(states=model.edge_states, actions=model.edge_actions)

    for problem, ref in refs.items():
        references[problem] = dict(status=ref.status, prices=ref.budget_multipliers)
        if "last" not in ref.solutions:
            continue
        optimum = evaluate(model, ref.last_solution.policy).reward_return
        references[problem]["reward"] = optimum
        arrays[f"{problem}_reference"] = ref.last_solution.policy
        problem_limits = limits if problem == "EXP" else budgets

        for method, solver, params in _comparison_methods(
            problem,
            iterations=iterations,
            admm_iterations=admm_iterations,
            log_every=log_every,
            kl_budget=kl_budget,
        ):
            key = f"{problem}_{method}"
            result, points, snapshots = run_benchmark_method(
                model,
                problem_limits,
                problem,
                method,
                solver,
                params,
                optimum,
            )
            for variant, solution in result.solutions.items():
                arrays[f"{key}_{variant}"] = solution.policy
            if problem == "EXP" and kl_budget == 0:
                methods[key] = dict(
                    status=result.status, params=params, analytic=result.diagnostics
                )
                continue
            methods[key] = dict(
                status=result.status,
                params=params,
                diagnostics=result.diagnostics,
                endpoints={
                    row["variant"]: row
                    for row in snapshots
                    if row["iteration"] == points[-1]["iteration"]
                },
                final_window=final_window_summary(points, problem=problem),
            )
            rows.extend(points)
            print(f"{key} {result.status}, {points[-1]['updates']} updates", flush=True)

    report = dict(
        config=run_config(
            opts,
            with_clarabel=True,
            out_dir=out_dir,
            budget_factor=budget_factor,
            kl_budget=kl_budget,
            iterations=iterations,
            admm_iterations=admm_iterations,
            log_every=log_every,
        ),
        safe_pairs=model.n_edges,
        budgets=limits,
        feasibility_tolerance=FEASIBILITY_TOL,
        references=references,
        methods=methods,
    )
    trace_df = trace_frame(rows)
    write_benchmark(out_dir, trace_df, report, arrays)
    plot_exp_benchmark(trace_df, references, out_dir)
    if any(ref.status not in ("optimal", "infeasible") for ref in refs.values()):
        raise SystemExit("Reference solver failed; see benchmark.json")
