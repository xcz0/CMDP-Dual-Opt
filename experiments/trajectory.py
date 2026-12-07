"""Compare last iterates of policy-space NPG-PD and occupancy ADMM under LP and EXP."""

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from icu_sepsis_cmdp.core import Model, evaluate, expert_budgets
from icu_sepsis_cmdp.plotting import plot_exp_benchmark
from icu_sepsis_cmdp.solvers import (
    FEASIBILITY_TOL,
    TRACE_COLUMNS,
    SolverResult,
    certify_trace,
    final_window_summary,
    verify_checkpoint_policy,
)
from icu_sepsis_cmdp.solvers import exp as exp_solvers
from icu_sepsis_cmdp.solvers import lp as lp_solvers

from . import (
    CommandSpec,
    add_budget_factor,
    nonnegative_float,
    positive_int,
    read_csv,
    read_json,
    read_model,
    require_undiscounted,
    run_config,
    run_standalone,
    to_dataframe,
    write_json,
    write_npz,
    write_trace,
)


def _summarize(
    model: Model,
    result: SolverResult,
    rows: Sequence[dict[str, Any]],
    problem: str,
    arrays: dict[str, Any],
    key: str,
) -> dict[str, Any]:
    endpoints: dict[str, dict[str, Any]] = {}
    for variant, solution in result.solutions.items():
        policy = solution.policy
        arrays[f"{key}_{variant}"] = policy
        row = next(r for r in reversed(rows) if r["variant"] == variant)
        verify_checkpoint_policy(model, policy, row, problem=problem)
        endpoints[variant] = row

    return dict(
        status=result.status,
        endpoints=endpoints,
        diagnostics=result.diagnostics,
        final_window=final_window_summary(rows, problem=problem),
    )


def _comparison_methods(
    problem: str, args: argparse.Namespace
) -> tuple[tuple[str, Callable[..., SolverResult], dict[str, Any]], ...]:
    npg = dict(
        max_iter=args.iterations, eta=0.5, dual_step=0.02, log_every=args.log_every
    )
    admm = dict(
        max_iter=args.admm_iterations,
        rho=1.0,
        alpha=1.0,
        tol=1e-9,
        log_every=args.log_every,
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
            dict(npg, kl_budget=args.kl_budget, kl_step=0.02),
        ),
        ("ADMM", exp_solvers.solve_admm, dict(admm, kl_budget=args.kl_budget)),
    )


def add_arguments(cli: argparse.ArgumentParser) -> None:
    add_budget_factor(cli)
    cli.add_argument("--kl-budget", type=nonnegative_float, default=1.0)
    cli.add_argument("--iterations", type=positive_int, default=5000)
    cli.add_argument("--admm-iterations", type=positive_int, default=20_000)
    cli.add_argument("--log-every", type=positive_int, default=50)
    cli.add_argument("--plot-only", action="store_true")


def run(args: argparse.Namespace, cli: argparse.ArgumentParser) -> None:
    out = args.out_dir
    if args.plot_only:
        references = read_json(out / "benchmark.json")["references"]
        plot_exp_benchmark(read_csv(out / "trace.csv"), references, out)
        return

    require_undiscounted(args, cli)
    model = read_model(args).model
    budgets = expert_budgets(model, args.budget_factor)
    limits = np.r_[budgets, args.kl_budget]
    refs: dict[str, SolverResult] = {
        "LP": lp_solvers.solve_exact(model, budgets),
        "EXP": exp_solvers.solve_exact(model, budgets, kl_budget=args.kl_budget),
    }

    rows: list[dict[str, Any]] = []
    methods: dict[str, Any] = {}
    references: dict[str, Any] = {}
    arrays: dict[str, Any] = dict(states=model.states, actions=model.actions)

    for problem, ref in refs.items():
        references[problem] = dict(status=ref.status, prices=ref.budget_multipliers)
        if "last" not in ref.solutions:
            continue
        optimum = evaluate(model, ref.solutions["last"].policy).reward_return
        references[problem]["reward"] = optimum
        arrays[f"{problem}_reference"] = ref.solutions["last"].policy
        problem_limits = limits if problem == "EXP" else budgets

        for method, solver, params in _comparison_methods(problem, args):
            key = f"{problem}_{method}"
            result: SolverResult = solver(model, budgets, **params)
            if problem == "EXP" and args.kl_budget == 0:
                methods[key] = dict(
                    status=result.status, params=params, analytic=result.diagnostics
                )
                arrays[f"{key}_last"] = result.solutions["last"].policy
                continue
            points = certify_trace(
                model,
                result,
                problem=problem,
                method=method,
                limits=problem_limits,
                optimum=optimum,
            )
            methods[key] = _summarize(model, result, points, problem, arrays, key)
            methods[key]["params"] = params
            rows.extend(points)
            print(f"{key} {result.status}, {points[-1]['updates']} updates", flush=True)

    report = dict(
        config=run_config(args),
        safe_pairs=len(model.r),
        budgets=limits,
        feasibility_tolerance=FEASIBILITY_TOL,
        references=references,
        methods=methods,
    )
    trace_df = to_dataframe(rows, columns=TRACE_COLUMNS)
    write_json(out / "benchmark.json", report)
    write_trace(out / "trace.csv", trace_df)
    write_npz(out / "policies.npz", arrays)
    plot_exp_benchmark(trace_df, references, out)
    if any(ref.status not in ("optimal", "infeasible") for ref in refs.values()):
        raise SystemExit("Reference solver failed; see benchmark.json")


SPEC = CommandSpec(
    name="trajectory",
    help="Compare last iterates of NPG-PD and ADMM under LP and trajectory-KL EXP.",
    add_arguments=add_arguments,
    run=run,
    default_out_dir=Path("results/trajectory_benchmark"),
)

if __name__ == "__main__":
    run_standalone(SPEC)
