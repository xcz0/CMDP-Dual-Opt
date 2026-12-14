"""Compare exact and iterative solvers under two expected cumulative cost budgets."""

import platform
from itertools import chain, product
from math import lcm
from pathlib import Path
from time import perf_counter
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer

from icu_sepsis_cmdp.analysis import verify_lp_reference
from icu_sepsis_cmdp.analysis.clinical import evaluation_summary
from icu_sepsis_cmdp.core import Model, expert_budgets, support_model
from icu_sepsis_cmdp.plotting import plot_benchmark
from icu_sepsis_cmdp.solvers import (
    FEASIBILITY_TOL,
    SolverResult,
    verify_checkpoint_policy,
)
from icu_sepsis_cmdp.solvers import lp

from .common import (
    BudgetFactorOption,
    Method,
    ModelOptions,
    PlotOnlyOption,
    PositiveIntOption,
    read_json,
    read_model,
    run_benchmark_method,
    run_config,
    write_benchmark,
    write_json,
)

TIMES = ["init_s", "core_s", "diagnostic_s", "elapsed_s"]
SUFFIX = {"last": "", "avg": " mean", "tail": " tail"}


def _admm_penalty_scan(model: Model, budgets: np.ndarray, limit: int) -> pd.DataFrame:
    grid = [*product((1.0, 1.6), (4.0, 0.25)), (1.0, 2.0), (1.0, 0.5)]
    rows = []
    for alpha, rho in grid:
        result = lp.solve_admm(
            model,
            budgets,
            max_iter=limit,
            log_every=limit,
            alpha=alpha,
            rho=rho,
            tol=1e-9,
        )
        last = result.trace[-1]
        metrics = last.variants["last"]
        rows.append(
            dict(
                alpha=alpha,
                rho=rho,
                iterations=last.iteration,
                status=result.status,
                primal_residual=metrics["primal_residual"],
                dual_residual=metrics["dual_residual"],
                violation1=metrics["cost1"] - budgets[0],
                violation2=metrics["cost2"] - budgets[1],
            )
        )
    return pd.DataFrame(rows)


def _normalized_controls(*methods: Method) -> list[Method]:
    return [
        (
            name + (" normalized" if normalize else ""),
            solve,
            dict(params, normalize=normalize),
        )
        for normalize, (name, solve, params) in product((False, True), methods)
    ]


def benchmark_methods(
    iterations: int, inner_steps: int, admm_iterations: int
) -> list[Method]:
    """Compare policy updates at fixed milestones, followed by four ADMM controls."""
    milestones = sorted({k for k in (600, 3000, iterations) if k <= iterations})
    outer = sorted({(k + inner_steps - 1) // inner_steps for k in milestones})
    npg = dict(max_iter=iterations, checkpoints=milestones, eta=0.5, dual_step=0.02)
    alm = dict(
        max_iter=outer[-1], checkpoints=outer, eta=0.5, rho=0.2, inner_steps=inner_steps
    )
    pg = dict(max_iter=min(600, iterations), eta=1.0, dual_step=0.02)
    methods: list[Method] = [("PD-PG", lp.solve_pd_pg, pg)]
    methods += _normalized_controls(
        ("NPG-PD", lp.solve_npg_pd, npg), ("ALM-NPG", lp.solve_alm_npg, alm)
    )
    for label, rho, alpha, adaptive in (
        ("ADMM", 1.0, 1.0, False),
        ("ADMM relaxed", 1.0, 1.6, False),
        ("ADMM adaptive", 1.0, 1.6, True),
        ("ADMM rho=4", 4.0, 1.0, False),
    ):
        params = dict(
            max_iter=admm_iterations, rho=rho, tol=1e-9, alpha=alpha, adaptive=adaptive
        )
        methods.append((label, lp.solve_admm, params))
    return methods


def evaluation_methods(budget: int, interval: int, inner_steps: int) -> list[Method]:
    """Schedule completed iterates at identical cumulative evaluation counts."""
    unit = lcm(2, inner_steps)
    steps = budget - 1
    if steps < unit or steps % unit or interval % unit:
        raise typer.BadParameter(
            f"--evaluation-budget must be 1 plus a positive multiple of {unit}; "
            f"--log-every must be a positive multiple of {unit}."
        )
    single = dict(max_iter=steps, log_every=interval)
    npg = dict(eta=0.5, dual_step=0.02)
    optimistic = dict(max_iter=steps // 2, log_every=interval // 2, **npg)
    alm = dict(
        max_iter=steps // inner_steps,
        log_every=interval // inner_steps,
        eta=0.5,
        rho=0.2,
        inner_steps=inner_steps,
    )
    pg = dict(single, eta=1.0, dual_step=0.02)
    methods: list[Method] = [("PD-PG", lp.solve_pd_pg, pg)]
    methods += _normalized_controls(
        ("NPG-PD", lp.solve_npg_pd, single | npg),
        ("ALM-NPG", lp.solve_alm_npg, alm),
        ("Optimistic NPG-PD", lp.solve_optimistic_npg_pd, optimistic),
    )
    for name, anneal in (("Fixed entropy NPG", False), ("Annealed entropy NPG", True)):
        methods.append(
            (
                name,
                lp.solve_regularized,
                dict(**single, **npg, tau=0.001, entropy=True, anneal=anneal),
            )
        )
    return methods


def plateau_controls(method: Method, points: pd.DataFrame) -> list[Method]:
    """Vary step sizes only when a normalized run stalls above 0.1 pp."""
    name, solver, params = method
    if name not in ("NPG-PD normalized", "ALM-NPG normalized"):
        return []
    last = points.loc[points.variant == "last"].set_index("updates")
    if not {3000, 5000}.issubset(last.index):
        return []
    progress = abs(last.at[5000, "reward"] - last.at[3000, "reward"])
    if last.at[5000, "abs_reward_error"] <= 0.001 or progress >= 0.001:
        return []
    keys = ("eta", "dual_step" if solver is lp.solve_npg_pd else "rho")
    return [
        (f"{name} {key} x{factor}", solver, {**params, key: params[key] * factor})
        for key, factor in product(keys, (0.5, 2.0))
    ]


def _run_repeated(
    model: Model, budgets: np.ndarray, ref: SolverResult, method: Method, repeats: int
) -> tuple[pd.DataFrame, pd.DataFrame, SolverResult, dict[str, Any]]:
    """Retain the final deterministic run and median times at each checkpoint."""
    name, _, params = method
    optimum = float(model.reward @ ref.last_solution.edge_occupancy)
    clocks, runs = [], []
    keys = ["iteration", "variant"]
    for _ in range(repeats):
        start = perf_counter()
        result, rows, snapshots = run_benchmark_method(
            model,
            budgets,
            "LP",
            method,
            optimum,
            clinical_reference=ref.last_solution,
        )
        wall = perf_counter() - start
        runs.append({key: rows[-1][key] for key in TIMES} | dict(elapsed_s=wall))
        trace = pd.DataFrame(rows).set_index(keys)
        if clocks and not trace.index.equals(clocks[0].index):
            raise ValueError(f"{name}: checkpoint grids differ across repeats")
        clocks.append(trace[TIMES])

    trace[TIMES] = pd.concat(clocks).groupby(level=keys).median()
    trace = trace.reset_index()
    points = trace[
        [*keys, "method", "updates", "evaluations", "feasible", *TIMES]
    ].merge(pd.DataFrame(snapshots), on=keys)
    diagnostics = result.diagnostics | pd.DataFrame(runs).median().to_dict()
    print(
        f"{name}: {result.status}, {diagnostics['core_s']:.2f}s median core", flush=True
    )
    return (
        trace,
        points,
        result,
        dict(params=params, runs=runs, diagnostics=diagnostics, status=result.status),
    )


def _run_reference(
    model: Model, budgets: np.ndarray, repeats: int
) -> tuple[SolverResult, dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Time primal HiGHS separately from independent KKT/dual checks across repeats."""
    runs: list[dict[str, Any]] = []

    for _ in range(repeats):
        start = perf_counter()
        ref, reference, lp_summary = verify_lp_reference(model, budgets)
        elapsed = perf_counter() - start
        init_s = float(ref.diagnostics["primal_setup_s"])
        core_s = float(ref.diagnostics["primal_highs_s"])
        runs.append(
            dict(
                **{k: v for k, v in ref.diagnostics.items() if k.endswith("_s")},
                elapsed_s=elapsed,
                init_s=init_s,
                core_s=core_s,
                diagnostic_s=elapsed - init_s - core_s,
            )
        )
    ref.diagnostics.update(pd.DataFrame(runs).median().to_dict())
    lp_summary.update({key: ref.diagnostics[key] for key in TIMES})
    return ref, reference, lp_summary, runs


def _best_feasible_npg(
    model: Model,
    budgets: np.ndarray,
    trace: pd.DataFrame,
    npg_params: dict[str, dict[str, Any]],
) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    """Replay the highest-reward feasible logged NPG checkpoint."""
    candidates = trace.loc[trace.method.isin(npg_params) & trace.feasible]
    if candidates.empty:
        return None, None
    best = candidates.loc[candidates["reward"].idxmax()]
    method = best["method"]
    variant = best["variant"]
    step = int(best["iteration"])
    params: dict[str, Any] = dict(
        npg_params[method],
        max_iter=max(step, 1),
        log_every=max(step, 1),
        checkpoints=(step,),
    )
    result = lp.solve_npg_pd(model, budgets, **params)
    policy = (
        next(point for point in result.trace if point.iteration == step)
        .solutions[variant]
        .policy
    )
    evaluation = verify_checkpoint_policy(model, policy, best.to_dict())
    if np.max(evaluation.cost_returns - budgets) > FEASIBILITY_TOL:
        raise ValueError("Reconstructed NPG policy violates a budget")
    return policy, dict(
        algorithm=method + SUFFIX[variant],
        updates=step,
        reward=evaluation.reward_return,
        cost1=float(evaluation.cost_returns[0]),
        cost2=float(evaluation.cost_returns[1]),
        duality_gap=float(best["duality_gap"]),
    )


def run(
    ctx: typer.Context,
    out_dir: Path = Path("results"),
    iterations: Annotated[
        int, typer.Option(min=1, help="Maximum natural-gradient updates.")
    ] = 5000,
    inner_steps: PositiveIntOption = 5,
    admm_iterations: PositiveIntOption = 20_000,
    log_every: Annotated[
        int,
        typer.Option(
            min=1,
            help="Checkpoint interval in outer steps, or in evaluations with --evaluation-budget.",
        ),
    ] = 50,
    admm_log_every: PositiveIntOption = 50,
    repeats: PositiveIntOption = 3,
    budget_factor: BudgetFactorOption = 0.9,
    admm_penalty_scan: Annotated[
        bool,
        typer.Option(
            "--admm-penalty-scan",
            help="Run the supplemental six-point ADMM penalty comparison only.",
        ),
    ] = False,
    plot_only: PlotOnlyOption = False,
    evaluation_budget: Annotated[
        int | None,
        typer.Option(
            min=2,
            help="Run the matched policy-evaluation benchmark, including initialization.",
        ),
    ] = None,
) -> None:
    """Compare exact and iterative solvers under two clinical cost budgets."""
    opts: ModelOptions = ctx.obj
    out = out_dir
    if evaluation_budget is not None:
        out = out / "equal_evaluations"
    if evaluation_budget is not None and admm_penalty_scan:
        raise typer.BadParameter(
            "--evaluation-budget and --admm-penalty-scan select different benchmarks"
        )
    if plot_only:
        metadata = read_json(out / "benchmark.json")
        trace = pd.read_csv(out / "trace.csv")
        plot_benchmark(
            trace,
            metadata["reference"],
            out,
            phase_only=metadata["config"]["evaluation_budget"] is not None,
        )
        return

    if evaluation_budget is not None:
        methods = evaluation_methods(evaluation_budget, log_every, inner_steps)
        if opts.gamma != 1:
            raise typer.BadParameter("The matched entropy controls require --gamma 1")
    else:
        methods = benchmark_methods(iterations, inner_steps, admm_iterations)

    start = perf_counter()
    loaded = read_model(opts)
    model = (
        support_model(loaded.model) if evaluation_budget is not None else loaded.model
    )
    load_s = perf_counter() - start
    budgets = expert_budgets(model, budget_factor)
    out.mkdir(parents=True, exist_ok=True)
    if admm_penalty_scan:
        _admm_penalty_scan(model, budgets, admm_iterations).to_csv(
            out / "admm_penalty_probe.csv", index=False
        )
        write_json(
            out / "admm_penalty_config.json",
            run_config(
                opts, budget_factor=budget_factor, admm_iterations=admm_iterations
            ),
        )
        return

    ref, reference, lp_summary, lp_runs = _run_reference(model, budgets, repeats)
    audit: dict[str, Any] = dict(
        config=run_config(
            opts,
            out_dir=out_dir,
            iterations=iterations,
            inner_steps=inner_steps,
            admm_iterations=admm_iterations,
            log_every=log_every,
            admm_log_every=admm_log_every,
            repeats=repeats,
            budget_factor=budget_factor,
            admm_penalty_scan=admm_penalty_scan,
            evaluation_budget=evaluation_budget,
        ),
        budgets=budgets,
        reference=reference,
        model_load_s=load_s,
        model_matrix_s=loaded.matrix_s,
        platform=platform.platform(),
        lp_diagnostics=ref.diagnostics,
        lp_runs=lp_runs,
        methods={},
    )
    traces = []
    structures = [pd.DataFrame([lp_summary])]
    npg_params = {}
    policies = dict(
        states=model.edge_states,
        actions=model.edge_actions,
        lp=ref.last_solution.policy,
    )
    # Run supplementary controls only after all primary comparisons.
    controls: list[Method] = []
    for method in chain(methods, controls):
        name, solver, params = method
        if evaluation_budget is None:
            params["log_every"] = (
                admm_log_every if solver is lp.solve_admm else log_every
            )
        trace, points, result, stats = _run_repeated(
            model, budgets, ref, method, repeats
        )
        traces.append(trace)
        audit["methods"][name] = stats
        if evaluation_budget is not None:
            continue
        structures.append(points)
        policies.update(
            {name + SUFFIX[v]: sol.policy for v, sol in result.solutions.items()}
        )
        if solver is lp.solve_npg_pd:
            npg_params[name] = params
        if iterations == 5000:
            controls.extend(plateau_controls(method, points))

    trace = pd.concat(traces, ignore_index=True)
    if evaluation_budget is not None:
        grid = sorted({*range(1, evaluation_budget + 1, log_every), evaluation_budget})
        prices = [reference["lambda1"], reference["lambda2"]]
        evaluation_summary(trace, prices, grid).to_csv(out / "summary.csv", index=False)
        trace.to_csv(out / "trace.csv", index=False)
        write_json(out / "benchmark.json", audit)
    else:
        best, audit["best_feasible_npg"] = _best_feasible_npg(
            model, budgets, trace, npg_params
        )
        if best is not None:
            policies["best_feasible_npg"] = best
        summary = pd.concat(structures, ignore_index=True).rename(
            columns={"iteration": "iterations"}
        )
        summary["algorithm"] = summary.pop("method") + summary.pop("variant").map(
            SUFFIX
        )
        summary.to_csv(out / "structure.csv", index=False)
        write_benchmark(out, trace, audit, policies)
    plot_benchmark(trace, reference, out, phase_only=evaluation_budget is not None)
