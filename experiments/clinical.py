"""Compare exact and iterative solvers under two expected cumulative cost budgets."""

from collections import deque
from collections.abc import Callable, Sequence
from math import lcm
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer

from icu_sepsis_cmdp.analysis import lp_policy_metrics, verify_lp_reference
from icu_sepsis_cmdp.analysis.clinical import evaluation_summary
from icu_sepsis_cmdp.core import Model, evaluate, expert_budgets
from icu_sepsis_cmdp.plotting import plot_benchmark, plot_dual_phase
from icu_sepsis_cmdp.solvers import (
    FEASIBILITY_TOL,
    METRICS,
    TIMING_FIELDS,
    Checkpoint,
    SolverResult,
    archive_label,
    certify_trace,
    verify_checkpoint_policy,
)
from icu_sepsis_cmdp.solvers import lp as lp_solvers
from icu_sepsis_cmdp.solvers.lp.regularized import support_model

from .common import (
    BudgetFactorOption,
    ModelOptions,
    PlotOnlyOption,
    PositiveIntOption,
    read_json,
    read_model,
    read_trace,
    run_config,
    trace_frame,
    write_csv,
    write_json,
    write_npz,
    write_trace,
)

ADMM_PENALTY_GRID = (
    (1.0, 4.0),
    (1.0, 0.25),
    (1.6, 4.0),
    (1.6, 0.25),
    (1.0, 2.0),
    (1.0, 0.5),
)


def _admm_penalty_scan(
    model: Model, budgets: np.ndarray, limit: int
) -> list[dict[str, Any]]:
    """Run the supplemental six-point ADMM over-relaxation and penalty probe."""
    rows: list[dict[str, Any]] = []
    for alpha, rho in ADMM_PENALTY_GRID:
        result = lp_solvers.solve_admm(
            model,
            budgets,
            max_iter=limit,
            log_every=limit,
            alpha=alpha,
            rho=rho,
            tol=1e-9,
        )
        last = result.trace[-1]
        assert last.admm is not None
        cost1, cost2 = last.variants["last"].returns[1:]
        rows.append(
            dict(
                alpha=alpha,
                rho=rho,
                iterations=last.iteration,
                status=result.status,
                primal_residual=last.admm.primal_residual,
                dual_residual=last.admm.dual_residual,
                violation1=float(cost1 - budgets[0]),
                violation2=float(cost2 - budgets[1]),
            )
        )
    return rows


def benchmark_methods(
    *,
    iterations: int,
    inner_steps: int,
    admm_iterations: int,
) -> list[tuple[str, Callable[..., SolverResult], dict[str, Any]]]:
    """Build the nine iterative LP solver configurations for the clinical benchmark."""
    methods: list[tuple[str, Callable[..., SolverResult], dict[str, Any]]] = [
        (
            "PD-PG",
            lp_solvers.solve_pd_pg,
            dict(max_iter=min(600, iterations), eta=1.0, dual_step=0.02),
        )
    ]
    milestones = sorted({k for k in (600, 3000, iterations) if k <= iterations})
    for normalize in (False, True):
        label = " normalized" if normalize else ""
        methods.append(
            (
                "NPG-PD" + label,
                lp_solvers.solve_npg_pd,
                dict(
                    max_iter=iterations,
                    eta=0.5,
                    dual_step=0.02,
                    normalize=normalize,
                    checkpoints=milestones,
                ),
            )
        )
        methods.append(
            (
                "ALM-NPG" + label,
                lp_solvers.solve_alm_npg,
                dict(
                    max_iter=(iterations + inner_steps - 1) // inner_steps,
                    eta=0.5,
                    rho=0.2,
                    inner_steps=inner_steps,
                    normalize=normalize,
                    checkpoints=sorted(
                        {(k + inner_steps - 1) // inner_steps for k in milestones}
                    ),
                ),
            )
        )
    for label, rho, alpha, adaptive in (
        ("ADMM", 1.0, 1.0, False),
        ("ADMM relaxed", 1.0, 1.6, False),
        ("ADMM adaptive", 1.0, 1.6, True),
        ("ADMM rho=4", 4.0, 1.0, False),
    ):
        methods.append(
            (
                label,
                lp_solvers.solve_admm,
                dict(
                    max_iter=admm_iterations,
                    rho=rho,
                    tol=1e-9,
                    alpha=alpha,
                    adaptive=adaptive,
                ),
            )
        )
    return methods


def evaluation_methods(
    budget: int, interval: int, inner_steps: int
) -> list[tuple[str, Callable[..., SolverResult], dict[str, Any]]]:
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
    methods: list[tuple[str, Callable[..., SolverResult], dict[str, Any]]] = [
        ("PD-PG", lp_solvers.solve_pd_pg, dict(**single, eta=1.0, dual_step=0.02))
    ]
    for normalize in (False, True):
        suffix = " normalized" if normalize else ""
        methods.extend(
            [
                (
                    "NPG-PD" + suffix,
                    lp_solvers.solve_npg_pd,
                    dict(**single, **npg, normalize=normalize),
                ),
                (
                    "ALM-NPG" + suffix,
                    lp_solvers.solve_alm_npg,
                    dict(
                        max_iter=steps // inner_steps,
                        log_every=interval // inner_steps,
                        eta=0.5,
                        rho=0.2,
                        inner_steps=inner_steps,
                        normalize=normalize,
                    ),
                ),
                (
                    "Optimistic NPG-PD" + suffix,
                    lp_solvers.solve_optimistic_npg_pd,
                    dict(
                        max_iter=steps // 2,
                        log_every=interval // 2,
                        **npg,
                        normalize=normalize,
                    ),
                ),
            ]
        )
    for name, anneal in (("Fixed entropy NPG", False), ("Annealed entropy NPG", True)):
        methods.append(
            (
                name,
                lp_solvers.solve_regularized,
                dict(**single, **npg, tau=0.001, entropy=True, anneal=anneal),
            )
        )
    return methods


def plateau_controls(
    name: str,
    solver: Callable[..., SolverResult],
    params: dict[str, Any],
    points: Sequence[dict[str, Any]],
) -> list[tuple[str, Callable[..., SolverResult], dict[str, Any]]]:
    """Vary step size by 0.5x and 2x only when normalized runs stall above 0.1 pp."""
    if name not in ("NPG-PD normalized", "ALM-NPG normalized"):
        return []
    last = {
        int(row["updates"]): row
        for row in points
        if row["method"] == name and row["variant"] == "last"
    }
    if 3000 not in last or 5000 not in last:
        return []
    progress = abs(float(last[5000]["reward"]) - float(last[3000]["reward"]))
    if float(last[5000]["abs_reward_error"]) <= 0.001 or progress >= 0.001:
        return []
    controls: list[tuple[str, Callable[..., SolverResult], dict[str, Any]]] = []
    for key in ("eta", "dual_step" if solver is lp_solvers.solve_npg_pd else "rho"):
        for factor in (0.5, 2.0):
            controls.append(
                (
                    f"{name} {key} x{factor}",
                    solver,
                    {**params, key: params[key] * factor},
                )
            )
    return controls


def _median_times(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    return {key: float(median(float(r[key]) for r in records)) for key in TIMING_FIELDS}


def _run_method(
    model: Model,
    budgets: np.ndarray,
    ref: SolverResult,
    name: str,
    solver: Callable[..., SolverResult],
    params: dict[str, Any],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, np.ndarray],
    dict[str, Any],
]:
    start = perf_counter()
    result: SolverResult = solver(model, budgets, **params)
    reference_solution = ref.solutions["last"]
    optimum = float(model.r @ reference_solution.edge_occupancy)
    summaries: dict[tuple[str, int], dict[str, Any]] = {}
    policies: dict[str, np.ndarray] = {}

    def on_checkpoint(
        point: Checkpoint,
        is_final: bool,
        expanded: list[dict[str, Any]],
    ) -> None:
        for row in expanded:
            variant = str(row["variant"])
            if variant not in point.solutions:
                continue
            policy = point.solutions[variant].policy
            verify_checkpoint_policy(model, policy, row, problem="LP")
            summary = lp_policy_metrics(model, policy, reference_solution, budgets)
            summary.update(
                method=row["method"],
                variant=variant,
                status=result.status,
                iterations=point.iteration,
                evaluations=row["evaluations"],
                updates=row["updates"],
                duality_gap=float(row["dual_value"]) - float(summary["reward"]),
                feasible=row["feasible"],
            )
            summaries[variant, point.iteration] = summary
            if is_final:
                policies[archive_label(name, variant)] = policy

    rows = certify_trace(
        model,
        result,
        problem="LP",
        method=name,
        limits=budgets,
        optimum=optimum,
        on_checkpoint=on_checkpoint,
        include_diagnostic_time=True,
    )
    for row in rows:
        summary = summaries.get((str(row["variant"]), int(row["iteration"])))
        if summary is not None:
            summary.update({key: row[key] for key in TIMING_FIELDS})

    timing = {key: float(rows[-1][key]) for key in TIMING_FIELDS}
    timing["elapsed_s"] = perf_counter() - start
    diagnostics = dict(result.diagnostics, **timing, status=result.status)
    return rows, list(summaries.values()), policies, diagnostics


def _run_repeated(
    model: Model,
    budgets: np.ndarray,
    ref: SolverResult,
    name: str,
    solver: Callable[..., SolverResult],
    params: dict[str, Any],
    repeats: int,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, np.ndarray],
    dict[str, Any],
]:
    traces: list[list[dict[str, Any]]] = []
    summaries: list[list[dict[str, Any]]] = []
    timings: list[dict[str, Any]] = []
    policies: dict[str, np.ndarray] = {}
    diagnostics: dict[str, Any] = {}

    for repeat in range(1, repeats + 1):
        trace, summary, policies, diagnostics = _run_method(
            model, budgets, ref, name, solver, params
        )
        traces.append(trace)
        summaries.append(summary)
        timings.append(diagnostics)
        print(
            f"{name} {repeat}/{repeats}: {diagnostics['status']}, "
            f"{diagnostics['core_s']:.2f}s core",
            flush=True,
        )

    for runs in (traces, summaries):
        for corresponding_rows in zip(*runs, strict=True):
            corresponding_rows[-1].update(_median_times(corresponding_rows))
    audit = dict(
        params=params,
        runs=timings,
        diagnostics=dict(diagnostics, **_median_times(timings)),
    )
    return traces[-1], summaries[-1], policies, audit


def _run_reference(
    model: Model, budgets: np.ndarray, repeats: int
) -> tuple[SolverResult, dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Time primal HiGHS separately from independent KKT/dual checks across repeats."""
    runs: list[dict[str, Any]] = []
    ref: SolverResult | None = None
    reference: dict[str, Any] = {}
    lp_summary: dict[str, Any] = {}

    for _ in range(repeats):
        start = perf_counter()
        ref, reference, lp_summary = verify_lp_reference(model, budgets)
        elapsed = perf_counter() - start
        init_s = float(ref.diagnostics["primal_setup_s"])
        core_s = float(ref.diagnostics["primal_highs_s"])
        runs.append(
            dict(
                ref.diagnostics,
                elapsed_s=elapsed,
                init_s=init_s,
                core_s=core_s,
                diagnostic_s=elapsed - init_s - core_s,
            )
        )
    assert ref is not None
    for key in runs[0]:
        if key.endswith("_s"):
            ref.diagnostics[key] = float(median(float(run[key]) for run in runs))
    lp_summary.update({key: ref.diagnostics[key] for key in TIMING_FIELDS})
    return ref, reference, lp_summary, runs


def _best_feasible_npg(
    model: Model,
    budgets: np.ndarray,
    trace: pd.DataFrame,
    npg_params: dict[str, dict[str, Any]],
) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    """Replay the highest-reward feasible logged NPG checkpoint."""
    if trace.empty or not npg_params:
        return None, None
    feasible = trace["feasible"]
    candidates = trace.loc[trace["method"].isin(npg_params) & feasible]
    if candidates.empty:
        return None, None
    best = candidates.loc[candidates["reward"].idxmax()]
    method = str(best["method"])
    variant = str(best["variant"])
    step = int(best["iteration"])
    params: dict[str, Any] = dict(
        npg_params[method],
        max_iter=max(step, 1),
        log_every=max(step, 1),
        checkpoints=(step,),
    )
    result = lp_solvers.solve_npg_pd(model, budgets, **params)
    policy = (
        next(point for point in result.trace if point.iteration == step)
        .solutions[variant]
        .policy
    )
    evaluation = evaluate(model, policy)
    if float(
        np.max(evaluation.cost_returns - budgets)
    ) > FEASIBILITY_TOL or not np.allclose(
        evaluation.returns, [float(best[key]) for key in METRICS], rtol=0, atol=1e-9
    ):
        raise ValueError(
            "Reconstructed best feasible NPG policy disagrees with its checkpoint"
        )
    return policy, dict(
        algorithm=archive_label(method, variant),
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
        trace = read_trace(out / "trace.csv")
        if metadata["config"]["evaluation_budget"] is not None:
            plot_dual_phase(trace, metadata["reference"], out)
        else:
            plot_benchmark(trace, metadata["reference"], out)
        return

    if evaluation_budget is not None:
        methods = evaluation_methods(evaluation_budget, log_every, inner_steps)
        if opts.gamma != 1:
            raise typer.BadParameter("The matched entropy controls require --gamma 1")
    else:
        methods = benchmark_methods(
            iterations=iterations,
            inner_steps=inner_steps,
            admm_iterations=admm_iterations,
        )

    start = perf_counter()
    loaded = read_model(opts)
    model = (
        support_model(loaded.model) if evaluation_budget is not None else loaded.model
    )
    load_s = perf_counter() - start
    budgets = expert_budgets(model, budget_factor)
    if admm_penalty_scan:
        write_csv(
            out / "admm_penalty_probe.csv",
            _admm_penalty_scan(model, budgets, admm_iterations),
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
        model_matrix_s=loaded.audit["model_matrix_s"],
        platform=platform.platform(),
        blas_threads=os.getenv("OPENBLAS_NUM_THREADS"),
        lp_diagnostics=ref.diagnostics,
        lp_runs=lp_runs,
        methods={},
    )
    rows: list[dict[str, Any]] = []
    if evaluation_budget is not None:
        grid = sorted({*range(1, evaluation_budget + 1, log_every), evaluation_budget})
        ref_prices = [reference["lambda1"], reference["lambda2"]]
        matched_summary = []
        for name, solver, params in methods:
            trace, _, _, stats = _run_repeated(
                model, budgets, ref, name, solver, params, repeats
            )
            audit["methods"][name] = stats
            rows.extend(trace)
            matched_summary.append(evaluation_summary(trace, ref_prices, grid))
        write_trace(out / "trace.csv", rows)
        write_csv(out / "summary.csv", matched_summary)
        write_json(out / "benchmark.json", audit)
        plot_dual_phase(trace_frame(rows), reference, out)
        return

    summary: list[dict[str, Any]] = [lp_summary]
    npg_params: dict[str, dict[str, Any]] = {}
    policies: dict[str, Any] = dict(
        states=model.states, actions=model.actions, lp=ref.solutions["last"].policy
    )
    pending_methods = deque(methods)
    while pending_methods:
        name, solver, params = pending_methods.popleft()
        params["log_every"] = (
            admm_log_every if solver is lp_solvers.solve_admm else log_every
        )
        trace, points, saved, stats = _run_repeated(
            model, budgets, ref, name, solver, params, repeats
        )
        rows.extend(trace)
        summary.extend(points)
        policies.update(saved)
        if solver is lp_solvers.solve_npg_pd:
            npg_params[name] = params
        audit["methods"][name] = stats
        if iterations == 5000:
            pending_methods.extend(plateau_controls(name, solver, params, points))

    trace_df = trace_frame(rows)
    best, audit["best_feasible_npg"] = _best_feasible_npg(
        model, budgets, trace_df, npg_params
    )
    if best is not None:
        policies["best_feasible_npg"] = best

    write_trace(out / "trace.csv", trace_df)
    summary_df = pd.DataFrame(summary)
    summary_df["algorithm"] = [
        archive_label(str(m), str(v))
        for m, v in zip(summary_df["method"], summary_df["variant"], strict=True)
    ]
    summary_df = summary_df.drop(columns=["method", "variant"])
    write_csv(out / "structure.csv", summary_df)
    write_json(out / "benchmark.json", audit)
    write_npz(out / "policies.npz", policies)
    plot_benchmark(trace_df, reference, out)
