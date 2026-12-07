"""Compare exact and iterative solvers under two expected cumulative cost budgets."""

import argparse
import os
import platform
from collections import deque
from collections.abc import Callable, Sequence
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from icu_sepsis_cmdp.analysis import lp_policy_metrics, verify_lp_reference
from icu_sepsis_cmdp.core import Model, evaluate, expert_budgets
from icu_sepsis_cmdp.plotting import plot_benchmark
from icu_sepsis_cmdp.solvers import (
    FEASIBILITY_TOL,
    METRICS,
    TIMING_FIELDS,
    TRACE_COLUMNS,
    Checkpoint,
    SolverResult,
    archive_label,
    certify_trace,
    verify_checkpoint_policy,
)
from icu_sepsis_cmdp.solvers import lp as lp_solvers

from . import (
    CommandSpec,
    add_budget_factor,
    positive_int,
    read_csv,
    read_json,
    read_model,
    run_config,
    run_standalone,
    to_dataframe,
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


def admm_penalty_scan(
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
    args: argparse.Namespace,
) -> list[tuple[str, Callable[..., SolverResult], dict[str, Any]]]:
    """Build the nine iterative LP solver configurations for the clinical benchmark."""
    methods: list[tuple[str, Callable[..., SolverResult], dict[str, Any]]] = [
        (
            "PD-PG",
            lp_solvers.solve_pd_pg,
            dict(max_iter=min(600, args.iterations), eta=1.0, dual_step=0.02),
        )
    ]
    milestones = sorted(
        {k for k in (600, 3000, args.iterations) if k <= args.iterations}
    )
    for normalize in (False, True):
        label = " normalized" if normalize else ""
        methods.append(
            (
                "NPG-PD" + label,
                lp_solvers.solve_npg_pd,
                dict(
                    max_iter=args.iterations,
                    eta=0.5,
                    dual_step=0.02,
                    normalize=normalize,
                    checkpoints=milestones,
                ),
            )
        )
        inner = args.inner_steps
        methods.append(
            (
                "ALM-NPG" + label,
                lp_solvers.solve_alm_npg,
                dict(
                    max_iter=(args.iterations + inner - 1) // inner,
                    eta=0.5,
                    rho=0.2,
                    inner_steps=inner,
                    normalize=normalize,
                    checkpoints=sorted({(k + inner - 1) // inner for k in milestones}),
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
                    max_iter=args.admm_iterations,
                    rho=rho,
                    tol=1e-9,
                    alpha=alpha,
                    adaptive=adaptive,
                ),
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
    feasible = trace["feasible"].fillna(False).astype(bool)
    candidates = trace.loc[trace["method"].isin(npg_params) & feasible]
    if candidates.empty:
        return None, None
    best = candidates.loc[candidates["reward"].astype(float).idxmax()]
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


def add_arguments(cli: argparse.ArgumentParser) -> None:
    cli.add_argument(
        "--iterations",
        type=positive_int,
        default=5000,
        help="Maximum natural-gradient updates",
    )
    cli.add_argument("--inner-steps", type=positive_int, default=5)
    cli.add_argument("--admm-iterations", type=positive_int, default=20_000)
    cli.add_argument(
        "--log-every",
        type=positive_int,
        default=50,
        help="Checkpoint interval in outer steps",
    )
    cli.add_argument("--admm-log-every", type=positive_int, default=50)
    cli.add_argument("--repeats", type=positive_int, default=3)
    add_budget_factor(cli)
    cli.add_argument(
        "--admm-penalty-scan",
        action="store_true",
        help="Run the supplemental six-point ADMM penalty comparison only",
    )
    cli.add_argument("--plot-only", action="store_true")


def run(args: argparse.Namespace, _cli: argparse.ArgumentParser) -> None:
    out = args.out_dir
    if args.plot_only:
        ref_meta = read_json(out / "benchmark.json")["reference"]
        plot_benchmark(read_csv(out / "trace.csv"), ref_meta, out)
        return

    start = perf_counter()
    loaded = read_model(args)
    model = loaded.model
    load_s = perf_counter() - start
    budgets = expert_budgets(model, args.budget_factor)
    if args.admm_penalty_scan:
        write_csv(
            out / "admm_penalty_probe.csv",
            admm_penalty_scan(model, budgets, args.admm_iterations),
        )
        return

    ref, reference, lp_summary, lp_runs = _run_reference(model, budgets, args.repeats)
    audit: dict[str, Any] = dict(
        config=run_config(args),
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
    summary: list[dict[str, Any]] = [lp_summary]
    npg_params: dict[str, dict[str, Any]] = {}
    policies: dict[str, Any] = dict(
        states=model.states, actions=model.actions, lp=ref.solutions["last"].policy
    )
    pending_methods = deque(benchmark_methods(args))
    while pending_methods:
        name, solver, params = pending_methods.popleft()
        params["log_every"] = (
            args.admm_log_every if solver is lp_solvers.solve_admm else args.log_every
        )
        trace, points, saved, stats = _run_repeated(
            model, budgets, ref, name, solver, params, args.repeats
        )
        rows.extend(trace)
        summary.extend(points)
        policies.update(saved)
        if solver is lp_solvers.solve_npg_pd:
            npg_params[name] = params
        audit["methods"][name] = stats
        if args.iterations == 5000:
            pending_methods.extend(plateau_controls(name, solver, params, points))

    trace_df = to_dataframe(rows, columns=TRACE_COLUMNS)
    best, audit["best_feasible_npg"] = _best_feasible_npg(
        model, budgets, trace_df, npg_params
    )
    if best is not None:
        policies["best_feasible_npg"] = best

    write_trace(out / "trace.csv", trace_df)
    summary_df = to_dataframe(summary)
    summary_df["algorithm"] = [
        archive_label(str(m), str(v))
        for m, v in zip(summary_df["method"], summary_df["variant"], strict=True)
    ]
    summary_df = summary_df.drop(columns=["method", "variant"])
    write_csv(out / "structure.csv", summary_df)
    write_json(out / "benchmark.json", audit)
    write_npz(out / "policies.npz", policies)
    plot_benchmark(trace_df, reference, out)


SPEC = CommandSpec(
    name="clinical",
    help="Compare exact and iterative solvers under two clinical cost budgets.",
    add_arguments=add_arguments,
    run=run,
)

if __name__ == "__main__":
    run_standalone(SPEC)
