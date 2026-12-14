"""Controlled last-iterate stability experiments on reachable positive-prior edges."""

from dataclasses import asdict
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
import pandas as pd
import typer
from joblib import Parallel, delayed, parallel_config
from scipy.special import entr

from icu_sepsis_cmdp._types import FloatArray
from icu_sepsis_cmdp.analysis.stability import Setting, equilibrium_spectra, settings
from icu_sepsis_cmdp.core import (
    Model,
    evaluate,
    expert_budgets,
    finite_kl_subgraph,
    support_model,
    trajectory_kl,
    trajectory_kl_dual,
)
from icu_sepsis_cmdp.plotting import plot_spectrum
from icu_sepsis_cmdp.solvers import (
    FEASIBILITY_TOL,
    SolverResult,
    certify_trace,
    exp,
    final_window_summary,
    lp,
)
from icu_sepsis_cmdp.solvers.exp.certificates import refine_prices
from icu_sepsis_cmdp.solvers.lp import regularized

from .common import (
    BudgetFactorOption,
    KlBudgetOption,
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

DEFAULT_OUT_DIR = Path("results/stability")
TAIL_FRACTION = 0.1


class RunOptions(TypedDict):
    max_iter: int
    log_every: int
    checkpoints: range
    eta: float
    dual_step: float


type CaseResult = tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]


def _inner_diagnostics(
    model: Model, limits: FloatArray, case: Setting, result: SolverResult
) -> list[dict[str, Any]]:
    """Price the actual post-update policy with the oracle at its generating prices."""
    anneal = case.family == "annealed"
    entropy = case.family in ("entropy", "annealed")
    diagnostics = []
    value = None
    sub_model = regularized.soft_model(model, case.tau, entropy)
    support = finite_kl_subgraph(sub_model)
    for point in result.trace:
        used = point.input_prices
        if used is None:
            if point.iteration != 0:
                raise ValueError("missing pre-update prices in stability checkpoint")
            used = np.zeros_like(point.prices)
        tau = (
            used[2]
            if case.family == "exp"
            else regularized.temperature(case.tau, max(0, point.iteration - 1), anneal)
        )
        if anneal:
            sub_model = regularized.soft_model(model, tau, entropy)
        solution = point.solutions["last"]
        dual = trajectory_kl_dual(
            sub_model,
            np.r_[limits[:2], 0.0],
            np.r_[used[:2], tau],
            value=value,
            support=support,
        )
        value = dual.value
        visits = np.bincount(
            model.edge_states, solution.edge_occupancy, minlength=model.n_states
        )
        bonus = (
            float(
                visits
                @ np.bincount(
                    model.edge_states, entr(solution.policy), minlength=model.n_states
                )
            )
            if entropy
            else -trajectory_kl(model, solution.edge_occupancy)
        )
        metrics = point.variants["last"]
        reward = metrics["reward"]
        costs = [metrics["cost1"], metrics["cost2"]]
        lagrangian = reward + used[:2] @ (limits[:2] - costs) + tau * bonus
        diagnostics.append(
            dict(
                method=case.method,
                iteration=point.iteration,
                input_lambda1=used[0],
                input_lambda2=used[1],
                temperature=tau,
                inner_gap=dual.objective - lagrangian,
                inner_bellman_residual=dual.bellman_residual,
                logit_retention=0.0
                if case.family == "exact_kl"
                else 1 / (1 + case.eta * tau),
            )
        )
    return diagnostics


def run_case(
    model: Model,
    limits: FloatArray,
    optimum: float,
    case: Setting,
    iterations: int,
    log_every: int,
) -> CaseResult:
    checkpoints = range(0, iterations + 1, log_every)
    common = RunOptions(
        max_iter=iterations,
        log_every=log_every,
        checkpoints=checkpoints,
        eta=case.eta,
        dual_step=case.dual_step,
    )
    entropy = case.family in ("entropy", "annealed")
    anneal = case.family == "annealed"
    problem = "EXP" if case.family == "exp" else "LP"
    if case.family == "lp":
        result = lp.solve_npg_pd(model, limits[:2], **common)
    elif case.family == "exp":
        result = exp.solve_npg_pd(
            model, limits[:2], kl_budget=limits[2], kl_step=case.kl_step, **common
        )
    else:
        result = regularized.solve(
            model,
            limits[:2],
            tau=case.tau,
            entropy=entropy,
            anneal=anneal,
            exact_inner=case.family == "exact_kl",
            **common,
        )
    rows = certify_trace(
        model,
        result,
        problem=problem,
        method=case.method,
        limits=limits if problem == "EXP" else limits[:2],
        optimum=optimum,
    )
    diagnostics = _inner_diagnostics(model, limits, case, result)
    tail = final_window_summary(rows, problem=problem, fraction=TAIL_FRACTION)
    last = next(r for r in reversed(rows) if r["variant"] == "last")
    summary = dict(
        method=case.method,
        **asdict(case),
        first_iteration=tail["first_iteration"],
        checkpoints=tail["checkpoints"],
        reward=last["reward"],
        feasible=last["feasible"],
        final_inner_gap=diagnostics[-1]["inner_gap"],
    )
    for idx, name in enumerate(("sofa", "dose", "kl")[: len(tail["max_excess"])]):
        summary[f"{name}_peak_to_peak"] = tail["peak_to_peak"][idx]
        summary[f"{name}_max_excess"] = tail["max_excess"][idx]
    print(
        f"{case.method}: dose peak-to-peak {summary['dose_peak_to_peak']:.4g}",
        flush=True,
    )
    return rows, diagnostics, summary


def run(
    ctx: typer.Context,
    out_dir: Path = DEFAULT_OUT_DIR,
    budget_factor: BudgetFactorOption = 0.9,
    kl_budget: KlBudgetOption = 1.0,
    iterations: PositiveIntOption = 5000,
    log_every: PositiveIntOption = 50,
    jobs: PositiveIntOption = 1,
    plot_only: PlotOnlyOption = False,
) -> None:
    """Compare matched LP, entropy, fixed KL, and learned KL updates and their local spectra."""
    opts: ModelOptions = ctx.obj

    if plot_only:
        plot_spectrum(pd.read_csv(out_dir / "spectrum.csv"), out_dir)
        return
    require_undiscounted(opts.gamma)
    model = support_model(read_model(opts).model)
    limits = np.r_[expert_budgets(model, budget_factor), kl_budget]
    clinical = lp.solve_exact(model, limits[:2])
    conic = exp.solve_exact(model, limits[:2], kl_budget=kl_budget)
    if (
        clinical.status != "optimal"
        or conic.status != "optimal"
        or conic.budget_multipliers is None
    ):
        raise ValueError(
            f"matched reference unavailable: LP {clinical.status}, EXP {conic.status}"
        )
    ref = refine_prices(
        model, limits[:2], kl_budget=kl_budget, initial_prices=conic.budget_multipliers
    )
    if (
        ref.status != "optimal"
        or ref.budget_multipliers is None
        or ref.budget_multipliers[2] <= 1e-8
    ):
        raise ValueError(
            "matched-temperature experiment requires a certified positive EXP equilibrium"
        )
    cases = settings(float(ref.budget_multipliers[2]))
    rewards = [
        evaluate(model, sol.last_solution.policy).reward_return
        for sol in (clinical, ref)
    ]
    write_json(
        out_dir / "config.json",
        run_config(
            opts,
            with_clarabel=True,
            out_dir=out_dir,
            budgets=limits,
            budget_factor=budget_factor,
            kl_budget=kl_budget,
            anneal_steps=regularized.ANNEAL_STEPS,
            tail_fraction=TAIL_FRACTION,
            feasibility_tolerance=FEASIBILITY_TOL,
            iterations=iterations,
            log_every=log_every,
            jobs=jobs,
            states=model.n_states,
            edges=model.n_edges,
            lp_prices=clinical.budget_multipliers,
            exp_prices=ref.budget_multipliers,
            reference_rewards=rewards,
            settings=[asdict(c) for c in cases],
        ),
    )
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=min(jobs, len(cases)))(
            delayed(run_case)(
                model, limits, rewards[int(c.family == "exp")], c, iterations, log_every
            )
            for c in cases
        )
    runs = cast(list[CaseResult], results)
    write_trace(out_dir / "trace.csv", [r for rows, _, _ in runs for r in rows])
    write_csv(
        out_dir / "mechanisms.csv",
        [r for _, diagnostics, _ in runs for r in diagnostics],
    )
    write_csv(out_dir / "tail.csv", [summary for _, _, summary in runs])
    spectra = equilibrium_spectra(model, limits, clinical, ref, cases, iterations)
    write_csv(out_dir / "spectrum.csv", spectra)
    plot_spectrum(pd.read_csv(out_dir / "spectrum.csv"), out_dir)
