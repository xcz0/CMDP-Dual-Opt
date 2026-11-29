"""Evaluate solver checkpoints, verify LP certificates and aggregate repeated timings."""

from dataclasses import dataclass
from statistics import median
from time import perf_counter
from typing import Any, TypedDict

import numpy as np
from scipy.special import rel_entr

from icu_sepsis_cmdp.mdp_ops import evaluate, fixed_price_dual
from icu_sepsis_cmdp.solvers import lp_exact, npg_pd


def summary_row(
    model, series, policy, ref, budgets, status, elapsed, iterations, evaluations
):
    evaluated = evaluate(model, policy)
    support = evaluated.edge_occupancy > 1e-9
    counts = np.bincount(model.states[support], minlength=model.n)
    extra = np.maximum(0, counts - 1)
    visited = ref.edge_occupancy > 0
    ref_weight = (
        np.bincount(model.states, ref.edge_occupancy)[model.states[visited]]
        / ref.edge_occupancy.sum()
    )
    kl = np.sum(ref_weight * rel_entr(ref.policy[visited], policy[visited]))
    j, c1, c2 = evaluated.returns
    return dict(
        series=series,
        status=status,
        iterations=iterations,
        evaluations=evaluations,
        elapsed_s=elapsed,
        reward=j,
        cost1=c1,
        cost2=c2,
        violation1=c1 - budgets[0],
        violation2=c2 - budgets[1],
        abs_reward_error=abs(j - model.r @ ref.edge_occupancy),
        randomized_states=np.count_nonzero(extra),
        extra_actions=extra.sum(),
        kl_lp_to_policy=kl,
        flow_residual=np.max(abs(model.B @ evaluated.edge_occupancy - model.d0)),
    )


TIMES = ("init_s", "core_s", "diagnostic_s", "elapsed_s")
VARIANTS = {"last": "", "avg": " mean", "tail": " tail"}
METRICS = ("reward", "cost1", "cost2")
FEAS_TOL = 1e-8


@dataclass(frozen=True)
class PolicySeries:
    method: str
    variant: str = "last"

    @property
    def label(self) -> str:
        return self.method + VARIANTS[self.variant]


class CheckpointRow(TypedDict):
    series: PolicySeries
    iteration: int
    updates: int
    reward: float
    cost1: float
    cost2: float
    feasible: bool
    duality_gap: float
    dual_suboptimality: float
    evaluations: int
    core_s: float
    init_s: float
    elapsed_s: float
    diagnostic_s: float


def output_row(row):
    """Render the historic algorithm column at the serialization boundary."""
    output = {}
    for key, value in row.items():
        if key == "series":
            output["algorithm"] = value.label
        else:
            output[key] = value
    return output


def _checkpoint_rows(
    record, name, budgets, optimum, dual_value, prices, bellman_residual
) -> dict[str, CheckpointRow]:
    """Expand a solver record into one trace row per reported policy variant."""
    common = {
        key: value
        for key, value in record.items()
        if key != "elapsed" and not key.startswith(("avg_", "tail_"))
    }
    rows = {}
    for variant in VARIANTS:
        prefix = "" if variant == "last" else f"{variant}_"
        if prefix + "reward" not in record:
            continue
        reward, cost1, cost2 = (record[prefix + metric] for metric in METRICS)
        violation1, violation2 = cost1 - budgets[0], cost2 - budgets[1]
        rows[variant] = dict(
            common,
            series=PolicySeries(name, variant),
            reward=reward,
            cost1=cost1,
            cost2=cost2,
            violation1=violation1,
            violation2=violation2,
            feasible=bool(max(violation1, violation2) <= FEAS_TOL),
            dual_value=dual_value,
            duality_gap=dual_value - reward,
            dual_suboptimality=dual_value - optimum,
            dual_lambda1=prices[0],
            dual_lambda2=prices[1],
            bellman_residual=bellman_residual,
            elapsed_s=record["elapsed"],
        )
    return rows


def _checked_summary(model, policy, ref, budgets, status, row):
    """Re-evaluate the saved policy against the metrics recorded by the solver."""
    summary = summary_row(
        model,
        row["series"],
        policy,
        ref,
        budgets,
        status,
        0.0,
        row["iteration"],
        row["evaluations"],
    )
    actual = [summary[key] for key in METRICS]
    expected = [row[key] for key in METRICS]
    if not np.allclose(actual, expected, atol=1e-9, rtol=0):
        raise ValueError(
            f"Occupancy recovery disagrees at {row['series']} step {row['iteration']}"
        )
    summary.update(
        updates=row["updates"],
        duality_gap=row["dual_value"] - summary["reward"],
        feasible=row["feasible"],
    )
    return summary


def run_method(model, budgets, ref, name, solver, params):
    start = perf_counter()
    result = solver.solve(model, budgets, **params)
    optimum = float(model.r @ ref.edge_occupancy)
    rows: list[CheckpointRow] = []
    summaries, policies = {}, {}
    edges = None
    benchmark_diagnostic_s = 0.0
    for record in result.trace:
        tick = perf_counter()
        prices = np.maximum([record["lambda1"], record["lambda2"]], 0.0)
        upper, edges, residual = fixed_price_dual(model, budgets, prices, edges)
        if upper < optimum - 1e-9:
            raise ValueError(f"Dual value below reference at {name}: {upper}")

        iteration = record["iteration"]
        final = iteration == result.trace[-1]["iteration"]
        saved = result.checkpoints.get(iteration, {})
        if final and not saved:
            saved = {"last": result.policy}
        checkpoint = _checkpoint_rows(
            record, name, budgets, optimum, upper, prices, residual
        )
        for variant, row in checkpoint.items():
            if variant in saved:
                series = row["series"]
                summaries[series, iteration] = _checked_summary(
                    model, saved[variant], ref, budgets, result.status, row
                )
                if final:
                    policies[series] = saved[variant]

        benchmark_diagnostic_s += perf_counter() - tick
        for row in checkpoint.values():
            row["elapsed_s"] += benchmark_diagnostic_s
            row["diagnostic_s"] += benchmark_diagnostic_s
            summary = summaries.get((row["series"], iteration))
            if summary is not None:
                summary.update({key: row[key] for key in TIMES})
            rows.append(row)

    timing = {key: rows[-1][key] for key in TIMES}
    timing["elapsed_s"] = perf_counter() - start
    diagnostics = dict(result.diagnostics, **timing, status=result.status)
    return rows, list(summaries.values()), policies, diagnostics


def _median_times(records):
    return {key: median(record[key] for record in records) for key in TIMES}


def run_repeated(model, budgets, ref, name, solver, params, repeats):
    traces, summaries, timings = [], [], []
    for repeat in range(1, repeats + 1):
        trace, summary, policies, diagnostics = run_method(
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
    return trace, summary, policies, audit


def run_reference(model, budgets, repeats):
    """Time primal HiGHS separately from all independent reference checks."""
    runs = []
    for _ in range(repeats):
        start = perf_counter()
        ref = lp_exact.solve(model, budgets, verify_dual=True)
        if ref.status != "optimal":
            raise RuntimeError(f"Reference LP failed: {ref.status} {ref.diagnostics}")
        assert ref.budget_multipliers is not None
        for key in (
            "flow_residual",
            "budget_violation",
            "dual_violation",
            "duality_gap",
            "complementarity",
            "explicit_duality_gap",
        ):
            if not abs(ref.diagnostics[key]) <= 1e-7:
                raise ValueError(f"Reference LP fails {key}: {ref.diagnostics[key]}")
        upper, _, residual = fixed_price_dual(
            model, budgets, np.maximum(ref.budget_multipliers, 0)
        )
        reference = dict(
            reward=model.r @ ref.edge_occupancy,
            lambda1=ref.budget_multipliers[0],
            lambda2=ref.budget_multipliers[1],
            dual_value=upper,
            bellman_residual=residual,
        )
        if abs(upper - reference["reward"]) > 1e-8:
            raise ValueError("LP and fixed-price policy iteration disagree")
        lp = summary_row(
            model,
            PolicySeries("LP"),
            ref.policy,
            ref,
            budgets,
            ref.status,
            0.0,
            ref.diagnostics["primal_iterations"],
            0,
        )
        lp.update(
            feasible=max(lp["violation1"], lp["violation2"]) <= FEAS_TOL,
            duality_gap=upper - lp["reward"],
        )
        if (
            not lp["feasible"]
            or lp["extra_actions"] > 2
            or lp["abs_reward_error"] > 1e-7
        ):
            raise ValueError("LP policy recovery or support check failed")
        elapsed = perf_counter() - start
        init_s, core_s = (
            ref.diagnostics["primal_setup_s"],
            ref.diagnostics["primal_highs_s"],
        )
        runs.append(
            dict(
                ref.diagnostics,
                elapsed_s=elapsed,
                init_s=init_s,
                core_s=core_s,
                diagnostic_s=elapsed - init_s - core_s,
            )
        )
    for key in runs[0]:
        if key.endswith("_s"):
            ref.diagnostics[key] = median(run[key] for run in runs)
    lp.update({key: ref.diagnostics[key] for key in TIMES})
    return ref, reference, lp, runs


def best_feasible_npg(model, budgets, rows: list[CheckpointRow], npg_params):
    """Replay the best feasible logged NPG policy using its method and variant."""
    candidates = (
        row for row in rows if row["series"].method in npg_params and row["feasible"]
    )
    best = max(candidates, key=lambda row: row["reward"], default=None)
    if best is None:
        return None, None
    series, step = best["series"], best["iteration"]
    params: dict[str, Any] = dict(
        npg_params[series.method],
        max_iter=max(step, 1),
        log_every=max(step, 1),
        checkpoints=(step,),
    )
    result = npg_pd.solve(model, budgets, **params)
    policy = result.checkpoints[step][series.variant]
    evaluation = evaluate(model, policy)
    if max(evaluation.cost_returns - budgets) > FEAS_TOL or not np.allclose(
        evaluation.returns, [best[key] for key in METRICS], rtol=0, atol=1e-9
    ):
        raise ValueError(
            "Reconstructed best feasible NPG policy disagrees with its checkpoint"
        )
    return policy, dict(
        algorithm=series.label,
        updates=step,
        reward=evaluation.reward_return,
        cost1=evaluation.cost_returns[0],
        cost2=evaluation.cost_returns[1],
        duality_gap=best["duality_gap"],
    )
