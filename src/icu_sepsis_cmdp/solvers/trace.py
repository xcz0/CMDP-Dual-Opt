"""Unified LP and EXP checkpoint expansion, dual certification, and trace helpers."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from time import perf_counter
from typing import Any

import numpy as np

from .._types import ArrayLike, FloatArray, IntArray
from ..core import (
    Evaluation,
    Model,
    evaluate,
    finite_kl_subgraph,
    fixed_price_dual,
    trajectory_kl,
    trajectory_kl_dual,
)
from .base import SolverResult

FEASIBILITY_TOL = 1e-8
METRICS = ("reward", "cost1", "cost2")
TIMING_FIELDS = ("init_s", "core_s", "diagnostic_s", "elapsed_s")
VARIANT_SUFFIXES: dict[str, str] = {"last": "", "avg": " mean", "tail": " tail"}

TRACE_COLUMNS = (
    "problem",
    "method",
    "variant",
    "iteration",
    "updates",
    "evaluations",
    "reward",
    "reward_error",
    "cost1",
    "cost2",
    "trajectory_kl",
    "violation1",
    "violation2",
    "violation_kl",
    "feasible",
    "lambda1",
    "lambda2",
    "tau",
    "dual_lambda1",
    "dual_lambda2",
    "dual_tau",
    "dual_value",
    "duality_gap",
    "dual_suboptimality",
    "bellman_residual",
    "rho",
    "primal_residual",
    "dual_residual",
    "elapsed_s",
    "init_s",
    "core_s",
    "diagnostic_s",
)

CheckpointHook = Callable[
    [int, bool, dict[str, FloatArray], list[dict[str, Any]]], None
]


def archive_label(method: str, variant: str) -> str:
    """Format a solver method and iterate variant into the archive/table label."""
    if variant not in VARIANT_SUFFIXES:
        raise ValueError(f"unknown iterate variant: {variant!r}")
    return method + VARIANT_SUFFIXES[variant]


def checkpoint_rows(
    record: Mapping[str, Any],
    *,
    problem: str,
    method: str,
    limits: ArrayLike,
    optimum: float,
    dual_value: float,
    bellman_residual: float,
) -> list[dict[str, Any]]:
    """Expand one solver checkpoint into 32-column trace rows across saved variants."""
    if problem not in ("LP", "EXP"):
        raise ValueError(f"unsupported problem type: {problem!r}")
    limit_arr = np.asarray(limits, dtype=float)
    common: dict[str, Any] = {
        key: record[key]
        for key in (
            "iteration",
            "updates",
            "evaluations",
            "init_s",
            "core_s",
            "diagnostic_s",
            "lambda1",
            "lambda2",
            "rho",
            "primal_residual",
            "dual_residual",
        )
        if key in record
    }
    common.update(
        problem=problem,
        method=method,
        elapsed_s=float(record["elapsed"]),
        dual_lambda1=max(float(record["lambda1"]), 0.0),
        dual_lambda2=max(float(record["lambda2"]), 0.0),
        dual_value=dual_value,
        dual_suboptimality=dual_value - optimum,
        bellman_residual=bellman_residual,
    )
    if problem == "EXP":
        tau = float(record["tau"])
        common.update(tau=tau, dual_tau=max(tau, 0.0))

    expanded: list[dict[str, Any]] = []
    for variant, prefix in (("last", ""), ("avg", "avg_"), ("tail", "tail_")):
        if prefix + "reward" not in record:
            continue
        reward, cost1, cost2 = (float(record[prefix + field]) for field in METRICS)
        costs = [cost1, cost2]
        row: dict[str, Any] = dict(
            common,
            variant=variant,
            reward=reward,
            reward_error=reward - optimum,
            duality_gap=dual_value - reward,
            cost1=cost1,
            cost2=cost2,
            violation1=cost1 - float(limit_arr[0]),
            violation2=cost2 - float(limit_arr[1]),
        )
        if problem == "EXP":
            kl = float(record[prefix + "trajectory_kl"])
            costs.append(kl)
            row.update(trajectory_kl=kl, violation_kl=kl - float(limit_arr[2]))
        row["feasible"] = bool(np.all(np.subtract(costs, limit_arr) <= FEASIBILITY_TOL))
        expanded.append(row)
    return expanded


def verify_checkpoint_policy(
    model: Model,
    policy: ArrayLike,
    row: Mapping[str, Any],
    *,
    problem: str = "LP",
) -> Evaluation:
    """Re-evaluate a recovered policy and check agreement with logged trace metrics."""
    evaluation = evaluate(model, policy)
    expected = [float(row[key]) for key in METRICS]
    if not np.allclose(evaluation.returns, expected, atol=1e-9, rtol=0):
        raise ValueError(
            f"Occupancy recovery disagrees at {row['method']} {row['variant']} "
            f"step {row['iteration']}"
        )
    if problem == "EXP":
        actual_kl = trajectory_kl(model, evaluation.edge_occupancy)
        if not np.isclose(actual_kl, float(row["trajectory_kl"]), atol=1e-9, rtol=0):
            raise ValueError(
                f"Trajectory KL disagrees at {row['method']} {row['variant']} "
                f"step {row['iteration']}"
            )
    return evaluation


def certify_trace(
    model: Model,
    result: SolverResult,
    *,
    problem: str,
    method: str,
    limits: ArrayLike,
    optimum: float,
    on_checkpoint: CheckpointHook | None = None,
    include_diagnostic_time: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate fixed-price Bellman dual bounds at every checkpoint in a solver trace."""
    if problem not in ("LP", "EXP"):
        raise ValueError(f"unsupported problem type: {problem!r}")
    limit_arr = np.asarray(limits, dtype=float)
    warm_edges: IntArray | None = None
    warm_value: FloatArray | None = None
    support = finite_kl_subgraph(model) if problem == "EXP" else None
    bound_tol = 1e-9 if problem == "LP" else FEASIBILITY_TOL

    rows: list[dict[str, Any]] = []
    extra_diagnostic_s = 0.0
    last_iteration = int(result.trace[-1]["iteration"]) if result.trace else -1

    for record in result.trace:
        tick = perf_counter()
        if problem == "EXP":
            prices = np.maximum(
                [record["lambda1"], record["lambda2"], record["tau"]], 0.0
            )
            dual = trajectory_kl_dual(
                model, limit_arr, prices, support=support, value=warm_value
            )
            upper, residual = dual.objective, dual.bellman_residual
            warm_value = dual.value
        else:
            prices = np.maximum([record["lambda1"], record["lambda2"]], 0.0)
            upper, warm_edges, residual = fixed_price_dual(
                model, limit_arr, prices, warm_edges
            )
        if upper < optimum - bound_tol:
            raise ValueError(
                f"{problem} {method}: Bellman bound {upper} below reference {optimum}"
            )

        iteration = int(record["iteration"])
        is_final = iteration == last_iteration
        saved = dict(result.checkpoints.get(iteration, {}))
        if is_final and not saved and result.policy is not None:
            saved = {"last": result.policy}

        expanded = checkpoint_rows(
            record,
            problem=problem,
            method=method,
            limits=limit_arr,
            optimum=optimum,
            dual_value=upper,
            bellman_residual=residual,
        )
        if on_checkpoint is not None:
            on_checkpoint(iteration, is_final, saved, expanded)

        extra_diagnostic_s += perf_counter() - tick
        if include_diagnostic_time:
            for row in expanded:
                row["elapsed_s"] = float(row["elapsed_s"]) + extra_diagnostic_s
                row["diagnostic_s"] = (
                    float(row.get("diagnostic_s", 0.0)) + extra_diagnostic_s
                )
        rows.extend(expanded)
    return rows


def final_window_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    problem: str,
    fraction: float = 0.1,
) -> dict[str, Any]:
    """Summarize budget excess and oscillation over the trailing last-iterate window."""
    if not np.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("fraction must lie in (0, 1]")
    last = [r for r in rows if r["variant"] == "last"]
    if not last:
        raise ValueError("trace contains no last-iterate rows")
    tail = last[-max(1, int(np.ceil(len(last) * fraction))) :]
    fields = ["violation1", "violation2"] + (
        ["violation_kl"] if problem == "EXP" else []
    )
    deviations = np.asarray([[float(r[k]) for k in fields] for r in tail], dtype=float)
    return {
        "first_iteration": int(tail[0]["iteration"]),
        "checkpoints": len(tail),
        "max_excess": np.maximum(0.0, deviations.max(axis=0)),
        "peak_to_peak": np.ptp(deviations, axis=0),
    }


def normalize_clinical_trace(
    rows: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Decode combined method/variant labels recorded by historic clinical traces."""
    normalized: list[dict[str, Any]] = []
    for raw in rows:
        row = dict(raw)
        if "algorithm" in row:
            label = str(row.pop("algorithm"))
            variant = "last"
            for suffix, key in ((" mean", "avg"), (" tail", "tail")):
                if label.endswith(suffix):
                    label, variant = label.removesuffix(suffix), key
                    break
            row.update(problem="LP", method=label, variant=variant)
        normalized.append(row)
    return normalized
