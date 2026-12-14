"""Unified LP and EXP checkpoint expansion, dual certification, and trace helpers."""

from collections.abc import Callable, Mapping, Sequence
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
from .base import Checkpoint, SolverResult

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

CheckpointHook = Callable[[Checkpoint, list[dict[str, Any]]], None]


def archive_label(method: str, variant: str) -> str:
    """Format a solver method and iterate variant into the archive/table label."""
    if variant not in VARIANT_SUFFIXES:
        raise ValueError(f"unknown iterate variant: {variant!r}")
    return method + VARIANT_SUFFIXES[variant]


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


def _price_certifier(
    model: Model, problem: str, limits: FloatArray
) -> Callable[[FloatArray], tuple[float, float]]:
    """Build one warm-started Bellman evaluator for a complete trace."""
    if problem == "LP":
        edges: IntArray | None = None

        def certify_lp(prices: FloatArray) -> tuple[float, float]:
            nonlocal edges
            dual = fixed_price_dual(model, limits, prices, edges)
            edges = dual.greedy_edges
            return dual.objective, dual.bellman_residual

        return certify_lp

    support = finite_kl_subgraph(model)
    value: FloatArray | None = None

    def certify_exp(prices: FloatArray) -> tuple[float, float]:
        nonlocal value
        dual = trajectory_kl_dual(model, limits, prices, support=support, value=value)
        value = dual.value
        return dual.objective, dual.bellman_residual

    return certify_exp


def _checkpoint_metrics(
    record: Checkpoint,
    problem: str,
    method: str,
    optimum: float,
    prices: FloatArray,
    upper: float,
    residual: float,
) -> dict[str, Any]:
    bound_tol = 1e-9 if problem == "LP" else FEASIBILITY_TOL
    if not np.isfinite(upper) or upper < optimum - bound_tol:
        raise ValueError(
            f"{problem} {method}: invalid Bellman bound {upper} for reference {optimum}"
        )
    price_fields = (
        ("lambda1", "lambda2", "tau") if problem == "EXP" else ("lambda1", "lambda2")
    )
    common = dict(
        problem=problem,
        method=method,
        iteration=record.iteration,
        updates=record.updates,
        evaluations=record.evaluations,
        dual_value=upper,
        dual_suboptimality=upper - optimum,
        bellman_residual=residual,
        **record.timing,
    )
    for key, raw, certified in zip(price_fields, record.prices, prices, strict=True):
        common[key] = float(raw)
        common[f"dual_{key}"] = float(certified)
    return common


def _variant_rows(
    record: Checkpoint, common: dict[str, Any], limits: FloatArray, optimum: float
) -> list[dict[str, Any]]:
    cost_fields = ("cost1", "cost2", "trajectory_kl")[: limits.size]
    violations = ("violation1", "violation2", "violation_kl")[: limits.size]
    expanded = []
    for variant, metrics in record.variants.items():
        excess = [metrics[key] for key in cost_fields] - limits
        expanded.append(
            dict(
                common,
                variant=variant,
                **metrics,
                reward_error=metrics["reward"] - optimum,
                duality_gap=common["dual_value"] - metrics["reward"],
                feasible=bool(np.all(excess <= FEASIBILITY_TOL)),
                **dict(zip(violations, excess, strict=True)),
            )
        )
    return expanded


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
    if not result.trace:
        return []
    start = perf_counter()
    limit_arr = np.asarray(limits, dtype=float)
    if limit_arr.shape != (3 if problem == "EXP" else 2,):
        raise ValueError(f"Wrong budget count for {problem}")
    certify = _price_certifier(model, problem, limit_arr)
    rows: list[dict[str, Any]] = []
    extra_diagnostic_s = perf_counter() - start

    for record in result.trace:
        tick = perf_counter()
        prices = np.maximum(record.prices, 0.0)
        upper, residual = certify(prices)
        common = _checkpoint_metrics(
            record, problem, method, optimum, prices, upper, residual
        )
        expanded = _variant_rows(record, common, limit_arr, optimum)
        if on_checkpoint is not None:
            on_checkpoint(record, expanded)

        extra_diagnostic_s += perf_counter() - tick
        if include_diagnostic_time:
            for row in expanded:
                row["elapsed_s"] += extra_diagnostic_s
                row["diagnostic_s"] += extra_diagnostic_s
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
