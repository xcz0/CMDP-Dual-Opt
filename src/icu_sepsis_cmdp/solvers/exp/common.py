"""Shared domain helpers, conic solution container, and analytic zero-radius case for EXP."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..._types import ArrayLike, FloatArray
from ...core import Evaluation, Model, evaluate, trajectory_kl
from ..base import PolicySolution, SolverResult, budget_vector

REFERENCE_TOL = 1e-8


@dataclass
class ExpResult(SolverResult):
    """SolverResult extended with compact conic certificate arrays."""

    certificate_arrays: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class ConicSolution:
    """Primal and dual variables of the reduced trajectory-KL exponential-cone program."""

    mu: FloatArray
    t: FloatArray
    nu: FloatArray
    flow_dual: FloatArray
    marginal_dual: FloatArray
    prices: FloatArray
    cone_dual: FloatArray


def within_reference_tol(errors: Sequence[float]) -> bool:
    """Return True when all residual errors are finite and within REFERENCE_TOL."""
    arr = np.asarray(errors, dtype=float)
    return bool(np.isfinite(arr).all() and np.max(arr) <= REFERENCE_TOL)


def policy_metrics(
    model: Model, evaluation: Evaluation, budgets: ArrayLike, kl_budget: float
) -> dict[str, Any]:
    """Evaluate all three budgets in their original units for one policy."""
    budget_arr = np.asarray(budgets, dtype=float)
    kl = trajectory_kl(model, evaluation.edge_occupancy)
    deviations = np.r_[evaluation.cost_returns - budget_arr, kl - kl_budget]
    return dict(
        reward=evaluation.reward_return,
        clinical_costs=evaluation.cost_returns,
        trajectory_kl=kl,
        budget_deviations=deviations,
        budget_violation=float(np.maximum(0.0, deviations).max()),
        policy_flow_residual=float(
            np.max(np.abs(model.B @ evaluation.edge_occupancy - model.d0))
        ),
    )


def trajectory_budgets(
    model: Model, budgets: ArrayLike, kl_budget: float
) -> FloatArray:
    """Validate gamma=1, finite clinical budgets, and nonnegative finite kl_budget."""
    if model.gamma != 1:
        raise ValueError("trajectory KL requires gamma=1")
    if not np.isfinite(kl_budget) or kl_budget < 0:
        raise ValueError("kl_budget must be finite and nonnegative")
    return np.r_[budget_vector(budgets), float(kl_budget)]


def zero_radius(model: Model, limits: FloatArray) -> SolverResult:
    """Solve the analytic kl_budget == 0 case using model.expert directly."""
    evaluation = evaluate(model, model.expert)
    metrics = policy_metrics(model, evaluation, limits[:2], float(limits[2]))
    if metrics["budget_violation"] > REFERENCE_TOL:
        return SolverResult(status="infeasible", diagnostics=metrics)
    return SolverResult(
        status="optimal",
        solutions={
            "last": PolicySolution(model.expert.copy(), evaluation.edge_occupancy)
        },
        diagnostics=metrics,
    )
