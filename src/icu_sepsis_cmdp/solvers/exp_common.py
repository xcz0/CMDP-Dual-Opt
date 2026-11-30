"""Domain and analytic zero-radius case shared by trajectory KL solvers."""

import numpy as np

from ..mdp_ops import evaluate, trajectory_kl
from .common import SolverResult, budget_vector


REFERENCE_TOL = 1e-8


def policy_metrics(model, evaluation, budgets, kl_budget) -> dict:
    """Evaluate all three budgets in their original units for one policy."""
    kl = trajectory_kl(model, evaluation.edge_occupancy)
    deviations = np.r_[evaluation.cost_returns - budgets, kl - kl_budget]
    return dict(
        reward=evaluation.reward_return,
        clinical_costs=evaluation.cost_returns,
        trajectory_kl=kl,
        budget_deviations=deviations,
        budget_violation=float(np.maximum(0, deviations).max()),
        policy_flow_residual=float(
            np.max(np.abs(model.B @ evaluation.edge_occupancy - model.d0))
        ),
    )


def trajectory_budgets(model, budgets, kl_budget):
    if model.gamma != 1:
        raise ValueError("trajectory KL requires gamma=1")
    if not np.isfinite(kl_budget) or kl_budget < 0:
        raise ValueError("kl_budget must be finite and nonnegative")
    return np.r_[budget_vector(budgets), kl_budget]


def zero_radius(model, limits):
    evaluation = evaluate(model, model.expert)
    metrics = policy_metrics(model, evaluation, limits[:2], limits[2])
    if metrics["budget_violation"] > REFERENCE_TOL:
        return SolverResult(None, None, None, [], "infeasible", metrics)
    return SolverResult(
        model.expert.copy(), evaluation.edge_occupancy, None, [], "optimal", metrics
    )
