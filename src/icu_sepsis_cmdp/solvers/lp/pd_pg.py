"""Vanilla softmax policy gradient with projected budget multiplier updates."""

import numpy as np

from ..._types import ArrayLike
from ...core.model import Model
from ..base import SolverResult, budget_vector, project_multipliers, validate_iterations
from ..policy_runner import PolicyRun


def solve(
    model: Model,
    budgets: ArrayLike,
    *,
    max_iter: int = 500,
    log_every: int = 1,
    eta: float = 1.0,
    dual_step: float = 0.02,
) -> SolverResult:
    """Run primal-dual softmax policy gradient on the two-budget clinical CMDP."""
    budget_arr = budget_vector(budgets)
    validate_iterations(max_iter, log_every, eta=eta, dual_step=dual_step)
    budget_multipliers = np.zeros(2)
    run = PolicyRun(model, budget_arr, max_iter, log_every)
    for iteration in range(1, max_iter + 1):
        visits = run.evaluation.state_occupancy[model.states]
        gradient = visits * run.policy * run.advantage(budget_multipliers)
        run.advance(eta * gradient)
        budget_multipliers = project_multipliers(
            budget_multipliers,
            dual_step,
            run.evaluation.cost_returns,
            budget_arr,
            1.0,
        )
        run.record(iteration, iteration, budget_multipliers)
    return run.result(budget_multipliers)
