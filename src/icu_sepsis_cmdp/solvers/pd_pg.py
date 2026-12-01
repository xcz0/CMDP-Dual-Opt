"""Vanilla softmax policy gradient with projected budget multiplier updates."""

import numpy as np

from .common import budget_vector, project_multipliers, validate_iterations
from .policy_run import PolicyRun


def solve(model, budgets, *, max_iter=500, log_every=1, eta=1.0, dual_step=0.02):
    budgets = budget_vector(budgets)
    validate_iterations(max_iter, log_every, eta=eta, dual_step=dual_step)
    budget_multipliers = np.zeros(2)
    run = PolicyRun(model, budgets, max_iter, log_every)
    for iteration in range(1, max_iter + 1):
        visits = run.evaluation.state_occupancy[model.states]
        gradient = visits * run.policy * run.advantage(budget_multipliers)
        run.advance(eta * gradient)
        budget_multipliers = project_multipliers(
            budget_multipliers, dual_step, run.evaluation.cost_returns, budgets, 1.0
        )
        run.record(iteration, iteration, budget_multipliers)
    return run.result(budget_multipliers)
