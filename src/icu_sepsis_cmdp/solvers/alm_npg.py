"""Inequality augmented Lagrangian with natural-gradient inner iterations."""

import numpy as np

from .common import (
    budget_scale,
    budget_vector,
    project_multipliers,
    validate_iterations,
)
from .policy_run import PolicyRun


def solve(
    model,
    budgets,
    *,
    max_iter=100,
    log_every=1,
    eta=0.5,
    rho=0.2,
    inner_steps=5,
    normalize=False,
    checkpoints=(),
):
    """Hold the outer multiplier fixed throughout each batch of inner updates."""
    budgets = budget_vector(budgets)
    validate_iterations(max_iter, log_every, eta=eta, rho=rho)
    if not isinstance(inner_steps, (int, np.integer)) or inner_steps < 1:
        raise ValueError("inner_steps must be a positive integer")
    scale = budget_scale(budgets, normalize)
    scaled_multipliers = np.zeros(2)
    run = PolicyRun(model, budgets, max_iter, log_every, checkpoints)
    for outer_iteration in range(1, max_iter + 1):
        for _inner_step in range(inner_steps):
            effective_multipliers = (
                project_multipliers(
                    scaled_multipliers, rho, run.evaluation.cost_returns, budgets, scale
                )
                / scale
            )
            run.advance(eta * run.advantage(effective_multipliers))
        scaled_multipliers = project_multipliers(
            scaled_multipliers, rho, run.evaluation.cost_returns, budgets, scale
        )
        run.record(
            outer_iteration, outer_iteration * inner_steps, scaled_multipliers / scale
        )
    return run.result(scaled_multipliers / scale)
