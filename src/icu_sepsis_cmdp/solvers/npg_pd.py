"""Natural policy gradient with projected budget multiplier updates."""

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
    max_iter=500,
    log_every=1,
    eta=0.5,
    dual_step=0.02,
    normalize=False,
    checkpoints=(),
):
    """Average occupancies at checkpoints and report prices in original units."""
    budgets = budget_vector(budgets)
    validate_iterations(max_iter, log_every, eta=eta, dual_step=dual_step)
    scale = budget_scale(budgets, normalize)
    scaled_multipliers = np.zeros(2)
    run = PolicyRun(model, budgets, max_iter, log_every, checkpoints, average=True)
    for iteration in range(1, max_iter + 1):
        run.advance(eta * run.advantage(scaled_multipliers / scale))
        scaled_multipliers = project_multipliers(
            scaled_multipliers, dual_step, run.evaluation.cost_returns, budgets, scale
        )
        run.record(iteration, iteration, scaled_multipliers / scale)
    return run.result(scaled_multipliers / scale)
