"""Inequality augmented Lagrangian with natural-gradient inner iterations."""

from collections.abc import Iterable

import numpy as np

from ..._types import ArrayLike
from ...core.model import Model
from ..base import (
    SolverResult,
    budget_scale,
    budget_vector,
    project_multipliers,
    validate_iterations,
    validate_positive_int,
)
from ..policy_runner import PolicyRun


def solve(
    model: Model,
    budgets: ArrayLike,
    *,
    max_iter: int = 100,
    log_every: int = 1,
    eta: float = 0.5,
    rho: float = 0.2,
    inner_steps: int = 5,
    normalize: bool = False,
    checkpoints: Iterable[int] = (),
) -> SolverResult:
    """Hold the outer multiplier fixed throughout each batch of inner updates."""
    budget_arr = budget_vector(budgets)
    validate_iterations(max_iter, log_every, eta=eta, rho=rho)
    validate_positive_int("inner_steps", inner_steps)
    scale = budget_scale(budget_arr, normalize)
    scaled_multipliers = np.zeros(2)
    run = PolicyRun(model, budget_arr, max_iter, log_every, checkpoints)
    for outer_iteration in range(1, max_iter + 1):
        for _inner_step in range(inner_steps):
            effective_multipliers = (
                project_multipliers(
                    scaled_multipliers,
                    rho,
                    run.evaluation.cost_returns,
                    budget_arr,
                    scale,
                )
                / scale
            )
            run.advance(eta * run.advantage(effective_multipliers))
        scaled_multipliers = project_multipliers(
            scaled_multipliers, rho, run.evaluation.cost_returns, budget_arr, scale
        )
        run.record(
            outer_iteration, outer_iteration * inner_steps, scaled_multipliers / scale
        )
    return run.result(scaled_multipliers / scale)
