"""Natural policy gradient with projected budget multiplier updates."""

from collections.abc import Iterable

import numpy as np

from ..._types import ArrayLike
from ...core import Model
from ..base import (
    SolverResult,
    budget_scale,
    budget_vector,
    project_multipliers,
    validate_iterations,
)
from ..policy_runner import PolicyRun


def solve(
    model: Model,
    budgets: ArrayLike,
    *,
    max_iter: int = 500,
    log_every: int = 1,
    eta: float = 0.5,
    dual_step: float = 0.02,
    normalize: bool = False,
    checkpoints: Iterable[int] = (),
) -> SolverResult:
    """Average occupancies at checkpoints and report prices in original units."""
    budget_arr = budget_vector(budgets)
    validate_iterations(max_iter, log_every, eta=eta, dual_step=dual_step)
    scale = budget_scale(budget_arr, normalize)
    scaled_multipliers = np.zeros(2)
    run = PolicyRun(model, budget_arr, max_iter, log_every, checkpoints, average=True)
    for iteration in range(1, max_iter + 1):
        input_prices = scaled_multipliers / scale
        run.advance(eta * run.advantage(input_prices))
        scaled_multipliers = project_multipliers(
            scaled_multipliers,
            dual_step,
            run.evaluation.cost_returns,
            budget_arr,
            scale,
        )
        run.record(
            iteration, iteration, scaled_multipliers / scale, input_prices=input_prices
        )
    return run.result()
