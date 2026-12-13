"""Two-budget Mirror-Prox with a policy KL prox and projected price steps."""

from collections.abc import Iterable

import numpy as np

from ..._types import ArrayLike
from ...core import Model, state_softmax
from ...core.evaluation import _evaluate_normalized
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
    """Evaluate a prediction and a correction from the same base iterate."""
    limits = budget_vector(budgets)
    validate_iterations(max_iter, log_every, eta=eta, dual_step=dual_step)
    scale = budget_scale(limits, normalize)
    scaled_prices = np.zeros(2)
    run = PolicyRun(model, limits, max_iter, log_every, checkpoints, average=True)
    for k in range(1, max_iter + 1):
        predicted_logits = run.logits + eta * run.advantage(scaled_prices / scale)
        predicted_prices = (
            project_multipliers(
                scaled_prices, dual_step, run.evaluation.cost_returns, limits, scale
            )
            / scale
        )
        prediction = _evaluate_normalized(model, state_softmax(model, predicted_logits))

        run.advance(eta * run.advantage(predicted_prices, prediction))
        scaled_prices = project_multipliers(
            scaled_prices, dual_step, prediction.cost_returns, limits, scale
        )
        run.record(
            k,
            k,
            scaled_prices / scale,
            input_prices=predicted_prices,
            evaluations=1 + 2 * k,
        )
    return run.result()
