"""Policy-gradient updates for the two clinical budgets."""

from collections.abc import Iterable

import numpy as np

from ..._types import ArrayLike, FloatArray
from ...core import Model, state_softmax
from ...core.evaluation import _evaluate_normalized
from ..base import (
    SolverResult,
    budget_vector,
    validate_iterations,
    validate_positive_int,
)
from ..policy_runner import PolicyRun, project_multipliers


def _budget_scale(limits: FloatArray, normalize: bool) -> FloatArray:
    """Internal prices are scaled. Report and apply them in original units."""
    if normalize and (limits <= 0).any():
        raise ValueError("normalization requires positive budgets")
    return limits if normalize else np.ones(2)


def solve_pd_pg(
    model: Model,
    budgets: ArrayLike,
    *,
    max_iter: int = 500,
    log_every: int = 1,
    eta: float = 1.0,
    dual_step: float = 0.02,
) -> SolverResult:
    """Vanilla softmax gradient weighted by state-action visits."""
    limits = budget_vector(budgets)
    validate_iterations(max_iter, log_every, eta=eta, dual_step=dual_step)
    prices = np.zeros(2)
    run = PolicyRun(model, limits, max_iter, log_every)
    for k in range(1, max_iter + 1):
        gradient = run.evaluation.edge_occupancy * run.advantage(prices)
        run.advance(eta * gradient)
        prices = project_multipliers(
            prices, dual_step, run.evaluation.cost_returns, limits
        )
        run.record(k, k, prices)
    return run.result()


def solve_npg_pd(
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
    """Take a natural-gradient step, then price the updated policy."""
    limits = budget_vector(budgets)
    validate_iterations(max_iter, log_every, eta=eta, dual_step=dual_step)
    scale = _budget_scale(limits, normalize)
    scaled_prices = np.zeros(2)
    run = PolicyRun(model, limits, max_iter, log_every, checkpoints, average=True)
    for k in range(1, max_iter + 1):
        input_prices = scaled_prices / scale
        run.advance(eta * run.advantage(input_prices))
        scaled_prices = project_multipliers(
            scaled_prices, dual_step, run.evaluation.cost_returns, limits, scale
        )
        run.record(k, k, scaled_prices / scale, input_prices=input_prices)
    return run.result()


def solve_optimistic_npg_pd(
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
    scale = _budget_scale(limits, normalize)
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


def solve_alm_npg(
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
    limits = budget_vector(budgets)
    validate_iterations(max_iter, log_every, eta=eta, rho=rho)
    validate_positive_int("inner_steps", inner_steps)
    scale = _budget_scale(limits, normalize)
    scaled_prices = np.zeros(2)
    run = PolicyRun(model, limits, max_iter, log_every, checkpoints)
    for k in range(1, max_iter + 1):
        for _ in range(inner_steps):
            effective = project_multipliers(
                scaled_prices, rho, run.evaluation.cost_returns, limits, scale
            )
            run.advance(eta * run.advantage(effective / scale))
        scaled_prices = project_multipliers(
            scaled_prices, rho, run.evaluation.cost_returns, limits, scale
        )
        run.record(k, k * inner_steps, scaled_prices / scale)
    return run.result()
