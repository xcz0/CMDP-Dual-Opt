"""Composite mirror ascent with a trajectory KL budget and three projected prices."""

from collections.abc import Iterable

import numpy as np

from ..._types import ArrayLike
from ...core.kl import finite_kl_support, trajectory_kl
from ...core.model import Model
from ..base import SolverResult, project_multipliers, validate_iterations
from ..policy_runner import PolicyRun
from .common import trajectory_budgets, zero_radius


def solve(
    model: Model,
    budgets: ArrayLike,
    *,
    kl_budget: float,
    max_iter: int = 5000,
    log_every: int = 50,
    eta: float = 0.5,
    dual_step: float = 0.02,
    kl_step: float = 0.02,
    checkpoints: Iterable[int] = (),
) -> SolverResult:
    """Return last and occupancy-averaged iterates with prices in original units."""
    limits = trajectory_budgets(model, budgets, kl_budget)
    validate_iterations(
        max_iter, log_every, eta=eta, dual_step=dual_step, kl_step=kl_step
    )
    if kl_budget == 0:
        return zero_radius(model, limits)

    _, active = finite_kl_support(model)
    run = PolicyRun(
        model, limits, max_iter, log_every, checkpoints, average=True, with_kl=True
    )
    log_prior = run.logits[active].copy()
    prices = np.zeros(3)
    steps = np.array([dual_step, dual_step, kl_step])
    for k in range(1, max_iter + 1):
        ev = run.evaluation
        assert ev.kl_value is not None
        # The current-action entropy goes into the prox; q contains only future KL.
        q = (
            ev.reward_q
            - prices[:2] @ ev.cost_q
            - prices[2] * (model.edge_transition @ ev.kl_value)
        )
        delta = np.zeros_like(q)
        delta[active] = (
            eta
            / (1.0 + eta * prices[2])
            * (q[active] + prices[2] * (log_prior - run.logits[active]))
        )
        run.advance(delta)
        costs = np.r_[
            run.evaluation.cost_returns,
            trajectory_kl(model, run.evaluation.edge_occupancy),
        ]
        prices = project_multipliers(prices, steps, costs, limits, 1.0)
        run.record(k, k, prices)
    return run.result(prices)
