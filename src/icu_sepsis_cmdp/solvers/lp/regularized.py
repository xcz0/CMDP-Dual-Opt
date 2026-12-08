"""Two clinical budgets with an entropy bonus or a fixed trajectory KL price."""

from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from ..._types import ArrayLike, FloatArray
from ...core import Model, finite_kl_subgraph, uniform_policy, trajectory_kl_dual
from ..base import SolverResult, budget_vector, validate_iterations, project_multipliers
from ..exp.mirror import mirror_increment
from ..policy_runner import PolicyRun


ANNEAL_STEPS = 500


def support_model(model: Model) -> Model:
    """Restrict all four experiments to exactly the same reachable prior support."""
    sub = finite_kl_subgraph(model)
    return Model(
        n=sub.n_states,
        states=sub.state_indices,
        actions=model.actions[sub.edges],
        edge_transition=sub.transition,
        B=sub.flow,
        r=model.r[sub.edges],
        C=model.C[:, sub.edges],
        d0=sub.d0,
        gamma=model.gamma,
        expert=sub.prior,
    )


def temperature(initial: float, step: int, anneal: bool) -> float:
    return float(initial / np.sqrt(1 + step / ANNEAL_STEPS)) if anneal else initial


def soft_model(model: Model, tau: float, entropy: bool) -> Model:
    """Convert +tau H to -tau KL(uniform) plus the per-visit log action count."""
    if not entropy:
        return model
    uniform = uniform_policy(model)
    return replace(model, expert=uniform, r=model.r - tau * np.log(uniform))


def solve(
    model: Model,
    budgets: ArrayLike,
    *,
    tau: float,
    entropy: bool = False,
    anneal: bool = False,
    exact_inner: bool = False,
    eta: float = 0.5,
    dual_step: float = 0.02,
    max_iter: int = 5000,
    log_every: int = 50,
    checkpoints: Iterable[int] = (),
) -> SolverResult:
    """Solve on an already reduced model, starting from the original clinician."""
    limits = budget_vector(budgets)
    validate_iterations(max_iter, log_every, tau=tau, eta=eta, dual_step=dual_step)
    sub = finite_kl_subgraph(model)
    if model.gamma != 1 or not np.all(sub.edges):
        raise ValueError(
            "regularized solver requires the undiscounted reachable positive-prior model"
        )
    if exact_inner and (anneal or entropy):
        raise ValueError("exact inner control requires a fixed KL penalty")
    prices = np.zeros(2)
    run = PolicyRun(
        model,
        limits,
        max_iter,
        log_every,
        checkpoints,
        average=True,
        with_kl=not entropy,
        with_entropy=entropy,
    )
    active = np.ones_like(model.r, dtype=bool)
    log_reference = np.zeros_like(model.r) if entropy else np.log(model.expert)
    value: FloatArray | None = None
    evaluations = 1
    for k in range(1, max_iter + 1):
        input_prices = prices
        t = temperature(tau, k - 1, anneal)
        if exact_inner:
            dual = trajectory_kl_dual(
                model, np.r_[limits, 0.0], np.r_[prices, t], support=sub, value=value
            )
            value = dual.value
            run.policy = dual.policy
            assert dual.evaluation is not None
            run.evaluation = dual.evaluation
            evaluations += dual.policy_evaluations
        else:
            run.advance(
                mirror_increment(
                    model,
                    run.evaluation,
                    run.logits,
                    prices,
                    eta,
                    t,
                    active,
                    log_reference,
                    entropy=entropy,
                )
            )
            evaluations += 1
        prices = project_multipliers(
            prices, dual_step, run.evaluation.cost_returns, limits, 1.0
        )
        run.record(k, k, prices, input_prices=input_prices, evaluations=evaluations)
    return run.result()
