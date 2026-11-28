"""Shared solver outputs, validation and policy iteration bookkeeping."""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from ..mdp_ops import evaluate, recover_policy, state_softmax


@dataclass
class SolverResult:
    policy: np.ndarray | None
    mu: np.ndarray | None
    multipliers: np.ndarray | None
    trace: list[dict]
    status: str
    diagnostics: dict = field(default_factory=dict)
    average_policy: np.ndarray | None = None
    average_mu: np.ndarray | None = None
    dual_values: np.ndarray | None = None


def budget_vector(budgets):
    budgets = np.asarray(budgets, dtype=float)
    if budgets.shape != (2,) or not np.all(np.isfinite(budgets)):
        raise ValueError("budgets must contain two finite values")
    return budgets


def validate_iterations(max_iter, log_every, **steps):
    for name, value in (("max_iter", max_iter), ("log_every", log_every)):
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in steps.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")


def trace_row(iteration, start, J, multipliers, budgets):
    return dict(iteration=iteration, elapsed=perf_counter() - start,
                reward=float(J[0]), cost1=float(J[1]), cost2=float(J[2]),
                violation1=float(J[1] - budgets[0]) if budgets is not None else None,
                violation2=float(J[2] - budgets[1]) if budgets is not None else None,
                lambda1=float(multipliers[0]), lambda2=float(multipliers[1]))


def policy_iterations(model, budgets, *, max_iter, log_every, eta, dual_step,
                      natural, inner_steps=1, augmented=False):
    budgets = budget_vector(budgets)
    validate_iterations(max_iter, log_every, eta=eta, dual_step=dual_step)
    if not isinstance(inner_steps, (int, np.integer)) or inner_steps < 1:
        raise ValueError("inner_steps must be a positive integer")
    start = perf_counter()
    # A positive starting mass lets KL updates explore even those admissible
    # actions with zero clinician count when tau_hard is set to zero.
    logits = np.log(np.where(model.expert > 0., model.expert, 1e-12))
    policy = state_softmax(model, logits)
    ev = evaluate(model, policy)
    multipliers = np.zeros(2)
    trace = []
    ergodic = natural and not augmented
    mu_sum = np.zeros_like(logits) if ergodic else None
    for k in range(max_iter + 1):
        if k == 0 or k % log_every == 0 or k == max_iter:
            row = trace_row(k, start, ev.J, multipliers, budgets)
            row["evaluations"] = 1 + k * inner_steps
            if ergodic:
                avg = mu_sum / k if k else ev.mu
                avg_costs = model.C @ avg
                row.update(avg_reward=float(model.r @ avg),
                           avg_cost1=float(avg_costs[0]), avg_cost2=float(avg_costs[1]))
            trace.append(row)
        if k == max_iter:
            break
        for _ in range(inner_steps):
            price = (np.maximum(0, multipliers + dual_step * (ev.J[1:] - budgets))
                     if augmented else multipliers)
            advantage = (ev.Q[0] - price @ ev.Q[1:] -
                         (ev.V[0] - price @ ev.V[1:])[model.states])
            gradient = advantage if natural else ev.nu[model.states] * policy * advantage
            logits += eta * gradient
            policy = state_softmax(model, logits)
            ev = evaluate(model, policy)
        multipliers = np.maximum(0, multipliers + dual_step * (ev.J[1:] - budgets))
        if ergodic:
            mu_sum += ev.mu
    result = SolverResult(policy, ev.mu, multipliers, trace, "iteration_limit",
                          {"policy_evaluations": 1 + max_iter * inner_steps})
    if ergodic:
        result.average_mu = mu_sum / max_iter
        result.average_policy = recover_policy(model, result.average_mu)
    return result
