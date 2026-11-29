"""Shared solver outputs, validation and policy iteration bookkeeping."""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from ..mdp_ops import evaluate, recover_policy, state_softmax


@dataclass
class SolverResult:
    policy: np.ndarray | None
    edge_occupancy: np.ndarray | None
    budget_multipliers: np.ndarray | None
    trace: list[dict]
    status: str
    diagnostics: dict = field(default_factory=dict)
    average_policy: np.ndarray | None = None
    average_edge_occupancy: np.ndarray | None = None
    flow_dual: np.ndarray | None = None
    tail_edge_occupancy: np.ndarray | None = None
    tail_policy: np.ndarray | None = None
    checkpoints: dict = field(default_factory=dict)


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


def _project_multipliers(multipliers, step, costs, budgets, scale):
    scaled_violation = (costs - budgets) / scale
    return np.maximum(0, multipliers + step * scaled_violation)


class _PolicyHistory:
    """Record outer iterates and recover averaged policies at requested checkpoints."""

    def __init__(self, model, budgets, start, max_iter, log_every, checkpoints, *, mu_sum):
        self.model = model
        self.budgets = budgets
        self.start = start
        self.milestones = set(checkpoints) | {max_iter}
        if any(not isinstance(k, (int, np.integer)) or not 0 <= k <= max_iter
               for k in self.milestones):
            raise ValueError("checkpoint indices must be integers between zero and max_iter")
        self.logged = set(range(0, max_iter + 1, log_every)) | self.milestones
        self.half_steps = {k // 2 for k in self.logged} if mu_sum is not None else set()
        self.prefixes = {}
        self.mu_sum = mu_sum
        self.average_edge_occupancy = None
        self.tail_edge_occupancy = None
        self.trace = []
        self.checkpoints = {}
        self.diagnostic_s = 0.0
        self.init_s = perf_counter() - start

    def record(self, iteration, updates, policy, evaluation, prices):
        if self.mu_sum is not None:
            if iteration > 0:
                self.mu_sum += evaluation.edge_occupancy
            if iteration in self.half_steps:
                self.prefixes[iteration] = self.mu_sum.copy()
        if iteration not in self.logged:
            return

        tick = perf_counter()
        row = trace_row(iteration, self.start, evaluation.returns, prices, self.budgets)
        row.update(evaluations=1 + updates, updates=updates)
        variants = {"last": policy}
        save_policy = iteration in self.milestones
        if self.mu_sum is not None:
            self._record_averages(iteration, evaluation.edge_occupancy, row, variants, save_policy)
        if save_policy:
            self.checkpoints[iteration] = variants

        row["core_s"] = tick - self.start - self.diagnostic_s - self.init_s
        self.diagnostic_s += perf_counter() - tick
        row.update(init_s=self.init_s, diagnostic_s=self.diagnostic_s,
                   elapsed=perf_counter() - self.start)
        self.trace.append(row)

    def _record_averages(self, iteration, current_mu, row, variants, save_policy):
        # At step zero both averages represent the initial policy. Later sums start at step one.
        if iteration == 0:
            self.average_edge_occupancy = self.tail_edge_occupancy = current_mu
        else:
            halfway = iteration // 2
            self.average_edge_occupancy = self.mu_sum / iteration
            self.tail_edge_occupancy = (self.mu_sum - self.prefixes[halfway]) / (iteration - halfway)

        for key, mu in (("avg", self.average_edge_occupancy), ("tail", self.tail_edge_occupancy)):
            row[f"{key}_reward"] = self.model.r @ mu
            row[f"{key}_cost1"], row[f"{key}_cost2"] = self.model.C @ mu
            if save_policy:
                variants[key] = recover_policy(self.model, mu)


def policy_iterations(model, budgets, *, max_iter, log_every, eta, dual_step,
                      natural, inner_steps=1, augmented=False, normalize=False, checkpoints=()):
    budgets = budget_vector(budgets)
    validate_iterations(max_iter, log_every, eta=eta, dual_step=dual_step)
    if not isinstance(inner_steps, (int, np.integer)) or inner_steps < 1:
        raise ValueError("inner_steps must be a positive integer")
    start = perf_counter()
    if normalize and (budgets <= 0).any():
        raise ValueError("normalization requires positive budgets")
    scale = budgets if normalize else np.ones(2)
    # A positive starting mass lets KL updates explore even those admissible
    # actions with zero clinician count when tau_hard is set to zero.
    logits = np.log(np.where(model.expert > 0., model.expert, 1e-12))
    policy = state_softmax(model, logits)
    evaluation = evaluate(model, policy)
    scaled_multipliers = np.zeros(2)
    mu_sum = np.zeros_like(logits) if natural and not augmented else None
    history = _PolicyHistory(model, budgets, start, max_iter, log_every, checkpoints, mu_sum=mu_sum)
    history.record(0, 0, policy, evaluation, scaled_multipliers / scale)

    for iteration in range(1, max_iter + 1):
        for _ in range(inner_steps):
            effective_multipliers = scaled_multipliers
            if augmented:
                effective_multipliers = _project_multipliers(
                    scaled_multipliers, dual_step, evaluation.cost_returns, budgets, scale
                )
            prices = effective_multipliers / scale
            lagrangian_q = evaluation.reward_q - prices @ evaluation.cost_q
            lagrangian_v = evaluation.reward_value - prices @ evaluation.cost_values
            advantage = lagrangian_q - lagrangian_v[model.states]
            gradient = advantage if natural else evaluation.state_occupancy[model.states] * policy * advantage

            logits += eta * gradient
            policy = state_softmax(model, logits)
            evaluation = evaluate(model, policy)

        scaled_multipliers = _project_multipliers(
            scaled_multipliers, dual_step, evaluation.cost_returns, budgets, scale
        )
        history.record(iteration, iteration * inner_steps, policy, evaluation,
                       scaled_multipliers / scale)

    final_policies = history.checkpoints[max_iter]
    return SolverResult(
        policy=policy, edge_occupancy=evaluation.edge_occupancy, budget_multipliers=scaled_multipliers / scale,
        trace=history.trace, status="iteration_limit",
        diagnostics={"policy_evaluations": 1 + max_iter * inner_steps},
        checkpoints=history.checkpoints,
        average_edge_occupancy=history.average_edge_occupancy, average_policy=final_policies.get("avg"),
        tail_edge_occupancy=history.tail_edge_occupancy, tail_policy=final_policies.get("tail"),
    )
