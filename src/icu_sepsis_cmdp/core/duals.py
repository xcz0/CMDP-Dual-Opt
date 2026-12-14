"""Fixed-price Howard and regularized Newton-Bellman dual evaluators."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .._types import ArrayLike, FloatArray, IntArray
from .bellman import solve_newton_step
from .evaluation import Evaluation, evaluate_normalized
from .kl import trajectory_kl
from .model import Model
from .support import FiniteKLSupport, finite_kl_subgraph

MAX_POLICY_ITERATIONS = 1000


def _validate_positive_tol(tol: float) -> None:
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("Bellman residual tolerance must be positive and finite")


@dataclass(frozen=True)
class FixedPriceDual:
    """Optimal LP dual bound and one greedy edge per state for warm starts."""

    objective: float
    greedy_edges: IntArray
    bellman_residual: float


def fixed_price_dual(
    model: Model,
    budgets: ArrayLike,
    prices: ArrayLike,
    edges: ArrayLike | None = None,
    *,
    tol: float = 1e-12,
) -> FixedPriceDual:
    """Howard policy iteration on safe edges. Return g, warm start, and residual."""
    price_arr = np.asarray(prices, dtype=float)
    if (
        price_arr.shape != (2,)
        or not np.isfinite(price_arr).all()
        or (price_arr < 0).any()
    ):
        raise ValueError("dual prices must be two nonnegative finite numbers")
    budget_arr = np.asarray(budgets, dtype=float)
    if budget_arr.shape != (2,) or not np.isfinite(budget_arr).all():
        raise ValueError("dual evaluation requires two finite budgets")
    _validate_positive_tol(tol)

    reward = model.reward - price_arr @ model.costs
    starts = np.searchsorted(model.edge_states, np.arange(model.n_states))
    if edges is None:
        edge_arr = starts.copy()
    else:
        edge_arr = np.asarray(edges)
        if (
            edge_arr.shape != starts.shape
            or not np.issubdtype(edge_arr.dtype, np.integer)
            or (edge_arr < 0).any()
            or (edge_arr >= len(reward)).any()
            or not np.array_equal(
                model.edge_states[edge_arr], np.arange(model.n_states)
            )
        ):
            raise ValueError("warm start requires one safe edge per state")

    residual = float("inf")
    # B[:, edge_arr].T is the deterministic policy's Bellman system.
    for _ in range(MAX_POLICY_ITERATIONS):
        value = np.asarray(
            spsolve(model.flow[:, edge_arr].T.tocsc(), reward[edge_arr]), dtype=float
        )
        q = reward + model.discount_factor * (model.edge_transition @ value)
        best = np.maximum.reduceat(q, starts)
        residual = float(np.max(np.abs(best - value)))
        if residual <= tol:
            return FixedPriceDual(
                float(model.initial_distribution @ value + price_arr @ budget_arr),
                edge_arr,
                residual,
            )
        # A stable tie break avoids cycling between equivalent policies.
        candidates = np.where(q == best[model.edge_states], np.arange(len(q)), len(q))
        greedy = np.minimum.reduceat(candidates, starts)
        edge_arr = np.where(best - q[edge_arr] > tol / 4, greedy, edge_arr)
    raise RuntimeError(
        f"Dual policy iteration failed Bellman residual check: {residual}"
    )


@dataclass
class TrajectoryDual:
    """Fixed-price optimum. At zero KL price the slack is a subgradient."""

    objective: float
    value: FloatArray
    policy: FloatArray
    budget_slack: FloatArray
    bellman_residual: float
    policy_evaluations: int
    evaluation: Evaluation


def _regularized_bellman_backup(
    q: FloatArray,
    support: FiniteKLSupport,
    tau: float,
) -> tuple[FloatArray, FloatArray]:
    """Compute soft-Bellman (tau > 0) or hard-greedy (tau == 0) policy and target."""
    prior = support.reference_policy
    states, starts = support.edge_states, support.state_starts
    best = np.maximum.reduceat(q, starts)
    if tau <= 0:
        greedy = np.zeros_like(prior)
        edge_ids = np.arange(len(prior))
        winners = np.minimum.reduceat(
            np.where(q == best[states], edge_ids, len(prior)), starts
        )
        greedy[winners] = 1.0
        return greedy, best

    # Subtract max Q before dividing. This remains stable near the hard limit.
    with np.errstate(over="ignore", under="ignore"):
        centered = (q - best[states]) / tau
        weights_exp = prior * np.exp(centered)
    total = np.add.reduceat(weights_exp, starts)
    greedy = weights_exp / total[states]
    log_total = np.log(total)
    # At large temperatures a sum close to one loses the small Q differences.
    near_one = total > 0.5
    change = np.add.reduceat(prior * np.expm1(centered), starts)
    log_total[near_one] = np.log1p(change[near_one])
    target = best + tau * log_total
    return greedy, target


def _initial_dual_value(
    model: Model, support: FiniteKLSupport, value: ArrayLike | None
) -> FloatArray:
    if value is None:
        return np.zeros(support.n_states, dtype=float)
    arr = np.asarray(value, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("warm-start value must be finite")
    if arr.shape == (model.n_states,):
        return arr[support.reachable].copy()
    if arr.shape == (support.n_states,):
        return arr.copy()
    raise ValueError("warm-start value must match full or reachable state count")


def trajectory_kl_dual(
    model: Model,
    budgets: ArrayLike,
    prices: ArrayLike,
    *,
    support: FiniteKLSupport | None = None,
    value: ArrayLike | None = None,
    tol: float = 1e-12,
) -> TrajectoryDual:
    """Evaluate the three-price dual by regularized policy iteration on finite-KL."""
    budget_arr = np.asarray(budgets, dtype=float)
    price_arr = np.asarray(prices, dtype=float)
    if model.discount_factor != 1:
        raise ValueError("trajectory KL requires gamma=1")
    if (
        budget_arr.shape != (3,)
        or not np.isfinite(budget_arr).all()
        or budget_arr[2] < 0
    ):
        raise ValueError("expected three finite budgets with a nonnegative KL radius")
    if (
        price_arr.shape != (3,)
        or not np.isfinite(price_arr).all()
        or (price_arr < 0).any()
    ):
        raise ValueError("expected three finite nonnegative prices")
    _validate_positive_tol(tol)

    kl_support = finite_kl_subgraph(model) if support is None else support
    reward = (
        model.reward[kl_support.edges]
        - price_arr[:2] @ model.costs[:, kl_support.edges]
    )
    tau = float(price_arr[2])
    edge_ids = np.arange(kl_support.n_edges)
    val = _initial_dual_value(model, kl_support, value)
    residual = float("inf")

    for iteration in range(1, MAX_POLICY_ITERATIONS + 1):
        q = reward + kl_support.edge_transition @ val
        greedy, target = _regularized_bellman_backup(q, kl_support, tau)
        residual = float(np.max(np.abs(target - val)))
        if residual <= tol:
            full_value = kl_support.expand_value(val)
            full_policy = kl_support.expand_policy(model, greedy)
            evaluation = evaluate_normalized(model, full_policy)
            costs = np.r_[
                evaluation.cost_returns, trajectory_kl(model, evaluation.edge_occupancy)
            ]
            return TrajectoryDual(
                objective=float(
                    model.initial_distribution @ full_value + budget_arr @ price_arr
                ),
                value=full_value,
                policy=full_policy,
                budget_slack=budget_arr - costs,
                bellman_residual=residual,
                policy_evaluations=iteration,
                evaluation=evaluation,
            )
        # The Newton step for T(V) - V exactly evaluates the greedy policy.
        weights = sparse.csr_matrix(
            (greedy, (kl_support.edge_states, edge_ids)),
            shape=kl_support.flow.shape,
        )
        val += solve_newton_step(kl_support, weights, target - val)
    raise RuntimeError(f"Trajectory KL dual failed Bellman residual check: {residual}")
