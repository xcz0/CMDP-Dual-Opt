"""Fixed-price Howard and regularized Newton-Bellman dual evaluators."""

from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy import sparse
from scipy.linalg import lu_solve
from scipy.sparse.linalg import spsolve

from .._types import ArrayLike, FloatArray, IntArray
from .evaluation import (
    DENSE_SOLVE_MAX_STATES,
    Evaluation,
    _factor_dense_bellman,
    _evaluate_normalized,
)
from .kl import FiniteKLSupport, finite_kl_subgraph, trajectory_kl
from .model import Model

MAX_POLICY_ITERATIONS = 1000


def _validate_positive_tol(tol: float) -> None:
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("Bellman residual tolerance must be positive and finite")


def fixed_price_dual(
    model: Model,
    budgets: ArrayLike,
    prices: ArrayLike,
    edges: ArrayLike | None = None,
    *,
    tol: float = 1e-12,
) -> tuple[float, IntArray, float]:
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

    reward = model.r - price_arr @ model.C
    starts = np.searchsorted(model.states, np.arange(model.n))
    if edges is None:
        edge_arr = starts.copy()
    else:
        edge_arr = np.asarray(edges)
        if (
            edge_arr.shape != starts.shape
            or not np.issubdtype(edge_arr.dtype, np.integer)
            or (edge_arr < 0).any()
            or (edge_arr >= len(reward)).any()
            or not np.array_equal(model.states[edge_arr], np.arange(model.n))
        ):
            raise ValueError("warm start requires one safe edge per state")

    residual = float("inf")
    # B[:, edge_arr].T is the deterministic policy's Bellman system.
    for _ in range(MAX_POLICY_ITERATIONS):
        value = np.asarray(
            spsolve(model.B[:, edge_arr].T.tocsc(), reward[edge_arr]), dtype=float
        )
        q = reward + model.gamma * (model.edge_transition @ value)
        best = np.maximum.reduceat(q, starts)
        residual = float(np.max(np.abs(best - value)))
        if residual <= tol:
            return float(model.d0 @ value + price_arr @ budget_arr), edge_arr, residual
        # A stable tie break avoids cycling between equivalent policies.
        candidates = np.where(q == best[model.states], np.arange(len(q)), len(q))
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
    policy_evaluations: int = 0
    evaluation: Evaluation | None = None


def _regularized_bellman_backup(
    q: FloatArray,
    prior: FloatArray,
    states: IntArray,
    starts: IntArray,
    tau: float,
) -> tuple[FloatArray, FloatArray]:
    """Compute soft-Bellman (tau > 0) or hard-greedy (tau == 0) policy and target."""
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
    if arr.shape == (model.n,):
        return arr[support.reachable].copy()
    if arr.shape == (support.n_states,):
        return arr.copy()
    raise ValueError("warm-start value must match full or reachable state count")


def _newton_bellman_step(
    support: FiniteKLSupport,
    weights: sparse.csr_matrix,
    rhs: FloatArray,
) -> FloatArray:
    if support.n_states <= DENSE_SOLVE_MAX_STATES:
        policy_transition = cast(sparse.csr_matrix, weights @ support.transition)
        lu = _factor_dense_bellman(policy_transition, gamma=1.0)
        return np.asarray(lu_solve(lu, rhs, check_finite=False), dtype=float)
    return np.asarray(spsolve((weights @ support.flow.T).tocsc(), rhs), dtype=float)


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
    if model.gamma != 1:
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
    reward = model.r[kl_support.edges] - price_arr[:2] @ model.C[:, kl_support.edges]
    tau = float(price_arr[2])
    edge_ids = np.arange(kl_support.n_edges)
    val = _initial_dual_value(model, kl_support, value)
    residual = float("inf")

    for iteration in range(1, MAX_POLICY_ITERATIONS + 1):
        q = reward + kl_support.transition @ val
        greedy, target = _regularized_bellman_backup(
            q, kl_support.prior, kl_support.state_indices, kl_support.state_starts, tau
        )
        residual = float(np.max(np.abs(target - val)))
        if residual <= tol:
            full_value = np.zeros(model.n)
            full_value[kl_support.reachable] = val
            full_policy = model.expert.copy()
            full_policy[kl_support.edges] = greedy
            evaluation = _evaluate_normalized(model, full_policy)
            costs = np.r_[
                evaluation.cost_returns, trajectory_kl(model, evaluation.edge_occupancy)
            ]
            return TrajectoryDual(
                float(model.d0 @ full_value + budget_arr @ price_arr),
                full_value,
                full_policy,
                budget_arr - costs,
                residual,
                iteration,
                evaluation,
            )
        # The Newton step for T(V) - V exactly evaluates the greedy policy.
        weights = sparse.csr_matrix(
            (greedy, (kl_support.state_indices, edge_ids)),
            shape=kl_support.flow.shape,
        )
        val += _newton_bellman_step(kl_support, weights, target - val)
    raise RuntimeError(f"Trajectory KL dual failed Bellman residual check: {residual}")
