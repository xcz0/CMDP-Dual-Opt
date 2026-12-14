"""Fixed-price Howard and regularized Newton-Bellman dual evaluators."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .._types import ArrayLike, FloatArray, IntArray
from .bellman import solve_newton_step
from .evaluation import Evaluation, evaluate_normalized
from .kl import occupancy_kl
from .model import Model
from .support import FiniteKLSupport, finite_kl_subgraph

MAX_POLICY_ITERATIONS = 1000
BELLMAN_TOL = 1e-12


def _dual_inputs(
    budgets: ArrayLike, prices: ArrayLike, size: int, tol: float
) -> tuple[FloatArray, FloatArray]:
    limits = np.asarray(budgets, dtype=float)
    x = np.asarray(prices, dtype=float)
    if (
        limits.shape != (size,)
        or not np.isfinite(limits).all()
        or (size == 3 and limits[2] < 0)
    ):
        raise ValueError("invalid budgets for fixed-price evaluation")
    if x.shape != (size,) or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("expected finite nonnegative dual prices")
    if not 0 < tol < np.inf:
        raise ValueError("Bellman tolerance must be positive and finite")
    return limits, x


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
    edges: IntArray | None = None,
    *,
    tol: float = BELLMAN_TOL,
) -> FixedPriceDual:
    """Howard policy iteration on safe edges. Return g, warm start, and residual."""
    limits, x = _dual_inputs(budgets, prices, 2, tol)
    return howard_iteration(model, limits, x, edges, tol=tol)


def howard_iteration(
    model: Model,
    budgets: FloatArray,
    prices: FloatArray,
    edges: IntArray | None = None,
    *,
    tol: float = BELLMAN_TOL,
) -> FixedPriceDual:
    """Start from the first edge per state or a previous greedy solution."""
    reward = model.reward - prices @ model.costs
    starts = np.searchsorted(model.edge_states, np.arange(model.n_states))
    edge_arr = starts if edges is None else edges
    residual = float("inf")
    # B[:, edge_arr].T is the deterministic policy's Bellman system.
    for _ in range(MAX_POLICY_ITERATIONS):
        value = spsolve(model.flow[:, edge_arr].T.tocsc(), reward[edge_arr])
        q = reward + model.discount_factor * (model.edge_transition @ value)
        best = np.maximum.reduceat(q, starts)
        residual = float(np.max(np.abs(best - value)))
        if residual <= tol:
            return FixedPriceDual(
                float(model.initial_distribution @ value + prices @ budgets),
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


def trajectory_kl_dual(
    model: Model,
    budgets: ArrayLike,
    prices: ArrayLike,
    *,
    support: FiniteKLSupport | None = None,
    value: FloatArray | None = None,
    tol: float = BELLMAN_TOL,
) -> TrajectoryDual:
    """Evaluate the three-price dual by regularized policy iteration on finite-KL."""
    if model.discount_factor != 1:
        raise ValueError("trajectory KL requires gamma=1")
    limits, x = _dual_inputs(budgets, prices, 3, tol)
    if support is None:
        support = finite_kl_subgraph(model)
    return trajectory_iteration(model, limits, x, support, value, tol=tol)


def trajectory_iteration(
    model: Model,
    budgets: FloatArray,
    prices: FloatArray,
    support: FiniteKLSupport,
    value: FloatArray | None = None,
    *,
    tol: float = BELLMAN_TOL,
) -> TrajectoryDual:
    """Newton-Bellman iteration, optionally seeded by the previous full value."""
    reward = model.reward[support.edges] - prices[:2] @ model.costs[:, support.edges]
    tau = float(prices[2])
    edge_ids = np.arange(support.n_edges)
    val = np.zeros(support.n_states) if value is None else value[support.reachable]
    residual = float("inf")

    for iteration in range(1, MAX_POLICY_ITERATIONS + 1):
        q = reward + support.edge_transition @ val
        greedy, target = _regularized_bellman_backup(q, support, tau)
        residual = float(np.max(np.abs(target - val)))
        if residual <= tol:
            full_value = support.expand_value(val)
            full_policy = support.expand_policy(model, greedy)
            evaluation = evaluate_normalized(model, full_policy)
            costs = np.r_[
                evaluation.cost_returns, occupancy_kl(model, evaluation.edge_occupancy)
            ]
            return TrajectoryDual(
                objective=float(
                    model.initial_distribution @ full_value + budgets @ prices
                ),
                value=full_value,
                policy=full_policy,
                budget_slack=budgets - costs,
                bellman_residual=residual,
                policy_evaluations=iteration,
                evaluation=evaluation,
            )
        # The Newton step for T(V) - V exactly evaluates the greedy policy.
        weights = sparse.csr_matrix(
            (greedy, (support.edge_states, edge_ids)),
            shape=support.flow.shape,
        )
        val += solve_newton_step(support, weights, target - val)
    raise RuntimeError(f"Trajectory KL dual failed Bellman residual check: {residual}")
