"""Exact Bellman evaluation and occupancy measures on the safe action support."""

from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy import sparse
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import splu, spsolve
from scipy.special import rel_entr

from .env_loader import Model


@dataclass
class Evaluation:
    """Exact statistics on N transient states and M safe edges.

    Cost rows are ordered high-SOFA steps, then weighted high-dose steps.
    State/edge occupancies count expected (discounted) visits.
    """

    edge_occupancy: np.ndarray  # (M,)
    state_occupancy: np.ndarray  # (N,)
    reward_return: float
    cost_returns: np.ndarray  # (2,)
    reward_value: np.ndarray  # (N,)
    cost_values: np.ndarray  # (2, N)
    reward_q: np.ndarray  # (M,)
    cost_q: np.ndarray  # (2, M)

    kl_value: np.ndarray | None = None  # optional future path KL from each state

    @property
    def returns(self) -> np.ndarray:
        """Reward, SOFA exposure, dose exposure in experiment table order."""
        return np.r_[self.reward_return, self.cost_returns]


def state_softmax(model: Model, logits):
    """Normalize edge logits over each state's safe actions, stably."""
    logits = np.asarray(logits, dtype=float)
    if (
        logits.shape != model.r.shape
        or np.isnan(logits).any()
        or np.isposinf(logits).any()
    ):
        raise ValueError(
            "one finite or minus-infinity logit is required per safe action"
        )
    maxima = np.full(model.n, -np.inf)
    np.maximum.at(maxima, model.states, logits)
    if not np.isfinite(maxima).all():
        raise ValueError("each state must have at least one finite logit")
    weights = np.exp(logits - maxima[model.states])
    totals = np.bincount(model.states, weights, minlength=model.n)
    return weights / totals[model.states]


OCCUPANCY_THRESHOLD = 1e-9


def active_action_counts(model: Model, occupancy):
    """Count actions with positive occupancy above the support threshold per state."""
    return np.bincount(model.states[occupancy > OCCUPANCY_THRESHOLD], minlength=model.n)


def recover_policy(model: Model, mu):
    """Normalize nonnegative edge occupancy; use the safe clinician at zero mass."""
    mu = np.asarray(mu, dtype=float)
    if mu.shape != model.r.shape or not np.isfinite(mu).all() or np.any(mu < -1e-10):
        raise ValueError("expected finite, nonnegative edge occupancy")
    mu = np.maximum(mu, 0)
    marginal = np.bincount(model.states, mu, minlength=model.n)[model.states]
    return np.divide(
        mu,
        marginal,
        out=np.array(model.expert, dtype=float, copy=True),
        where=marginal > 0,
    )


def finite_kl_support(model):
    """Finite path KL permits only trajectories supported by the clinician."""
    reachable = model.d0 > 0
    transition = model.edge_transition.astype(bool).T
    while True:
        edges = reachable[model.states] & (model.expert > 0)
        expanded = reachable | (transition @ edges)
        if np.array_equal(reachable, expanded):
            return reachable, edges
        reachable = expanded


def trajectory_kl(model: Model, mu) -> float:
    """Return the undiscounted path KL to the safe clinician, in nats per episode."""
    if model.gamma != 1:
        raise ValueError("trajectory KL requires gamma=1")
    mu = np.asarray(mu, dtype=float)
    if mu.shape != model.r.shape or not np.isfinite(mu).all() or (mu < 0).any():
        raise ValueError("expected finite, nonnegative edge occupancy")
    visits = np.bincount(model.states, weights=mu, minlength=model.n)
    reference = visits[model.states] * model.expert
    # rel_entr(0, 0) = 0 and rel_entr(x, 0) = inf for x > 0.
    return max(float(rel_entr(mu, reference).sum()), 0.0)


def evaluate(model: Model, policy, *, with_kl=False):
    """Solve reward, costs, optional path KL and adjoint visits with one factorization."""
    policy = np.asarray(policy, dtype=float)
    if (
        policy.shape != model.r.shape
        or not np.isfinite(policy).all()
        or (policy < 0).any()
    ):
        raise ValueError(
            "policy must contain one nonnegative finite weight per safe action"
        )
    sums = np.bincount(model.states, policy, minlength=model.n)
    if not np.allclose(sums, 1, atol=1e-10, rtol=0):
        raise ValueError("policy must sum to one in each state")
    weights = sparse.csr_matrix(
        (policy, (model.states, np.arange(len(policy)))), shape=(model.n, len(policy))
    )
    policy_transition = cast(sparse.csr_matrix, weights @ model.edge_transition)
    signals = np.column_stack((model.r, model.C.T))
    rhs = weights @ signals
    if with_kl:
        if model.gamma != 1 or np.any((policy > 0) & (model.expert == 0)):
            raise ValueError(
                "KL evaluation requires gamma=1 and positive prior on policy support"
            )
        local_kl = np.bincount(
            model.states, rel_entr(policy, model.expert), minlength=model.n
        )
        rhs = np.column_stack((rhs, local_kl))
    # The small ICU system incurs substantial fill-in under sparse LU. Retain
    # sparse storage for larger state spaces to bound the dense working set.
    if model.n <= 1024:
        system = policy_transition.toarray(order="F")
        system *= -model.gamma
        system.flat[:: model.n + 1] += 1
        lu = lu_factor(system, overwrite_a=True, check_finite=False)
        values = lu_solve(lu, rhs, check_finite=False)
        nu = lu_solve(lu, model.d0, trans=1, check_finite=False)
    else:
        system = (
            sparse.eye(model.n, format="csc") - model.gamma * policy_transition.tocsc()
        )
        factor = splu(system)
        values = factor.solve(rhs)
        nu = factor.solve(model.d0, trans="T")
    q_values = signals + model.gamma * (model.edge_transition @ values[:, :3])
    returns = model.d0 @ values
    return Evaluation(
        edge_occupancy=policy * nu[model.states],
        state_occupancy=nu,
        reward_return=float(returns[0]),
        cost_returns=returns[1:3],
        reward_value=values[:, 0],
        cost_values=values[:, 1:3].T,
        kl_value=values[:, 3] if with_kl else None,
        reward_q=q_values[:, 0],
        cost_q=q_values[:, 1:].T,
    )


def fixed_price_dual(model, budgets, prices, edges=None, *, tol=1e-12):
    """Howard policy iteration on safe edges. Return g, warm start and residual."""
    prices = np.asarray(prices, dtype=float)
    if prices.shape != (2,) or not np.isfinite(prices).all() or (prices < 0).any():
        raise ValueError("dual prices must be two nonnegative finite numbers")
    budgets = np.asarray(budgets, dtype=float)
    if budgets.shape != (2,) or not np.isfinite(budgets).all():
        raise ValueError("dual evaluation requires two finite budgets")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("Bellman residual tolerance must be positive and finite")
    reward = model.r - prices @ model.C
    starts = np.searchsorted(model.states, np.arange(model.n))
    if edges is None:
        edges = starts.copy()
    else:
        edges = np.asarray(edges)
        if (
            edges.shape != starts.shape
            or not np.issubdtype(edges.dtype, np.integer)
            or (edges < 0).any()
            or (edges >= len(reward)).any()
            or not np.array_equal(model.states[edges], np.arange(model.n))
        ):
            raise ValueError("warm start requires one safe edge per state")
    # B[:, edges].T is the deterministic policy's Bellman system.
    for _ in range(1000):
        value = spsolve(model.B[:, edges].T.tocsc(), reward[edges])
        q = reward + model.gamma * (model.edge_transition @ value)
        best = np.maximum.reduceat(q, starts)
        residual = float(np.max(np.abs(best - value)))
        if residual <= tol:
            return float(model.d0 @ value + prices @ budgets), edges, residual
        # A stable tie break avoids cycling between equivalent policies.
        candidates = np.where(q == best[model.states], np.arange(len(q)), len(q))
        greedy = np.minimum.reduceat(candidates, starts)
        edges = np.where(best - q[edges] > tol / 4, greedy, edges)
    raise RuntimeError(
        f"Dual policy iteration failed Bellman residual check: {residual}"
    )


@dataclass
class TrajectoryDual:
    """Fixed-price optimum. At zero KL price the slack is a subgradient."""

    objective: float
    value: np.ndarray
    policy: np.ndarray
    budget_slack: np.ndarray
    bellman_residual: float


def trajectory_kl_dual(model, budgets, prices, *, tol=1e-12) -> TrajectoryDual:
    """Evaluate the three-price dual by regularized policy iteration on finite-KL paths."""
    budgets = np.asarray(budgets, dtype=float)
    prices = np.asarray(prices, dtype=float)
    if model.gamma != 1:
        raise ValueError("trajectory KL requires gamma=1")
    if budgets.shape != (3,) or not np.isfinite(budgets).all() or budgets[2] < 0:
        raise ValueError("expected three finite budgets with a nonnegative KL radius")
    if prices.shape != (3,) or not np.isfinite(prices).all() or (prices < 0).any():
        raise ValueError("expected three finite nonnegative prices")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("Bellman residual tolerance must be positive and finite")

    reachable, edges = finite_kl_support(model)
    states = (reachable.cumsum() - 1)[model.states[edges]]
    starts = np.flatnonzero(np.r_[True, np.diff(states) != 0])
    prior = model.expert[edges]
    reward = model.r[edges] - prices[:2] @ model.C[:, edges]
    tau = prices[2]
    transition = model.edge_transition[edges][:, reachable]
    flow = model.B[reachable][:, edges]
    edge_ids = np.arange(len(prior))
    value = np.zeros(flow.shape[0])

    for _ in range(1000):
        q = reward + transition @ value
        best = np.maximum.reduceat(q, starts)
        if tau > 0:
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
        else:
            greedy = np.zeros_like(prior)
            winners = np.minimum.reduceat(
                np.where(q == best[states], edge_ids, len(prior)), starts
            )
            greedy[winners] = 1
            target = best
        residual = float(np.max(np.abs(target - value)))
        if residual <= tol:
            full_value = np.zeros(model.n)
            full_value[reachable] = value
            full_policy = model.expert.copy()
            full_policy[edges] = greedy
            evaluation = evaluate(model, full_policy)
            costs = np.r_[
                evaluation.cost_returns, trajectory_kl(model, evaluation.edge_occupancy)
            ]
            return TrajectoryDual(
                float(model.d0 @ full_value + budgets @ prices),
                full_value,
                full_policy,
                budgets - costs,
                residual,
            )
        # The Newton step for T(V) - V exactly evaluates the greedy policy.
        weights = sparse.csr_matrix((greedy, (states, edge_ids)), shape=flow.shape)
        delta = spsolve((weights @ flow.T).tocsc(), target - value)
        value += np.asarray(delta)
    raise RuntimeError(f"Trajectory KL dual failed Bellman residual check: {residual}")
