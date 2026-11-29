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


def evaluate(model: Model, policy):
    """Reuse one LU factorization for three values and the adjoint visit counts."""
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
    q_values = signals + model.gamma * (model.edge_transition @ values)
    returns = model.d0 @ values
    return Evaluation(
        edge_occupancy=policy * nu[model.states],
        state_occupancy=nu,
        reward_return=float(returns[0]),
        cost_returns=returns[1:],
        reward_value=values[:, 0],
        cost_values=values[:, 1:].T,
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
