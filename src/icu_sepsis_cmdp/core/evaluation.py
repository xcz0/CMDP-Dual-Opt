"""Exact Bellman evaluation, policy softmax, and occupancy recovery."""

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import splu
from scipy.special import entr, rel_entr

from .._types import ArrayLike, FloatArray, IntArray
from .model import Model

OCCUPANCY_THRESHOLD = 1e-9
DENSE_SOLVE_MAX_STATES = 1024
POLICY_SUM_TOL = 1e-10
NEGATIVE_OCCUPANCY_TOL = 1e-10


@dataclass
class Evaluation:
    """Exact statistics on N transient states and M safe edges.

    Cost rows are ordered high-SOFA steps, then weighted high-dose steps.
    State/edge occupancies count expected (discounted) visits.
    """

    edge_occupancy: FloatArray  # (M,)
    state_occupancy: FloatArray  # (N,)
    reward_return: float
    cost_returns: FloatArray  # (2,)
    reward_value: FloatArray  # (N,)
    cost_values: FloatArray  # (2, N)
    reward_q: FloatArray  # (M,)
    cost_q: FloatArray  # (2, M)

    kl_value: FloatArray | None = None  # optional future path KL from each state

    entropy_value: FloatArray | None = None

    @property
    def returns(self) -> FloatArray:
        """Reward, SOFA exposure, dose exposure in experiment table order."""
        return np.r_[self.reward_return, self.cost_returns]


def state_softmax(model: Model, logits: ArrayLike) -> FloatArray:
    """Normalize edge logits over each state's safe actions, stably."""
    logit_arr = np.asarray(logits, dtype=float)
    if logit_arr.shape != model.r.shape:
        raise ValueError("one logit is required per safe action")
    maxima = np.full(model.n, -np.inf)
    np.maximum.at(maxima, model.states, logit_arr)
    if not np.isfinite(maxima).all():
        raise ValueError("each state must have a finite maximum logit")
    weights = np.exp(logit_arr - maxima[model.states])
    totals = np.bincount(model.states, weights, minlength=model.n)
    return weights / totals[model.states]


def active_action_counts(model: Model, occupancy: ArrayLike) -> IntArray:
    """Count actions with positive occupancy above the support threshold per state."""
    occupancy_arr = np.asarray(occupancy, dtype=float)
    return np.bincount(
        model.states[occupancy_arr > OCCUPANCY_THRESHOLD], minlength=model.n
    )


def policy_structure(model: Model, occupancy: ArrayLike) -> dict[str, int | float]:
    """Summarize randomized states and extra active actions above threshold."""
    counts = active_action_counts(model, occupancy)
    return {
        "occupancy_threshold": OCCUPANCY_THRESHOLD,
        "randomized_states": int(np.count_nonzero(counts > 1)),
        "extra_actions": int(np.maximum(counts - 1, 0).sum()),
    }


def uniform_policy(model: Model) -> FloatArray:
    """Return the uniform policy over safe actions at each transient state."""
    counts = np.bincount(model.states, minlength=model.n)
    if (counts <= 0).any():
        raise ValueError("each state must have at least one safe action")
    return 1.0 / counts[model.states]


def recover_policy(model: Model, mu: ArrayLike) -> FloatArray:
    """Normalize nonnegative edge occupancy; use the safe clinician at zero mass."""
    mu_arr = np.asarray(mu, dtype=float)
    if (
        mu_arr.shape != model.r.shape
        or not np.isfinite(mu_arr).all()
        or np.any(mu_arr < -NEGATIVE_OCCUPANCY_TOL)
    ):
        raise ValueError("expected finite, nonnegative edge occupancy")
    mu_arr = np.maximum(mu_arr, 0.0)
    marginal = np.bincount(model.states, mu_arr, minlength=model.n)
    if not np.isfinite(marginal).all():
        raise ValueError("state occupancy must be finite")
    marginal = marginal[model.states]
    return np.divide(
        mu_arr,
        marginal,
        out=np.array(model.expert, dtype=float, copy=True),
        where=marginal > 0,
    )


def evaluate(
    model: Model,
    policy: ArrayLike,
    *,
    with_kl: bool = False,
    with_entropy: bool = False,
) -> Evaluation:
    """Validate an external policy and evaluate its values and occupancy."""
    policy_arr = np.asarray(policy, dtype=float)
    if (
        policy_arr.shape != model.r.shape
        or not np.isfinite(policy_arr).all()
        or (policy_arr < 0).any()
    ):
        raise ValueError(
            "policy must contain one nonnegative finite weight per safe action"
        )
    sums = np.bincount(model.states, policy_arr, minlength=model.n)
    if not np.allclose(sums, 1.0, atol=POLICY_SUM_TOL, rtol=0):
        raise ValueError("policy must sum to one in each state")
    if with_kl and (model.gamma != 1 or np.any((policy_arr > 0) & (model.expert == 0))):
        raise ValueError(
            "KL evaluation requires gamma=1 and positive prior on policy support"
        )
    return _evaluate_normalized(
        model, policy_arr, with_kl=with_kl, with_entropy=with_entropy
    )


def _factor_dense_bellman(
    policy_transition: sparse.csr_matrix, gamma: float
) -> tuple[FloatArray, NDArray[np.int32 | np.int64]]:
    """Factor I - gamma P_pi in column-major storage for LAPACK."""
    system = policy_transition.toarray(order="F")
    system *= -gamma
    system.flat[:: system.shape[0] + 1] += 1.0
    return lu_factor(system, overwrite_a=True, check_finite=False)


def _solve_bellman_system(
    model: Model,
    policy_transition: sparse.csr_matrix,
    rhs: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Solve (I - gamma P_pi) V = rhs and adjoint visits nu with one factorization."""
    # The small ICU system incurs substantial fill-in under sparse LU. Retain
    # sparse storage for larger state spaces to bound the dense working set.
    if model.n <= DENSE_SOLVE_MAX_STATES:
        lu = _factor_dense_bellman(policy_transition, model.gamma)
        values = np.asarray(lu_solve(lu, rhs, check_finite=False), dtype=float)
        nu = np.asarray(
            lu_solve(lu, model.d0, trans=1, check_finite=False), dtype=float
        )
        return values, nu

    system = sparse.eye(model.n, format="csc") - model.gamma * policy_transition.tocsc()
    factor = splu(system)
    values = np.asarray(factor.solve(rhs), dtype=float)
    nu = np.asarray(factor.solve(model.d0, trans="T"), dtype=float)
    return values, nu


def _evaluate_normalized(
    model: Model,
    policy_arr: FloatArray,
    *,
    with_kl: bool = False,
    with_entropy: bool = False,
) -> Evaluation:
    """Solve values and visits for a normalized policy on the chosen LP or KL support."""
    weights = sparse.csr_matrix(
        (policy_arr, (model.states, np.arange(len(policy_arr)))),
        shape=(model.n, len(policy_arr)),
    )
    policy_transition = cast(sparse.csr_matrix, weights @ model.edge_transition)
    signals = np.column_stack((model.r, model.C.T))
    rhs = np.asarray(weights @ signals, dtype=float)
    if with_kl:
        local_kl = np.bincount(
            model.states, rel_entr(policy_arr, model.expert), minlength=model.n
        )
        rhs = np.column_stack((rhs, local_kl))

    if with_entropy:
        local_entropy = np.bincount(model.states, entr(policy_arr), minlength=model.n)
        rhs = np.column_stack((rhs, local_entropy))

    values, nu = _solve_bellman_system(model, policy_transition, rhs)
    if not np.isfinite(values).all():
        raise ValueError("Bellman evaluation produced nonfinite values")
    if not np.isfinite(nu).all() or np.any(nu < -NEGATIVE_OCCUPANCY_TOL):
        raise ValueError("Bellman evaluation produced invalid state occupancy")
    # LU roundoff can give an unreachable state a slightly negative visit count.
    np.maximum(nu, 0.0, out=nu)
    q_values = signals + model.gamma * (model.edge_transition @ values[:, :3])
    returns = model.d0 @ values
    return Evaluation(
        edge_occupancy=policy_arr * nu[model.states],
        state_occupancy=nu,
        reward_return=float(returns[0]),
        cost_returns=returns[1:3],
        reward_value=values[:, 0],
        cost_values=values[:, 1:3].T,
        kl_value=values[:, 3] if with_kl else None,
        entropy_value=values[:, -1] if with_entropy else None,
        reward_q=q_values[:, 0],
        cost_q=q_values[:, 1:].T,
    )


def expert_budgets(model: Model, factor: float | ArrayLike = 0.9) -> FloatArray:
    """Scale the safe clinician's cumulative clinical costs by nonnegative factor(s)."""
    scale = np.asarray(factor, dtype=float)
    if scale.ndim not in (0, 1) or (scale.ndim == 1 and scale.shape != (2,)):
        raise ValueError("budget factor must be a scalar or two-element vector")
    if not np.isfinite(scale).all() or (scale < 0).any():
        raise ValueError("budget factor must be finite and nonnegative")
    return np.asarray(scale * evaluate(model, model.expert).cost_returns, dtype=float)
