"""Exact evaluation of policy values, occupancies, and returns."""

from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy import sparse
from scipy.special import entr, rel_entr

from .._types import ArrayLike, FloatArray
from .bellman import solve_values_and_visits
from .model import Model
from .policy import NEGATIVE_OCCUPANCY_TOL, validate_policy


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


def evaluate(
    model: Model,
    policy: ArrayLike,
    *,
    with_kl: bool = False,
    with_entropy: bool = False,
) -> Evaluation:
    """Validate an external policy and evaluate its values and occupancy."""
    policy_arr = validate_policy(model, policy, with_kl=with_kl)
    return evaluate_normalized(
        model, policy_arr, with_kl=with_kl, with_entropy=with_entropy
    )


def evaluate_normalized(
    model: Model,
    policy_arr: FloatArray,
    *,
    with_kl: bool = False,
    with_entropy: bool = False,
) -> Evaluation:
    """Evaluate a known normalized, nonnegative policy without revalidating it.

    KL requires undiscounted dynamics and positive prior wherever policy is positive.
    """
    weights = sparse.csr_matrix(
        (policy_arr, (model.edge_states, np.arange(model.n_edges))),
        shape=(model.n_states, model.n_edges),
    )
    policy_transition = cast(sparse.csr_matrix, weights @ model.edge_transition)
    signals = np.column_stack((model.reward, model.costs.T))
    rhs = np.asarray(weights @ signals, dtype=float)
    if with_kl:
        local_kl = np.bincount(
            model.edge_states,
            rel_entr(policy_arr, model.reference_policy),
            minlength=model.n_states,
        )
        rhs = np.column_stack((rhs, local_kl))

    if with_entropy:
        local_entropy = np.bincount(
            model.edge_states, entr(policy_arr), minlength=model.n_states
        )
        rhs = np.column_stack((rhs, local_entropy))

    values, nu = solve_values_and_visits(model, policy_transition, rhs)
    if not np.isfinite(values).all():
        raise ValueError("Bellman evaluation produced nonfinite values")
    if not np.isfinite(nu).all() or np.any(nu < -NEGATIVE_OCCUPANCY_TOL):
        raise ValueError("Bellman evaluation produced invalid state occupancy")
    # LU roundoff can give an unreachable state a slightly negative visit count.
    np.maximum(nu, 0.0, out=nu)
    q_values = signals + model.discount_factor * (model.edge_transition @ values[:, :3])
    returns = model.initial_distribution @ values
    return Evaluation(
        edge_occupancy=policy_arr * nu[model.edge_states],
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
    return np.asarray(
        scale * evaluate(model, model.reference_policy).cost_returns, dtype=float
    )
