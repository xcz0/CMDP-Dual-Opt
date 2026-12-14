"""Policy normalization, occupancy recovery, and action support statistics."""

import numpy as np

from .._types import ArrayLike, FloatArray, IntArray
from .model import Model

OCCUPANCY_THRESHOLD = 1e-9
POLICY_SUM_TOL = 1e-10
NEGATIVE_OCCUPANCY_TOL = 1e-10


def validate_policy(
    model: Model, policy: ArrayLike, *, with_kl: bool = False
) -> FloatArray:
    """Return validated conditional probabilities indexed by safe edges."""
    policy_arr = np.asarray(policy, dtype=float)
    if (
        policy_arr.shape != model.reward.shape
        or not np.isfinite(policy_arr).all()
        or (policy_arr < 0).any()
    ):
        raise ValueError(
            "policy must contain one nonnegative finite weight per safe action"
        )
    sums = np.bincount(model.edge_states, policy_arr, minlength=model.n_states)
    if not np.allclose(sums, 1.0, atol=POLICY_SUM_TOL, rtol=0):
        raise ValueError("policy must sum to one in each state")
    if with_kl and (
        model.discount_factor != 1
        or np.any((policy_arr > 0) & (model.reference_policy == 0))
    ):
        raise ValueError(
            "KL evaluation requires gamma=1 and positive prior on policy support"
        )
    return policy_arr


def state_softmax(model: Model, logits: ArrayLike) -> FloatArray:
    """Normalize edge logits over each state's safe actions, stably."""
    logit_arr = np.asarray(logits, dtype=float)
    if logit_arr.shape != model.reward.shape:
        raise ValueError("one logit is required per safe action")
    maxima = np.full(model.n_states, -np.inf)
    np.maximum.at(maxima, model.edge_states, logit_arr)
    if not np.isfinite(maxima).all():
        raise ValueError("each state must have a finite maximum logit")
    weights = np.exp(logit_arr - maxima[model.edge_states])
    totals = np.bincount(model.edge_states, weights, minlength=model.n_states)
    return weights / totals[model.edge_states]


def active_action_counts(model: Model, occupancy: ArrayLike) -> IntArray:
    """Count actions with positive occupancy above the support threshold per state."""
    occupancy_arr = np.asarray(occupancy, dtype=float)
    return np.bincount(
        model.edge_states[occupancy_arr > OCCUPANCY_THRESHOLD], minlength=model.n_states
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
    counts = np.bincount(model.edge_states, minlength=model.n_states)
    if (counts <= 0).any():
        raise ValueError("each state must have at least one safe action")
    return 1.0 / counts[model.edge_states]


def recover_policy(model: Model, mu: ArrayLike) -> FloatArray:
    """Normalize nonnegative edge occupancy; use the safe clinician at zero mass."""
    mu_arr = np.asarray(mu, dtype=float)
    if (
        mu_arr.shape != model.reward.shape
        or not np.isfinite(mu_arr).all()
        or np.any(mu_arr < -NEGATIVE_OCCUPANCY_TOL)
    ):
        raise ValueError("expected finite, nonnegative edge occupancy")
    mu_arr = np.maximum(mu_arr, 0.0)
    marginal = np.bincount(model.edge_states, mu_arr, minlength=model.n_states)
    if not np.isfinite(marginal).all():
        raise ValueError("state occupancy must be finite")
    marginal = marginal[model.edge_states]
    return np.divide(
        mu_arr,
        marginal,
        out=np.array(model.reference_policy, dtype=float, copy=True),
        where=marginal > 0,
    )
