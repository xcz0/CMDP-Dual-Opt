"""Trajectory and visit-weighted KL divergences."""

import numpy as np
from scipy.special import rel_entr

from .._types import ArrayLike, FloatArray
from .model import Model


def trajectory_kl(model: Model, mu: ArrayLike) -> float:
    """Return the undiscounted path KL to the safe clinician, in nats per episode."""
    if model.discount_factor != 1:
        raise ValueError("trajectory KL requires gamma=1")
    mu_arr = np.asarray(mu, dtype=float)
    if (
        mu_arr.shape != model.reward.shape
        or not np.isfinite(mu_arr).all()
        or (mu_arr < 0).any()
    ):
        raise ValueError("expected finite, nonnegative edge occupancy")
    return occupancy_kl(model, mu_arr)


def occupancy_kl(model: Model, mu: FloatArray) -> float:
    """Path KL for an undiscounted occupancy from evaluation or averaging."""
    visits = np.bincount(model.edge_states, mu, minlength=model.n_states)
    reference = visits[model.edge_states] * model.reference_policy
    # rel_entr(0, 0) = 0 and rel_entr(x, 0) = inf for x > 0.
    return max(float(rel_entr(mu, reference).sum()), 0.0)


def visit_weighted_kl(
    model: Model,
    ref_occupancy: FloatArray,
    ref_policy: FloatArray,
    policy: FloatArray,
) -> float:
    """Return visit-weighted conditional KL D_KL(ref_policy || policy) on visited edges."""
    visited = ref_occupancy > 0
    visits = np.bincount(model.edge_states, ref_occupancy, minlength=model.n_states)
    state_weights = visits[model.edge_states[visited]] / ref_occupancy.sum()
    return max(
        float(np.sum(state_weights * rel_entr(ref_policy[visited], policy[visited]))),
        0.0,
    )
