"""Trajectory and visit-weighted KL divergences."""

import numpy as np
from scipy.special import rel_entr

from .._types import ArrayLike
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
    visits = np.bincount(model.edge_states, weights=mu_arr, minlength=model.n_states)
    reference = visits[model.edge_states] * model.reference_policy
    # rel_entr(0, 0) = 0 and rel_entr(x, 0) = inf for x > 0.
    return max(float(rel_entr(mu_arr, reference).sum()), 0.0)


def visit_weighted_kl(
    model: Model,
    ref_occupancy: ArrayLike,
    ref_policy: ArrayLike,
    policy: ArrayLike,
) -> float:
    """Return visit-weighted conditional KL D_KL(ref_policy || policy) on visited edges."""
    mu_arr = np.asarray(ref_occupancy, dtype=float)
    ref_arr = np.asarray(ref_policy, dtype=float)
    pol_arr = np.asarray(policy, dtype=float)
    for name, arr in (
        ("ref_occupancy", mu_arr),
        ("ref_policy", ref_arr),
        ("policy", pol_arr),
    ):
        if (
            arr.shape != model.reward.shape
            or not np.isfinite(arr).all()
            or (arr < 0).any()
        ):
            raise ValueError(f"{name} must be finite and nonnegative on safe edges")
    total = float(mu_arr.sum())
    if total <= 0:
        raise ValueError("ref_occupancy must have positive total mass")
    visited = mu_arr > 0
    state_weights = (
        np.bincount(model.edge_states, weights=mu_arr, minlength=model.n_states)[
            model.edge_states[visited]
        ]
        / total
    )
    return max(
        float(np.sum(state_weights * rel_entr(ref_arr[visited], pol_arr[visited]))),
        0.0,
    )
