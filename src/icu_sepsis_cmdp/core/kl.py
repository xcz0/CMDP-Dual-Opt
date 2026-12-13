"""Finite-KL support subgraphs and trajectory KL divergence operators."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import rel_entr

from .._types import ArrayLike, BoolArray, FloatArray, IntArray
from .model import Model


@dataclass(frozen=True)
class FiniteKLSupport:
    """Compact reachable positive-prior subgraph for trajectory-KL operators."""

    reachable: BoolArray
    edges: BoolArray
    state_indices: IntArray
    state_starts: IntArray
    prior: FloatArray
    transition: sparse.csr_matrix
    flow: sparse.csc_matrix
    d0: FloatArray

    @classmethod
    def from_masks(
        cls, model: Model, reachable: BoolArray, edges: BoolArray
    ) -> "FiniteKLSupport":
        """Compact a closed support or face without renormalizing its prior."""
        state_map = np.cumsum(reachable) - 1
        state_indices = state_map[model.states[edges]]
        state_starts = np.flatnonzero(np.r_[True, np.diff(state_indices) != 0])
        return cls(
            reachable=reachable,
            edges=edges,
            state_indices=state_indices,
            state_starts=state_starts,
            prior=model.expert[edges],
            transition=model.edge_transition[edges][:, reachable],
            flow=model.B[reachable][:, edges],
            d0=model.d0[reachable],
        )

    @property
    def n_states(self) -> int:
        return int(self.d0.size)

    @property
    def n_edges(self) -> int:
        return int(self.prior.size)

    def expand_occupancy(self, mass: FloatArray) -> FloatArray:
        """Lift compact edge mass to the full model, with zero outside support."""
        full = np.zeros(self.edges.size)
        full[self.edges] = mass
        return full


def finite_kl_support(
    model: Model, *, allowed: BoolArray | None = None
) -> tuple[BoolArray, BoolArray]:
    """Finite path KL permits only trajectories supported by the clinician."""
    positive = model.expert > 0
    if allowed is not None:
        positive &= allowed
    reachable = model.d0 > 0
    transition = model.edge_transition.astype(bool).T
    while True:
        edges = reachable[model.states] & positive
        expanded = reachable | (transition @ edges)
        if np.array_equal(reachable, expanded):
            return reachable, edges
        reachable = expanded


def finite_kl_subgraph(model: Model) -> FiniteKLSupport:
    """Build compact indices and sparse operators on reachable positive-prior edges."""
    reachable, edges = finite_kl_support(model)
    return FiniteKLSupport.from_masks(model, reachable, edges)


def trajectory_kl(model: Model, mu: ArrayLike) -> float:
    """Return the undiscounted path KL to the safe clinician, in nats per episode."""
    if model.gamma != 1:
        raise ValueError("trajectory KL requires gamma=1")
    mu_arr = np.asarray(mu, dtype=float)
    if (
        mu_arr.shape != model.r.shape
        or not np.isfinite(mu_arr).all()
        or (mu_arr < 0).any()
    ):
        raise ValueError("expected finite, nonnegative edge occupancy")
    visits = np.bincount(model.states, weights=mu_arr, minlength=model.n)
    reference = visits[model.states] * model.expert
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
        if arr.shape != model.r.shape or not np.isfinite(arr).all() or (arr < 0).any():
            raise ValueError(f"{name} must be finite and nonnegative on safe edges")
    total = float(mu_arr.sum())
    if total <= 0:
        raise ValueError("ref_occupancy must have positive total mass")
    visited = mu_arr > 0
    state_weights = (
        np.bincount(model.states, weights=mu_arr, minlength=model.n)[
            model.states[visited]
        ]
        / total
    )
    return max(
        float(np.sum(state_weights * rel_entr(ref_arr[visited], pol_arr[visited]))),
        0.0,
    )
