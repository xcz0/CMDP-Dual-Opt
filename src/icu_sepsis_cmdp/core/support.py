"""Finite-KL support subgraphs and mappings to the full model."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .._types import BoolArray, FloatArray, IntArray
from .model import Model


@dataclass(frozen=True)
class FiniteKLSupport:
    """Compact reachable positive-prior subgraph for trajectory-KL operators."""

    reachable: BoolArray
    edges: BoolArray
    edge_states: IntArray
    state_starts: IntArray
    reference_policy: FloatArray
    edge_transition: sparse.csr_matrix
    flow: sparse.csc_matrix
    initial_distribution: FloatArray

    @classmethod
    def from_masks(
        cls, model: Model, reachable: BoolArray, edges: BoolArray
    ) -> "FiniteKLSupport":
        """Compact a closed support or face without renormalizing its prior."""
        state_map = np.cumsum(reachable) - 1
        edge_states = state_map[model.edge_states[edges]]
        state_starts = np.flatnonzero(np.r_[True, np.diff(edge_states) != 0])
        return cls(
            reachable=reachable,
            edges=edges,
            edge_states=edge_states,
            state_starts=state_starts,
            reference_policy=model.reference_policy[edges],
            edge_transition=model.edge_transition[edges][:, reachable],
            flow=model.flow[reachable][:, edges],
            initial_distribution=model.initial_distribution[reachable],
        )

    @property
    def n_states(self) -> int:
        return int(self.initial_distribution.size)

    @property
    def n_edges(self) -> int:
        return int(self.reference_policy.size)

    def restrict_model(self, model: Model) -> Model:
        """Slice the operators without redistributing excluded prior mass.

        On a proper face the sliced prior may be subnormalized. Its Bellman
        certificate must account for the missing mass before policy evaluation.
        """
        return Model(
            n_states=self.n_states,
            edge_states=self.edge_states,
            edge_actions=model.edge_actions[self.edges],
            edge_transition=self.edge_transition,
            flow=self.flow,
            reward=model.reward[self.edges],
            costs=model.costs[:, self.edges],
            initial_distribution=self.initial_distribution,
            discount_factor=model.discount_factor,
            reference_policy=self.reference_policy,
        )

    def expand_value(self, value: FloatArray) -> FloatArray:
        """Assign zero value to states outside the compact graph."""
        full = np.zeros(self.reachable.size)
        full[self.reachable] = value
        return full

    def expand_policy(self, model: Model, policy: FloatArray) -> FloatArray:
        """Use the reference policy only at unreachable states."""
        full = model.reference_policy.copy()
        full[self.reachable[model.edge_states]] = 0.0
        full[self.edges] = policy
        return full

    def expand_occupancy(self, mass: FloatArray) -> FloatArray:
        """Lift compact edge mass to the full model, with zero outside support."""
        full = np.zeros(self.edges.size)
        full[self.edges] = mass
        return full


def finite_kl_support(
    model: Model, *, allowed: BoolArray | None = None
) -> tuple[BoolArray, BoolArray]:
    """Finite path KL permits only trajectories supported by the clinician."""
    positive = model.reference_policy > 0
    if allowed is not None:
        positive &= allowed
    reachable = model.initial_distribution > 0
    edge_transition = model.edge_transition.astype(bool).T
    while True:
        edges = reachable[model.edge_states] & positive
        expanded = reachable | (edge_transition @ edges)
        if np.array_equal(reachable, expanded):
            return reachable, edges
        reachable = expanded


def finite_kl_subgraph(model: Model) -> FiniteKLSupport:
    """Build compact indices and sparse operators on reachable positive-prior edges."""
    reachable, edges = finite_kl_support(model)
    return FiniteKLSupport.from_masks(model, reachable, edges)


def support_model(model: Model) -> Model:
    """Restrict a model to all reachable edges with positive prior."""
    return finite_kl_subgraph(model).restrict_model(model)
