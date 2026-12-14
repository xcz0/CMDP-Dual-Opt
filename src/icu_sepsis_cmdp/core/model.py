"""Core CMDP model data structure and official ICU-Sepsis action decoding."""

from dataclasses import dataclass
from typing import overload

import numpy as np
from scipy import sparse

from .._types import ArrayLike, FloatArray, IntArray

ACTION_GRID_SIZE = 5


@dataclass
class Model:
    """Transient CMDP with N states and M safe edges ordered by (state, action).

    edge_transition[e, s_next] is P_E (M x N); flow is the flow matrix (N x M).
    reward[e] is one-step survival reward. costs[:, e] is high-SOFA steps followed
    by weighted high-dose steps. initial_distribution sets the starting state law.
    reference_policy is an edge-indexed policy conditional on the safe action set.
    """

    n_states: int
    edge_states: IntArray
    edge_actions: IntArray
    edge_transition: sparse.csr_matrix
    flow: sparse.csc_matrix
    reward: FloatArray
    costs: FloatArray
    initial_distribution: FloatArray
    discount_factor: float
    reference_policy: FloatArray

    @property
    def n_edges(self) -> int:
        return int(self.reward.size)


@overload
def action_levels(actions: int) -> tuple[int, int]: ...


@overload
def action_levels(actions: ArrayLike) -> tuple[IntArray, IntArray]: ...


def action_levels(
    actions: int | ArrayLike,
) -> tuple[int, int] | tuple[IntArray, IntArray]:
    """Decode the official action ID into (4-hour IV fluid, vasopressor) bins."""
    return np.divmod(actions, ACTION_GRID_SIZE)
