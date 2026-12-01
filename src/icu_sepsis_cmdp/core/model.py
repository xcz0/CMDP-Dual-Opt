"""Core CMDP model data structure and official ICU-Sepsis action decoding."""

from dataclasses import dataclass, field
from typing import Any, overload

import numpy as np

from .._types import ArrayLike, FloatArray, IntArray

ACTION_GRID_SIZE = 5


@dataclass
class Model:
    """Transient CMDP with N states and M safe edges ordered by (state, action).

    edge_transition[e, s_next] is P_E (M x N); B is the flow matrix (N x M).
    r[e] is one-step survival reward. C[:, e] is high-SOFA steps followed
    by weighted high-dose steps. d0 is a state distribution; expert is an
    edge-indexed policy conditional on the safe action set.
    """

    n: int
    states: IntArray
    actions: IntArray
    edge_transition: Any
    B: Any
    r: FloatArray
    C: FloatArray
    d0: FloatArray
    gamma: float
    expert: FloatArray
    raw_metrics: FloatArray | None = None
    audit: dict[str, Any] = field(default_factory=dict)


@overload
def action_levels(actions: int) -> tuple[int, int]: ...


@overload
def action_levels(actions: ArrayLike) -> tuple[IntArray, IntArray]: ...


def action_levels(
    actions: int | ArrayLike,
) -> tuple[int, int] | tuple[IntArray, IntArray]:
    """Decode the official action ID into (4-hour IV fluid, vasopressor) bins."""
    return np.divmod(actions, ACTION_GRID_SIZE)
