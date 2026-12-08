"""Composite mirror step on the reachable action support."""

import numpy as np

from ..._types import BoolArray, FloatArray
from ...core import Evaluation, Model


def mirror_increment(
    model: Model,
    ev: Evaluation,
    logits: FloatArray,
    prices: FloatArray,
    eta: float,
    tau: float,
    active: BoolArray,
    log_reference: FloatArray,
    *,
    entropy: bool = False,
) -> FloatArray:
    """Put the current action penalty in the prox and future penalty in Q."""
    future = ev.entropy_value if entropy else ev.kl_value
    assert future is not None
    q = ev.reward_q - prices[:2] @ ev.cost_q
    q += (tau if entropy else -tau) * (model.edge_transition @ future)
    delta = np.zeros_like(q)
    delta[active] = (
        eta / (1 + eta * tau) * (q[active] + tau * (log_reference - logits[active]))
    )
    return delta
