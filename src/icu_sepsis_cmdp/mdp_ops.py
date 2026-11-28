"""Exact Bellman evaluation and occupancy measures on the safe action support."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .env_loader import Model


@dataclass
class Evaluation:
    """Rows of J, V and Q follow the order survival reward, SOFA, dose."""

    mu: np.ndarray
    nu: np.ndarray
    J: np.ndarray
    Q: np.ndarray
    V: np.ndarray


def state_softmax(model: Model, logits):
    """Normalize edge logits over each state's safe actions, stably."""
    logits = np.asarray(logits, dtype=float)
    if logits.shape != model.r.shape or np.isnan(logits).any() or np.isposinf(logits).any():
        raise ValueError("one finite or minus-infinity logit is required per safe action")
    maxima = np.full(model.n, -np.inf)
    np.maximum.at(maxima, model.states, logits)
    if not np.isfinite(maxima).all():
        raise ValueError("each state must have at least one finite logit")
    weights = np.exp(logits - maxima[model.states])
    totals = np.bincount(model.states, weights, minlength=model.n)
    return weights / totals[model.states]


def recover_policy(model: Model, mu):
    """Normalize nonnegative edge occupancy; use the safe clinician at zero mass."""
    mu = np.asarray(mu, dtype=float)
    if mu.shape != model.r.shape or not np.isfinite(mu).all() or np.any(mu < -1e-10):
        raise ValueError("expected finite, nonnegative edge occupancy")
    mu = np.maximum(mu, 0)
    marginal = np.bincount(model.states, mu, minlength=model.n)[model.states]
    return np.divide(mu, marginal, out=np.array(model.expert, dtype=float, copy=True),
                     where=marginal > 0)


def evaluate(model: Model, policy):
    """Reuse one LU factorization for three values and the adjoint visit counts."""
    policy = np.asarray(policy, dtype=float)
    if policy.shape != model.r.shape or not np.isfinite(policy).all() or (policy < 0).any():
        raise ValueError("policy must contain one nonnegative finite weight per safe action")
    sums = np.bincount(model.states, policy, minlength=model.n)
    if not np.allclose(sums, 1, atol=1e-10, rtol=0):
        raise ValueError("policy must sum to one in each state")
    weights = sparse.csr_matrix((policy, (model.states, np.arange(len(policy)))),
                                shape=(model.n, len(policy)))
    state_transition = weights @ model.P
    lu = splu((sparse.eye(model.n, format="csc") - model.gamma * state_transition).tocsc())
    signals = np.column_stack((model.r, model.C.T))
    values = lu.solve(weights @ signals)
    nu = lu.solve(model.d0, trans="T")
    q_values = signals + model.gamma * (model.P @ values)
    return Evaluation(mu=policy * nu[model.states], nu=nu, J=model.d0 @ values,
                      Q=q_values.T, V=values.T)
