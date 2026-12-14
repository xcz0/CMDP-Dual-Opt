"""Occupancy-space ADMM for three budgets on the reachable finite-KL support."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from ..._types import ArrayLike, FloatArray
from ...core import FiniteKLSupport, Model, finite_kl_subgraph
from ..admm_runner import ADMMRun
from ..base import SolverResult
from .common import trajectory_budgets, zero_radius
from .projection import project_exp_cone


class _AffineProjection:
    """Eliminate per-edge prior-mass equalities before factoring the flow system."""

    def __init__(
        self,
        model: Model,
        limits: FloatArray,
        support: FiniteKLSupport,
    ) -> None:
        self.edge_states = s = support.edge_states
        self.reference_policy = p = support.reference_policy
        n, m = support.n_states, support.n_edges

        incidence = sparse.csr_matrix((np.ones(m), (s, np.arange(m))), shape=(n, m))
        p2 = np.bincount(s, p * p)
        self.weight = 1.0 / (1.0 + np.bincount(s) * p2)
        self.correction = p2 * self.weight

        # Projecting (mu, z) onto z = p * (H mu)[s] modifies the mu-mu block
        # of the identity to I - H.T diag(correction) H.
        self.F = sparse.vstack(
            (support.flow, model.costs[:, support.edges]), format="csr"
        )
        self.FT = self.F.T.tocsr()
        sums = self.F @ incidence.T
        gram = self.F @ self.FT - sums @ sparse.diags(self.correction) @ sums.T
        gram += sparse.diags(np.r_[np.zeros(n), 1.0, 1.0])
        self.factor = splu(gram.tocsc())
        self.rhs = np.r_[support.initial_distribution, limits[:2]]
        self.radius = float(limits[2])

    def project(
        self, w: FloatArray, slack: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Project (triples, slack) onto the flow, prior-mass, and budget subspace."""
        first, mass, z = w.T
        s, p = self.edge_states, self.reference_policy
        # Orthogonal projection onto the prior-mass graph, followed by the
        # orthogonal correction within that graph for flow and clinical budgets.
        mass = (
            mass
            + (
                self.weight * np.bincount(s, p * z)
                - self.correction * np.bincount(s, mass)
            )[s]
        )
        residual = self.F @ mass - self.rhs
        residual[-2:] += slack[:2]
        price = np.asarray(self.factor.solve(residual), dtype=float)
        grad = self.FT @ price
        mass = mass - grad + (self.correction * np.bincount(s, grad))[s]
        z = p * np.bincount(s, mass)[s]
        # first = -t, so the KL equality is -sum(first) + slack[2] = radius.
        tau = (-first.sum() + slack[2] - self.radius) / (len(first) + 1)
        prices = np.r_[price, tau]
        return np.column_stack((first + tau, mass, z)), slack - prices[-3:], prices


def solve(
    model: Model,
    budgets: ArrayLike,
    *,
    kl_budget: float,
    max_iter: int = 20_000,
    log_every: int = 50,
    rho: float = 1.0,
    tol: float = 1e-9,
    alpha: float = 1.0,
) -> SolverResult:
    """Stop on the consensus residuals and re-evaluate every logged policy."""
    limits = trajectory_budgets(model, budgets, kl_budget)
    run = ADMMRun(model, max_iter, log_every, rho, tol, alpha)
    if kl_budget == 0:
        return zero_radius(model, limits)

    support = finite_kl_subgraph(model)
    projection = _AffineProjection(model, limits, support)
    z = np.zeros((support.n_edges, 3))
    u = z.copy()
    slack = np.zeros(3)
    u_slack = np.zeros(3)
    reward_step = model.reward[support.edges] / rho
    run.timer.finish_init()

    for k in range(1, max_iter + 1):
        w = z - u
        w[:, 1] += reward_step
        x, x_slack, dual = projection.project(w, slack - u_slack)
        prev_z, prev_slack = z, slack
        v = alpha * x + (1.0 - alpha) * prev_z + u
        v_slack = alpha * x_slack + (1.0 - alpha) * prev_slack + u_slack
        z = project_exp_cone(v)
        slack = np.maximum(v_slack, 0.0)
        u, u_slack = v - z, v_slack - slack

        primal_residual = float(
            np.maximum(np.max(np.abs(x - z)), np.max(np.abs(x_slack - slack)))
        )
        dual_residual = float(
            rho
            * np.maximum(np.max(np.abs(z - prev_z)), np.max(np.abs(slack - prev_slack)))
        )
        if run.record(
            k, rho, primal_residual, dual_residual, z[:, 1], dual[-3:], support
        ):
            break

    return run.result(support.expand_value(rho * dual[:-3]))
