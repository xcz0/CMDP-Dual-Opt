"""Occupancy-space ADMM for three budgets on the reachable finite-KL support."""

from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from ..mdp_ops import evaluate, finite_kl_support, recover_policy, trajectory_kl
from .common import SolverResult, trace_row, validate_iterations
from .exp_common import trajectory_budgets, zero_radius
from .exp_projection import project_exp_cone


class _AffineProjection:
    """Eliminate the per-edge prior-mass equalities before factoring the budget/flow system."""

    def __init__(self, model, limits, reachable, edges):
        self.states = s = (np.cumsum(reachable) - 1)[model.states[edges]]
        self.prior = p = model.expert[edges]
        n, m = int(reachable.sum()), len(p)
        H = sparse.csr_matrix((np.ones(m), (s, np.arange(m))), shape=(n, m))
        p2 = np.bincount(s, p * p)
        self.weight = 1 / (1 + np.bincount(s) * p2)
        self.correction = p2 * self.weight
        # Projecting (mu,z) onto z=p*(H mu)[s] modifies the mu-mu block
        # of the identity to I - H.T diag(correction) H.
        self.F = sparse.vstack(
            (model.B[reachable][:, edges], model.C[:, edges]), format="csr"
        )
        self.FT = self.F.T.tocsr()
        sums = self.F @ H.T
        gram = self.F @ self.FT - sums @ sparse.diags(self.correction) @ sums.T
        gram += sparse.diags(np.r_[np.zeros(n), 1, 1])
        self.factor = splu(gram.tocsc())
        self.rhs = np.r_[model.d0[reachable], limits[:2]]
        self.radius = limits[2]

    def project(self, w, slack):
        first, mass, z = w.T
        s, p = self.states, self.prior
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
        price = self.factor.solve(residual)
        g = self.FT @ price
        mass = mass - g + (self.correction * np.bincount(s, g))[s]
        z = p * np.bincount(s, mass)[s]
        # first = -t, so the KL equality is -sum(first) + slack[2] = radius.
        tau = (-first.sum() + slack[2] - self.radius) / (len(first) + 1)
        prices = np.r_[price, tau]
        return np.column_stack((first + tau, mass, z)), slack - prices[-3:], prices


def solve(
    model,
    budgets,
    *,
    kl_budget,
    max_iter=20_000,
    log_every=50,
    rho=1.0,
    tol=1e-9,
    alpha=1.0,
):
    """Stop on the consensus residuals and re-evaluate every logged policy."""
    limits = trajectory_budgets(model, budgets, kl_budget)
    validate_iterations(max_iter, log_every, rho=rho, tol=tol)
    if not 0 < alpha < 2:
        raise ValueError("alpha must lie in (0, 2)")
    if kl_budget == 0:
        return zero_radius(model, limits)

    start = perf_counter()
    reachable, edges = finite_kl_support(model)
    projection = _AffineProjection(model, limits, reachable, edges)
    z = np.zeros((int(edges.sum()), 3))
    u = z.copy()
    slack = np.zeros(3)
    us = np.zeros(3)
    reward_step = model.r[edges] / rho
    trace = []
    status = "iteration_limit"
    for k in range(1, max_iter + 1):
        w = z - u
        w[:, 1] += reward_step
        x, xs, dual = projection.project(w, slack - us)
        prev, prev_slack = z, slack
        v = alpha * x + (1 - alpha) * prev + u
        vs = alpha * xs + (1 - alpha) * prev_slack + us
        z = project_exp_cone(v)
        slack = np.maximum(vs, 0)
        u, us = v - z, vs - slack
        primal = max(np.max(np.abs(x - z)), np.max(np.abs(xs - slack)))
        dual_res = rho * max(
            np.max(np.abs(z - prev)), np.max(np.abs(slack - prev_slack))
        )
        if max(primal, dual_res) <= tol:
            status = "converged"
        if k == 1 or k % log_every == 0 or k == max_iter or status == "converged":
            mu = np.zeros_like(model.r, dtype=float)
            mu[edges] = z[:, 1]
            policy = recover_policy(model, mu)
            ev = evaluate(model, policy)
            prices = rho * dual[-3:]
            row = trace_row(k, start, ev.returns, prices, limits)
            path_kl = trajectory_kl(model, ev.edge_occupancy)
            row.update(
                trajectory_kl=path_kl,
                violation_kl=path_kl - limits[2],
                primal_residual=primal,
                dual_residual=dual_res,
                updates=k,
                evaluations=len(trace) + 1,
            )
            trace.append(row)
        if status == "converged":
            break
    flow_dual = np.zeros(model.n)
    flow_dual[reachable] = rho * dual[:-3]
    return SolverResult(
        policy,
        ev.edge_occupancy,
        prices,
        trace,
        status,
        dict(
            primal_residual=primal,
            dual_residual=dual_res,
            policy_evaluations=len(trace),
        ),
        flow_dual=flow_dual,
    )
