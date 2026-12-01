"""Occupancy-space ADMM for three budgets on the reachable finite-KL support."""

from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from ..._types import ArrayLike, BoolArray, FloatArray
from ...core.evaluation import Evaluation, evaluate, recover_policy
from ...core.kl import compress_kl_support, finite_kl_support, trajectory_kl
from ...core.model import Model
from ..base import (
    RunTimer,
    SolverResult,
    trace_row,
    validate_iterations,
    validate_relaxation,
)
from .common import trajectory_budgets, zero_radius
from .projection import project_exp_cone


class _AffineProjection:
    """Eliminate per-edge prior-mass equalities before factoring the flow system."""

    def __init__(
        self,
        model: Model,
        limits: FloatArray,
        reachable: BoolArray,
        edges: BoolArray,
    ) -> None:
        support = compress_kl_support(model, reachable, edges)
        self.states = s = support.state_indices
        self.prior = p = support.prior
        n, m = support.n_states, support.n_edges

        incidence = sparse.csr_matrix((np.ones(m), (s, np.arange(m))), shape=(n, m))
        p2 = np.bincount(s, p * p)
        self.weight = 1.0 / (1.0 + np.bincount(s) * p2)
        self.correction = p2 * self.weight

        # Projecting (mu, z) onto z = p * (H mu)[s] modifies the mu-mu block
        # of the identity to I - H.T diag(correction) H.
        self.F = sparse.vstack((support.flow, model.C[:, edges]), format="csr")
        self.FT = self.F.T.tocsr()
        sums = self.F @ incidence.T
        gram = self.F @ self.FT - sums @ sparse.diags(self.correction) @ sums.T
        gram += sparse.diags(np.r_[np.zeros(n), 1.0, 1.0])
        self.factor = splu(gram.tocsc())
        self.rhs = np.r_[support.d0, limits[:2]]
        self.radius = float(limits[2])

    def project(
        self, w: FloatArray, slack: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Project (triples, slack) onto the flow, prior-mass, and budget subspace."""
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
        price = np.asarray(self.factor.solve(residual), dtype=float)
        grad = self.FT @ price
        mass = mass - grad + (self.correction * np.bincount(s, grad))[s]
        z = p * np.bincount(s, mass)[s]
        # first = -t, so the KL equality is -sum(first) + slack[2] = radius.
        tau = (-first.sum() + slack[2] - self.radius) / (len(first) + 1)
        prices = np.r_[price, tau]
        return np.column_stack((first + tau, mass, z)), slack - prices[-3:], prices


def _record_checkpoint(
    model: Model,
    limits: FloatArray,
    edges: BoolArray,
    timer: RunTimer,
    iteration: int,
    z: FloatArray,
    dual: FloatArray,
    rho: float,
    primal_residual: float,
    dual_residual: float,
    evaluations_count: int,
) -> tuple[FloatArray, Evaluation, FloatArray, dict[str, Any]]:
    tick, core_s = timer.begin_diagnostic()
    mu = np.zeros_like(model.r, dtype=float)
    mu[edges] = z[:, 1]
    policy = recover_policy(model, mu)
    evaluation = evaluate(model, policy)
    prices = rho * dual[-3:]
    row = trace_row(
        iteration, timer.start, evaluation.returns, prices, limits
    )
    path_kl = trajectory_kl(model, evaluation.edge_occupancy)
    row.update(
        trajectory_kl=path_kl,
        violation_kl=path_kl - limits[2],
        primal_residual=primal_residual,
        dual_residual=dual_residual,
        evaluations=evaluations_count,
    )
    row.update(timer.end_diagnostic(tick, core_s))
    row.update(rho=rho, updates=iteration)
    return policy, evaluation, prices, row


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
    validate_iterations(max_iter, log_every, rho=rho, tol=tol)
    validate_relaxation(alpha)
    if kl_budget == 0:
        return zero_radius(model, limits)

    timer = RunTimer()
    reachable, edges = finite_kl_support(model)
    projection = _AffineProjection(model, limits, reachable, edges)
    z = np.zeros((int(edges.sum()), 3))
    u = z.copy()
    slack = np.zeros(3)
    u_slack = np.zeros(3)
    reward_step = model.r[edges] / rho
    trace: list[dict[str, Any]] = []
    status = "iteration_limit"
    timer.finish_init()

    primal_residual = float("inf")
    dual_residual = float("inf")
    dual = np.zeros(int(reachable.sum()) + 3)
    last_eval: tuple[FloatArray, Evaluation, FloatArray] | None = None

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
            max(np.max(np.abs(x - z)), np.max(np.abs(x_slack - slack)))
        )
        dual_residual = float(
            rho
            * max(np.max(np.abs(z - prev_z)), np.max(np.abs(slack - prev_slack)))
        )
        if max(primal_residual, dual_residual) <= tol:
            status = "converged"
        if k == 1 or k % log_every == 0 or k == max_iter or status == "converged":
            policy, ev, prices, row = _record_checkpoint(
                model,
                limits,
                edges,
                timer,
                k,
                z,
                dual,
                rho,
                primal_residual,
                dual_residual,
                len(trace) + 1,
            )
            trace.append(row)
            last_eval = (policy, ev, prices)
        if status == "converged":
            break

    assert last_eval is not None
    policy, ev, prices = last_eval
    flow_dual = np.zeros(model.n)
    flow_dual[reachable] = rho * dual[:-3]
    return SolverResult(
        policy,
        ev.edge_occupancy,
        prices,
        trace,
        status,
        dict(
            primal_residual=primal_residual,
            dual_residual=dual_residual,
            policy_evaluations=len(trace),
        ),
        flow_dual=flow_dual,
    )
