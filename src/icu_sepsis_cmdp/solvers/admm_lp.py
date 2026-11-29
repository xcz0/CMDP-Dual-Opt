"""Occupancy-space ADMM with a cached Cholesky factor for affine projection."""

from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from ..mdp_ops import evaluate, recover_policy
from .common import SolverResult, budget_vector, trace_row, validate_iterations


class _AffineProjection:
    """Cache the Cholesky factors of A Aᵀ for all projections onto A x = b."""

    def __init__(self, model, budgets):
        self.A = sparse.bmat(
            [[model.B, None], [sparse.csr_matrix(model.C), sparse.eye(2)]], format="csr"
        )
        self.transpose = self.A.T.tocsr()
        self.b = np.r_[model.d0, budgets]
        gram = (self.A @ self.transpose).toarray(order="F")
        self.factor = cho_factor(gram, lower=True, overwrite_a=True, check_finite=False)

    def project(self, w):
        projection_dual = cho_solve(
            self.factor, self.A @ w - self.b, check_finite=False
        )
        return w - self.transpose @ projection_dual, projection_dual


def solve(
    model,
    budgets,
    *,
    max_iter=5000,
    log_every=50,
    rho=1.0,
    tol=1e-6,
    alpha=1.0,
    adaptive=False,
):
    """Stop when infinity norms of consensus and dual residuals both reach tol."""
    budgets = budget_vector(budgets)
    validate_iterations(max_iter, log_every, rho=rho, tol=tol)
    if not 0 < alpha < 2:
        raise ValueError("alpha must lie in (0, 2)")
    start = perf_counter()
    projection = _AffineProjection(model, budgets)
    c = np.r_[-model.r, 0.0, 0.0]
    z = np.zeros_like(c)
    u = np.zeros_like(c)
    trace = []
    status = "iteration_limit"
    init_s = perf_counter() - start
    diagnostic_s = 0.0
    rho_updates = 0
    for k in range(1, max_iter + 1):
        w = z - u - c / rho
        x, projection_dual = projection.project(w)
        previous = z
        relaxed = alpha * x + (1 - alpha) * previous
        z = np.maximum(0.0, relaxed + u)
        u += relaxed - z
        primal_residual = float(np.max(np.abs(x - z)))
        dual_residual = float(rho * np.max(np.abs(z - previous)))
        if max(primal_residual, dual_residual) <= tol:
            status = "converged"
        if k == 1 or k % log_every == 0 or k == max_iter or status == "converged":
            tick = perf_counter()
            policy = recover_policy(model, z[:-2])
            ev = evaluate(model, policy)
            budget_multipliers = rho * projection_dual[-2:]
            row = trace_row(k, start, ev.returns, budget_multipliers, budgets)
            row.update(
                primal_residual=primal_residual,
                dual_residual=dual_residual,
                evaluations=len(trace) + 1,
            )
            core_s = tick - start - diagnostic_s - init_s
            diagnostic_s += perf_counter() - tick
            row.update(
                core_s=core_s,
                init_s=init_s,
                diagnostic_s=diagnostic_s,
                elapsed=perf_counter() - start,
                rho=rho,
                updates=k,
            )
            trace.append(row)
        if status == "converged" or k == max_iter:
            break
        if adaptive and k % 50 == 0:
            old_rho = rho
            if primal_residual > 10 * dual_residual:
                rho *= 2
            elif dual_residual > 10 * primal_residual:
                rho /= 2
            if rho != old_rho:
                u *= old_rho / rho
                rho_updates += 1
    diagnostics = dict(
        primal_residual=primal_residual,
        dual_residual=dual_residual,
        affine_residual=float(np.max(np.abs(projection.A @ z - projection.b))),
        policy_evaluations=len(trace),
        rho_updates=rho_updates,
        final_rho=rho,
    )
    return SolverResult(
        policy,
        ev.edge_occupancy,
        budget_multipliers,
        trace,
        status,
        diagnostics,
        flow_dual=rho * projection_dual[:-2],
    )
