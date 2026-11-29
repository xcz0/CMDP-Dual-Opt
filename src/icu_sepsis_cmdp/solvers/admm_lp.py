"""Occupancy-space ADMM with a cached Cholesky factor for affine projection."""
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from ..mdp_ops import evaluate, recover_policy
from .common import SolverResult, budget_vector, trace_row, validate_iterations


def solve(model, budgets, *, max_iter=5000, log_every=50, rho=1., tol=1e-6,
          alpha=1., adaptive=False):
    """Stop when infinity norms of consensus and dual residuals both reach tol."""
    budgets = budget_vector(budgets)
    validate_iterations(max_iter, log_every, rho=rho, tol=tol)
    if not 0 < alpha < 2:
        raise ValueError("alpha must lie in (0, 2)")
    start = perf_counter()
    A = sparse.bmat([[model.B, None], [sparse.csr_matrix(model.C), sparse.eye(2)]], format="csr")
    AT = A.T.tocsr()
    b = np.r_[model.d0, budgets]
    c = np.r_[-model.r, 0., 0.]
    gram = (A @ AT).toarray(order="F")
    factor = cho_factor(gram, lower=True, overwrite_a=True, check_finite=False)
    z = np.zeros_like(c)
    u = np.zeros_like(c)
    trace = []
    status = "iteration_limit"
    init_s = perf_counter() - start
    diagnostic_s = 0.
    rho_updates = 0
    for k in range(1, max_iter + 1):
        w = z - u - c / rho
        projection_dual = cho_solve(factor, A @ w - b, check_finite=False)
        x = w - AT @ projection_dual
        previous = z
        relaxed = alpha * x + (1 - alpha) * previous
        z = np.maximum(0., relaxed + u)
        u += relaxed - z
        primal_residual = float(np.max(np.abs(x - z)))
        dual_residual = float(rho * np.max(np.abs(z - previous)))
        if max(primal_residual, dual_residual) <= tol:
            status = "converged"
        if k == 1 or k % log_every == 0 or k == max_iter or status == "converged":
            tick = perf_counter()
            policy = recover_policy(model, z[:-2])
            ev = evaluate(model, policy)
            prices = rho * projection_dual[-2:]
            row = trace_row(k, start, ev.returns, prices, budgets)
            row.update(primal_residual=primal_residual, dual_residual=dual_residual,
                       evaluations=len(trace) + 1)
            core_s = tick - start - diagnostic_s - init_s
            diagnostic_s += perf_counter() - tick
            row.update(core_s=core_s,
                       init_s=init_s, diagnostic_s=diagnostic_s, elapsed=perf_counter()-start,
                       rho=rho, updates=k)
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
    diagnostics = dict(primal_residual=primal_residual, dual_residual=dual_residual,
                       affine_residual=float(np.max(np.abs(A @ z - b))),
                       policy_evaluations=len(trace), rho_updates=rho_updates, final_rho=rho)
    return SolverResult(policy, ev.edge_occupancy, prices, trace, status, diagnostics,
                        flow_dual=rho * projection_dual[:-2])
