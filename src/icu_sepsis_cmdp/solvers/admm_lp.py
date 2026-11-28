"""Occupancy-space ADMM with a cached Cholesky factor for affine projection."""
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from ..mdp_ops import evaluate, recover_policy
from .common import SolverResult, budget_vector, trace_row, validate_iterations


def solve(model, budgets, *, max_iter=5000, log_every=50, rho=1., tol=1e-6):
    """Stop when infinity norms of consensus and dual residuals both reach tol."""
    budgets = budget_vector(budgets)
    validate_iterations(max_iter, log_every, rho=rho, tol=tol)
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
    for k in range(1, max_iter + 1):
        w = z - u - c / rho
        projection_dual = cho_solve(factor, A @ w - b, check_finite=False)
        x = w - AT @ projection_dual
        previous = z
        z = np.maximum(0., x + u)
        u += x - z
        primal_residual = float(np.max(np.abs(x - z)))
        dual_residual = float(rho * np.max(np.abs(z - previous)))
        if max(primal_residual, dual_residual) <= tol:
            status = "converged"
        if k == 1 or k % log_every == 0 or k == max_iter or status == "converged":
            policy = recover_policy(model, z[:-2])
            ev = evaluate(model, policy)
            prices = rho * projection_dual[-2:]
            row = trace_row(k, start, ev.J, prices, budgets)
            row.update(primal_residual=primal_residual, dual_residual=dual_residual,
                       evaluations=len(trace) + 1)
            trace.append(row)
        if status == "converged":
            break
    diagnostics = dict(primal_residual=primal_residual, dual_residual=dual_residual,
                       affine_residual=float(np.max(np.abs(A @ z - b))),
                       policy_evaluations=len(trace))
    return SolverResult(policy, ev.mu, prices, trace, status, diagnostics,
                        dual_values=rho * projection_dual[:-2])
