"""Occupancy-space ADMM with a cached Cholesky factor for affine projection."""

from typing import Any

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from ..._types import ArrayLike, FloatArray
from ...core.evaluation import Evaluation, evaluate, recover_policy
from ...core.model import Model
from ..base import (
    RunTimer,
    SolverResult,
    budget_vector,
    trace_row,
    validate_iterations,
    validate_relaxation,
)

_ADAPTIVE_INTERVAL = 50
_ADAPTIVE_RATIO = 10.0
_ADAPTIVE_FACTOR = 2.0


class _AffineProjection:
    """Cache the Cholesky factors of A A^T for all projections onto A x = b."""

    def __init__(self, model: Model, budgets: FloatArray) -> None:
        self.A = sparse.bmat(
            [[model.B, None], [sparse.csr_matrix(model.C), sparse.eye(2)]], format="csr"
        )
        self.transpose = self.A.T.tocsr()
        self.b = np.r_[model.d0, budgets]
        gram = (self.A @ self.transpose).toarray(order="F")
        self.factor = cho_factor(gram, lower=True, overwrite_a=True, check_finite=False)

    def project(self, w: FloatArray) -> tuple[FloatArray, FloatArray]:
        projection_dual = np.asarray(
            cho_solve(self.factor, self.A @ w - self.b, check_finite=False),
            dtype=float,
        )
        return w - self.transpose @ projection_dual, projection_dual


def _adapt_rho(
    rho: float, u: FloatArray, primal_residual: float, dual_residual: float
) -> tuple[float, bool]:
    """Adjust the ADMM penalty parameter when primal/dual residuals diverge."""
    old_rho = rho
    if primal_residual > _ADAPTIVE_RATIO * dual_residual:
        rho *= _ADAPTIVE_FACTOR
    elif dual_residual > _ADAPTIVE_RATIO * primal_residual:
        rho /= _ADAPTIVE_FACTOR
    if rho != old_rho:
        u *= old_rho / rho
        return rho, True
    return rho, False


def _record_checkpoint(
    model: Model,
    budgets: FloatArray,
    timer: RunTimer,
    iteration: int,
    z: FloatArray,
    projection_dual: FloatArray,
    rho: float,
    primal_residual: float,
    dual_residual: float,
    evaluations_count: int,
) -> tuple[FloatArray, Evaluation, FloatArray, dict[str, Any]]:
    tick, core_s = timer.begin_diagnostic()
    policy = recover_policy(model, z[:-2])
    evaluation = evaluate(model, policy)
    budget_multipliers = rho * projection_dual[-2:]
    row = trace_row(
        iteration, timer.start, evaluation.returns, budget_multipliers, budgets
    )
    row.update(
        primal_residual=primal_residual,
        dual_residual=dual_residual,
        evaluations=evaluations_count,
    )
    row.update(timer.end_diagnostic(tick, core_s))
    row.update(rho=rho, updates=iteration)
    return policy, evaluation, budget_multipliers, row


def solve(
    model: Model,
    budgets: ArrayLike,
    *,
    max_iter: int = 5000,
    log_every: int = 50,
    rho: float = 1.0,
    tol: float = 1e-6,
    alpha: float = 1.0,
    adaptive: bool = False,
) -> SolverResult:
    """Stop when infinity norms of consensus and dual residuals both reach tol."""
    budget_arr = budget_vector(budgets)
    validate_iterations(max_iter, log_every, rho=rho, tol=tol)
    validate_relaxation(alpha)

    timer = RunTimer()
    projection = _AffineProjection(model, budget_arr)
    c = np.r_[-model.r, 0.0, 0.0]
    z = np.zeros_like(c)
    u = np.zeros_like(c)
    trace: list[dict[str, Any]] = []
    status = "iteration_limit"
    timer.finish_init()
    rho_updates = 0

    primal_residual = float("inf")
    dual_residual = float("inf")
    projection_dual = np.zeros(len(projection.b))
    last_eval: tuple[FloatArray, Evaluation, FloatArray] | None = None

    for k in range(1, max_iter + 1):
        w = z - u - c / rho
        x, projection_dual = projection.project(w)
        previous = z
        relaxed = alpha * x + (1.0 - alpha) * previous
        z = np.maximum(0.0, relaxed + u)
        u += relaxed - z
        primal_residual = float(np.max(np.abs(x - z)))
        dual_residual = float(rho * np.max(np.abs(z - previous)))
        if max(primal_residual, dual_residual) <= tol:
            status = "converged"
        if k == 1 or k % log_every == 0 or k == max_iter or status == "converged":
            policy, ev, budget_multipliers, row = _record_checkpoint(
                model,
                budget_arr,
                timer,
                k,
                z,
                projection_dual,
                rho,
                primal_residual,
                dual_residual,
                len(trace) + 1,
            )
            trace.append(row)
            last_eval = (policy, ev, budget_multipliers)
        if status == "converged" or k == max_iter:
            break
        if adaptive and k % _ADAPTIVE_INTERVAL == 0:
            rho, changed = _adapt_rho(rho, u, primal_residual, dual_residual)
            if changed:
                rho_updates += 1

    assert last_eval is not None
    policy, ev, budget_multipliers = last_eval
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
