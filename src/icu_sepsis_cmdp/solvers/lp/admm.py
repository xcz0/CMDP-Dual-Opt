"""Occupancy-space ADMM with a cached Cholesky factor for affine projection."""

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from ..._types import ArrayLike, FloatArray
from ...core import Model
from ..admm_runner import ADMMRun
from ..base import SolverResult, budget_vector

_ADAPTIVE_INTERVAL = 50
_ADAPTIVE_RATIO = 10.0
_ADAPTIVE_FACTOR = 2.0


class _AffineProjection:
    """Cache the Cholesky factors of A A^T for all projections onto A x = b."""

    def __init__(self, model: Model, budgets: FloatArray) -> None:
        self.A = sparse.bmat(
            [[model.flow, None], [sparse.csr_matrix(model.costs), sparse.eye(2)]],
            format="csr",
        )
        self.transpose = self.A.T.tocsr()
        self.b = np.r_[model.initial_distribution, budgets]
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
    run = ADMMRun(model, max_iter, log_every, rho, tol, alpha)

    projection = _AffineProjection(model, budget_arr)
    c = np.r_[-model.reward, 0.0, 0.0]
    z = np.zeros_like(c)
    u = np.zeros_like(c)
    rho_updates = 0
    run.timer.finish_init()

    for k in range(1, max_iter + 1):
        w = z - u - c / rho
        x, projection_dual = projection.project(w)
        previous = z
        relaxed = alpha * x + (1.0 - alpha) * previous
        z = np.maximum(0.0, relaxed + u)
        u += relaxed - z
        primal_residual = float(np.max(np.abs(x - z)))
        dual_residual = float(rho * np.max(np.abs(z - previous)))
        if run.record(
            k, rho, primal_residual, dual_residual, z[:-2], projection_dual[-2:]
        ):
            break
        if adaptive and k % _ADAPTIVE_INTERVAL == 0:
            rho, changed = _adapt_rho(rho, u, primal_residual, dual_residual)
            rho_updates += changed

    return run.result(
        rho * projection_dual[:-2],
        affine_residual=float(np.max(np.abs(projection.A @ z - projection.b))),
        rho_updates=rho_updates,
        final_rho=rho,
    )
