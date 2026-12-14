"""Linear solvers for exact policy evaluation and Newton-Bellman steps."""

from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import splu, spsolve

from .._types import FloatArray
from .model import Model
from .support import FiniteKLSupport

DENSE_SOLVE_MAX_STATES = 1024


def _factor_dense_bellman(
    policy_transition: sparse.csr_matrix, gamma: float
) -> tuple[FloatArray, NDArray[np.int32 | np.int64]]:
    """Factor I - gamma P_pi in column-major storage for LAPACK."""
    system = policy_transition.toarray(order="F")
    system *= -gamma
    system.flat[:: system.shape[0] + 1] += 1.0
    return lu_factor(system, overwrite_a=True, check_finite=False)


def solve_values_and_visits(
    model: Model,
    policy_transition: sparse.csr_matrix,
    rhs: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Solve (I - gamma P_pi) V = rhs and adjoint visits nu with one factorization."""
    # The small ICU system incurs substantial fill-in under sparse LU. Retain
    # sparse storage for larger state spaces to bound the dense working set.
    if model.n_states <= DENSE_SOLVE_MAX_STATES:
        lu = _factor_dense_bellman(policy_transition, model.discount_factor)
        values = np.asarray(lu_solve(lu, rhs, check_finite=False), dtype=float)
        nu = np.asarray(
            lu_solve(lu, model.initial_distribution, trans=1, check_finite=False),
            dtype=float,
        )
        return values, nu

    system = (
        sparse.eye(model.n_states, format="csc")
        - model.discount_factor * policy_transition.tocsc()
    )
    factor = splu(system)
    values = np.asarray(factor.solve(rhs), dtype=float)
    nu = np.asarray(factor.solve(model.initial_distribution, trans="T"), dtype=float)
    return values, nu


def solve_newton_step(
    support: FiniteKLSupport,
    weights: sparse.csr_matrix,
    rhs: FloatArray,
) -> FloatArray:
    """Solve the undiscounted Newton system on the finite-KL graph."""
    if support.n_states <= DENSE_SOLVE_MAX_STATES:
        policy_transition = cast(sparse.csr_matrix, weights @ support.edge_transition)
        lu = _factor_dense_bellman(policy_transition, gamma=1.0)
        return np.asarray(lu_solve(lu, rhs, check_finite=False), dtype=float)
    return np.asarray(spsolve((weights @ support.flow.T).tocsc(), rhs), dtype=float)
