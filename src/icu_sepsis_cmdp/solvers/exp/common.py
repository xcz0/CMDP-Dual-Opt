"""Shared trajectory-KL cone, solution extraction, and policy checks."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cvxpy as cp
import numpy as np
from scipy import sparse

from ..._types import ArrayLike, BoolArray, FloatArray
from ...core import (
    Evaluation,
    FiniteKLSupport,
    Model,
    evaluate,
    recover_policy,
    trajectory_kl,
)
from ..base import REFERENCE_TOL, PolicySolution, SolverResult, budget_vector

CLARABEL_RADIUS_OPTIONS: dict[str, Any] = {
    "direct_solve_method": "qdldl",
    "tol_gap_abs": 1e-10,
    "tol_gap_rel": 1e-10,
    "tol_feas": 1e-10,
}


@dataclass(frozen=True)
class ConicSolution:
    """Primal and dual variables of the reduced trajectory-KL exponential-cone program."""

    mu: FloatArray
    t: FloatArray
    nu: FloatArray
    flow_dual: FloatArray
    marginal_dual: FloatArray
    prices: FloatArray
    cone_dual: FloatArray


class ConeVariables:
    """Explicit trajectory-KL cone shared by reward, Phase I and radius problems."""

    def __init__(self, support: FiniteKLSupport):
        n, m = support.n_states, support.n_edges
        states, edges = support.edge_states, np.arange(m)
        incidence = sparse.csc_matrix((np.ones(m), (states, edges)), shape=(n, m))
        reference = sparse.csc_matrix(
            (support.reference_policy, (edges, states)), shape=(m, n)
        )
        self.mu, self.t, self.nu = cp.Variable(m), cp.Variable(m), cp.Variable(n)
        self.flow = cp.matmul(support.flow, self.mu) == support.initial_distribution
        self.marginal = cp.matmul(incidence, self.mu) - self.nu == 0
        self.cone = cp.ExpCone(-self.t, self.mu, cp.matmul(reference, self.nu))

    def solve(
        self,
        objective: cp.Maximize | cp.Minimize,
        budgets: list[cp.Constraint],
        options: dict[str, Any],
    ) -> cp.Problem:
        problem = cp.Problem(objective, [self.flow, self.marginal, *budgets, self.cone])
        problem.solve(solver=cp.CLARABEL, **options)
        return problem

    def solution(self, prices: FloatArray) -> ConicSolution | None:
        """Only expose a solution when every certificate component is present."""
        duals = self.cone.dual_value
        values = (
            self.mu.value,
            self.t.value,
            self.nu.value,
            self.flow.dual_value,
            self.marginal.dual_value,
        )
        if duals is None or any(v is None for v in (*values, *duals)):
            return None
        return ConicSolution(
            mu=np.asarray(self.mu.value),
            t=np.asarray(self.t.value),
            nu=np.asarray(self.nu.value),
            flow_dual=np.asarray(self.flow.dual_value),
            marginal_dual=np.asarray(self.marginal.dual_value),
            prices=prices,
            cone_dual=np.column_stack([np.asarray(v) for v in duals]),
        )


def cone_diagnostics(
    problem: cp.Problem, conic: ConicSolution | None
) -> dict[str, Any]:
    stats = problem.solver_stats
    diagnostics: dict[str, Any] = dict(
        solver_status=problem.status,
        iterations=stats.num_iters,
        setup_time_s=problem.compilation_time,
        solve_time_s=stats.solve_time,
    )
    if conic is not None and np.isfinite(conic.prices).all():
        diagnostics["cone_prices"] = conic.prices
    return diagnostics


def cone_failure_status(status: str) -> str:
    """An optimal solver status with missing certificate data is a failure."""
    if status in (cp.INFEASIBLE, cp.UNBOUNDED):
        return status
    if status in (
        cp.OPTIMAL_INACCURATE,
        cp.INFEASIBLE_INACCURATE,
        cp.UNBOUNDED_INACCURATE,
    ):
        return "inaccurate"
    return "iteration_limit" if status == cp.USER_LIMIT else "failed"


def within_reference_tol(errors: Sequence[float]) -> bool:
    """Return True when all residual errors are finite and within REFERENCE_TOL."""
    arr = np.asarray(errors, dtype=float)
    return bool(np.isfinite(arr).all() and np.max(arr) <= REFERENCE_TOL)


def policy_metrics(
    model: Model,
    evaluation: Evaluation,
    budgets: ArrayLike,
    kl_budget: float | None,
    *,
    equality: BoolArray | None = None,
) -> dict[str, Any]:
    """Evaluate clinical and optional KL budgets in their original units for one policy."""
    budget_arr = np.asarray(budgets, dtype=float)
    kl = trajectory_kl(model, evaluation.edge_occupancy)
    deviations = evaluation.cost_returns - budget_arr
    if kl_budget is not None:
        deviations = np.r_[deviations, kl - kl_budget]
    violations = (
        deviations
        if equality is None
        else np.where(equality, abs(deviations), deviations)
    )
    return dict(
        reward=evaluation.reward_return,
        clinical_costs=evaluation.cost_returns,
        trajectory_kl=kl,
        budget_deviations=deviations,
        budget_violation=float(violations.max(initial=0.0)),
        policy_flow_residual=float(
            np.max(
                np.abs(
                    model.flow @ evaluation.edge_occupancy - model.initial_distribution
                )
            )
        ),
    )


def recover_cone_policy(
    model: Model,
    support: FiniteKLSupport,
    conic: ConicSolution,
    limits: FloatArray,
    diagnostics: dict[str, Any],
    *,
    equality: BoolArray | None = None,
) -> tuple[FloatArray, Evaluation]:
    """Reevaluate the lifted policy, retaining residuals of the raw cone mass."""
    mu = support.expand_occupancy(conic.mu)
    policy = recover_policy(model, np.maximum(mu, 0.0))
    evaluation = evaluate(model, policy)
    kl_budget = float(limits[2]) if limits.size == 3 else None
    diagnostics.update(
        policy_metrics(model, evaluation, limits[:2], kl_budget, equality=equality)
    )
    diagnostics.update(
        flow_residual=float(
            np.max(np.abs(model.flow @ mu - model.initial_distribution))
        ),
        negative_mass=float(-mu.min(initial=0.0)),
    )
    return policy, evaluation


def trajectory_budgets(
    model: Model, budgets: ArrayLike, kl_budget: float
) -> FloatArray:
    """Validate gamma=1, finite clinical budgets, and nonnegative finite kl_budget."""
    if model.discount_factor != 1:
        raise ValueError("trajectory KL requires gamma=1")
    if not np.isfinite(kl_budget) or kl_budget < 0:
        raise ValueError("kl_budget must be finite and nonnegative")
    return np.r_[budget_vector(budgets), float(kl_budget)]


def zero_radius(model: Model, limits: FloatArray) -> SolverResult:
    """Solve the analytic kl_budget == 0 case using model.reference_policy directly."""
    evaluation = evaluate(model, model.reference_policy)
    metrics = policy_metrics(model, evaluation, limits[:2], float(limits[2]))
    if metrics["budget_violation"] > REFERENCE_TOL:
        return SolverResult(status="infeasible", diagnostics=metrics)
    return SolverResult(
        status="optimal",
        solutions={
            "last": PolicySolution(
                model.reference_policy.copy(), evaluation.edge_occupancy
            )
        },
        diagnostics=metrics,
    )
